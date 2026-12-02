/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! `BoundaryChain` -- `lfu-global-compact-hybrid`'s chain: ONE frequency order
//! over both tiers, with a pointer at the boundary between them.
//!
//! # Why one order is enough for the global scope
//!
//! `lfu-global` evicts the minimum `(count, stamp)` over BOTH tiers -- upstream
//! LFU's victim -- so its eviction already reads the two tiers as one order.
//! The policy also keeps that order cut in two: a slow key promotes only by
//! reaching the fast minimum + 1 (or the minimum itself, on a refill), and the
//! settle demotes the fast minimum. So the fast tier is, up to ties at the
//! boundary count and STRUCTURAL slow keys (S5), everything from the lowest
//! fast key upward. This chain keeps exactly that:
//!
//! * One list of keys in `(count, stamp)` order, held as a doubly linked list
//!   of per-count buckets, each a doubly linked run of keys, oldest first.
//!   Buckets are linked to their neighbours, as in upstream `LfuStack`: a bump
//!   lands in the next bucket or a new one right after, so no count ever has
//!   to be searched for. A key's slot carries its BUCKET'S INDEX in the
//!   `freq` field; [`get`](BoundaryChain::get) reads the count back from the
//!   bucket. Nothing hashes a count.
//! * `boundary`: the slot of the lowest `(count, stamp)` FAST key. Demotion
//!   flips that key's tier where it stands and steps the pointer forward to
//!   the next fast key. Eviction takes the front of the list, whichever tier.
//!
//! The pointer steps OVER slow keys that sit above it: a slow key bumped to
//! the fast minimum's count without promoting lands at the newest end of that
//! count, after older fast keys, and a structural key can sit at any count.
//! It only ever moves forward, except to a key that has just become fast below
//! it, which it jumps to directly; so each slow key above it is stepped over
//! once per time it gets there.
//!
//! # Equivalence with `ArenaFrequencyChain`
//!
//! The order is the one `ArenaFrequencyChain::min_over_both_tiers` ranks by --
//! count, then the stamp of the moment the key reached it -- and every
//! operation keeps it: insert and bump append at the newest end with a fresh
//! tick, a demotion keeps the key's place and stamp, and `set_tier` restamps
//! with the clock and moves the key to the newest end of its count, which is
//! where `ArenaFrequencyChain::set_tier` re-appends it. The stack only calls
//! `set_tier` straight after a bump of the same key, so that move is always a
//! no-op; the differential test in this module drives both chains under that
//! contract and checks every answer and every payload.

use std::mem::size_of;

use crate::{
	HashedKey,
	object::ObjectSize,
	worker::policy::policy_stack::{
		Tier,
		arena_frequency_chain::{set_stamp, STAMP_MASK},
		arena_index::{
			ArenaSlot,
			KeylessIndex,
			NIL,
			FreeList,
			SlotSlab,
		},
		arena_queue_set::NodePayload,
	},
};

// The bucket array follows the slab's allocator gating: under
// `eviction_stacks_pmem` the whole stack is charged zero DRAM on the premise it
// is not in DRAM, so it must not be.
#[cfg(test)]
use crate::worker::policy::policy_stack::arena_frequency_chain::stamp_of;

#[cfg(not(feature = "eviction_stacks_pmem"))]
type BucketVec = Vec<Bucket>;
#[cfg(feature = "eviction_stacks_pmem")]
type BucketVec = Vec<Bucket, crate::Hybrid>;

#[cfg(not(feature = "eviction_stacks_pmem"))]
fn new_bucket_vec() -> BucketVec {
	Vec::new()
}

#[cfg(feature = "eviction_stacks_pmem")]
fn new_bucket_vec() -> BucketVec {
	Vec::new_in(crate::Hybrid)
}

/// One count's run of keys, linked to the next-lower and next-higher counts
/// present. On the free list, `next` threads the free buckets.
#[derive(Clone, Copy, Debug)]
struct Bucket {
	count: u32,

	/// Oldest and newest key at this count, both tiers.
	head: u32,
	tail: u32,

	/// The neighbouring buckets, `NIL` at either end.
	prev: u32,
	next: u32,
}

pub struct BoundaryChain {
	slots: SlotSlab<NodePayload>,
	index: KeylessIndex,
	free: FreeList,

	buckets: BucketVec,
	free_bucket: u32,

	/// The lowest-count bucket: the front of the order.
	first: u32,

	/// The lowest `(count, stamp)` FAST key's slot, `NIL` when no key is fast.
	boundary: u32,

	fast_len: usize,
	slow_len: usize,

	/// `ArenaFrequencyChain`'s clock, ticked by exactly the same calls.
	clock: u64,
}

impl Default for BoundaryChain {
	fn default() -> Self {
		BoundaryChain {
			slots: SlotSlab::new(),
			index: KeylessIndex::default(),
			free: FreeList::default(),
			buckets: new_bucket_vec(),
			free_bucket: NIL,
			first: NIL,
			boundary: NIL,
			fast_len: 0,
			slow_len: 0,
			clock: 0,
		}
	}
}

impl BoundaryChain {
	/// Usable bytes this structure's own allocations hold: the slab, the
	/// index, the free list and the bucket array.
	#[cfg_attr(not(feature = "hybrid_cache_common"), allow(dead_code))]
	pub fn allocated_bytes(&self) -> u64 {
		self.slots.allocated_bytes()
			+ self.index.allocated_bytes()
			+ self.free.allocated_bytes()
			+ (self.buckets.capacity() * size_of::<Bucket>()) as u64
	}

	pub fn len(&self) -> usize { self.fast_len + self.slow_len }
	pub fn fast_len(&self) -> usize { self.fast_len }
	pub fn slow_len(&self) -> usize { self.slow_len }

	pub fn contains(&self, key: HashedKey) -> bool {
		self.index.get(&self.slots, key) != NIL
	}

	/// The key's payload, with `freq` its count (the slot holds its bucket).
	pub fn get(&self, key: HashedKey) -> Option<NodePayload> {
		self.slot_of(key).map(|slot| self.payload(slot))
	}

	/// Admits a key at count 1 -- the lowest count there can be, so its bucket
	/// is the front one or a new front one -- as the newest key there is.
	pub fn insert(&mut self, key: HashedKey, size: ObjectSize, dram_resident: u8, tier: Tier) {
		if self.contains(key) {
			return;
		}

		let stamp = self.tick();

		let bucket = match self.first {
			NIL => self.new_bucket(1, NIL, NIL),
			first if self.buckets[first as usize].count == 1 => first,
			first => self.new_bucket(1, NIL, first),
		};

		let slot = self.alloc_slot(key, NodePayload {
			size,
			freq: bucket,
			ts: 0,
			queue: 0,
			tier: Some(tier),
			dram_resident,
		});
		set_stamp(&mut self.slots[slot as usize].payload, stamp);

		self.index.insert(&self.slots, slot);
		self.append(bucket, slot);

		match tier {
			Tier::Fast => {
				self.fast_len += 1;
				self.became_fast(slot);
			},

			Tier::Slow => self.slow_len += 1,
		}
	}

	/// Moves a key to the next count, as the newest key there, and returns
	/// the new count. A key alone at its count with nothing at the next one
	/// keeps its bucket, renamed: the order does not change. At the `u32` cap
	/// the count stays and the key moves to the newest end of its bucket, as
	/// `ArenaFrequencyChain::bump` does.
	pub fn bump(&mut self, key: HashedKey) -> u32 {
		let Some(slot) = self.slot_of(key) else { return 0 };
		let bucket = self.bucket_of(slot);
		let Bucket { count, head, tail, next: next_bucket, .. } = self.buckets[bucket as usize];
		let next_count = count.saturating_add(1);

		if next_count == count {
			// The boundary key moving to the newest end of its own count hands
			// the boundary to an older fast key there, if one is left.
			if self.boundary == slot {
				let candidate = self.first_fast_after(bucket, slot);

				if candidate != NIL && self.bucket_of(candidate) == bucket {
					self.boundary = candidate;
				}
			}

			self.to_newest(slot);
			let stamp = self.tick();
			set_stamp(&mut self.slots[slot as usize].payload, stamp);

			return count;
		}

		let alone = head == slot && tail == slot;
		let next_is_free = next_bucket == NIL || self.buckets[next_bucket as usize].count != next_count;

		if alone && next_is_free {
			self.buckets[bucket as usize].count = next_count;
			let stamp = self.tick();
			set_stamp(&mut self.slots[slot as usize].payload, stamp);

			return next_count;
		}

		let was_boundary = self.boundary == slot;
		let after = self.slots[slot as usize].next;

		let target = match next_is_free {
			false => next_bucket,
			true => self.new_bucket(next_count, bucket, next_bucket),
		};

		self.unlink(bucket, slot);
		self.append(target, slot);
		self.slots[slot as usize].payload.freq = target;

		let stamp = self.tick();
		set_stamp(&mut self.slots[slot as usize].payload, stamp);

		// `after` is still in `bucket` (so the bucket is not dropped below);
		// with nothing after the key there, the walk starts at `target`, the
		// bucket right after `bucket`, which now holds the key.
		if was_boundary {
			self.boundary = match after {
				NIL => self.first_fast_in(target, self.buckets[target as usize].head),
				after => self.first_fast_in(bucket, after),
			};
		}

		if self.buckets[bucket as usize].head == NIL {
			self.drop_bucket(bucket);
		}

		next_count
	}

	/// The least-frequently-used key of a tier. Fast: the boundary, O(1).
	/// Slow: the first slow key from the front -- under the global scope
	/// almost always the front itself; only `lfu-compact-hybrid`'s slow-first
	/// eviction asks, and it does not use this chain.
	pub fn min_with_count(&self, tier: Tier) -> Option<(HashedKey, u32)> {
		let slot = match tier {
			Tier::Fast => self.boundary,
			Tier::Slow => self.first_in_tier(Tier::Slow),
		};

		(slot != NIL).then(|| (self.slots[slot as usize].key, self.count_of(slot)))
	}

	pub fn min_count(&self, tier: Tier) -> Option<u32> {
		self.min_with_count(tier).map(|(_, count)| count)
	}

	/// The front of the order: the minimum `(count, stamp)` over both tiers.
	pub fn min_over_both_tiers(&self) -> Option<(HashedKey, u32, Tier)> {
		if self.first == NIL {
			return None;
		}

		let Bucket { head, count, .. } = self.buckets[self.first as usize];
		let slot = &self.slots[head as usize];

		Some((slot.key, count, slot.payload.tier.expect("every key here has a tier")))
	}

	pub fn remove(&mut self, key: HashedKey) -> Option<NodePayload> {
		let slot = self.index.remove(&self.slots, key)?;
		let payload = self.payload(slot);
		let bucket = self.bucket_of(slot);

		if self.boundary == slot {
			self.boundary = self.first_fast_after(bucket, slot);
		}

		self.unlink(bucket, slot);

		if self.buckets[bucket as usize].head == NIL {
			self.drop_bucket(bucket);
		}

		match payload.tier {
			Some(Tier::Fast) => self.fast_len -= 1,
			Some(Tier::Slow) => self.slow_len -= 1,
			None => {},
		}

		self.free.push(slot);

		Some(payload)
	}

	/// Moves a key between tiers at its count, restamped with the clock (no
	/// tick) and moved to the newest end of its count: where
	/// `ArenaFrequencyChain::set_tier` re-appends it. Called only straight
	/// after a bump of the same key, so the key is already there.
	pub fn set_tier(&mut self, key: HashedKey, tier: Tier) {
		let Some(slot) = self.slot_of(key) else { return };
		let Some(old_tier) = self.slots[slot as usize].payload.tier else { return };

		if old_tier == tier {
			return;
		}

		let bucket = self.bucket_of(slot);

		if self.boundary == slot {
			// Leaving the fast tier: the next fast key, found before the move,
			// which cannot pass one (it only moves within its own count).
			self.boundary = self.first_fast_after(bucket, slot);
		}

		self.to_newest(slot);
		set_stamp(&mut self.slots[slot as usize].payload, self.clock);
		self.slots[slot as usize].payload.tier = Some(tier);

		match tier {
			Tier::Fast => {
				self.fast_len += 1;
				self.slow_len -= 1;
				self.became_fast(slot);
			},

			Tier::Slow => {
				self.slow_len += 1;
				self.fast_len -= 1;
			},
		}
	}

	/// Demotes the fast tier's least-frequently-used key -- the boundary -- in
	/// place, keeping its stamp and its position, and steps the boundary to
	/// the next fast key.
	pub fn demote_min_fast(&mut self) -> Option<(HashedKey, NodePayload)> {
		let slot = self.boundary;

		if slot == NIL {
			return None;
		}

		let bucket = self.bucket_of(slot);
		self.boundary = self.first_fast_after(bucket, slot);
		self.slots[slot as usize].payload.tier = Some(Tier::Slow);

		self.fast_len -= 1;
		self.slow_len += 1;

		Some((self.slots[slot as usize].key, self.payload(slot)))
	}

	pub fn resize(&mut self, key: HashedKey, size: ObjectSize, dram_resident: u8) {
		let Some(slot) = self.slot_of(key) else { return };
		let payload = &mut self.slots[slot as usize].payload;

		payload.size = size;
		payload.dram_resident = dram_resident;
	}

	/// The slab keeps its chunks and the index its buckets, as in
	/// `ArenaFrequencyChain::clear`; the bucket array is freed, as the bucket
	/// indexes there are.
	pub fn clear(&mut self) {
		self.slots.clear();
		self.index.clear();
		self.free.clear();
		self.buckets = new_bucket_vec();
		self.free_bucket = NIL;
		self.first = NIL;
		self.boundary = NIL;
		self.fast_len = 0;
		self.slow_len = 0;
		self.clock = 0;
	}

	// ── internals ─────────────────────────────────────────────────────────

	#[inline]
	fn slot_of(&self, key: HashedKey) -> Option<u32> {
		match self.index.get(&self.slots, key) {
			NIL => None,
			slot => Some(slot),
		}
	}

	#[inline]
	fn bucket_of(&self, slot: u32) -> u32 {
		self.slots[slot as usize].payload.freq
	}

	#[inline]
	fn count_of(&self, slot: u32) -> u32 {
		self.buckets[self.bucket_of(slot) as usize].count
	}

	#[inline]
	fn payload(&self, slot: u32) -> NodePayload {
		let mut payload = self.slots[slot as usize].payload;
		payload.freq = self.buckets[payload.freq as usize].count;
		payload
	}

	#[inline]
	fn tick(&mut self) -> u64 {
		self.clock = (self.clock + 1) & STAMP_MASK;
		self.clock
	}

	/// A key has just become fast. It is the newest key at its count (an
	/// insert or `set_tier` put it there), so it is the new boundary exactly
	/// when no key is fast or the boundary sits at a higher count.
	fn became_fast(&mut self, slot: u32) {
		debug_assert_eq!(self.buckets[self.bucket_of(slot) as usize].tail, slot, "a key becomes fast at the newest end of its count");

		if self.boundary == NIL || self.count_of(slot) < self.count_of(self.boundary) {
			self.boundary = slot;
		}
	}

	/// The first fast key strictly after `slot` (in `bucket`) in the order.
	fn first_fast_after(&self, bucket: u32, slot: u32) -> u32 {
		match self.slots[slot as usize].next {
			NIL => match self.buckets[bucket as usize].next {
				NIL => NIL,
				next => self.first_fast_in(next, self.buckets[next as usize].head),
			},

			after => self.first_fast_in(bucket, after),
		}
	}

	/// The first fast key at or after `slot` (in `bucket`), walking on into
	/// the following buckets.
	fn first_fast_in(&self, mut bucket: u32, mut slot: u32) -> u32 {
		loop {
			while slot != NIL {
				if self.slots[slot as usize].payload.tier == Some(Tier::Fast) {
					return slot;
				}

				slot = self.slots[slot as usize].next;
			}

			bucket = self.buckets[bucket as usize].next;

			if bucket == NIL {
				return NIL;
			}

			slot = self.buckets[bucket as usize].head;
		}
	}

	/// The first key of `tier` from the front.
	fn first_in_tier(&self, tier: Tier) -> u32 {
		let mut bucket = self.first;

		while bucket != NIL {
			let mut slot = self.buckets[bucket as usize].head;

			while slot != NIL {
				if self.slots[slot as usize].payload.tier == Some(tier) {
					return slot;
				}

				slot = self.slots[slot as usize].next;
			}

			bucket = self.buckets[bucket as usize].next;
		}

		NIL
	}

	/// Moves `slot` to the newest end of its own bucket.
	fn to_newest(&mut self, slot: u32) {
		let bucket = self.bucket_of(slot);

		if self.buckets[bucket as usize].tail != slot {
			self.unlink(bucket, slot);
			self.append(bucket, slot);
		}
	}

	fn append(&mut self, bucket: u32, slot: u32) {
		let tail = self.buckets[bucket as usize].tail;

		self.slots[slot as usize].prev = tail;
		self.slots[slot as usize].next = NIL;

		match tail {
			NIL => self.buckets[bucket as usize].head = slot,
			tail => self.slots[tail as usize].next = slot,
		}

		self.buckets[bucket as usize].tail = slot;
	}

	fn unlink(&mut self, bucket: u32, slot: u32) {
		let (prev, next) = {
			let node = &self.slots[slot as usize];
			(node.prev, node.next)
		};

		match prev {
			NIL => self.buckets[bucket as usize].head = next,
			prev => self.slots[prev as usize].next = next,
		}

		match next {
			NIL => self.buckets[bucket as usize].tail = prev,
			next => self.slots[next as usize].prev = prev,
		}
	}

	/// A new empty bucket for `count`, linked between `prev` and `next`.
	fn new_bucket(&mut self, count: u32, prev: u32, next: u32) -> u32 {
		let fresh = Bucket { count, head: NIL, tail: NIL, prev, next };

		let bucket = match self.free_bucket {
			NIL => {
				let bucket = self.buckets.len() as u32;
				assert!(bucket != NIL, "BoundaryChain exceeded u32::MAX - 1 buckets");
				self.buckets.push(fresh);
				bucket
			},

			free => {
				self.free_bucket = self.buckets[free as usize].next;
				self.buckets[free as usize] = fresh;
				free
			},
		};

		match prev {
			NIL => self.first = bucket,
			prev => self.buckets[prev as usize].next = bucket,
		}

		if next != NIL {
			self.buckets[next as usize].prev = bucket;
		}

		bucket
	}

	/// Unlinks an EMPTY bucket from the order and frees it.
	fn drop_bucket(&mut self, bucket: u32) {
		let Bucket { prev, next, .. } = self.buckets[bucket as usize];

		match prev {
			NIL => self.first = next,
			prev => self.buckets[prev as usize].next = next,
		}

		if next != NIL {
			self.buckets[next as usize].prev = prev;
		}

		self.buckets[bucket as usize].next = self.free_bucket;
		self.free_bucket = bucket;
	}

	fn alloc_slot(&mut self, key: HashedKey, payload: NodePayload) -> u32 {
		let node = ArenaSlot { key, prev: NIL, next: NIL, payload };

		match self.free.pop() {
			Some(slot) => {
				self.slots[slot as usize] = node;
				slot
			},

			None => {
				let slot = self.slots.len() as u32;
				assert!(slot != NIL, "BoundaryChain exceeded u32::MAX - 1 slots");
				self.slots.push(node);
				slot
			},
		}
	}

	/// Every structural invariant, for the tests: the order is `(count,
	/// stamp)`-ascending, links agree both ways, every slot names its bucket,
	/// the counts match, and the boundary is the first fast key.
	#[cfg(test)]
	fn check(&self) {
		let mut seen = 0usize;
		let mut fast = 0usize;
		let mut last: Option<(u32, u64)> = None;
		let mut first_fast = NIL;
		let mut bucket = self.first;
		let mut prev_bucket = NIL;

		while bucket != NIL {
			let b = self.buckets[bucket as usize];
			assert_eq!(b.prev, prev_bucket, "bucket {bucket}'s prev link");
			assert_ne!(b.head, NIL, "an empty bucket is still linked");

			let mut slot = b.head;
			let mut prev = NIL;

			while slot != NIL {
				let node = &self.slots[slot as usize];
				assert_eq!(node.prev, prev, "slot {slot}'s prev link");
				assert_eq!(node.payload.freq, bucket, "slot {slot} names the wrong bucket");

				let age = self.clock.wrapping_sub(stamp_of(&node.payload)) & STAMP_MASK;
				if let Some((c, a)) = last {
					assert!(c < b.count || (c == b.count && a > age), "order broken at slot {slot}");
				}
				last = Some((b.count, age));

				if node.payload.tier == Some(Tier::Fast) {
					fast += 1;
					if first_fast == NIL { first_fast = slot; }
				}

				seen += 1;
				prev = slot;
				slot = node.next;
			}

			assert_eq!(b.tail, prev, "bucket {bucket}'s tail");
			prev_bucket = bucket;
			bucket = b.next;
		}

		assert_eq!(seen, self.len(), "keys linked vs counted");
		assert_eq!(fast, self.fast_len, "fast keys linked vs counted");
		assert_eq!(self.boundary, first_fast, "the boundary is not the first fast key");
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::worker::policy::policy_stack::arena_frequency_chain::ArenaFrequencyChain;

	fn rng(state: &mut u64) -> u64 {
		*state ^= *state << 13;
		*state ^= *state >> 7;
		*state ^= *state << 17;
		*state
	}

	/// Both chains driven by the same random stream, under the stack's
	/// contract (`set_tier` only straight after a bump of the same key), with
	/// every answer and every touched payload compared, and the boundary
	/// chain's invariants checked after every step.
	#[test]
	fn matches_arena_frequency_chain_on_random_streams() {
		for seed in 1..=12u64 {
			let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
			let mut split = ArenaFrequencyChain::default();
			let mut one = BoundaryChain::default();
			let keys = 8 + (seed * 7 % 60);

			for step in 0..40_000 {
				let key = rng(&mut state) % keys + 1;
				let op = rng(&mut state) % 100;
				let tier = if rng(&mut state) % 3 == 0 { Tier::Slow } else { Tier::Fast };

				match op {
					0..=24 => {
						let size = (rng(&mut state) % 500) as ObjectSize;
						split.insert(key, size, 0, tier);
						one.insert(key, size, 0, tier);
					},

					25..=59 => assert_eq!(split.bump(key), one.bump(key), "seed {seed} step {step}: bump"),

					60..=69 => {
						// The promotion / structural-demotion shape.
						assert_eq!(split.bump(key), one.bump(key), "seed {seed} step {step}: bump before set_tier");
						split.set_tier(key, tier);
						one.set_tier(key, tier);
					},

					70..=79 => assert_eq!(split.demote_min_fast(), one.demote_min_fast(), "seed {seed} step {step}: demote"),
					80..=87 => assert_eq!(split.remove(key), one.remove(key), "seed {seed} step {step}: remove"),

					88..=93 => {
						let victim = split.min_over_both_tiers();
						assert_eq!(victim, one.min_over_both_tiers(), "seed {seed} step {step}: global minimum");

						if let Some((victim, ..)) = victim {
							assert_eq!(split.remove(victim), one.remove(victim), "seed {seed} step {step}: evict");
						}
					},

					94..=96 => {
						let size = (rng(&mut state) % 500) as ObjectSize;
						split.resize(key, size, 3);
						one.resize(key, size, 3);
					},

					97 if rng(&mut state) % 50 == 0 => { split.clear(); one.clear(); },
					_ => {},
				}

				assert_eq!(split.len(), one.len(), "seed {seed} step {step}: len");
				assert_eq!(split.fast_len(), one.fast_len(), "seed {seed} step {step}: fast_len");
				assert_eq!(split.min_with_count(Tier::Fast), one.min_with_count(Tier::Fast), "seed {seed} step {step}: fast minimum");
				assert_eq!(split.min_with_count(Tier::Slow), one.min_with_count(Tier::Slow), "seed {seed} step {step}: slow minimum");
				assert_eq!(split.min_over_both_tiers(), one.min_over_both_tiers(), "seed {seed} step {step}: global minimum");
				assert_eq!(split.get(key), one.get(key), "seed {seed} step {step}: payload");
				one.check();
			}
		}
	}

	/// Slow keys tied at the boundary count, newer than the fast ones there,
	/// are stepped over: demoting every fast key walks past them in order.
	#[test]
	fn the_boundary_steps_over_slow_keys_tied_at_its_count() {
		let mut chain = BoundaryChain::default();

		chain.insert(1, 10, 0, Tier::Fast);
		chain.insert(2, 10, 0, Tier::Slow);
		chain.insert(3, 10, 0, Tier::Slow);
		chain.insert(4, 10, 0, Tier::Fast);
		chain.check();

		assert_eq!(chain.min_with_count(Tier::Fast), Some((1, 1)));
		assert_eq!(chain.demote_min_fast().map(|(k, _)| k), Some(1));
		assert_eq!(chain.min_with_count(Tier::Fast), Some((4, 1)), "stepped over 2 and 3");
		assert_eq!(chain.demote_min_fast().map(|(k, _)| k), Some(4));
		assert_eq!(chain.min_with_count(Tier::Fast), None);
		assert_eq!(chain.min_over_both_tiers(), Some((1, 1, Tier::Slow)), "a demotion keeps its place");
		chain.check();
	}

	/// A lone key bumped with nothing at the next count renames its bucket:
	/// no new bucket, no relink.
	#[test]
	fn a_lone_hot_key_renames_its_bucket() {
		let mut chain = BoundaryChain::default();

		chain.insert(7, 10, 0, Tier::Fast);
		let bucket = chain.bucket_of(chain.slot_of(7).unwrap());

		for count in 2..=100 {
			assert_eq!(chain.bump(7), count);
			assert_eq!(chain.bucket_of(chain.slot_of(7).unwrap()), bucket);
		}

		assert_eq!(chain.buckets.len(), 1);
		assert_eq!(chain.get(7).unwrap().freq, 100);
		chain.check();
	}
}

/// Micro-benchmark, the cpbl bench's replay through this chain: a Twitter v2
/// trace's keys, `DefaultHasher`'d to `HashedKey`; per record `get`, then
/// `bump` on a hit and `insert` (fast) on first sight. Ignored by default; run
/// with `PAPER_BUMP_TRACE=<cluster.bin> PAPER_BUMP_LIMIT=<records> cargo test
/// --release -- --ignored boundary_bump_cost_on_a_trace --nocapture`.
#[cfg(test)]
pub(crate) mod bump_bench {
	use std::{
		hash::{DefaultHasher, Hash, Hasher},
		io::{BufReader, Read},
		time::Instant,
	};

	use super::*;

	pub(crate) fn records(path: &str, limit: usize) -> Vec<(u64, u32)> {
		let mut r = BufReader::with_capacity(1 << 24, std::fs::File::open(path).expect("open trace"));
		let mut header = [0u8; 64];
		r.read_exact(&mut header).expect("header");
		let mut out = Vec::with_capacity(limit.min(1 << 30));
		let mut fixed = [0u8; 18];
		let mut key = [0u8; 256];

		while out.len() < limit {
			if r.read_exact(&mut fixed).is_err() { break; }
			let len = fixed[9] as usize;
			let value = u32::from_le_bytes([fixed[10], fixed[11], fixed[12], fixed[13]]);
			r.read_exact(&mut key[..len]).expect("key bytes");
			let mut h = DefaultHasher::new();
			key[..len].hash(&mut h);
			out.push((h.finish(), len as u32 + value));
		}

		out
	}

	#[test]
	#[ignore]
	fn boundary_bump_cost_on_a_trace() {
		let path = std::env::var("PAPER_BUMP_TRACE").expect("PAPER_BUMP_TRACE");
		let limit: usize = std::env::var("PAPER_BUMP_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);

		let t = Instant::now();
		let keys: Vec<u64> = records(&path, limit).into_iter().map(|(k, _)| k).collect();
		eprintln!("BOUNDARYBENCH parsed {} records in {:.1}s", keys.len(), t.elapsed().as_secs_f64());

		let mut chain = BoundaryChain::default();
		let segment = keys.len().div_ceil(8).max(1);
		let mut inserts = 0u64;
		let start = Instant::now();
		let mut seg_start = start;

		for (i, &key) in keys.iter().enumerate() {
			match chain.get(key).and_then(|e| e.tier) {
				Some(Tier::Fast) => { chain.bump(key); },
				Some(Tier::Slow) => unreachable!(),
				None => { chain.insert(key, 100, 0, Tier::Fast); inserts += 1; },
			}

			if (i + 1) % segment == 0 {
				let now = Instant::now();
				eprintln!(
					"BOUNDARYBENCH segment {} ns/record={:.1} buckets_allocated={}",
					(i + 1) / segment,
					(now - seg_start).as_nanos() as f64 / segment as f64,
					chain.buckets.len(),
				);
				seg_start = now;
			}
		}

		let total = start.elapsed();
		let mut live_buckets = 0;
		let mut bucket = chain.first;
		while bucket != NIL { live_buckets += 1; bucket = chain.buckets[bucket as usize].next; }

		eprintln!(
			"BOUNDARYBENCH total records={} inserts={} keys={} ns/record={:.1} secs={:.2} buckets={} allocated_bytes={}",
			keys.len(),
			inserts,
			chain.len(),
			total.as_nanos() as f64 / keys.len() as f64,
			total.as_secs_f64(),
			live_buckets,
			chain.allocated_bytes(),
		);
	}
}
