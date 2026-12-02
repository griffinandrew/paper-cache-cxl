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
//!
//! # Decay (`PAPER_LFU_DECAY`, off by default)
//!
//! With `PAPER_LFU_DECAY=<k>`, every count is halved once the chain has
//! recorded `k x len` accesses (new-key inserts and bumps) since the last
//! halving, as TinyLFU's reset does with `k = 10`. A halving rounds UP,
//! `c -> c - c/2`, so the lowest count stays 1 and an insert's front bucket
//! is still the lowest.
//!
//! Halving never reverses two keys, so the halving keeps the ORDER exactly as
//! it was and changes only the labels: counts `2j - 1` and `2j` both become
//! `j`, and the two buckets become one run, the old lower count's keys first.
//! (So ties at a count after a halving break by the count before it, then by
//! arrival, not by stamp; stamps stop meaning order and nothing here reads
//! them.) The boundary key is the same key, the cut between the tiers is the
//! same cut, and no key moves tier. The cost is one step per BUCKET -- a
//! relabel, or a merge that writes the two links at the seam -- not per key.
//!
//! A merge leaves one of the two bucket indexes without a run, while the
//! slots that name it are not rewritten. That bucket stays allocated as a
//! FORWARDER (`count == FORWARDED`, `next` = the bucket it joined), counted
//! in its target's `refs`. Reads follow forwarders (one hop per halving the
//! key has sat through untouched); every `&mut` path that touches a key
//! points its slot straight at the live bucket (`own_bucket`), and a
//! forwarder nothing names any more is freed (`release`). With decay off no
//! forwarder ever exists and every bucket a slot names is live.

use std::{mem::size_of, sync::OnceLock};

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
/// present. On the free list, `next` threads the free buckets. A FORWARDER
/// (`count == FORWARDED`) is a bucket a halving joined onto its neighbour: out
/// of the order, no run, and `next` names the bucket it joined.
#[derive(Clone, Copy, Debug)]
struct Bucket {
	count: u32,

	/// Oldest and newest key at this count, both tiers.
	head: u32,
	tail: u32,

	/// The neighbouring buckets, `NIL` at either end.
	prev: u32,
	next: u32,

	/// Slots whose `freq` names this bucket, plus forwarders whose `next` does.
	/// A forwarder is freed when this reaches 0; a live bucket is freed when
	/// its run empties, which leaves it 0 too.
	refs: u32,
}

/// The `count` of a forwarder. A live bucket's count is at least 1: an insert
/// starts at 1, a bump only raises it and a halving rounds up.
const FORWARDED: u32 = 0;

/// `PAPER_LFU_DECAY`: halve every count once `factor x len` accesses have been
/// recorded since the last halving. Unset, unparsable or 0: never. Read once.
fn decay_factor_from_env() -> u64 {
	static FACTOR: OnceLock<u64> = OnceLock::new();

	*FACTOR.get_or_init(|| {
		std::env::var("PAPER_LFU_DECAY")
			.ok()
			.and_then(|v| v.trim().parse::<u64>().ok())
			.unwrap_or(0)
	})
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

	/// Halve every count after `decay_factor x len` accesses; 0 = never.
	decay_factor: u64,

	/// Accesses (new-key inserts and bumps) since the last halving.
	since_decay: u64,

	/// Halvings since construction or the last `clear`.
	decays: u64,

	/// Test builds (the trace micro-benchmarks): time spent halving.
	#[cfg(test)]
	decay_nanos: u64,
	#[cfg(test)]
	decay_max_nanos: u64,
}

impl Default for BoundaryChain {
	/// Decay as `PAPER_LFU_DECAY` says (off when unset).
	fn default() -> Self {
		Self::with_decay(decay_factor_from_env())
	}
}

impl BoundaryChain {
	/// A chain that halves every count once `factor x len` accesses have been
	/// recorded since the last halving; `factor == 0` never halves.
	pub fn with_decay(factor: u64) -> Self {
		if factor > 0 {
			static ON: std::sync::Once = std::sync::Once::new();
			ON.call_once(|| eprintln!("LFUDECAY on factor={}", factor));
		}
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
			decay_factor: factor,
			since_decay: 0,
			decays: 0,
			#[cfg(test)]
			decay_nanos: 0,
			#[cfg(test)]
			decay_max_nanos: 0,
		}
	}

	/// Halvings since construction or the last `clear`.
	#[cfg_attr(not(test), allow(dead_code))]
	pub fn decays(&self) -> u64 { self.decays }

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

		self.count_access();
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
		self.buckets[bucket as usize].refs += 1;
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
	/// `ArenaFrequencyChain::bump` does. A halving that is due runs first, so
	/// the count returned is on the halved scale, as every other count is.
	pub fn bump(&mut self, key: HashedKey) -> u32 {
		let Some(slot) = self.slot_of(key) else { return 0 };
		self.count_access();
		let bucket = self.own_bucket(slot);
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
		self.buckets[target as usize].refs += 1;
		self.buckets[bucket as usize].refs -= 1;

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
		let named = self.slots[slot as usize].payload.freq;
		let bucket = self.bucket_of(slot);

		if self.boundary == slot {
			self.boundary = self.first_fast_after(bucket, slot);
		}

		self.unlink(bucket, slot);
		self.release(named);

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

		let bucket = self.own_bucket(slot);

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

		let bucket = self.own_bucket(slot);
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
		self.since_decay = 0;
		self.decays = 0;
	}

	/// Halves every count, rounding up (`c -> c - c/2`), in one walk over the
	/// buckets: each is relabelled, or, when its halved count equals the
	/// previous bucket's, its run is joined onto the newest end of that one's.
	/// The order of keys is unchanged, so the boundary, the tiers and every
	/// slot stay as they are, apart from the two links at each seam. See the
	/// module doc. Cold and out of line: `count_access` inlines into every
	/// insert and bump, and this runs once per `factor x len` of them.
	#[cold]
	#[inline(never)]
	pub fn decay(&mut self) {
		let started = std::time::Instant::now();

		let mut bucket = self.first;
		let mut kept = NIL;

		while bucket != NIL {
			let next = self.buckets[bucket as usize].next;
			let count = self.buckets[bucket as usize].count;
			let halved = count - count / 2;

			// Counts strictly ascend, so at most two neighbours share a halved
			// count: 2j - 1 and 2j.
			kept = match kept {
				NIL => { self.buckets[bucket as usize].count = halved; bucket },
				kept if self.buckets[kept as usize].count == halved => self.join(kept, bucket),
				_ => { self.buckets[bucket as usize].count = halved; bucket },
			};

			bucket = next;
		}

		self.decays += 1;

		let nanos = started.elapsed().as_nanos() as u64;
		#[cfg(test)]
		{
			self.decay_nanos += nanos;
			self.decay_max_nanos = self.decay_max_nanos.max(nanos);
		}
		static HALVINGS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
		let n = HALVINGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
		if n <= 200 || n % 100 == 0 {
			eprintln!("LFUDECAY halving={} chain_halvings={} factor={} keys={} fast={} slow={} ns={}", n, self.decays, self.decay_factor, self.len(), self.fast_len, self.slow_len, nanos);
		}
	}

	// ── internals ─────────────────────────────────────────────────────────

	#[inline]
	fn slot_of(&self, key: HashedKey) -> Option<u32> {
		match self.index.get(&self.slots, key) {
			NIL => None,
			slot => Some(slot),
		}
	}

	/// The live bucket `bucket` is, or was joined into.
	#[inline]
	fn resolve(&self, mut bucket: u32) -> u32 {
		while self.buckets[bucket as usize].count == FORWARDED {
			bucket = self.buckets[bucket as usize].next;
		}

		bucket
	}

	/// The live bucket holding `slot`.
	#[inline]
	fn bucket_of(&self, slot: u32) -> u32 {
		self.resolve(self.slots[slot as usize].payload.freq)
	}

	/// The live bucket holding `slot`, with the slot pointed straight at it
	/// if it named a forwarder; the `&mut` paths that touch a key use this.
	#[inline]
	fn own_bucket(&mut self, slot: u32) -> u32 {
		let named = self.slots[slot as usize].payload.freq;

		match self.buckets[named as usize].count {
			FORWARDED => self.repoint(slot, named),
			_ => named,
		}
	}

	/// `own_bucket`'s forwarder case, out of line: it only happens to a key
	/// untouched since a halving joined its bucket.
	#[cold]
	#[inline(never)]
	fn repoint(&mut self, slot: u32, named: u32) -> u32 {
		let live = self.resolve(named);
		self.buckets[live as usize].refs += 1;
		self.slots[slot as usize].payload.freq = live;
		self.release(named);

		live
	}

	/// Drops one reference to `bucket`. A forwarder left with none is freed,
	/// which drops its own reference to the bucket it joined, and so on.
	fn release(&mut self, mut bucket: u32) {
		loop {
			let b = &mut self.buckets[bucket as usize];
			debug_assert!(b.refs > 0, "bucket {bucket} released with no references");
			b.refs -= 1;

			if b.count != FORWARDED || b.refs != 0 {
				return;
			}

			let joined = b.next;
			b.next = self.free_bucket;
			self.free_bucket = bucket;
			bucket = joined;
		}
	}

	/// Counts one access, and halves first when one is due.
	#[inline]
	fn count_access(&mut self) {
		if self.decay_factor == 0 {
			return;
		}

		self.since_decay += 1;

		if self.since_decay >= self.decay_factor.saturating_mul(self.len().max(1) as u64) {
			self.since_decay = 0;
			self.decay();
		}
	}

	/// Joins `hi`'s run onto the newest end of `lo`'s -- `lo` is its
	/// lower-count neighbour and already carries their shared halved count --
	/// and returns the bucket that now holds both. The other becomes a
	/// forwarder to it; the one more slots name is the one kept.
	fn join(&mut self, lo: u32, hi: u32) -> u32 {
		let l = self.buckets[lo as usize];
		let h = self.buckets[hi as usize];
		debug_assert_eq!(l.next, hi, "a halving joins neighbours");

		self.slots[l.tail as usize].next = h.head;
		self.slots[h.head as usize].prev = l.tail;

		let (kept, gone, kept_refs, gone_refs) = match l.refs >= h.refs {
			true => (lo, hi, l.refs, h.refs),
			false => (hi, lo, h.refs, l.refs),
		};

		self.buckets[kept as usize] = Bucket {
			count: l.count,
			head: l.head,
			tail: h.tail,
			prev: l.prev,
			next: h.next,
			refs: kept_refs + 1,
		};

		self.buckets[gone as usize] = Bucket {
			count: FORWARDED,
			head: NIL,
			tail: NIL,
			prev: NIL,
			next: kept,
			refs: gone_refs,
		};

		match l.prev {
			NIL => self.first = kept,
			prev => self.buckets[prev as usize].next = kept,
		}

		if h.next != NIL {
			self.buckets[h.next as usize].prev = kept;
		}

		kept
	}

	#[inline]
	fn count_of(&self, slot: u32) -> u32 {
		self.buckets[self.bucket_of(slot) as usize].count
	}

	#[inline]
	fn payload(&self, slot: u32) -> NodePayload {
		let mut payload = self.slots[slot as usize].payload;
		payload.freq = self.buckets[self.resolve(payload.freq) as usize].count;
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
		let fresh = Bucket { count, head: NIL, tail: NIL, prev, next, refs: 0 };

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

	/// Unlinks an EMPTY bucket from the order and frees it. Nothing names it:
	/// its slots have left, and a forwarder to it is freed with its last slot.
	fn drop_bucket(&mut self, bucket: u32) {
		let Bucket { prev, next, refs, .. } = self.buckets[bucket as usize];
		debug_assert_eq!(refs, 0, "bucket {bucket} dropped while still named");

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

	/// Every structural invariant, for the tests: counts strictly ascend
	/// bucket to bucket, and until the first halving the order within a count
	/// is stamp order; links agree both ways; every slot resolves to the
	/// bucket it sits in; every bucket off the order and off the free list is
	/// a forwarder to a bucket that is not free; every `refs` is exact and no
	/// forwarder is unreferenced; the counts match, and the boundary is the
	/// first fast key.
	#[cfg(test)]
	pub(crate) fn check(&self) {
		let n = self.buckets.len();
		let mut seen = 0usize;
		let mut fast = 0usize;
		let mut last: Option<(u32, u64)> = None;
		let mut last_count = 0u32;
		let mut first_fast = NIL;
		let mut bucket = self.first;
		let mut prev_bucket = NIL;
		let mut live = vec![false; n];
		let mut refs = vec![0u32; n];

		while bucket != NIL {
			let b = self.buckets[bucket as usize];
			live[bucket as usize] = true;
			assert_eq!(b.prev, prev_bucket, "bucket {bucket}'s prev link");
			assert_ne!(b.head, NIL, "an empty bucket is still linked");
			assert_ne!(b.count, FORWARDED, "forwarder {bucket} is linked in the order");
			assert!(b.count > last_count, "counts do not ascend at bucket {bucket}");
			last_count = b.count;

			let mut slot = b.head;
			let mut prev = NIL;

			while slot != NIL {
				let node = &self.slots[slot as usize];
				assert_eq!(node.prev, prev, "slot {slot}'s prev link");
				assert_eq!(self.bucket_of(slot), bucket, "slot {slot} resolves to the wrong bucket");
				refs[node.payload.freq as usize] += 1;

				if self.decays == 0 {
					let age = self.clock.wrapping_sub(stamp_of(&node.payload)) & STAMP_MASK;
					if let Some((c, a)) = last {
						assert!(c < b.count || (c == b.count && a > age), "order broken at slot {slot}");
					}
					last = Some((b.count, age));
				}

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

		let mut free = vec![false; n];
		let mut f = self.free_bucket;
		while f != NIL {
			assert!(!live[f as usize] && !free[f as usize], "free bucket {f} is live or listed twice");
			free[f as usize] = true;
			f = self.buckets[f as usize].next;
		}

		for i in 0..n {
			if !live[i] && !free[i] {
				let b = self.buckets[i];
				assert_eq!(b.count, FORWARDED, "bucket {i} is neither linked, free nor a forwarder");
				assert!(!free[b.next as usize], "forwarder {i} names free bucket {}", b.next);
				refs[b.next as usize] += 1;
			}
		}

		for i in 0..n {
			if !free[i] {
				assert_eq!(self.buckets[i].refs, refs[i], "bucket {i}'s refs");
				assert!(live[i] || refs[i] > 0, "forwarder {i} is named by nothing");
			}
		}

		assert!(self.decays > 0 || live.iter().zip(&free).all(|(l, f)| *l || *f), "a forwarder without a halving");
		assert_eq!(seen, self.len(), "keys linked vs counted");
		assert_eq!(fast, self.fast_len, "fast keys linked vs counted");
		assert_eq!(self.boundary, first_fast, "the boundary is not the first fast key");
	}

	/// The whole order, front first, as `(key, count, tier)`: for the tests.
	#[cfg(test)]
	pub(crate) fn order(&self) -> Vec<(HashedKey, u32, Tier)> {
		let mut out = Vec::with_capacity(self.len());
		let mut bucket = self.first;

		while bucket != NIL {
			let b = self.buckets[bucket as usize];
			let mut slot = b.head;

			while slot != NIL {
				let node = &self.slots[slot as usize];
				out.push((node.key, b.count, node.payload.tier.expect("every key here has a tier")));
				slot = node.next;
			}

			bucket = b.next;
		}

		out
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::worker::policy::policy_stack::arena_frequency_chain::ArenaFrequencyChain;
	use super::reference::Reference;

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
			let mut one = BoundaryChain::with_decay(0);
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

	/// What the decay tests compare a payload on: the stamp is left out, since
	/// after a halving it no longer says anything about the order.
	type Projected = (ObjectSize, u32, Option<Tier>, u8);

	fn project(p: NodePayload) -> Projected {
		(p.size, p.freq, p.tier, p.dram_resident)
	}

	/// `BoundaryChain` with decay against `Reference`, on random streams:
	/// halvings both by the trigger (`factor` 0, 1, 2 or 5 by seed) and called
	/// at random, `set_tier` anywhere (not only after a bump), and the WHOLE
	/// order, every answer and every touched payload compared after every
	/// step, with the chain's own invariants (forwarders, refs, boundary)
	/// checked too.
	#[test]
	fn decay_matches_a_reference_order_on_random_streams() {
		for seed in 1..=16u64 {
			let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
			let factor = [0, 1, 2, 5][(seed % 4) as usize];
			let mut want = Reference::with_decay(factor);
			let mut chain = BoundaryChain::with_decay(factor);
			let keys = 8 + (seed * 7 % 60);

			for step in 0..40_000 {
				let key = rng(&mut state) % keys + 1;
				let op = rng(&mut state) % 100;
				let tier = if rng(&mut state) % 3 == 0 { Tier::Slow } else { Tier::Fast };
				let at = format!("seed {seed} factor {factor} step {step}");

				match op {
					0..=21 => {
						let size = (rng(&mut state) % 500) as ObjectSize;
						want.insert(key, size, 0, tier);
						chain.insert(key, size, 0, tier);
					},

					22..=51 => assert_eq!(want.bump(key), chain.bump(key), "{at}: bump"),
					52..=58 => { want.set_tier(key, tier); chain.set_tier(key, tier); },

					59..=66 => assert_eq!(
						want.demote_min_fast().map(|(k, p)| (k, project(p))),
						chain.demote_min_fast().map(|(k, p)| (k, project(p))),
						"{at}: demote",
					),

					67..=73 => assert_eq!(want.remove(key).map(project), chain.remove(key).map(project), "{at}: remove"),

					74..=81 => {
						let victim = want.min_over_both_tiers();
						assert_eq!(victim, chain.min_over_both_tiers(), "{at}: front");

						if let Some((victim, ..)) = victim {
							assert_eq!(want.remove(victim).map(project), chain.remove(victim).map(project), "{at}: evict");
						}
					},

					82..=85 => {
						let size = (rng(&mut state) % 500) as ObjectSize;
						want.resize(key, size, 3);
						chain.resize(key, size, 3);
					},

					86..=91 => { want.decay(); chain.decay(); },
					92 if rng(&mut state) % 50 == 0 => { want.clear(); chain.clear(); },
					_ => {},
				}

				let order: Vec<_> = want.order.iter().map(|e| (e.0, e.1, e.2)).collect();
				assert_eq!(order, chain.order(), "{at}: order");
				assert_eq!(want.decays, chain.decays(), "{at}: halvings");
				assert_eq!(want.order.len(), chain.len(), "{at}: len");
				assert_eq!(want.order.iter().filter(|e| e.2 == Tier::Fast).count(), chain.fast_len(), "{at}: fast_len");
				assert_eq!(want.min_with_count(Tier::Fast), chain.min_with_count(Tier::Fast), "{at}: fast minimum");
				assert_eq!(want.min_with_count(Tier::Slow), chain.min_with_count(Tier::Slow), "{at}: slow minimum");
				assert_eq!(want.min_over_both_tiers(), chain.min_over_both_tiers(), "{at}: global minimum");
				assert_eq!(want.get(key).map(project), chain.get(key).map(project), "{at}: payload");
				chain.check();
			}

			assert!(factor == 0 || want.triggered >= 10, "seed {seed}: the trigger fired only {} times", want.triggered);
		}
	}

	/// One halving over counts 1..=6: three buckets left, three forwarders,
	/// the order and the boundary as they were, and no slot's `freq` written.
	/// A key that named a forwarder is pointed at the live bucket the next
	/// time a `&mut` path touches it, and the forwarder goes with its last.
	#[test]
	fn a_halving_joins_count_pairs_and_rewrites_no_slot() {
		let mut chain = BoundaryChain::with_decay(0);

		// Key k ends at count k; keys 1..=3 slow, 4..=6 fast.
		for key in 1..=6u64 {
			chain.insert(key, 10, 0, if key <= 3 { Tier::Slow } else { Tier::Fast });
			for _ in 1..key { chain.bump(key); }
		}
		chain.check();

		let before: Vec<_> = chain.order().into_iter().map(|(k, ..)| k).collect();
		let named: Vec<_> = (1..=6u64).map(|k| chain.slots[chain.slot_of(k).unwrap() as usize].payload.freq).collect();
		let boundary = chain.boundary;

		chain.decay();
		chain.check();

		assert_eq!(chain.order(), vec![
			(1, 1, Tier::Slow), (2, 1, Tier::Slow),
			(3, 2, Tier::Slow), (4, 2, Tier::Fast),
			(5, 3, Tier::Fast), (6, 3, Tier::Fast),
		]);
		assert_eq!(chain.order().into_iter().map(|(k, ..)| k).collect::<Vec<_>>(), before);
		assert_eq!((1..=6u64).map(|k| chain.slots[chain.slot_of(k).unwrap() as usize].payload.freq).collect::<Vec<_>>(), named, "no slot rewritten");
		assert_eq!(chain.boundary, boundary);
		assert_eq!(chain.min_with_count(Tier::Fast), Some((4, 2)));

		// Forwarders: off the free list (a freed forwarder keeps its count).
		let forwarders = |c: &BoundaryChain| {
			let mut free = vec![false; c.buckets.len()];
			let mut f = c.free_bucket;
			while f != NIL { free[f as usize] = true; f = c.buckets[f as usize].next; }
			c.buckets.iter().enumerate().filter(|(i, b)| !free[*i] && b.count == FORWARDED).count()
		};
		assert_eq!(forwarders(&chain), 3);

		// Each pair's survivor is the one more slots name -- a tie keeps the
		// lower -- so here the higher count's bucket of each pair forwards.
		// Bumping its key points the slot at the survivor and frees it.
		for key in [2u64, 4, 6] {
			chain.bump(key);
			chain.check();
		}
		assert_eq!(forwarders(&chain), 0);
	}

	/// The trigger: with factor 2, a halving runs on the access that brings
	/// the count since the last one to 2 x len.
	#[test]
	fn the_trigger_halves_after_factor_times_len_accesses() {
		let mut chain = BoundaryChain::with_decay(2);

		chain.insert(1, 10, 0, Tier::Fast); // access 1, len 0 -> period 2
		chain.insert(2, 10, 0, Tier::Fast); // access 2 >= 2 x 1: halve (on 1 key)
		assert_eq!(chain.decays(), 1);

		for _ in 0..3 { chain.bump(1); } // accesses 1..3 of period 2 x 2 = 4
		assert_eq!(chain.decays(), 1);
		assert_eq!(chain.get(1).unwrap().freq, 4);

		chain.bump(1); // access 4: halve 4 -> 2 first, then bump to 3
		assert_eq!(chain.decays(), 2);
		assert_eq!(chain.get(1).unwrap().freq, 3);
		assert_eq!(chain.get(2).unwrap().freq, 1);
		chain.check();
	}
}

/// Test builds: the order with decay, kept the obvious way -- a `Vec` of
/// `(key, count, tier, size, dram_resident)`, front first, O(n) per call. A
/// key reaching a count goes after every key already at or below it; a
/// demotion flips a tier in place; `set_tier` moves a key to the newest end of
/// its count; a halving rewrites the counts and keeps the order. The access
/// counter and the trigger are `BoundaryChain`'s rule, restated. Its methods
/// are `LfuChain`'s, so the stack tests can run a whole stack over it.
/// Payloads carry no stamp (`ts` 0).
#[cfg(test)]
pub(crate) mod reference {
	use super::*;

	type Entry = (HashedKey, u32, Tier, ObjectSize, u8);

	#[derive(Default)]
	pub(crate) struct Reference {
		pub(crate) order: Vec<Entry>,
		factor: u64,
		since: u64,
		pub(crate) decays: u64,
		pub(crate) triggered: u64,
	}

	fn payload(e: &Entry) -> NodePayload {
		NodePayload { size: e.3, freq: e.1, ts: 0, queue: 0, tier: Some(e.2), dram_resident: e.4 }
	}

	impl Reference {
		pub(crate) fn with_decay(factor: u64) -> Self {
			Reference { factor, ..Self::default() }
		}

		fn pos(&self, key: HashedKey) -> Option<usize> {
			self.order.iter().position(|e| e.0 == key)
		}

		fn place(&mut self, e: Entry) {
			let at = self.order.iter().position(|x| x.1 > e.1).unwrap_or(self.order.len());
			self.order.insert(at, e);
		}

		fn access(&mut self) {
			if self.factor == 0 { return; }
			self.since += 1;
			if self.since >= self.factor.saturating_mul(self.order.len().max(1) as u64) {
				self.since = 0;
				self.triggered += 1;
				self.decay();
			}
		}

		pub(crate) fn decay(&mut self) {
			for e in &mut self.order { e.1 -= e.1 / 2; }
			self.decays += 1;
		}

		pub(crate) fn decays(&self) -> u64 { self.decays }
		pub(crate) fn len(&self) -> usize { self.order.len() }
		pub(crate) fn fast_len(&self) -> usize { self.order.iter().filter(|e| e.2 == Tier::Fast).count() }
		pub(crate) fn slow_len(&self) -> usize { self.order.iter().filter(|e| e.2 == Tier::Slow).count() }
		pub(crate) fn contains(&self, key: HashedKey) -> bool { self.pos(key).is_some() }
		pub(crate) fn get(&self, key: HashedKey) -> Option<NodePayload> { self.pos(key).map(|i| payload(&self.order[i])) }

		pub(crate) fn insert(&mut self, key: HashedKey, size: ObjectSize, dram_resident: u8, tier: Tier) {
			if self.contains(key) { return; }
			self.access();
			self.place((key, 1, tier, size, dram_resident));
		}

		pub(crate) fn bump(&mut self, key: HashedKey) -> u32 {
			if !self.contains(key) { return 0; }
			self.access();
			let mut e = self.order.remove(self.pos(key).unwrap());
			e.1 = e.1.saturating_add(1);
			self.place(e);
			e.1
		}

		pub(crate) fn min_with_count(&self, tier: Tier) -> Option<(HashedKey, u32)> {
			self.order.iter().find(|e| e.2 == tier).map(|e| (e.0, e.1))
		}

		pub(crate) fn min_count(&self, tier: Tier) -> Option<u32> {
			self.min_with_count(tier).map(|(_, count)| count)
		}

		pub(crate) fn min_over_both_tiers(&self) -> Option<(HashedKey, u32, Tier)> {
			self.order.first().map(|e| (e.0, e.1, e.2))
		}

		pub(crate) fn remove(&mut self, key: HashedKey) -> Option<NodePayload> {
			let e = self.order.remove(self.pos(key)?);
			Some(payload(&e))
		}

		pub(crate) fn set_tier(&mut self, key: HashedKey, tier: Tier) {
			let Some(i) = self.pos(key) else { return };
			if self.order[i].2 == tier { return; }
			let mut e = self.order.remove(i);
			e.2 = tier;
			self.place(e);
		}

		pub(crate) fn demote_min_fast(&mut self) -> Option<(HashedKey, NodePayload)> {
			let i = self.order.iter().position(|e| e.2 == Tier::Fast)?;
			self.order[i].2 = Tier::Slow;
			Some((self.order[i].0, payload(&self.order[i])))
		}

		pub(crate) fn resize(&mut self, key: HashedKey, size: ObjectSize, dram_resident: u8) {
			if let Some(i) = self.pos(key) { self.order[i].3 = size; self.order[i].4 = dram_resident; }
		}

		pub(crate) fn clear(&mut self) {
			self.order.clear();
			self.since = 0;
			self.decays = 0;
		}

		pub(crate) fn allocated_bytes(&self) -> u64 { 0 }
	}
}

/// Micro-benchmark, the cpbl bench's replay through this chain: a Twitter v2
/// trace's keys, `DefaultHasher`'d to `HashedKey`; per record `get`, then
/// `bump` on a hit and `insert` (fast) on first sight. Ignored by default; run
/// with `PAPER_BUMP_TRACE=<cluster.bin> PAPER_BUMP_LIMIT=<records> cargo test
/// --release -- --ignored boundary_bump_cost_on_a_trace --nocapture`, and
/// `PAPER_LFU_DECAY=<k>` to halve; the last line then reports the halvings
/// and the time spent in them (included in ns/record).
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
			"BOUNDARYBENCH total records={} inserts={} keys={} ns/record={:.1} secs={:.2} buckets={} allocated_bytes={} decay_factor={} decays={} decay_ms_total={:.3} decay_ms_max={:.3} buckets_allocated={}",
			keys.len(),
			inserts,
			chain.len(),
			total.as_nanos() as f64 / keys.len() as f64,
			total.as_secs_f64(),
			live_buckets,
			chain.allocated_bytes(),
			chain.decay_factor,
			chain.decays(),
			chain.decay_nanos as f64 / 1e6,
			chain.decay_max_nanos as f64 / 1e6,
			chain.buckets.len(),
		);
	}
}
