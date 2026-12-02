/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! [`FreqBuckets`] -- the count -> bucket index under `ArenaFrequencyChain`, in
//! place of its two `BTreeMap<u32, Bucket>`s.
//!
//! # Why
//!
//! A gdb profile of the exact-LFU policy worker on cluster7 (2026-11-26) put 19%
//! of its time in `BTreeMap` find / insert / remove of the count bucket, at about
//! 350 ns per event against about 160 for exact LRU, and with event batching on
//! the worker still fell up to 52 s behind the clients. On a skewed trace the
//! hottest keys each sit alone at a count no other key has, so a hit on one
//! empties one bucket and creates the next: a descent to find the old bucket,
//! one to delete it, one to look for the new one and one to insert it, on
//! every such hit.
//!
//! # What
//!
//! Two pieces, each O(1) in the number of distinct counts `D`:
//!
//! * [`CountTable`]: linear probing, Fibonacci-hashed, at most half full, with
//!   backward-shift deletion -- no tombstones, so bucket churn never degrades
//!   it the way it doubles a hashbrown table.
//! * [`CountSet`]: a five-level 64-ary presence bitmap over the counts present,
//!   its words kept in `CountTable`s. It answers "the smallest count above c"
//!   in at most five probes up and five down, and is asked that only when the
//!   MINIMUM bucket goes away; the minimum itself is cached.
//!
//! [`FreqBuckets::rename_up_one`] is the hot-key case: a key alone at count `c`
//! with nothing at `c + 1` keeps its bucket, re-keyed to `c + 1`. No count lies
//! between `c` and `c + 1`, so the order is unchanged by construction, and the
//! bitmap update is one bit flip in one word unless `c + 1` starts a new word.
//!
//! The table and the bitmap words are plain `Vec`s -- on `crate::Hybrid` under
//! `eviction_stacks_pmem`, as the slab and the index are -- allocated at exactly
//! their capacity, so [`FreqBuckets::allocated_bytes`] is exact and needs no
//! meter. `clear` frees them, as `BTreeMap::clear` freed its nodes. Neither
//! shrinks otherwise: capacity follows the peak `D`, which is at most
//! `sqrt(2N)` after `N` touches.

use std::mem::size_of;

#[cfg(not(feature = "eviction_stacks_pmem"))]
type TableVec<T> = Vec<T>;
#[cfg(feature = "eviction_stacks_pmem")]
type TableVec<T> = Vec<T, crate::Hybrid>;

#[cfg(not(feature = "eviction_stacks_pmem"))]
fn empty_table<T>() -> TableVec<T> {
	Vec::new()
}

#[cfg(feature = "eviction_stacks_pmem")]
fn empty_table<T>() -> TableVec<T> {
	Vec::new_in(crate::Hybrid)
}

#[cfg(not(feature = "eviction_stacks_pmem"))]
fn filled_table<T: Copy>(len: usize, fill: T) -> TableVec<T> {
	vec![fill; len]
}

#[cfg(feature = "eviction_stacks_pmem")]
fn filled_table<T: Copy>(len: usize, fill: T) -> TableVec<T> {
	let mut table = Vec::with_capacity_in(len, crate::Hybrid);
	table.resize(len, fill);
	table
}

/// Fibonacci hashing: the HIGH bits of `count * 2^64 / phi`. Consecutive
/// counts -- the common case, a dense run of low counts -- land far apart.
const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

const MIN_CAPACITY: usize = 2;

#[derive(Clone, Copy)]
struct Entry<V> {
	key: u32,
	full: bool,
	value: V,
}

/// `u32 -> V` by linear probing, at most half full, backward-shift deletion.
///
/// Occupancy is a flag rather than a reserved key because every `u32` is a
/// legal count (0 on the recency face, `u32::MAX` at saturation), and rather
/// than a reserved VALUE because a bucket is transiently empty between the
/// unlink that empties it and the `remove` that drops it.
pub(super) struct CountTable<V: Copy> {
	entries: TableVec<Entry<V>>,

	/// `64 - log2(entries.len())`. Meaningless, and never used, while
	/// `entries` is empty.
	shift: u32,

	len: usize,

	/// What an empty entry's `value` holds. Never read.
	fill: V,
}

impl<V: Copy> CountTable<V> {
	pub(super) fn new(fill: V) -> Self {
		CountTable { entries: empty_table(), shift: 64, len: 0, fill }
	}

	#[inline]
	pub(super) fn len(&self) -> usize {
		self.len
	}

	#[inline]
	pub(super) fn is_empty(&self) -> bool {
		self.len == 0
	}

	#[inline]
	fn home(&self, key: u32) -> usize {
		((key as u64).wrapping_mul(GOLDEN) >> self.shift) as usize
	}

	#[inline]
	fn mask(&self) -> usize {
		self.entries.len() - 1
	}

	/// The entry holding `key`. Terminates because the table is at most half
	/// full, so every probe run ends at an empty entry.
	#[inline]
	fn find(&self, key: u32) -> Option<usize> {
		if self.len == 0 {
			return None;
		}

		let mask = self.mask();
		let mut i = self.home(key);

		loop {
			let entry = &self.entries[i];

			if !entry.full {
				return None;
			}

			if entry.key == key {
				return Some(i);
			}

			i = (i + 1) & mask;
		}
	}

	#[inline]
	pub(super) fn get(&self, key: u32) -> Option<&V> {
		self.find(key).map(|i| &self.entries[i].value)
	}

	#[inline]
	pub(super) fn get_mut(&mut self, key: u32) -> Option<&mut V> {
		let i = self.find(key)?;
		Some(&mut self.entries[i].value)
	}

	#[inline]
	pub(super) fn contains(&self, key: u32) -> bool {
		self.find(key).is_some()
	}

	/// Inserts a key the table does not hold and returns its value.
	pub(super) fn insert_new(&mut self, key: u32, value: V) -> &mut V {
		debug_assert!(self.find(key).is_none(), "count {key} is already in the table");

		if (self.len + 1) * 2 > self.entries.len() {
			self.grow();
		}

		let i = self.place(key, value);
		self.len += 1;

		&mut self.entries[i].value
	}

	/// The value for `key`, inserting `value` first if `key` is absent.
	#[inline]
	pub(super) fn get_or_insert(&mut self, key: u32, value: V) -> &mut V {
		match self.find(key) {
			Some(i) => &mut self.entries[i].value,
			None => self.insert_new(key, value),
		}
	}

	pub(super) fn remove(&mut self, key: u32) -> Option<V> {
		let i = self.find(key)?;
		Some(self.remove_at(i))
	}

	/// Writes a key known to be absent into the first empty entry of its run.
	/// Does not count it.
	fn place(&mut self, key: u32, value: V) -> usize {
		let mask = self.mask();
		let mut i = self.home(key);

		while self.entries[i].full {
			i = (i + 1) & mask;
		}

		self.entries[i] = Entry { key, full: true, value };
		i
	}

	/// Backward-shift deletion. Walking on from the hole, an entry moves back
	/// into it when the hole lies between that entry's home and the entry --
	/// its probe distance is at least the hole's distance -- and the hole moves
	/// to where the entry was. The first empty entry ends the run.
	fn remove_at(&mut self, mut hole: usize) -> V {
		let value = self.entries[hole].value;
		let mask = self.mask();
		let mut j = hole;

		loop {
			j = (j + 1) & mask;
			let entry = self.entries[j];

			if !entry.full {
				break;
			}

			let home = self.home(entry.key);

			if (j.wrapping_sub(home) & mask) >= (j.wrapping_sub(hole) & mask) {
				self.entries[hole] = entry;
				hole = j;
			}
		}

		self.entries[hole].full = false;
		self.len -= 1;

		value
	}

	fn grow(&mut self) {
		let capacity = (self.entries.len() * 2).max(MIN_CAPACITY);
		let empty = Entry { key: 0, full: false, value: self.fill };
		let old = std::mem::replace(&mut self.entries, filled_table(capacity, empty));

		self.shift = 64 - capacity.trailing_zeros();

		for entry in old.iter() {
			if entry.full {
				self.place(entry.key, entry.value);
			}
		}
	}

	/// Frees the entries.
	pub(super) fn clear(&mut self) {
		self.entries = empty_table();
		self.shift = 64;
		self.len = 0;
	}

	pub(super) fn allocated_bytes(&self) -> u64 {
		(self.entries.capacity() * size_of::<Entry<V>>()) as u64
	}

	#[cfg(test)]
	pub(super) fn capacity(&self) -> usize {
		self.entries.len()
	}
}

/// Levels in [`CountSet`]. Level `k` holds one bit per value of `c >> 6k`, in
/// 64-bit words keyed by `c >> 6(k + 1)`. Five levels take a `u32` count down
/// to `c >> 30`, four values, which fit [`CountSet::top`].
const LEVELS: usize = 5;

/// The set of counts present, ordered: a 64-ary presence bitmap whose words
/// live in hash tables, so it costs per word present rather than per count
/// representable.
pub(super) struct CountSet {
	levels: [CountTable<u64>; LEVELS],
	top: u64,
}

impl CountSet {
	fn new() -> Self {
		CountSet { levels: std::array::from_fn(|_| CountTable::new(0)), top: 0 }
	}

	fn insert(&mut self, count: u32) {
		let mut x = count as u64;

		for level in self.levels.iter_mut() {
			let word = level.get_or_insert((x >> 6) as u32, 0);
			let was_empty = *word == 0;

			debug_assert!(*word & (1 << (x & 63)) == 0, "CountSet::insert of a present count");
			*word |= 1 << (x & 63);

			if !was_empty {
				return;
			}

			x >>= 6;
		}

		self.top |= 1 << x;
	}

	fn remove(&mut self, count: u32) {
		let mut x = count as u64;

		for level in self.levels.iter_mut() {
			let key = (x >> 6) as u32;
			let word = level.get_mut(key).expect("CountSet::remove of an absent count");

			debug_assert!(*word & (1 << (x & 63)) != 0, "CountSet::remove of an absent count");
			*word &= !(1 << (x & 63));

			if *word != 0 {
				return;
			}

			level.remove(key);
			x >>= 6;
		}

		self.top &= !(1 << x);
	}

	/// `count` leaves and `count + 1` enters. One probe when they share a
	/// level-0 word, which is 63 times in 64.
	fn step_up(&mut self, count: u32) {
		let next = count + 1;

		if count >> 6 == next >> 6 {
			let word = self.levels[0].get_mut(count >> 6).expect("CountSet::step_up of an absent count");

			debug_assert!(*word & (0b11 << (count & 63)) == 1 << (count & 63), "step_up: count absent or count + 1 present");
			*word ^= 0b11 << (count & 63);
		} else {
			self.insert(next);
			self.remove(count);
		}
	}

	/// The smallest count at or above `from` (which may be `u32::MAX + 1`).
	fn first_at_or_above(&self, from: u64) -> Option<u32> {
		self.find(0, from).map(|count| count as u32)
	}

	/// The smallest element at or above `x` at level `k`, whose elements are
	/// `c >> 6k`. A level-`k + 1` bit is set exactly when the level-`k` word it
	/// stands for is non-empty, so a miss in this word asks the level above for
	/// the next non-empty word and takes that word's lowest bit.
	fn find(&self, k: usize, x: u64) -> Option<u64> {
		if k == LEVELS {
			if x >= 64 {
				return None;
			}

			let m = self.top & (!0u64 << x);
			return (m != 0).then(|| m.trailing_zeros() as u64);
		}

		if x >= 1u64 << (32 - 6 * k) {
			return None;
		}

		if let Some(&word) = self.levels[k].get((x >> 6) as u32) {
			let m = word & (!0u64 << (x & 63));

			if m != 0 {
				return Some((x & !63) | m.trailing_zeros() as u64);
			}
		}

		let next_word = self.find(k + 1, (x >> 6) + 1)?;
		let word = *self.levels[k]
			.get(next_word as u32)
			.expect("a set bit one level up means a non-empty word here");

		Some((next_word << 6) | word.trailing_zeros() as u64)
	}

	fn clear(&mut self) {
		for level in self.levels.iter_mut() {
			level.clear();
		}

		self.top = 0;
	}

	fn allocated_bytes(&self) -> u64 {
		self.levels.iter().map(CountTable::allocated_bytes).sum()
	}
}

/// count -> bucket, with the minimum count in O(1) and the next count up from
/// any count in O(1) (at most ten probes into tables of size O(D / 64^k)).
pub(super) struct FreqBuckets<V: Copy> {
	table: CountTable<V>,
	present: CountSet,

	/// The smallest count present. Meaningless while `table` is empty.
	min: u32,
}

impl<V: Copy> FreqBuckets<V> {
	pub(super) fn new(fill: V) -> Self {
		FreqBuckets { table: CountTable::new(fill), present: CountSet::new(), min: 0 }
	}

	#[inline]
	pub(super) fn len(&self) -> usize {
		self.table.len()
	}

	#[inline]
	pub(super) fn is_empty(&self) -> bool {
		self.table.is_empty()
	}

	#[inline]
	pub(super) fn get(&self, count: u32) -> Option<&V> {
		self.table.get(count)
	}

	#[inline]
	pub(super) fn get_mut(&mut self, count: u32) -> Option<&mut V> {
		self.table.get_mut(count)
	}

	#[inline]
	pub(super) fn contains(&self, count: u32) -> bool {
		self.table.contains(count)
	}

	/// Adds a bucket at a count that has none.
	pub(super) fn insert(&mut self, count: u32, value: V) {
		if self.table.is_empty() || count < self.min {
			self.min = count;
		}

		self.table.insert_new(count, value);
		self.present.insert(count);
	}

	pub(super) fn remove(&mut self, count: u32) -> Option<V> {
		let value = self.table.remove(count)?;
		self.present.remove(count);

		if count == self.min && !self.table.is_empty() {
			self.min = self
				.present
				.first_at_or_above(count as u64 + 1)
				.expect("a non-empty set has a count above the minimum it lost");
		}

		Some(value)
	}

	/// The lowest count and its bucket.
	#[inline]
	pub(super) fn first(&self) -> Option<(u32, &V)> {
		if self.table.is_empty() {
			return None;
		}

		Some((self.min, self.table.get(self.min).expect("the cached minimum is present")))
	}

	#[inline]
	pub(super) fn first_key(&self) -> Option<u32> {
		(!self.table.is_empty()).then_some(self.min)
	}

	/// Re-keys the bucket at `count` to `count + 1`, which must have none, and
	/// returns it. `count` must be below `u32::MAX`.
	pub(super) fn rename_up_one(&mut self, count: u32) -> &mut V {
		debug_assert!(count < u32::MAX, "rename_up_one at the u32 cap");
		debug_assert!(!self.table.contains(count + 1), "rename_up_one onto a present count");

		let value = self.table.remove(count).expect("rename_up_one of an absent count");
		self.present.step_up(count);

		if self.min == count {
			self.min = count + 1;
		}

		self.table.insert_new(count + 1, value)
	}

	pub(super) fn clear(&mut self) {
		self.table.clear();
		self.present.clear();
		self.min = 0;
	}

	pub(super) fn allocated_bytes(&self) -> u64 {
		self.table.allocated_bytes() + self.present.allocated_bytes()
	}
}

#[cfg(test)]
mod tests {
	use std::collections::BTreeMap;

	use super::*;

	/// xorshift64*: deterministic, no dependency.
	fn rng(state: &mut u64) -> u64 {
		*state ^= *state >> 12;
		*state ^= *state << 25;
		*state ^= *state >> 27;
		state.wrapping_mul(0x2545_F491_4F6C_DD1D)
	}

	/// A count drawn so the stream exercises every level: dense low counts,
	/// word boundaries, sparse high counts, and both ends of the `u32` range.
	fn count(state: &mut u64) -> u32 {
		match rng(state) % 8 {
			0 | 1 | 2 => (rng(state) % 200) as u32,
			3 => (rng(state) % 70_000) as u32,
			4 => (rng(state) % 64) as u32 * 64 + 63,
			5 => u32::MAX - (rng(state) % 3) as u32,
			6 => (rng(state) % 4) as u32 * (1 << 30),
			_ => rng(state) as u32,
		}
	}

	/// Against `BTreeMap`, op by op: membership, values, length, minimum, and
	/// the next count up from a random point, over a random stream of inserts,
	/// removes, renames and clears.
	#[test]
	fn matches_a_btreemap_on_a_random_stream() {
		for seed in 1..=8u64 {
			let mut state = seed.wrapping_mul(GOLDEN) | 1;
			let mut ours = FreqBuckets::<u64>::new(0);
			let mut model = BTreeMap::<u32, u64>::new();

			for step in 0..60_000u64 {
				match rng(&mut state) % 100 {
					0..=44 => {
						let c = count(&mut state);
						if !model.contains_key(&c) {
							ours.insert(c, step);
							model.insert(c, step);
						}
					},
					45..=79 => {
						let c = match model.keys().nth((rng(&mut state) % (model.len() as u64 + 1)) as usize) {
							Some(&c) => c,
							None => count(&mut state),
						};
						assert_eq!(ours.remove(c), model.remove(&c), "seed {seed} step {step}: remove {c}");
					},
					80..=97 => {
						let candidate = model.keys().nth((rng(&mut state) % (model.len() as u64 + 1)) as usize).copied();
						if let Some(c) = candidate {
							if c < u32::MAX && !model.contains_key(&(c + 1)) {
								let v = model.remove(&c).unwrap();
								model.insert(c + 1, v);
								assert_eq!(*ours.rename_up_one(c), v, "seed {seed} step {step}: rename {c}");
							}
						}
					},
					98 => {
						if let Some((&c, _)) = model.iter().next() {
							*ours.get_mut(c).unwrap() += 1;
							*model.get_mut(&c).unwrap() += 1;
						}
					},
					_ => {
						if rng(&mut state) % 50 == 0 {
							ours.clear();
							model.clear();
						}
					},
				}

				assert_eq!(ours.len(), model.len(), "seed {seed} step {step}: len");
				assert_eq!(ours.first().map(|(c, v)| (c, *v)), model.iter().next().map(|(&c, &v)| (c, v)), "seed {seed} step {step}: first");

				let probe = count(&mut state);
				assert_eq!(ours.contains(probe), model.contains_key(&probe), "seed {seed} step {step}: contains {probe}");
				assert_eq!(ours.get(probe).copied(), model.get(&probe).copied(), "seed {seed} step {step}: get {probe}");
				assert_eq!(
					ours.present.first_at_or_above(probe as u64),
					model.range(probe..).next().map(|(&c, _)| c),
					"seed {seed} step {step}: first at or above {probe}",
				);
			}
		}
	}

	/// The hot-key case on its own: one bucket walked up through two level-0
	/// word boundaries and past the top of a level-1 word, renamed every step.
	#[test]
	fn a_lone_count_renamed_upward_stays_the_minimum() {
		let mut ours = FreqBuckets::<u32>::new(0);
		ours.insert(1, 7);

		for c in 1..5_000u32 {
			assert_eq!(*ours.rename_up_one(c), 7);
			assert_eq!(ours.first(), Some((c + 1, &7)));
			assert_eq!(ours.len(), 1);
		}

		assert_eq!(ours.present.first_at_or_above(0), Some(5_000));
		assert_eq!(ours.present.first_at_or_above(5_001), None);
	}

	/// Churn never grows the table past what its peak population needs: no
	/// tombstones accumulate.
	#[test]
	fn churn_does_not_grow_the_table() {
		let mut ours = FreqBuckets::<u32>::new(0);

		for c in 0..100u32 {
			ours.insert(c, c);
		}

		let capacity = ours.table.capacity();

		for round in 0..10_000u32 {
			let c = round % 100;
			ours.remove(c);
			ours.insert(c, round);
		}

		assert_eq!(ours.table.capacity(), capacity);
		assert_eq!(ours.len(), 100);
	}

	/// The byte count is the entries' capacity and nothing else, and a clear
	/// returns it to zero.
	#[test]
	fn allocated_bytes_follow_capacity_and_clear_frees() {
		let mut ours = FreqBuckets::<u64>::new(0);
		assert_eq!(ours.allocated_bytes(), 0);

		for c in 0..1_000u32 {
			ours.insert(c * 3, c as u64);
		}

		assert!(ours.allocated_bytes() > 0);
		ours.clear();
		assert_eq!(ours.allocated_bytes(), 0);
		assert_eq!(ours.first(), None);
	}
}
