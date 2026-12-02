//! SCRATCH (bp-promoload, rsa): a SET-ASSOCIATIVE, FIXED-SIZE DRAM row table for the stack-driven rows
//! (`crate::row_mover`): `SPLIT_ROW_TABLE=sa` with `SPLIT_ROW_POLICY=stack` and `SPLIT_ROW_DRAM_MB=<MiB>`. Off when
//! unset (the stack's rows in the ordinary hashbrown DRAM table, unchanged). Stack only: with any other row policy
//! `sa` is refused (a `ROWPOLICY refused:` line, and then no row policy at all), as it is for objects that are not
//! 8 bytes or a budget under one line a shard.
//!
//! Per shard, one array of 64-byte lines allocated once from the budget (lines = MiB x 2^20 / 64 / shards), on the
//! shard's counted DRAM allocator, never grown, shrunk or rehashed: 4 ways a line, each a row (the 8-byte key hash
//! and the 8-byte object: the REAL row, not a copy). A key's line is a multiply-shift of its hash (the copy cache's
//! `copy_index_of`), so its address is exact and is prefetched before the shard's lock. A lookup compares the 4
//! keys of that line, then probes the CXL hashbrown table. One byte a line beside it holds the ways' WANTED bits,
//! and one byte the line's hand.
//!
//! The policy worker's stack decides which rows belong in DRAM; the row movers apply its moves, each under the
//! shard's write lock ([`TieredObjectMap::move_row`]):
//! - a demotion of a DRAM row clears its wanted bit LAZILY: the row stays in DRAM until its way is needed
//!   (`lazy_demotions`); a promotion of a lazy row only sets the bit again (`rewanted`);
//! - a promotion of a CXL row takes a free way of its line, else a way whose wanted bit is clear -- that way's row
//!   goes into the CXL table and the promoted row leaves it, all under the one lock (`row_demotions`) -- else all 4
//!   ways are wanted: a CONFLICT, the row stays on CXL (`conflicts`; the distinct keys by a HyperLogLog,
//!   `conflict_keys`);
//! - a new key (the map's insert) takes a free or unwanted way, wanted, else goes to CXL (a conflict too).
//!
//! Removing a row from DRAM clears its way. Nothing is ever rebuilt. The stack's budget is [`SA_STACK_SHARE`] of the
//! ways, the rest spare for conflicts.

use std::{
	mem::MaybeUninit,
	ptr::NonNull,
	sync::OnceLock,
};

use hashbrown::HashTable;

use super::row_policy::RowPolicyKind;
use super::*;
use crate::object::Object;
use crate::row_mover::RowMove;
use crate::{HashedKey, Tier};

/// Ways a line.
pub const SA_WAYS: usize = 4;

/// An empty way's key (a key that hashes to 0 never gets a way: its row stays in the CXL table).
const SA_EMPTY: HashedKey = 0;

/// The stack's budget: this share of the ways.
pub const SA_STACK_SHARE: f64 = 0.85;

/// rs2: the second line's multiplier (independent of `copy_index_of`'s).
const SA_SECOND_MUL: u64 = 0xC2B2_AE3D_27D4_EB4F;

/// rs2: `SPLIT_SA_CHOICES` (1 or 2; unset: 1), read once: the candidate lines a key has.
pub(crate) fn sa_choices_env() -> usize {
	static N: OnceLock<usize> = OnceLock::new();

	*N.get_or_init(|| match std::env::var("SPLIT_SA_CHOICES").ok().map(|v| v.trim().to_owned()).as_deref() {
		None | Some("") | Some("1") => 1,
		Some("2") => 2,
		Some(other) => panic!("SPLIT_SA_CHOICES: 1 or 2, not {other}"),
	})
}

/// rs2: the choices a table of `lines` lines runs: the environment's, and 1 under two lines.
pub(super) fn choices_for(lines: usize) -> usize {
	if lines >= 2 { sa_choices_env() } else { 1 }
}

/// rs2: `key`'s candidate lines of `lines`: the multiply-shift line, and (two choices) a second one from an
/// independent multiplier, moved to the next line when it is the first.
#[inline]
pub(super) fn lines_of(key: HashedKey, lines: usize, choices: usize) -> (usize, Option<usize>) {
	let first = copy_index_of(key, lines);

	if choices < 2 || lines < 2 {
		return (first, None);
	}

	let mut second = ((u128::from(key.wrapping_mul(SA_SECOND_MUL)) * lines as u128) >> 64) as usize;

	if second == first {
		second = if first + 1 == lines { 0 } else { first + 1 };
	}

	(first, Some(second))
}

/// HyperLogLog registers a shard (distinct conflicted keys).
const HLL_BITS: u32 = 10;
const HLL_M: usize = 1 << HLL_BITS;

/// One 64-byte line: [`SA_WAYS`] rows.
#[repr(C, align(64))]
pub(super) struct SaLine<K, V> {
	ways: [SaWay<K, V>; SA_WAYS],
}

/// One way: a row, or nothing ([`SA_EMPTY`]). The object is owned by the way while its key is set.
#[repr(C)]
struct SaWay<K, V> {
	key: HashedKey,
	object: MaybeUninit<Object<K, V>>,
}

/// `SPLIT_ROW_TABLE=sa`, read once (anything else, or unset: the hashbrown table).
pub(crate) fn row_table_env() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();

	*ON.get_or_init(|| std::env::var("SPLIT_ROW_TABLE").is_ok_and(|v| v.trim().eq_ignore_ascii_case("sa")))
}

/// The env-built map's lines a shard of `amount`: `None` unless `SPLIT_ROW_TABLE=sa`; `Some(0)` without a budget.
pub(super) fn sa_lines_env(amount: usize) -> Option<usize> {
	if !row_table_env() {
		return None;
	}

	let mb = std::env::var("SPLIT_ROW_DRAM_MB").ok().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(0.0);

	Some((mb * 1_048_576.0 / 64.0 / amount as f64) as usize)
}

/// The row policy and lines a shard the map runs, given the policy allowed (`rp`) and the SA table asked: on the SA
/// table the stack's rows are [`SA_STACK_SHARE`] of its ways (all shards together) and each shard's cap its ways.
/// Refused -- any policy but `stack`, objects not 8 bytes, no line a shard -- there is no row policy at all.
pub(super) fn sa_for<K, V>(rp: Option<(RowPolicyKind, u64, usize)>, asked: Option<usize>, amount: usize) -> (Option<(RowPolicyKind, u64, usize)>, usize) {
	let Some(lines) = asked else { return (rp, 0) };

	let why = match rp {
		None => Some("SPLIT_ROW_TABLE=sa needs SPLIT_ROW_POLICY=stack (no row policy was allowed)".to_string()),
		Some((kind, _, _)) if kind != RowPolicyKind::Stack => {
			Some(format!("SPLIT_ROW_TABLE=sa supports only SPLIT_ROW_POLICY=stack, not {}", kind.name()))
		},
		Some(_) if core::mem::size_of::<Object<K, V>>() != 8 || core::mem::size_of::<SaLine<K, V>>() != 64 => {
			Some("SPLIT_ROW_TABLE=sa needs 8-byte objects (16-byte rows, 64-byte lines)".to_string())
		},
		Some(_) if lines == 0 => Some("SPLIT_ROW_TABLE=sa: the budget is under one line a shard (SPLIT_ROW_DRAM_MB)".to_string()),
		Some(_) => None,
	};

	if let Some(why) = why {
		eprintln!("ROWPOLICY refused: {why}; lines_per_shard={lines} shards={amount}; no row policy runs");
		return (None, 0);
	}

	let ways = (lines * SA_WAYS * amount) as u64;

	(Some((RowPolicyKind::Stack, (ways as f64 * SA_STACK_SHARE) as u64, lines * SA_WAYS)), lines)
}

/// The `ROWSA on` line, once per process.
pub(super) fn announce_sa<K, V>(map: &TieredObjectMap<K, V>, rows: u64, lines: usize) {
	static SAID: std::sync::Once = std::sync::Once::new();

	SAID.call_once(|| {
		let shards = map.shards.len();
		let bytes = map.shards[0].0.lock.read().sa.as_deref().map_or(0, SaTable::bytes);
		let choices = map.shards[0].0.lock.read().sa.as_deref().map_or(1, |sa| sa.choices);

		eprintln!(
			"ROWSA on: policy=stack lines_per_shard={lines} shards={shards} choices={choices} ways={} line_bytes={} table_bytes={} ({:.2} B/way with the wanted bits, hands and conflict registers; {SA_WAYS} ways of 16-byte rows a 64-byte line, allocated once, never resized) stack_rows={rows} (ways x {SA_STACK_SHARE}: the rest spare for conflicts)",
			lines * SA_WAYS * shards,
			lines * 64 * shards,
			bytes as usize * shards,
			bytes as f64 / (lines * SA_WAYS) as f64,
		);
	});
}

/// One shard's set-associative DRAM rows.
pub(super) struct SaTable<K, V> {
	lines: DramVec<SaLine<K, V>>,
	/// Per line: bits 0-3 the ways' wanted bits (write lock).
	wanted: DramVec<u8>,
	/// Per line: the hand (write lock).
	hands: DramVec<u8>,
	/// Ways holding a row.
	pub(super) len: usize,
	/// rs2: candidate lines a key has (1, or 2 with `SPLIT_SA_CHOICES=2`).
	pub(super) choices: usize,
	/// HyperLogLog registers of the conflicted keys.
	hll: DramVec<u8>,
}

impl<K, V> SaTable<K, V> {
	fn new(dram: &Counted<crate::numa_alloc::DramIndex>, lines: usize, choices: usize) -> Self {
		let mut array = DramVec::with_capacity_in(lines, dram.clone());

		for _ in 0..lines {
			array.push(SaLine { ways: core::array::from_fn(|_| SaWay { key: SA_EMPTY, object: MaybeUninit::uninit() }) });
		}

		let mut wanted = DramVec::with_capacity_in(lines, dram.clone());
		wanted.resize(lines, 0);

		let mut hands = DramVec::with_capacity_in(lines, dram.clone());
		hands.resize(lines, 0);

		let mut hll = DramVec::with_capacity_in(HLL_M, dram.clone());
		hll.resize(HLL_M, 0);

		SaTable { lines: array, wanted, hands, len: 0, choices: if lines >= 2 { choices.clamp(1, 2) } else { 1 }, hll }
	}

	/// The first line's address (fixed for the table's life).
	pub(super) fn base(&self) -> usize {
		self.lines.as_ptr() as usize
	}

	pub(super) fn line_count(&self) -> usize {
		self.lines.len()
	}

	#[inline]
	#[allow(dead_code, reason = "rs2: placement goes by `lines_of`")]
	pub(super) fn line_of(&self, key: HashedKey) -> usize {
		copy_index_of(key, self.lines.len())
	}

	/// `key`'s line and way, if a way of its candidate lines holds it.
	#[inline]
	pub(super) fn find(&self, key: HashedKey) -> Option<(usize, usize)> {
		self.find_probe(key).0
	}

	/// rs2: `find`, and whether it read the second line (the first did not hold the key).
	#[inline]
	pub(super) fn find_probe(&self, key: HashedKey) -> (Option<(usize, usize)>, bool) {
		if key == SA_EMPTY {
			return (None, false);
		}

		let (first, second) = lines_of(key, self.lines.len(), self.choices);

		if let Some(way) = self.lines[first].ways.iter().position(|way| way.key == key) {
			return (Some((first, way)), false);
		}

		let Some(second) = second else { return (None, false) };

		(self.lines[second].ways.iter().position(|way| way.key == key).map(|way| (second, way)), true)
	}

	#[inline]
	fn key(&self, line: usize, way: usize) -> HashedKey {
		self.lines[line].ways[way].key
	}

	#[inline]
	pub(super) fn object(&self, line: usize, way: usize) -> &Object<K, V> {
		debug_assert!(self.key(line, way) != SA_EMPTY);
		// SAFETY: a way's object is initialised exactly while its key is set (`put`, `take`).
		unsafe { self.lines[line].ways[way].object.assume_init_ref() }
	}

	#[inline]
	fn object_mut(&mut self, line: usize, way: usize) -> &mut Object<K, V> {
		debug_assert!(self.key(line, way) != SA_EMPTY);
		// SAFETY: as `object`.
		unsafe { self.lines[line].ways[way].object.assume_init_mut() }
	}

	pub(super) fn object_ptr(&mut self, line: usize, way: usize) -> NonNull<Object<K, V>> {
		NonNull::from(self.object_mut(line, way))
	}

	fn free_way(&self, line: usize) -> Option<usize> {
		self.lines[line].ways.iter().position(|way| way.key == SA_EMPTY)
	}

	pub(super) fn is_wanted(&self, line: usize, way: usize) -> bool {
		self.wanted[line] & (1 << way) != 0
	}

	fn set_wanted(&mut self, line: usize, way: usize, on: bool) {
		match on {
			true => self.wanted[line] |= 1 << way,
			false => self.wanted[line] &= !(1 << way),
		}
	}

	/// The row out of way `way`: the way empty, its bit clear.
	fn take(&mut self, line: usize, way: usize) -> Row<K, V> {
		let slot = &mut self.lines[line].ways[way];
		let key = slot.key;

		debug_assert!(key != SA_EMPTY);
		slot.key = SA_EMPTY;

		// SAFETY: set until just now (`put`); the way no longer names it, so it is read out once.
		let object = unsafe { slot.object.assume_init_read() };

		self.set_wanted(line, way, false);
		self.len -= 1;

		(key, object)
	}

	/// `row` into the empty way `way`, wanted.
	fn put(&mut self, line: usize, way: usize, row: Row<K, V>) {
		let slot = &mut self.lines[line].ways[way];

		debug_assert!(slot.key == SA_EMPTY && row.0 != SA_EMPTY);
		slot.key = row.0;
		slot.object = MaybeUninit::new(row.1);

		self.set_wanted(line, way, true);
		self.len += 1;
	}

	/// A way of the full line `line` whose wanted bit is clear, from its hand (the hand then past it).
	fn unwanted_way(&mut self, line: usize) -> Option<usize> {
		let hand = self.hands[line] as usize;
		let way = (0..SA_WAYS).map(|i| (hand + i) % SA_WAYS).find(|&way| !self.is_wanted(line, way))?;

		self.hands[line] = ((way + 1) % SA_WAYS) as u8;

		Some(way)
	}

	/// DRAM: the lines, wanted bits, hands and registers.
	pub(super) fn bytes(&self) -> u64 {
		vec_bytes(&self.lines) + vec_bytes(&self.wanted) + vec_bytes(&self.hands) + vec_bytes(&self.hll)
	}

	pub(super) fn for_each(&self, mut f: impl FnMut(HashedKey, &Object<K, V>)) {
		for (line, array) in self.lines.iter().enumerate() {
			for (way, slot) in array.ways.iter().enumerate() {
				if slot.key != SA_EMPTY {
					f(slot.key, self.object(line, way));
				}
			}
		}
	}

	pub(super) fn first_key(&self) -> Option<HashedKey> {
		self.lines.iter().flat_map(|line| line.ways.iter()).map(|way| way.key).find(|&key| key != SA_EMPTY)
	}

	/// Ways holding a row the stack wants (the rest are free or lazily demoted).
	pub(super) fn wanted_count(&self) -> u64 {
		self.wanted.iter().map(|bits| u64::from(bits.count_ones())).sum()
	}

	/// Every row out, each object shown to `f` and dropped; bits, hands and registers cleared (the lines kept).
	pub(super) fn clear_with(&mut self, mut f: impl FnMut(&Object<K, V>)) {
		for line in 0..self.lines.len() {
			for way in 0..SA_WAYS {
				if self.key(line, way) != SA_EMPTY {
					let (_, object) = self.take(line, way);
					f(&object);
				}
			}

			self.hands[line] = 0;
			self.wanted[line] = 0;
		}

		self.hll.iter_mut().for_each(|r| *r = 0);
	}

	/// One more conflicted key.
	fn hll_add(&mut self, key: HashedKey) {
		let mut z = key ^ (key >> 30);
		z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
		z ^= z >> 27;
		z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
		z ^= z >> 31;

		let index = (z >> (64 - HLL_BITS)) as usize;
		let rank = ((z << HLL_BITS) | (1 << (HLL_BITS - 1))).leading_zeros() as u8 + 1;

		if self.hll[index] < rank {
			self.hll[index] = rank;
		}
	}

	pub(super) fn hll(&self) -> &[u8] {
		&self.hll
	}
}

/// HyperLogLog's estimate over `registers` (the union of the shards'), small-range corrected.
pub(super) fn hll_estimate(registers: &[u8]) -> u64 {
	if registers.is_empty() {
		return 0;
	}

	let m = registers.len() as f64;
	let sum: f64 = registers.iter().map(|&r| 2f64.powi(-i32::from(r))).sum();
	let estimate = 0.7213 / (1.0 + 1.079 / m) * m * m / sum;
	let zeros = registers.iter().filter(|&&r| r == 0).count();

	if estimate <= 2.5 * m && zeros > 0 { (m * (m / zeros as f64).ln()).round() as u64 } else { estimate.round() as u64 }
}

impl<K, V> Drop for SaTable<K, V> {
	fn drop(&mut self) {
		for line in self.lines.iter_mut() {
			for way in line.ways.iter_mut() {
				if way.key != SA_EMPTY {
					way.key = SA_EMPTY;
					// SAFETY: initialised while the key was set; dropped once.
					unsafe { way.object.assume_init_drop() };
				}
			}
		}
	}
}

impl<K, V> Shard<K, V> {
	/// The SA table of `lines` lines in place of the hashbrown DRAM table, which stays empty (an empty shard).
	pub(super) fn sa_install(&mut self, lines: usize, choices: usize) {
		debug_assert!(self.fast.is_empty() && self.slow.is_empty());

		let alloc = self.fast.allocator().clone();
		self.fast = HashTable::new_in(alloc);
		self.touched = DramVec::new_in(self.dram.clone());
		self.sa = Some(Box::new(SaTable::new(&self.dram, lines, choices)));
	}

	/// Way `way` of line `line`'s row to the CXL table (an unwanted row swapped out).
	fn sa_evict(&mut self, line: usize, way: usize) {
		let row = self.sa.as_deref_mut().expect("the SA table").take(line, way);

		self.put_slow(row);
		bump(&self.counters.row_demotions);
	}

	/// `key` was wanted in DRAM and its line had no way for it.
	fn sa_conflict(&mut self, key: HashedKey) {
		bump(&self.counters.conflicts);

		if let Some(sa) = self.sa.as_deref_mut() {
			sa.hll_add(key);
		}
	}

	/// The line and way `key` would take: a free way of its first line, else of its second (two choices); else an
	/// unwanted way of its first line, else of its second (that row swapped out to CXL); `None` when every way of
	/// its lines is wanted (a conflict, counted). Rows put in their second line are counted.
	fn sa_way_for(&mut self, key: HashedKey) -> Option<(usize, usize)> {
		let sa = self.sa.as_deref_mut().expect("the SA table");
		let (first, second) = lines_of(key, sa.line_count(), sa.choices);

		if let Some(way) = sa.free_way(first) {
			return Some((first, way));
		}

		if let Some(second) = second {
			if let Some(way) = sa.free_way(second) {
				bump(&self.counters.sa_second_placed);
				return Some((second, way));
			}
		}

		if let Some(way) = sa.unwanted_way(first) {
			self.sa_evict(first, way);
			return Some((first, way));
		}

		if let Some(second) = second {
			if let Some(way) = self.sa.as_deref_mut().expect("the SA table").unwanted_way(second) {
				self.sa_evict(second, way);
				bump(&self.counters.sa_second_placed);
				return Some((second, way));
			}
		}

		self.sa_conflict(key);

		None
	}

	/// A new row (write lock, from the map's insert): a free or unwanted way of its line, else the CXL table.
	pub(super) fn sa_place(&mut self, row: Row<K, V>) {
		let key = row.0;

		if key == SA_EMPTY || self.sa.is_none() {
			return self.put_slow(row);
		}

		match self.sa_way_for(key) {
			Some((line, way)) => self.sa.as_deref_mut().expect("the SA table").put(line, way, row),
			None => self.put_slow(row),
		}
	}

	/// The row movers' move of `key`'s row toward `to` (write lock). To DRAM: a free way, else an unwanted one (its
	/// row to CXL), else a conflict; a DRAM row only gets its wanted bit back. To CXL: the wanted bit cleared (a
	/// lazy demotion), the row left where it is.
	pub(super) fn sa_move(&mut self, key: HashedKey, to: Tier) -> RowMove {
		let sa = self.sa.as_deref_mut().expect("the SA table");

		if let Some((line, way)) = sa.find(key) {
			return match (to, sa.is_wanted(line, way)) {
				(Tier::Fast, true) | (Tier::Slow, false) => RowMove::InPlace,
				(Tier::Fast, false) => {
					sa.set_wanted(line, way, true);
					bump(&self.counters.rewanted);
					RowMove::InPlace
				},
				(Tier::Slow, true) => {
					sa.set_wanted(line, way, false);
					bump(&self.counters.lazy_demotions);
					RowMove::Lazy
				},
			};
		}

		if !self.maybe_slow(key) || self.slow.find(key, eq(key)).is_none() {
			return RowMove::Gone;
		}

		if to == Tier::Slow || key == SA_EMPTY {
			return RowMove::InPlace;
		}

		let Some((line, way)) = self.sa_way_for(key) else { return RowMove::Conflict };
		let row = self.remove_from(Tier::Slow, key).expect("the row found above");

		self.sa.as_deref_mut().expect("the SA table").put(line, way, row);
		bump(&self.counters.row_promotions);

		RowMove::Moved
	}

	/// Removes `key`'s DRAM row, its way cleared.
	pub(super) fn sa_remove(&mut self, key: HashedKey) -> Option<Row<K, V>> {
		let sa = self.sa.as_deref_mut()?;
		let (line, way) = sa.find(key)?;

		Some(sa.take(line, way))
	}

	/// The map's insert of `key` (write lock): a held row's object replaced where it is, else a new row placed.
	pub(super) fn sa_insert(&mut self, key: HashedKey, object: Object<K, V>) -> Option<Object<K, V>> {
		if let Some(sa) = self.sa.as_deref_mut() {
			if let Some((line, way)) = sa.find(key) {
				return Some(std::mem::replace(sa.object_mut(line, way), object));
			}
		}

		if self.maybe_slow(key) {
			if let Some(row) = self.slow.find_mut(key, eq(key)) {
				return Some(std::mem::replace(&mut row.1, object));
			}
		}

		self.sa_place((key, object));

		None
	}

	/// Where `key`'s row is for the stack: a DRAM row it demoted lazily counts as CXL.
	pub(super) fn sa_logical(&self, key: HashedKey) -> Option<Tier> {
		if let Some(sa) = self.sa.as_deref() {
			if let Some((line, way)) = sa.find(key) {
				return Some(if sa.is_wanted(line, way) { Tier::Fast } else { Tier::Slow });
			}
		}

		self.find(key).map(|(tier, _)| tier)
	}
}

impl<K, V> TieredObjectMap<K, V> {
	/// `amount` shards under `config` with the stack-driven row policy on a set-associative DRAM table of `lines`
	/// lines a shard (refused as the environment's would be, `kind` other than `stack` included). No copy cache.
	pub fn with_row_table_sa(amount: usize, config: SplitConfig, kind: RowPolicyKind, lines: usize) -> Self {
		Self::with_parts(amount, config, 0, Some((kind, (lines * SA_WAYS * amount).max(1) as u64)), false, Some(lines), None)
	}

	/// rs2: `with_row_table_sa` with `choices` candidate lines a key (1 or 2; 1 under two lines), whatever the
	/// environment says (the tables are empty: their choices are set before any row).
	pub fn with_row_table_sa_choices(amount: usize, config: SplitConfig, kind: RowPolicyKind, lines: usize, choices: usize) -> Self {
		let mut map = Self::with_row_table_sa(amount, config, kind, lines);

		if map.sa_lines != 0 {
			let choices = if map.sa_lines >= 2 { choices.clamp(1, 2) } else { 1 };
			map.sa_choices = choices;

			for slot in map.shards.iter_mut() {
				if let Some(sa) = slot.0.lock.get_mut().sa.as_deref_mut() {
					debug_assert!(sa.len == 0);
					sa.choices = choices;
				}
			}
		}

		map
	}

	/// Lines a shard of the SA table (0: none).
	pub fn row_sa_lines(&self) -> usize {
		self.sa_lines
	}

	/// rs2: candidate lines a key has in the SA table (1 or 2).
	pub fn row_sa_choices(&self) -> usize {
		self.sa_choices
	}

	/// The stack's DRAM row table, for its `ROWSTACK` line: the SA geometry and the stack's share, or `hashbrown`.
	pub fn row_table_note(&self) -> String {
		// rf14: the fixed F14 table's geometry and the stack's share.
		if self.rf_chunks != 0 {
			let capacity = self.rf_chunks * super::f14::MAX_FILL;
			return format!("f14_chunks_per_shard={} f14_capacity={} stack_rows=capacity_x_{}", self.rf_chunks, capacity * self.shards.len(), super::row_f14::fill());
		}

		match self.sa_lines {
			0 => "hashbrown".to_string(),
			lines => format!("sa_lines_per_shard={lines} sa_ways={} stack_rows=ways_x_{SA_STACK_SHARE} sa_choices={}", lines * SA_WAYS * self.shards.len(), self.sa_choices),
		}
	}

	/// Where `key`'s row is for the stack (`Shard::sa_logical`; the table it is in without the SA table).
	pub fn row_logical(&self, key: &HashedKey) -> Option<Tier> {
		self.shard(*key).read().sa_logical(*key)
	}
}

#[cfg(test)]
mod tests {
	use std::sync::{
		Arc,
		atomic::{AtomicBool, Ordering},
	};

	use super::*;

	type Map = TieredObjectMap<u64, crate::TieredBuffer>;

	const LEN: usize = 64;

	fn key(i: u64) -> HashedKey {
		i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1
	}

	fn keyed(k: u64, version: u64, tier: Tier) -> Object<u64, crate::TieredBuffer> {
		let mut bytes = [0u8; LEN];
		bytes[..8].copy_from_slice(&k.to_le_bytes());
		bytes[8..16].copy_from_slice(&version.to_le_bytes());
		Object::new_in(k, &bytes, tier, None)
	}

	fn read_back(map: &Map, k: u64) -> Option<(u64, u64)> {
		map.get_ref(&k).map(|object| {
			let bytes = object.bytes();
			let bytes: &[u8] = &bytes[..];
			(u64::from_le_bytes(bytes[..8].try_into().unwrap()), u64::from_le_bytes(bytes[8..16].try_into().unwrap()))
		})
	}

	fn tier_of(i: u64) -> Tier {
		if i % 3 == 0 { Tier::Slow } else { Tier::Fast }
	}

	fn stack(amount: usize, lines: usize) -> Map {
		Map::with_row_table_sa(amount, SplitConfig::ORIGINAL, RowPolicyKind::Stack, lines)
	}

	/// `count` keys of shard `index` whose DRAM line is `line`.
	fn in_line(map: &Map, index: usize, line: usize, count: usize) -> Vec<HashedKey> {
		let lines = map.row_sa_lines();
		(0..).map(key).filter(|k| map.shard_index(*k) == index && copy_index_of(*k, lines) == line).take(count).collect()
	}

	/// No key in both tables, every key once, the ways counted right, the hashbrown DRAM table empty.
	fn assert_sound(map: &Map, keys: u64) {
		let mut both = 0;
		let mut ways = 0;

		for slot in map.shards.iter() {
			let shard = slot.0.lock.read();
			let sa = shard.sa.as_deref().expect("an SA table");
			let mut held = 0;

			sa.for_each(|k, _| {
				held += 1;
				both += u64::from(shard.slow.find(k, eq(k)).is_some());
			});

			assert_eq!(held, sa.len, "the ways' count");
			assert!(shard.fast.is_empty() && shard.fast.allocation_size() == 0, "the hashbrown DRAM table stays empty");
			ways += held;
		}

		assert_eq!(both, 0, "a key with a row in both tables");

		let audit = map.audit();
		assert_eq!(audit.fast_rows, ways as u64);
		assert_eq!(audit.fast_rows + audit.slow_rows, keys, "{audit:?}");
		assert_eq!(map.len() as u64, keys);
	}

	#[test]
	fn rsa_off_unless_asked_and_stack_only() {
		assert_eq!(Map::with_row_policy(4, SplitConfig::ORIGINAL, RowPolicyKind::Stack, 1000).row_sa_lines(), 0, "the hashbrown table without SA");
		assert!(Map::with_config(4, SplitConfig::ORIGINAL).shards.iter().all(|slot| slot.0.lock.read().sa.is_none()));
		assert_eq!(Map::with_config(4, SplitConfig::ORIGINAL).split_stats().sa_lines, 0);

		for kind in [RowPolicyKind::Lru, RowPolicyKind::Lfu, RowPolicyKind::S3Fifo] {
			let refused = Map::with_row_table_sa(4, SplitConfig::ORIGINAL, kind, 8);
			assert_eq!((refused.row_policy(), refused.row_sa_lines()), (None, 0), "{kind:?}: no row policy at all");
		}

		let none = stack(4, 0);
		assert_eq!((none.row_policy(), none.row_sa_lines()), (None, 0));

		let copy = Map::with_parts(4, SplitConfig { all_cxl: true, ..SplitConfig::ORIGINAL }, 64 * 1024, Some((RowPolicyKind::Stack, 1000)), false, Some(8), None);
		assert_eq!((copy.row_policy(), copy.row_sa_lines()), (None, 0), "the copy cache refuses the policy, so SA too");

		let on = stack(4, 8);
		assert_eq!((on.row_policy(), on.row_sa_lines(), on.row_stack_rows()), (Some(RowPolicyKind::Stack), 8, Some(128 * 85 / 100)));
		assert!(on.row_table_note().starts_with("sa_lines_per_shard=8 sa_ways=128 "), "{}", on.row_table_note());
	}

	#[test]
	fn rsa_every_key_is_findable_and_the_table_never_changes_size() {
		let map = stack(4, 8);
		let dram = map.table_bytes().0;
		let n = 2_000u64;

		for i in 0..n {
			map.insert(key(i), keyed(key(i), 0, tier_of(i)));
		}

		assert_sound(&map, n);

		let mut x = 0x2545_F491_4F6C_DD1Du64;

		for step in 0..60_000u64 {
			x ^= x << 13;
			x ^= x >> 7;
			x ^= x << 17;

			let i = if step % 4 == 0 { x % n } else { x % 100 };

			assert_eq!(read_back(&map, key(i)), Some((key(i), 0)), "key {i}");
			map.move_row(key(i), if x & 3 == 0 { Tier::Slow } else { Tier::Fast });

			if step % 97 == 0 {
				let j = x % n;
				drop(map.take_evict(&key(j)));
				map.insert(key(j), keyed(key(j), 0, tier_of(j)));
			}
		}

		assert_sound(&map, n);
		assert_eq!(map.table_bytes().0, dram, "the DRAM bytes moved");

		for i in 0..n {
			assert!(map.contains_key(&key(i)), "key {i} lost");
		}

		let stats = map.split_stats();

		assert_eq!((stats.row_policy, stats.sa_lines, stats.sa_ways, stats.ways_used), (4, 32, 128, stats.fast_rows));
		assert!(stats.ways_used > 100 && stats.ways_wanted <= stats.ways_used, "{stats:?}");
		assert_eq!(stats.row_rebuilds, 0);
		assert!(stats.row_promotions > 0 && stats.row_demotions > 0 && stats.lazy_demotions > 0 && stats.conflicts > 0, "{stats:?}");
	}

	#[test]
	fn rsa_a_promotion_swaps_out_an_unwanted_row_keeping_every_row_and_the_other_bits() {
		let map = stack(2, 1);
		let k = in_line(&map, 0, 0, 5);
		let wanted = |map: &Map, x: HashedKey| {
			let shard = map.shards[0].0.lock.read();
			let sa = shard.sa.as_deref().unwrap();
			sa.find(x).map(|(l, w)| sa.is_wanted(l, w))
		};

		for &x in &k[..4] {
			map.insert(x, keyed(x, 9, Tier::Fast));
		}

		map.insert(k[4], keyed(k[4], 9, Tier::Fast));
		assert_eq!(map.table_of(&k[4]), Some(Tier::Slow), "the line is full and wanted: a conflict, to CXL");

		assert_eq!(map.move_row(k[2], Tier::Slow), RowMove::Lazy);
		assert_eq!(map.move_row(k[4], Tier::Fast), RowMove::Moved);

		assert_eq!(map.table_of(&k[2]), Some(Tier::Slow), "the unwanted row went to CXL");
		assert_eq!(read_back(&map, k[2]), Some((k[2], 9)), "with its object");
		assert_eq!(wanted(&map, k[4]), Some(true));

		for &x in [k[0], k[1], k[3]].iter() {
			assert_eq!((map.table_of(&x), wanted(&map, x)), (Some(Tier::Fast), Some(true)), "{x:#x} untouched");
		}

		for &x in &k {
			assert_eq!(read_back(&map, x), Some((x, 9)));
		}

		assert_sound(&map, 5);

		let stats = map.split_stats();
		assert_eq!((stats.row_promotions, stats.row_demotions, stats.conflicts, stats.lazy_demotions), (1, 1, 1, 1), "{stats:?}");
	}

	#[test]
	fn rsa_demotions_are_lazy_and_conflicts_are_counted() {
		let map = stack(2, 1);
		let k = in_line(&map, 0, 0, 7);

		for &x in &k[..4] {
			map.insert(x, keyed(x, 0, Tier::Fast));
		}

		map.insert(k[4], keyed(k[4], 0, Tier::Fast));
		assert_eq!(map.table_of(&k[4]), Some(Tier::Slow));

		// A promotion with every way wanted: a conflict, the row stays on CXL.
		assert_eq!(map.move_row(k[4], Tier::Fast), RowMove::Conflict);

		// A demotion is lazy: the row stays in DRAM, unwanted; reads move nothing.
		assert_eq!(map.move_row(k[1], Tier::Slow), RowMove::Lazy);
		assert_eq!((map.table_of(&k[1]), map.row_logical(&k[1])), (Some(Tier::Fast), Some(Tier::Slow)));

		for _ in 0..3 {
			assert_eq!(read_back(&map, k[1]), Some((k[1], 0)));
		}

		assert_eq!(map.table_of(&k[1]), Some(Tier::Fast));

		// Re-wanting a lazy row moves nothing; a second demotion of an unwanted row is in place.
		assert_eq!(map.move_row(k[2], Tier::Slow), RowMove::Lazy);
		assert_eq!(map.move_row(k[2], Tier::Slow), RowMove::InPlace);
		assert_eq!(map.move_row(k[2], Tier::Fast), RowMove::InPlace);
		assert_eq!(map.row_logical(&k[2]), Some(Tier::Fast));

		// A gone key is answered; its way is free for the next new key.
		assert!(map.take_evict(&k[3]).is_some());
		assert_eq!(map.move_row(k[3], Tier::Fast), RowMove::Gone);
		map.insert(k[5], keyed(k[5], 0, Tier::Fast));
		assert_eq!(map.table_of(&k[5]), Some(Tier::Fast));

		let stats = map.split_stats();
		assert_eq!((stats.conflicts, stats.lazy_demotions, stats.rewanted), (2, 2, 1), "{stats:?}");
		assert_eq!(stats.conflict_keys, 1, "one distinct key conflicted");
		assert_sound(&map, 5);
	}

	#[test]
	fn rsa_the_hyperloglog_counts_distinct_keys() {
		let dram = Counted { inner: crate::numa_alloc::DramIndex, bytes: Arc::new(std::sync::atomic::AtomicI64::new(0)) };
		let mut sa: SaTable<u64, crate::TieredBuffer> = SaTable::new(&dram, 1, 1);

		for _ in 0..3 {
			for i in 0..20_000u64 {
				sa.hll_add(key(i));
			}
		}

		let estimate = hll_estimate(sa.hll());
		// m = 1024: a standard error of 3.25%; this allows 3 of them.
		assert!((18_000..=22_000).contains(&estimate), "{estimate}");
		assert_eq!(hll_estimate(&[0u8; HLL_M]), 0);
	}

	#[test]
	fn rsa_clear_and_drop_free_every_object() {
		let map = stack(4, 4);

		for i in 0..300 {
			map.insert(key(i), keyed(key(i), 0, tier_of(i)));
		}

		let cleared = map.clear_counted(|_| 1);
		assert_eq!(cleared.objects, 300);
		assert_sound(&map, 0);

		for i in 0..50 {
			map.insert(key(i), keyed(key(i), 1, Tier::Fast));
		}

		assert_sound(&map, 50);
		assert_eq!(read_back(&map, key(7)), Some((key(7), 1)));
	}

	/// Readers check each read's key and move rows at random (the movers); writers insert, overwrite, remove and
	/// re-insert their own keys. At the end every writer's key reads back its last version and the tables are sound.
	#[test]
	fn rsa_concurrent_reads_writes_and_moves_keep_rows_unique_and_findable() {
		const KEYS: u64 = 512;
		const WRITERS: u64 = 2;

		let map = Arc::new(stack(4, 6));
		let dram = map.table_bytes().0;

		for i in 0..KEYS {
			map.insert(key(i), keyed(key(i), 0, tier_of(i)));
		}

		let stop = Arc::new(AtomicBool::new(false));
		let readers: Vec<_> = (0..4u64)
			.map(|r| {
				let (map, stop) = (map.clone(), stop.clone());

				std::thread::spawn(move || {
					let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ (r + 1);

					while !stop.load(Ordering::Relaxed) {
						x ^= x << 13;
						x ^= x >> 7;
						x ^= x << 17;

						let i = if x & 3 == 0 { x % KEYS } else { (x >> 8) % 64 };

						if let Some((got, _)) = read_back(&map, key(i)) {
							assert_eq!(got, key(i), "a read found another key's object");
						}

						if x & 3 == 1 {
							map.move_row(key(i), if x & 8 == 0 { Tier::Fast } else { Tier::Slow });
						}
					}
				})
			})
			.collect();

		let writers: Vec<_> = (0..WRITERS)
			.map(|w| {
				let map = map.clone();

				std::thread::spawn(move || {
					let mut x = 0xD6E8_FEB8_6659_FD93u64 ^ (w + 1);
					let mut last = vec![0u64; KEYS as usize];

					for step in 0..30_000u64 {
						x ^= x << 13;
						x ^= x >> 7;
						x ^= x << 17;

						let i = (x % (KEYS / WRITERS)) * WRITERS + w;
						let v = step + 1;

						match (x >> 8) % 3 {
							0 => drop(map.insert(key(i), keyed(key(i), v, tier_of(v)))),
							1 => {
								drop(map.take_evict(&key(i)));
								map.insert(key(i), keyed(key(i), v, tier_of(v)));
							},
							_ => {
								assert_eq!(read_back(&map, key(i)).map(|(_, version)| version), Some(last[i as usize]), "the owner reads its own last write");
								continue;
							},
						}

						last[i as usize] = v;
					}

					(w, last)
				})
			})
			.collect();

		let lasts: Vec<_> = writers.into_iter().map(|t| t.join().expect("a writer panicked")).collect();
		stop.store(true, Ordering::Relaxed);

		for reader in readers {
			reader.join().expect("a reader panicked");
		}

		for (w, last) in lasts {
			for i in (w..KEYS).step_by(WRITERS as usize) {
				assert_eq!(read_back(&map, key(i)), Some((key(i), last[i as usize])), "key {i}");
			}
		}

		assert_sound(&map, KEYS);
		assert_eq!(map.table_bytes().0, dram, "the DRAM bytes moved");

		let stats = map.split_stats();
		assert!(stats.row_promotions > 0 && stats.lazy_demotions > 0, "{stats:?}");
	}

	/// rs2: every row in exactly one way, of one of its candidate lines.
	fn assert_one_place(map: &Map) {
		for slot in map.shards.iter() {
			let shard = slot.0.lock.read();
			let sa = shard.sa.as_deref().expect("an SA table");
			let mut seen = std::collections::HashSet::new();

			for line in 0..sa.line_count() {
				for way in 0..SA_WAYS {
					let k = sa.key(line, way);

					if k == SA_EMPTY {
						continue;
					}

					assert!(seen.insert(k), "{k:#x} in two ways");

					let (first, second) = lines_of(k, sa.line_count(), sa.choices);
					assert!(line == first || Some(line) == second, "{k:#x} in line {line}, not one of its lines {first} / {second:?}");
				}
			}
		}
	}

	#[test]
	fn rsa_two_choice_off_by_default_and_the_second_line_differs() {
		assert_eq!(Map::with_row_table_sa_choices(4, SplitConfig::ORIGINAL, RowPolicyKind::Stack, 8, 1).row_sa_choices(), 1);
		assert_eq!(Map::with_row_table_sa_choices(4, SplitConfig::ORIGINAL, RowPolicyKind::Stack, 1, 2).row_sa_choices(), 1, "one line: one choice");

		let map = Map::with_row_table_sa_choices(4, SplitConfig::ORIGINAL, RowPolicyKind::Stack, 8, 2);
		assert_eq!((map.row_sa_choices(), map.split_stats().sa_choices), (2, 2));
		assert!(map.row_table_note().ends_with(" sa_choices=2"), "{}", map.row_table_note());

		for i in 0..10_000 {
			let (first, second) = lines_of(key(i), 8, 2);
			assert!(second.is_some_and(|second| second != first && second < 8));
			assert_eq!(lines_of(key(i), 8, 1), (first, None), "the first line is RSA's");
		}

		// The second line is spread over the lines independently of the first.
		let pairs: std::collections::HashSet<_> = (0..10_000).map(|i| lines_of(key(i), 8, 2)).collect();
		assert_eq!(pairs.len(), 8 * 7, "every (first, second) pair");
	}

	#[test]
	fn rsa_two_choice_every_key_is_findable_and_in_one_place_only() {
		let map = Map::with_row_table_sa_choices(4, SplitConfig::ORIGINAL, RowPolicyKind::Stack, 8, 2);
		let dram = map.table_bytes().0;
		let n = 2_000u64;

		for i in 0..n {
			map.insert(key(i), keyed(key(i), 0, tier_of(i)));
		}

		assert_sound(&map, n);
		assert_one_place(&map);

		let mut x = 0x2545_F491_4F6C_DD1Du64;

		for step in 0..60_000u64 {
			x ^= x << 13;
			x ^= x >> 7;
			x ^= x << 17;

			let i = if step % 4 == 0 { x % n } else { x % 100 };

			assert_eq!(read_back(&map, key(i)), Some((key(i), 0)), "key {i}");
			map.move_row(key(i), if x & 3 == 0 { Tier::Slow } else { Tier::Fast });

			if step % 97 == 0 {
				let j = x % n;
				drop(map.take_evict(&key(j)));
				map.insert(key(j), keyed(key(j), 0, tier_of(j)));
			}
		}

		assert_sound(&map, n);
		assert_one_place(&map);
		assert_eq!(map.table_bytes().0, dram, "the DRAM bytes moved");

		for i in 0..n {
			assert!(map.contains_key(&key(i)), "key {i} lost");
		}

		let stats = map.split_stats();
		assert!(stats.sa_second_placed > 0 && stats.sa_second_hits > 0 && stats.sa_line2_probes >= stats.sa_second_hits, "{stats:?}");
		assert!(stats.row_promotions > 0 && stats.lazy_demotions > 0, "{stats:?}");
	}

	/// rs2: the same keys into the same table, wanted: two choices leave far fewer of them without a way.
	#[test]
	fn rsa_two_choice_has_fewer_conflicts_than_one() {
		let run = |choices| {
			// 4 shards x 64 lines x 4 ways = 1,024 ways; 870 keys (85%: the stack's share).
			let map = Map::with_row_table_sa_choices(4, SplitConfig::ORIGINAL, RowPolicyKind::Stack, 64, choices);

			for i in 0..870 {
				map.insert(key(i), keyed(key(i), 0, Tier::Fast));
			}

			assert_sound(&map, 870);
			assert_one_place(&map);

			let stats = map.split_stats();
			(stats.conflicts, stats.sa_second_placed, stats.ways_used)
		};

		let (one, one_second, one_used) = run(1);
		let (two, two_second, two_used) = run(2);

		assert_eq!(one_second, 0, "one choice: no second line");
		assert!(two_second > 0);
		// Measured: 66 with one choice, 25 with two (first-fit into the second line, no displacement).
		assert!(two * 2 < one, "conflicts: {two} with two choices, {one} with one");
		assert_eq!((one + one_used, two + two_used), (870, 870));
	}

	#[test]
	fn rsa_two_choice_concurrent_reads_writes_and_moves_keep_rows_in_one_place() {
		const KEYS: u64 = 512;

		let map = Arc::new(Map::with_row_table_sa_choices(4, SplitConfig::ORIGINAL, RowPolicyKind::Stack, 6, 2));

		for i in 0..KEYS {
			map.insert(key(i), keyed(key(i), 0, tier_of(i)));
		}

		let stop = Arc::new(AtomicBool::new(false));
		let threads: Vec<_> = (0..4u64)
			.map(|r| {
				let (map, stop) = (map.clone(), stop.clone());

				std::thread::spawn(move || {
					let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ (r + 1);
					let mut steps = 0u64;

					while !stop.load(Ordering::Relaxed) || steps < 20_000 {
						x ^= x << 13;
						x ^= x >> 7;
						x ^= x << 17;
						steps += 1;

						let i = x % KEYS;

						if let Some((got, _)) = read_back(&map, key(i)) {
							assert_eq!(got, key(i), "a read found another key's object");
						}

						match x & 7 {
							0 | 1 => drop(map.move_row(key(i), Tier::Fast)),
							2 => drop(map.move_row(key(i), Tier::Slow)),
							3 if r == 0 => {
								drop(map.take_evict(&key(i)));
								map.insert(key(i), keyed(key(i), 0, tier_of(i)));
							},
							_ => {},
						}

						if steps >= 200_000 {
							break;
						}
					}
				})
			})
			.collect();

		std::thread::sleep(std::time::Duration::from_millis(200));
		stop.store(true, Ordering::Relaxed);

		for thread in threads {
			thread.join().expect("a thread panicked");
		}

		for i in 0..KEYS {
			assert_eq!(read_back(&map, key(i)), Some((key(i), 0)), "key {i}");
		}

		assert_sound(&map, KEYS);
		assert_one_place(&map);
	}
}
