//! SCRATCH (bp-promoload, rf14): a FIXED-SIZE F14 DRAM row table for the stack-driven rows (`crate::row_mover`):
//! `SPLIT_ROW_TABLE=f14` with `SPLIT_ROW_POLICY=stack` and `SPLIT_ROW_DRAM_MB=<MiB>`. Off when unset (the stack's rows
//! in the hashbrown DRAM table, or the set-associative one with `SPLIT_ROW_TABLE=sa`, unchanged). Stack only: with
//! any other row policy `f14` is refused (a `ROWPOLICY refused:` line, and then no row policy at all), as it is for
//! objects that are not 8 bytes or a budget under two chunks a shard.
//!
//! Per shard, the repo's F14 table (`f14`: 128-byte chunks of 12 eight-byte handles with 16-bit tags and overflow
//! counts; a removal gives its counts back, so there are no tombstones) allocated ONCE from the budget -- chunks a
//! shard = the largest prime at most MiB x 2^20 / 128 / shards -- on the shard's counted DRAM allocator, and never
//! grown or shrunk ([`f14::F14Table::fixed_in`]). A shard holds at most chunks x [`f14::MAX_FILL`] rows (its
//! capacity); the stack's budget is `SPLIT_ROW_F14_FILL` (default [`RF_FILL_DEFAULT`]) of all shards' capacity, the
//! slack covering the per-shard spread of its top-N. At equal DRAM F14 holds more rows than the SA table: an
//! 8-byte handle a row (the hash is not stored; a tag match is confirmed by hashing the item's key again) against
//! SA's 16-byte rows, at 10 of 12 slots.
//!
//! A lookup is the F14 find in the DRAM table (the key's home chunk, and its probe path while the chunks it passes
//! overflowed), then the CXL hashbrown table; the home chunk (both lines) is prefetched before the shard lock. The
//! row movers apply the stack's moves under the shard's write lock: a demotion removes the row from the F14 table
//! and files it in the CXL table, eagerly (no markers left, so nothing lazy); a promotion moves it into the F14
//! table if the shard is under its capacity, else the row stays on CXL (`rf_shard_full`). A new key goes to DRAM if
//! the shard has room, else to CXL (`rf_full_new`).

use std::{
	ptr::NonNull,
	sync::{OnceLock, atomic::Ordering},
};

use hashbrown::HashTable;

use super::row_policy::RowPolicyKind;
use super::*;
use crate::object::Object;
use crate::row_mover::RowMove;
use crate::{HashedKey, Tier};

/// The stack's budget by default: this share of the F14 tables' capacity.
pub const RF_FILL_DEFAULT: f64 = 0.95;

/// `SPLIT_ROW_TABLE=f14`, read once.
pub(crate) fn row_table_f14_env() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();

	*ON.get_or_init(|| std::env::var("SPLIT_ROW_TABLE").is_ok_and(|v| v.trim().eq_ignore_ascii_case("f14")))
}

/// `SPLIT_ROW_F14_FILL` in (0, 1], else [`RF_FILL_DEFAULT`]; read once.
pub fn fill() -> f64 {
	static FILL: OnceLock<f64> = OnceLock::new();

	*FILL.get_or_init(|| {
		std::env::var("SPLIT_ROW_F14_FILL").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|f| *f > 0.0 && *f <= 1.0).unwrap_or(RF_FILL_DEFAULT)
	})
}

/// The env-built map's chunks a shard of `amount`: `None` unless `SPLIT_ROW_TABLE=f14`; `Some(0)` without a budget.
pub(super) fn rf_chunks_env(amount: usize) -> Option<usize> {
	if !row_table_f14_env() {
		return None;
	}

	let mb = std::env::var("SPLIT_ROW_DRAM_MB").ok().and_then(|v| v.trim().parse::<f64>().ok()).unwrap_or(0.0);

	Some(f14::prev_prime((mb * 1_048_576.0 / f14::CHUNK_BYTES as f64 / amount as f64) as usize))
}

/// The row policy and chunks a shard the map runs, given the policy allowed (`rp`) and the F14 table asked: the
/// stack's rows are [`fill`] of all shards' capacity, each shard's cap its capacity. Refused -- any policy but
/// `stack`, objects not 8 bytes, under two chunks a shard -- there is no row policy at all.
pub(super) fn rf_for<K, V>(rp: Option<(RowPolicyKind, u64, usize)>, asked: Option<usize>, amount: usize) -> (Option<(RowPolicyKind, u64, usize)>, usize) {
	let Some(chunks) = asked else { return (rp, 0) };

	let why = match rp {
		None => Some("SPLIT_ROW_TABLE=f14 needs SPLIT_ROW_POLICY=stack (no row policy was allowed)".to_string()),
		Some((kind, _, _)) if kind != RowPolicyKind::Stack => Some(format!("SPLIT_ROW_TABLE=f14 supports only SPLIT_ROW_POLICY=stack, not {}", kind.name())),
		Some(_) if core::mem::size_of::<Object<K, V>>() != 8 => Some("SPLIT_ROW_TABLE=f14 needs 8-byte objects (8-byte handles)".to_string()),
		Some(_) if chunks < 2 => Some("SPLIT_ROW_TABLE=f14: the budget is under two chunks a shard (SPLIT_ROW_DRAM_MB)".to_string()),
		Some(_) => None,
	};

	if let Some(why) = why {
		eprintln!("ROWPOLICY refused: {why}; chunks_per_shard={chunks} shards={amount}; no row policy runs");
		return (None, 0);
	}

	let capacity = chunks * f14::MAX_FILL;
	let rows = ((capacity * amount) as f64 * fill()) as u64;

	(Some((RowPolicyKind::Stack, rows, capacity)), chunks)
}

/// The `ROWF14 on` line, once per process.
pub(super) fn announce_f14<K, V>(map: &TieredObjectMap<K, V>, rows: u64, chunks: usize) {
	static SAID: std::sync::Once = std::sync::Once::new();

	SAID.call_once(|| {
		let shards = map.shards.len();
		let bytes = map.shards[0].0.lock.read().rf.as_deref().map_or(0, F14Rows::bytes);
		let capacity = chunks * f14::MAX_FILL;

		eprintln!(
			"ROWF14 on: policy=stack chunks_per_shard={chunks} shards={shards} capacity={} ({capacity} a shard, {} of {} slots a chunk) table_bytes={} ({:.2} B/row at capacity) stack_rows={rows} (capacity x {}); allocated once, never grown or shrunk; at equal DRAM F14 holds more rows than the SA table (8-byte handles, no stored hash, against 16-byte rows: {:.2} vs 16 B/row)",
			capacity * shards,
			f14::MAX_FILL,
			f14::SLOTS,
			bytes as usize * shards,
			bytes as f64 / capacity as f64,
			fill(),
			f14::CHUNK_BYTES as f64 / f14::MAX_FILL as f64,
		);
	});
}

/// One shard's fixed-size F14 DRAM rows, and the rehash its tag matches are confirmed with.
pub(super) struct F14Rows<K, V> {
	table: f14::F14Table<Object<K, V>, Counted<crate::numa_alloc::DramIndex>>,
	/// Rows it holds at most: chunks x `MAX_FILL`.
	pub(super) cap: usize,
	pub(super) rehash: Option<Rehash<K, V>>,
}

impl<K, V> F14Rows<K, V> {
	fn new(dram: &Counted<crate::numa_alloc::DramIndex>, chunks: usize) -> Self {
		F14Rows { table: f14::F14Table::fixed_in(chunks, dram.clone()), cap: chunks * f14::MAX_FILL, rehash: None }
	}

	pub(super) fn len(&self) -> usize {
		self.table.len()
	}

	pub(super) fn chunk_count(&self) -> usize {
		self.table.chunk_count()
	}

	/// The chunk array's address (fixed for the table's life).
	pub(super) fn base(&self) -> usize {
		self.table.base()
	}

	/// DRAM: the chunk array.
	pub(super) fn bytes(&self) -> u64 {
		self.table.array_layout().map_or(0, |layout| crate::meta::layout_bytes(layout) as u64)
	}

	pub(super) fn for_each(&self, mut f: impl FnMut(HashedKey, &Object<K, V>)) {
		let Some(rk) = self.rehash.as_deref() else { return };

		self.table.for_each(|object| f(rk.rehash(object), object));
	}

	pub(super) fn first_key(&self) -> Option<HashedKey> {
		let rk = self.rehash.as_deref()?;

		self.table.first().map(|object| rk.rehash(object))
	}

	pub(super) fn clear_with(&mut self, f: impl FnMut(&Object<K, V>)) {
		self.table.clear_with(f);
	}

	/// The table's invariants (`F14Table::check`): exact overflow counts, every entry found by its key.
	pub(super) fn check(&self) -> Result<(), String> {
		let Some(rk) = self.rehash.as_deref() else { return if self.table.is_empty() { Ok(()) } else { Err("entries, no rehash".into()) } };

		self.table.check(&|object: &Object<K, V>| rk.rehash(object))
	}
}

impl<K, V> Shard<K, V> {
	/// The fixed F14 DRAM table of `chunks` chunks in place of the hashbrown DRAM table, which stays empty (an empty
	/// shard).
	pub(super) fn rf_install(&mut self, chunks: usize) {
		debug_assert!(self.fast.is_empty() && self.slow.is_empty());

		let alloc = self.fast.allocator().clone();
		self.fast = HashTable::new_in(alloc);
		self.touched = DramVec::new_in(self.dram.clone());
		self.rf = Some(Box::new(F14Rows::new(&self.dram, chunks)));
	}

	/// A lookup's DRAM part (read lock): `key`'s object if the F14 table holds it; `count`: a read's own, which
	/// counts multi-chunk probes and false tag matches.
	#[inline]
	pub(super) fn rf_lookup(&self, key: HashedKey, count: bool) -> Option<&Object<K, V>> {
		let rf = self.rf.as_deref()?;
		// No rehash yet: no entry yet.
		let rk = rf.rehash.as_deref()?;
		let (found, probe) = rf.table.find(key, &|object: &Object<K, V>| rk.rehash(object));

		if count {
			if probe.chunks > 1 {
				bump(&self.counters.rf_multi_probe);
				self.counters.rf_probe_max.fetch_max(u64::from(probe.chunks), Ordering::Relaxed);
			}

			if probe.false_tags != 0 {
				self.counters.rf_false_tags.fetch_add(u64::from(probe.false_tags), Ordering::Relaxed);
			}
		}

		found
	}

	pub(super) fn rf_find_ptr(&mut self, key: HashedKey) -> Option<NonNull<Object<K, V>>> {
		let rf = self.rf.as_deref_mut()?;
		let rk = rf.rehash.clone()?;

		rf.table.find_mut(key, &|object: &Object<K, V>| rk.rehash(object)).map(NonNull::from)
	}

	/// Removes `key`'s DRAM row (no marker left).
	pub(super) fn rf_remove(&mut self, key: HashedKey) -> Option<Row<K, V>> {
		let rf = self.rf.as_deref_mut()?;
		let rk = rf.rehash.clone()?;

		rf.table.remove(key, &|object: &Object<K, V>| rk.rehash(object)).map(|object| (key, object))
	}

	/// `row` into the F14 table if the shard is under its capacity; whether it went.
	fn rf_put(&mut self, row: Row<K, V>) -> Result<(), Row<K, V>> {
		let rf = self.rf.as_deref_mut().expect("the F14 rows");

		if rf.len() >= rf.cap {
			return Err(row);
		}

		let rk = rf.rehash.clone().expect(NO_REHASH);
		let hash = |object: &Object<K, V>| rk.rehash(object);

		// The table never grows: the cap keeps it under MAX_FILL a chunk.
		rf.table.insert(row.0, row.1, &hash);

		Ok(())
	}

	/// A new row (write lock, from the map's insert): DRAM if the shard has room, else the CXL table.
	pub(super) fn rf_place(&mut self, row: Row<K, V>) {
		if let Err(row) = self.rf_put(row) {
			bump(&self.counters.rf_full_new);
			self.put_slow(row);
		}
	}

	/// The row movers' move of `key`'s row toward `to` (write lock). To CXL: out of the F14 table into the CXL one at
	/// once. To DRAM: into the F14 table if the shard has room, else it stays (`RowMove::Full`).
	pub(super) fn rf_move(&mut self, key: HashedKey, to: Tier) -> RowMove {
		if self.rf_lookup(key, false).is_some() {
			if to == Tier::Fast {
				return RowMove::InPlace;
			}

			let row = self.rf_remove(key).expect("the row found above");

			self.put_slow(row);
			bump(&self.counters.row_demotions);

			return RowMove::Moved;
		}

		if !self.maybe_slow(key) || self.slow.find(key, eq(key)).is_none() {
			return RowMove::Gone;
		}

		if to == Tier::Slow {
			return RowMove::InPlace;
		}

		let rf = self.rf.as_deref().expect("the F14 rows");

		if rf.len() >= rf.cap {
			bump(&self.counters.rf_full_promotions);
			return RowMove::Full;
		}

		let row = self.remove_from(Tier::Slow, key).expect("the row found above");

		if self.rf_put(row).is_err() {
			unreachable!("room checked above");
		}

		bump(&self.counters.row_promotions);

		RowMove::Moved
	}

	/// The map's insert of `key` (write lock): a held row's object replaced where it is, else a new row placed.
	pub(super) fn rf_insert(&mut self, key: HashedKey, object: Object<K, V>) -> Option<Object<K, V>> {
		if let Some(mut slot) = self.rf_find_ptr(key) {
			// SAFETY: the write lock is held and neither table changes before the replace.
			return Some(std::mem::replace(unsafe { slot.as_mut() }, object));
		}

		if self.maybe_slow(key) {
			if let Some(row) = self.slow.find_mut(key, eq(key)) {
				return Some(std::mem::replace(&mut row.1, object));
			}
		}

		self.rf_place((key, object));

		None
	}
}

impl<K, V> TieredObjectMap<K, V> {
	/// `amount` shards under `config` with the stack-driven row policy on a fixed F14 DRAM table of `chunks` chunks
	/// a shard (a prime; refused as the environment's would be, `kind` other than `stack` included). No copy cache.
	pub fn with_row_table_f14(amount: usize, config: SplitConfig, kind: RowPolicyKind, chunks: usize) -> Self {
		Self::with_parts(amount, config, 0, Some((kind, (chunks * f14::MAX_FILL * amount).max(1) as u64)), false, None, Some(chunks))
	}

	/// Chunks a shard of the F14 DRAM table (0: none).
	pub fn row_f14_chunks(&self) -> usize {
		self.rf_chunks
	}

	/// Test builds: every shard's F14 table passes `F14Table::check`.
	#[cfg(test)]
	pub(crate) fn rf_check(&self) -> Result<(), String> {
		for (index, slot) in self.shards.iter().enumerate() {
			if let Some(rf) = slot.0.lock.read().rf.as_deref() {
				rf.check().map_err(|e| format!("shard {index}: {e}"))?;
			}
		}

		Ok(())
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

	fn stack(amount: usize, chunks: usize) -> Map {
		Map::with_row_table_f14(amount, SplitConfig::ORIGINAL, RowPolicyKind::Stack, chunks)
	}

	fn in_shard(map: &Map, index: usize, count: usize) -> Vec<HashedKey> {
		(0..).map(key).filter(|k| map.shard_index(*k) == index).take(count).collect()
	}

	/// The F14 tables' chunks (all shards).
	fn chunks(map: &Map) -> Vec<usize> {
		map.shards.iter().map(|slot| slot.0.lock.read().rf.as_deref().map_or(0, F14Rows::chunk_count)).collect()
	}

	/// No key in both tables, every key once, each shard within its capacity, the hashbrown DRAM table empty, and
	/// the F14 invariants (exact overflow counts).
	fn assert_sound(map: &Map, keys: u64) {
		let mut both = 0;
		let mut held = 0;

		for slot in map.shards.iter() {
			let shard = slot.0.lock.read();
			let rf = shard.rf.as_deref().expect("an F14 table");

			rf.for_each(|k, _| both += u64::from(shard.slow.find(k, eq(k)).is_some()));
			assert!(rf.len() <= rf.cap, "{} rows over the cap {}", rf.len(), rf.cap);
			assert!(shard.fast.is_empty() && shard.fast.allocation_size() == 0, "the hashbrown DRAM table stays empty");
			held += rf.len();
		}

		assert_eq!(both, 0, "a key with a row in both tables");
		map.rf_check().expect("the F14 invariants");

		let audit = map.audit();
		assert_eq!(audit.fast_rows, held as u64);
		assert_eq!(audit.fast_rows + audit.slow_rows, keys, "{audit:?}");
		assert_eq!(map.len() as u64, keys);
	}

	#[test]
	fn rf14_off_unless_asked_and_stack_only() {
		assert_eq!(Map::with_row_policy(4, SplitConfig::ORIGINAL, RowPolicyKind::Stack, 1000).row_f14_chunks(), 0);
		assert!(Map::with_config(4, SplitConfig::ORIGINAL).shards.iter().all(|slot| slot.0.lock.read().rf.is_none()));
		assert_eq!(Map::with_config(4, SplitConfig::ORIGINAL).split_stats().rf_chunks, 0);
		assert_eq!(Map::with_row_table_sa(4, SplitConfig::ORIGINAL, RowPolicyKind::Stack, 8).row_f14_chunks(), 0, "SA untouched");

		for kind in [RowPolicyKind::Lru, RowPolicyKind::Lfu, RowPolicyKind::S3Fifo] {
			let refused = Map::with_row_table_f14(4, SplitConfig::ORIGINAL, kind, 7);
			assert_eq!((refused.row_policy(), refused.row_f14_chunks()), (None, 0), "{kind:?}: no row policy at all");
		}

		assert_eq!(stack(4, 1).row_policy(), None, "under two chunks");

		let copy = Map::with_parts(4, SplitConfig { all_cxl: true, ..SplitConfig::ORIGINAL }, 64 * 1024, Some((RowPolicyKind::Stack, 1000)), false, None, Some(7));
		assert_eq!((copy.row_policy(), copy.row_f14_chunks()), (None, 0));

		let on = stack(4, 7);
		assert_eq!((on.row_policy(), on.row_f14_chunks()), (Some(RowPolicyKind::Stack), 7));
		assert_eq!(on.row_stack_rows(), Some((4.0 * 7.0 * 10.0 * fill()) as u64));
		assert!(on.row_table_note().starts_with("f14_chunks_per_shard=7 f14_capacity=280 "), "{}", on.row_table_note());
		assert_eq!(chunks(&on), vec![7; 4], "allocated at once");
		assert!(on.table_bytes().0 >= 4 * 7 * 128);
	}

	#[test]
	fn rf14_the_largest_prime_that_fits() {
		assert_eq!(f14::prev_prime(2048), 2039);
		assert_eq!(f14::prev_prime(512), 509);
		assert_eq!(f14::prev_prime(13), 13);
		assert_eq!(f14::prev_prime(1), 0);
	}

	#[test]
	fn rf14_every_key_is_findable_and_the_table_never_changes() {
		let map = stack(4, 7);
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
		assert_eq!(chunks(&map), vec![7; 4], "the chunk count moved");

		for i in 0..n {
			assert!(map.contains_key(&key(i)), "key {i} lost");
		}

		let stats = map.split_stats();

		assert_eq!((stats.row_policy, stats.rf_chunks, stats.rf_capacity, stats.rf_rows), (4, 28, 280, stats.fast_rows));
		assert!(stats.rf_rows > 250, "the tables fill: {stats:?}");
		assert!(stats.row_promotions > 0 && stats.row_demotions > 0 && stats.rf_shard_full > 0 && stats.rf_full_new > 0, "{stats:?}");
		assert!(stats.rf_multi_probe > 0 && stats.rf_probe_max >= 2, "a full table overflows into its neighbours: {stats:?}");
	}

	#[test]
	fn rf14_demotions_are_eager_and_a_full_shard_refuses_promotions() {
		let map = stack(2, 2);
		let k = in_shard(&map, 0, 30);

		for &x in &k {
			map.insert(x, keyed(x, 5, Tier::Fast));
		}

		// 2 chunks x 10: the first 20 in DRAM, the rest on CXL.
		let in_dram = |map: &Map| k.iter().filter(|x| map.table_of(x) == Some(Tier::Fast)).count();
		assert_eq!(in_dram(&map), 20);
		assert_eq!(map.split_stats().rf_full_new, 10);

		let (hot, cold) = (k[0], k[25]);
		assert_eq!(map.table_of(&cold), Some(Tier::Slow));
		assert_eq!(map.move_row(cold, Tier::Fast), RowMove::Full, "the shard is full");
		assert_eq!(map.table_of(&cold), Some(Tier::Slow));

		// A demotion is eager: out of DRAM at once, which makes room.
		assert_eq!(map.move_row(hot, Tier::Slow), RowMove::Moved);
		assert_eq!(map.table_of(&hot), Some(Tier::Slow));
		assert_eq!(map.move_row(hot, Tier::Slow), RowMove::InPlace);
		assert_eq!(map.move_row(cold, Tier::Fast), RowMove::Moved);
		assert_eq!(map.move_row(cold, Tier::Fast), RowMove::InPlace);
		assert_eq!(map.table_of(&cold), Some(Tier::Fast));

		for &x in &k {
			assert_eq!(read_back(&map, x), Some((x, 5)), "key {x:#x}");
		}

		assert!(map.take_evict(&k[3]).is_some());
		assert_eq!(map.move_row(k[3], Tier::Fast), RowMove::Gone);

		let stats = map.split_stats();
		assert_eq!((stats.row_promotions, stats.row_demotions, stats.rf_shard_full), (1, 1, 1), "{stats:?}");
		assert_sound(&map, 29);
	}

	#[test]
	fn rf14_clear_and_drop_free_every_object() {
		let map = stack(4, 5);

		for i in 0..300 {
			map.insert(key(i), keyed(key(i), 0, tier_of(i)));
		}

		let cleared = map.clear_counted(|_| 1);
		assert_eq!(cleared.objects, 300);
		assert_sound(&map, 0);
		assert_eq!(chunks(&map), vec![5; 4]);

		for i in 0..50 {
			map.insert(key(i), keyed(key(i), 1, Tier::Fast));
		}

		assert_sound(&map, 50);
		assert_eq!(read_back(&map, key(7)), Some((key(7), 1)));
	}

	/// Readers check each read's key and move rows at random (the movers); writers insert, overwrite, remove and
	/// re-insert their own keys. At the end every writer's key reads back its last version, the tables are sound
	/// and the F14 tables kept their size.
	#[test]
	fn rf14_concurrent_reads_writes_and_moves_keep_rows_unique_and_findable() {
		const KEYS: u64 = 512;
		const WRITERS: u64 = 2;

		let map = Arc::new(stack(4, 11));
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
		assert_eq!(chunks(&map), vec![11; 4]);

		let stats = map.split_stats();
		assert!(stats.row_promotions > 0 && stats.row_demotions > 0, "{stats:?}");
	}
}
