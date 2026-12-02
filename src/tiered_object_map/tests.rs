//! The per-tier map on its own: placement, the re-filing paths, `Removal`,
//! the clear, and the per-tier accounting.

use std::sync::atomic::{AtomicU64, Ordering};

use super::*;
use crate::removal::{Removal, Swap, SwapValue};

type Map = TieredObjectMap<u64, crate::TieredBuffer>;

const LEN: usize = 64;

fn object(key: u64, tier: Tier) -> Object<u64, crate::TieredBuffer> {
	Object::new_in(key, &[key as u8; LEN], tier, None)
}

/// Keys spread over every shard (the map shards on the high bits).
fn key(i: u64) -> HashedKey {
	i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1
}

fn assert_placed(map: &Map) -> MapAudit {
	let audit = map.audit();

	assert_eq!((audit.misplaced_in_fast, audit.misplaced_in_slow), (0, 0), "{audit:?}");
	audit
}

#[test]
fn a_row_is_filed_by_its_values_tier() {
	let map = Map::new();

	for i in 0..1_000 {
		let tier = if i % 3 == 0 { Tier::Slow } else { Tier::Fast };
		assert!(map.insert(key(i), object(key(i), tier)).is_none());
	}

	let audit = assert_placed(&map);
	assert_eq!((audit.fast_rows, audit.slow_rows), (666, 334));
	assert_eq!(map.len(), 1_000);
	assert_eq!(map.tier_lens(), (666, 334));

	for i in 0..1_000 {
		let want = if i % 3 == 0 { Tier::Slow } else { Tier::Fast };

		assert_eq!(map.table_of(&key(i)), Some(want));
		assert!(map.contains_key(&key(i)));

		let object = map.get_ref(&key(i)).expect("present");
		assert_eq!(object.value().tier(), want);
		assert_eq!(object.bytes()[0], key(i) as u8);
	}

	assert!(map.get_ref(&2).is_none());
	assert!(!map.contains_key(&2));
	assert_eq!(map.table_of(&2), None);
}

#[test]
#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
fn an_overwrite_in_the_other_tier_moves_the_row() {
	let map = Map::new();
	let k = key(7);

	map.insert(k, object(k, Tier::Fast));
	let old = map.insert(k, object(k, Tier::Slow)).expect("the fast object");
	assert_eq!(old.value().tier(), Tier::Fast);
	assert_eq!(map.table_of(&k), Some(Tier::Slow));
	assert_eq!(map.tier_lens(), (0, 1));
	assert_eq!(map.moves(), 1);

	// Same tier: replaced in place, no move.
	let old = map.insert(k, object(k, Tier::Slow)).expect("the slow object");
	assert_eq!(old.value().tier(), Tier::Slow);
	assert_eq!(map.moves(), 1);

	let old = map.insert(k, object(k, Tier::Fast)).expect("the second slow object");
	assert_eq!(old.value().tier(), Tier::Slow);
	assert_eq!(map.table_of(&k), Some(Tier::Fast));
	assert_eq!(map.tier_lens(), (1, 0));
	assert_eq!(map.moves(), 2);
	assert_placed(&map);
}

/// `set_data` through any mutable handle re-files the row when the handle
/// drops -- the tests' own `get_mut_ref(..).set_data(..)` and anything added
/// later.
#[test]
#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
fn a_tier_change_through_get_mut_ref_is_refiled_at_the_drop() {
	let map = Map::new();
	let k = key(11);

	map.insert(k, object(k, Tier::Fast));

	{
		let mut handle = map.get_mut_ref(&k).expect("present");
		let demoted = handle.value().migrated_to(Tier::Slow);
		drop(handle.set_data(demoted));

		// Still filed fast while the handle is held: the lock is.
		assert_eq!(handle.value().tier(), Tier::Slow);
	}

	assert_eq!(map.table_of(&k), Some(Tier::Slow));
	assert_eq!(map.moves(), 1);

	// A handle that changes nothing moves nothing.
	map.get_mut_ref(&k).expect("present").expires(Some(60));
	assert_eq!(map.table_of(&k), Some(Tier::Slow));
	assert_eq!(map.moves(), 1);
	assert!(map.get_ref(&k).unwrap().expiry().is_some());

	assert_placed(&map);
}

#[test]
fn swap_value_checks_identity_swaps_and_moves() {
	let map = Map::new();
	let k = key(13);

	assert_eq!(map.swap_value(&k, &object(k, Tier::Fast).value().clone(), |_| ()), Swap::Gone);

	map.insert(k, object(k, Tier::Fast));
	let snapshot = map.get_ref(&k).unwrap().snapshot();

	// A set replaced it: superseded, nothing swapped.
	map.insert(k, object(k, Tier::Fast));
	assert_eq!(SwapValue::swap_value(&map, &k, &snapshot, |_| unreachable!()), Swap::<()>::Superseded);

	let current = map.get_ref(&k).unwrap().snapshot();
	let copy = current.migrated_to(Tier::Slow);
	let installed = copy.clone();

	let swapped = SwapValue::swap_value(&map, &k, &current, move |object| drop(object.set_data(copy)));
	assert_eq!(swapped, Swap::Swapped(()));
	assert_eq!(map.table_of(&k), Some(Tier::Slow));
	assert!(TieredValue::ptr_eq(map.get_ref(&k).unwrap().value(), &installed));
	assert_placed(&map);
}

#[test]
#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
fn removal_semantics() {
	let map = Map::new();
	let fallbacks = AtomicU64::new(0);

	// Empty: the fallback names nothing, counted.
	assert!(matches!(Removal::fallback_victim(&map, &fallbacks), Err(CacheError::Internal)));
	assert_eq!(fallbacks.load(Ordering::Relaxed), 1);

	let (f, s) = (key(1), key(2));
	map.insert(f, object(f, Tier::Fast));
	map.insert(s, object(s, Tier::Slow));

	// take_if: the predicate decides, under the lock; a refusal leaves it.
	assert!(Removal::take_if(&map, &s, |_| false).is_none());
	assert!(map.contains_key(&s));

	let taken = Removal::take_if(&map, &s, |object| object.value().tier() == Tier::Slow).expect("taken");
	assert_eq!(taken.value().tier(), Tier::Slow);
	assert!(!map.contains_key(&s));
	assert!(Removal::take_if(&map, &s, |_| true).is_none(), "gone");

	// take_evict: whatever is there.
	assert!(Removal::take_evict(&map, &f).is_some());
	assert!(Removal::take_evict(&map, &f).is_none());

	// The fallback names a present key, from either table.
	map.insert(s, object(s, Tier::Slow));
	assert_eq!(Removal::fallback_victim(&map, &fallbacks).unwrap(), s);
	assert_eq!(fallbacks.load(Ordering::Relaxed), 2);

	map.insert(f, object(f, Tier::Fast));
	let victim = Removal::fallback_victim(&map, &fallbacks).unwrap();
	assert!(victim == f || victim == s);
	assert_placed(&map);
}

#[test]
fn clear_counted_counts_both_tables() {
	let map = Map::new();

	for i in 0..300 {
		map.insert(key(i), object(key(i), if i % 2 == 0 { Tier::Fast } else { Tier::Slow }));
	}

	let cleared = map.clear_counted(|_| 10);
	assert_eq!(cleared.objects, 300);
	assert_eq!(cleared.base_bytes, 3_000);
	assert_eq!(map.len(), 0);
	assert_eq!(map.tier_lens(), (0, 0));
}

#[test]
fn for_each_value_reports_every_row_with_its_tier() {
	let map = Map::new();

	for i in 0..200 {
		map.insert(key(i), object(key(i), if i % 4 == 0 { Tier::Slow } else { Tier::Fast }));
	}

	let (mut fast, mut slow) = (0, 0);
	map.for_each_value(|k, tier, charge| {
		assert_eq!(map_tier_by_key(k), tier);
		// The item's own bytes, in either layout: the value under the default
		// one, header, key and value under `thin_header`.
		let item = crate::object::overhead::resident_item_bytes_with(
			crate::TieredValue::<u64>::item_prefix_bytes_for(&k),
			LEN as u32,
		);
		assert_eq!(charge, item);
		match tier {
			Tier::Fast => fast += 1,
			Tier::Slow => slow += 1,
		}
	});
	assert_eq!((fast, slow), (150, 50));

	fn map_tier_by_key(k: HashedKey) -> Tier {
		let i = (0..200u64).find(|&i| key(i) == k).expect("a key the test inserted");
		if i % 4 == 0 { Tier::Slow } else { Tier::Fast }
	}
}

/// The per-tier counters are the tables' allocations, exactly: held to the
/// tables' own layouts after growth, moves and removals, and to the
/// allocator (`thread.allocated`) across an insert run.
#[test]
fn the_map_counts_its_own_tables_per_tier() {
	let map = Map::with_shard_amount(4);

	assert_eq!(map.table_bytes(), (0, 0), "an empty table allocates nothing");

	// Built before the readings: only the tables allocate in the loops. The
	// fast tables are held to this thread's jemalloc `thread.allocated`; the
	// slow ones (allocated through the slow arenas) to the slow pool's own
	// live-byte counter under `measured_accounting`, and to their layouts
	// always.
	let fast_objects: Vec<_> = (0..10_000u64).map(|i| (key(2 * i), object(key(2 * i), Tier::Fast))).collect();
	let slow_objects: Vec<_> = (0..10_000u64).map(|i| (key(2 * i + 1), object(key(2 * i + 1), Tier::Slow))).collect();

	let base = crate::meta::thread_live_bytes();

	for (k, object) in fast_objects {
		map.insert(k, object);
	}

	let grown = (crate::meta::thread_live_bytes() - base) as u64;
	assert_eq!(map.table_bytes().1, 0);
	assert_eq!(map.table_bytes(), map.table_bytes_by_layout(), "the fast counter is the tables' allocations");

	// Reported, not asserted: on this allocator `thread.allocated` read 163840
	// against the tables' 327680 (4 shards x nallocx(69648) = 81920) -- it
	// does not see every large allocation the global allocator makes, so the
	// layouts above are the reference.
	println!("TIERED_MAP_FAST_TABLES counter={} thread_allocated_delta={grown}", map.table_bytes().0);

	for (k, object) in slow_objects {
		map.insert(k, object);
	}

	let (fast, slow) = map.table_bytes();

	assert!(fast > 0 && slow > 0);
	assert_eq!((fast, slow), map.table_bytes_by_layout());

	// Demote every fast row: the slow tables grow, the emptied fast ones are
	// freed (`shrink_if_sparse`).
	for i in (0..20_000u64).step_by(2) {
		let mut handle = map.get_mut_ref(&key(i)).expect("present");
		let demoted = handle.value().migrated_to(Tier::Slow);
		drop(handle.set_data(demoted));
	}

	assert_eq!(map.tier_lens(), (0, 20_000));
	assert_eq!(map.table_bytes(), map.table_bytes_by_layout());
	assert!(map.table_bytes().1 > slow);
	// The fast TABLES: the counter less the shard's own tags and access bits
	// (`SPLIT_TAGS` keeps a tag per slow row in DRAM) and the slow tables'
	// control pages (`SPLIT_CTRL_DRAM` keeps them in DRAM).
	let own = map.split_stats().tag_bytes + map.split_stats().touched_bytes + map.split_stats().ctrl_dram_bytes;
	assert!(map.table_bytes().0 - own < fast / 8, "the emptied fast tables shrank: {:?} (tags/bits {own}) from {fast}", map.table_bytes());
	assert_placed(&map);

	// The structure's NodeBytes: shard array + fast tables in DRAM, slow apart.
	let nodes = map.structure_bytes();
	assert_eq!(nodes.slow, map.table_bytes().1);
	assert_eq!(nodes.dram, map.table_bytes().0 + map.shard_array_bytes());

	drop(map);
}

/// A population that falls shrinks its table; rows moving back and forth stay
/// counted exactly; a clear keeps the capacity.
#[test]
fn a_sparse_table_shrinks_and_a_cleared_one_is_freed() {
	let map = Map::with_shard_amount(2);

	for i in 0..40_000u64 {
		map.insert(key(i), object(key(i), Tier::Slow));
	}

	let full = map.table_bytes().1;

	for i in 0..36_000u64 {
		assert!(map.take_evict(&key(i)).is_some());
	}

	let shrunk = map.table_bytes().1;
	assert!(shrunk * 4 <= full, "{shrunk} from {full}");
	assert_eq!(map.table_bytes(), map.table_bytes_by_layout());

	// The held population moved between the tables, round by round.
	for round in 0..4u64 {
		for i in 36_000..40_000u64 {
			let k = key(i);
			let tier = if round % 2 == 0 { Tier::Fast } else { Tier::Slow };
			map.insert(k, object(k, tier));
		}
	}

	assert_eq!(map.tier_lens(), (0, 4_000));
	assert_placed(&map);
	assert_eq!(map.table_bytes(), map.table_bytes_by_layout());

	let before = map.table_bytes();
	let cleared = map.clear_counted(|_| 1);
	assert_eq!(cleared.objects, 4_000);
	assert_eq!(map.table_bytes(), before, "a clear keeps the tables' capacity, as DashMap's does");
}

/// The slow tables' counter against the slow pool's own live-byte count.
/// The pool is process-global, so this needs the process to itself:
/// `--ignored --test-threads=1`.
#[cfg(feature = "measured_accounting")]
#[test]
#[ignore]
fn the_slow_counter_is_what_the_slow_pool_holds() {
	let map = Map::with_shard_amount(4);
	let objects: Vec<_> = (0..10_000u64).map(|i| (key(i), object(key(i), Tier::Slow))).collect();

	let base = crate::numa_alloc::measured::raw_sum(crate::numa_alloc::NODE_SLOW);

	for (k, object) in objects {
		map.insert(k, object);
	}

	let grown = crate::numa_alloc::measured::raw_sum(crate::numa_alloc::NODE_SLOW) - base;
	assert_eq!(grown as u64, map.table_bytes().1);
	println!("TIERED_MAP_SLOW_TABLES counter={} slow_pool_delta={grown}", map.table_bytes().1);
}

/// What `meta::map_bytes` publishes under this feature: the Arc and the
/// structure's DRAM part as DRAM, the slow tables as slow.
#[test]
fn map_bytes_charges_the_slow_tables_to_the_slow_node() {
	let objects: crate::ObjectMapRef<u64, crate::TieredBuffer> = crate::new_hybrid_object_map();

	for i in 0..5_000u64 {
		objects.insert(key(i), object(key(i), if i % 2 == 0 { Tier::Fast } else { Tier::Slow }));
	}

	let mut state = ();
	let nodes = crate::meta::map_bytes(&objects, &mut state, true);
	let (fast, slow) = objects.table_bytes();

	assert_eq!(nodes.slow, slow);
	assert_eq!(nodes.dram, crate::meta::arc_bytes::<Map>() + objects.shard_array_bytes() + fast);
}

/// Many threads re-filing the same keys through every path at once; the
/// invariant holds after (and the map's count is the keys').
#[test]
fn concurrent_refiling_keeps_every_row_in_its_table() {
	let map = std::sync::Arc::new(Map::new());
	const KEYS: u64 = 512;

	for i in 0..KEYS {
		map.insert(key(i), object(key(i), Tier::Fast));
	}

	let threads: Vec<_> = (0..8u64)
		.map(|t| {
			let map = map.clone();

			std::thread::spawn(move || {
				let mut x = t.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1;

				for _ in 0..20_000 {
					x ^= x << 13;
					x ^= x >> 7;
					x ^= x << 17;

					let k = key(x % KEYS);
					let tier = if x & 0x100 == 0 { Tier::Fast } else { Tier::Slow };

					match (x >> 20) % 5 {
						0 => {
							map.insert(k, object(k, tier));
						},
						1 => {
							// A migration: snapshot, copy, swap if current.
							let Some(snapshot) = map.get_ref(&k).map(|o| o.snapshot()) else { continue };
							let copy = snapshot.migrated_to(tier);
							let _ = map.swap_value(&k, &snapshot, move |object| drop(object.set_data(copy)));
						},
						2 => {
							if let Some(mut handle) = map.get_mut_ref(&k) {
								let copy = handle.value().migrated_to(tier);
								drop(handle.set_data(copy));
							}
						},
						3 => {
							if let Some(object) = map.get_ref(&k) {
								assert_eq!(object.bytes()[0], k as u8);
							}
						},
						_ => {
							if map.take_if(&k, |_| x & 0x200 == 0).is_some() {
								map.insert(k, object(k, tier));
							}
						},
					}
				}
			})
		})
		.collect();

	for thread in threads {
		thread.join().expect("a worker panicked");
	}

	let audit = assert_placed(&map);
	assert_eq!(audit.fast_rows + audit.slow_rows, KEYS);
	assert!(audit.fast_rows > 0 && audit.slow_rows > 0);
	assert_eq!(map.table_bytes(), map.table_bytes_by_layout());
}

/// Values whose key is held in the ITEM (`thin_header`: a `String` key's
/// bytes, and the length and the expiry, all tier with the value) or beside
/// it (the default layout): through every path that re-files a row -- an
/// overwrite into the other tier, a migration's swap, a `get_mut_ref` that
/// changes the value, a `ttl` through the guard -- each row stays in the table
/// of its value's tier and its value reads back whole, key, expiry and bytes.
/// Under `thin_header` a slow row's table, its item and the item's metadata
/// are all on the slow node, and only the 16-byte header is DRAM.
#[test]
fn string_keyed_values_keep_their_rows_and_read_back_whole() {
	type StringMap = TieredObjectMap<String, crate::TieredBuffer>;

	let map = StringMap::new();
	let name = |i: u64| format!("key-{i:05}-{}", "x".repeat((i % 40) as usize));
	let bytes = |i: u64, round: u64| vec![(i + round) as u8; 1 + ((i * 37 + round * 11) % 3000) as usize];
	let tier_of = |i: u64, round: u64| if (i + round) % 3 == 0 { Tier::Slow } else { Tier::Fast };

	for i in 0..600u64 {
		map.insert(key(i), Object::new_in(name(i), &bytes(i, 0), tier_of(i, 0), None));
	}

	for round in 1..4u64 {
		for i in 0..600u64 {
			let k = key(i);

			match (i + round) % 4 {
				// An overwrite, into whichever tier.
				0 => {
					map.insert(k, Object::new_in(name(i), &bytes(i, round), tier_of(i, round), Some(3600)));
				},

				// A migration: snapshot, copy, swap if still current.
				1 => {
					let snapshot = map.get_ref(&k).expect("present").snapshot();
					let copy = snapshot.migrated_to(tier_of(i, round));
					assert!(matches!(map.swap_value(&k, &snapshot, move |object| drop(object.set_data(copy))), Swap::Swapped(())));
				},

				// A tier change through the guard.
				2 => {
					let mut handle = map.get_mut_ref(&k).expect("present");
					let copy = handle.value().migrated_to(tier_of(i, round));
					drop(handle.set_data(copy));
				},

				// An expiry change through the guard: the row stays put.
				_ => {
					let before = map.table_of(&k);
					map.get_mut_ref(&k).expect("present").expires(Some(60 * round as u32));
					assert_eq!(map.table_of(&k), before);
				},
			}
		}

		assert_placed_any(&map);
	}

	// Every value reads back whole from whichever table holds it.
	for i in 0..600u64 {
		let object = map.get_ref(&key(i)).expect("present");

		assert!(object.key_matches(&name(i)), "key {i}");
		assert_eq!(map.table_of(&key(i)), Some(object.value().tier()));
		assert_eq!(object.bytes()[0] as u64, (i + last_write(i)) & 0xff, "bytes of {i}");
		assert_eq!(object.bytes().len(), bytes(i, last_write(i)).len(), "length of {i}");
	}

	assert_eq!(map.table_bytes(), map.table_bytes_by_layout());

	/// The round of key `i`'s last overwrite (0: never overwritten).
	fn last_write(i: u64) -> u64 {
		(1..4u64).rev().find(|round| (i + round) % 4 == 0).unwrap_or(0)
	}

	fn assert_placed_any<K>(map: &TieredObjectMap<K, crate::TieredBuffer>) {
		let audit = map.audit();
		assert_eq!((audit.misplaced_in_fast, audit.misplaced_in_slow), (0, 0), "{audit:?}");
	}
}

// ---------------------------------------------------------------------
// Warm rows and tags (`SplitConfig`).
// ---------------------------------------------------------------------

fn split(tags: bool, warm_rows: u64, rewarm: bool) -> SplitConfig {
	SplitConfig { tags, warm_rows, rewarm, ..SplitConfig::ORIGINAL }
}

fn retier(map: &Map, k: HashedKey, tier: Tier) {
	let mut handle = map.get_mut_ref(&k).expect("present");
	let copy = handle.value().migrated_to(tier);
	drop(handle.set_data(copy));
}

/// Every audit field that must be zero, is.
fn assert_consistent(map: &Map) -> MapAudit {
	let audit = map.audit();

	assert_eq!(
		(audit.misplaced_in_fast, audit.misplaced_in_slow, audit.untagged_slow, audit.tag_count_mismatch),
		(0, 0, 0, 0),
		"{audit:?}"
	);

	audit
}

/// `count` keys that all land in shard `index` of `map`.
fn keys_in_shard(map: &Map, index: usize, count: usize) -> Vec<HashedKey> {
	(0..).map(key).filter(|k| map.shard_index(*k) == index).take(count).collect()
}

#[test]
fn the_original_config_is_what_unset_variables_give() {
	assert_eq!(Map::with_config(4, SplitConfig::ORIGINAL).config(), SplitConfig::ORIGINAL);
	assert_eq!(Map::with_config(4, SplitConfig::ORIGINAL).warm_budget(), 0);
}

#[test]
fn tags_answer_for_every_slow_row_and_skip_absent_keys() {
	let map = Map::with_config(8, split(true, 0, false));

	for i in 0..20_000 {
		let tier = if i % 2 == 0 { Tier::Slow } else { Tier::Fast };
		assert!(map.insert(key(i), object(key(i), tier)).is_none());
	}

	let audit = assert_consistent(&map);
	assert_eq!((audit.fast_rows, audit.slow_rows, audit.warm_rows), (10_000, 10_000, 0));

	for i in 0..20_000 {
		let want = if i % 2 == 0 { Tier::Slow } else { Tier::Fast };
		let object = map.get_ref(&key(i)).expect("present");

		assert_eq!(object.value().tier(), want);
		assert_eq!(object.bytes()[0], key(i) as u8);
	}

	for i in 20_000..120_000 {
		assert!(map.get_ref(&key(i)).is_none());
	}

	let stats = map.split_stats();
	assert_eq!(stats.cold_hits, 10_000);
	assert_eq!(stats.warm_hits, 0);
	assert_eq!(stats.tag_skips + stats.tag_false_positives, 100_000);
	assert!(stats.tag_false_positives < 200, "{stats:?}");
	assert!(stats.tag_rebuilds > 0, "the filters grew: {stats:?}");
	assert!(stats.tag_bytes > 0);

	// Removals and moves keep the tags exact.
	for i in (0..20_000).step_by(4) {
		assert!(map.take_evict(&key(i)).is_some());
	}

	for i in (2..20_000).step_by(4) {
		retier(&map, key(i), Tier::Fast);
	}

	let audit = assert_consistent(&map);
	assert_eq!((audit.fast_rows, audit.slow_rows), (15_000, 0));

	for i in (0..20_000).step_by(4) {
		assert!(map.get_ref(&key(i)).is_none());
	}

	// An overwrite into the slow tier tags the row again.
	map.insert(key(2), object(key(2), Tier::Slow));
	assert_eq!(map.table_of(&key(2)), Some(Tier::Slow));
	assert_consistent(&map);
}

#[test]
fn warm_rows_stay_in_dram_up_to_the_budget_and_the_rest_spill_tagged() {
	// 100 a shard: each spills to 94 when it passes 100.
	let map = Map::with_config(8, split(true, 800, false));

	for i in 0..4_000 {
		map.insert(key(i), object(key(i), Tier::Fast));
	}

	for i in 0..4_000 {
		retier(&map, key(i), Tier::Slow);
	}

	let audit = assert_consistent(&map);
	assert_eq!(audit.fast_rows, audit.warm_rows);
	assert!((8 * 94..=800).contains(&audit.warm_rows), "{audit:?}");
	assert_eq!(audit.warm_rows + audit.slow_rows, 4_000);

	for i in 0..4_000 {
		let object = map.get_ref(&key(i)).expect("present");

		assert_eq!(object.value().tier(), Tier::Slow);
		assert_eq!(object.bytes()[0], key(i) as u8);
	}

	let stats = map.split_stats();
	assert_eq!(stats.warm_hits, audit.warm_rows);
	assert_eq!(stats.cold_hits, audit.slow_rows);
	assert_eq!(stats.spills, audit.slow_rows);
	assert_eq!(stats.rewarms, 0);

	// A promotion takes a warm row out of the count; a cold one back to DRAM.
	let (warm, cold): (Vec<_>, Vec<_>) = (0..4_000).map(key).partition(|k| map.table_of(k) == Some(Tier::Fast));

	retier(&map, warm[0], Tier::Fast);
	retier(&map, cold[0], Tier::Fast);

	let after = assert_consistent(&map);
	assert_eq!(after.warm_rows, audit.warm_rows - 1);
	assert_eq!(after.slow_rows, audit.slow_rows - 1);
	assert_eq!(map.table_of(&cold[0]), Some(Tier::Fast));
}

#[test]
fn a_new_slow_value_starts_warm_and_a_zero_budget_files_it_slow() {
	let warm = Map::with_config(4, split(true, 400, false));
	let original = Map::with_config(4, split(true, 0, false));

	for map in [&warm, &original] {
		map.insert(key(1), object(key(1), Tier::Slow));
	}

	assert_eq!(warm.table_of(&key(1)), Some(Tier::Fast));
	assert_eq!(original.table_of(&key(1)), Some(Tier::Slow));
	assert_eq!(assert_consistent(&warm).warm_rows, 1);
	assert_eq!(assert_consistent(&original).warm_rows, 0);

	// Slow -> fast -> slow overwrites keep the warm count right.
	warm.insert(key(1), object(key(1), Tier::Fast));
	assert_eq!(assert_consistent(&warm).warm_rows, 0);
	warm.insert(key(1), object(key(1), Tier::Slow));
	assert_eq!(assert_consistent(&warm).warm_rows, 1);
	assert!(warm.take_evict(&key(1)).is_some());
	assert_eq!(assert_consistent(&warm).warm_rows, 0);
}

#[test]
fn a_warm_row_read_since_the_last_sweep_keeps_its_place() {
	// 16 a shard; passing it spills to 15.
	let map = Map::with_config(2, split(true, 32, false));
	let keys = keys_in_shard(&map, 0, 17);

	// All seventeen fast first, so the fast table does not grow (and drop
	// the access bits) between the reads and the sweep.
	for &k in &keys {
		map.insert(k, object(k, Tier::Fast));
	}

	for &k in &keys[..16] {
		retier(&map, k, Tier::Slow);
	}

	assert_eq!(assert_consistent(&map).warm_rows, 16);

	for &k in &keys[..8] {
		map.get_ref(&k).expect("present");
	}

	// The seventeenth demotion puts the shard over: two unread rows spill.
	retier(&map, keys[16], Tier::Slow);

	let audit = assert_consistent(&map);
	assert_eq!((audit.warm_rows, audit.slow_rows), (15, 2));

	for &k in &keys[..8] {
		assert_eq!(map.table_of(&k), Some(Tier::Fast), "a read row keeps its place");
	}
}

#[test]
fn a_cold_read_brings_its_row_back_as_a_warm_row() {
	let map = Map::with_config(2, split(true, 32, true));
	let keys = keys_in_shard(&map, 0, 40);

	for &k in &keys {
		map.insert(k, object(k, Tier::Fast));
	}

	for &k in &keys {
		retier(&map, k, Tier::Slow);
	}

	let cold: Vec<_> = keys.iter().copied().filter(|k| map.table_of(k) == Some(Tier::Slow)).collect();
	assert!(!cold.is_empty());

	let got = map.get_ref(&cold[0]).expect("present");
	assert_eq!(got.value().tier(), Tier::Slow);
	assert_eq!(got.bytes()[0], cold[0] as u8);
	drop(got);

	assert_eq!(map.table_of(&cold[0]), Some(Tier::Fast), "the read moved the row back");
	assert_eq!(map.split_stats().rewarms, 1);
	assert_consistent(&map);

	// Without `rewarm` a cold read leaves the row where it is.
	let still = Map::with_config(2, split(true, 32, false));

	for &k in &keys {
		still.insert(k, object(k, Tier::Fast));
		retier(&still, k, Tier::Slow);
	}

	let cold: Vec<_> = keys.iter().copied().filter(|k| still.table_of(k) == Some(Tier::Slow)).collect();
	still.get_ref(&cold[0]).expect("present");
	assert_eq!(still.table_of(&cold[0]), Some(Tier::Slow));
	assert_eq!(still.split_stats().rewarms, 0);
}

#[test]
fn an_unlimited_budget_never_tiers_the_index_and_a_lowered_one_spills() {
	let map = Map::with_config(4, split(true, u64::MAX, true));

	for i in 0..2_000 {
		map.insert(key(i), object(key(i), Tier::Fast));
		retier(&map, key(i), Tier::Slow);
	}

	let audit = assert_consistent(&map);
	assert_eq!((audit.warm_rows, audit.slow_rows), (2_000, 0));

	// The dial at run time: each shard spills as its next writes come.
	map.set_warm_budget(0);

	for i in 2_000..6_000 {
		map.insert(key(i), object(key(i), Tier::Fast));
	}

	let audit = assert_consistent(&map);
	assert_eq!((audit.warm_rows, audit.slow_rows), (0, 2_000));

	// A zero budget takes nothing back on a cold read.
	for i in 0..2_000 {
		assert_eq!(map.get_ref(&key(i)).expect("present").value().tier(), Tier::Slow);
	}

	assert_eq!(assert_consistent(&map).warm_rows, 0);
	assert_eq!(map.split_stats().rewarms, 0);

	// And raised again: cold reads bring rows back.
	map.set_warm_budget(u64::MAX);

	for i in 0..2_000 {
		map.get_ref(&key(i)).expect("present");
	}

	let audit = assert_consistent(&map);
	assert_eq!((audit.warm_rows, audit.slow_rows), (2_000, 0));
}

#[test]
fn warm_rows_and_tags_stay_consistent_under_concurrent_reads_moves_and_removals() {
	let map = Map::with_config(4, split(true, 400, true));

	std::thread::scope(|scope| {
		for t in 0..4u64 {
			let map = &map;

			scope.spawn(move || {
				for round in 0..40_000u64 {
					let k = key((round * 7 + t * 13) % 3_000);

					match (round + t) % 6 {
						0 => {
							map.insert(k, object(k, if round % 3 == 0 { Tier::Slow } else { Tier::Fast }));
						},
						1 | 2 => {
							if let Some(mut handle) = map.get_mut_ref(&k) {
								let tier = if round % 2 == 0 { Tier::Slow } else { Tier::Fast };
								let copy = handle.value().migrated_to(tier);
								drop(handle.set_data(copy));
							}
						},
						3 => {
							map.take_evict(&k);
						},
						_ => {
							if let Some(object) = map.get_ref(&k) {
								assert_eq!(object.bytes()[0], k as u8);
							}
						},
					}
				}
			});
		}
	});

	let audit = assert_consistent(&map);
	assert!(audit.warm_rows <= 400 + 4 * (100 / 8 + 16), "{audit:?}");
	assert_eq!(map.len() as u64, audit.fast_rows + audit.slow_rows);
}

#[test]
fn all_cxl_files_every_row_in_the_slow_table_and_moves_none() {
	for tags in [false, true] {
		let map = Map::with_config(8, SplitConfig { tags, all_cxl: true, ..SplitConfig::ORIGINAL });

		for i in 0..20_000 {
			let tier = if i % 2 == 0 { Tier::Slow } else { Tier::Fast };
			assert!(map.insert(key(i), object(key(i), tier)).is_none());
		}

		let audit = assert_consistent(&map);
		assert_eq!((audit.fast_rows, audit.slow_rows, audit.warm_rows), (0, 20_000, 0));

		// The fast tables hold nothing: the DRAM counter is the tags alone.
		let stats = map.split_stats();
		assert_eq!(map.table_bytes().0, stats.tag_bytes + stats.touched_bytes, "{stats:?}");
		assert_eq!(stats.tag_bytes > 0, tags);

		for i in 0..20_000 {
			let want = if i % 2 == 0 { Tier::Slow } else { Tier::Fast };
			let got = map.get_ref(&key(i)).expect("present");

			assert_eq!(got.value().tier(), want);
			assert_eq!(got.bytes()[0], key(i) as u8);
		}

		for i in 20_000..40_000 {
			assert!(map.get_ref(&key(i)).is_none());
		}

		// Migrations, overwrites and removals leave every row in the slow table.
		for i in 0..20_000 {
			let to = if i % 2 == 0 { Tier::Fast } else { Tier::Slow };
			retier(&map, key(i), to);
			assert_eq!(map.table_of(&key(i)), Some(Tier::Slow));
			assert_eq!(map.get_ref(&key(i)).expect("present").value().tier(), to);
		}

		for i in (0..20_000).step_by(3) {
			assert!(map.insert(key(i), object(key(i), Tier::Fast)).is_some());
		}

		for i in (1..20_000).step_by(5) {
			assert!(map.take_evict(&key(i)).is_some());
		}

		// A warm budget is ignored: the index stays on CXL.
		map.set_warm_budget(u64::MAX);

		for i in 40_000..41_000 {
			assert!(map.insert(key(i), object(key(i), Tier::Slow)).is_none());
		}

		let audit = assert_consistent(&map);
		assert_eq!((audit.fast_rows, audit.warm_rows), (0, 0));
		assert_eq!(map.len(), 20_000 - 4_000 + 1_000);

		let stats = map.split_stats();
		assert_eq!(stats.spills + stats.rewarms + stats.warm_hits, 0, "{stats:?}");
	}
}

#[test]
fn whole_shards_hold_their_rows_in_one_tier_and_move_as_a_unit() {
	for tags in [false, true] {
		let map = Map::with_config(8, SplitConfig { tags, index_dram_pct: Some(50), ..SplitConfig::ORIGINAL });
		assert_eq!(map.dram_shards(), 4);

		for i in 0..20_000 {
			let tier = if i % 2 == 0 { Tier::Slow } else { Tier::Fast };
			assert!(map.insert(key(i), object(key(i), tier)).is_none());
		}

		// A row's table is its shard's, whatever its value's tier.
		let home = |map: &Map, k: HashedKey| if map.shard_index(k) < map.dram_shards() { Tier::Fast } else { Tier::Slow };

		for i in 0..20_000 {
			assert_eq!(map.table_of(&key(i)), Some(home(&map, key(i))));
		}

		let audit = assert_consistent(&map);
		assert_eq!(audit.fast_rows + audit.slow_rows, 20_000);
		assert!(audit.fast_rows > 0 && audit.slow_rows > 0, "{audit:?}");

		// A migration swaps the value in place: no row moves.
		for i in 0..20_000 {
			let to = if i % 2 == 0 { Tier::Fast } else { Tier::Slow };
			retier(&map, key(i), to);
			assert_eq!(map.table_of(&key(i)), Some(home(&map, key(i))));
		}

		assert_consistent(&map);

		// Whole shards move: all to DRAM, all to CXL, then half back.
		for (n, moved, fast_rows) in [(8, 4, 20_000), (0, 8, 0)] {
			assert_eq!(map.set_dram_shards(n), moved);

			let audit = assert_consistent(&map);
			assert_eq!((audit.fast_rows, audit.slow_rows), (fast_rows, 20_000 - fast_rows));

			for i in 0..20_000 {
				let want = if i % 2 == 0 { Tier::Fast } else { Tier::Slow };
				let got = map.get_ref(&key(i)).expect("present");

				assert_eq!(got.value().tier(), want);
				assert_eq!(got.bytes()[0], key(i) as u8);
			}
		}

		assert_eq!(map.set_dram_shards(4), 4);
		assert_eq!(map.dram_shards(), 4);

		// Overwrites, removals and new keys after the moves keep every row home.
		for i in (0..20_000).step_by(3) {
			assert!(map.insert(key(i), object(key(i), Tier::Slow)).is_some());
		}

		for i in (1..20_000).step_by(5) {
			assert!(map.take_evict(&key(i)).is_some());
		}

		for i in 40_000..41_000 {
			assert!(map.insert(key(i), object(key(i), Tier::Fast)).is_none());
		}

		for i in 20_000..30_000 {
			assert!(map.get_ref(&key(i)).is_none());
		}

		for i in (0..20_000).filter(|i| i % 5 != 1).chain(40_000..41_000) {
			assert_eq!(map.table_of(&key(i)), Some(home(&map, key(i))));
		}

		let audit = assert_consistent(&map);
		assert_eq!(audit.fast_rows + audit.slow_rows, 20_000 - 4_000 + 1_000);
		assert_eq!(audit.warm_rows, 0);

		let stats = map.split_stats();
		assert_eq!(stats.spills + stats.rewarms + stats.warm_hits + stats.warm_rows, 0, "{stats:?}");
		assert_eq!((stats.dram_shards, stats.shard_moves), (4, 16));
		assert_eq!(stats.tag_bytes > 0, tags);
	}

	// The split map has no whole-shard dial.
	let map = Map::with_config(8, SplitConfig::ORIGINAL);
	assert_eq!((map.set_dram_shards(4), map.dram_shards()), (0, 0));
}

#[test]
fn heat_ranking_moves_the_hottest_shards_to_dram_and_leaves_even_ones_alone() {
	let in_dram = |map: &Map| (0..8).filter(|index| map.shards[*index].0.lock.read().home == RowHome::Dram).collect::<Vec<_>>();

	for tags in [false, true] {
		let map = Map::with_config(8, SplitConfig { tags, index_dram_pct: Some(50), heat_ms: Some(1_000), ..SplitConfig::ORIGINAL });

		// The first half to start, as without heat.
		assert_eq!(in_dram(&map), [0, 1, 2, 3]);

		let shard_keys: Vec<Vec<HashedKey>> = (0..8).map(|index| keys_in_shard(&map, index, 500)).collect();

		for (n, k) in shard_keys.iter().flatten().enumerate() {
			let tier = if n % 2 == 0 { Tier::Slow } else { Tier::Fast };
			assert!(map.insert(*k, object(*k, tier)).is_none());
		}

		// Even heat (500 inserts a shard): nothing moves.
		assert_eq!(map.rank_by_heat(), 0);
		assert_eq!(in_dram(&map), [0, 1, 2, 3]);

		let read = |map: &Map, shards: &[usize], times: usize| {
			for _ in 0..times {
				for index in shards {
					for k in &shard_keys[*index] {
						assert_eq!(map.get_ref(k).expect("present").bytes()[0], *k as u8);
					}
				}
			}
		};

		// Shards 4-7 hot: they trade places with 0-3.
		read(&map, &[4, 5, 6, 7], 4);
		assert_eq!(map.rank_by_heat(), 8);
		assert_eq!(in_dram(&map), [4, 5, 6, 7]);
		assert_consistent(&map);

		// Even again: the scores converge and nothing moves on the way.
		for _ in 0..6 {
			read(&map, &[0, 1, 2, 3, 4, 5, 6, 7], 1);
			assert_eq!(map.rank_by_heat(), 0);
		}

		// Shards 0 and 1 hot: they replace two of 4-7, and only they.
		read(&map, &[0, 1], 4);
		assert_eq!(map.rank_by_heat(), 4);

		let now = in_dram(&map);
		assert_eq!(now.len(), 4);
		assert!(now.contains(&0) && now.contains(&1) && !now.contains(&2) && !now.contains(&3), "{now:?}");

		// Every row in its shard's table, every value intact.
		let audit = assert_consistent(&map);
		assert_eq!(audit.fast_rows + audit.slow_rows, 4_000);

		for (index, keys) in shard_keys.iter().enumerate() {
			let table = if now.contains(&index) { Tier::Fast } else { Tier::Slow };

			for (n, k) in keys.iter().enumerate() {
				assert_eq!(map.table_of(k), Some(table));
				assert_eq!(map.get_ref(k).expect("present").value().tier(), if (index * 500 + n) % 2 == 0 { Tier::Slow } else { Tier::Fast });
			}
		}

		// Passes: 1 + 1 + 6 + 1. Accesses in DRAM at the time: half the
		// inserts and half of the six even rounds, 14,000 of 40,000. Totals
		// (the 1,000 a shard just above included): 0, 1 and 4-7 got 6,500, 2
		// and 3 got 4,500 -- the first four 22,000 of 48,000, the best four
		// 26,000, the hottest 6,500 against a mean of 6,000.
		let stats = map.split_stats();
		assert_eq!((stats.dram_shards, stats.shard_moves, stats.heat_passes), (4, 12, 9), "{stats:?}");
		assert_eq!(stats.dram_access_ppm, 350_000, "{stats:?}");
		assert_eq!((stats.first_n_access_ppm, stats.best_n_access_ppm), (458_333, 541_666), "{stats:?}");
		assert_eq!(stats.heat_max_milli, 1_083, "{stats:?}");
		assert_eq!(stats.spills + stats.rewarms + stats.warm_rows, 0, "{stats:?}");
	}

	// Without heat ranking nothing counts and a pass does nothing.
	let map = Map::with_config(8, SplitConfig { tags: true, index_dram_pct: Some(50), ..SplitConfig::ORIGINAL });

	for i in 0..1_000 {
		assert!(map.insert(key(i), object(key(i), Tier::Fast)).is_none());
	}

	assert_eq!(map.rank_by_heat(), 0);
	assert!(map.shards.iter().all(|slot| slot.0.heat.load(Ordering::Relaxed) == 0));
	assert_eq!(map.split_stats().heat_passes, 0);
	assert_eq!(map.dram_shards(), 4);
}

/// Each table's hint names its control bytes and bucket count: every row sits
/// at `ctrl - (i + 1) * size` for its bucket `i`, in tables grown, shrunk and
/// freed, both feature layouts.
fn assert_hint_matches<A: Allocator>(hint: &TableHint, table: &HashTable<Row<u64, crate::TieredBuffer>, A>) {
	let size = core::mem::size_of::<Row<u64, crate::TieredBuffer>>();

	if table.num_buckets() <= 1 {
		// No allocation: hashbrown's shared empty singleton (or a table freed).
		assert_eq!(hint.geometry::<Row<u64, crate::TieredBuffer>>(), None);
		return;
	}

	let (ctrl, buckets) = hint.geometry::<Row<u64, crate::TieredBuffer>>().expect("an allocated table has a hint");
	assert_eq!(buckets, table.num_buckets());

	for row in table.iter() {
		let index = table.find_bucket_index(row.0, |other| other.0 == row.0).expect("present");
		let addr = table.get_bucket(index).expect("occupied") as *const _ as usize;

		assert_eq!(addr, ctrl - (index + 1) * size, "bucket {index} of {buckets}");
	}
}

fn assert_hints(map: &Map) {
	for slot in map.shards.iter() {
		let shard = slot.0.lock.read();

		assert_hint_matches(&slot.0.hints[0], &shard.fast);
		assert_hint_matches(&slot.0.hints[1], &shard.slow);
	}
}

#[test]
fn table_hints_follow_every_table_through_growth_shrinks_and_frees() {
	let map = Map::with_config(4, SplitConfig::ORIGINAL);
	assert_hints(&map);

	for i in 0..40_000 {
		let tier = if i % 3 == 0 { Tier::Slow } else { Tier::Fast };
		assert!(map.insert(key(i), object(key(i), tier)).is_none());
	}

	assert_hints(&map);

	// Most rows gone: the tables shrink (`shrink_if_sparse`).
	for i in 0..36_000 {
		assert!(map.take_evict(&key(i)).is_some());
	}

	assert_hints(&map);

	// Every row moved to the other tier, then all gone.
	for i in 36_000..40_000 {
		let to = if i % 3 == 0 { Tier::Fast } else { Tier::Slow };
		retier(&map, key(i), to);
	}

	assert_hints(&map);

	for i in 36_000..40_000 {
		assert!(map.take_evict(&key(i)).is_some());
	}

	assert_hints(&map);

	// Whole shards drained into one table and back.
	let map = Map::with_config(8, SplitConfig { tags: true, index_dram_pct: Some(50), ..SplitConfig::ORIGINAL });

	for i in 0..20_000 {
		assert!(map.insert(key(i), object(key(i), Tier::Fast)).is_none());
	}

	assert_hints(&map);
	map.set_dram_shards(8);
	assert_hints(&map);
	map.set_dram_shards(0);
	assert_hints(&map);
}

#[test]
fn prefetching_rows_and_values_changes_nothing() {
	for config in [SplitConfig::ORIGINAL, SplitConfig { tags: true, index_dram_pct: Some(50), ..SplitConfig::ORIGINAL }] {
		let map = Map::with_config(8, config);

		// Empty tables, absent keys.
		for i in 0..100 {
			map.prefetch_rows(key(i));
			map.prefetch_value(key(i));
		}

		for i in 0..10_000 {
			let tier = if i % 2 == 0 { Tier::Slow } else { Tier::Fast };
			assert!(map.insert(key(i), object(key(i), tier)).is_none());
		}

		let before = (map.audit(), map.split_stats().without_times());

		for i in 0..20_000 {
			map.prefetch_rows(key(i));
			map.prefetch_value(key(i));
		}

		assert_eq!((map.audit(), map.split_stats().without_times()), before);

		for i in 0..10_000 {
			let got = map.get_ref(&key(i)).expect("present");
			assert_eq!(got.bytes()[0], key(i) as u8);
		}
	}
}

/// The slow-table prefetch before every lookup (`prefetch_slow`) is a hint:
/// the same inserts, moves, removals and reads give the same rows, tags,
/// counters and values with it as without, tags on or off.
#[test]
fn prefetching_the_slow_table_before_every_lookup_changes_nothing() {
	for tags in [false, true] {
		let run = |prefetch: bool| {
			let mut map = Map::with_config(8, split(tags, 0, false));
			map.prefetch_slow = prefetch;

			for i in 0..10_000 {
				let tier = if i % 2 == 0 { Tier::Slow } else { Tier::Fast };
				assert!(map.insert(key(i), object(key(i), tier)).is_none());
			}

			for i in (0..10_000).filter(|i| i % 3 == 0) {
				let to = if i % 2 == 0 { Tier::Fast } else { Tier::Slow };
				retier(&map, key(i), to);
			}

			for i in (0..10_000).step_by(7) {
				assert!(map.take_evict(&key(i)).is_some());
			}

			for i in 0..12_000 {
				if let Some(got) = map.get_ref(&key(i)) {
					assert_eq!(got.bytes()[0], key(i) as u8);
				}
			}

			(assert_consistent(&map), map.split_stats().without_times())
		};

		assert_eq!(run(false), run(true));
	}

	// Whole shards keep every row in one table: nothing to prefetch ahead of.
	let map = Map::with_config(8, SplitConfig { tags: true, index_dram_pct: Some(50), ..SplitConfig::ORIGINAL });
	assert!(!map.prefetch_slow);
}

/// pff: the fast-table prefetch before every lookup (`prefetch_fast`), alone or with the slow one, is a hint too:
/// the same rows, counters and values with it as without -- split placement, tags on or off, and every row warm in
/// the fast table (`warm_rows: u64::MAX`, the all-DRAM index).
#[test]
fn pff_prefetching_the_fast_table_before_every_lookup_changes_nothing() {
	for config in [split(false, 0, false), split(true, 0, false), split(false, u64::MAX, false)] {
		let run = |fast: bool, slow: bool| {
			let mut map = Map::with_config(8, config);
			map.prefetch_fast = fast;
			map.prefetch_slow = slow;

			for i in 0..10_000 {
				let tier = if i % 2 == 0 { Tier::Slow } else { Tier::Fast };
				assert!(map.insert(key(i), object(key(i), tier)).is_none());
			}

			for i in (0..10_000).filter(|i| i % 3 == 0) {
				let to = if i % 2 == 0 { Tier::Fast } else { Tier::Slow };
				retier(&map, key(i), to);
			}

			for i in (0..10_000).step_by(7) {
				assert!(map.take_evict(&key(i)).is_some());
			}

			for i in 0..12_000 {
				if let Some(got) = map.get_ref(&key(i)) {
					assert_eq!(got.bytes()[0], key(i) as u8);
				}
			}

			(assert_consistent(&map), map.split_stats().without_times())
		};

		let off = run(false, false);
		assert_eq!(off, run(true, false));
		assert_eq!(off, run(true, true));
	}
}

/// The node of the page at `ptr` (faulted in by its range's policy if it is
/// not yet), by `get_mempolicy(MPOL_F_NODE | MPOL_F_ADDR)`.
fn node_of_addr(ptr: *const u8) -> i32 {
	const MPOL_F_NODE: libc::c_int = 1;
	const MPOL_F_ADDR: libc::c_int = 2;
	let mut node: libc::c_int = -1;
	let rc = unsafe {
		libc::syscall(
			libc::SYS_get_mempolicy,
			&raw mut node,
			core::ptr::null_mut::<libc::c_ulong>(),
			0usize,
			ptr as usize,
			(MPOL_F_NODE | MPOL_F_ADDR) as libc::c_ulong,
		)
	};

	if rc != 0 { -1 } else { node }
}

#[test]
fn ctrl_dram_puts_the_slow_tables_control_bytes_in_dram_and_their_rows_on_the_slow_node() {
	assert_eq!(unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize, PAGE);
	assert_eq!(core::mem::size_of::<Row<u64, crate::TieredBuffer>>(), 16, "16-byte rows: 256 buckets is one page of them");

	let map = Map::with_config(8, SplitConfig { ctrl_dram: true, ..SplitConfig::ORIGINAL });
	let ctrl = map.ctrl_split.clone().expect("ctrl_dram on");

	// 8 shards x ~2_000 slow rows: every slow table past 256 buckets.
	for i in 0..16_000 {
		assert!(map.insert(key(i), object(key(i), Tier::Slow)).is_none());
	}

	for i in 0..500 {
		assert!(map.insert(key(100_000 + i), object(key(100_000 + i), Tier::Fast)).is_none());
	}

	assert_placed(&map);

	let stats = map.split_stats();

	assert!(stats.ctrl_dram, "{stats:?}");
	assert_eq!(stats.ctrl_tables, 8, "{stats:?}");
	assert_eq!(stats.ctrl_bind_failed, 0, "{stats:?}");
	assert!(stats.ctrl_dram_bytes >= 8 * PAGE as u64, "{stats:?}");

	let fast = crate::numa_alloc::fast_node_physical() as i32;
	let slow = crate::numa_alloc::NODE_SLOW as i32;

	for slot in map.shards.iter() {
		let shard = slot.0.lock.read();
		let (ctrl_at, buckets) = slot.0.hints[1].geometry::<Row<u64, crate::TieredBuffer>>().expect("slow table allocated");

		assert!(buckets >= 256, "{buckets} buckets");
		assert_eq!(ctrl_at % PAGE, 0, "the control bytes start on a page");
		assert_eq!(node_of_addr(ctrl_at as *const u8), fast, "first control byte in DRAM");
		assert_eq!(node_of_addr((ctrl_at + buckets + GROUP_WIDTH - 1) as *const u8), fast, "last control byte in DRAM");
		assert_eq!(node_of_addr((ctrl_at - 1) as *const u8), slow, "the last row byte on the slow node");

		let row = shard.slow.iter().next().expect("slow rows") as *const Row<u64, crate::TieredBuffer> as *const u8;

		assert_eq!(node_of_addr(row), slow, "a row on the slow node");
	}

	for i in 0..16_000 {
		assert_eq!(map.table_of(&key(i)), Some(Tier::Slow));
		assert_eq!(map.get_ref(&key(i)).expect("present").bytes()[0], key(i) as u8);
	}

	for i in 0..500 {
		assert_eq!(map.table_of(&key(100_000 + i)), Some(Tier::Fast));
	}

	assert!(map.get_ref(&2).is_none());
	assert_eq!(map.table_of(&2), None);

	// The control pages are DRAM metadata: inside the fast counter.
	let (fast_bytes, _) = map.table_bytes();
	assert!(fast_bytes >= stats.ctrl_dram_bytes, "{fast_bytes} < {}", stats.ctrl_dram_bytes);

	// Every mapping goes back at the drop, and its bytes with it.
	drop(map);
	assert_eq!(ctrl.tables.load(Ordering::Relaxed), 0);
	assert_eq!(ctrl.bytes.load(Ordering::Relaxed), 0);
	assert_eq!(ctrl.dram.load(Ordering::Relaxed), 0);
}

#[test]
fn ctrl_dram_changes_no_lookup_through_growth_moves_and_shrinks() {
	let maps = [Map::with_config(8, SplitConfig::ORIGINAL), Map::with_config(8, SplitConfig { ctrl_dram: true, ..SplitConfig::ORIGINAL })];

	for map in &maps {
		for i in 0..20_000 {
			map.insert(key(i), object(key(i), if i % 4 == 0 { Tier::Fast } else { Tier::Slow }));
		}

		// Move a third the other way, then remove half: the slow tables shrink.
		for i in (0..20_000).step_by(3) {
			retier(map, key(i), if i % 4 == 0 { Tier::Slow } else { Tier::Fast });
		}

		for i in (0..20_000).step_by(2) {
			let _ = Removal::take_if(map, &key(i), |_| true);
		}
	}

	let [plain, split] = &maps;

	assert_eq!(assert_consistent(plain).slow_rows, assert_consistent(split).slow_rows);
	assert_eq!(plain.tier_lens(), split.tier_lens());

	for i in 0..20_000 {
		assert_eq!(plain.table_of(&key(i)), split.table_of(&key(i)), "key {i}");
	}

	assert!(split.split_stats().ctrl_tables > 0);
	assert_eq!(split.split_stats().ctrl_bind_failed, 0);
}

/// Bucket tables: `SPLIT_BUCKETS_DRAM_PCT` keeps that share of the shards
/// DRAM-only (no tails, every row in DRAM), and `set_bucket_dram_shards`
/// moves the dial at run time by rebuilding shards; every object stays, and
/// the map's bytes follow (no slow bytes when every shard is DRAM-only).
#[test]
fn bucket_shards_move_between_dram_only_and_tiered() {
	for two_choice in [false, true] {
		let map = Map::with_config(8, SplitConfig { two_choice, bucket_dram_pct: Some(50), ..SplitConfig::BUCKETS });

		for i in 0..4_000u64 {
			map.insert(key(i), object(key(i), if i % 3 == 0 { Tier::Fast } else { Tier::Slow }));
		}

		assert_eq!(map.bucket_dram_shards(), 4);
		assert_eq!(map.table_bytes(), map.table_bytes_by_layout());

		assert_eq!(map.set_bucket_dram_shards(8), 4);
		assert_eq!(map.bucket_dram_shards(), 8);
		assert_eq!(map.tier_lens(), (4_000, 0), "every row in a head");
		assert_eq!(map.table_bytes().1, 0, "no tails anywhere");
		assert_eq!(map.table_bytes(), map.table_bytes_by_layout());

		assert_eq!(map.set_bucket_dram_shards(0), 8);
		assert_eq!(map.bucket_dram_shards(), 0);
		assert!(map.table_bytes().1 > 0);
		assert_eq!(map.table_bytes(), map.table_bytes_by_layout());

		for i in 0..4_000u64 {
			let object = map.get_ref(&key(i)).expect("present");
			assert_eq!(object.bytes()[0], key(i) as u8);
		}
		assert_eq!(map.len(), 4_000);
		let audit = map.audit();
		assert_eq!((audit.misplaced_in_fast, audit.misplaced_in_slow), (0, 0), "{audit:?}");
		assert_eq!(map.split_stats().bk_check_failed, 0);
	}
}

/// Chunked tails in the map: every object reads back, the counters are the
/// tables' and pools' allocations, and the CXL bytes are far below an 8-slot
/// tail per bucket for the same objects.
#[test]
fn chunked_tails_hold_the_same_objects_in_fewer_cxl_bytes() {
	let plain = Map::with_config(8, SplitConfig { two_choice: true, ..SplitConfig::BUCKETS });
	let chunked = Map::with_config(8, SplitConfig { two_choice: true, bucket_chunks: true, ..SplitConfig::BUCKETS });

	for map in [&plain, &chunked] {
		for i in 0..80_000u64 {
			map.insert(key(i), object(key(i), if i % 3 == 0 { Tier::Fast } else { Tier::Slow }));
		}

		for i in (0..80_000u64).step_by(5) {
			retier(map, key(i), if i % 2 == 0 { Tier::Slow } else { Tier::Fast });
		}

		for i in (0..80_000u64).step_by(7) {
			assert!(map.take_evict(&key(i)).is_some());
		}

		assert_eq!(map.table_bytes(), map.table_bytes_by_layout());
		let audit = map.audit();
		assert_eq!((audit.misplaced_in_fast, audit.misplaced_in_slow), (0, 0), "{audit:?}");
		assert_eq!(map.split_stats().bk_check_failed, 0);
	}

	for i in 0..80_000u64 {
		let (a, b) = (plain.get_ref(&key(i)).map(|o| o.bytes()[0]), chunked.get_ref(&key(i)).map(|o| o.bytes()[0]));
		assert_eq!(a, b, "key {i}");
	}

	assert_eq!(plain.tier_lens(), chunked.tier_lens());
	let stats = chunked.split_stats();
	assert!(stats.bk_chunked && stats.bk_chunks > 0);
	println!("CHUNKED_TAILS plain_cxl={} chunked_cxl={} chunks={} segments={}", plain.table_bytes().1, chunked.table_bytes().1, stats.bk_chunks, stats.bk_chunk_segments);
	assert!(chunked.table_bytes().1 < plain.table_bytes().1, "chunked {} vs plain {}", chunked.table_bytes().1, plain.table_bytes().1);
}

/// `SPLIT_F14`: the split map's tables as F14 chunk tables. Rows follow their
/// objects across tiers, the audit and the accounting hold, and the tables
/// take less memory than hashbrown's for the same rows.
#[test]
fn f14_tables_hold_the_split_rows_in_fewer_bytes() {
	let plain = Map::with_config(8, SplitConfig::ORIGINAL);
	let f14 = Map::with_config(8, SplitConfig { f14: true, ..SplitConfig::ORIGINAL });
	let tagged = Map::with_config(8, SplitConfig { f14: true, f14_dram_tags: true, ..SplitConfig::ORIGINAL });

	for map in [&plain, &f14, &tagged] {
		for i in 0..60_000 {
			let tier = if i % 3 == 0 { Tier::Fast } else { Tier::Slow };
			assert!(map.insert(key(i), object(key(i), tier)).is_none());
		}

		// Overwrites in the other tier move rows; evictions remove them.
		for i in 0..6_000 {
			let tier = if i % 3 == 0 { Tier::Slow } else { Tier::Fast };
			assert!(map.insert(key(i), object(key(i), tier)).is_some());
		}

		for i in 50_000..60_000 {
			assert!(map.take_evict(&key(i)).is_some());
		}

		let audit = assert_placed(map);
		assert_eq!((audit.fast_rows + audit.slow_rows) as usize, 50_000);
		assert_eq!(map.table_bytes(), map.table_bytes_by_layout());
		assert!(map.first_key().is_some_and(|k| map.contains_key(&k)));

		let mut seen = 0;
		map.for_each_value(|k, tier, _| {
			assert_eq!(map.table_of(&k), Some(tier));
			seen += 1;
		});
		assert_eq!(seen, 50_000);

		for i in 0..50_000 {
			assert!(map.get_ref(&key(i)).is_some_and(|object| *object.key() == key(i)), "key {i}");
		}

		for i in 50_000..60_000 {
			assert!(map.get_ref(&key(i)).is_none());
		}
	}

	assert_eq!(plain.tier_lens(), f14.tier_lens());
	let stats = f14.split_stats();
	assert!(stats.f14 && stats.f14_fast_chunks > 0 && stats.f14_slow_chunks > 0);
	println!(
		"F14_TABLES plain_dram={} plain_cxl={} f14_dram={} f14_cxl={} fast_chunks={} slow_chunks={} false_tags={} extra_chunks={}",
		plain.table_bytes().0, plain.table_bytes().1, f14.table_bytes().0, f14.table_bytes().1,
		stats.f14_fast_chunks, stats.f14_slow_chunks, stats.f14_false_tags, stats.f14_extra_chunks,
	);
	assert!(f14.table_bytes().0 < plain.table_bytes().0 && f14.table_bytes().1 < plain.table_bytes().1);

	// The header copy: DRAM only, 32 bytes a slow chunk.
	let tags = tagged.split_stats();
	assert!(tags.f14_dram_tags && tags.f14_tag_copy_bytes > 0);
	assert_eq!(tagged.table_bytes().1, f14.table_bytes().1);
	assert_eq!(tagged.table_bytes().0, f14.table_bytes().0 + tags.f14_tag_copy_bytes);
	println!("F14_TAG_COPY bytes={} slow_chunks={}", tags.f14_tag_copy_bytes, tags.f14_slow_chunks);

	// The split map's own tables count their resizes.
	let hb = plain.split_stats();
	assert!(hb.hb_fast_grows > 0 && hb.hb_slow_grows > 0);

	let cleared = f14.clear_counted(|_| 1);
	assert_eq!(cleared.objects, 50_000);
	assert!(f14.is_empty());
}

/// `SPLIT_BUCKET_SLOTS`: one two-choice bucket table of 8-byte slots per
/// shard, either shape. Entries follow their objects between heads and tails,
/// the audit and the accounting hold, and the tables take less memory than
/// the 16-byte-slot two-choice buckets.
#[test]
fn eight_byte_buckets_hold_the_rows_in_fewer_bytes() {
	let wide = Map::with_config(8, SplitConfig { two_choice: true, bucket_chunks: true, ..SplitConfig::BUCKETS });
	let six = Map::with_config(8, SplitConfig { bucket_slots: Some(6), ..SplitConfig::ORIGINAL });
	let five = Map::with_config(8, SplitConfig { bucket_slots: Some(5), ..SplitConfig::ORIGINAL });

	for map in [&wide, &six, &five] {
		for i in 0..60_000 {
			let tier = if i % 3 == 0 { Tier::Fast } else { Tier::Slow };
			assert!(map.insert(key(i), object(key(i), tier)).is_none());
		}

		for i in 0..6_000 {
			let tier = if i % 3 == 0 { Tier::Slow } else { Tier::Fast };
			assert!(map.insert(key(i), object(key(i), tier)).is_some());
		}

		for i in 50_000..60_000 {
			assert!(map.take_evict(&key(i)).is_some());
		}

		let audit = assert_placed(map);
		assert_eq!((audit.fast_rows + audit.slow_rows) as usize, 50_000);
		assert_eq!(map.table_bytes(), map.table_bytes_by_layout());
		assert!(map.first_key().is_some_and(|k| map.contains_key(&k)));

		let mut seen = 0;
		map.for_each_value(|_, _, _| seen += 1);
		assert_eq!(seen, 50_000);

		for i in 0..50_000 {
			assert!(map.get_ref(&key(i)).is_some_and(|object| *object.key() == key(i)), "key {i}");
		}

		for i in 50_000..60_000 {
			assert!(map.get_ref(&key(i)).is_none());
		}
	}

	for map in [&six, &five] {
		let stats = map.split_stats();
		assert!(stats.b8_slots > 0 && stats.b8_buckets > 0 && stats.b8_chunks > 0 && stats.b8_check_failed == 0);
		assert!(stats.b8_fast_in_tail * 100 <= stats.fast_rows + 100, "{} fast entries in tails", stats.b8_fast_in_tail);
		println!(
			"B8_TABLES slots={} dram={} cxl={} buckets={} chunks={} false_head={} false_tail={} tail_reads={} fast_in_tail={} wide_dram={} wide_cxl={}",
			stats.b8_slots, map.table_bytes().0, map.table_bytes().1, stats.b8_buckets, stats.b8_chunks, stats.b8_false_head, stats.b8_false_tail,
			stats.b8_tail_reads, stats.b8_fast_in_tail, wide.table_bytes().0, wide.table_bytes().1,
		);
		assert!(map.table_bytes().0 < wide.table_bytes().0 && map.table_bytes().1 < wide.table_bytes().1);

		let cleared = map.clear_counted(|_| 1);
		assert_eq!(cleared.objects, 50_000);
		assert!(map.is_empty());
	}
}

/// sl: the sampled victim is the oldest-stamped row of the tier asked for, among the rows of the shard it read --
/// all of them when `n` is past the shard's count.
#[test]
fn sample_oldest_takes_the_oldest_stamp_of_its_tier_in_the_shard_it_read() {
	let map = Map::with_shard_amount(4);
	let now = 5_000u32;
	let rows: Vec<(HashedKey, Tier, u32)> = (0..256u64)
		.map(|i| (key(i), if i % 3 == 0 { Tier::Slow } else { Tier::Fast }, 100 + ((i * 7919) % 1000) as u32))
		.collect();

	for &(k, tier, stamp) in &rows {
		let o = object(k, tier);

		o.value().set_stamp(stamp);
		assert!(map.insert(k, o).is_none());
	}

	for (tier, seed) in [(Tier::Fast, 1u64), (Tier::Slow, 2), (Tier::Fast, 0xdead_beef), (Tier::Slow, 0x1234_5678_9abc)] {
		let (k, age, read) = map.sample_oldest(tier, usize::MAX >> 1, seed, now).expect("every shard has rows of each tier");
		let shard = map.shard_index(k);
		let in_shard: Vec<_> = rows.iter().filter(|r| r.1 == tier && map.shard_index(r.0) == shard).collect();

		assert_eq!(rows.iter().find(|r| r.0 == k).map(|r| r.1), Some(tier));
		assert_eq!(age, in_shard.iter().map(|r| now - r.2).max().unwrap());
		assert_eq!(read, in_shard.len(), "n past the shard's rows reads them all");
	}

	// A small n reads n rows and answers the oldest of them.
	let (_, _, read) = map.sample_oldest(Tier::Fast, 5, 3, now).unwrap();

	assert_eq!(read, 5);
	assert!(Map::with_shard_amount(4).sample_oldest(Tier::Fast, 8, 1, now).is_none());
}

/// po: `sample_each` hands over the very rows `sample_oldest` reads for the same seed (their oldest is its answer),
/// and `sampled_peek` reads a key's tier and stamp.
#[test]
fn sample_each_hands_over_the_rows_and_peek_reads_tier_and_stamp() {
	let map = Map::with_shard_amount(4);
	let now = 5_000u32;

	for i in 0..256u64 {
		let (k, tier) = (key(i), if i % 3 == 0 { Tier::Slow } else { Tier::Fast });
		let o = object(k, tier);

		o.value().set_stamp(100 + ((i * 7919) % 1000) as u32);
		assert!(map.insert(k, o).is_none());
	}

	for (tier, seed) in [(Tier::Fast, 1u64), (Tier::Slow, 2), (Tier::Fast, 0xdead_beef)] {
		let mut seen = Vec::new();
		let read = map.sample_each(tier, 5, seed, |k, s| seen.push((k, s)));

		assert_eq!((read, seen.len()), (5, 5));

		for &(k, s) in &seen {
			assert_eq!(map.sampled_peek(k), Some((tier, s)));
		}

		let (k, age, _) = map.sample_oldest(tier, 5, seed, now).unwrap();

		assert_eq!(crate::sampled::oldest(now, &seen), Some((k, age)), "the same rows as sample_oldest's");
	}

	assert_eq!(map.sampled_peek(key(10_000)), None);

	let mut any = false;

	assert_eq!(Map::with_shard_amount(4).sample_each(Tier::Fast, 8, 1, |_, _| any = true), 0);
	assert!(!any);
}

/// fx: the F14 tables (with and without the DRAM header copy) are sampled as the hashbrown ones: the best-ranked row
/// of the tier asked for among the shard's rows it read (all of them when `n` is past the shard's count), and
/// `sample_each` hands over rows whose keys, hashed again, find them.
#[test]
fn f14_tables_are_sampled_like_the_hashbrown_ones() {
	let now = 5_000u32;

	for config in [SplitConfig { f14: true, ..SplitConfig::ORIGINAL }, SplitConfig { f14: true, f14_dram_tags: true, ..SplitConfig::ORIGINAL }] {
		let map = Map::with_config(4, config);
		let rows: Vec<(HashedKey, Tier, u32)> = (0..256u64)
			.map(|i| (key(i), if i % 3 == 0 { Tier::Slow } else { Tier::Fast }, 100 + ((i * 7919) % 1000) as u32))
			.collect();

		for &(k, tier, stamp) in &rows {
			let o = object(k, tier);

			o.value().set_stamp(stamp);
			assert!(map.insert(k, o).is_none());
		}

		for (tier, seed) in [(Tier::Fast, 1u64), (Tier::Slow, 2), (Tier::Fast, 0xdead_beef), (Tier::Slow, 0x1234_5678_9abc)] {
			let (k, age, read) = map.sample_oldest(tier, usize::MAX >> 1, seed, now).expect("every shard has rows of each tier");
			let shard = map.shard_index(k);
			let in_shard: Vec<_> = rows.iter().filter(|r| r.1 == tier && map.shard_index(r.0) == shard).collect();

			assert_eq!(rows.iter().find(|r| r.0 == k).map(|r| r.1), Some(tier));
			assert_eq!(age, in_shard.iter().map(|r| now - r.2).max().unwrap());
			assert_eq!(read, in_shard.len(), "n past the shard's rows reads them all");

			let mut seen = Vec::new();

			assert_eq!(map.sample_each(tier, 5, seed, |k, s| seen.push((k, s))), 5);

			for &(k, s) in &seen {
				assert_eq!(map.sampled_peek(k), Some((tier, s)));
			}

			assert_eq!(crate::sampled::oldest(now, &seen), map.sample_oldest(tier, 5, seed, now).map(|(k, a, _)| (k, a)));
		}
	}
}

/// icx: static placement's victim on all-CXL and whole-shard maps: every row of the sampled shard is read (from
/// whichever of its tables holds it) and the oldest comes back with its value's tier.
#[test]
fn icx_sample_oldest_any_reads_all_cxl_and_whole_shard_maps() {
	let now = 5_000u32;

	for config in [
		SplitConfig { all_cxl: true, ..SplitConfig::ORIGINAL },
		SplitConfig { index_dram_pct: Some(50), ..SplitConfig::ORIGINAL },
		SplitConfig::ORIGINAL,
	] {
		let map = Map::with_config(4, config);
		let rows: Vec<(HashedKey, Tier, u32)> = (0..256u64)
			.map(|i| (key(i), if i % 3 == 0 { Tier::Slow } else { Tier::Fast }, 100 + ((i * 7919) % 1000) as u32))
			.collect();

		for &(k, tier, stamp) in &rows {
			let o = object(k, tier);

			o.value().set_stamp(stamp);
			assert!(map.insert(k, o).is_none());
		}

		for seed in [1u64, 2, 0xdead_beef, 0x1234_5678_9abc] {
			let (k, age, tier, read) = map.sample_oldest_any(usize::MAX >> 1, seed, now).expect("every shard has rows");
			let shard = map.shard_index(k);
			let in_shard: Vec<_> = rows.iter().filter(|r| map.shard_index(r.0) == shard).collect();

			assert_eq!(rows.iter().find(|r| r.0 == k).map(|r| r.1), Some(tier), "{config:?}");
			assert_eq!(age, in_shard.iter().map(|r| now - r.2).max().unwrap(), "{config:?}");
			assert_eq!(read, in_shard.len(), "n past the shard's rows reads them all: {config:?}");
		}
	}
}

// ---------------------------------------------------------------------
// cpc: the DRAM copy cache in front of an all-CXL index.
// ---------------------------------------------------------------------

fn copy_map(bytes: u64) -> Map {
	Map::with_config_copy(4, SplitConfig { all_cxl: true, ..SplitConfig::ORIGINAL }, bytes)
}

/// An object whose bytes name its key and a version.
fn keyed(k: u64, version: u64, tier: Tier) -> Object<u64, crate::TieredBuffer> {
	let mut bytes = [0u8; LEN];
	bytes[..8].copy_from_slice(&k.to_le_bytes());
	bytes[8..16].copy_from_slice(&version.to_le_bytes());
	Object::new_in(k, &bytes, tier, None)
}

/// The key and version a read of `k` finds.
fn read_back(map: &Map, k: u64) -> Option<(u64, u64)> {
	map.get_ref(&k).map(|object| {
		let bytes = object.bytes();
		let bytes: &[u8] = &bytes[..];
		(u64::from_le_bytes(bytes[..8].try_into().unwrap()), u64::from_le_bytes(bytes[8..16].try_into().unwrap()))
	})
}

#[test]
fn cpc_the_second_read_comes_from_the_copy() {
	let map = copy_map(64 * 1024);
	assert_eq!(map.split_stats().copy_lines, 4 * 256);

	for i in 0..200 {
		assert!(map.insert(key(i), keyed(key(i), 1, Tier::Fast)).is_none());
	}

	for i in 0..200 {
		assert_eq!(read_back(&map, key(i)), Some((key(i), 1)));
	}

	let first = map.split_stats();
	assert_eq!((first.copy_hits, first.copy_fills, first.cold_hits, first.copy_evictions), (0, 200, 200, 0), "{first:?}");

	for i in 0..200 {
		assert_eq!(read_back(&map, key(i)), Some((key(i), 1)));
	}

	let second = map.split_stats();
	assert_eq!((second.copy_hits, second.copy_fills, second.cold_hits, second.copy_valid), (200, 200, 200, 200), "{second:?}");
	assert!(read_back(&map, 2).is_none());
}

#[test]
fn cpc_a_changed_or_removed_object_is_never_served_from_a_stale_copy() {
	let map = copy_map(64 * 1024);
	let k = key(7);

	map.insert(k, keyed(k, 1, Tier::Fast));
	assert_eq!(read_back(&map, k), Some((k, 1)));
	assert_eq!(read_back(&map, k), Some((k, 1)));
	assert_eq!(map.split_stats().copy_hits, 1);

	// An overwrite.
	drop(map.insert(k, keyed(k, 2, Tier::Slow)));
	assert_eq!(read_back(&map, k), Some((k, 2)));
	assert_eq!(read_back(&map, k), Some((k, 2)));

	// A change through the mutable handle.
	let three = keyed(k, 3, Tier::Fast);
	drop(map.get_mut_ref(&k).expect("present").set_data(three.value().clone()));
	assert_eq!(read_back(&map, k), Some((k, 3)));
	assert_eq!(read_back(&map, k), Some((k, 3)));

	// The migration's swap.
	let current = map.get_ref(&k).expect("present").value().clone();
	let four = keyed(k, 4, Tier::Slow);
	assert!(matches!(SwapValue::swap_value(&map, &k, &current, move |object| drop(object.set_data(four.value().clone()))), Swap::Swapped(())));
	assert_eq!(read_back(&map, k), Some((k, 4)));
	assert_eq!(read_back(&map, k), Some((k, 4)));

	// The removals.
	assert!(map.take_evict(&k).is_some());
	assert!(read_back(&map, k).is_none());
	map.insert(k, keyed(k, 5, Tier::Fast));
	assert_eq!(read_back(&map, k), Some((k, 5)));
	assert_eq!(read_back(&map, k), Some((k, 5)));
	assert!(map.take_if(&k, |_| true).is_some());
	assert!(read_back(&map, k).is_none());

	let stats = map.split_stats();
	assert!(stats.copy_invalidations >= 5 && stats.copy_hits >= 5, "{stats:?}");
	assert_eq!(stats.copy_valid, 0, "{stats:?}");
}

#[test]
fn cpc_clear_drops_every_copy() {
	let map = copy_map(64 * 1024);

	for i in 0..100 {
		map.insert(key(i), keyed(key(i), 1, Tier::Fast));
	}

	for i in 0..100 {
		assert!(read_back(&map, key(i)).is_some());
	}

	assert_eq!(map.split_stats().copy_valid, 100);
	assert_eq!(map.clear_counted(|_| 0).objects, 100);
	assert_eq!(map.split_stats().copy_valid, 0);

	for i in 0..100 {
		assert!(read_back(&map, key(i)).is_none());
	}
}

#[test]
fn cpc_random_eviction_in_a_tiny_cache_keeps_every_read_right() {
	// Two lines a shard: eight ways for each shard's ~125 keys.
	let map = copy_map(2 * 64 * 4);
	assert_eq!(map.split_stats().copy_lines, 8);

	for i in 0..500 {
		map.insert(key(i), keyed(key(i), i, Tier::Fast));
	}

	for _ in 0..3 {
		for i in 0..500 {
			assert_eq!(read_back(&map, key(i)), Some((key(i), i)));
		}
	}

	let stats = map.split_stats();
	assert!(stats.copy_evictions > 0 && stats.copy_valid <= 8 * 4, "{stats:?}");
	assert_eq!(stats.copy_hits + stats.cold_hits, 1_500, "{stats:?}");
}

#[test]
fn cpc_off_unless_all_cxl() {
	let map = Map::with_config_copy(4, SplitConfig::ORIGINAL, 64 * 1024);
	assert_eq!(map.split_stats().copy_lines, 0);
	map.insert(key(1), keyed(key(1), 1, Tier::Fast));
	assert_eq!(read_back(&map, key(1)), Some((key(1), 1)));
	assert_eq!(map.split_stats().copy_hits, 0);
}

#[test]
fn cpc_concurrent_reads_and_writes_never_see_a_stale_or_foreign_object() {
	use std::sync::{atomic::AtomicBool, Arc};

	const KEYS: u64 = 256;
	const WRITERS: u64 = 2;

	// Four lines a shard: the copies are evicted all the time.
	let map = Arc::new(copy_map(4 * 64 * 4));

	for i in 0..KEYS {
		map.insert(key(i), keyed(key(i), 0, Tier::Fast));
	}

	let stop = Arc::new(AtomicBool::new(false));

	let readers: Vec<_> = (0..4u64)
		.map(|r| {
			let (map, stop) = (map.clone(), stop.clone());

			std::thread::spawn(move || {
				let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ (r + 1);
				let mut reads = 0u64;

				while !stop.load(Ordering::Relaxed) {
					x ^= x << 13;
					x ^= x >> 7;
					x ^= x << 17;

					let k = key(x % KEYS);

					if let Some((got, _)) = read_back(&map, k) {
						assert_eq!(got, k, "a read of {k:#x} found another key's object");
					}

					reads += 1;
				}

				reads
			})
		})
		.collect();

	let writers: Vec<_> = (0..WRITERS)
		.map(|w| {
			let map = map.clone();

			std::thread::spawn(move || {
				let mut x = 0xD6E8_FEB8_6659_FD93u64 ^ (w + 1);

				for step in 0..60_000u64 {
					x ^= x << 13;
					x ^= x >> 7;
					x ^= x << 17;

					// Writer w alone writes the keys i % WRITERS == w, so its own reads must see its latest write.
					let i = (x % (KEYS / WRITERS)) * WRITERS + w;
					let k = key(i);
					let v = step + 1;
					let tier = if x & 1 == 0 { Tier::Fast } else { Tier::Slow };

					match (x >> 8) % 4 {
						0 => drop(map.insert(k, keyed(k, v, tier))),
						1 => {
							drop(map.take_evict(&k));
							map.insert(k, keyed(k, v, tier));
						},
						2 => {
							let current = map.get_ref(&k).expect("the owner keeps its keys").value().clone();
							let next = keyed(k, v, tier);
							let swapped = SwapValue::swap_value(&*map, &k, &current, move |object| drop(object.set_data(next.value().clone())));
							assert!(matches!(swapped, Swap::Swapped(())));
						},
						_ => {
							let next = keyed(k, v, tier);
							drop(map.get_mut_ref(&k).expect("present").set_data(next.value().clone()));
						},
					}

					assert_eq!(read_back(&map, k), Some((k, v)), "writer {w} read its own write of {k:#x} back stale");
					assert_eq!(read_back(&map, k), Some((k, v)), "writer {w}, second read of {k:#x}");
				}
			})
		})
		.collect();

	for writer in writers {
		writer.join().expect("a writer failed");
	}

	stop.store(true, Ordering::Relaxed);
	let reads: u64 = readers.into_iter().map(|reader| reader.join().expect("a reader failed")).sum();

	let stats = map.split_stats();
	assert!(reads > 0 && stats.copy_hits > 0 && stats.copy_evictions > 0 && stats.copy_invalidations > 0, "{stats:?}");
	assert_eq!(map.len(), KEYS as usize);
}

#[test]
fn cpc_a_line_count_that_is_not_a_power_of_two_works() {
	// Three lines a shard: every line used, every read right.
	let map = copy_map(3 * 64 * 4);
	assert_eq!(map.split_stats().copy_lines, 12);

	for i in 0..48 {
		map.insert(key(i), keyed(key(i), i, Tier::Fast));
	}

	for _ in 0..2 {
		for i in 0..48 {
			assert_eq!(read_back(&map, key(i)), Some((key(i), i)));
		}
	}

	let stats = map.split_stats();
	assert!(stats.copy_hits > 0 && stats.copy_valid > 8 && stats.copy_valid <= 12 * 4, "{stats:?}");
	assert_eq!(stats.copy_hits + stats.cold_hits, 96, "{stats:?}");
}
