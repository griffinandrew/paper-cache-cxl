/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, wf): fixed placement + policy-worker eviction (`crate::worker_fixed`). The placement rule
//! (static placement's), and a hand-driven LRU worker with the mode on: whatever the fast tier's budget and the hits,
//! nothing moves and no move is counted, the stack tracks every key, and the eviction pass takes the exact LRU order
//! over both tiers. The same sequence with the mode off moves bytes, so the first test is not vacuous.

use super::*;
use super::eviction_watermarks::Watermarks;
use super::reconcile_tests::{FAST, LEN, Objects, Worker, bytes_tier, handle, publish};
use super::test_support::tiered_worker;

use crate::worker_fixed::fits_fast;

use Tier::{Fast, Slow};

const POLICY: PaperPolicy = PaperPolicy::LruCompactHybrid;

/// Where fixed placement leaves `key`'s bytes in these tests: odd keys fast, even keys slow -- what a full fast tier
/// leaves, interleaved in the recency order.
fn built(key: HashedKey) -> Tier {
	match key % 2 {
		1 => Fast,
		_ => Slow,
	}
}

/// A tiered LRU worker over the reconcile tests' 16 KiB fast tier (about fifteen 1,000-byte values), migrations
/// inline (no consumers), the mode on or off.
fn make_worker(fixed: bool) -> (Worker, Objects) {
	let objects: Objects = crate::new_hybrid_object_map();
	let (mut worker, _status, _overhead_manager) = tiered_worker(objects.clone(), 1 << 30, POLICY, true, false);

	worker.fixed = fixed;
	worker.handle_resize_fast_tier(FAST);
	worker.apply_tier_migrations();

	(worker, objects)
}

/// A client's set of `key`, built in `built(key)`, and the worker's handling of its `Set` with the drain after it.
fn set(worker: &mut Worker, objects: &Objects, key: HashedKey) {
	let published = publish(&worker.status, &worker.overhead_manager, objects, key, LEN, built(key));

	handle(worker, key, published);
	worker.apply_tier_migrations();
}

/// A hit on `key`, served from wherever its bytes are, and its drain.
fn hit(worker: &mut Worker, objects: &Objects, key: HashedKey) {
	let served = bytes_tier(objects, key);

	worker.handle_get(key, Some(served));
	worker.apply_tier_migrations();
}

/// Forty keys -- some 40 KB against the 16 KiB tier -- then a hit on every slow key (each a promotion in the original
/// design) and on every other fast one, and the end-of-pass resettle.
fn churn(worker: &mut Worker, objects: &Objects) {
	for key in 1..=40 {
		set(worker, objects, key);
	}

	for key in (2..=40).step_by(2).chain((1..=39).step_by(4)) {
		hit(worker, objects, key);
	}

	worker.publish_gate();
	worker.refresh_tier_gauges();
}

/// `n` eviction passes, each with the cache's size one byte under what it holds and the watermarks at the cap, so
/// each takes exactly the stack's next victim. The victims, in order.
fn evict(worker: &mut Worker, n: usize) -> Vec<HashedKey> {
	let marks = worker.eviction_watermarks;
	let mut taken = Vec::new();

	worker.eviction_watermarks = Watermarks::new(1.0, 1.0);

	for _ in 0..n {
		worker.evicted = Some(Vec::new());

		let used = worker.status.used_size(&POLICY);

		worker.status.set_max_size(used - 1);
		worker.apply_evictions().expect("an eviction pass");
		worker.status.set_max_size(1 << 30);
		worker.apply_tier_migrations();

		let victims = worker.evicted.take().expect("recorded");

		assert_eq!(victims.len(), 1, "one pass, one victim: {victims:?}");
		taken.push(victims[0]);
	}

	worker.eviction_watermarks = marks;

	taken
}

#[test]
fn the_placement_rule_is_static_placements() {
	// eff published: fast while P + v is within fast_frac x eff, the boundary admitted; else slow.
	assert!(fits_fast(1_000, 4_000, 0.5, 100, || 400, || 400));
	assert!(!fits_fast(1_000, 4_000, 0.5, 101, || 400, || 400));

	// eff not published yet (0): the whole tier.
	assert!(fits_fast(0, 4_000, 0.5, 2_000, || 0, || 0));
	assert!(!fits_fast(0, 4_000, 0.5, 2_001, || 0, || 0));

	// The folded P over and the exact one under: fast, as `sampled_fixed_tier` decides; both over: slow.
	assert!(fits_fast(1_000, 4_000, 1.0, 100, || 950, || 900));
	assert!(!fits_fast(1_000, 4_000, 1.0, 100, || 950, || 901));

	// The exact P is read only when the folded one is over.
	assert!(fits_fast(1_000, 4_000, 1.0, 100, || 0, || panic!("the exact P was read")));
}

#[test]
#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
fn in_the_mode_nothing_moves_and_no_move_is_counted() {
	let _serialised = migration_test_lock::lock();
	let (mut worker, objects) = make_worker(true);

	churn(&mut worker, &objects);

	for key in 1..=40 {
		assert_eq!(bytes_tier(&objects, key), built(key), "key {key}'s bytes moved");
	}

	let stats = worker.status.hybrid_stats();

	assert_eq!((stats.promotions, stats.demotions), (0, 0), "{stats:?}");
	assert_eq!((stats.reconcile_applied_to_fast, stats.reconcile_applied_to_slow), (0, 0), "{stats:?}");
	assert_eq!(worker.fixed_stats.moves_dropped.get(), 0, "the stack queued no move");
	assert_eq!(worker.policy_stack.len(), 40, "the stack tracks every key");
	assert_eq!((worker.fixed_stats.sets_fast.get(), worker.fixed_stats.sets_slow.get()), (20, 20));
	assert_eq!((stats.fast_objects, stats.slow_objects), (0, 0), "the stack's notional gauges are not published");
}

#[test]
#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
fn without_the_mode_the_same_sequence_moves_bytes() {
	let _serialised = migration_test_lock::lock();
	let (mut worker, objects) = make_worker(false);

	churn(&mut worker, &objects);

	let moved = (1..=40).filter(|&key| bytes_tier(&objects, key) != built(key)).count();
	let stats = worker.status.hybrid_stats();

	assert!(moved > 0, "nothing moved: {stats:?}");
	assert!(
		stats.promotions + stats.demotions + stats.reconcile_applied_to_fast + stats.reconcile_applied_to_slow > 0,
		"{stats:?}",
	);
}

#[test]
fn in_the_mode_the_eviction_pass_takes_the_lru_order_over_both_tiers() {
	let _serialised = migration_test_lock::lock();
	let (mut worker, objects) = make_worker(true);

	for key in 1..=12 {
		set(&mut worker, &objects, key);
	}

	// Least recent first: 1, 2, ..., 12. The hits reorder it across the tiers.
	for key in [2, 5, 1, 12, 8] {
		hit(&mut worker, &objects, key);
	}

	// Least recent first now: 3 4 6 7 9 10 11 2 5 1 12 8.
	let taken = evict(&mut worker, 7);

	assert_eq!(taken, vec![3, 4, 6, 7, 9, 10, 11], "the LRU order, whatever tier each key is in");

	// The first victim is FAST while slow keys remain: not the slow tier first.
	assert_eq!(built(taken[0]), Fast);
	assert_eq!((worker.fixed_stats.evicted_fast.get(), worker.fixed_stats.evicted_slow.get()), (4, 3));
	assert_eq!(worker.fixed_stats.missed.get(), 0);

	for key in [1, 2, 5, 8, 12] {
		assert_eq!(bytes_tier(&objects, key), built(key), "key {key}'s bytes moved");
	}

	assert_eq!(worker.policy_stack.len(), 5);
	assert_eq!(objects.len(), 5);
}

// ---------------------------------------------------------------------
// rtp phase 2: stack-driven rows (`crate::row_mover`) -- the stack's fast part is the rows kept in DRAM.
// ---------------------------------------------------------------------

/// A hand-driven worker in the mode over a map running the `stack` row policy with a budget of `rows` rows, its
/// movers spawned and its stack's fast budget set as the constructor sets them.
#[cfg(feature = "tiered_object_map")]
fn make_row_worker(policy: PaperPolicy, rows: u64) -> (Worker, Objects) {
	use crate::tiered_object_map::{RowPolicyKind, SplitConfig, TieredObjectMap};

	let objects: Objects = Arc::new(TieredObjectMap::with_row_policy(4, SplitConfig::ORIGINAL, RowPolicyKind::Stack, rows));
	let (mut worker, _status, _overhead_manager) = tiered_worker(objects.clone(), 1 << 30, policy, true, false);

	worker.fixed = true;
	worker.row_mover = Worker::row_mover_for(&objects, policy);
	assert!(worker.row_mover.is_some(), "{policy}: no row movers");

	let budget = worker.fixed_fast_budget();
	worker.policy_stack.resize_fast_tier(budget);
	worker.policy_stack.set_dram_metadata(Some(0));
	worker.apply_tier_migrations();

	(worker, objects)
}

/// With the movers drained: every live key's row is in the table the stack places it in, the DRAM table holds
/// exactly the stack's fast part, and that is within the budget. The fast part's size.
#[cfg(feature = "tiered_object_map")]
fn assert_rows_follow_the_stack(worker: &Worker, objects: &Objects, keys: impl Iterator<Item = HashedKey>, rows: u64) -> usize {
	worker.row_mover.as_ref().expect("movers").flush();

	let mut fast = 0;
	let mut wrong = Vec::new();

	for key in keys {
		let wanted = worker.policy_stack.placement_of(key);
		let row = objects.table_of(&key);

		if row != wanted {
			wrong.push((key, wanted, row));
		}

		fast += usize::from(wanted == Some(Fast));
	}

	assert!(wrong.is_empty(), "{}: rows not where the stack places them, (key, stack, row): {wrong:?}", worker.status.policy());

	assert!(fast as u64 <= rows, "{fast} keys in the stack's fast part, over the budget's {rows} rows");
	assert_eq!(objects.split_stats().fast_rows, fast as u64, "DRAM rows besides the stack's fast part");

	fast
}

#[cfg(feature = "tiered_object_map")]
#[test]
fn rtp_stack_driven_rows_follow_the_stacks_fast_part_and_no_object_moves() {
	let _serialised = migration_test_lock::lock();

	for policy in [PaperPolicy::LruCompactHybrid, PaperPolicy::LfuGlobalCompactHybrid] {
		let (mut worker, objects) = make_row_worker(policy, 10);

		churn(&mut worker, &objects);

		let fast = assert_rows_follow_the_stack(&worker, &objects, 1..=40, 10);

		if policy == PaperPolicy::LruCompactHybrid {
			assert_eq!(fast, 10, "LRU's fast part fills the budget");
		}

		for key in 1..=40 {
			assert_eq!(bytes_tier(&objects, key), built(key), "{policy}: key {key}'s bytes moved");
		}

		assert_eq!(worker.policy_stack.len(), 40);

		let line = worker.row_mover.take().expect("movers").finish();

		assert!(line.starts_with("ROWMOVES rows=10 "), "{line}");
		assert!(!line.contains(" moved_to_cxl=0 "), "{policy}: nothing demoted: {line}");
		assert!(line.contains(" full_waits=0 "), "{line}");
	}
}

#[cfg(feature = "tiered_object_map")]
#[test]
fn rtp_stack_driven_rows_stay_consistent_through_hits_and_evictions() {
	let _serialised = migration_test_lock::lock();
	let (mut worker, objects) = make_row_worker(POLICY, 6);

	for key in 1..=30 {
		set(&mut worker, &objects, key);
	}

	for key in [3, 9, 27, 14, 1, 30, 2] {
		hit(&mut worker, &objects, key);
	}

	assert_rows_follow_the_stack(&worker, &objects, 1..=30, 6);

	// LRU order now: 4 5 6 7 8 10 11 ... -- the victims, whichever table their rows are in.
	let taken = evict(&mut worker, 10);

	assert_eq!(taken, vec![4, 5, 6, 7, 8, 10, 11, 12, 13, 15], "the LRU order");
	assert_eq!(objects.len(), 20);
	assert_eq!(assert_rows_follow_the_stack(&worker, &objects, 1..=30, 6), 6, "the fast part refilled to its budget");

	for key in 1..=30 {
		assert_eq!(bytes_tier_if_any(&objects, key).is_some(), !taken.contains(&key), "key {key}");
	}
}

/// Readers, writers and the stack's moves at once, over a map running the `stack` row policy and real movers: every
/// read finds its own key's object, and with the movers drained every row is in one table, where the last request
/// for it put it (or in DRAM, where its last set filed it, if no request came after).
#[cfg(feature = "tiered_object_map")]
#[test]
fn rtp_stack_driven_rows_under_concurrent_reads_sets_and_moves() {
	use std::sync::atomic::{AtomicBool, Ordering};

	use crate::row_mover::{RowMover, RowMove};
	use crate::tiered_object_map::{RowPolicyKind, SplitConfig, TieredObjectMap};

	let objects: Objects = Arc::new(TieredObjectMap::with_row_policy(4, SplitConfig::ORIGINAL, RowPolicyKind::Stack, 64));
	let keys: Vec<HashedKey> = (1..=256u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1).collect();

	for &key in &keys {
		objects.insert(key, crate::object::Object::new_in(key, &key.to_le_bytes(), built(key), None));
	}

	let (apply, probe) = (objects.clone(), objects.clone());
	let mover = RowMover::spawn(
		64,
		3,
		Arc::new(move |key: HashedKey, tier: Tier| apply.move_row(key, tier)),
		Arc::new(move |key: HashedKey| probe.table_of(&key)),
	);

	let stop = Arc::new(AtomicBool::new(false));
	let readers: Vec<_> = (0..3u64)
		.map(|r| {
			let (objects, keys, stop) = (objects.clone(), keys.clone(), stop.clone());

			std::thread::spawn(move || {
				let mut x = 0x2545_F491_4F6C_DD1Du64 ^ r;

				while !stop.load(Ordering::Relaxed) {
					x ^= x << 13;
					x ^= x >> 7;
					x ^= x << 17;

					let key = keys[(x % keys.len() as u64) as usize];

					if let Some(object) = objects.get_ref(&key) {
						let bytes = object.bytes();
						let bytes: &[u8] = &bytes[..];
						assert_eq!(&bytes[..8], &key.to_le_bytes(), "a read found another key's object");
					}
				}
			})
		})
		.collect();

	// The "stack": requests for random keys, a set (a new row, in DRAM) now and then. One thread, as the worker.
	let mut last = std::collections::HashMap::new();
	let mut x = 0xD6E8_FEB8_6659_FD93u64;

	for _ in 0..50_000 {
		x ^= x << 13;
		x ^= x >> 7;
		x ^= x << 17;

		let key = keys[(x % keys.len() as u64) as usize];

		match (x >> 20) % 8 {
			0 => {
				// Every earlier request applied first: the new row's place is then DRAM until the next one.
				mover.flush();
				drop(objects.take_evict(&key));
				objects.insert(key, crate::object::Object::new_in(key, &key.to_le_bytes(), built(key), None));
				last.insert(key, Fast);
			},
			n => {
				let tier = if n % 2 == 0 { Fast } else { Slow };
				mover.submit(key, tier);
				last.insert(key, tier);
			},
		}
	}

	mover.flush();
	stop.store(true, Ordering::Relaxed);

	for reader in readers {
		reader.join().expect("a reader panicked");
	}

	for &key in &keys {
		assert_eq!(objects.table_of(&key), Some(*last.get(&key).unwrap_or(&Fast)), "key {key:#x}");
		assert_eq!(objects.move_row(key, objects.table_of(&key).unwrap()), RowMove::InPlace);
	}

	let audit = objects.audit();
	assert_eq!(audit.fast_rows + audit.slow_rows, keys.len() as u64, "{audit:?}");

	let line = mover.finish();
	assert!(line.contains(" applied="), "{line}");
}

/// The tier of `key`'s bytes, if the map holds it.
#[cfg(feature = "tiered_object_map")]
fn bytes_tier_if_any(objects: &Objects, key: HashedKey) -> Option<Tier> {
	objects.get_ref(&key).map(|object| object.value().tier())
}

// ---------------------------------------------------------------------
// rsa: the stack-driven rows on the set-associative DRAM table (`tiered_object_map::row_sa`).
// ---------------------------------------------------------------------

/// Keys spread over the shards and lines.
#[cfg(feature = "tiered_object_map")]
fn spread(i: u64) -> HashedKey {
	i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1
}

/// A hand-driven worker in the mode over a map running the stack-driven rows on an SA table of `lines` lines a
/// shard (4 shards), its movers spawned and its stack's budget set as the constructor sets them.
#[cfg(feature = "tiered_object_map")]
fn make_sa_worker(policy: PaperPolicy, lines: usize) -> (Worker, Objects) {
	use crate::tiered_object_map::{RowPolicyKind, SplitConfig, TieredObjectMap};

	let objects: Objects = Arc::new(TieredObjectMap::with_row_table_sa(4, SplitConfig::ORIGINAL, RowPolicyKind::Stack, lines));
	let (mut worker, _status, _overhead_manager) = tiered_worker(objects.clone(), 1 << 30, policy, true, false);

	worker.fixed = true;
	worker.row_mover = Worker::row_mover_for(&objects, policy);
	assert!(worker.row_mover.is_some(), "{policy}: no row movers");
	assert!(worker.row_mover.as_ref().unwrap().note.starts_with("sa_lines_per_shard="), "{}", worker.row_mover.as_ref().unwrap().note);

	let budget = worker.fixed_fast_budget();
	worker.policy_stack.resize_fast_tier(budget);
	worker.policy_stack.set_dram_metadata(Some(0));
	worker.apply_tier_migrations();

	(worker, objects)
}

/// With the movers drained: every key's row is where the stack places it -- a DRAM row it demoted lazily counting as
/// CXL -- except keys it wants in DRAM whose line had no way for them (on CXL, each one a counted conflict); the
/// table never holds more rows than its ways. The conflicted keys.
#[cfg(feature = "tiered_object_map")]
fn assert_sa_rows_follow_the_stack(worker: &Worker, objects: &Objects, keys: &[HashedKey]) -> usize {
	worker.row_mover.as_ref().expect("movers").flush();

	let stats = objects.split_stats();
	let mut conflicted = 0;

	for &key in keys {
		let wanted = worker.policy_stack.placement_of(key);
		let logical = objects.row_logical(&key);

		if wanted == logical {
			continue;
		}

		assert_eq!((wanted, logical, objects.table_of(&key)), (Some(Fast), Some(Slow), Some(Slow)), "{}: key {key:#x} is not where the stack places it, and not a conflict", worker.status.policy());
		conflicted += 1;
	}

	assert!(conflicted as u64 <= stats.conflicts, "{conflicted} keys off their stack placement, {} conflicts counted", stats.conflicts);
	assert!(stats.ways_used <= stats.sa_ways && stats.ways_wanted <= stats.ways_used, "{stats:?}");

	conflicted
}

#[cfg(feature = "tiered_object_map")]
#[test]
fn rsa_stack_rows_follow_the_stack_except_counted_conflicts_and_no_object_moves() {
	let _serialised = migration_test_lock::lock();
	let keys: Vec<HashedKey> = (1..=400).map(spread).collect();

	for policy in [PaperPolicy::LruCompactHybrid, PaperPolicy::LfuGlobalCompactHybrid] {
		// 4 shards x 8 lines x 4 ways = 128 ways; the stack's budget 108 rows of them.
		let (mut worker, objects) = make_sa_worker(policy, 8);
		let dram = objects.table_bytes().0;

		for &key in &keys {
			set(&mut worker, &objects, key);
		}

		for (n, &key) in keys.iter().enumerate() {
			if n % 3 == 0 || n % 7 == 0 {
				hit(&mut worker, &objects, key);
			}
		}

		for &key in keys.iter().take(60) {
			hit(&mut worker, &objects, key);
			hit(&mut worker, &objects, key);
		}

		worker.publish_gate();
		worker.refresh_tier_gauges();

		let conflicted = assert_sa_rows_follow_the_stack(&worker, &objects, &keys);
		let stats = objects.split_stats();

		assert_eq!(objects.table_bytes().0, dram, "{policy}: the DRAM bytes moved");
		assert_eq!(stats.sa_ways, 128);
		assert!(stats.ways_wanted <= 108 + conflicted as u64, "{policy}: {stats:?}");

		for &key in &keys {
			assert_eq!(bytes_tier(&objects, key), built(key), "{policy}: key {key:#x}'s bytes moved");
		}

		let line = worker.row_mover.take().expect("movers").finish();

		assert!(line.contains(" lazy_demotions=") && line.contains(" conflicts="), "{line}");
		assert!(!line.contains(" lazy_demotions=0 "), "{policy}: no demotion: {line}");
		assert!(line.contains(" full_waits=0 "), "{line}");
	}
}

#[cfg(feature = "tiered_object_map")]
#[test]
fn rsa_stack_rows_stay_consistent_through_hits_and_evictions() {
	let _serialised = migration_test_lock::lock();
	let keys: Vec<HashedKey> = (1..=30).map(spread).collect();
	let (mut worker, objects) = make_sa_worker(POLICY, 2);

	for &key in &keys {
		set(&mut worker, &objects, key);
	}

	for i in [3, 9, 27, 14, 1, 30, 2] {
		hit(&mut worker, &objects, spread(i));
	}

	assert_sa_rows_follow_the_stack(&worker, &objects, &keys);

	// LRU order now: 4 5 6 7 8 10 11 ... -- the victims, whichever table their rows are in.
	let taken = evict(&mut worker, 10);
	let want: Vec<HashedKey> = [4, 5, 6, 7, 8, 10, 11, 12, 13, 15].into_iter().map(spread).collect();

	assert_eq!(taken, want, "the LRU order");
	assert_eq!(objects.len(), 20);

	assert_sa_rows_follow_the_stack(&worker, &objects, &keys);

	for &key in &keys {
		assert_eq!(objects.get_ref(&key).is_some(), !taken.contains(&key), "key {key:#x}");
	}
}

// ---------------------------------------------------------------------
// rf14: the stack-driven rows on the fixed F14 DRAM table (`tiered_object_map::row_f14`).
// ---------------------------------------------------------------------

/// A hand-driven worker in the mode over a map running the stack-driven rows on a fixed F14 table of `chunks`
/// chunks a shard (4 shards), its movers spawned and its stack's budget set as the constructor sets them.
#[cfg(feature = "tiered_object_map")]
fn make_f14_worker(policy: PaperPolicy, chunks: usize) -> (Worker, Objects) {
	use crate::tiered_object_map::{RowPolicyKind, SplitConfig, TieredObjectMap};

	let objects: Objects = Arc::new(TieredObjectMap::with_row_table_f14(4, SplitConfig::ORIGINAL, RowPolicyKind::Stack, chunks));
	let (mut worker, _status, _overhead_manager) = tiered_worker(objects.clone(), 1 << 30, policy, true, false);

	worker.fixed = true;
	worker.row_mover = Worker::row_mover_for(&objects, policy);
	assert!(worker.row_mover.is_some(), "{policy}: no row movers");
	assert!(worker.row_mover.as_ref().unwrap().note.starts_with("f14_chunks_per_shard="), "{}", worker.row_mover.as_ref().unwrap().note);

	let budget = worker.fixed_fast_budget();
	worker.policy_stack.resize_fast_tier(budget);
	worker.policy_stack.set_dram_metadata(Some(0));
	worker.apply_tier_migrations();

	(worker, objects)
}

/// With the movers drained: every key's row is where the stack places it, except keys it wants in DRAM whose shard
/// was full (on CXL, each one counted: a refused promotion or a new key filed on CXL); the F14 tables pass their
/// checks and no shard is over its capacity. The keys off their placement.
#[cfg(feature = "tiered_object_map")]
fn assert_f14_rows_follow_the_stack(worker: &Worker, objects: &Objects, keys: &[HashedKey]) -> usize {
	worker.row_mover.as_ref().expect("movers").flush();

	let stats = objects.split_stats();
	let mut full = 0;

	for &key in keys {
		let wanted = worker.policy_stack.placement_of(key);
		let row = objects.table_of(&key);

		if wanted == row {
			continue;
		}

		assert_eq!((wanted, row), (Some(Fast), Some(Slow)), "{}: key {key:#x} is not where the stack places it, and not a full shard's", worker.status.policy());
		full += 1;
	}

	assert!(full as u64 <= stats.rf_shard_full + stats.rf_full_new, "{full} keys off their stack placement, {} + {} counted", stats.rf_shard_full, stats.rf_full_new);
	assert!(stats.rf_rows <= stats.rf_capacity, "{stats:?}");
	objects.rf_check().expect("the F14 invariants");

	full
}

#[cfg(feature = "tiered_object_map")]
#[test]
fn rf14_stack_rows_follow_the_stack_except_full_shards_and_no_object_moves() {
	let _serialised = migration_test_lock::lock();
	let keys: Vec<HashedKey> = (1..=400).map(spread).collect();

	for policy in [PaperPolicy::LruCompactHybrid, PaperPolicy::LfuGlobalCompactHybrid] {
		// 4 shards x 3 chunks x 10 = 120 rows of capacity; the stack's budget 95% of them.
		let (mut worker, objects) = make_f14_worker(policy, 3);
		let dram = objects.table_bytes().0;

		for &key in &keys {
			set(&mut worker, &objects, key);
		}

		for (n, &key) in keys.iter().enumerate() {
			if n % 3 == 0 || n % 7 == 0 {
				hit(&mut worker, &objects, key);
			}
		}

		for &key in keys.iter().take(60) {
			hit(&mut worker, &objects, key);
			hit(&mut worker, &objects, key);
		}

		worker.publish_gate();
		worker.refresh_tier_gauges();

		assert_f14_rows_follow_the_stack(&worker, &objects, &keys);

		let stats = objects.split_stats();

		assert_eq!(objects.table_bytes().0, dram, "{policy}: the DRAM bytes moved");
		assert_eq!((stats.rf_chunks, stats.rf_capacity), (12, 120));

		for &key in &keys {
			assert_eq!(bytes_tier(&objects, key), built(key), "{policy}: key {key:#x}'s bytes moved");
		}

		let line = worker.row_mover.take().expect("movers").finish();

		assert!(line.contains(" shard_full="), "{line}");
		assert!(!line.contains(" moved_to_cxl=0 "), "{policy}: nothing demoted: {line}");
		assert!(line.contains(" lazy_demotions=0 "), "F14 demotes eagerly: {line}");
		assert!(line.contains(" full_waits=0 "), "{line}");
	}
}

#[cfg(feature = "tiered_object_map")]
#[test]
fn rf14_stack_rows_stay_consistent_through_hits_and_evictions() {
	let _serialised = migration_test_lock::lock();
	let keys: Vec<HashedKey> = (1..=30).map(spread).collect();
	let (mut worker, objects) = make_f14_worker(POLICY, 2);

	for &key in &keys {
		set(&mut worker, &objects, key);
	}

	for i in [3, 9, 27, 14, 1, 30, 2] {
		hit(&mut worker, &objects, spread(i));
	}

	assert_f14_rows_follow_the_stack(&worker, &objects, &keys);

	let taken = evict(&mut worker, 10);
	let want: Vec<HashedKey> = [4, 5, 6, 7, 8, 10, 11, 12, 13, 15].into_iter().map(spread).collect();

	assert_eq!(taken, want, "the LRU order");
	assert_eq!(objects.len(), 20);

	assert_f14_rows_follow_the_stack(&worker, &objects, &keys);

	for &key in &keys {
		assert_eq!(objects.get_ref(&key).is_some(), !taken.contains(&key), "key {key:#x}");
	}
}
