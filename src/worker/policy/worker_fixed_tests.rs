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
