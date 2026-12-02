/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, wpp): the prefetch pipeline (`prefetch_pipeline`) in the policy worker's real loop
//! (`PolicyWorker::run`), on an exact-LRU tiered worker (`lru-compact-hybrid`). The same queued events -- sets,
//! two batches of 64 gets, single gets, an overwrite -- handled by `run` with the pipeline off and on leave the same
//! LRU order, and it is the exact one. And a worker takes its settings from the environment.
//!
//! Each test runs in a child process (`alone_in`): `run` waits on the gate's process-global test hooks, which other
//! tests set.

use std::sync::Arc;

use crossbeam_channel::{Sender, unbounded};

use super::{
	PolicyWorker, Tier,
	prefetch_pipeline::Settings,
	reconcile_tests::{FAST, LEN, Objects, publish},
	test_support::{alone_in, alone_in_with_env},
};

use crate::{
	HashedKey, PaperPolicy, TieredBuffer,
	object::overhead::OverheadManager,
	status::AtomicStatus,
	worker::{Worker as _, WorkerEvent},
};

const POLICY: PaperPolicy = PaperPolicy::LruCompactHybrid;

/// Keys set before the gets: about 13x the fast tier (`FAST`, `LEN`-byte values), so most are slow.
const KEYS: u64 = 200;

type LruWorker = PolicyWorker<u64, TieredBuffer>;

/// A tiered LRU worker with no consumers (migrations inline) and its channel's sender kept, so `run` can be fed
/// and stopped; its pipeline as the environment says, or `prefetch`.
fn make_worker(prefetch: Option<Settings>) -> (Sender<WorkerEvent>, LruWorker, Objects) {
	let objects: Objects = crate::new_hybrid_object_map();
	let (tx, rx) = unbounded::<WorkerEvent>();

	let status = Arc::new(AtomicStatus::new(1 << 30, &[POLICY], POLICY).unwrap());
	let overhead_manager = Arc::new(OverheadManager::new(&status));

	// The per-object model the reconcile tests' sizes were written against (S5).
	status.pin_per_object();

	let mut worker = PolicyWorker::new_with_tier_migration(rx, objects.clone(), status, overhead_manager).unwrap();

	worker.migration_queue = None;

	if let Some(prefetch) = prefetch {
		worker.prefetch = prefetch;
	}

	worker.handle_resize_fast_tier(FAST);
	worker.apply_tier_migrations();

	(tx, worker, objects)
}

/// 64 gets: `hits` keys of `1 ..= KEYS` in a scrambled order (a stride coprime to `KEYS` from `start`), then
/// repeats and misses to 64. One repeat is served slow.
fn batch(start: u64, stride: u64, hits: u64) -> Vec<(HashedKey, Option<Tier>)> {
	let key = |i: u64| 1 + (start + i * stride) % KEYS;
	let mut gets: Vec<(HashedKey, Option<Tier>)> = (0..hits).map(|i| (key(i), Some(Tier::Fast))).collect();

	gets.push((key(3), Some(Tier::Slow)));
	gets.push((key(hits / 2), Some(Tier::Fast)));

	while gets.len() < 64 {
		gets.push((10_000 + gets.len() as u64, None));
	}

	gets
}

/// Queues the scenario on `tx` -- every client-side publish done first, as `PaperCache::set` does before it
/// broadcasts -- then `Shutdown`, runs the worker's loop to it, and returns the stack's whole order, oldest first,
/// with the exact LRU order of the same units (a list simulation).
fn scenario(tx: &Sender<WorkerEvent>, worker: &mut LruWorker, objects: &Objects) -> (Vec<HashedKey>, Vec<HashedKey>) {
	let send = |event: WorkerEvent| tx.send(event).expect("the worker's channel");
	let set = |key: HashedKey| {
		let published = publish(&worker.status, &worker.overhead_manager, objects, key, LEN, Tier::Fast);

		WorkerEvent::Set(
			key,
			published.base_size,
			published.resident,
			None,
			published.previous.map(|size| (size, None)),
			published.built,
			published.mark,
			published.placement,
		)
	};

	let mut lru: Vec<HashedKey> = Vec::new();
	let touch = |lru: &mut Vec<HashedKey>, key: HashedKey| {
		if let Some(at) = lru.iter().position(|&k| k == key) {
			lru.remove(at);
			lru.push(key);
		}
	};

	for key in 1..=KEYS {
		send(set(key));
		lru.push(key);
	}

	let first = batch(0, 191, 57);
	let second = batch(17, 77, 60);

	assert_eq!((first.len(), second.len()), (64, 64));

	let events = [
		WorkerEvent::GetBatch(first),
		WorkerEvent::Get(5, Some(Tier::Fast)),
		WorkerEvent::Get(20_000, None),
		set(9),
		WorkerEvent::GetBatch(second),
		WorkerEvent::Get(KEYS, Some(Tier::Fast)),
	];

	for event in events {
		match &event {
			WorkerEvent::GetBatch(gets) => {
				for &(key, served) in gets {
					if served.is_some() {
						touch(&mut lru, key);
					}
				}
			},

			WorkerEvent::Get(key, Some(_)) | WorkerEvent::Set(key, ..) => touch(&mut lru, *key),
			_ => {},
		}

		send(event);
	}

	send(WorkerEvent::Shutdown);

	worker.run().expect("the worker's loop");

	let mut order = Vec::new();

	while let Some(victim) = worker.policy_stack.evict_one() {
		order.push(victim);
	}

	(order, lru)
}

/// The scenario through `PolicyWorker::run` with the pipeline off, then at several distances and both links
/// settings: the same order every time, and it is the exact LRU order -- which the batches changed.
#[test]
fn wpp_the_worker_loop_leaves_the_same_lru_order_with_prefetch_on_and_off() {
	alone_in(module_path!(), "wpp_the_worker_loop_leaves_the_same_lru_order_with_prefetch_on_and_off", || {
		let off = Settings { distance: 0, links: true };

		let (tx, mut worker, objects) = make_worker(Some(off));
		let (off_order, lru) = scenario(&tx, &mut worker, &objects);

		assert_eq!(off_order.len(), KEYS as usize);
		assert_eq!(off_order, lru, "the off run is not the exact LRU order");
		assert_ne!(lru, (1..=KEYS).collect::<Vec<_>>(), "the batches reordered nothing");

		for distance in [1usize, 2, 8, 64, 1024] {
			for links in [true, false] {
				let (tx, mut worker, objects) = make_worker(Some(Settings { distance, links }));
				let (on_order, _) = scenario(&tx, &mut worker, &objects);

				assert_eq!(on_order, off_order, "D={distance} links={links}: the order differs");
			}
		}
	});
}

/// `PAPER_WORKER_PREFETCH=12` and `PAPER_WORKER_PREFETCH_LINKS=off` reach a worker built in that process, and its
/// loop leaves the same order as one with the pipeline off.
#[test]
fn wpp_a_worker_takes_its_pipeline_from_the_environment() {
	let env = [("PAPER_WORKER_PREFETCH", "12"), ("PAPER_WORKER_PREFETCH_LINKS", "off")];

	alone_in_with_env(module_path!(), "wpp_a_worker_takes_its_pipeline_from_the_environment", &env, || {
		let (tx, mut worker, objects) = make_worker(None);

		assert_eq!(worker.prefetch, Settings { distance: 12, links: false });

		let (on_order, lru) = scenario(&tx, &mut worker, &objects);

		let (tx, mut worker, objects) = make_worker(Some(Settings { distance: 0, links: true }));
		let (off_order, _) = scenario(&tx, &mut worker, &objects);

		assert_eq!(on_order, off_order);
		assert_eq!(on_order, lru);
	});
}
