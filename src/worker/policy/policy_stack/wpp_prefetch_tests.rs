/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, wpp): the policy worker's prefetch pipeline (`PAPER_WORKER_PREFETCH`,
//! `worker::policy::prefetch_pipeline`) changes nothing a stack does. The wpf prototype's tests, ported to the
//! current worker: its passes now carry `GetBatch` events (eb), whose gets the pipeline treats as units.
//!
//! Each test replays ONE deterministic event sequence -- hits, misses, batches of 0 to 64 gets, fresh sets and
//! overwrites of varied sizes, deletes, and capacity evictions -- into two stacks of the same design: one handled the
//! way the worker handles a pass with the pipeline off, the other with it on at a given distance, driven exactly as
//! `PolicyWorker::run` drives it (`begin`, `enter`, a `step` per unit, `Drain::as_slice` look-ahead). After every
//! unit the two must agree on the migrations logged, the evictions, and the tier books; at the end, on the whole
//! order (every key evicted, in order).

use super::{
	ClockCompactHybridStack, FifoCompactHybridStack, HashedKey, LruCompactHybridStack, Placement, PolicyStack, SetEvent,
	Tier, TwoQCompactHybridStack, drain_target,
};

use crate::worker::{
	WorkerEvent,
	policy::prefetch_pipeline::{Pipeline, Settings},
};

/// xorshift64*: the sequence must not depend on anything but the seed.
struct Rng(u64);

impl Rng {
	fn next(&mut self) -> u64 {
		let mut x = self.0;
		x ^= x >> 12;
		x ^= x << 25;
		x ^= x >> 27;
		self.0 = x;
		x.wrapping_mul(0x2545_F491_4F6C_DD1D)
	}

	fn below(&mut self, n: u64) -> u64 {
		self.next() % n
	}
}

/// A skewed key in `1 ..= keys`, so hits repeat and relinks find their neighbours moved.
fn skewed(rng: &mut Rng, keys: u64) -> HashedKey {
	1 + (rng.below(keys) * rng.below(keys) / keys)
}

/// One get of a key the sequence set (a hit, served fast or slow) or not (a miss).
fn get(rng: &mut Rng, sizes: &[u32], key: HashedKey) -> (HashedKey, Option<Tier>) {
	match sizes[key as usize] {
		0 => (key, None),
		_ => (key, Some(if rng.below(4) == 0 { Tier::Slow } else { Tier::Fast })),
	}
}

/// `n` events over `keys` keys, from `seed`. Gets are hits on tracked-looking keys and misses on others, single or
/// in batches of 0 to 64 (a third of them full); sets mix fresh keys and overwrites, some resized.
fn sequence(seed: u64, keys: u64, n: usize) -> Vec<WorkerEvent> {
	let mut rng = Rng(seed | 1);
	let mut sizes = vec![0u32; keys as usize + 1];
	let mut events = Vec::with_capacity(n);

	for _ in 0..n {
		let key = skewed(&mut rng, keys);
		let roll = rng.below(100);

		let event = match roll {
			0..=39 => {
				let (key, served) = get(&mut rng, &sizes, key);

				WorkerEvent::Get(key, served)
			},

			40..=54 => {
				let len = match rng.below(3) {
					0 => 64,
					_ => rng.below(65) as usize,
				};

				let gets = (0..len)
					.map(|_| match rng.below(12) {
						0 => (keys + 1 + rng.below(1_000), None),
						_ => {
							let key = skewed(&mut rng, keys);

							get(&mut rng, &sizes, key)
						},
					})
					.collect();

				WorkerEvent::GetBatch(gets)
			},

			55..=59 => WorkerEvent::Get(keys + 1 + rng.below(1_000), None),

			60..=94 => {
				let size = match (sizes[key as usize], rng.below(3)) {
					(old, 0) if old != 0 => old,
					_ => 200 + rng.below(1_800) as u32,
				};
				let previous = (sizes[key as usize] != 0).then(|| (sizes[key as usize], None));

				sizes[key as usize] = size;

				WorkerEvent::Set(key, size, 40, None, previous, Tier::Fast, 0, Placement::Normal)
			},

			_ => {
				sizes[key as usize] = 0;

				WorkerEvent::Del(key, None)
			},
		};

		events.push(event);
	}

	events
}

/// What one handled unit left behind, for the comparison.
#[derive(Debug, PartialEq, Eq)]
struct Step {
	migrations: Vec<(HashedKey, Tier)>,
	evicted: Vec<HashedKey>,
	fast: (u64, usize),
	slow: (u64, usize),
	len: usize,
}

/// One unit -- an event, or one get of a batch -- as the policy worker's handlers drive the stack.
fn handle(stack: &mut dyn PolicyStack, event: &WorkerEvent, budget: u64) -> Step {
	match event {
		WorkerEvent::Get(key, served) => stack.record_access(*key, served.is_some()),

		WorkerEvent::Set(key, size, resident, _, previous, _, _, placement) => {
			let event = match previous {
				None => SetEvent::Fresh,
				Some((old, _)) => SetEvent::Replaced { resized: old != size },
			};

			stack.insert_placed(*key, *size, *resident, event, *placement);
		},

		WorkerEvent::Del(key, _) => stack.remove(*key),

		_ => {},
	}

	// The capacity eviction: the worker's loop, against a byte budget.
	let mut evicted = Vec::new();

	while stack.fast_bytes_used() + stack.slow_bytes_used() > budget {
		match stack.evict_one() {
			Some(victim) => evicted.push(victim),
			None => break,
		}
	}

	Step {
		migrations: stack.drain_tier_migrations(),
		evicted,
		fast: (stack.fast_bytes_used() as u64, stack.fast_object_count()),
		slow: (stack.slow_bytes_used() as u64, stack.slow_object_count()),
		len: stack.len(),
	}
}

/// The events in passes of `pass`, each pass handled as `PolicyWorker::run` handles one -- with the pipeline at
/// `settings` -- and every unit's step recorded; then the whole remaining order, by evicting everything.
fn replay(
	stack: &mut dyn PolicyStack,
	events: &[WorkerEvent],
	pass: usize,
	settings: Settings,
	budget: u64,
) -> (Vec<Step>, Vec<HashedKey>) {
	let mut steps = Vec::with_capacity(events.len());
	let mut prefetch = Pipeline::new(settings);

	for chunk in events.chunks(pass) {
		let mut batch: Vec<WorkerEvent> = chunk.to_vec();

		if let Some(pipeline) = prefetch.as_mut() {
			let hinted = &*stack;

			pipeline.begin(&batch, |key| hinted.prefetch_ahead(Some(key), None, None));
		}

		let mut pending = batch.drain(..);

		while let Some(event) = pending.next() {
			if let Some(pipeline) = prefetch.as_mut() {
				pipeline.enter();

				if !matches!(event, WorkerEvent::GetBatch(_)) {
					let (bucket, node, links) = pipeline.step(&[], pending.as_slice());

					stack.prefetch_ahead(bucket, node, links);
				}
			}

			match event {
				WorkerEvent::GetBatch(gets) => {
					for &(key, served) in gets.iter() {
						if let Some(pipeline) = prefetch.as_mut() {
							let (bucket, node, links) = pipeline.step(&gets, pending.as_slice());

							stack.prefetch_ahead(bucket, node, links);
						}

						steps.push(handle(stack, &WorkerEvent::Get(key, served), budget));
					}
				},

				event => steps.push(handle(stack, &event, budget)),
			}
		}
	}

	let mut order = Vec::new();

	while let Some(victim) = stack.evict_one() {
		order.push(victim);
	}

	(steps, order)
}

const OFF: Settings = Settings { distance: 0, links: true };

/// Builds two stacks with `make`, replays the same sequence with the pipeline off and at every distance, and holds
/// every run to the off run, unit by unit.
fn identical_with_and_without(promotes: bool, make: impl Fn() -> Box<dyn PolicyStack>) {
	let _ratio = drain_target::pin(drain_target::FIXTURE_RATIO);

	for seed in [1u64, 0x9E37_79B9] {
		let events = sequence(seed, 3_000, 12_000);
		let budget = 1_500_000;

		let (off_steps, off_order) = replay(&mut *make(), &events, 4_096, OFF, budget);

		// Sanity: the sequence exercises what the comparison is about.
		assert!(off_steps.len() > 2 * events.len(), "the batches hold most of the units");
		assert!(off_steps.iter().any(|s| !s.evicted.is_empty()), "no capacity eviction");
		assert!(off_steps.iter().any(|s| s.migrations.iter().any(|m| m.1 == Tier::Slow)), "no demotion");
		assert!(!promotes || off_steps.iter().any(|s| s.migrations.iter().any(|m| m.1 == Tier::Fast)), "no promotion");

		for (distance, links) in [(1, true), (2, true), (8, true), (8, false), (16, true), (64, true), (1024, true)] {
			for pass in [4_096, 7, 1] {
				let settings = Settings { distance, links };
				let (on_steps, on_order) = replay(&mut *make(), &events, pass, settings, budget);

				// The pass length changes nothing either: `off` is one length, and a stack does not see passes.
				assert_eq!(on_steps.len(), off_steps.len());

				for (i, (on, off)) in on_steps.iter().zip(&off_steps).enumerate() {
					assert_eq!(on, off, "seed {seed} D={distance} links={links} pass={pass}: unit {i} differs");
				}

				assert_eq!(on_order, off_order, "seed {seed} D={distance} links={links} pass={pass}: final order differs");
			}
		}
	}
}

#[test]
fn wpp_lru_is_identical_with_the_prefetch_pipeline_on_and_off() {
	identical_with_and_without(true, || Box::new(LruCompactHybridStack::new(400_000)));
}

#[test]
fn wpp_fifo_is_identical_with_the_prefetch_pipeline_on_and_off() {
	identical_with_and_without(false, || Box::new(FifoCompactHybridStack::new(400_000)));
}

#[test]
fn wpp_clock_is_identical_with_the_prefetch_pipeline_on_and_off() {
	identical_with_and_without(true, || Box::new(ClockCompactHybridStack::new(400_000)));
}

#[test]
fn wpp_two_q_is_identical_with_the_prefetch_pipeline_on_and_off() {
	identical_with_and_without(true, || Box::new(TwoQCompactHybridStack::new(0.5, 1_500_000, 400_000)));
}

/// ONE batch of 64 gets -- hits in a scrambled order, repeats, misses, a slow-served hit -- between single events,
/// into an LRU stack of 300 keys: the order it leaves is the same with the pipeline off and at every distance, pass
/// length and links setting, and it is the exact LRU order (a list simulation), so the batch did reorder.
#[test]
fn wpp_a_batch_of_64_gets_leaves_the_same_lru_order_with_prefetch_on_and_off() {
	let _ratio = drain_target::pin(drain_target::FIXTURE_RATIO);

	const KEYS: u64 = 300;

	let set = |key: HashedKey| WorkerEvent::Set(key, 1_000, 40, None, None, Tier::Fast, 0, Placement::Normal);
	let mut events: Vec<WorkerEvent> = (1..=KEYS).map(set).collect();

	// The batch: 64 gets, keys 7, 14, ... scrambled by a multiplier mod 300, with three repeats and four misses.
	let mut gets: Vec<(HashedKey, Option<Tier>)> =
		(0..57u64).map(|i| (1 + (i * 7 * 113) % KEYS, Some(Tier::Fast))).collect();

	gets.extend([(1 + (3 * 7 * 113) % KEYS, Some(Tier::Fast)), (1 + (40 * 7 * 113) % KEYS, Some(Tier::Slow))]);
	gets.push((1 + (3 * 7 * 113) % KEYS, Some(Tier::Fast)));
	gets.extend((0..4).map(|i| (10_000 + i, None)));
	assert_eq!(gets.len(), 64);

	events.push(WorkerEvent::Get(5, Some(Tier::Fast)));
	events.push(WorkerEvent::GetBatch(gets.clone()));
	events.push(set(9));
	events.push(WorkerEvent::Get(KEYS, Some(Tier::Fast)));

	// The exact LRU order, oldest first: a list simulation of the same units.
	let mut lru: Vec<HashedKey> = (1..=KEYS).collect();
	let touch = |lru: &mut Vec<HashedKey>, key: HashedKey| {
		if let Some(at) = lru.iter().position(|&k| k == key) {
			lru.remove(at);
			lru.push(key);
		}
	};

	touch(&mut lru, 5);

	for &(key, served) in &gets {
		if served.is_some() {
			touch(&mut lru, key);
		}
	}

	touch(&mut lru, 9);
	touch(&mut lru, KEYS);

	let budget = u64::MAX;
	let make = || LruCompactHybridStack::new(100_000);

	let (off_steps, off_order) = replay(&mut make(), &events, events.len(), OFF, budget);

	assert_eq!(off_order, lru, "the off run is not the exact LRU order");
	assert_ne!(lru[..KEYS as usize - 60], (1..=KEYS - 60).collect::<Vec<_>>()[..], "the batch reordered nothing");

	for distance in [1usize, 2, 3, 8, 32, 64, 1024] {
		for links in [true, false] {
			for pass in [events.len(), 301, 302, 1] {
				let (on_steps, on_order) = replay(&mut make(), &events, pass, Settings { distance, links }, budget);

				assert_eq!(on_steps, off_steps, "D={distance} links={links} pass={pass}: the steps differ");
				assert_eq!(on_order, off_order, "D={distance} links={links} pass={pass}: the order differs");
			}
		}
	}
}

/// Hints on an empty stack, a cleared one, absent keys and removed keys are harmless, and change nothing.
#[test]
fn wpp_hints_on_absent_removed_and_cleared_keys_are_harmless() {
	let mut stack = LruCompactHybridStack::new(10_000);

	stack.prefetch_ahead(Some(1), Some(1), Some(1));

	for key in 1..=100 {
		stack.insert(key, 100);
	}

	for key in 1..=50 {
		stack.remove(key);
	}

	for key in 0..=200 {
		stack.prefetch_ahead(Some(key), Some(key), Some(key));
	}

	assert_eq!(stack.len(), 50);

	stack.clear();

	for key in 0..=200 {
		stack.prefetch_ahead(Some(key), Some(key), Some(key));
	}

	assert_eq!(stack.len(), 0);
	assert_eq!(stack.evict_one(), None);
}
