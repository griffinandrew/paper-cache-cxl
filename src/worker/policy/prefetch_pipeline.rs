/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, wpp): the policy worker's prefetch pipeline (`PAPER_WORKER_PREFETCH=<D>`), the wpf
//! prototype's ported onto a worker whose gets arrive mostly as `WorkerEvent::GetBatch` (eb).
//!
//! The worker handles a pass as a sequence of UNITS: an event is one unit, except a batch of n gets, which is n
//! (`handle_get` once per get). While it handles unit h, the pipeline hints the stack about three units further on
//! in the same pass, whether they are inside the batch being handled, in a batch after it, or single events:
//!
//! ```text
//!   unit h + 2D            the key's home bucket                       prefetcht0, no load
//!   unit h + D             the node(s) that bucket names                its bucket hinted D units ago
//!   unit h + max(1, D/2)   its node's prev and next (what a relink      the links stage
//!                          writes)                                      (PAPER_WORKER_PREFETCH_LINKS, default on)
//! ```
//!
//! all through `PolicyStack::prefetch_ahead`, a HINT that changes nothing (`&self`). A unit's key is the key whose
//! stack entries handling it touches: a get HIT's (a miss touches nothing: `record_access`) and a `Set`'s; none for
//! any other event. Before a pass's first unit, the buckets of its first 2D units are hinted (the prologue): the
//! steps reach those only from their own distance. Without batches the hints are exactly the wpf prototype's.
//!
//! Look-ahead is O(1) per unit and allocates nothing per pass: one feeder walks the pass 2D units ahead of the unit
//! being handled -- through the rest of the batch being handled, then the events after it -- and drops each unit's
//! key into a ring holding the last 2D + 1, from which the node and links stages read theirs. The ring is
//! (2D + 1) rounded up to a power of two entries (at most 4,096 x 16 B), allocated once per worker.
//!
//! With D = 0 (`PAPER_WORKER_PREFETCH` unset, empty, `0`, `off`, not a whole number) there is no pipeline: the
//! worker's loop is today's. The settings are read once per process, and a worker carries its own copy
//! (`PolicyWorker::prefetch`), which a test that drives a worker sets.

use std::sync::{Once, OnceLock};

use crate::{HashedKey, worker::WorkerEvent};

use super::Tier;

/// The largest distance: a larger setting is capped to it.
pub(crate) const MAX_DISTANCE: usize = 1024;

/// What the worker's pipeline does: its distance D (0: off) and whether its links stage runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settings {
	pub(crate) distance: usize,
	pub(crate) links: bool,
}

impl Settings {
	/// No pipeline: the loop as it was.
	#[allow(dead_code)]
	pub(crate) const OFF: Settings = Settings { distance: 0, links: true };

	/// `PAPER_WORKER_PREFETCH` (`distance_setting`) and `PAPER_WORKER_PREFETCH_LINKS` (`links_setting`), read once
	/// per process.
	pub(crate) fn from_env() -> Settings {
		static SETTINGS: OnceLock<Settings> = OnceLock::new();

		*SETTINGS.get_or_init(|| Settings {
			distance: distance_setting(std::env::var("PAPER_WORKER_PREFETCH").ok().as_deref()),
			links: links_setting(std::env::var("PAPER_WORKER_PREFETCH_LINKS").ok().as_deref()),
		})
	}

	pub(crate) fn on(&self) -> bool {
		self.distance != 0
	}

	/// The startup line, once per process, by the first worker that runs with the pipeline on.
	pub(crate) fn announce(&self) {
		static SAID: Once = Once::new();

		if self.on() {
			SAID.call_once(|| {
				eprintln!(
					"WORKERPREFETCH on: distance={} links={} (policy worker hints: bucket of unit h+2D, node of h+D, links of h+max(1,D/2); GetBatch gets are units)",
					self.distance,
					if self.links { "on" } else { "off" },
				)
			});
		}
	}
}

/// D for a value of `PAPER_WORKER_PREFETCH` (`None`: unset): a whole number, capped at `MAX_DISTANCE`; 0 -- off --
/// when unset, empty, `0`, `off` or not a whole number.
pub(crate) fn distance_setting(value: Option<&str>) -> usize {
	value.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0).min(MAX_DISTANCE)
}

/// The links stage for a value of `PAPER_WORKER_PREFETCH_LINKS` (`None`: unset): on unless `0`, `off`, `false` or
/// `no` (any case).
pub(crate) fn links_setting(value: Option<&str>) -> bool {
	!value.is_some_and(|v| ["0", "off", "false", "no"].iter().any(|off| v.trim().eq_ignore_ascii_case(off)))
}

/// The three hints for one unit: `(bucket, node, links)`, `PolicyStack::prefetch_ahead`'s arguments.
pub(crate) type Hints = (Option<HashedKey>, Option<HashedKey>, Option<HashedKey>);

/// What one event is to the pipeline: one unit, with its key or none, or a batch's gets, one unit each.
#[derive(Clone, Copy)]
enum Units<'a> {
	One(Option<HashedKey>),
	Batch(&'a [(HashedKey, Option<Tier>)]),
}

/// The units of `event`: a get hit's key and a set's; a batch's gets; nothing for anything else (a miss touches no
/// stack entry, and the rest are rare).
#[inline(always)]
fn units(event: &WorkerEvent) -> Units<'_> {
	match event {
		WorkerEvent::GetBatch(gets) => Units::Batch(gets),
		WorkerEvent::Get(key, Some(_)) => Units::One(Some(*key)),
		WorkerEvent::Set(key, ..) => Units::One(Some(*key)),
		_ => Units::One(None),
	}
}

/// One worker's pipeline. Driven exactly as `PolicyWorker::run` drives it, per pass:
///
/// ```text
///   begin(&events, bucket)                       before the pass's first event
///   for each event taken from the pass:
///       enter()
///       not a batch:  step(&[], rest)            before handling it
///       a batch:      step(&gets, rest)          before handling each of its gets
/// ```
///
/// `rest` being the events after the one taken (`Drain::as_slice`).
pub(crate) struct Pipeline {
	distance: usize,

	/// The links stage's distance, max(1, D/2); 0 when the stage is off.
	links: usize,

	/// The keys of units h+1 ..= h+2D (some older), unit u at `u & mask`.
	ring: Box<[Option<HashedKey>]>,
	mask: usize,

	/// The unit `step` is called for next: the steps taken this pass.
	unit: usize,

	/// The event being handled, as an index into the pass (`usize::MAX` before the first `enter`).
	current: usize,

	/// The feeder: the event holding the next unit to feed, as an index into the pass, and that unit's place in it
	/// (a batch's get; 0 otherwise).
	feed_event: usize,
	feed_inner: usize,
}

impl Pipeline {
	/// The pipeline for `settings`; `None` when they are off.
	pub(crate) fn new(settings: Settings) -> Option<Pipeline> {
		if !settings.on() {
			return None;
		}

		let distance = settings.distance.min(MAX_DISTANCE);
		let size = (2 * distance + 1).next_power_of_two();

		Some(Pipeline {
			distance,
			links: match settings.links {
				true => (distance / 2).max(1),
				false => 0,
			},
			ring: vec![None; size].into_boxed_slice(),
			mask: size - 1,
			unit: 0,
			current: usize::MAX,
			feed_event: 0,
			feed_inner: 0,
		})
	}

	/// A pass of `events` starts: the feeder goes to its first unit and feeds its first 2D, and `bucket` is called
	/// with each of their keys (the prologue). An empty pass has no units: nothing.
	pub(crate) fn begin(&mut self, events: &[WorkerEvent], mut bucket: impl FnMut(HashedKey)) {
		self.unit = 0;
		self.current = usize::MAX;
		self.feed_event = 0;
		self.feed_inner = 0;

		if events.is_empty() {
			return;
		}

		for unit in 0..2 * self.distance {
			let key = self.feed(|i| events.get(i).map(units));

			self.ring[unit & self.mask] = key;

			if let Some(key) = key {
				bucket(key);
			}
		}
	}

	/// The worker took the pass's next event.
	#[inline(always)]
	pub(crate) fn enter(&mut self) {
		self.current = self.current.wrapping_add(1);
	}

	/// The hints to give before the worker handles its next unit h: the keys of units h+2D, h+D and
	/// h+max(1, D/2) (`None` past the pass's end, for a unit with no key, and for links when the stage is off).
	/// `batch` is the event being handled's gets when it is a batch (the whole batch, not what is left of it), else
	/// empty; `rest` the events after it.
	#[inline]
	pub(crate) fn step(&mut self, batch: &[(HashedKey, Option<Tier>)], rest: &[WorkerEvent]) -> Hints {
		let h = self.unit;
		let current = self.current;

		self.unit = h + 1;

		// Unit h+2D. The feeder is never behind the event being handled: unit h is in it, and h+2D > h. It is IN
		// that event only when that event is a batch with more than 2D gets left.
		let ahead = self.feed(|i| match i == current {
			true => Some(Units::Batch(batch)),
			false => i.checked_sub(current.wrapping_add(1)).and_then(|j| rest.get(j)).map(units),
		});

		let d = self.distance;

		// The slot unit h+2D takes held unit h+2D-size <= h-1: handled.
		self.ring[(h + 2 * d) & self.mask] = ahead;

		let node = self.ring[(h + d) & self.mask];
		let links = match self.links {
			0 => None,
			l => self.ring[(h + l) & self.mask],
		};

		(ahead, node, links)
	}

	/// The feeder's next unit's key, and the feeder moved past it; `None`, and the feeder left where it is, once
	/// `at` (the event at an index of the pass) has no event: past the pass's end. A batch with no gets has no unit
	/// and is passed over.
	#[inline]
	fn feed<'a>(&mut self, at: impl Fn(usize) -> Option<Units<'a>>) -> Option<HashedKey> {
		loop {
			match at(self.feed_event)? {
				Units::One(key) => {
					self.feed_event += 1;
					self.feed_inner = 0;

					return key;
				},

				Units::Batch(gets) => match gets.get(self.feed_inner) {
					Some(&(key, served)) => {
						self.feed_inner += 1;

						if self.feed_inner == gets.len() {
							self.feed_event += 1;
							self.feed_inner = 0;
						}

						return served.map(|_| key);
					},

					None => {
						self.feed_event += 1;
						self.feed_inner = 0;
					},
				},
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	use crate::worker::policy::Placement;

	/// xorshift64*: the passes must not depend on anything but the seed.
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

	fn get(rng: &mut Rng) -> (HashedKey, Option<Tier>) {
		let key = 1 + rng.below(500);

		match rng.below(4) {
			0 => (key, None),
			1 => (key, Some(Tier::Slow)),
			_ => (key, Some(Tier::Fast)),
		}
	}

	/// `n` events: single gets (hits and misses), batches of 0 to 64 gets (full ones often), sets and deletes.
	fn pass(seed: u64, n: usize) -> Vec<WorkerEvent> {
		let mut rng = Rng(seed | 1);

		(0..n)
			.map(|_| match rng.below(10) {
				0..=2 => {
					let (key, served) = get(&mut rng);

					WorkerEvent::Get(key, served)
				},

				3..=5 => {
					let len = match rng.below(3) {
						0 => 64,
						_ => rng.below(65) as usize,
					};

					WorkerEvent::GetBatch((0..len).map(|_| get(&mut rng)).collect())
				},

				6..=8 => WorkerEvent::Set(1 + rng.below(500), 100, 40, None, None, Tier::Fast, 0, Placement::Normal),

				_ => WorkerEvent::Del(1 + rng.below(500), None),
			})
			.collect()
	}

	/// The reference: the key of every unit of the pass, in order.
	fn flatten(events: &[WorkerEvent]) -> Vec<Option<HashedKey>> {
		let mut keys = Vec::new();

		for event in events {
			match event {
				WorkerEvent::GetBatch(gets) => keys.extend(gets.iter().map(|&(key, served)| served.map(|_| key))),
				WorkerEvent::Get(key, served) => keys.push(served.map(|_| *key)),
				WorkerEvent::Set(key, ..) => keys.push(Some(*key)),
				_ => keys.push(None),
			}
		}

		keys
	}

	/// One pass driven exactly as `PolicyWorker::run` drives it: the prologue's buckets, and each step's hints.
	fn drive(pipeline: &mut Pipeline, mut events: Vec<WorkerEvent>) -> (Vec<HashedKey>, Vec<Hints>) {
		let mut prologue = Vec::new();
		let mut hints = Vec::new();

		pipeline.begin(&events, |key| prologue.push(key));

		let mut pending = events.drain(..);

		while let Some(event) = pending.next() {
			pipeline.enter();

			match event {
				WorkerEvent::GetBatch(gets) => {
					for _ in gets.iter() {
						hints.push(pipeline.step(&gets, pending.as_slice()));
					}
				},

				_ => hints.push(pipeline.step(&[], pending.as_slice())),
			}
		}

		(prologue, hints)
	}

	/// Every unit's hints are the keys of the units 2D, D and max(1, D/2) after it in the pass -- inside the batch
	/// being handled, in the events after it, across empty batches and single events alike -- and the prologue's
	/// are the first 2D units' keys. Two passes through one pipeline: `begin` resets it.
	#[test]
	fn wpp_the_hints_are_the_units_2d_d_and_half_d_ahead_across_batches() {
		for seed in [1u64, 7, 0x9E37_79B9] {
			for n in [0usize, 1, 2, 5, 40, 600] {
				let events = pass(seed, n);
				let keys = flatten(&events);
				let at = |unit: usize| keys.get(unit).copied().flatten();

				for distance in [1usize, 2, 3, 8, 16, 33, 64, 1024] {
					for links in [true, false] {
						let mut pipeline = Pipeline::new(Settings { distance, links }).expect("on");

						for round in 0..2 {
							let (prologue, hints) = drive(&mut pipeline, events.clone());
							let what = format!("seed {seed} n={n} D={distance} links={links} round {round}");

							assert_eq!(
								prologue,
								keys.iter().take(2 * distance).flatten().copied().collect::<Vec<_>>(),
								"{what}: prologue",
							);
							assert_eq!(hints.len(), keys.len(), "{what}: one step per unit");

							for (h, hint) in hints.iter().enumerate() {
								let link = match links {
									true => at(h + (distance / 2).max(1)),
									false => None,
								};

								assert_eq!(*hint, (at(h + 2 * distance), at(h + distance), link), "{what}: unit {h}");
							}
						}
					}
				}
			}
		}
	}

	/// The passes this was built for are not vacuous: they hold full batches, empty ones, and look-ahead across a
	/// batch's end.
	#[test]
	fn wpp_the_test_passes_hold_full_and_empty_batches() {
		let events = pass(7, 600);
		let lens: Vec<usize> = events
			.iter()
			.filter_map(|event| match event {
				WorkerEvent::GetBatch(gets) => Some(gets.len()),
				_ => None,
			})
			.collect();

		assert!(lens.contains(&64));
		assert!(lens.contains(&0));
		assert!(flatten(&events).len() > 2 * events.len());
	}

	/// Without batches the hints are the wpf prototype's, which looked D events ahead in the drain's rest.
	#[test]
	fn wpp_without_batches_the_hints_are_the_wpf_prototypes() {
		// The wpf prototype's `stack_key` and `prefetch_ahead`, verbatim but for returning the hints.
		fn stack_key(event: &WorkerEvent) -> Option<HashedKey> {
			match event {
				WorkerEvent::Get(key, Some(_)) => Some(*key),
				WorkerEvent::Set(key, ..) => Some(*key),
				_ => None,
			}
		}

		fn wpf(rest: &[WorkerEvent], distance: usize, links: bool) -> Hints {
			let key = |ahead: usize| rest.get(ahead - 1).and_then(stack_key);
			let links = match links {
				true => key((distance / 2).max(1)),
				false => None,
			};

			(key(2 * distance), key(distance), links)
		}

		let events: Vec<WorkerEvent> =
			pass(11, 3_000).into_iter().filter(|event| !matches!(event, WorkerEvent::GetBatch(_))).collect();

		for distance in [1usize, 2, 8, 64] {
			for links in [true, false] {
				let mut pipeline = Pipeline::new(Settings { distance, links }).expect("on");
				let (_, hints) = drive(&mut pipeline, events.clone());

				for (i, hint) in hints.iter().enumerate() {
					assert_eq!(*hint, wpf(&events[i + 1..], distance, links), "D={distance} links={links} event {i}");
				}
			}
		}
	}

	#[test]
	fn wpp_the_distance_is_off_unless_a_whole_number() {
		assert_eq!(distance_setting(None), 0);
		assert_eq!(distance_setting(Some("")), 0);
		assert_eq!(distance_setting(Some("0")), 0);
		assert_eq!(distance_setting(Some("off")), 0);
		assert_eq!(distance_setting(Some("-3")), 0);
		assert_eq!(distance_setting(Some(" 8 ")), 8);
		assert_eq!(distance_setting(Some("16")), 16);
		assert_eq!(distance_setting(Some("1000000")), 1024);

		assert!(Pipeline::new(Settings::OFF).is_none());
		assert!(Pipeline::new(Settings { distance: 0, links: false }).is_none());
	}

	#[test]
	fn wpp_the_links_stage_is_on_unless_turned_off() {
		assert!(links_setting(None));
		assert!(links_setting(Some("")));
		assert!(links_setting(Some("1")));
		assert!(links_setting(Some("on")));
		assert!(!links_setting(Some("0")));
		assert!(!links_setting(Some("off")));
		assert!(!links_setting(Some(" OFF ")));
		assert!(!links_setting(Some("false")));
		assert!(!links_setting(Some("no")));
	}
}
