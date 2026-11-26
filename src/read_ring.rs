/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, rg): LOSSY READ RINGS for the policy worker's GET-hit events, after Caffeine's read buffer.
//! Off unless `PAPER_READ_RING=<slots>` is set.
//!
//! A hit (fast- or slow-served) no longer goes through the worker's channel: the reading thread writes its key and
//! tier into a small ring of its own stripe (`PAPER_READ_RING_STRIPES`, 16; a thread keeps the stripe it was first
//! given, so with up to that many client threads each has its own). When the stripe is full, or another thread won
//! the slot, the event is DROPPED: the read still returns its value, the policy just never sees that access. The
//! policy worker drains the stripes at every pass, after the channel's events, so a pass applies the sets, deletes and
//! misses queued before it first; with a pass bound (`PAPER_WORKER_PASS_EVENTS`) the rings get only what room the
//! channel left, so under pressure the reads are what gets dropped. Misses, sets, deletes and every other event keep
//! the lossless channel.
//!
//! What dropping costs: a dropped fast hit is a missing recency touch; a dropped slow hit is a promotion not made
//! (and a missing touch). That is the point under load -- most promotions are demoted again within seconds -- and a
//! cost to the hit ratio otherwise. `READRING_STATS` (at the worker's shutdown) counts what was pushed and dropped.
//!
//! A stripe is a bounded multi-producer, single-consumer ring of `(seq, key)` slots: a producer claims slot `t` by
//! moving the tail from `t` to `t + 1` (one compare-exchange; losing it drops the event), writes the key, then
//! publishes `seq = t + 1` (with the tier in its top bit). The consumer reads slots from its head while their `seq`
//! says they are written, then moves the head. A slot is reused only once the head has passed it.

use std::sync::{
	OnceLock,
	atomic::{
		AtomicU64, AtomicUsize,
		Ordering::{Acquire, Relaxed, Release},
	},
};

use crate::{HashedKey, Tier, worker::WorkerEvent};

/// The top bit of a slot's `seq`: the hit was served from the fast tier.
const FAST: u64 = 1 << 63;

struct Slot {
	seq: AtomicU64,
	key: AtomicU64,
}

/// The producers' side of a stripe, on a line of its own.
#[repr(align(128))]
struct Prod {
	tail: AtomicU64,
	full: AtomicU64,
	raced: AtomicU64,
}

/// The consumer's side, on another.
#[repr(align(128))]
struct Cons {
	head: AtomicU64,
}

struct Stripe {
	p: Prod,
	c: Cons,
	slots: Box<[Slot]>,
}

pub struct ReadRings {
	stripes: Box<[Stripe]>,
	stripe_mask: usize,
	slot_mask: u64,
	cap: u64,
	/// Where the next drain starts, so a bounded drain does not always favour the first stripes.
	next: AtomicUsize,
	drained: AtomicU64,
	/// rf (`PAPER_READ_RING_FIRST=1`): the worker drains every ring BEFORE the channel, outside the pass bound
	/// (Caffeine's order: read buffer, then write buffer), instead of after it in the room the channel left.
	first: bool,
}

/// The stripe a thread keeps: handed out in order at its first push.
fn stripe_index() -> usize {
	static NEXT: AtomicUsize = AtomicUsize::new(0);

	thread_local! {
		static IDX: usize = NEXT.fetch_add(1, Relaxed);
	}

	IDX.with(|i| *i)
}

impl ReadRings {
	/// Rings of `slots` slots (rounded up to a power of two, at least 16) in `stripes` stripes (a power of two).
	pub fn new(slots: usize, stripes: usize) -> Self {
		let slots = slots.max(16).next_power_of_two();
		let stripes = stripes.max(1).next_power_of_two();
		let stripe = || Stripe {
			p: Prod { tail: AtomicU64::new(0), full: AtomicU64::new(0), raced: AtomicU64::new(0) },
			c: Cons { head: AtomicU64::new(0) },
			slots: (0..slots).map(|_| Slot { seq: AtomicU64::new(0), key: AtomicU64::new(0) }).collect(),
		};

		ReadRings {
			stripes: (0..stripes).map(|_| stripe()).collect(),
			stripe_mask: stripes - 1,
			slot_mask: slots as u64 - 1,
			cap: slots as u64,
			next: AtomicUsize::new(0),
			drained: AtomicU64::new(0),
			first: false,
		}
	}

	/// Whether the worker drains the rings before the channel (`PAPER_READ_RING_FIRST=1`).
	#[inline]
	pub fn first(&self) -> bool {
		self.first
	}

	/// From `PAPER_READ_RING` / `PAPER_READ_RING_STRIPES`; `None` (off) when the first is unset, empty or 0.
	pub fn from_env() -> Option<Self> {
		let num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok());
		let slots = num("PAPER_READ_RING").filter(|&s| s > 0)?;
		let stripes = num("PAPER_READ_RING_STRIPES").filter(|&s| s > 0).unwrap_or(16);
		let mut rings = ReadRings::new(slots, stripes);

		rings.first = std::env::var("PAPER_READ_RING_FIRST").is_ok_and(|v| v.trim() == "1");

		static SAID: OnceLock<()> = OnceLock::new();

		SAID.get_or_init(|| {
			eprintln!(
				"READRING slots={} stripes={} order={}",
				rings.cap,
				rings.stripes.len(),
				if rings.first { "first" } else { "after" }
			)
		});

		Some(rings)
	}

	/// A hit's event: into this thread's stripe, or dropped (full, or a lost race for the slot).
	#[inline]
	pub fn push(&self, key: HashedKey, tier: Tier) {
		let s = &self.stripes[stripe_index() & self.stripe_mask];
		let t = s.p.tail.load(Relaxed);

		if t.wrapping_sub(s.c.head.load(Acquire)) >= self.cap {
			s.p.full.fetch_add(1, Relaxed);
			return;
		}

		if s.p.tail.compare_exchange(t, t + 1, Relaxed, Relaxed).is_err() {
			s.p.raced.fetch_add(1, Relaxed);
			return;
		}

		let slot = &s.slots[(t & self.slot_mask) as usize];

		slot.key.store(key, Relaxed);
		slot.seq.store((t + 1) | if matches!(tier, Tier::Fast) { FAST } else { 0 }, Release);
	}

	/// Moves up to `room` written events into `events` as `WorkerEvent::Get`, stripe by stripe from a rotating start.
	/// The policy worker's only call (one consumer).
	pub fn drain_into(&self, events: &mut Vec<WorkerEvent>, mut room: usize) {
		let n = self.stripes.len();
		let start = self.next.fetch_add(1, Relaxed);

		for i in 0..n {
			if room == 0 {
				break;
			}

			let s = &self.stripes[(start + i) & self.stripe_mask];
			let mut h = s.c.head.load(Relaxed);
			let t = s.p.tail.load(Acquire);
			let h0 = h;

			while h != t && room > 0 {
				let slot = &s.slots[(h & self.slot_mask) as usize];
				let seq = slot.seq.load(Acquire);

				// Claimed but not written yet: the rest of this stripe waits for the next drain.
				if (seq & !FAST) != h + 1 {
					break;
				}

				let tier = if (seq & FAST) != 0 { Tier::Fast } else { Tier::Slow };

				events.push(WorkerEvent::Get(slot.key.load(Relaxed), Some(tier)));
				h += 1;
				room -= 1;
			}

			if h != h0 {
				s.c.head.store(h, Release);
				self.drained.fetch_add(h - h0, Relaxed);
			}
		}
	}

	/// `(pushed, dropped because full, dropped on a lost race, drained)`.
	pub fn counts(&self) -> (u64, u64, u64, u64) {
		self.stripes.iter().fold((0, 0, 0, self.drained.load(Relaxed)), |(p, f, r, d), s| {
			(p + s.p.tail.load(Relaxed), f + s.p.full.load(Relaxed), r + s.p.raced.load(Relaxed), d)
		})
	}

	pub fn dump(&self) {
		let (pushed, full, raced, drained) = self.counts();
		let offered = pushed + full + raced;

		eprintln!(
			"READRING_STATS slots={} stripes={} offered={} pushed={} dropped_full={} dropped_raced={} drop_frac={:.4} drained={}",
			self.cap,
			self.stripes.len(),
			offered,
			pushed,
			full,
			raced,
			(full + raced) as f64 / offered.max(1) as f64,
			drained
		);
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn keys(events: &[WorkerEvent]) -> Vec<(u64, Tier)> {
		events
			.iter()
			.map(|e| match e {
				WorkerEvent::Get(k, Some(t)) => (*k, *t),
				_ => panic!("only hits come out of the rings"),
			})
			.collect()
	}

	#[test]
	fn a_push_comes_out_with_its_key_and_tier() {
		let r = ReadRings::new(16, 1);
		let mut ev = Vec::new();

		r.push(7, Tier::Fast);
		r.push(u64::MAX, Tier::Slow);
		r.drain_into(&mut ev, usize::MAX);

		assert_eq!(keys(&ev), vec![(7, Tier::Fast), (u64::MAX, Tier::Slow)]);
		assert_eq!(r.counts(), (2, 0, 0, 2));
	}

	#[test]
	fn a_full_ring_drops_and_frees_up_once_drained() {
		let r = ReadRings::new(16, 1);
		let mut ev = Vec::new();

		for k in 0..20 {
			r.push(k, Tier::Fast);
		}

		assert_eq!(r.counts(), (16, 4, 0, 0));
		r.drain_into(&mut ev, usize::MAX);
		assert_eq!(keys(&ev).iter().map(|e| e.0).collect::<Vec<_>>(), (0..16).collect::<Vec<_>>());

		// It wraps: the next 16 go into the same slots.
		ev.clear();
		for k in 100..116 {
			r.push(k, Tier::Slow);
		}

		r.drain_into(&mut ev, usize::MAX);
		assert_eq!(keys(&ev).iter().map(|e| e.0).collect::<Vec<_>>(), (100..116).collect::<Vec<_>>());
		assert_eq!(r.counts(), (32, 4, 0, 32));
	}

	#[test]
	fn a_bounded_drain_leaves_the_rest_for_later() {
		let r = ReadRings::new(16, 1);
		let mut ev = Vec::new();

		for k in 0..10 {
			r.push(k, Tier::Fast);
		}

		r.drain_into(&mut ev, 4);
		assert_eq!(ev.len(), 4);
		r.drain_into(&mut ev, usize::MAX);
		assert_eq!(keys(&ev).iter().map(|e| e.0).collect::<Vec<_>>(), (0..10).collect::<Vec<_>>());
	}

	#[test]
	fn threads_pushing_while_the_worker_drains_lose_nothing_they_were_told_was_kept() {
		use std::sync::Arc;

		let r = Arc::new(ReadRings::new(64, 4));
		let producers: Vec<_> = (0..4u64)
			.map(|t| {
				let r = r.clone();
				std::thread::spawn(move || {
					for i in 0..50_000u64 {
						r.push((t << 32) | i, if i % 2 == 0 { Tier::Fast } else { Tier::Slow });
					}
				})
			})
			.collect();
		let mut seen = Vec::new();

		while producers.iter().any(|p| !p.is_finished()) {
			r.drain_into(&mut seen, 1000);
		}

		for p in producers {
			p.join().unwrap();
		}

		r.drain_into(&mut seen, usize::MAX);

		let (pushed, full, raced, drained) = r.counts();

		assert_eq!(pushed + full + raced, 200_000);
		assert_eq!(pushed, drained);
		assert_eq!(seen.len() as u64, drained);

		// Every key came from a producer, with the tier it was pushed with, and none came out twice.
		let mut ks: Vec<(u64, Tier)> = keys(&seen);

		for (k, t) in &ks {
			assert!(k >> 32 < 4 && (k & 0xffff_ffff) < 50_000);
			assert_eq!(*t, if (k & 0xffff_ffff) % 2 == 0 { Tier::Fast } else { Tier::Slow });
		}

		ks.sort_by_key(|e| e.0);
		ks.dedup_by_key(|e| e.0);
		assert_eq!(ks.len() as u64, drained);
	}
}
