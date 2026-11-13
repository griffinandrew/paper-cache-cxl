/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! The FLAT byte gate (`PAPER_FLAT_GATE=1`, off by default;
//! `PaperCache::set_flat_gate` at run time): holds a flat cache's `set` to the
//! cache's maximum size, as the tiered build's gate (`crate::gate`, S5) holds
//! a tiered `set` to the fast tier's budget.
//!
//! Without it a flat `set` never waits: it inserts, counts its bytes into
//! `used_size`, and leaves eviction to the policy worker, which falls behind a
//! burst -- measured, cluster19 on a 4 GiB cache held 31.9 GiB and 46.8M
//! objects where the gated tiered cache held 15.7M, and cluster23 was
//! OOM-killed. A flat baseline was therefore not held to the budget its
//! tiered rival was.
//!
//! With the gate on, a set whose base bytes would take `used_size` past
//! `max_size` waits until removals free the room: every removal (a capacity
//! eviction, a delete, a TTL reap -- `erased`, their one path) wakes the
//! waiters once one of them can fit, and each waiter also re-checks every
//! `PARK`. Waiters are not queued in order: any of them may go first. A
//! NO-PROGRESS WATCHDOG admits a waiter anyway, counted as a stall, once
//! `used_size` has not fallen for `stall` (2 s), so a worker that cannot evict
//! cannot hang a set. Several sets admitted together may each take the last
//! room: the overshoot is at most one value per client.
//!
//! Off, a set pays one relaxed load, and a removal one more.

use std::{
	sync::atomic::{AtomicBool, AtomicU64, Ordering},
	time::{Duration, Instant},
};

use parking_lot::{Condvar, Mutex};

/// The longest a waiter sleeps between checks without a wake.
const PARK: Duration = Duration::from_millis(1);

/// No-progress window: a waiter that has seen `used_size` not fall for this
/// long is admitted anyway (a stall).
const STALL: Duration = Duration::from_secs(2);

#[derive(Debug)]
pub struct FlatGate {
	on: AtomicBool,
	/// Whether the gate was ever on (the counters' line is printed then).
	ever_on: AtomicBool,
	waiters: AtomicU64,
	/// The smallest base size a current waiter needs (`u64::MAX` with none):
	/// a removal wakes the waiters only once that much fits.
	need: AtomicU64,
	lock: Mutex<()>,
	wake: Condvar,
	stall: Duration,

	waits: AtomicU64,
	wait_ns: AtomicU64,
	wait_ns_max: AtomicU64,
	stalls: AtomicU64,
	/// The most `used_size` an admitted set left behind.
	used_max: AtomicU64,
}

impl Default for FlatGate {
	fn default() -> Self {
		FlatGate::with_stall(STALL)
	}
}

impl FlatGate {
	pub(crate) fn with_stall(stall: Duration) -> Self {
		FlatGate {
			on: AtomicBool::new(false),
			ever_on: AtomicBool::new(false),
			waiters: AtomicU64::new(0),
			need: AtomicU64::new(u64::MAX),
			lock: Mutex::new(()),
			wake: Condvar::new(),
			stall,
			waits: AtomicU64::new(0),
			wait_ns: AtomicU64::new(0),
			wait_ns_max: AtomicU64::new(0),
			stalls: AtomicU64::new(0),
			used_max: AtomicU64::new(0),
		}
	}

	/// Off unless `PAPER_FLAT_GATE` is `1`, `on` or `true`.
	pub(crate) fn from_env() -> Self {
		let gate = FlatGate::default();

		if std::env::var("PAPER_FLAT_GATE").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true")) {
			gate.set_on(true);
		}

		gate
	}

	/// Turns the gate on or off; off releases every waiter.
	pub(crate) fn set_on(&self, on: bool) {
		self.on.store(on, Ordering::Relaxed);

		if on {
			self.ever_on.store(true, Ordering::Relaxed);
		} else {
			let _guard = self.lock.lock();
			self.wake.notify_all();
		}
	}

	/// Waits, with the gate on, until `bytes` more fit: `used() + bytes <=
	/// max`. Returns at once when they already do (or the gate is off).
	pub(crate) fn admit(&self, bytes: u64, max: u64, used: impl Fn() -> u64) {
		if !self.on.load(Ordering::Relaxed) || used().saturating_add(bytes) <= max {
			return;
		}

		let start = Instant::now();
		let mut last = used();
		let mut progress = start;

		// Registered before the checks below, so a removal from here on sees
		// a waiter and wakes it.
		self.waiters.fetch_add(1, Ordering::AcqRel);
		self.need.fetch_min(bytes, Ordering::AcqRel);

		let stalled = loop {
			let mut guard = self.lock.lock();
			let now = used();

			if now.saturating_add(bytes) <= max || !self.on.load(Ordering::Relaxed) {
				break false;
			}

			if now < last {
				last = now;
				progress = Instant::now();
			} else if progress.elapsed() >= self.stall {
				break true;
			}

			self.wake.wait_for(&mut guard, PARK);
		};

		if self.waiters.fetch_sub(1, Ordering::AcqRel) == 1 {
			self.need.store(u64::MAX, Ordering::Release);
		}

		let ns = start.elapsed().as_nanos() as u64;

		self.waits.fetch_add(1, Ordering::Relaxed);
		self.wait_ns.fetch_add(ns, Ordering::Relaxed);
		self.wait_ns_max.fetch_max(ns, Ordering::Relaxed);

		if stalled {
			self.stalls.fetch_add(1, Ordering::Relaxed);
		}
	}

	/// After an admitted set counted its bytes: records `used()` as the high
	/// water (gate on only).
	#[inline]
	pub(crate) fn note_used(&self, used: impl FnOnce() -> u64) {
		if self.on.load(Ordering::Relaxed) {
			self.used_max.fetch_max(used(), Ordering::Relaxed);
		}
	}

	/// A removal freed bytes: wakes the waiters once the smallest of them fits
	/// under `max`. One relaxed load when none waits.
	#[inline]
	pub(crate) fn freed(&self, used: impl FnOnce() -> u64, max: u64) {
		if self.waiters.load(Ordering::Acquire) == 0 {
			return;
		}

		if used().saturating_add(self.need.load(Ordering::Acquire)) <= max {
			let _guard = self.lock.lock();
			self.wake.notify_all();
		}
	}

	/// `FLATGATE on=.. waits=.. wait_ns_total=.. wait_ns_max=.. stalls=..
	/// used_max=..`, or `FLATGATE off` if it never was on.
	pub(crate) fn line(&self) -> String {
		if !self.ever_on.load(Ordering::Relaxed) {
			return "FLATGATE off".into();
		}

		format!(
			"FLATGATE on={} waits={} wait_ns_total={} wait_ns_max={} stalls={} used_max={}",
			self.on.load(Ordering::Relaxed),
			self.waits.load(Ordering::Relaxed),
			self.wait_ns.load(Ordering::Relaxed),
			self.wait_ns_max.load(Ordering::Relaxed),
			self.stalls.load(Ordering::Relaxed),
			self.used_max.load(Ordering::Relaxed),
		)
	}
}

#[cfg(test)]
mod tests {
	use std::{
		sync::{Arc, atomic::AtomicU64},
		thread,
		time::{Duration, Instant},
	};

	use super::*;

	#[test]
	fn off_it_never_waits_and_on_it_waits_for_room() {
		let used = Arc::new(AtomicU64::new(1_000));
		let read = |used: &AtomicU64| used.load(Ordering::Relaxed);

		// Off: over the maximum, no wait.
		let gate = Arc::new(FlatGate::with_stall(Duration::from_secs(30)));
		gate.admit(5_000, 2_000, || read(&used));
		assert_eq!(gate.waits.load(Ordering::Relaxed), 0);
		assert_eq!(gate.line(), "FLATGATE off");

		// On, room enough: no wait.
		gate.set_on(true);
		gate.admit(500, 2_000, || read(&used));
		assert_eq!(gate.waits.load(Ordering::Relaxed), 0);

		// On, no room: waits until a removal frees it.
		let (freer, freer_used) = (gate.clone(), used.clone());
		let removal = thread::spawn(move || {
			thread::sleep(Duration::from_millis(50));
			freer_used.store(400, Ordering::Relaxed);
			freer.freed(|| freer_used.load(Ordering::Relaxed), 2_000);
		});

		let start = Instant::now();
		gate.admit(1_500, 2_000, || read(&used));
		removal.join().unwrap();

		assert!(start.elapsed() >= Duration::from_millis(40), "{:?}", start.elapsed());
		assert_eq!((gate.waits.load(Ordering::Relaxed), gate.stalls.load(Ordering::Relaxed)), (1, 0));
		assert_eq!((gate.waiters.load(Ordering::Relaxed), gate.need.load(Ordering::Relaxed)), (0, u64::MAX));

		// Turned off while waiting: released, no stall.
		let stopper = gate.clone();
		let off = thread::spawn(move || {
			thread::sleep(Duration::from_millis(50));
			stopper.set_on(false);
		});

		gate.admit(1_700, 2_000, || read(&used));
		off.join().unwrap();
		assert_eq!((gate.waits.load(Ordering::Relaxed), gate.stalls.load(Ordering::Relaxed)), (2, 0));
		assert!(gate.line().starts_with("FLATGATE on=false waits=2 "), "{}", gate.line());
	}

	/// A flat cache with the gate on, four threads setting far more than it
	/// holds: every set lands, no wait stalls, and `used_size` never passes
	/// the maximum by more than one value per thread (the overshoot bound).
	#[test]
	fn a_flat_cache_under_the_gate_stays_within_its_maximum() {
		use crate::{BufferDRAM, PaperCache, PaperPolicy};

		let max = 256 * 1024;
		let cache = Arc::new(PaperCache::<u64, BufferDRAM>::new(max, &[PaperPolicy::LfuCompact], PaperPolicy::LfuCompact).unwrap());
		cache.set_flat_gate(true);

		let threads: Vec<_> = (0..4u64)
			.map(|t| {
				let cache = cache.clone();

				thread::spawn(move || {
					for i in 0..20_000u64 {
						cache.set(t << 32 | i, &[i as u8; 100], None).expect("set");
					}
				})
			})
			.collect();

		for thread in threads {
			thread.join().unwrap();
		}

		let line = cache.flat_gate_stats();
		let field = |name: &str| -> u64 {
			line.split(' ').find_map(|kv| kv.strip_prefix(name)?.strip_prefix('=')?.parse().ok()).expect(name)
		};

		assert_eq!(field("stalls"), 0, "{line}");
		assert!(field("used_max") <= max + 4 * 1024, "{line}");
	}

	#[test]
	fn with_nothing_freed_the_watchdog_admits_as_a_stall() {
		let gate = FlatGate::with_stall(Duration::from_millis(100));
		gate.set_on(true);

		let start = Instant::now();
		gate.admit(1_500, 2_000, || 1_000);

		assert!(start.elapsed() >= Duration::from_millis(100));
		assert_eq!((gate.waits.load(Ordering::Relaxed), gate.stalls.load(Ordering::Relaxed)), (1, 1));
	}
}
