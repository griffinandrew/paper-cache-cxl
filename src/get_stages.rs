/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! Sampled per-step timing of the GET path (`get_stages`, a diagnostic
//! feature, off in every default build).
//!
//! One GET in `GET_STAGES_EVERY` (default 16) per thread is timed with
//! `lfence; rdtsc` at each step boundary:
//!
//!   hash        the key's hash (`get_into_borrowed`)
//!   lock        the shard's read lock (split map; elsewhere inside `check`)
//!   fast_probe  the DRAM table's probe (split map)
//!   slow_probe  the CXL table's probe (split map; 0 when the DRAM table hit)
//!   check       the key and expiry checks, the handle's clone and the lock's
//!               release (and the whole lookup, for a map without marks)
//!   copy        the hit counters, the copy into the caller's buffer, the
//!               handle's drop
//!   event       the policy event (`send_get`)
//!
//! by outcome: a hit served from DRAM, a hit served from CXL, a miss. A step a
//! GET does not reach counts 0. Sums and quarter-octave histograms are global
//! relaxed atomics; [`report`] prints them as `GETSTAGES` lines, each step as
//! `mean/p50/p99` nanoseconds over that outcome's samples.

use std::{
	cell::Cell,
	sync::{
		OnceLock,
		atomic::{AtomicU32, AtomicU64, Ordering::Relaxed},
	},
	time::Instant,
};

use crate::Tier;

pub const HASH: usize = 1;
pub const LOCK: usize = 2;
pub const FAST_PROBE: usize = 3;
pub const SLOW_PROBE: usize = 4;
pub const CHECK: usize = 5;
pub const COPY: usize = 6;
pub const EVENT: usize = 7;

/// Mark 0 is the start; marks 1..=7 end the steps.
const MARKS: usize = 8;
const STEPS: usize = MARKS - 1;
const STEP_NAMES: [&str; STEPS] = ["hash", "lock", "fast_probe", "slow_probe", "check", "copy", "event"];
const OUTCOMES: usize = 3;
const OUTCOME_NAMES: [&str; OUTCOMES] = ["fast_hit", "slow_hit", "miss"];
/// Quarter octaves up to 2^40 ticks.
const BUCKETS: usize = 4 * 40;

thread_local! {
	static TICK: Cell<u32> = const { Cell::new(0) };
	static ON: Cell<bool> = const { Cell::new(false) };
	static AT: [Cell<u64>; MARKS] = const { [const { Cell::new(0) }; MARKS] };
}

/// `GET_STAGES_EVERY`, read once (0 until then).
static EVERY: AtomicU32 = AtomicU32::new(0);

struct Totals {
	samples: [AtomicU64; OUTCOMES],
	/// Per outcome, per step and the total (index `STEPS`): ticks.
	sums: [[AtomicU64; STEPS + 1]; OUTCOMES],
	hist: [[[AtomicU64; BUCKETS]; STEPS + 1]; OUTCOMES],
}

static TOTALS: Totals = Totals {
	samples: [const { AtomicU64::new(0) }; OUTCOMES],
	sums: [const { [const { AtomicU64::new(0) }; STEPS + 1] }; OUTCOMES],
	hist: [const { [const { [const { AtomicU64::new(0) }; BUCKETS] }; STEPS + 1] }; OUTCOMES],
};

/// The first sample's tick and instant, for the tick rate at the report.
static CLOCK: OnceLock<(u64, Instant)> = OnceLock::new();

#[inline(always)]
fn tsc() -> u64 {
	#[cfg(target_arch = "x86_64")]
	// SAFETY: rdtsc and lfence have no preconditions.
	unsafe {
		core::arch::x86_64::_mm_lfence();
		let t = core::arch::x86_64::_rdtsc();
		core::arch::x86_64::_mm_lfence();
		t
	}

	#[cfg(not(target_arch = "x86_64"))]
	{
		static EPOCH: OnceLock<Instant> = OnceLock::new();
		EPOCH.get_or_init(Instant::now).elapsed().as_nanos() as u64
	}
}

/// sw: the step timer's clock, for the switchback guard's SET samples (`crate::swb`).
#[inline]
pub(crate) fn ticks() -> u64 {
	tsc()
}

fn every() -> u32 {
	match EVERY.load(Relaxed) {
		0 => {
			let n = std::env::var("GET_STAGES_EVERY").ok().and_then(|v| v.trim().parse::<u32>().ok()).filter(|&n| n > 0).unwrap_or(if cfg!(test) { 16 } else { u32::MAX });
			// cto: step timing OFF unless GET_STAGES_EVERY=<n> is set (user 2026-11-30: "turn the step timing off by
			// default"); u32::MAX = off. The unit tests keep 16.
			if n == u32::MAX {
				eprintln!("GETSTAGES off (default): set GET_STAGES_EVERY=<n> to time 1 GET in n per thread");
			}
			EVERY.store(n, Relaxed);
			n
		},
		n => n,
	}
}

/// Starts timing this GET if it is this thread's one in `GET_STAGES_EVERY`.
#[inline]
pub fn begin() {
	let every = every();
	if every == u32::MAX {
		ON.with(|flag| flag.set(false));
		return;
	}

	let n = TICK.with(|tick| {
		let n = tick.get().wrapping_add(1);
		tick.set(n);
		n
	});
	let on = n % every == 0;

	ON.with(|flag| flag.set(on));

	if on {
		CLOCK.get_or_init(|| (tsc(), Instant::now()));

		let now = tsc();

		AT.with(|at| {
			for mark in at {
				mark.set(0);
			}

			at[0].set(now);
		});
	}
}

/// Stamps step boundary `mark` of a timed GET; nothing otherwise.
#[inline]
pub fn mark(mark: usize) {
	if ON.with(Cell::get) {
		let now = tsc();

		AT.with(|at| at[mark].set(now));
	}
}

/// Ends a timed GET: `served` is the tier its hit came from, `None` a miss.
#[inline]
pub fn finish(served: Option<Tier>) {
	if !ON.with(Cell::get) {
		return;
	}

	ON.with(|flag| flag.set(false));

	let outcome = match served {
		Some(Tier::Fast) => 0,
		Some(_) => 1,
		None => 2,
	};

	AT.with(|at| {
		let start = at[0].get();
		let mut last = start;
		// v5: the time before the event step, for S without the promotion request (`ledger::s_no_event`).
		let mut pre_event = start;

		for step in 0..STEPS {
			if step + 1 == STEPS {
				pre_event = last;
			}

			let t = at[step + 1].get();
			let ticks = if t != 0 && t >= last {
				let d = t - last;
				last = t;
				d
			} else {
				0
			};

			add(outcome, step, ticks);
		}

		add(outcome, STEPS, last - start);

		// sw: every timed GET's total, any outcome, for the switchback guard (`crate::swb`; off: nothing).
		crate::swb::note_get(last - start);

		// ldg: a timed hit's total, for the promotion ledger's measured S (`crate::ledger::get_sample`).
		if outcome < 2 {
			crate::ledger::get_sample(outcome == 1, if crate::ledger::s_no_event() { pre_event - start } else { last - start });
		}
	});

	TOTALS.samples[outcome].fetch_add(1, Relaxed);
}

fn add(outcome: usize, step: usize, ticks: u64) {
	TOTALS.sums[outcome][step].fetch_add(ticks, Relaxed);
	TOTALS.hist[outcome][step][bucket(ticks)].fetch_add(1, Relaxed);
}

/// Quarter-octave bucket: `4 * floor(log2 v)` plus the next two bits; values
/// under 4 are their own bucket.
fn bucket(v: u64) -> usize {
	if v < 4 {
		return v as usize;
	}

	let e = 63 - v.leading_zeros() as usize;
	let sub = ((v >> (e - 2)) & 3) as usize;

	(4 * e + sub).min(BUCKETS - 1)
}

/// The smallest value in bucket `b`.
fn bucket_low(b: usize) -> u64 {
	if b < 8 {
		return b.min(4) as u64;
	}

	let (e, sub) = (b / 4, (b % 4) as u64);

	(4 + sub) << (e - 2)
}

fn percentile(outcome: usize, step: usize, samples: u64, q: f64) -> u64 {
	let target = ((q * samples as f64).ceil() as u64).max(1);
	let mut seen = 0;

	for (b, count) in TOTALS.hist[outcome][step].iter().enumerate() {
		seen += count.load(Relaxed);

		if seen >= target {
			return bucket_low(b);
		}
	}

	bucket_low(BUCKETS - 1)
}

/// ldg: the TSC's ticks per ns, as `report` reckons them (`crate::ledger`'s measured S); `None` before the first
/// timed GET.
pub(crate) fn tsc_per_ns() -> Option<f64> {
	let &(t0, i0) = CLOCK.get()?;
	let ns = i0.elapsed().as_nanos();

	(ns > 0).then(|| (tsc() - t0) as f64 / ns as f64)
}

/// `GETSTAGES` lines: the sampling rate and tick rate, then one line per
/// outcome with every step and the total as `mean/p50/p99` nanoseconds.
pub fn report() -> String {
	let Some(&(t0, i0)) = CLOCK.get() else {
		return format!("GETSTAGES every={} none sampled", every());
	};
	let per_ns = (tsc() - t0) as f64 / i0.elapsed().as_nanos().max(1) as f64;
	let mut out = format!("GETSTAGES every={} tsc_per_ns={per_ns:.3} (steps: mean/p50/p99 ns)", every());

	for (outcome, name) in OUTCOME_NAMES.iter().enumerate() {
		let samples = TOTALS.samples[outcome].load(Relaxed);

		out += &format!("\nGETSTAGES {name} samples={samples}");

		if samples == 0 {
			continue;
		}

		for step in 0..=STEPS {
			let label = if step == STEPS { "total" } else { STEP_NAMES[step] };
			let mean = TOTALS.sums[outcome][step].load(Relaxed) as f64 / samples as f64 / per_ns;
			let p50 = percentile(outcome, step, samples, 0.50) as f64 / per_ns;
			let p99 = percentile(outcome, step, samples, 0.99) as f64 / per_ns;

			out += &format!(" {label}={mean:.0}/{p50:.0}/{p99:.0}");
		}
	}

	// st: the SET path's and demotion's step timers (`crate::set_stages`).
	out += "\n";
	out += &crate::set_stages::report();
	out
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_timed_get_counts_every_step_and_the_report_names_them() {
		EVERY.store(1, Relaxed);

		let before = TOTALS.samples[1].load(Relaxed);

		begin();

		for step in [HASH, LOCK, FAST_PROBE, SLOW_PROBE, CHECK, COPY, EVENT] {
			std::hint::black_box(step);
			mark(step);
		}

		finish(Some(Tier::Slow));

		assert!(TOTALS.samples[1].load(Relaxed) > before);

		let report = report();

		assert!(report.contains("GETSTAGES slow_hit samples="), "{report}");

		for name in STEP_NAMES {
			assert!(report.contains(&format!(" {name}=")), "{report}");
		}

		assert!(report.contains(" total="), "{report}");
	}

	#[test]
	fn an_untimed_get_records_nothing() {
		ON.with(|flag| flag.set(false));
		mark(CHECK);
		finish(None);
		assert!(!ON.with(Cell::get));
	}

	#[test]
	fn buckets_hold_their_values() {
		for v in [0u64, 1, 3, 4, 5, 7, 8, 9, 100, 1_000, 123_456, 1 << 30] {
			let b = bucket(v);

			assert!(bucket_low(b) <= v, "{v} -> bucket {b} from {}", bucket_low(b));

			if v >= 4 {
				assert!(bucket_low(b + 1) > v, "{v} -> bucket {b}, next from {}", bucket_low(b + 1));
			}
		}
	}
}
