/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! Sampled per-step timing of a tier migration (`mig_stages`, a diagnostic
//! feature, off in every default build).
//!
//! One `apply_migration_with` in `MIG_STAGES_EVERY` (default 16) per thread
//! is timed with `lfence; rdtsc` at each step boundary:
//!
//!   rlock     the shard's read lock, for the snapshot (split and bucket map)
//!   rfind     the lookup, the handle's clone and the read lock's release
//!   alloc     the decline and gate checks and the target tier's allocation
//!             (st: `value_thin`'s item allocation)
//!   copy      the bytes' copy into the target tier
//!             (allocation and bytes) and the copy's expiry read
//!   wlock     the shard's write lock, for the swap
//!   find      the lookup under the write lock (`find_ptr`)
//!   swap      the identity check, the live expiry and `set_data`
//!   free      the old value's drop (its count, and its free when last)
//!   refile    the row's re-filing for the new tier (split map: out of one
//!             table, into the other; bucket map: the second lookup and
//!             `retier` -- shift, swap or relocate, and any resize)
//!   maintain  the guard's warm-row maintenance
//!   unlock    the write lock's release and the return
//!
//! by outcome: a promotion applied, a demotion applied, a migration not
//! applied (gone, declined, refused by the gate, superseded). A step a
//! migration does not reach counts 0. Sums and quarter-octave histograms are
//! global relaxed atomics; [`report`] prints them as `MIGSTAGES` lines, each
//! step as `mean/p50/p99/p999` nanoseconds over that outcome's samples.

use std::{
	cell::Cell,
	sync::{
		OnceLock,
		atomic::{AtomicU32, AtomicU64, Ordering::Relaxed},
	},
	time::Instant,
};

pub const RLOCK: usize = 1;
pub const RFIND: usize = 2;
pub const ALLOC: usize = 3;
pub const COPY: usize = 4;
pub const WLOCK: usize = 5;
pub const FIND: usize = 6;
pub const SWAP: usize = 7;
pub const FREE: usize = 8;
pub const REFILE: usize = 9;
pub const MAINTAIN: usize = 10;
pub const UNLOCK: usize = 11;

pub const PROMOTE: usize = 0;
pub const DEMOTE: usize = 1;
pub const NOT_APPLIED: usize = 2;

/// Mark 0 is the start; marks 1..=10 end the steps.
const MARKS: usize = 12;
const STEPS: usize = MARKS - 1;
const STEP_NAMES: [&str; STEPS] = ["rlock", "rfind", "alloc", "copy", "wlock", "find", "swap", "free", "refile", "maintain", "unlock"];
const OUTCOMES: usize = 3;
const OUTCOME_NAMES: [&str; OUTCOMES] = ["promote", "demote", "not_applied"];
/// Quarter octaves up to 2^40 ticks.
const BUCKETS: usize = 4 * 40;

thread_local! {
	static TICK: Cell<u32> = const { Cell::new(0) };
	static ON: Cell<bool> = const { Cell::new(false) };
	static AT: [Cell<u64>; MARKS] = const { [const { Cell::new(0) }; MARKS] };
}

/// `MIG_STAGES_EVERY`, read once (0 until then).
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

fn every() -> u32 {
	match EVERY.load(Relaxed) {
		0 => {
			let n = std::env::var("MIG_STAGES_EVERY").ok().and_then(|v| v.trim().parse::<u32>().ok()).filter(|&n| n > 0).unwrap_or(16);
			EVERY.store(n, Relaxed);
			n
		},
		n => n,
	}
}

/// Starts timing this migration if it is this thread's one in `MIG_STAGES_EVERY`.
#[inline]
pub fn begin() {
	let n = TICK.with(|tick| {
		let n = tick.get().wrapping_add(1);
		tick.set(n);
		n
	});
	let on = n % every() == 0;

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

/// Stamps step boundary `mark` of a timed migration; nothing otherwise (and
/// nothing on a thread that never began one: a GET or SET reaching the same
/// map code).
#[inline]
pub fn mark(mark: usize) {
	if ON.with(Cell::get) {
		let now = tsc();

		AT.with(|at| at[mark].set(now));
	}
}

/// Ends a timed migration with its `outcome` (`PROMOTE`, `DEMOTE`, `NOT_APPLIED`).
#[inline]
pub fn finish(outcome: usize) {
	if !ON.with(Cell::get) {
		return;
	}

	ON.with(|flag| flag.set(false));

	AT.with(|at| {
		let start = at[0].get();
		let mut last = start;

		for step in 0..STEPS {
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

/// `MIGSTAGES` lines: the sampling rate and tick rate, then one line per
/// outcome with every step and the total as `mean/p50/p99/p999` nanoseconds.
pub fn report() -> String {
	let Some(&(t0, i0)) = CLOCK.get() else {
		return format!("MIGSTAGES every={} none sampled", every());
	};
	let per_ns = (tsc() - t0) as f64 / i0.elapsed().as_nanos().max(1) as f64;
	let mut out = format!("MIGSTAGES every={} tsc_per_ns={per_ns:.3} (steps: mean/p50/p99/p999 ns)", every());

	for (outcome, name) in OUTCOME_NAMES.iter().enumerate() {
		let samples = TOTALS.samples[outcome].load(Relaxed);

		out += &format!("\nMIGSTAGES {name} samples={samples}");

		if samples == 0 {
			continue;
		}

		for step in 0..=STEPS {
			let label = if step == STEPS { "total" } else { STEP_NAMES[step] };
			let mean = TOTALS.sums[outcome][step].load(Relaxed) as f64 / samples as f64 / per_ns;
			let p50 = percentile(outcome, step, samples, 0.50) as f64 / per_ns;
			let p99 = percentile(outcome, step, samples, 0.99) as f64 / per_ns;
			let p999 = percentile(outcome, step, samples, 0.999) as f64 / per_ns;

			out += &format!(" {label}={mean:.0}/{p50:.0}/{p99:.0}/{p999:.0}");
		}
	}

	out
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_timed_migration_counts_every_step_and_the_report_names_them() {
		EVERY.store(1, Relaxed);

		let before = TOTALS.samples[DEMOTE].load(Relaxed);

		begin();

		for step in [RLOCK, RFIND, ALLOC, COPY, WLOCK, FIND, SWAP, FREE, REFILE, MAINTAIN, UNLOCK] {
			std::hint::black_box(step);
			mark(step);
		}

		finish(DEMOTE);

		assert!(TOTALS.samples[DEMOTE].load(Relaxed) > before);

		let report = report();

		assert!(report.contains("MIGSTAGES demote samples="), "{report}");

		for name in STEP_NAMES {
			assert!(report.contains(&format!(" {name}=")), "{report}");
		}

		assert!(report.contains(" total="), "{report}");
	}

	#[test]
	fn an_untimed_migration_records_nothing() {
		ON.with(|flag| flag.set(false));
		mark(SWAP);
		finish(NOT_APPLIED);
		assert!(!ON.with(Cell::get));
	}
}
