//! SCRATCH (bp-promoload, st): sampled per-step timing of the tiered SET path (`PaperCache::set_borrowed`) and of the
//! background demotion work, with the `get_stages` feature (off in every default build).
//!
//! One SET in `GET_STAGES_EVERY` (default 16) per thread is timed with `lfence; rdtsc` at each step boundary:
//!
//!   hash    the key's hash and the layout figures (`begin_set_borrowed`)
//!   admit   the base size, the total gate's wait and the admission gate (`begin_set_until`, up to sampled LRU's room)
//!   evict   sampled LRU's inline evictions while the whole cache is over its high mark (`sampled_make_room`)
//!   place   the tier choice: under fixed placement the DRAM byte check -- one load, or the exact sum of the striped
//!           counter when the estimate says DRAM is full (counted as `exact_reads`) -- under moving the same check
//!           and any inline demotions
//!   alloc   the value's allocation in its tier (`allocate`)
//!   copy    the value's bytes into it (`PendingSet::write`; streaming stores for a CXL value under `PAPER_NT_SET`)
//!   insert  the commit: the stamp, the map's insert under the shard's write lock, the counters (`PendingSet::commit`)
//!
//! by outcome: a SET built in DRAM, one built on CXL, one refused. A step a SET does not reach counts 0 and its time
//! goes to the next step it does reach. Two more timers, one call in `GET_STAGES_EVERY` per thread:
//!
//!   DEMOTEPICK  a demotion's victim sample (`sampled_room::pick_fast` from `demote_one` / `demote_one_sized`) and
//!               the rows it read
//!   ROOMSTAGES  a promotion's whole room-making loop (`sampled_room::make_room_for_promotion`)
//!
//! A demotion's move itself is `mig_stages`' (`MIGSTAGES demote`). [`report`] prints `SETSTAGES`, `DEMOTEPICK` and
//! `ROOMSTAGES` lines, each step as `mean/p50/p99` ns; `crate::get_stages::report` appends it.

use std::{
	cell::Cell,
	sync::{
		OnceLock,
		atomic::{AtomicU64, Ordering::Relaxed},
	},
	time::Instant,
};

use crate::Tier;

pub const HASH: usize = 1;
pub const ADMIT: usize = 2;
pub const EVICT: usize = 3;
pub const PLACE: usize = 4;
pub const ALLOC: usize = 5;
pub const COPY: usize = 6;
pub const INSERT: usize = 7;

/// Mark 0 is the start; marks 1..=7 end the steps.
const MARKS: usize = 8;
const STEPS: usize = MARKS - 1;
const STEP_NAMES: [&str; STEPS] = ["hash", "admit", "evict", "place", "alloc", "copy", "insert"];
const OUTCOMES: usize = 3;
const OUTCOME_NAMES: [&str; OUTCOMES] = ["dram", "cxl", "refused"];
/// Quarter octaves up to 2^40 ticks.
const BUCKETS: usize = 4 * 40;

thread_local! {
	static TICK: Cell<u32> = const { Cell::new(0) };
	static ON: Cell<bool> = const { Cell::new(false) };
	static TIER: Cell<Option<Tier>> = const { Cell::new(None) };
	static AT: [Cell<u64>; MARKS] = const { [const { Cell::new(0) }; MARKS] };
	static PICK_TICK: Cell<u32> = const { Cell::new(0) };
	static ROOM_TICK: Cell<u32> = const { Cell::new(0) };
}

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

/// One background timer: samples, ticks, histogram, and a per-sample count (rows read, for the pick).
struct One {
	samples: AtomicU64,
	sum: AtomicU64,
	count: AtomicU64,
	hist: [AtomicU64; BUCKETS],
}

impl One {
	const fn new() -> Self {
		Self { samples: AtomicU64::new(0), sum: AtomicU64::new(0), count: AtomicU64::new(0), hist: [const { AtomicU64::new(0) }; BUCKETS] }
	}

	fn add(&self, ticks: u64, count: u64) {
		self.samples.fetch_add(1, Relaxed);
		self.sum.fetch_add(ticks, Relaxed);
		self.count.fetch_add(count, Relaxed);
		self.hist[bucket(ticks)].fetch_add(1, Relaxed);
	}
}

static PICK: One = One::new();
static ROOM: One = One::new();
/// Timed SETs whose tier check read the exact DRAM byte count (`note_exact`).
static EXACT_READS: AtomicU64 = AtomicU64::new(0);

/// The first sample's tick and instant, for the tick rate at the report.
static CLOCK: OnceLock<(u64, Instant)> = OnceLock::new();

#[inline(always)]
fn tsc() -> u64 {
	crate::get_stages::ticks()
}

fn every() -> u32 {
	static EVERY: OnceLock<u32> = OnceLock::new();

	*EVERY.get_or_init(|| std::env::var("GET_STAGES_EVERY").ok().and_then(|v| v.trim().parse::<u32>().ok()).filter(|&n| n > 0).unwrap_or(16))
}

fn sampled(tick: &'static std::thread::LocalKey<Cell<u32>>) -> bool {
	let n = tick.with(|t| {
		let n = t.get().wrapping_add(1);
		t.set(n);
		n
	});

	n % every() == 0
}

/// Starts timing this SET if it is this thread's one in `GET_STAGES_EVERY`.
#[inline]
pub fn begin() {
	let on = sampled(&TICK);

	ON.with(|flag| flag.set(on));

	if on {
		CLOCK.get_or_init(|| (tsc(), Instant::now()));
		TIER.with(|t| t.set(None));

		let now = tsc();

		AT.with(|at| {
			for mark in at {
				mark.set(0);
			}

			at[0].set(now);
		});
	}
}

/// Stamps step boundary `mark` of a timed SET; nothing otherwise.
#[inline]
pub fn mark(mark: usize) {
	if ON.with(Cell::get) {
		let now = tsc();

		AT.with(|at| at[mark].set(now));
	}
}

/// The tier a timed SET's value goes to, for its outcome.
#[inline]
pub fn set_tier(tier: Tier) {
	if ON.with(Cell::get) {
		TIER.with(|t| t.set(Some(tier)));
	}
}

/// A timed SET's tier check read the exact DRAM byte count (the estimate said DRAM is full).
#[inline]
pub fn note_exact() {
	if ON.with(Cell::get) {
		EXACT_READS.fetch_add(1, Relaxed);
	}
}

/// Ends a timed SET: `ok` whether it was stored.
#[inline]
pub fn finish(ok: bool) {
	if !ON.with(Cell::get) {
		return;
	}

	ON.with(|flag| flag.set(false));

	let outcome = match (ok, TIER.with(Cell::get)) {
		(true, Some(Tier::Fast)) => 0,
		(true, Some(_)) => 1,
		_ => 2,
	};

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

/// A demotion's victim sample starts: its tick if this thread times this one, else 0.
#[inline]
pub fn pick_begin() -> u64 {
	if !sampled(&PICK_TICK) {
		return 0;
	}

	CLOCK.get_or_init(|| (tsc(), Instant::now()));
	tsc()
}

/// A timed victim sample ends, having read `rows` rows.
#[inline]
pub fn pick_end(t0: u64, rows: usize) {
	if t0 != 0 {
		PICK.add(tsc().saturating_sub(t0), rows as u64);
	}
}

/// A promotion's room-making starts: its tick if this thread times this one, else 0.
#[inline]
pub fn room_begin() -> u64 {
	if !sampled(&ROOM_TICK) {
		return 0;
	}

	CLOCK.get_or_init(|| (tsc(), Instant::now()));
	tsc()
}

/// A timed room-making ends.
#[inline]
pub fn room_end(t0: u64) {
	if t0 != 0 {
		ROOM.add(tsc().saturating_sub(t0), 0);
	}
}

/// Quarter-octave bucket: `4 * floor(log2 v)` plus the next two bits; values under 4 are their own bucket.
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

fn percentile(hist: &[AtomicU64; BUCKETS], samples: u64, q: f64) -> u64 {
	let target = ((q * samples as f64).ceil() as u64).max(1);
	let mut seen = 0;

	for (b, count) in hist.iter().enumerate() {
		seen += count.load(Relaxed);

		if seen >= target {
			return bucket_low(b);
		}
	}

	bucket_low(BUCKETS - 1)
}

fn one_line(name: &str, label: &str, one: &One, per_ns: f64) -> String {
	let n = one.samples.load(Relaxed);

	if n == 0 {
		return format!("{name} samples=0");
	}

	let mean = one.sum.load(Relaxed) as f64 / n as f64 / per_ns;
	let p50 = percentile(&one.hist, n, 0.50) as f64 / per_ns;
	let p99 = percentile(&one.hist, n, 0.99) as f64 / per_ns;

	format!("{name} samples={n} {label}={mean:.0}/{p50:.0}/{p99:.0} count_per_sample={:.2}", one.count.load(Relaxed) as f64 / n as f64)
}

/// `SETSTAGES` lines (the sampling and tick rates and the exact-count reads, then one line per outcome, every step
/// and the total as `mean/p50/p99` ns), then `DEMOTEPICK` and `ROOMSTAGES`.
pub fn report() -> String {
	let Some(&(t0, i0)) = CLOCK.get() else {
		return format!("SETSTAGES every={} none sampled", every());
	};
	let per_ns = (tsc() - t0) as f64 / i0.elapsed().as_nanos().max(1) as f64;
	let timed: u64 = TOTALS.samples.iter().map(|s| s.load(Relaxed)).sum();
	let mut out = format!(
		"SETSTAGES every={} tsc_per_ns={per_ns:.3} timed={timed} exact_reads={} (steps: mean/p50/p99 ns)",
		every(),
		EXACT_READS.load(Relaxed)
	);

	for (outcome, name) in OUTCOME_NAMES.iter().enumerate() {
		let samples = TOTALS.samples[outcome].load(Relaxed);

		out += &format!("\nSETSTAGES {name} samples={samples}");

		if samples == 0 {
			continue;
		}

		for step in 0..=STEPS {
			let label = if step == STEPS { "total" } else { STEP_NAMES[step] };
			let mean = TOTALS.sums[outcome][step].load(Relaxed) as f64 / samples as f64 / per_ns;
			let p50 = percentile(&TOTALS.hist[outcome][step], samples, 0.50) as f64 / per_ns;
			let p99 = percentile(&TOTALS.hist[outcome][step], samples, 0.99) as f64 / per_ns;

			out += &format!(" {label}={mean:.0}/{p50:.0}/{p99:.0}");
		}
	}

	out += "\n";
	out += &one_line("DEMOTEPICK", "pick", &PICK, per_ns);
	out += "\n";
	out += &one_line("ROOMSTAGES", "room", &ROOM, per_ns);
	out
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn set_stages_a_timed_set_counts_every_step_and_the_report_names_them() {
		let before = TOTALS.samples[1].load(Relaxed);

		// Up to `every()` calls: one of them is this thread's timed SET.
		for _ in 0..every() {
			begin();

			for step in [HASH, ADMIT, EVICT, PLACE] {
				std::hint::black_box(step);
				mark(step);
			}

			set_tier(Tier::Slow);
			note_exact();

			for step in [ALLOC, COPY, INSERT] {
				std::hint::black_box(step);
				mark(step);
			}

			finish(true);
		}

		assert!(TOTALS.samples[1].load(Relaxed) > before);
		assert!(EXACT_READS.load(Relaxed) > 0);

		let report = report();

		assert!(report.contains("SETSTAGES cxl samples="), "{report}");

		for name in STEP_NAMES {
			assert!(report.contains(&format!(" {name}=")), "{report}");
		}

		assert!(report.contains("DEMOTEPICK "), "{report}");
		assert!(report.contains("ROOMSTAGES "), "{report}");
	}

	#[test]
	fn set_stages_a_refused_set_counts_as_refused_and_background_timers_record() {
		let before = TOTALS.samples[2].load(Relaxed);

		for _ in 0..every() {
			begin();
			mark(HASH);
			finish(false);
		}

		assert!(TOTALS.samples[2].load(Relaxed) > before);

		let (p, r) = (PICK.samples.load(Relaxed), ROOM.samples.load(Relaxed));

		for _ in 0..every() {
			let t = pick_begin();
			pick_end(t, 8);

			let t = room_begin();
			room_end(t);
		}

		assert!(PICK.samples.load(Relaxed) > p);
		assert!(ROOM.samples.load(Relaxed) > r);
		assert!(report().contains("DEMOTEPICK samples="));
	}

	#[test]
	fn set_stages_an_untimed_set_records_nothing() {
		ON.with(|flag| flag.set(false));
		mark(COPY);
		note_exact();
		finish(true);
		assert!(!ON.with(Cell::get));
	}
}
