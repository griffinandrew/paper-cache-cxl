/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! Wake-up timing of the byte gate's bytes lane (`gate_wake`, a diagnostic
//! feature, off in every default build).
//!
//! Answers: when a fast set waits, who wakes it, how long from the wake call
//! to the waiter running again, whether the lane's HEAD finds room when it
//! gets its turn (and by how much it misses when it does not), how long a set
//! stays head, and how often the lane hands over from one head to the next.
//!
//! * Every wake call on the bytes lane counts by reason ([`Reason`]); the
//!   lane keeps the FIRST pending one as a mark `(tsc << 3) | reason`, which
//!   the waiter takes when its park returns.
//! * A waiter stamps the tsc before it parks. On return: a mark stamped after
//!   that is a real wake (latency = now - mark); a mark from before is a stale
//!   token (the wake came while it was running: its park returned at once); no
//!   mark is a timeout (the park ran its full time) or spurious.
//! * Per wait: the lane's length when it joined, the time as head, the whole
//!   wait, and -- for a head that is told to wait -- P, R, v and B then.
//! * The hand-off period: from one admission out of the lane to the next, when
//!   the second set was already waiting at the first.
//!
//! Sums and quarter-octave histograms are global relaxed atomics; [`report`]
//! prints them as `GATEWAKE` lines.

use std::{
	sync::{
		OnceLock,
		atomic::{AtomicU64, Ordering::Relaxed},
	},
	time::Instant,
};

/// Why the bytes lane's head (or every waiter) was woken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Reason {
	/// The head left (admitted, failed, unwound): the new head.
	Handoff = 1,
	/// A migration consumer landed a demotion (`Gate::note_demotion`).
	Demotion = 2,
	/// The worker ended a pass (`Gate::end_pass`'s notify).
	Pass = 3,
	/// A reservation was released.
	Reservation = 4,
	/// eff grew at a publication.
	EffGrew = 5,
	/// Every waiter: a wipe, a stall, the gate disabled, the worker gone.
	All = 6,
}

const REASONS: usize = 7;
const REASON_NAMES: [&str; REASONS] = ["none", "handoff", "demotion", "pass", "reservation", "eff_grew", "all"];

/// Quarter octaves up to 2^40 ticks.
const BUCKETS: usize = 4 * 40;

struct Hist {
	count: AtomicU64,
	sum: AtomicU64,
	buckets: [AtomicU64; BUCKETS],
}

impl Hist {
	const fn new() -> Hist {
		Hist { count: AtomicU64::new(0), sum: AtomicU64::new(0), buckets: [const { AtomicU64::new(0) }; BUCKETS] }
	}

	fn add(&self, v: u64) {
		self.count.fetch_add(1, Relaxed);
		self.sum.fetch_add(v, Relaxed);
		self.buckets[bucket(v)].fetch_add(1, Relaxed);
	}

	fn percentile(&self, q: f64) -> u64 {
		let n = self.count.load(Relaxed);
		let target = ((q * n as f64).ceil() as u64).max(1);
		let mut seen = 0;

		for (b, count) in self.buckets.iter().enumerate() {
			seen += count.load(Relaxed);

			if seen >= target {
				return bucket_low(b);
			}
		}

		bucket_low(BUCKETS - 1)
	}

	/// `n mean/p50/p90/p99` in microseconds (ticks at `per_us`).
	fn us(&self, per_us: f64) -> String {
		let n = self.count.load(Relaxed);

		if n == 0 {
			return "n=0".into();
		}

		let mean = self.sum.load(Relaxed) as f64 / n as f64 / per_us;
		let p = |q| self.percentile(q) as f64 / per_us;

		format!("n={n} us={mean:.2}/{:.2}/{:.2}/{:.2}", p(0.50), p(0.90), p(0.99))
	}
}

/// Wake calls by reason (all of them, whoever was running).
static CALLS: [AtomicU64; REASONS] = [const { AtomicU64::new(0) }; REASONS];

/// Park returns, by head / not head: real wakes by reason (latency), stale
/// tokens by reason, timeouts, spurious.
static WAKE: [[Hist; REASONS]; 2] = [const { [const { Hist::new() }; REASONS] }; 2];
static STALE: [[AtomicU64; REASONS]; 2] = [const { [const { AtomicU64::new(0) }; REASONS] }; 2];
static TIMEOUTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static SPURIOUS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// How long each park lasted, head / not head.
static PARKED: [Hist; 2] = [const { Hist::new() }; 2];

/// Joins by the lane's length after the join (1 = it is the head), 1..=16+.
static JOIN_LEN: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];

/// Admissions out of the lane, waits that ended otherwise (slow, stalled).
static ADMITTED: AtomicU64 = AtomicU64::new(0);
static LEFT: AtomicU64 = AtomicU64::new(0);
static TENURE: Hist = Hist::new();
static WAIT: Hist = Hist::new();
static HANDOFF_PERIOD: Hist = Hist::new();
static LAST_ADMIT: AtomicU64 = AtomicU64::new(0);

/// A head told to wait: count, and sums of P, R, v, B and the miss
/// `P + R + v - B` (bytes) at those verdicts; and how many of a head's tries
/// each admission took.
static HEAD_WAITS: AtomicU64 = AtomicU64::new(0);
static HEAD_TRIES: AtomicU64 = AtomicU64::new(0);
static HEAD_SUMS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static HEAD_MISS: Hist = Hist::new();

static CLOCK: OnceLock<(u64, Instant)> = OnceLock::new();

/// `PAPER_GATE_HANDOFF`: spins that saw their flag (or a landed demotion)
/// and spins that ran out and parked; batch grants, batches with any, and
/// why each batch stopped (none, undescribed, same key, no room, limit).
static SPIN_HITS: AtomicU64 = AtomicU64::new(0);
static SPIN_PARKS: AtomicU64 = AtomicU64::new(0);
static GRANTS: AtomicU64 = AtomicU64::new(0);
static BATCHES: AtomicU64 = AtomicU64::new(0);
static BATCH_STOPS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

pub fn spin_hit() {
	SPIN_HITS.fetch_add(1, Relaxed);
}

pub fn spin_park() {
	SPIN_PARKS.fetch_add(1, Relaxed);
}

/// A batch after an admission: `granted` waiters, stopped for `stop`.
pub fn batch(granted: u32, stop: u8) {
	if granted > 0 {
		GRANTS.fetch_add(u64::from(granted), Relaxed);
		BATCHES.fetch_add(1, Relaxed);
	}

	BATCH_STOPS[usize::from(stop.min(4))].fetch_add(1, Relaxed);
}

#[inline(always)]
pub fn tsc() -> u64 {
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

/// A wake call on the bytes lane: counted, and its mark offered to `mark`
/// (kept only if none is pending).
#[inline]
pub fn wake_call(mark: &AtomicU64, reason: Reason) {
	CALLS[reason as usize].fetch_add(1, Relaxed);
	let _ = mark.compare_exchange(0, (tsc() << 3) | reason as u64, Relaxed, Relaxed);
}

/// A join: the lane's length after it.
pub fn joined(len: usize) {
	CLOCK.get_or_init(|| (tsc(), Instant::now()));
	JOIN_LEN[len.min(17)].fetch_add(1, Relaxed);
}

/// A waiter's park returned: `head` whether it was the head when it parked,
/// `parked` its tsc before the park, `timeout` the park's limit in ticks,
/// `mark` the lane's mark it took (0: none).
pub fn returned(head: bool, parked: u64, timeout_ticks: u64, mark: u64) {
	let now = tsc();
	let h = usize::from(head);
	let slept = now.saturating_sub(parked);

	PARKED[h].add(slept);

	if mark != 0 {
		let (at, reason) = (mark >> 3, (mark & 7) as usize);

		if at >= parked {
			WAKE[h][reason].add(now.saturating_sub(at));
		} else {
			STALE[h][reason].fetch_add(1, Relaxed);
		}

		return;
	}

	if slept + slept / 8 >= timeout_ticks {
		TIMEOUTS[h].fetch_add(1, Relaxed);
	} else {
		SPURIOUS[h].fetch_add(1, Relaxed);
	}
}

/// A head was told to wait: `p`, `r`, `v`, `b` at the verdict.
pub fn head_waited(p: u64, r: u64, v: u64, b: u64) {
	HEAD_WAITS.fetch_add(1, Relaxed);

	for (sum, x) in HEAD_SUMS.iter().zip([p, r, v, b, 0]) {
		sum.fetch_add(x, Relaxed);
	}

	HEAD_MISS.add((p + r + v).saturating_sub(b));
}

/// One try as head (admitted or not).
pub fn head_try() {
	HEAD_TRIES.fetch_add(1, Relaxed);
}

/// A wait ended: `admitted` out of the lane or not; `started` its join,
/// `head_at` when it first found itself head (0: never), in ticks.
pub fn ended(admitted: bool, started: u64, head_at: u64) {
	let now = tsc();

	WAIT.add(now.saturating_sub(started));

	if head_at != 0 {
		TENURE.add(now.saturating_sub(head_at));
	}

	if !admitted {
		LEFT.fetch_add(1, Relaxed);
		return;
	}

	ADMITTED.fetch_add(1, Relaxed);

	let last = LAST_ADMIT.swap(now, Relaxed);

	// The next head was already waiting when the last one went: a hand-off.
	if last != 0 && started < last {
		HANDOFF_PERIOD.add(now.saturating_sub(last));
	}
}

/// One wait's record: its join, when it first tried as head, whether it was
/// admitted; ended on drop, whatever way the wait ends.
pub struct Record {
	started: u64,
	head_at: u64,
	admitted: bool,
}

impl Record {
	/// A join, the lane `len` long after it.
	pub fn new(len: usize) -> Record {
		joined(len);
		Record { started: tsc(), head_at: 0, admitted: false }
	}

	/// One try at the bytes, as head or not.
	#[inline]
	pub fn try_as(&mut self, head: bool) {
		if head {
			head_try();

			if self.head_at == 0 {
				self.head_at = tsc();
			}
		}
	}

	pub fn admitted(&mut self) {
		self.admitted = true;
	}
}

impl Drop for Record {
	fn drop(&mut self) {
		ended(self.admitted, self.started, self.head_at);
	}
}

/// Ticks per microsecond, from the first join to now.
fn per_us() -> Option<f64> {
	let &(t0, i0) = CLOCK.get()?;
	let us = i0.elapsed().as_nanos() as f64 / 1_000.0;

	(us > 0.0).then(|| tsc().saturating_sub(t0) as f64 / us)
}

/// Ticks for `d`.
pub fn ticks(d: std::time::Duration) -> u64 {
	match per_us() {
		Some(per_us) => (d.as_nanos() as f64 / 1_000.0 * per_us) as u64,
		None => u64::MAX,
	}
}

/// `GATEWAKE` lines.
pub fn report() -> String {
	let Some(per_us) = per_us() else { return "GATEWAKE none waited".into() };
	let get = |a: &AtomicU64| a.load(Relaxed);
	let mut out = format!(
		"GATEWAKE waits admitted={} left={} head_tries={} head_waits={} tsc_per_us={per_us:.1}",
		get(&ADMITTED),
		get(&LEFT),
		get(&HEAD_TRIES),
		get(&HEAD_WAITS)
	);

	let hw = get(&HEAD_WAITS).max(1) as f64;
	let mean = |i: usize| get(&HEAD_SUMS[i]) as f64 / hw;
	out += &format!(
		"\nGATEWAKE head_wait_means p_mib={:.1} r_kib={:.1} v_b={:.0} b_mib={:.1} miss_b: {}",
		mean(0) / 1_048_576.0,
		mean(1) / 1024.0,
		mean(2),
		mean(3) / 1_048_576.0,
		HEAD_MISS.us(1.0).replace("us=", "bytes=")
	);
	out += &format!("\nGATEWAKE join_len (after join) {}", (1..18).map(|i| format!("{}{}={}", i, if i == 17 { "+" } else { "" }, get(&JOIN_LEN[i]))).collect::<Vec<_>>().join(" "));
	out += &format!("\nGATEWAKE wait {}", WAIT.us(per_us));
	out += &format!("\nGATEWAKE head_tenure {}", TENURE.us(per_us));
	out += &format!("\nGATEWAKE handoff_period {}", HANDOFF_PERIOD.us(per_us));
	out += &format!(
		"\nGATEWAKE handoff spin_hits={} spin_parks={} grants={} batches={} batch_stops none/undescribed/same_key/no_room/limit={}/{}/{}/{}/{}",
		get(&SPIN_HITS),
		get(&SPIN_PARKS),
		get(&GRANTS),
		get(&BATCHES),
		get(&BATCH_STOPS[0]),
		get(&BATCH_STOPS[1]),
		get(&BATCH_STOPS[2]),
		get(&BATCH_STOPS[3]),
		get(&BATCH_STOPS[4])
	);
	out += &format!("\nGATEWAKE calls {}", (1..REASONS).map(|r| format!("{}={}", REASON_NAMES[r], get(&CALLS[r]))).collect::<Vec<_>>().join(" "));

	for (h, who) in [(1, "head"), (0, "nonhead")] {
		out += &format!("\nGATEWAKE {who} parked {} timeouts={} spurious={}", PARKED[h].us(per_us), get(&TIMEOUTS[h]), get(&SPURIOUS[h]));

		for r in 1..REASONS {
			let n = WAKE[h][r].count.load(Relaxed);
			let stale = get(&STALE[h][r]);

			if n + stale > 0 {
				out += &format!("\nGATEWAKE {who} woken_by={} latency {} stale={stale}", REASON_NAMES[r], WAKE[h][r].us(per_us));
			}
		}
	}

	out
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

fn bucket_low(b: usize) -> u64 {
	if b < 8 {
		return b.min(4) as u64;
	}

	let (e, sub) = (b / 4, (b % 4) as u64);

	(4 + sub) << (e - 2)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_mark_after_the_park_is_a_wake_and_one_before_is_stale() {
		joined(1);

		let mark = AtomicU64::new(0);
		let before = WAKE[1][Reason::Handoff as usize].count.load(Relaxed);
		let stale = STALE[1][Reason::Demotion as usize].load(Relaxed);

		let parked = tsc();
		wake_call(&mark, Reason::Handoff);
		// A second call keeps the first mark.
		wake_call(&mark, Reason::Demotion);
		returned(true, parked, u64::MAX, mark.swap(0, Relaxed));
		assert_eq!(WAKE[1][Reason::Handoff as usize].count.load(Relaxed), before + 1);

		wake_call(&mark, Reason::Demotion);
		let parked = tsc();
		returned(true, parked, u64::MAX, mark.swap(0, Relaxed));
		assert_eq!(STALE[1][Reason::Demotion as usize].load(Relaxed), stale + 1);

		let timeouts = TIMEOUTS[0].load(Relaxed);
		returned(false, tsc().saturating_sub(1_000), 100, 0);
		assert_eq!(TIMEOUTS[0].load(Relaxed), timeouts + 1);

		assert!(report().contains("GATEWAKE head woken_by=handoff"), "{}", report());
	}

	#[test]
	fn a_handoff_period_needs_the_next_set_waiting_at_the_last_admission() {
		joined(1);

		let started = tsc();
		ended(true, started, started);
		let n = HANDOFF_PERIOD.count.load(Relaxed);
		ended(true, started, started);
		assert_eq!(HANDOFF_PERIOD.count.load(Relaxed), n + 1);
		ended(true, tsc(), 0);
		assert_eq!(HANDOFF_PERIOD.count.load(Relaxed), n + 1);
	}
}
