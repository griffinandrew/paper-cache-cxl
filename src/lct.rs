/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, lct): TIME-BASED TIERING ON A LOGICAL CLOCK (`PAPER_LCT=1`, off by default), on sampled
//! fixed placement with promotions (`PAPER_SAMPLED=1 PAPER_SAMPLED_STATIC=1 PAPER_SAMPLED_STATIC_PROMOTE=1
//! PAPER_SAMPLED_PROMOTER_ROOM=1`, the LRU stamps, no ledger).
//!
//! 1. THE CLOCK is the bytes allocated in the fast tier so far (every `phys::charge`: values built fast by SETs and
//!    promotion copies), not wall time. Each item keeps its one coarse stamp -- sampled LRU's tick, unchanged, so
//!    victims are ranked as before -- and the ticker records the clock at every tick in a ring (`RING_TICKS` ticks,
//!    8 MiB), so a stamp's place on the clock is the ring's entry for its tick (one tick's resolution). No per-item
//!    memory.
//! 2. DRAM TURNOVER is the clock-age of the fast tier's demotion victims (bytes allocated in DRAM since the victim's
//!    last access), as a running mean with weight 1/64: `sampled::dram_life`'s estimator, on this clock. Under fixed
//!    placement the only demotions are the promoter's room demotions.
//! 3. THE GATE: a slow hit promotes iff the clock-gap since the item's previous access is under the turnover (none
//!    measured yet: it promotes). A declined hit stays slow; the hit already refreshed its stamp. No count, no k.
//! 4. SETS: fixed placement's own rule (a SET is built fast while the fast tier is under `fast_frac x eff`, else
//!    slow; nothing is demoted for it), unchanged.
//!
//! `PAPER_LCT_CLOCK=wall` runs the same gate on the wall tick against `sampled::dram_life()`: the earlier `gap` rule
//! at scale 1, with these counters (the clock is the only difference between the two arms). `PAPER_LCT_STATS=1`
//! keeps the clock and the counters without the gate (a fixed-placement control). Lines: `LCT on: ...` (first use),
//! `LCT WARNING: ...` (asked for but not on), `LCT_SUMMARY ...` (shutdown).

use std::{
	cell::Cell,
	sync::{
		Mutex, OnceLock,
		atomic::{
			AtomicBool, AtomicU32, AtomicU64, AtomicUsize,
			Ordering::{Acquire, Relaxed, Release},
		},
	},
};

/// The ring's length in ticks, a power of two: 2^20 ticks = 17.5 minutes at 1 ms (8 MiB of u64).
pub const RING_TICKS: usize = 1 << 20;
/// A stamp's tick is its low 31 bits (bit 31 is sampled LRU's flag), as `sampled::age`.
pub const TIME: u32 = (1 << 31) - 1;

/// Which clock the gate reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockKind {
	/// Bytes allocated in the fast tier (`PAPER_LCT_CLOCK=bytes`, the default).
	Bytes,
	/// The wall tick (`PAPER_LCT_CLOCK=wall`): the old gap rule.
	Wall,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
	/// The gate replaces sampled's promotion rule (`PAPER_LCT=1`); false: counters and clock only (`PAPER_LCT_STATS=1`).
	pub gate: bool,
	pub clock: ClockKind,
}

fn env_is(key: &str) -> bool {
	std::env::var(key).is_ok_and(|v| v.trim() == "1")
}

/// The mode's settings, read once; `None` (off) unless `PAPER_LCT=1` or `PAPER_LCT_STATS=1` took.
pub fn config() -> Option<&'static Config> {
	static C: OnceLock<Option<Config>> = OnceLock::new();

	C.get_or_init(|| {
		let gate = env_is("PAPER_LCT");
		let stats = env_is("PAPER_LCT_STATS");

		if !gate && !stats {
			return None;
		}

		let clock = match std::env::var("PAPER_LCT_CLOCK").map(|v| v.trim().to_ascii_lowercase()).as_deref() {
			Ok("wall") => ClockKind::Wall,
			_ => ClockKind::Bytes,
		};
		let s = crate::sampled::config();
		let fixed = s.is_some_and(|c| c.fixed);
		let promotes = s.is_some_and(|c| c.fixed && c.fixed_promote && c.promoter_room);
		let lru = s.is_some_and(|c| !c.lfu && !c.s3);
		let ledger = crate::ledger::on();

		if gate && !(promotes && lru && !ledger) {
			eprintln!(
				"LCT WARNING: PAPER_LCT=1 needs PAPER_SAMPLED=1 PAPER_SAMPLED_STATIC=1 PAPER_SAMPLED_STATIC_PROMOTE=1 PAPER_SAMPLED_PROMOTER_ROOM=1, the LRU stamps and no ledger; found sampled={} static={} static_promote_with_room={} lru={} ledger={}: LCT stays OFF",
				s.is_some(),
				fixed,
				promotes,
				lru,
				ledger
			);

			return None;
		}

		if !gate && !(fixed && lru) {
			eprintln!(
				"LCT WARNING: PAPER_LCT_STATS=1 needs PAPER_SAMPLED=1 PAPER_SAMPLED_STATIC=1 and the LRU stamps; found sampled={} static={} lru={}: LCT stays OFF",
				s.is_some(),
				fixed,
				lru
			);

			return None;
		}

		let c = Config { gate, clock };

		eprintln!(
			"LCT on: gate={} clock={} ring_ticks={RING_TICKS} ring_mib={} tick_us={} (a slow hit promotes iff its gap since the previous access, on the clock, is under DRAM turnover = running mean (1/64) of demoted victims' age on the clock; none measured: promote; SETs by fixed placement)",
			u8::from(c.gate),
			if c.clock == ClockKind::Bytes { "bytes" } else { "wall" },
			RING_TICKS * 8 >> 20,
			s.map_or(1000, |c| c.tick.as_micros())
		);

		Some(c)
	})
	.as_ref()
}

/// Whether the clock and counters run (`PAPER_LCT=1` or `PAPER_LCT_STATS=1`, taken): one load after the first call.
#[inline]
pub fn active() -> bool {
	static A: OnceLock<bool> = OnceLock::new();

	*A.get_or_init(|| config().is_some())
}

/// Whether the gate replaces sampled's promotion rule (`PAPER_LCT=1`, taken): one load after the first call.
#[inline]
pub fn on() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();

	*ON.get_or_init(|| config().is_some_and(|c| c.gate))
}

// ---------------------------------------------------------------------------------------------------------------
// Rule 1: the clock.
// ---------------------------------------------------------------------------------------------------------------

const SHARDS: usize = 16;

#[repr(align(128))]
struct Padded(AtomicU64);

/// Bytes allocated in the fast tier, per shard of threads (each thread adds to one).
static INSERTED: [Padded; SHARDS] = [const { Padded(AtomicU64::new(0)) }; SHARDS];
static NEXT_SHARD: AtomicUsize = AtomicUsize::new(0);

thread_local! {
	static SHARD: usize = NEXT_SHARD.fetch_add(1, Relaxed) % SHARDS;
}

/// A fast-tier allocation of `bytes` (`phys::charge`): the clock moves on by its size.
#[inline]
pub fn note_inserted(bytes: u64) {
	let shard = SHARD.try_with(|s| *s).unwrap_or(0);

	INSERTED[shard].0.fetch_add(bytes, Relaxed);
}

/// The clock now: every byte allocated in the fast tier so far.
pub fn inserted() -> u64 {
	INSERTED.iter().map(|p| p.0.load(Relaxed)).sum()
}

/// The clock at each tick, `len` ticks back. One writer (the ticker); readers take the last tick it published.
pub struct Ring {
	v: Box<[AtomicU64]>,
	/// Entries this many ticks from being overwritten are not read (the ticker may run ahead while one is read).
	guard: usize,
	last: AtomicU32,
	published: AtomicU32,
}

impl Ring {
	/// A ring of `len` ticks (a power of two, at least 16), every entry 0 and tick 1 (the clock's first) recorded.
	pub fn new(len: usize) -> Self {
		Self::starting_at(len, 1)
	}

	/// `new`, with `tick` as the last tick recorded (tests: the wrap).
	pub fn starting_at(len: usize, tick: u32) -> Self {
		assert!(len.is_power_of_two() && len >= 16);

		Self {
			v: (0..len).map(|_| AtomicU64::new(0)).collect(),
			guard: (len / 16).max(2),
			last: AtomicU32::new(tick & TIME),
			published: AtomicU32::new(tick & TIME),
		}
	}

	fn idx(&self, tick: u32) -> usize {
		(tick as usize) & (self.v.len() - 1)
	}

	/// The ticker: `bytes` is the clock at `tick`, and at every tick skipped since the last one recorded (no stamp
	/// carries a skipped tick: the sampled clock never showed it). A tick not after the last one is ignored.
	pub fn record(&self, tick: u32, bytes: u64) {
		let tick = tick & TIME;
		let last = self.last.load(Relaxed);
		let ahead = tick.wrapping_sub(last) & TIME;

		if ahead == 0 || ahead > TIME / 2 {
			return;
		}

		let n = (ahead as usize).min(self.v.len());

		for i in 0..n {
			let t = tick.wrapping_sub(i as u32) & TIME;

			self.v[self.idx(t)].store(bytes, Relaxed);
		}

		self.last.store(tick, Relaxed);
		self.published.store(tick, Release);
	}

	/// The clock at `tick` as recorded (a tick older than the ring reads whatever replaced it).
	pub fn at(&self, tick: u32) -> u64 {
		self.v[self.idx(tick & TIME)].load(Relaxed)
	}

	/// The last tick recorded.
	pub fn now(&self) -> u32 {
		self.published.load(Acquire)
	}

	/// The clock's advance from `then` (a stamp's tick) to the last tick recorded: 0 when `then` is not before it,
	/// `None` when `then` is older than the ring keeps (less its guard).
	pub fn gap(&self, then: u32) -> Option<u64> {
		let now = self.now();
		let back = now.wrapping_sub(then & TIME) & TIME;

		if back > TIME / 2 {
			return Some(0);
		}

		if back as usize >= self.v.len() - self.guard {
			return None;
		}

		Some(self.at(now).saturating_sub(self.at(then)))
	}
}

fn ring() -> &'static Ring {
	static R: OnceLock<Ring> = OnceLock::new();

	R.get_or_init(|| Ring::new(RING_TICKS))
}

/// The ticker's work at each new `tick` (`sampled::start_ticker`, before the tick is shown): records the clock, and
/// once a second keeps the turnover for the summary. Nothing unless `active()`.
pub fn tick(tick: u32) {
	if !active() {
		return;
	}

	ring().record(tick, inserted());

	static NEXT_SAMPLE: AtomicU32 = AtomicU32::new(1000);

	let per_s = crate::sampled::config().map_or(1000, |c| (1_000_000 / c.tick.as_micros().max(1)).max(1) as u32);

	if tick.wrapping_sub(NEXT_SAMPLE.load(Relaxed)) & TIME < TIME / 2 {
		NEXT_SAMPLE.store(tick.wrapping_add(per_s) & TIME, Relaxed);

		let bytes = TURNOVER.load(Relaxed);
		let wall = crate::sampled::dram_life();

		if bytes != 0 || wall != 0 {
			if let Ok(mut v) = SAMPLES.lock() {
				v.push((bytes, wall));
			}
		}
	}
}

// ---------------------------------------------------------------------------------------------------------------
// Rule 2: DRAM turnover.
// ---------------------------------------------------------------------------------------------------------------

/// DRAM turnover on the byte clock: a running mean (1/64) of demoted victims' clock-age; 0 before the first.
static TURNOVER: AtomicU64 = AtomicU64::new(0);
/// Victims' clock-ages, by power of two (bucket b: [2^(b-1), 2^b), bucket 0: 0).
static VICTIM_HIST: [AtomicU64; 65] = [const { AtomicU64::new(0) }; 65];
/// The turnover once a second, (bytes, wall ticks), from the first nonzero.
static SAMPLES: Mutex<Vec<(u64, u32)>> = Mutex::new(Vec::new());

/// The running mean's step: the first sample as it is, then 63/64 of the old and 1/64 of the new; never 0 once set.
#[inline]
pub fn ewma(old: u64, x: u64) -> u64 {
	if old == 0 { x.max(1) } else { (old - old / 64 + x / 64).max(1) }
}

/// The power-of-two bucket of `x`: 0 for 0, else its bit length.
#[inline]
pub fn bucket(x: u64) -> usize {
	(64 - x.leading_zeros()) as usize
}

/// DRAM turnover on the byte clock now (0: none measured yet).
#[inline]
pub fn turnover() -> u64 {
	TURNOVER.load(Relaxed)
}

/// A demotion from the fast tier of a victim last accessed `since` ticks ago (`sampled::note_demoted`).
pub fn note_demoted(since: u32) {
	if !active() {
		return;
	}

	let then = crate::sampled::now().wrapping_sub(since) & TIME;

	let Some(age) = ring().gap(then) else {
		count(Stat::VictimsBeyondRing, 1);
		return;
	};

	TURNOVER.store(ewma(TURNOVER.load(Relaxed), age), Relaxed);
	VICTIM_HIST[bucket(age)].fetch_add(1, Relaxed);
	count(Stat::Victims, 1);
}

// ---------------------------------------------------------------------------------------------------------------
// Rule 3: the gate.
// ---------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
	/// No turnover measured yet: promote.
	AllowUnmeasured,
	/// The gap is under the turnover: promote.
	Allow,
	/// The gap is the turnover or more: stay slow.
	Decline,
	/// The previous access is older than the ring keeps: stay slow.
	DeclineBeyondRing,
}

/// The gate: `gap` on the clock since the previous access (`None`: older than the ring) against `turnover` (0: none
/// measured yet).
#[inline]
pub fn decide(gap: Option<u64>, turnover: u64) -> Decision {
	match gap {
		_ if turnover == 0 => Decision::AllowUnmeasured,
		None => Decision::DeclineBeyondRing,
		Some(g) if g < turnover => Decision::Allow,
		Some(_) => Decision::Decline,
	}
}

/// Whether a slow hit promotes (`sampled::admits_promotion`, under `on()`): `prev` is the stamp the hit found, `now`
/// the sampled tick.
pub fn admits(now: u32, prev: u32) -> bool {
	let d = match config().map_or(ClockKind::Bytes, |c| c.clock) {
		ClockKind::Bytes => decide(ring().gap(prev & TIME), TURNOVER.load(Relaxed)),
		ClockKind::Wall => decide(Some(u64::from(crate::sampled::age(now, prev))), u64::from(crate::sampled::dram_life())),
	};

	count(
		match d {
			Decision::AllowUnmeasured => Stat::AllowedUnmeasured,
			Decision::Allow => Stat::Allowed,
			Decision::Decline => Stat::Declined,
			Decision::DeclineBeyondRing => Stat::DeclinedBeyondRing,
		},
		1,
	);

	matches!(d, Decision::Allow | Decision::AllowUnmeasured)
}

/// A hit served from the slow tier (`PaperCache::send_get`), gate or not.
#[inline]
pub fn note_cxl_hit() {
	count(Stat::CxlHits, 1);
}

// ---------------------------------------------------------------------------------------------------------------
// Rule 4: where SETs go (fixed placement's rule; counted here).
// ---------------------------------------------------------------------------------------------------------------

/// Set at the first SET fixed placement's rule built slow: the fast tier had reached its target.
static FULL: AtomicBool = AtomicBool::new(false);
/// The fast tier's value target fixed placement used last (`fast_frac x eff`), in bytes.
static TARGET: AtomicU64 = AtomicU64::new(0);

/// A SET's tier under fixed placement: `fast` (built in DRAM) or not; `by_rule`: the rule sent it slow (the fast
/// tier at its target), rather than the design.
#[inline]
pub fn note_set(fast: bool, by_rule: bool) {
	if fast {
		count(Stat::SetsDram, 1);

		if FULL.load(Relaxed) {
			count(Stat::SetsDramAfterFull, 1);
		}
	} else {
		count(Stat::SetsCxl, 1);

		if by_rule && !FULL.load(Relaxed) {
			FULL.store(true, Relaxed);
		}
	}
}

/// The fast tier's target fixed placement compared with (stored only when it changes).
#[inline]
pub fn note_target(target: i64) {
	let t = target.max(0) as u64;

	if TARGET.load(Relaxed) != t {
		TARGET.store(t, Relaxed);
	}
}

// ---------------------------------------------------------------------------------------------------------------
// Counters and the summary.
// ---------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
#[repr(usize)]
pub enum Stat {
	CxlHits,
	Allowed,
	AllowedUnmeasured,
	Declined,
	DeclinedBeyondRing,
	SetsDram,
	SetsCxl,
	SetsDramAfterFull,
	Victims,
	VictimsBeyondRing,
}

const STATS: usize = Stat::VictimsBeyondRing as usize + 1;
static TOTALS: [AtomicU64; STATS] = [const { AtomicU64::new(0) }; STATS];

struct Local {
	v: [Cell<u64>; STATS],
	n: Cell<u32>,
}

impl Local {
	fn flush(&self) {
		for (i, x) in self.v.iter().enumerate() {
			let x = x.replace(0);

			if x != 0 {
				TOTALS[i].fetch_add(x, Relaxed);
			}
		}

		self.n.set(0);
	}
}

impl Drop for Local {
	fn drop(&mut self) {
		self.flush();
	}
}

thread_local! {
	static LOCAL: Local = const { Local { v: [const { Cell::new(0) }; STATS], n: Cell::new(0) } };
}

#[inline]
pub fn count(stat: Stat, by: u64) {
	let _ = LOCAL.try_with(|l| {
		let c = &l.v[stat as usize];

		c.set(c.get() + by);

		let n = l.n.get() + 1;

		if n >= 4096 {
			l.flush();
		} else {
			l.n.set(n);
		}
	});
}

/// The counts so far (this thread's folded in first; other live threads are short by under 4,096 each).
#[derive(Clone, Copy, Debug, Default)]
pub struct Totals {
	pub cxl_hits: u64,
	pub allowed: u64,
	pub allowed_unmeasured: u64,
	pub declined: u64,
	pub declined_beyond_ring: u64,
	pub sets_dram: u64,
	pub sets_cxl: u64,
	pub sets_dram_after_full: u64,
	pub victims: u64,
	pub victims_beyond_ring: u64,
	pub inserted: u64,
	pub turnover: u64,
}

pub fn totals() -> Totals {
	let _ = LOCAL.try_with(Local::flush);

	let t = |s: Stat| TOTALS[s as usize].load(Relaxed);

	Totals {
		cxl_hits: t(Stat::CxlHits),
		allowed: t(Stat::Allowed),
		allowed_unmeasured: t(Stat::AllowedUnmeasured),
		declined: t(Stat::Declined),
		declined_beyond_ring: t(Stat::DeclinedBeyondRing),
		sets_dram: t(Stat::SetsDram),
		sets_cxl: t(Stat::SetsCxl),
		sets_dram_after_full: t(Stat::SetsDramAfterFull),
		victims: t(Stat::Victims),
		victims_beyond_ring: t(Stat::VictimsBeyondRing),
		inserted: inserted(),
		turnover: turnover(),
	}
}

/// The `q` quantile (0..=1) of `v`, sorted in place; 0 when empty.
pub fn quantile<T: Copy + Ord + Default>(v: &mut [T], q: f64) -> T {
	if v.is_empty() {
		return T::default();
	}

	v.sort_unstable();

	let i = ((v.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;

	v[i]
}

/// The `q` quantile of a power-of-two histogram, as its bucket's upper bound (2^b; 0 for bucket 0).
pub fn hist_quantile(h: &[u64], q: f64) -> u64 {
	let n: u64 = h.iter().sum();

	if n == 0 {
		return 0;
	}

	let want = ((n as f64) * q.clamp(0.0, 1.0)).ceil().max(1.0) as u64;
	let mut seen = 0;

	for (b, &c) in h.iter().enumerate() {
		seen += c;

		if seen >= want {
			return if b == 0 { 0 } else { 1u64 << b.min(63) };
		}
	}

	1u64 << 63
}

/// `LCT_SUMMARY ...` at shutdown (nothing unless `active()`).
pub fn dump() {
	let Some(c) = config() else { return };

	let t = totals();
	let s = crate::sampled::totals();
	let st = |x: crate::sampled::Stat| s[x as usize];
	let queued = st(crate::sampled::Stat::PromoteQueued);
	let p_hit = st(crate::sampled::Stat::PromotedHit);
	let p_unhit = st(crate::sampled::Stat::PromotedDemotedUnhit);
	let mib = |b: u64| b as f64 / 1048576.0;
	let tick_us = crate::sampled::config().map_or(1000.0, |c| c.tick.as_micros() as f64);
	let ms = |ticks: u32| f64::from(ticks) * tick_us / 1000.0;
	let samples = SAMPLES.lock().map(|v| v.clone()).unwrap_or_default();
	let mut bytes: Vec<u64> = samples.iter().map(|s| s.0).filter(|&b| b != 0).collect();
	let mut wall: Vec<u32> = samples.iter().map(|s| s.1).filter(|&w| w != 0).collect();
	let (b_n, w_n) = (bytes.len(), wall.len());
	let (b_min, b_max) = (bytes.iter().copied().min().unwrap_or(0), bytes.iter().copied().max().unwrap_or(0));
	let (w_min, w_max) = (wall.iter().copied().min().unwrap_or(0), wall.iter().copied().max().unwrap_or(0));
	let b_p10 = quantile(&mut bytes, 0.10);
	let b_p50 = quantile(&mut bytes, 0.50);
	let b_p90 = quantile(&mut bytes, 0.90);
	let w_p50 = quantile(&mut wall, 0.50);
	let hist: Vec<u64> = VICTIM_HIST.iter().map(|h| h.load(Relaxed)).collect();
	let target = TARGET.load(Relaxed);
	let decided = t.allowed + t.allowed_unmeasured + t.declined + t.declined_beyond_ring;
	let share = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f64 / b as f64 };

	eprintln!(
		"LCT_SUMMARY gate={} clock={} cxl_hits={} decided={} allowed={} allowed_unmeasured={} declined={} declined_beyond_ring={} declined_share={:.4} promote_queued={} promoted_hit={} promoted_demoted_unhit={} promoted_hit_per_queued={:.4} sets_dram={} sets_cxl={} sets_dram_after_full={} inserted_mib={:.1} dram_target_mib={:.1} turnover_mib_p50={:.1} turnover_mib_min={:.1} turnover_mib_max={:.1} turnover_mib_p10={:.1} turnover_mib_p90={:.1} turnover_samples={} turnover_final_mib={:.1} turnover_p50_x_target={:.3} wall_life_ms_p50={:.1} wall_life_ms_min={:.1} wall_life_ms_max={:.1} wall_samples={} wall_final_ms={:.1} victims={} victims_beyond_ring={} victim_age_mib_p10_le={:.1} victim_age_mib_p50_le={:.1} victim_age_mib_p90_le={:.1}",
		u8::from(c.gate),
		if c.clock == ClockKind::Bytes { "bytes" } else { "wall" },
		t.cxl_hits,
		decided,
		t.allowed,
		t.allowed_unmeasured,
		t.declined,
		t.declined_beyond_ring,
		share(t.declined + t.declined_beyond_ring, decided),
		queued,
		p_hit,
		p_unhit,
		share(p_hit, queued),
		t.sets_dram,
		t.sets_cxl,
		t.sets_dram_after_full,
		mib(t.inserted),
		mib(target),
		mib(b_p50),
		mib(b_min),
		mib(b_max),
		mib(b_p10),
		mib(b_p90),
		b_n,
		mib(t.turnover),
		share(b_p50, target),
		ms(w_p50),
		ms(w_min),
		ms(w_max),
		w_n,
		ms(crate::sampled::dram_life()),
		t.victims,
		t.victims_beyond_ring,
		mib(hist_quantile(&hist, 0.10)),
		mib(hist_quantile(&hist, 0.50)),
		mib(hist_quantile(&hist, 0.90))
	);
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn lct_ring_fills_skipped_ticks_and_measures_gaps() {
		let r = Ring::new(64);

		assert_eq!(r.now(), 1);
		assert_eq!(r.gap(1), Some(0));
		r.record(5, 100);
		r.record(9, 300);
		assert_eq!(r.now(), 9);

		for t in 2..=5 {
			assert_eq!(r.at(t), 100, "tick {t}: skipped ticks take the clock seen at the next recorded one");
		}

		for t in 6..=9 {
			assert_eq!(r.at(t), 300);
		}

		assert_eq!(r.at(1), 0, "the clock starts at 0 at tick 1");
		assert_eq!(r.gap(5), Some(200));
		assert_eq!(r.gap(1), Some(300));
		assert_eq!(r.gap(9), Some(0), "a stamp of this tick: no gap");
		assert_eq!(r.gap(12), Some(0), "a stamp ahead of the last recorded tick reads as no gap");
		r.record(9, 999);
		assert_eq!(r.at(9), 300, "a tick already recorded is not recorded again");
		r.record(7, 999);
		assert_eq!(r.now(), 9, "nor one before it");
	}

	#[test]
	fn lct_ring_refuses_ticks_older_than_it_keeps() {
		let r = Ring::new(64); // guard 4: 60 ticks back is the oldest read

		r.record(10, 50);
		r.record(69, 70);
		assert_eq!(r.gap(10), Some(20), "59 ticks back");
		r.record(70, 80);
		assert_eq!(r.gap(10), None, "60 ticks back: past the guard");
		assert_eq!(r.gap(11), Some(10), "ticks 11-69 were recorded at 70");
		r.record(70 + 200, 90);
		assert_eq!(r.gap(70), None, "a jump past the whole ring");
		assert_eq!(r.gap(269), Some(0));
	}

	#[test]
	fn lct_ring_wraps_with_the_31_bit_tick() {
		let r = Ring::starting_at(64, TIME - 3);

		r.record(TIME - 2, 10);
		r.record(TIME, 20);
		r.record(3, 50); // TIME -> 0 -> 1 -> 2 -> 3: four ticks on
		assert_eq!(r.now(), 3);
		assert_eq!(r.gap(TIME - 2), Some(40));
		assert_eq!(r.gap(TIME), Some(30));
		assert_eq!(r.gap(0), Some(0));
		assert_eq!(r.gap(TIME | (1 << 31)), Some(30), "the flag bit is not part of the tick");
	}

	#[test]
	fn lct_the_clock_counts_every_threads_bytes() {
		let before = inserted();
		let hs: Vec<_> = (0..4)
			.map(|_| {
				std::thread::spawn(|| {
					for _ in 0..100 {
						note_inserted(10);
					}
				})
			})
			.collect();

		for h in hs {
			h.join().unwrap();
		}

		assert!(inserted() - before >= 4000);
	}

	#[test]
	fn lct_turnover_is_a_running_mean_of_victims() {
		assert_eq!(ewma(0, 6400), 6400, "the first victim sets it");
		assert_eq!(ewma(0, 0), 1, "a zero-age first victim still counts as measured");
		assert_eq!(ewma(6400, 0), 6300);
		assert_eq!(ewma(6400, 12800), 6500);
		assert_eq!(ewma(1, 0), 1, "never back to unmeasured");

		let mut t = 0;

		for _ in 0..2000 {
			t = ewma(t, 1 << 20);
		}

		assert_eq!(t, 1 << 20, "a steady victim age is the turnover");
	}

	#[test]
	fn lct_victim_age_histogram_and_quantiles() {
		assert_eq!(bucket(0), 0);
		assert_eq!(bucket(1), 1);
		assert_eq!(bucket(1023), 10);
		assert_eq!(bucket(1024), 11);

		let mut h = [0u64; 65];

		h[bucket(100)] += 8; // bucket 7: <= 128
		h[bucket(5000)] += 2; // bucket 13: <= 8192
		assert_eq!(hist_quantile(&h, 0.5), 128);
		assert_eq!(hist_quantile(&h, 0.8), 128);
		assert_eq!(hist_quantile(&h, 0.9), 8192);
		assert_eq!(hist_quantile(&[0; 65], 0.5), 0);

		let mut v = vec![5u64, 1, 9, 3, 7];

		assert_eq!(quantile(&mut v, 0.5), 5);
		assert_eq!(quantile(&mut v, 0.0), 1);
		assert_eq!(quantile(&mut v, 1.0), 9);
		assert_eq!(quantile::<u64>(&mut [], 0.5), 0);
	}

	#[test]
	fn lct_gate_promotes_only_gaps_under_the_turnover() {
		assert_eq!(decide(Some(5), 0), Decision::AllowUnmeasured, "no turnover yet: promote");
		assert_eq!(decide(None, 0), Decision::AllowUnmeasured);
		assert_eq!(decide(Some(99), 100), Decision::Allow);
		assert_eq!(decide(Some(0), 100), Decision::Allow);
		assert_eq!(decide(Some(100), 100), Decision::Decline, "a gap equal to the turnover stays slow");
		assert_eq!(decide(Some(1 << 40), 100), Decision::Decline);
		assert_eq!(decide(None, 100), Decision::DeclineBeyondRing);
	}

	#[test]
	fn lct_gate_on_the_byte_clock_end_to_end() {
		// The clock moves 1 MiB a tick; victims last touched 4 ticks before their demotion set the turnover at 4 MiB.
		let r = Ring::new(64);
		let mib = 1u64 << 20;

		for t in 2..=20u32 {
			r.record(t, u64::from(t - 1) * mib);
		}

		let mut turnover = 0;

		for _ in 0..64 {
			turnover = ewma(turnover, r.gap(16).unwrap());
		}

		assert_eq!(turnover, 4 * mib);
		assert_eq!(decide(r.gap(17), turnover), Decision::Allow, "3 MiB since its previous access");
		assert_eq!(decide(r.gap(16), turnover), Decision::Decline, "4 MiB");
		assert_eq!(decide(r.gap(2), turnover), Decision::Decline, "18 MiB");
		// The clock stands still while nothing enters DRAM: the gaps stop growing, whatever the wall time.
		for t in 21..=40u32 {
			r.record(t, 19 * mib);
		}

		assert_eq!(decide(r.gap(17), turnover), Decision::Allow, "still 3 MiB, 20 ticks later");
	}

	#[test]
	fn lct_off_without_the_env() {
		// The unit tests run without sampled mode: LCT stays off even when PAPER_LCT=1 is in the environment (the
		// knobs-on pass of the build script), with a warning.
		assert!(crate::sampled::config().is_none(), "the test env turned sampled mode on");
		assert!(!active());
		assert!(!on());
		assert!(config().is_none());
	}
}
