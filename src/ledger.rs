/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, ldg): THE PROMOTION LEDGER (`PAPER_LEDGER=1`). Valid only with `PAPER_SAMPLED=1
//! PAPER_SAMPLED_STATIC=1 PAPER_SAMPLED_STATIC_PROMOTE=1 PAPER_SAMPLED_PROMOTER_ROOM=1` and the LRU policy (no
//! `PAPER_SAMPLED_POLICY`); otherwise `LEDGER WARNING: ...` and off. It replaces static placement's promotion rule
//! (`PAPER_SAMPLED_PROMOTE`, then ignored) with a per-size-class gate learned online from a ledger of what
//! promotions cost and what they earn:
//!
//! * THE STAMP (`crate::sampled`'s LRU stamp, under the ledger): bit 31 the promotion flag ("promoted, not hit
//!   since", as without the ledger), bit 30 P ("arrived by promotion": set when a promotion's copy lands fast,
//!   cleared when it is demoted), bits 28-29 R (the short-reuse counter), bits 0-27 the tick (a 1 ms tick wraps
//!   after 74 hours).
//! * R, on every hit (`hit_stamp`): short iff `sampled::dram_life()` is 0 (not measured yet) or the gap since the
//!   previous access is under it; R = short ? min(3, R + 1) : 0.
//! * THE SIZE CLASS of a `len`-byte value: clamp(floor(log2(max(len, 1))) - 6, 0, 15): class 0 under 128 B, class
//!   c in [2^(c+6), 2^(c+7)) B, class 15 2 MiB and up.
//! * THE GATE (`admits`), on a slow-tier hit: promote iff the R this hit leaves is >= k[class]; k in 1..=4,
//!   initially 2. k = 4 never promotes, but for EXPLORATION: one in 64 of a thread's slow hits with R = 3 in that
//!   class promotes anyway.
//! * BENEFIT: every fast-tier hit of an object with P set credits its class S ns (per thread, no shared atomic).
//!   S[class] is the class's measured mean slow-hit minus mean fast-hit GET time -- the GET-stage sampler's timed
//!   hits (`get_stages`, every `GET_STAGES_EVERY`-th GET; their total, hash to event), a running sum per tier
//!   halved past 65,536 samples, at least 0 -- once each tier has 1,000 samples; until then 250 ns + 0.14 ns x
//!   len, the hit's length.
//! * COST: a promotion's consumer times its `apply_migration_with` call (landed or not) and each demotion it makes
//!   for the promotion's room (`sampled_room::make_room_for_promotion`), and charges the sum to the promoted
//!   object's class. NOT charged: lock waits other requests suffer, bandwidth contention, the queue's wait.
//! * THE CONTROLLER (`epoch`), every `PAPER_LEDGER_EPOCH_MS` (1000) on the sampled tick thread: each class adds the
//!   epoch's benefit, cost and promotions to its window; a window holding >= 200 promotions is judged -- v =
//!   (benefit - cost) per promotion; v < 0: k = min(4, k + 1); else benefit > 2 x cost: k = max(1, k - 1) -- and
//!   restarts. A window under 200 is carried into the next epoch (`PAPER_LEDGER_CARRY=0`: dropped, so that only a
//!   class with 200 promotions within one epoch is judged -- and a class at k = 4 then needs 12,800 slow hits with
//!   R = 3 in an epoch for its explorations to count).
//!
//! THE WARM BAND (`PAPER_LEDGER_WARM=1`, with the ledger): a reuse that comes back very soon is served from the
//! CPU cache whatever the tier, so it neither makes an object look worth promoting nor earns a DRAM hit anything.
//! t_L, the CPU cache's lifetime in ticks, is `dram_life() x (LLC bytes / the fast tier's capacity)` -- the LLC
//! from `PAPER_LEDGER_LLC_MB` (MiB), else cpu0's L3 in sysfs, else 32 MiB; the capacity the status' effective one
//! (the whole one before that is measured), as `sampled_room::fast_mark` reads it, noted at the cache's start and
//! at each promotion -- and 0 while `dram_life()` is 0. A hit whose gap is under t_L leaves R as it was; t_L <=
//! gap < `dram_life()` (or `dram_life()` 0) counts, R = min(3, R + 1); a longer gap resets R. A fast hit of a P
//! object under t_L credits nothing and counts as a `burst_hit`. Off, t_L is 0 and both rules are the ones above.
//! ldg3: `PAPER_LEDGER_WARM_TL=bytes`: t_L = LLC bytes / the bytes the hits touched per second over the last epoch
//! (value + 128 B per hit), rounded to the nearest tick, at most the fast tier's life -- the LLC churns with every
//! hit's copy, not with the fast tier's turnover.
//!
//! ldg4 (ledger v2), each switch off by default: `PAPER_LEDGER_ROOM=own`: a promotion's room demotes only until its
//! victims' value bytes cover the promoted value's (or the fast tier is under its target, as before), at most
//! `max_per_set`; what the fixed placement's new sets push over the target is no longer demoted, and charged, by
//! promotions. `PAPER_LEDGER_EXPLORE_BACKOFF=1`: a class at k = 4 explores one in `EXPLORE_DIV[class]` of its R = 3
//! slow hits, which doubles each time a judgment keeps it at 4 (at most `EXPLORE_MAX`) and goes back to `EXPLORE`
//! when the class turns on.
//!
//! ldg5 (ledger v3, `PAPER_LEDGER_COHORT=1`, off by default): THE COHORT LEDGER. A promotion's landing stamps its
//! epoch mod 4 (bits 26-27; the tick keeps the low 26 bits) and the tick now; a DRAM hit of a P object credits S to
//! that cohort while the cohort is under `COHORT_H` epochs old, and past that clears P (and the tag) instead. A
//! cohort is judged when `COHORT_H` old, if its class's k has not changed since it began (else it is dropped as
//! stale): no epoch is judged on another epoch's hits.
//!
//! ldg2: COST MODES (`PAPER_LEDGER_COST`, `crate::ledger_cost`): `full` (the measured time, as above), `busy` (x w
//! from the process's CPUs' busy fraction over the epoch), `budget` (a token bucket of move time; promotions within it
//! cost 0). THE VICTIM COMPARISON (`PAPER_LEDGER_VICTIM=1`, `crate::ledger_victim`): a promotion that needs room goes
//! only if its hit's gap is under the age of the victim its room would demote first.
//!
//! Counts are per thread, folded into the totals every 128 events, at a thread's first event after an epoch
//! boundary, and when it exits. Lines: `LEDGER on: ...` (start), `LEDGER warm on: ...` (start, with the warm
//! band), `LEDGER k ...` (a class's k changes), `LEDGER_STATS ...` (shutdown, after `SAMPLED_STATS`).

use std::{
	cell::Cell,
	sync::{
		Mutex, OnceLock, PoisonError,
		atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed},
	},
	time::{Duration, Instant},
};

/// The promotion flag: "promoted, not hit since" (`crate::sampled`'s LRU flag, unchanged).
pub const FLAG: u32 = 1 << 31;
/// P: the object arrived by promotion (set when a promotion's copy lands fast, cleared when it is demoted).
pub const P: u32 = 1 << 30;
/// R, the short-reuse counter (0..=3), in bits 28-29.
pub const R_SHIFT: u32 = 28;
pub const R: u32 = 3 << R_SHIFT;
/// The tick, in the low 28 bits.
pub const TIME: u32 = (1 << R_SHIFT) - 1;
/// ldg5: under the cohort ledger, a P object's cohort tag (its landing epoch mod 4) in bits 26-27, the tick in the low
/// 26 bits (a 1 ms tick wraps after 18.6 hours).
pub const C_SHIFT: u32 = 26;
pub const C: u32 = 3 << C_SHIFT;
pub const TIME26: u32 = (1 << C_SHIFT) - 1;
/// ldg5: the horizon: a promotion earns the DRAM hits of its landing epoch and the next `COHORT_H - 1`, and its
/// cohort is judged when `COHORT_H` epochs old.
pub const COHORT_H: u32 = 3;
/// ldg5: a cohort's k when its class's k changed while it ran: never judged.
const K_STALE: u8 = 0;
/// ldg5: the cohort ledger's cohorts judged, dropped as stale (k changed) and dropped as late (judged at 4 or more).
static COHORTS_JUDGED: AtomicU64 = AtomicU64::new(0);
static COHORTS_STALE: AtomicU64 = AtomicU64::new(0);
static COHORTS_LATE: AtomicU64 = AtomicU64::new(0);
/// v5: each class's cost per promotion (f64 bits, ns): an EWMA of each epoch's (`epoch`), 0 before any.
static PCOST: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
/// v5b: each class's measured benefit per promotion (f64 bits, ns): an EWMA over its cohorts judged on time.
static MEASB: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];

/// v5b: a class's measured benefit per promotion in ns (density's calibration, `crate::dens::admit`), once a cohort
/// of 20 or more of its promotions was judged on time (a measured 0 is kept as 1 ps, so it stays a measurement).
pub fn measured_benefit_ns(c: usize) -> Option<f64> {
	let x = f64::from_bits(MEASB[c].load(Relaxed));

	(x > 0.0).then_some(x)
}

/// sw: the step timer's ticks per ns, for the switchback guard's lines (`crate::swb`).
pub(crate) fn ticks_per_ns() -> Option<f64> {
	tsc_per_ns()
}

/// v5: a class's cost per promotion in ns, for density-gated promotion (`crate::dens::admit`): measured (`PCOST`),
/// or before any promotion of the class twice a demotion's model (the copy and one room demotion).
pub fn promo_cost_ns(c: usize, len: u32) -> f64 {
	let x = f64::from_bits(PCOST[c].load(Relaxed));

	if x > 0.0 { x } else { 2.0 * (3200.0 + 0.37 * f64::from(len)) }
}

/// v5: whether S is timed without the GET's event step (`PAPER_LEDGER_S_NOEVENT=1`): the promotion request a slow
/// hit makes there is the ledger's own cost, not the tier's.
#[inline]
pub fn s_no_event() -> bool {
	static SNE: OnceLock<bool> = OnceLock::new();

	*SNE.get_or_init(|| on() && set("PAPER_LEDGER_S_NOEVENT"))
}

/// ldg5: whether the ledger judges promotions by cohort (`PAPER_LEDGER_COHORT=1`): one load after the first call;
/// never without the ledger.
#[inline]
pub fn cohort() -> bool {
	static CO: OnceLock<bool> = OnceLock::new();

	*CO.get_or_init(|| on() && set("PAPER_LEDGER_COHORT"))
}

/// ldg5: the stamp's tick: 26 bits under the cohort ledger, else 28.
#[inline]
fn tmask() -> u32 {
	if cohort() { TIME26 } else { TIME }
}

/// ldg5: what a hit's stamp keeps of the one it found besides R and the tick: P, and the tag under the cohort ledger.
#[inline]
fn kept() -> u32 {
	if cohort() { P | C } else { P }
}

/// ldg5: a cohort epoch in ticks: the controller's epoch over the sampled tick, at least 1.
fn cohort_ticks() -> u32 {
	static E: OnceLock<u32> = OnceLock::new();

	*E.get_or_init(|| {
		let tick = crate::sampled::config().map_or(Duration::from_millis(1), |c| c.tick);
		let epoch = config().map_or(Duration::from_secs(1), |c| c.epoch);

		if tick.is_zero() { 1 } else { ((epoch.as_nanos() / tick.as_nanos()) as u32).max(1) }
	})
}

/// ldg5: the cohort age, in epochs of `e` ticks, of the P object a hit at tick `now` found as `prev`. Its tag is its
/// landing epoch mod 4, and each earlier hit came within the horizon (one past it clears P), so the age is the one
/// value in [gap epochs, gap epochs + COHORT_H - 1] that matches the tag mod 4; `None` when none does.
pub fn cohort_age(now: u32, prev: u32, e: u32) -> Option<u32> {
	let e = e.max(1);
	let gap = now.wrapping_sub(prev) & TIME26;
	let cur = now / e;
	let gap_e = cur - now.saturating_sub(gap) / e;
	let tag = (prev & C) >> C_SHIFT;
	let d = cur.wrapping_sub(tag).wrapping_sub(gap_e) & 3;

	(d < COHORT_H).then_some(gap_e + d)
}

/// ldg5: `landed` under the cohort ledger at tick `now`, cohort epochs of `e` ticks: a promotion sets the flag, P, the
/// tag of epoch `now / e` and the tick now; a demotion clears the flag, P and the tag. R is kept.
pub fn landed_cohort(stamp: u32, fast: bool, now: u32, e: u32) -> u32 {
	if fast {
		(stamp & R) | FLAG | P | (((now / e.max(1)) & 3) << C_SHIFT) | (now & TIME26)
	} else {
		stamp & !(FLAG | P | C)
	}
}

/// Size classes: class 0 under 128 B, class c in [2^(c+6), 2^(c+7)) B, class 15 2 MiB and up.
pub const CLASSES: usize = 16;
/// A class's k at start; at `K_NEVER` it promotes only by exploration.
pub const K0: u8 = 2;
pub const K_NEVER: u8 = 4;
/// At k = 4, one in this many of a thread's slow hits with R = 3 in the class promotes.
pub const EXPLORE: u32 = 64;
/// ldg4: the exploration backoff's slowest rate (`PAPER_LEDGER_EXPLORE_BACKOFF=1`): one in this many.
pub const EXPLORE_MAX: u32 = 8192;
/// ldg4: each class's exploration divisor under the backoff (`EXPLORE` without it).
static EXPLORE_DIV: [AtomicU32; CLASSES] = [const { AtomicU32::new(EXPLORE) }; CLASSES];
/// ldg4: the own-bytes room's counts (`PAPER_LEDGER_ROOM=own`): room calls that demoted, their demotions, those whose
/// victims covered the promoted bytes, the victims' bytes and the promoted values' bytes.
static ROOM_CALLS: AtomicU64 = AtomicU64::new(0);
static ROOM_DEMOTED: AtomicU64 = AtomicU64::new(0);
static ROOM_COVERED: AtomicU64 = AtomicU64::new(0);
static ROOM_FREED: AtomicU64 = AtomicU64::new(0);
static ROOM_WANTED: AtomicU64 = AtomicU64::new(0);

/// ldg4: whether a promotion's room stops once its victims cover its own bytes (`PAPER_LEDGER_ROOM=own`): one load
/// after the first call; never without the ledger.
#[inline]
pub fn room_own() -> bool {
	static R: OnceLock<bool> = OnceLock::new();

	*R.get_or_init(|| on() && room_own_env())
}

/// ldg4: `PAPER_LEDGER_ROOM=own` as set (read once by `room_own`, and by `config` for its line).
fn room_own_env() -> bool {
	std::env::var("PAPER_LEDGER_ROOM").is_ok_and(|v| v.trim().eq_ignore_ascii_case("own"))
}

/// ldg4: whether an off class's exploration backs off (`PAPER_LEDGER_EXPLORE_BACKOFF=1`): one load after the first
/// call; never without the ledger.
#[inline]
pub fn backoff() -> bool {
	static B: OnceLock<bool> = OnceLock::new();

	*B.get_or_init(|| on() && set("PAPER_LEDGER_EXPLORE_BACKOFF"))
}

/// ldg4: one in how many of class `c`'s R = 3 slow hits explore at k = 4: `EXPLORE`, or its backoff's divisor.
#[inline]
fn explore_every(c: usize) -> u32 {
	if backoff() { EXPLORE_DIV[c].load(Relaxed) } else { EXPLORE }
}

/// ldg4: a class's exploration divisor after a judgment took it from `k` to `next`: back to `EXPLORE` once on
/// (`next` under 4); doubled, at most `EXPLORE_MAX`, when it was off and stays off; else as it was (`div`).
pub fn backoff_next(k: u8, next: u8, div: u32) -> u32 {
	if next < K_NEVER {
		EXPLORE
	} else if k == K_NEVER {
		div.saturating_mul(2).clamp(EXPLORE, EXPLORE_MAX)
	} else {
		div
	}
}

/// ldg4: whether a promotion's room loop stops before its next demotion: the fast tier would hold the promoted
/// `value` within `target` (as before), or, with the own-bytes room (`own`), the victims' `freed` bytes cover it.
#[inline]
pub fn room_done(fast: i64, value: i64, target: i64, own: bool, freed: i64) -> bool {
	fast + value <= target || (own && freed >= value)
}

/// ldg4: one own-bytes room call's demotions and bytes (`sampled_room::make_room_for_promotion`); a call that
/// demoted nothing is not counted.
pub fn note_room(demoted: u64, freed: i64, value: i64) {
	if demoted == 0 {
		return;
	}

	ROOM_CALLS.fetch_add(1, Relaxed);
	ROOM_DEMOTED.fetch_add(demoted, Relaxed);
	ROOM_COVERED.fetch_add(u64::from(freed >= value), Relaxed);
	ROOM_FREED.fetch_add(freed.max(0) as u64, Relaxed);
	ROOM_WANTED.fetch_add(value.max(0) as u64, Relaxed);
}
/// A class's window is judged once it holds this many promotions.
pub const MIN_PROMOS: u64 = 200;
/// A class's S is measured once each tier has this many timed hits in it.
pub const MIN_SAMPLES: u64 = 1000;
/// The warm band's LLC when neither `PAPER_LEDGER_LLC_MB` nor sysfs gives one.
pub const LLC_DEFAULT: u64 = 32 << 20;
/// A tier's running GET sums are halved past this many samples.
const HALVE_PAST: u64 = 1 << 16;
/// A thread folds its counts into the totals every this many events (and at its first after an epoch boundary).
const FLUSH_EVERY: u32 = 128;
/// `S_NS` of a class not measured yet.
const UNMEASURED: u32 = u32::MAX;
/// Where cpu0's L3 size is read from for the warm band.
const LLC_SYSFS: &str = "/sys/devices/system/cpu/cpu0/cache/index3/size";

#[derive(Clone, Copy, Debug)]
pub struct Config {
	/// The controller's period (`PAPER_LEDGER_EPOCH_MS`, 1000).
	pub epoch: Duration,
	/// A window under `MIN_PROMOS` is carried into the next epoch (`PAPER_LEDGER_CARRY`, 1; 0: dropped).
	pub carry: bool,
	/// The warm band (`PAPER_LEDGER_WARM=1`): the LLC's bytes and where they are from; `None` off.
	pub warm: Option<(u64, &'static str)>,
}

fn parse<T: std::str::FromStr>(key: &str) -> Option<T> {
	std::env::var(key).ok().and_then(|v| v.trim().parse::<T>().ok())
}

fn set(key: &str) -> bool {
	std::env::var(key).is_ok_and(|v| v.trim() == "1")
}

/// A sysfs cache size: bytes, or with a K, M or G suffix (powers of 1024).
pub fn parse_size(s: &str) -> Option<u64> {
	let s = s.trim();
	let (digits, unit) = match s.as_bytes().last().copied()? {
		b'K' | b'k' => (&s[..s.len() - 1], 1u64 << 10),
		b'M' | b'm' => (&s[..s.len() - 1], 1 << 20),
		b'G' | b'g' => (&s[..s.len() - 1], 1 << 30),
		_ => (s, 1),
	};

	digits.trim().parse::<u64>().ok().map(|n| n.saturating_mul(unit))
}

/// The warm band's LLC bytes and their source: `PAPER_LEDGER_LLC_MB` (MiB), else cpu0's L3 in sysfs, else 32 MiB.
fn llc() -> (u64, &'static str) {
	if let Some(mb) = parse::<f64>("PAPER_LEDGER_LLC_MB").filter(|m| *m > 0.0) {
		return ((mb * 1_048_576.0) as u64, "env");
	}

	match std::fs::read_to_string(LLC_SYSFS).ok().as_deref().and_then(parse_size) {
		Some(bytes) if bytes > 0 => (bytes, "sysfs"),
		_ => (LLC_DEFAULT, "default"),
	}
}

/// The ledger's settings, read once: `None` (off) unless `PAPER_LEDGER=1` with the sampled settings it needs
/// (`LEDGER WARNING` when those are missing, or when `PAPER_LEDGER_WARM=1` comes without the ledger).
pub fn config() -> Option<&'static Config> {
	static C: OnceLock<Option<Config>> = OnceLock::new();

	C.get_or_init(|| {
		if !set("PAPER_LEDGER") {
			if set("PAPER_LEDGER_WARM") {
				eprintln!("LEDGER WARNING: PAPER_LEDGER_WARM=1 without PAPER_LEDGER=1: the warm band is ignored");
			}

			// ldg2: likewise the cost modes and the victim comparison.
			if std::env::var("PAPER_LEDGER_COST").is_ok() || set("PAPER_LEDGER_VICTIM") {
				eprintln!("LEDGER WARNING: PAPER_LEDGER_COST / PAPER_LEDGER_VICTIM without PAPER_LEDGER=1: ignored");
			}

			return None;
		}

		let sampled = crate::sampled::config();
		let Some(s) = sampled.filter(|c| c.fixed && c.fixed_promote && c.promoter_room && !c.lfu && !c.s3) else {
			eprintln!(
				"LEDGER WARNING: PAPER_LEDGER=1 needs PAPER_SAMPLED=1 PAPER_SAMPLED_STATIC=1 PAPER_SAMPLED_STATIC_PROMOTE=1 PAPER_SAMPLED_PROMOTER_ROOM=1 and the LRU policy (no PAPER_SAMPLED_POLICY); found sampled={} static={} static_promote={} promoter_room={} policy={}: the ledger stays OFF (and PAPER_LEDGER_WARM with it)",
				sampled.is_some(),
				sampled.is_some_and(|c| c.fixed),
				sampled.is_some_and(|c| c.fixed_promote),
				sampled.is_some_and(|c| c.promoter_room),
				sampled.map_or("-", |c| if c.lfu { "lfu" } else if c.s3 { "s3" } else { "lru" })
			);
			return None;
		};

		let epoch_ms = parse::<u64>("PAPER_LEDGER_EPOCH_MS").filter(|&e| e > 0).unwrap_or(1000);
		let carry = std::env::var("PAPER_LEDGER_CARRY").map_or(true, |v| v.trim() != "0");
		let warm = set("PAPER_LEDGER_WARM").then(llc);

		eprintln!(
			"LEDGER on: epoch_ms={epoch_ms} k0={K0} explore=1/{EXPLORE} fallback_S=250ns+0.14ns/B min_promos={MIN_PROMOS} carry={} min_samples={MIN_SAMPLES} S_from={} classes={CLASSES} stamp=flag31,P30,R28-29,tick0-27 warm={} replaces_promote={}",
			u8::from(carry),
			if cfg!(feature = "get_stages") { "get_stages" } else { "fallback_only(no_get_stages)" },
			u8::from(warm.is_some()),
			match s.promote {
				crate::sampled::Promote::Every => "every",
				crate::sampled::Promote::Second => "second",
				crate::sampled::Promote::Gap => "gap",
			}
		);

		// ldg4: ledger v2's switches (`room_own`, `backoff`).
		eprintln!(
			"LEDGER v2 on: room={} explore_backoff={} explore=1/{EXPLORE}..1/{EXPLORE_MAX}",
			if room_own_env() { "own" } else { "target" },
			u8::from(set("PAPER_LEDGER_EXPLORE_BACKOFF"))
		);
		// ldg5: the cohort ledger (`cohort`).
		eprintln!(
			"LEDGER v3 on: cohort={} horizon={COHORT_H} tag_bits=26-27 tick_bits=26",
			u8::from(set("PAPER_LEDGER_COHORT"))
		);
		// v5: density-gated promotion (`crate::dens`) and S without the event step (`s_no_event`).
		eprintln!(
			"LEDGER v5 on: density_promote={} s_noevent={} v5b=calibrated+trickle",
			u8::from(set("PAPER_DENSITY_PROMOTE")),
			u8::from(set("PAPER_LEDGER_S_NOEVENT"))
		);
		// sw8: demotion samples apart from eviction samples (`sampled::Config::demote_n`).
		eprintln!("SAMPLED demote_n={} (PAPER_SAMPLED_DEMOTE_N; evictions n={})", s.demote_n, s.n);

		// ldg2: the cost mode's and the victim comparison's settings (`crate::ledger_cost`, `crate::ledger_victim`).
		crate::ledger_cost::init(Duration::from_millis(epoch_ms));
		crate::ledger_victim::init();

		Some(Config { epoch: Duration::from_millis(epoch_ms), carry, warm })
	})
	.as_ref()
}

/// Whether the ledger is on: one load after the first call.
#[inline]
pub fn on() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();

	*ON.get_or_init(|| config().is_some())
}

/// Whether the ledger's warm band is on (`PAPER_LEDGER_WARM=1`): one load after the first call.
#[inline]
pub fn warm() -> bool {
	static W: OnceLock<bool> = OnceLock::new();

	*W.get_or_init(|| config().is_some_and(|c| c.warm.is_some()))
}

/// The controller's period when the ledger is on (`sampled::start_ticker` runs `epoch` at it).
pub fn epoch_period() -> Option<Duration> {
	config().map(|c| c.epoch)
}

/// The warm band's t_L / `dram_life()` ratio, LLC bytes over the fast tier's capacity, as f64 bits (0: the band is
/// off, or no capacity noted yet), and that capacity.
static RATIO: AtomicU64 = AtomicU64::new(0);
static FAST_CAP: AtomicU64 = AtomicU64::new(0);

/// ldg3: bytes a hit touches beyond its value (its index row and header lines), for the warm band's t_L.
pub const TOUCH_OVERHEAD: u64 = 128;
/// ldg3: a thread folds its touched bytes into `TOUCHED` once it has this many.
const TOUCH_FLUSH: u64 = 1 << 20;
/// ldg3: bytes the hits touched (folded), the last epoch's reading, t_L in ticks, and its run's sums (us, epochs).
static TOUCHED: AtomicU64 = AtomicU64::new(0);
static TL_LAST: AtomicU64 = AtomicU64::new(0);
static TL_TICKS: AtomicU32 = AtomicU32::new(0);
static TL_SUM_US: AtomicU64 = AtomicU64::new(0);
static TL_N: AtomicU64 = AtomicU64::new(0);

thread_local! {
	/// ldg3: bytes this thread's hits touched since its last fold into `TOUCHED`.
	static TOUCH: Cell<u64> = const { Cell::new(0) };
}

/// ldg3: whether the warm band takes t_L from the touched bytes (`PAPER_LEDGER_WARM_TL=bytes`): one load after the
/// first call; never without the warm band.
#[inline]
pub fn tl_bytes() -> bool {
	static B: OnceLock<bool> = OnceLock::new();

	*B.get_or_init(|| warm() && std::env::var("PAPER_LEDGER_WARM_TL").is_ok_and(|v| v.trim().eq_ignore_ascii_case("bytes")))
}

/// ldg3: t_L in seconds for `bytes` touched over `period`: the time they take to pass `llc` bytes through (0 when
/// nothing was touched).
pub fn tl_secs_from(llc: u64, bytes: u64, period: Duration) -> f64 {
	if bytes == 0 { 0.0 } else { llc as f64 * period.as_secs_f64() / bytes as f64 }
}

/// ldg3: `secs` in ticks of `tick`, rounded to the nearest (0 for a zero tick).
pub fn tl_ticks_of(secs: f64, tick: Duration) -> u32 {
	if tick.is_zero() { 0 } else { (secs / tick.as_secs_f64()).round().clamp(0.0, f64::from(u32::MAX)) as u32 }
}

/// ldg3: the epoch's t_L from the bytes touched since the last one (`epoch`, when `tl_bytes`); `LEDGER warm tl: ...`
/// every 10 epochs.
fn tl_epoch(period: Duration, epoch: u32) {
	let Some((llc, _)) = config().and_then(|c| c.warm) else { return };
	let now = TOUCHED.load(Relaxed);
	let d = now.wrapping_sub(TL_LAST.swap(now, Relaxed));
	let tick = crate::sampled::config().map_or(Duration::from_millis(1), |c| c.tick);
	let secs = tl_secs_from(llc, d, period);
	let ticks = tl_ticks_of(secs, tick);

	TL_TICKS.store(ticks, Relaxed);

	if d > 0 {
		TL_SUM_US.fetch_add((secs * 1e6) as u64, Relaxed);
		TL_N.fetch_add(1, Relaxed);
	}

	if epoch % 10 == 0 {
		eprintln!(
			"LEDGER warm tl: epoch={epoch} gbps={:.2} t_L_us={:.0} t_L_ticks={ticks}",
			d as f64 / period.as_secs_f64() / 1e9,
			secs * 1e6
		);
	}
}

/// The fast tier's capacity in bytes, for the warm band's ratio (the cache's start, each promotion's room): a
/// change is stored, the first prints `LEDGER warm on: ...`. Nothing unless the warm band is on.
pub fn note_fast_capacity(bytes: u64) {
	if !warm() || bytes == 0 || FAST_CAP.load(Relaxed) == bytes {
		return;
	}

	let Some((llc, from)) = config().and_then(|c| c.warm) else { return };
	let ratio = llc as f64 / bytes as f64;

	RATIO.store(ratio.to_bits(), Relaxed);

	if FAST_CAP.swap(bytes, Relaxed) == 0 {
		// ldg3: which t_L rule (`tl_bytes`).
		let tl_desc = if tl_bytes() {
			format!("llc/bytes_touched_per_s (+{TOUCH_OVERHEAD} B per hit, last epoch, at most dram_life)")
		} else {
			format!("dram_life x {ratio:.6}")
		};

		eprintln!(
			"LEDGER warm on: llc_mb={:.1} llc_from={from} fast_cap_mib={:.1} t_L={tl_desc} (reuses under t_L leave R as it was and credit no benefit)",
			llc as f64 / 1_048_576.0,
			bytes as f64 / 1_048_576.0
		);
	}
}

/// t_L in ticks for a fast-tier life of `life` ticks at `ratio`: 0 while `life` is 0.
#[inline]
pub fn t_l_with(life: u32, ratio: f64) -> u32 {
	if life == 0 { 0 } else { (f64::from(life) * ratio) as u32 }
}

/// t_L now, at a fast-tier life of `life`: 0 with the warm band off.
#[inline]
fn t_l(life: u32) -> u32 {
	// ldg3: from the touched bytes (`tl_bytes`), at most the fast tier's life; 0 while that is 0.
	if tl_bytes() {
		return if life == 0 { 0 } else { TL_TICKS.load(Relaxed).min(life) };
	}

	match RATIO.load(Relaxed) {
		0 => 0,
		bits => t_l_with(life, f64::from_bits(bits)),
	}
}

/// The R in a stamp.
#[inline]
pub fn r_of(stamp: u32) -> u32 {
	(stamp & R) >> R_SHIFT
}

/// The age of `stamp` now, in ticks, wrapping in 28 bits (the flag, P and R are above the tick).
#[inline]
pub fn age(now: u32, stamp: u32) -> u32 {
	now.wrapping_sub(stamp) & tmask()
}

/// A new item's stamp: the tick now; no flag, P or R.
#[inline]
pub fn new_stamp(now: u32) -> u32 {
	now & tmask()
}

/// R after a hit `gap` ticks after the previous access. In the warm band (gap < `t_l`; `t_l` is 0 with the band off)
/// R stays as it was; else one more (at most 3) when the gap is short -- under the fast tier's life `life`, or
/// `life` not measured yet (0) -- else 0.
#[inline]
pub fn next_r(r: u32, gap: u32, t_l: u32, life: u32) -> u32 {
	if gap < t_l {
		r
	} else if life == 0 || gap < life {
		(r + 1).min(3)
	} else {
		0
	}
}

/// A hit's stamp from the one it found: the flag kept by a slow hit and cleared by a fast one, P kept, R updated
/// (`next_r`), the tick now.
#[inline]
pub fn hit_stamp_with(prev: u32, now: u32, slow: bool, t_l: u32, life: u32) -> u32 {
	let r = next_r(r_of(prev), age(now, prev), t_l, life);

	// ldg5: the tag too, and the tick in 26 bits, under the cohort ledger (`kept`, `tmask`).
	(if slow { prev & FLAG } else { 0 }) | (prev & kept()) | (r << R_SHIFT) | (now & tmask())
}

/// What a hit earns its class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Credit {
	/// A slow hit, or a fast hit of an object that did not arrive by promotion.
	Nothing,
	/// A fast hit of a P object: S.
	Benefit,
	/// The same within the warm band (gap < t_L): served from the CPU cache whatever the tier, so nothing.
	Burst,
}

/// What a hit that found `prev`, `gap` ticks after the previous access, earns (t_L `t_l`, 0 off).
#[inline]
pub fn credit(prev: u32, slow: bool, gap: u32, t_l: u32) -> Credit {
	if slow || prev & P == 0 {
		Credit::Nothing
	} else if gap < t_l {
		Credit::Burst
	} else {
		Credit::Benefit
	}
}

/// The stamp of a copy landing fast (a promotion: the flag and P set) or slow (a demotion: both cleared); R and the
/// tick are kept.
#[inline]
pub fn landed(stamp: u32, fast: bool) -> u32 {
	// ldg5: under the cohort ledger, with the landing epoch's tag and the tick now (`landed_cohort`).
	if cohort() {
		return landed_cohort(stamp, fast, crate::sampled::now(), cohort_ticks());
	}

	if fast { stamp | FLAG | P } else { stamp & !(FLAG | P) }
}

/// The size class of a `len`-byte value: clamp(floor(log2(max(len, 1))) - 6, 0, 15).
#[inline]
pub fn class(len: u32) -> usize {
	((31 - len.max(1).leading_zeros()) as usize).saturating_sub(6).min(CLASSES - 1)
}

/// The fallback S of a `len`-byte hit: 250 ns + 0.14 ns a byte.
#[inline]
pub fn fallback_s_ns(len: u32) -> u64 {
	250 + u64::from(len) * 14 / 100
}

/// Each class's measured S, in ns (`UNMEASURED`: not yet).
static S_NS: [AtomicU32; CLASSES] = [const { AtomicU32::new(UNMEASURED) }; CLASSES];

/// The S a fast hit of a `len`-byte object of class `c` credits: the class's measured S, else the fallback.
#[inline]
pub fn s_ns(c: usize, len: u32) -> u64 {
	match S_NS[c].load(Relaxed) {
		UNMEASURED => fallback_s_ns(len),
		s => u64::from(s),
	}
}

/// S from a class's running timed-GET sums (`ticks` over `n` hits, per tier; `per_ns` TSC ticks a ns): the slow
/// mean less the fast one, at least 0; `None` until each tier has `MIN_SAMPLES`.
pub fn measured_s(fast_ticks: u64, fast_n: u64, slow_ticks: u64, slow_n: u64, per_ns: f64) -> Option<u32> {
	if fast_n < MIN_SAMPLES || slow_n < MIN_SAMPLES || !(per_ns > 0.0) {
		return None;
	}

	let fast = fast_ticks as f64 / fast_n as f64 / per_ns;
	let slow = slow_ticks as f64 / slow_n as f64 / per_ns;

	Some((slow - fast).clamp(0.0, f64::from(UNMEASURED - 1)) as u32)
}

/// Each class's k, in 1..=4.
static K: [AtomicU8; CLASSES] = [const { AtomicU8::new(K0) }; CLASSES];

/// Class `c`'s k now.
#[inline]
pub fn k(c: usize) -> u8 {
	K[c].load(Relaxed)
}

/// The gate's answer to a slow hit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
	Refuse,
	Admit,
	/// At k = 4: admitted by exploration.
	Explore,
}

/// The gate for a slow hit that left R = `r` in a class at `k`: admit iff r >= k. At k = 4 (never), the
/// `EXPLORE`-th slow hit with R = 3 since the last (`explore_n`, the thread's count for the class) explores.
#[inline]
pub fn gate(k: u8, r: u32, explore_n: &mut u32) -> Gate {
	gate_with(k, r, explore_n, EXPLORE)
}

/// ldg4: `gate` with one in `every` R = 3 slow hits exploring at k = 4 (the backoff's divisor).
#[inline]
pub fn gate_with(k: u8, r: u32, explore_n: &mut u32, every: u32) -> Gate {
	if k < K_NEVER {
		return if r >= u32::from(k) { Gate::Admit } else { Gate::Refuse };
	}

	if r < 3 {
		return Gate::Refuse;
	}

	*explore_n += 1;

	if *explore_n >= every {
		*explore_n = 0;
		Gate::Explore
	} else {
		Gate::Refuse
	}
}

/// The controller's step on a class's window of `promos` promotions: `None` (not judged) under `MIN_PROMOS`;
/// else v = (benefit - cost) / promos: v < 0, k + 1 (at most 4); else benefit > 2 x cost, k - 1 (at least 1);
/// else k.
pub fn step(k: u8, benefit_ns: u64, cost_ns: u64, promos: u64) -> Option<u8> {
	if promos < MIN_PROMOS {
		return None;
	}

	let v = (benefit_ns as f64 - cost_ns as f64) / promos as f64;

	Some(if v < 0.0 {
		(k + 1).min(K_NEVER)
	} else if benefit_ns as f64 > 2.0 * cost_ns as f64 {
		k.saturating_sub(1).max(1)
	} else {
		k
	})
}

/// A class's window: what its promotions earned and cost since it was last judged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Window {
	pub benefit_ns: u64,
	pub cost_ns: u64,
	pub promos: u64,
	pub epochs: u32,
}

impl Window {
	const ZERO: Window = Window { benefit_ns: 0, cost_ns: 0, promos: 0, epochs: 0 };
}

/// One epoch of a class's controller: adds the epoch's `d` to the window `w` and, once it holds `MIN_PROMOS`
/// promotions, judges it (`step`) and restarts it -- `Some((the k after, the window judged))`. A window under that
/// is carried into the next epoch, or dropped without `carry`.
pub fn control(k: u8, w: &mut Window, d: Window, carry: bool) -> Option<(u8, Window)> {
	w.benefit_ns += d.benefit_ns;
	w.cost_ns += d.cost_ns;
	w.promos += d.promos;
	w.epochs += 1;

	match step(k, w.benefit_ns, w.cost_ns, w.promos) {
		Some(next) => Some((next, std::mem::take(w))),
		None => {
			if !carry {
				*w = Window::ZERO;
			}

			None
		},
	}
}

// A class's counts (`TOTALS`, and each thread's `Local`).
/// S credited by fast hits of objects with P set, and those hits; with the warm band, such hits under t_L, which
/// credit nothing.
const BENEFIT_NS: usize = 0;
const P_HITS: usize = 1;
const BURST_HITS: usize = 2;
/// Slow hits the gate judged, those it admitted (explorations included), and its explorations.
const SLOW_HITS: usize = 3;
const ADMITTED: usize = 4;
const EXPLORED: usize = 5;
/// Promotions charged (a consumer's `apply_migration_with` call, landed or not), those that moved the value, their
/// time (the call's and its room's), the rooms' share of it, the promoted values' bytes.
const PROMOS: usize = 6;
const LANDED: usize = 7;
const COST_NS: usize = 8;
const ROOM_NS: usize = 9;
const PROMO_BYTES: usize = 10;
/// Timed GET hits (`get_stages`) served fast and slow: total ticks and hits.
const FAST_TICKS: usize = 11;
const FAST_N: usize = 12;
const SLOW_TICKS: usize = 13;
const SLOW_N: usize = 14;
/// ldg2: admitted by the gate, refused by the cost budget (`crate::ledger_cost`, PAPER_LEDGER_COST=budget).
const BUDGET_REFUSED: usize = 15;
/// ldg5: the cohort ledger's counts per cohort tag (0..4): S credited within the horizon, promotions and their cost;
/// and fast hits of P objects past the horizon (P cleared, nothing credited).
const BEN_C: usize = 16;
const PRO_C: usize = 20;
const COST_C: usize = 24;
const EXPIRED_HITS: usize = 28;
const FIELDS: usize = 29;

static TOTALS: [[AtomicU64; FIELDS]; CLASSES] = [const { [const { AtomicU64::new(0) }; FIELDS] }; CLASSES];

/// The epoch, advanced by the controller: a thread's first event in a new one folds its counts in.
static EPOCH: AtomicU32 = AtomicU32::new(0);

/// One thread's counts, folded into `TOTALS`.
struct Local {
	v: [[Cell<u64>; FIELDS]; CLASSES],
	/// The classes with counts to fold, as bits.
	dirty: Cell<u16>,
	/// Events since the last fold, and the epoch at it.
	n: Cell<u32>,
	epoch: Cell<u32>,
}

impl Local {
	fn flush(&self) {
		let mut dirty = self.dirty.replace(0);

		while dirty != 0 {
			let c = dirty.trailing_zeros() as usize;

			dirty &= dirty - 1;

			for (f, x) in self.v[c].iter().enumerate() {
				let x = x.replace(0);

				if x != 0 {
					TOTALS[c][f].fetch_add(x, Relaxed);
				}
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
	static LOCAL: Local = const {
		Local {
			v: [const { [const { Cell::new(0) }; FIELDS] }; CLASSES],
			dirty: Cell::new(0),
			n: Cell::new(0),
			epoch: Cell::new(0),
		}
	};

	/// The length of the value this thread's last hit found (`set_len`), and the R its stamp got (`hit_stamp`).
	static HIT_LEN: Cell<u32> = const { Cell::new(0) };
	static HIT_R: Cell<u32> = const { Cell::new(0) };
	/// ldg2: the reuse gap of this thread's last hit (`hit_stamp`), for its promotion's victim comparison.
	static HIT_GAP: Cell<u32> = const { Cell::new(0) };

	/// This thread's slow hits with R = 3 per class at k = 4 since its last exploration there.
	static EXPLORE_N: [Cell<u32>; CLASSES] = const { [const { Cell::new(0) }; CLASSES] };

	/// The promotion this consumer thread is making: its value's length (`u32::MAX`: not known) and its room's ns.
	static PROMO: Cell<(u32, u64)> = const { Cell::new((u32::MAX, 0)) };
}

/// Adds `adds` (field, amount) to this thread's counts of class `c`: one event.
#[inline]
fn note<const N: usize>(c: usize, adds: [(usize, u64); N]) {
	let _ = LOCAL.try_with(|l| {
		for (f, by) in adds {
			let x = &l.v[c][f];

			x.set(x.get() + by);
		}

		l.dirty.set(l.dirty.get() | (1 << c));

		let n = l.n.get() + 1;
		let epoch = EPOCH.load(Relaxed);

		if n >= FLUSH_EVERY || epoch != l.epoch.get() {
			l.epoch.set(epoch);
			l.flush();
		} else {
			l.n.set(n);
		}
	});
}

/// The length of the value this thread's hit found (`PaperCache::get_hashed`): its class, for the gate, the
/// benefit and the timed GET.
#[inline]
pub fn set_len(len: u32) {
	HIT_LEN.with(|l| l.set(len));

	// ldg3: the bytes this hit touched, for the warm band's t_L (`tl_bytes`).
	if tl_bytes() {
		let _ = TOUCH.try_with(|t| {
			let v = t.get() + u64::from(len) + TOUCH_OVERHEAD;

			if v >= TOUCH_FLUSH {
				TOUCHED.fetch_add(v, Relaxed);
				t.set(0);
			} else {
				t.set(v);
			}
		});
	}
}

/// ldg2: the reuse gap of this thread's last hit, in ticks (`crate::ledger_victim::note_candidate`).
#[inline]
pub fn hit_gap() -> u32 {
	HIT_GAP.with(Cell::get)
}

/// `sampled::hit_stamp` under the ledger (which counts the flag's `PromotedHit` itself): `hit_stamp_with` against
/// the fast tier's life (and t_L) now. Notes the R it leaves for this hit's gate; a FAST hit of an object with P
/// set credits its class S (`credit`: not within the warm band, a `burst_hit` there).
#[inline]
pub fn hit_stamp(prev: u32, now: u32, slow: bool) -> u32 {
	let life = crate::sampled::dram_life();
	let t_l = t_l(life);
	let new = hit_stamp_with(prev, now, slow, t_l, life);
	let gap = age(now, prev);

	// dn: a DRAM hit, for density demotion's counts (`crate::dens`).
	if !slow && crate::dens::on() {
		crate::dens::note_hit(HIT_LEN.with(Cell::get), r_of(prev), gap);
	}

	HIT_R.with(|r| r.set(r_of(new)));
	// ldg2: and its gap, for a promotion's victim comparison (`crate::ledger_victim`).
	HIT_GAP.with(|g| g.set(gap));

	match credit(prev, slow, gap, t_l) {
		Credit::Nothing => {},
		Credit::Benefit => {
			let len = HIT_LEN.with(Cell::get);
			let c = class(len);

			// ldg5: under the cohort ledger, to its promotion's cohort while under the horizon; past it, nothing, and P
			// and the tag are cleared.
			if cohort() {
				match cohort_age(now, prev, cohort_ticks()) {
					Some(a) if a < COHORT_H => {
						let s = s_ns(c, len);
						let t = ((prev & C) >> C_SHIFT) as usize;

						note(c, [(BENEFIT_NS, s), (P_HITS, 1), (BEN_C + t, s)]);
					},
					_ => {
						note(c, [(EXPIRED_HITS, 1)]);

						return new & !(P | C);
					},
				}
			} else {
				note(c, [(BENEFIT_NS, s_ns(c, len)), (P_HITS, 1)]);
			}
		},
		Credit::Burst => note(class(HIT_LEN.with(Cell::get)), [(BURST_HITS, 1)]),
	}

	new
}

/// `sampled::admits_promotion` under the ledger: this thread's slow hit -- the class and the R it left (`set_len`,
/// `hit_stamp`) -- through its class's gate (`gate`).
#[inline]
pub fn admits() -> bool {
	let c = class(HIT_LEN.with(Cell::get));
	let r = HIT_R.with(Cell::get);
	let k = K[c].load(Relaxed);
	// v5b: density-gated promotion, calibrated to the class's measured benefit (`crate::dens::admit`); a refused
	// candidate with R = 3 still explores at the ledger's rate for its class (`explore_every`), so cost and benefit
	// stay measured; with no measured benefit for the class yet (or no table), the k gate.
	let verdict = if crate::dens::promote_on() && crate::dens::ready() {
		crate::dens::admit(HIT_LEN.with(Cell::get), r)
	} else {
		crate::dens::Verdict::NoData
	};
	let mut g = match verdict {
		crate::dens::Verdict::Admit => Gate::Admit,
		crate::dens::Verdict::Refuse => EXPLORE_N.with(|n| {
			if r < 3 {
				return Gate::Refuse;
			}

			let x = n[c].get() + 1;

			if x >= explore_every(c) {
				n[c].set(0);
				Gate::Explore
			} else {
				n[c].set(x);
				Gate::Refuse
			}
		}),
		crate::dens::Verdict::NoData => EXPLORE_N.with(|n| {
			let mut x = n[c].get();
			let g = gate_with(k, r, &mut x, explore_every(c));

			n[c].set(x);
			g
		}),
	};

	// sw: in a switchback window with promotion off, no promotion goes (`crate::swb`).
	if !crate::swb::promotions_allowed() {
		g = Gate::Refuse;
	}

	// v5b: every promotion's predicted gain, for the calibration (`crate::dens::note_prediction`).
	if g != Gate::Refuse && crate::dens::promote_on() {
		crate::dens::note_prediction(HIT_LEN.with(Cell::get), r);
	}
	// ldg2: a promotion the gate admits waits while the cost budget is spent (`crate::ledger_cost`; other modes:
	// never).
	let budget_refused = g != Gate::Refuse && !crate::ledger_cost::budget_admits();

	if budget_refused {
		g = Gate::Refuse;
	}

	note(
		c,
		[
			(SLOW_HITS, 1),
			(ADMITTED, u64::from(g != Gate::Refuse)),
			(EXPLORED, u64::from(g == Gate::Explore)),
			(BUDGET_REFUSED, u64::from(budget_refused)),
		],
	);

	g != Gate::Refuse
}

/// A timed GET hit (`get_stages::finish`): its total ticks, by the tier it was served from, for its class's S.
#[inline]
pub fn get_sample(slow: bool, ticks: u64) {
	if !on() {
		return;
	}

	let c = class(HIT_LEN.with(Cell::get));

	match slow {
		true => note(c, [(SLOW_TICKS, ticks), (SLOW_N, 1)]),
		false => note(c, [(FAST_TICKS, ticks), (FAST_N, 1)]),
	}
}

/// The ledger's clock: ns since its first read (`Instant`, ~20 ns a read).
#[inline]
pub fn clock() -> u64 {
	static BASE: OnceLock<Instant> = OnceLock::new();

	BASE.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

/// A promotion's consumer starts on it (`MigrationQueue`): its length not known yet, no room time.
#[inline]
pub fn promotion_begin() {
	PROMO.with(|p| p.set((u32::MAX, 0)));
}

/// The promoted object's length, as its room's check read it (`sampled_room::make_room_for_promotion`).
#[inline]
pub fn note_promotion_len(len: u32) {
	if on() {
		PROMO.with(|p| p.set((len, p.get().1)));
	}
}

/// One demotion for a promotion's room (`f`: `sampled_room::demote_one`), its time added to the promotion's cost;
/// just `f` with the ledger off.
#[inline]
pub fn time_room(f: impl FnOnce() -> bool) -> bool {
	if !on() {
		return f();
	}

	let t = clock();
	let done = f();
	let ns = clock().saturating_sub(t);

	PROMO.with(|p| {
		let (len, room) = p.get();

		p.set((len, room + ns));
	});

	done
}

/// Promotions whose object was gone before their room's check, so of no class: their count and ns.
static UNCLASSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A promotion's `apply_migration_with` returned (`t0`: `clock()` before the call; `moved`: it moved the value):
/// the call's time and its room's go to the promoted object's class.
#[inline]
pub fn promotion_end(t0: u64, moved: bool) {
	let copy = clock().saturating_sub(t0);
	let (len, room) = PROMO.with(Cell::get);

	// ldg2: the move time comes off the cost budget (`crate::ledger_cost`, PAPER_LEDGER_COST=budget).
	crate::ledger_cost::debit(copy + room);

	if len == u32::MAX {
		UNCLASSED[0].fetch_add(1, Relaxed);
		UNCLASSED[1].fetch_add(copy + room, Relaxed);
		return;
	}

	// ldg5: under the cohort ledger, also to the cohort of the epoch it landed in.
	if cohort() {
		let t = ((crate::sampled::now() / cohort_ticks()) & 3) as usize;

		note(
			class(len),
			[
				(PROMOS, 1),
				(LANDED, u64::from(moved)),
				(COST_NS, copy + room),
				(ROOM_NS, room),
				(PROMO_BYTES, u64::from(len)),
				(PRO_C + t, 1),
				(COST_C + t, copy + room),
			],
		);

		return;
	}

	note(
		class(len),
		[(PROMOS, 1), (LANDED, u64::from(moved)), (COST_NS, copy + room), (ROOM_NS, room), (PROMO_BYTES, u64::from(len))],
	);
}

/// A class's running timed-GET sums per tier (S's), halved past `HALVE_PAST` samples.
#[derive(Clone, Copy)]
struct Run {
	fast_ticks: u64,
	fast_n: u64,
	slow_ticks: u64,
	slow_n: u64,
}

/// The controller's own state: the totals at the last epoch, each class's window and running sums.
struct State {
	last: [[u64; FIELDS]; CLASSES],
	window: [Window; CLASSES],
	run: [Run; CLASSES],
	/// ldg5: the cohort ledger's slots, one per tag: the cohort's epoch + 1 (0: none), each class's k when it began
	/// (`K_STALE`: changed while it ran), the counts (S, promotions, cost) at the slot's last judgment, and the epoch
	/// after the last one given a slot (0: none yet).
	slot_e: [u32; 4],
	slot_k: [[u8; 4]; CLASSES],
	base: [[[u64; 3]; 4]; CLASSES],
	last_reg: u32,
	/// ldg5: whether a slot's base is its next cohort's start (judged on time); a slot never used, or judged late,
	/// is not.
	clean: [bool; 4],
}

static STATE: Mutex<State> = Mutex::new(State {
	last: [[0; FIELDS]; CLASSES],
	window: [Window::ZERO; CLASSES],
	run: [Run { fast_ticks: 0, fast_n: 0, slow_ticks: 0, slow_n: 0 }; CLASSES],
	slot_e: [0; 4],
	slot_k: [[K_STALE; 4]; CLASSES],
	base: [[[0; 3]; 4]; CLASSES],
	last_reg: 0,
	clean: [false; 4],
});

/// Each class's judged windows, and changes of its k.
static JUDGED: [AtomicU32; CLASSES] = [const { AtomicU32::new(0) }; CLASSES];
static K_CHANGES: [AtomicU32; CLASSES] = [const { AtomicU32::new(0) }; CLASSES];
/// ldg2: each class's cost as its windows were charged it (`crate::ledger_cost`: the measured time x the epoch's
/// factor).
static CHARGED_NS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];

#[cfg(feature = "get_stages")]
fn tsc_per_ns() -> Option<f64> {
	crate::get_stages::tsc_per_ns()
}

#[cfg(not(feature = "get_stages"))]
fn tsc_per_ns() -> Option<f64> {
	None
}

/// The middle of class `c`'s lengths: the fallback's length for a class without a promotion.
fn mid(c: usize) -> u64 {
	if c == 0 { 64 } else { 3 << (c + 5) }
}

/// Class `c`'s byte range, as `lo..hi` (`lo..` for the last).
fn class_bytes(c: usize) -> String {
	let lo = if c == 0 { 0u64 } else { 1 << (c + 6) };

	match c + 1 < CLASSES {
		true => format!("{lo}..{}", 1u64 << (c + 7)),
		false => format!("{lo}.."),
	}
}

/// Class `c`'s S now and where it is from: `measured`, or the `fallback` at its promotions' mean length.
fn class_s(c: usize) -> (u64, &'static str) {
	match S_NS[c].load(Relaxed) {
		UNMEASURED => {
			let len = match TOTALS[c][PROMOS].load(Relaxed) {
				0 => mid(c),
				n => TOTALS[c][PROMO_BYTES].load(Relaxed) / n,
			};

			(fallback_s_ns(len.min(u64::from(u32::MAX)) as u32), "fallback")
		},
		s => (u64::from(s), "measured"),
	}
}

/// The controller, every epoch (`sampled::start_ticker`'s thread): each class's S from its running timed-GET sums,
/// then its window (`control`), printing `LEDGER k ...` when its k changes.
pub fn epoch() {
	let Some(cfg) = config() else { return };

	// dn: density demotion's table (`crate::dens`; off: nothing).
	crate::dens::epoch();

	// sw: the switchback guard's window step (`crate::swb`; off: nothing).
	crate::swb::epoch();
	let epoch = EPOCH.fetch_add(1, Relaxed) + 1;
	let per_ns = tsc_per_ns();
	// ldg2: the epoch's cost factor (`crate::ledger_cost`): full 1, busy its w, budget 0.
	let factor = crate::ledger_cost::epoch_factor(epoch);

	// ldg3: the warm band's t_L from the epoch's touched bytes (`tl_bytes`).
	if tl_bytes() {
		tl_epoch(cfg.epoch, epoch);
	}
	let mut guard = STATE.lock().unwrap_or_else(PoisonError::into_inner);
	let st = &mut *guard;

	// ldg5: the cohort ledger (`cohort`): the cohort epoch now, the slots whose cohort is `COHORT_H` old (judged this
	// epoch; late at 4 or more, when the slot already took the next cohort's counts), and each class's k before any
	// judgment.
	let cur = if cohort() { crate::sampled::now() / cohort_ticks() } else { 0 };
	let mut done = [false; 4];
	let mut late = [false; 4];
	let k_pre: [u8; CLASSES] = std::array::from_fn(|c| K[c].load(Relaxed));

	if cohort() {
		for t in 0..4 {
			let owner = st.slot_e[t];

			if owner != 0 && cur >= owner - 1 + COHORT_H {
				done[t] = true;
				late[t] = cur >= owner - 1 + 4;
			}
		}
	}

	for c in 0..CLASSES {
		let now: [u64; FIELDS] = std::array::from_fn(|f| TOTALS[c][f].load(Relaxed));
		let d: [u64; FIELDS] = std::array::from_fn(|f| now[f].wrapping_sub(st.last[c][f]));

		st.last[c] = now;

		let run = &mut st.run[c];

		run.fast_ticks += d[FAST_TICKS];
		run.fast_n += d[FAST_N];
		run.slow_ticks += d[SLOW_TICKS];
		run.slow_n += d[SLOW_N];

		if run.fast_n > HALVE_PAST {
			run.fast_ticks /= 2;
			run.fast_n /= 2;
		}

		if run.slow_n > HALVE_PAST {
			run.slow_ticks /= 2;
			run.slow_n /= 2;
		}

		if let Some(s) = per_ns.and_then(|p| measured_s(run.fast_ticks, run.fast_n, run.slow_ticks, run.slow_n, p)) {
			S_NS[c].store(s, Relaxed);
		}

		let k = K[c].load(Relaxed);
		let charged = crate::ledger_cost::charge(d[COST_NS], factor);

		CHARGED_NS[c].fetch_add(charged, Relaxed);

		// v5: the class's cost per promotion this epoch into its EWMA (`promo_cost_ns`).
		if d[PROMOS] > 0 {
			let x = d[COST_NS] as f64 / d[PROMOS] as f64;
			let old = f64::from_bits(PCOST[c].load(Relaxed));

			PCOST[c].store((if old > 0.0 { 0.5 * old + 0.5 * x } else { x }).to_bits(), Relaxed);
		}

		// ldg5: under the cohort ledger, the counts of this class's cohorts judged this epoch, begun under the k it has
		// now only; no such cohort, no judgment.
		let d = if cohort() {
			let mut w = Window::ZERO;
			let mut any = false;

			for t in 0..4 {
				if !done[t] {
					continue;
				}

				let b = [now[BEN_C + t], now[PRO_C + t], now[COST_C + t]];
				let x: [u64; 3] = std::array::from_fn(|i| b[i].wrapping_sub(st.base[c][t][i]));

				st.base[c][t] = b;

				if x.iter().all(|&v| v == 0) {
					continue;
				}

				// v5b: the class's measured benefit per promotion, from cohorts judged on time (`measured_benefit_ns`).
				if !late[t] && x[1] >= 20 {
					let m = (x[0] as f64 / x[1] as f64).max(1e-3);
					let old = f64::from_bits(MEASB[c].load(Relaxed));

					MEASB[c].store((if old > 0.0 { 0.75 * old + 0.25 * m } else { m }).to_bits(), Relaxed);
				}

				if late[t] {
					COHORTS_LATE.fetch_add(1, Relaxed);
				} else if st.slot_k[c][t] != k {
					COHORTS_STALE.fetch_add(1, Relaxed);
				} else {
					COHORTS_JUDGED.fetch_add(1, Relaxed);
					w.benefit_ns += x[0];
					w.promos += x[1];
					w.cost_ns += crate::ledger_cost::charge(x[2], factor);
					any = true;
				}
			}

			if !any {
				continue;
			}

			w
		} else {
			Window { benefit_ns: d[BENEFIT_NS], cost_ns: charged, promos: d[PROMOS], epochs: 0 }
		};
		let Some((next, w)) = control(k, &mut st.window[c], d, cfg.carry) else { continue };

		JUDGED[c].fetch_add(1, Relaxed);

		// ldg4: the exploration backoff (`backoff_next`).
		if backoff() {
			let div = EXPLORE_DIV[c].load(Relaxed);
			let new = backoff_next(k, next, div);

			if new != div {
				EXPLORE_DIV[c].store(new, Relaxed);
			}
		}

		if next != k {
			K[c].store(next, Relaxed);
			K_CHANGES[c].fetch_add(1, Relaxed);

			let (s, src) = class_s(c);

			eprintln!(
				"LEDGER k class={c} k={next} from={k} promos={} benefit_us={:.1} cost_us={:.1} v_ns={:.0} S_ns={s} S_src={src} window_epochs={} epoch={epoch} t_L_ticks={} cost_factor={factor:.3}",
				w.promos,
				w.benefit_ns as f64 / 1e3,
				w.cost_ns as f64 / 1e3,
				(w.benefit_ns as f64 - w.cost_ns as f64) / w.promos as f64,
				w.epochs,
				t_l(crate::sampled::dram_life())
			);
		}
	}

	// ldg5: free the judged slots, then give each cohort epoch since the last one registered its slot, with each class's
	// k before this epoch's judgments; the cohort now is stale for a class whose k this epoch changed, and for every
	// class when its slot was judged late (its first counts went with the late cohort).
	if cohort() {
		for t in 0..4 {
			if done[t] {
				st.slot_e[t] = 0;
				// Judged on time: its counts were taken, so the slot's base is its next cohort's start.
				st.clean[t] = !late[t];
			}
		}

		let mut e = if st.last_reg == 0 { cur } else { st.last_reg };

		while e <= cur {
			let t = (e & 3) as usize;
			// A slot not freed on time (never used, judged late, or still held) holds counts that are not this
			// cohort's: rebased, and the cohort is stale.
			let fresh = st.clean[t] && st.slot_e[t] == 0;

			if !fresh {
				if st.slot_e[t] != 0 {
					COHORTS_LATE.fetch_add(1, Relaxed);
				}

				for c in 0..CLASSES {
					st.base[c][t] = [
						TOTALS[c][BEN_C + t].load(Relaxed),
						TOTALS[c][PRO_C + t].load(Relaxed),
						TOTALS[c][COST_C + t].load(Relaxed),
					];
				}
			}

			st.slot_e[t] = e + 1;
			st.clean[t] = false;

			for c in 0..CLASSES {
				st.slot_k[c][t] = if fresh { k_pre[c] } else { K_STALE };
			}

			e += 1;
		}

		st.last_reg = cur + 1;

		let t = (cur & 3) as usize;

		for c in 0..CLASSES {
			if K[c].load(Relaxed) != k_pre[c] {
				st.slot_k[c][t] = K_STALE;
			}
		}
	}
}

/// `LEDGER_STATS ...` at shutdown, when the ledger is on: a line per class that saw any traffic, then the totals.
/// Other live threads' counts not yet folded in (under 128 events each) are missing.
pub fn dump() {
	if !on() {
		return;
	}

	let _ = LOCAL.try_with(Local::flush);

	let per_ns = tsc_per_ns();
	let mean_ns = |ticks: u64, n: u64| match (per_ns, n) {
		(Some(p), n) if n > 0 => ticks as f64 / n as f64 / p,
		_ => 0.0,
	};
	let us = |ns: u64| ns as f64 / 1e3;
	let mut sum = [0u64; FIELDS];
	let mut ks = Vec::with_capacity(CLASSES);

	for c in 0..CLASSES {
		let t: [u64; FIELDS] = std::array::from_fn(|f| TOTALS[c][f].load(Relaxed));

		ks.push(K[c].load(Relaxed).to_string());

		if t.iter().all(|&x| x == 0) {
			continue;
		}

		for f in 0..FIELDS {
			sum[f] += t[f];
		}

		let (s, src) = class_s(c);
		let per_promo = |ns: u64| ns as f64 / t[PROMOS].max(1) as f64;

		eprintln!(
			"LEDGER_STATS class={c} bytes={} k={} k_changes={} judged={} promos={} landed={} explored={} slow_hits={} admitted={} p_hits={} burst_hits={} benefit_us={:.1} cost_us={:.1} room_us={:.1} net_us={:.1} benefit_per_promo_ns={:.0} cost_per_promo_ns={:.0} S_ns={s} S_src={src} fast_hit_ns={:.0} slow_hit_ns={:.0} timed_fast={} timed_slow={} promo_mib={:.1} charged_cost_us={:.1} budget_refused={}",
			class_bytes(c),
			K[c].load(Relaxed),
			K_CHANGES[c].load(Relaxed),
			JUDGED[c].load(Relaxed),
			t[PROMOS],
			t[LANDED],
			t[EXPLORED],
			t[SLOW_HITS],
			t[ADMITTED],
			t[P_HITS],
			t[BURST_HITS],
			us(t[BENEFIT_NS]),
			us(t[COST_NS]),
			us(t[ROOM_NS]),
			(t[BENEFIT_NS] as f64 - t[COST_NS] as f64) / 1e3,
			per_promo(t[BENEFIT_NS]),
			per_promo(t[COST_NS]),
			mean_ns(t[FAST_TICKS], t[FAST_N]),
			mean_ns(t[SLOW_TICKS], t[SLOW_N]),
			t[FAST_N],
			t[SLOW_N],
			t[PROMO_BYTES] as f64 / 1_048_576.0,
			us(CHARGED_NS[c].load(Relaxed)),
			t[BUDGET_REFUSED]
		);
	}

	// ldg3: the warm band's bytes-based t_L over the run.
	if tl_bytes() {
		let n = TL_N.load(Relaxed);

		eprintln!(
			"LEDGER_WARM_TL mode=bytes mean_t_L_us={:.0} epochs={n} touched_gib={:.1} overhead_b={TOUCH_OVERHEAD}",
			if n == 0 { 0.0 } else { TL_SUM_US.load(Relaxed) as f64 / n as f64 },
			TOUCHED.load(Relaxed) as f64 / 1_073_741_824.0
		);
	}

	// dn: density demotion's counts (`crate::dens`; off: nothing).
	crate::dens::dump();

	// sw: the switchback guard's counts (`crate::swb`; off: nothing).
	crate::swb::dump();

	// ldg5: the cohort ledger's counts.
	if cohort() {
		let expired: u64 = (0..CLASSES).map(|c| TOTALS[c][EXPIRED_HITS].load(Relaxed)).sum();

		eprintln!(
			"LEDGER_COHORT on=1 horizon={COHORT_H} epoch_ticks={} judged={} stale={} late={} expired_hits={expired}",
			cohort_ticks(),
			COHORTS_JUDGED.load(Relaxed),
			COHORTS_STALE.load(Relaxed),
			COHORTS_LATE.load(Relaxed)
		);
	}

	// ldg4: the own-bytes room's counts and the backoff's divisors.
	if room_own() {
		let calls = ROOM_CALLS.load(Relaxed);
		let demoted = ROOM_DEMOTED.load(Relaxed);

		eprintln!(
			"LEDGER_ROOM mode=own calls={calls} demoted={demoted} per_call={:.2} covered={} freed_mib={:.1} wanted_mib={:.1}",
			if calls == 0 { 0.0 } else { demoted as f64 / calls as f64 },
			ROOM_COVERED.load(Relaxed),
			ROOM_FREED.load(Relaxed) as f64 / 1_048_576.0,
			ROOM_WANTED.load(Relaxed) as f64 / 1_048_576.0
		);
	}

	if backoff() {
		let divs: Vec<String> = EXPLORE_DIV.iter().map(|d| d.load(Relaxed).to_string()).collect();

		eprintln!("LEDGER_EXPLORE backoff=1 max={EXPLORE_MAX} div={}", divs.join(","));
	}

	let life = crate::sampled::dram_life();

	eprintln!(
		"LEDGER_STATS total promos={} landed={} explored={} slow_hits={} admitted={} p_hits={} burst_hits={} benefit_us={:.1} cost_us={:.1} room_us={:.1} net_us={:.1} unclassed_promos={} unclassed_cost_us={:.1} epochs={} judged={} k_changes={} k={} warm={} t_L_ticks={} t_L_ratio={:.6} fast_cap_mib={:.1} dram_life_ticks={life} charged_cost_us={:.1} budget_refused={}{}{}",
		sum[PROMOS],
		sum[LANDED],
		sum[EXPLORED],
		sum[SLOW_HITS],
		sum[ADMITTED],
		sum[P_HITS],
		sum[BURST_HITS],
		us(sum[BENEFIT_NS]),
		us(sum[COST_NS]),
		us(sum[ROOM_NS]),
		(sum[BENEFIT_NS] as f64 - sum[COST_NS] as f64) / 1e3,
		UNCLASSED[0].load(Relaxed),
		us(UNCLASSED[1].load(Relaxed)),
		EPOCH.load(Relaxed),
		JUDGED.iter().map(|j| u64::from(j.load(Relaxed))).sum::<u64>(),
		K_CHANGES.iter().map(|j| u64::from(j.load(Relaxed))).sum::<u64>(),
		ks.join(","),
		u8::from(warm()),
		t_l(life),
		f64::from_bits(RATIO.load(Relaxed)),
		FAST_CAP.load(Relaxed) as f64 / 1_048_576.0,
		us(CHARGED_NS.iter().map(|x| x.load(Relaxed)).sum::<u64>()),
		sum[BUDGET_REFUSED],
		crate::ledger_cost::stats(),
		crate::ledger_victim::stats()
	);
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn ldg_stamp_packs_the_flag_p_r_and_a_28_bit_tick() {
		assert_eq!(FLAG, crate::sampled::flag_bit(), "the flag is sampled's LRU flag");
		assert_eq!(FLAG | P | R | TIME, u32::MAX, "four fields, every bit");
		assert_eq!(FLAG & P | P & R | R & TIME | FLAG & TIME, 0, "and no bit twice");

		let s = FLAG | P | (2 << R_SHIFT) | 1234;

		assert_eq!(r_of(s), 2);
		assert_eq!(s & TIME, 1234);
		assert_eq!(age(1300, s), 66, "the flag, P and R are not time");
		assert_eq!(age(1300, 1234), 66);
		// The tick wraps in 28 bits: a stamp at TIME - 2 is 8 ticks old at 5 past the wrap, whatever it carries.
		assert_eq!(age(TIME + 6, TIME - 2), 8);
		assert_eq!(age(5, (TIME - 2) | FLAG | P | R), 8);
		assert_eq!(age(u32::MAX, TIME), 0, "u32::MAX is TIME in the low 28 bits");
		assert_eq!(new_stamp(TIME + 10), 9, "a new stamp is the tick alone, in 28 bits");
		assert_eq!(new_stamp(u32::MAX) & !TIME, 0);

		// A promotion sets the flag and P, a demotion clears both; R and the tick stay.
		let r2 = (2 << R_SHIFT) | 100;

		assert_eq!(landed(r2, true), FLAG | P | r2);
		assert_eq!(landed(FLAG | P | r2, false), r2);
		assert_eq!(landed(r2, false), r2);
		assert_eq!(age(150, landed(r2, true)), 50);
	}

	#[test]
	fn ldg_size_classes_are_log2_less_6_clamped() {
		for (len, c) in [
			(0u32, 0usize),
			(1, 0),
			(127, 0),
			(128, 1),
			(255, 1),
			(256, 2),
			(1023, 3),
			(1024, 4),
			(16_384, 8),
			((1 << 20) - 1, 13),
			(1 << 20, 14),
			((2 << 20) - 1, 14),
			(2 << 20, 15),
			(4 << 20, 15),
			(u32::MAX, 15),
		] {
			assert_eq!(class(len), c, "len {len}");
		}

		assert_eq!(class_bytes(0), "0..128");
		assert_eq!(class_bytes(1), "128..256");
		assert_eq!(class_bytes(15), "2097152..");
		assert_eq!(class(mid(7) as u32), 7, "a class's middle is in it");
	}

	#[test]
	fn ldg_r_counts_short_reuses_and_a_long_gap_resets_it() {
		// No warm band (t_L = 0): the ledger's base rule.
		assert_eq!(next_r(0, 5, 0, 0), 1, "no fast-tier life yet: every gap is short");
		assert_eq!(next_r(3, 1 << 27, 0, 0), 3, "R stops at 3");
		assert_eq!(next_r(1, 49, 0, 50), 2);
		assert_eq!(next_r(2, 50, 0, 50), 0, "a gap of the whole life is not short");
		assert_eq!(next_r(3, 1000, 0, 50), 0);
		assert_eq!(next_r(1, 0, 0, 50), 2, "a gap of 0 is short");

		let prev = FLAG | P | (1 << R_SHIFT) | 100;

		// A fast hit clears the flag and keeps P; a slow one keeps both.
		assert_eq!(hit_stamp_with(prev, 110, false, 0, 50), P | (2 << R_SHIFT) | 110);
		assert_eq!(hit_stamp_with(prev, 110, true, 0, 50), FLAG | P | (2 << R_SHIFT) | 110);
		assert_eq!(hit_stamp_with(prev, 200, true, 0, 50), FLAG | P | 200, "a long gap resets R");
		assert_eq!(hit_stamp_with(3 << R_SHIFT, 7, false, 0, 50), (3 << R_SHIFT) | 7, "R stays at 3");
		// Across the 28-bit wrap: a gap of 4 ticks.
		assert_eq!(hit_stamp_with((1 << R_SHIFT) | (TIME - 1), TIME + 3, true, 0, 50), (2 << R_SHIFT) | 2);
	}

	#[test]
	fn ldg_warm_band_leaves_r_counts_the_dram_band_and_resets_past_the_life() {
		// t_L = 10, life = 100: under 10 R stays; 10..100 counts; 100 and past resets.
		for r in 0..=3 {
			assert_eq!(next_r(r, 0, 10, 100), r, "a gap of 0 is in the warm band");
			assert_eq!(next_r(r, 9, 10, 100), r, "R neither counts nor resets under t_L");
			assert_eq!(next_r(r, 10, 10, 100), (r + 1).min(3), "t_L itself counts");
			assert_eq!(next_r(r, 99, 10, 100), (r + 1).min(3));
			assert_eq!(next_r(r, 100, 10, 100), 0);
			assert_eq!(next_r(r, 5000, 10, 100), 0);
		}

		// The stamp: in the band the tick moves and R does not.
		assert_eq!(hit_stamp_with((2 << R_SHIFT) | 100, 105, true, 10, 100), (2 << R_SHIFT) | 105);
		assert_eq!(hit_stamp_with((2 << R_SHIFT) | 100, 150, true, 10, 100), (3 << R_SHIFT) | 150);
		// t_L: life x ratio, 0 while the life is 0 (so every gap then counts, as without the band).
		assert_eq!(t_l_with(1000, 0.01), 10);
		assert_eq!(t_l_with(0, 0.5), 0);
		assert_eq!(t_l_with(1000, 0.0), 0);
		assert_eq!(next_r(1, 0, t_l_with(0, 0.5), 0), 2);
		// Off (the test environment): no ratio, t_L 0 whatever the life.
		assert!(!warm());
		assert_eq!(t_l(5000), 0);
		// The LLC as sysfs writes it (this host's L3: 30720K).
		assert_eq!(parse_size("30720K\n"), Some(30720 << 10));
		assert_eq!(parse_size("32M"), Some(32 << 20));
		assert_eq!(parse_size("1G"), Some(1 << 30));
		assert_eq!(parse_size("1048576"), Some(1 << 20));
		assert_eq!(parse_size(""), None);
		assert_eq!(parse_size("K"), None);
		assert_eq!(parse_size("lots"), None);
	}

	#[test]
	fn ldg_benefit_is_credited_to_fast_p_hits_past_the_warm_band() {
		let p = P | (1 << R_SHIFT) | 100;

		assert_eq!(credit(p, false, 50, 0), Credit::Benefit, "no band: every fast P hit");
		assert_eq!(credit(p, false, 0, 0), Credit::Benefit);
		assert_eq!(credit(p, false, 10, 10), Credit::Benefit, "a gap of t_L is past the band");
		assert_eq!(credit(p, false, 9, 10), Credit::Burst, "under t_L: from the CPU cache, nothing earned");
		assert_eq!(credit(p | FLAG, false, 9, 10), Credit::Burst);
		assert_eq!(credit(p, true, 50, 10), Credit::Nothing, "a slow hit earns nothing");
		assert_eq!(credit(p & !P, false, 50, 10), Credit::Nothing, "nor a fast object that was not promoted");
		assert_eq!(credit(landed(100, true), false, 50, 10), Credit::Benefit, "a promotion's copy has P");
		assert_eq!(credit(landed(landed(100, true), false), false, 50, 10), Credit::Nothing, "a demotion clears it");
	}

	#[test]
	fn ldg_gate_admits_r_at_least_k_and_explores_at_4() {
		let mut n = 0;

		for (k, r, want) in [
			(1u8, 0u32, Gate::Refuse),
			(1, 1, Gate::Admit),
			(2, 1, Gate::Refuse),
			(2, 2, Gate::Admit),
			(2, 3, Gate::Admit),
			(3, 2, Gate::Refuse),
			(3, 3, Gate::Admit),
		] {
			assert_eq!(gate(k, r, &mut n), want, "k {k} r {r}");
		}

		assert_eq!(n, 0, "under k = 4 nothing counts toward exploration");

		// k = 4: never by R ...
		for r in 0..3 {
			for _ in 0..200 {
				assert_eq!(gate(K_NEVER, r, &mut n), Gate::Refuse);
			}
		}

		assert_eq!(n, 0, "only R = 3 counts toward exploration");

		// ... but one in 64 slow hits with R = 3.
		let mut explored = 0;

		for i in 1..=640 {
			match gate(K_NEVER, 3, &mut n) {
				Gate::Explore => {
					explored += 1;
					assert_eq!(i % 64, 0, "the 64th, the 128th, ...");
				},
				g => assert_eq!(g, Gate::Refuse),
			}
		}

		assert_eq!(explored, 10);
	}

	#[test]
	fn ldg_controller_raises_k_on_a_loss_and_lowers_it_past_twice_the_cost() {
		assert_eq!(step(2, 0, 1_000_000, MIN_PROMOS - 1), None, "under 200 promotions: not judged");
		assert_eq!(step(2, 100, 200, 200), Some(3), "v < 0: k + 1");
		assert_eq!(step(4, 100, 200, 500), Some(4), "at most 4");
		assert_eq!(step(2, 401, 200, 200), Some(1), "benefit > 2 x cost: k - 1");
		assert_eq!(step(1, 401, 200, 200), Some(1), "at least 1");
		assert_eq!(step(4, 1000, 0, 200), Some(3), "a k = 4 class comes back on its explorations");
		assert_eq!(step(2, 400, 200, 200), Some(2), "exactly 2 x cost: kept");
		assert_eq!(step(2, 200, 200, 200), Some(2), "v = 0: kept");
		assert_eq!(step(3, 300, 200, 200), Some(3), "between: kept");
	}

	#[test]
	fn ldg_a_window_under_200_promotions_carries_or_drops() {
		let epoch = Window { benefit_ns: 1000, cost_ns: 100, promos: 150, epochs: 0 };
		let mut w = Window::default();

		assert_eq!(control(2, &mut w, epoch, true), None);
		assert_eq!(w, Window { benefit_ns: 1000, cost_ns: 100, promos: 150, epochs: 1 });
		assert_eq!(control(2, &mut w, epoch, true), Some((1, Window { benefit_ns: 2000, cost_ns: 200, promos: 300, epochs: 2 })));
		assert_eq!(w, Window::default(), "a judged window restarts");

		assert_eq!(control(2, &mut w, epoch, false), None);
		assert_eq!(w, Window::default(), "without carry a short window is dropped");
		assert_eq!(control(2, &mut w, epoch, false), None);
		assert_eq!(
			control(2, &mut w, Window { promos: 200, ..epoch }, false),
			Some((1, Window { benefit_ns: 1000, cost_ns: 100, promos: 200, epochs: 1 }))
		);
	}

	#[test]
	fn ldg_s_is_measured_from_1000_hits_a_tier_else_the_fallback() {
		assert_eq!(fallback_s_ns(0), 250);
		assert_eq!(fallback_s_ns(1000), 390);
		assert_eq!(fallback_s_ns(16_384), 250 + 2293);
		// 2 ticks a ns: fast 600 ns, slow 1,000 ns -> 400.
		assert_eq!(measured_s(1000 * 1200, 1000, 1000 * 2000, 1000, 2.0), Some(400));
		assert_eq!(measured_s(999 * 1200, 999, 1000 * 2000, 1000, 2.0), None, "the fast tier is short of 1,000");
		assert_eq!(measured_s(1000 * 1200, 1000, 999 * 2000, 999, 2.0), None, "so is the slow one");
		assert_eq!(measured_s(1000 * 2000, 1000, 1000 * 1200, 1000, 2.0), Some(0), "never below 0");
		assert_eq!(measured_s(1000, 1000, 1000, 1000, 0.0), None, "no clock rate yet");
		// A class not measured credits the fallback at the hit's length.
		assert_eq!(s_ns(14, 1 << 20), fallback_s_ns(1 << 20));
	}

	#[test]
	fn ldg_counts_reach_the_totals_every_128_events_or_at_a_new_epoch() {
		// Classes 12 and 13: no other test counts there.
		let before = TOTALS[13][BENEFIT_NS].load(Relaxed);

		note(13, [(BENEFIT_NS, 7), (P_HITS, 1)]);
		LOCAL.with(Local::flush);
		assert_eq!(TOTALS[13][BENEFIT_NS].load(Relaxed), before + 7);

		let before = TOTALS[12][P_HITS].load(Relaxed);

		note(12, [(P_HITS, 1)]);
		assert_eq!(TOTALS[12][P_HITS].load(Relaxed), before, "held by the thread");
		EPOCH.fetch_add(1, Relaxed);
		note(12, [(P_HITS, 1)]);
		assert_eq!(TOTALS[12][P_HITS].load(Relaxed), before + 2, "folded at its first event of a new epoch");

		let before = TOTALS[12][SLOW_N].load(Relaxed);

		for _ in 0..FLUSH_EVERY {
			note(12, [(SLOW_N, 1)]);
		}

		assert_eq!(TOTALS[12][SLOW_N].load(Relaxed), before + u64::from(FLUSH_EVERY), "folded at the 128th");
	}

	#[test]
	fn ldg_is_off_without_its_env_and_leaves_sampled_stamps_alone() {
		// The test environment sets no PAPER_LEDGER (nor PAPER_SAMPLED).
		assert!(!on());
		assert!(!warm());
		assert!(config().is_none());
		assert_eq!(epoch_period(), None);
		assert!(time_room(|| true));
		assert!(!time_room(|| false));
		note_fast_capacity(1 << 30);
		assert_eq!(RATIO.load(Relaxed), 0, "no warm band: no ratio");
		// Off: sampled's LRU stamps are as before -- a 31-bit tick under the flag, no P.
		assert_eq!(crate::sampled::age(10, 3), 7);
		assert_eq!(crate::sampled::age(10, 3 | P), 7 + (1 << 30), "bit 30 is time with the ledger off");
		assert_eq!(crate::sampled::new_stamp() & FLAG, 0);
		assert_eq!(crate::sampled::landed_stamp(5 | (1 << R_SHIFT), true), FLAG | 5 | (1 << R_SHIFT), "no P off");
	}
}

#[cfg(test)]
mod ldg3_tests {
	use std::time::Duration;

	#[test]
	fn ldg3_tl_from_touched_bytes() {
		let llc = 30u64 << 20;
		let ms = Duration::from_millis(1);
		// c49: ~42 GB/s of copies through 30 MiB: about 0.75 ms, one tick.
		let c49 = super::tl_secs_from(llc, 42_000_000_000, Duration::from_secs(1));
		assert!((c49 - 0.000749).abs() < 0.00001, "{c49}");
		assert_eq!(super::tl_ticks_of(c49, ms), 1);
		// c19-like: ~0.28 GB/s: about 112 ms.
		assert_eq!(super::tl_ticks_of(super::tl_secs_from(llc, 280_000_000, Duration::from_secs(1)), ms), 112);
		// A half-second epoch with half the bytes: the same rate, the same t_L.
		assert_eq!(super::tl_ticks_of(super::tl_secs_from(llc, 140_000_000, Duration::from_millis(500)), ms), 112);
		// Nothing touched, or a zero tick: 0.
		assert_eq!(super::tl_secs_from(llc, 0, Duration::from_secs(1)), 0.0);
		assert_eq!(super::tl_ticks_of(0.5, Duration::ZERO), 0);
		// Under half a tick rounds to 0 (no band).
		assert_eq!(super::tl_ticks_of(0.0004, ms), 0);
	}

	#[test]
	fn ldg3_tl_bytes_off_without_the_env() {
		// No PAPER_LEDGER / PAPER_LEDGER_WARM / PAPER_LEDGER_WARM_TL in the test environment.
		assert!(!super::tl_bytes());
	}
}

#[cfg(test)]
mod ldg4_tests {
	use super::{EXPLORE, EXPLORE_MAX, Gate, backoff_next, gate_with, room_done};

	#[test]
	fn ldg4_backoff_doubles_while_off_and_resets_when_on() {
		// Off and judged off again: doubles, at most EXPLORE_MAX.
		assert_eq!(backoff_next(4, 4, EXPLORE), 2 * EXPLORE);
		assert_eq!(backoff_next(4, 4, 4096), 8192);
		assert_eq!(backoff_next(4, 4, EXPLORE_MAX), EXPLORE_MAX);
		assert_eq!(backoff_next(4, 4, 6000), EXPLORE_MAX);
		// Turning on, or judged while on: back to EXPLORE.
		assert_eq!(backoff_next(4, 3, 1024), EXPLORE);
		assert_eq!(backoff_next(2, 1, 256), EXPLORE);
		// Just turned off: as it was.
		assert_eq!(backoff_next(3, 4, EXPLORE), EXPLORE);
		// From 1/64 to 1/8192 in seven judgments.
		let mut d = EXPLORE;

		for _ in 0..7 {
			d = backoff_next(4, 4, d);
		}

		assert_eq!(d, EXPLORE_MAX);
	}

	#[test]
	fn ldg4_gate_with_explores_one_in_every() {
		let mut n = 0;
		let explored = (0..1280).filter(|_| gate_with(4, 3, &mut n, 128) == Gate::Explore).count();

		assert_eq!(explored, 10);

		// R under 3 never explores; under k = 4 the gate is r >= k, whatever the divisor.
		let mut n = 0;

		assert!((0..1000).all(|_| gate_with(4, 2, &mut n, 1) == Gate::Refuse));
		assert_eq!(gate_with(2, 2, &mut n, EXPLORE_MAX), Gate::Admit);
		assert_eq!(gate_with(3, 2, &mut n, EXPLORE_MAX), Gate::Refuse);
	}

	#[test]
	fn ldg4_room_done_by_target_or_own_bytes() {
		// Within the target: done, either rule.
		assert!(room_done(900, 100, 1000, false, 0));
		assert!(room_done(900, 100, 1000, true, 0));
		// Over it: the target rule goes on; the own rule stops once the victims cover the value.
		assert!(!room_done(2000, 100, 1000, false, 500));
		assert!(room_done(2000, 100, 1000, true, 100));
		assert!(!room_done(2000, 100, 1000, true, 99));
	}

	#[test]
	fn ldg4_off_without_the_env() {
		// No PAPER_LEDGER / PAPER_LEDGER_ROOM / PAPER_LEDGER_EXPLORE_BACKOFF in the test environment.
		assert!(!super::room_own());
		assert!(!super::backoff());
	}
}

#[cfg(test)]
mod ldg5_tests {
	use super::{C, C_SHIFT, COHORT_H, FLAG, P, R, R_SHIFT, TIME26, cohort_age, landed_cohort};

	const E: u32 = 1000;

	fn landed_at(now: u32) -> u32 {
		landed_cohort(2 << R_SHIFT, true, now, E)
	}

	/// What a hit's stamp keeps under the cohort ledger: P and the tag, R (as it was here), the tick now.
	fn hit(prev: u32, now: u32) -> u32 {
		(prev & (P | C | R)) | (now & TIME26)
	}

	#[test]
	fn ldg5_fields_cover_the_word_once() {
		assert_eq!(FLAG | P | R | C | TIME26, u32::MAX);
		assert_eq!(FLAG & P | P & R | R & C | C & TIME26 | FLAG & TIME26, 0);
	}

	#[test]
	fn ldg5_landing_stamps_tag_and_tick_and_keeps_r() {
		let s = landed_at(5_000);

		assert_eq!(s & (FLAG | P), FLAG | P);
		assert_eq!((s & C) >> C_SHIFT, 5 & 3);
		assert_eq!(s & TIME26, 5_000);
		assert_eq!(s & R, 2 << R_SHIFT);

		// A demotion clears the flag, P and the tag; R and the tick stay.
		let d = landed_cohort(s, false, 9_999, E);

		assert_eq!(d & (FLAG | P | C), 0);
		assert_eq!(d & R, 2 << R_SHIFT);
		assert_eq!(d & TIME26, 5_000);
	}

	#[test]
	fn ldg5_cohort_age_within_and_at_the_horizon() {
		let s = landed_at(5_000);

		assert_eq!(cohort_age(5_400, s, E), Some(0));

		let s1 = hit(s, 5_400);

		assert_eq!(cohort_age(6_100, s1, E), Some(1));

		let s2 = hit(s1, 6_100);

		assert_eq!(cohort_age(7_900, s2, E), Some(2));

		let s3 = hit(s2, 7_900);

		// Epoch 8: three old, the horizon (credits nothing).
		assert_eq!(cohort_age(8_050, s3, E), Some(COHORT_H));
	}

	#[test]
	fn ldg5_cohort_age_does_not_alias_four_epochs_on() {
		let s = landed_at(5_000);

		// No hit for four epochs: the tag matches epoch 9 mod 4, the gap says four.
		assert_eq!(cohort_age(9_500, s, E), Some(4));
		// A hit in epoch 6, then none until epoch 10: five, not one.
		assert_eq!(cohort_age(10_200, hit(s, 6_500), E), Some(5));
		// Eight epochs: eight, not zero.
		assert_eq!(cohort_age(13_001, s, E), Some(8));
		// A tag no age fits (an earlier hit past the horizon that kept P: none should): None.
		assert_eq!(cohort_age(8_100, (P | 7_500) & !C, E), None);
	}

	#[test]
	fn ldg5_off_without_the_env() {
		assert!(!super::cohort());
	}
}
