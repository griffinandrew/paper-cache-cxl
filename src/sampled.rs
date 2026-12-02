/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, sl): SAMPLED LRU, after Redis's approximated LRU and CacheLib's inline eviction.
//! Off unless `PAPER_SAMPLED=1`.
//!
//! No policy list and no per-access events. Every item carries a 32-bit ACCESS STAMP in the high half of its
//! `fused_thin` count word (`value_thin`): the coarse clock below, written by the item's insert and by every hit
//! (one compare-exchange, skipped when the stamp already holds the current tick), and carried by a migration.
//! Victims are picked by SAMPLING: `n` consecutive rows from a random bucket of a random shard's FAST table (to
//! demote) or SLOW table (to evict) -- `TieredObjectMap::sample_oldest` -- and the oldest stamp goes.
//!
//! The work runs in the threads that cause it, as in CacheLib's `allocate()`: a SET, before it allocates, evicts
//! while it would put the cache over `high x max_size` and -- for a value built fast -- demotes while it would put
//! the fast tier's value bytes over `fast_frac x eff`, at most `max_per_set` victims per SET (the next SET carries
//! on). A hit served from the slow tier queues its promotion on this mode's own migration queue (LRU: every slow hit
//! promotes). The policy worker receives no events: run with `PAPER_EVICT_NO_FALLBACK=1` so its passes, finding
//! an empty stack, evict nothing.
//!
//! Knobs: `PAPER_SAMPLED_N` (rows per sample, 8), `PAPER_SAMPLED_TICK_US` (the clock's tick, 1000),
//! `PAPER_SAMPLED_MAX_PER_SET` (8), `PAPER_SAMPLED_FAST_FRAC` (the fast tier's value target as a share of eff, the
//! LRU stack's resting level: `FAST_TIER_DRAIN_TARGET` or 0.85), `PAPER_SAMPLED_HIGH` (evict above this share of
//! max_size, the worker's 0.98 trigger), `PAPER_SAMPLED_PROMOTERS` (the promotion queue's threads, 2),
//! `PAPER_SAMPLED_POOL` (po: the candidate pool's size, 0 = off, at most 256), `PAPER_SAMPLED_POLICY` (sq: `lfu`
//! makes the stamps Redis-style LFU counters, see `LFU_INIT`), `PAPER_SAMPLED_LFU_LOG_FACTOR` (10),
//! `PAPER_SAMPLED_LFU_DECAY_MS` (one counter decrement per this many ms without an access, 1000).
//!
//! sq: under LFU a victim is the sample's (or pool's) lowest decayed counter, the oldest of equals; a slow hit
//! promotes, carrying its counter.
//!
//! pg: `PAPER_SAMPLED_PROMOTE` (`every`, the default; `second`; `gap`) and `PAPER_SAMPLED_GAP_SCALE` (1): which slow
//! hits promote (`Promote`, `admits_promotion`).
//!
//! mr: `PAPER_SAMPLED_PROMOTER_ROOM`, `PAPER_SAMPLED_BG_FAST_LOW`, `PAPER_SAMPLED_BG_TOTAL_LOW`,
//! `PAPER_SAMPLED_BG_SLEEP_US`, `PAPER_SAMPLED_BG_THREADS`: room made off the set path (`crate::sampled_room`).
//!
//! nd: `PAPER_SAMPLED_LFU_DECAY_MS=0`: LFU counters never decay (with `PAPER_SAMPLED_LFU_LOG_FACTOR=0`, every hit
//! counts: exact LFU's order up to 255 hits, ties oldest first at 1 s).
//!
//! po: THE POOL, after Redis's eviction pool. Each thread keeps two pools (fast and slow) of the oldest-stamped
//! candidates its samples have seen. A victim's sample offers every row it read to the pool, which keeps the
//! `pool` oldest; the pool's oldest then goes -- once a fresh read of its stamp agrees: a candidate gone or now in
//! the other tier is dropped, one touched since goes back in with its new stamp, and the next oldest is tried.
//!
//! ldg: `PAPER_LEDGER=1` (`crate::ledger`): under static promotions and LRU, the stamp carries P and R under a
//! 28-bit tick, and a per-size-class gate learned from a ledger of promotions' benefit and cost replaces the rule.

use std::{
	cell::{Cell, RefCell},
	collections::VecDeque,
	sync::{
		OnceLock,
		atomic::{AtomicI64, AtomicU16, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed},
	},
	time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug)]
pub struct Config {
	pub n: usize,
	/// sw8: rows per DEMOTION sample (`PAPER_SAMPLED_DEMOTE_N`; default `n`): room demotions, background demotions,
	/// the set path's demotions and the ledger's victim comparison. Evictions keep `n`.
	pub demote_n: usize,
	pub tick: Duration,
	pub max_per_set: usize,
	pub fast_frac: f64,
	pub high: f64,
	pub promoters: usize,
	/// po: the candidate pool's size per thread and tier; 0 = no pool (each victim is its own sample's oldest).
	pub pool: usize,
	/// sq: the stamps are LFU counters (`PAPER_SAMPLED_POLICY=lfu`).
	pub lfu: bool,
	/// sq: Redis's `lfu-log-factor` (`PAPER_SAMPLED_LFU_LOG_FACTOR`, 10).
	pub lfu_log_factor: f64,
	/// sq: one decay period in ticks (`PAPER_SAMPLED_LFU_DECAY_MS`, 1000 ms).
	pub lfu_decay_ticks: u32,
	/// nd: whether counters decay (`PAPER_SAMPLED_LFU_DECAY_MS=0`: never, as exact LFU; the periods then only
	/// order equal counters, oldest first, at 1 s).
	pub lfu_decay: bool,
	/// pg: when a slow hit promotes (`PAPER_SAMPLED_PROMOTE`: every, second, gap).
	pub promote: Promote,
	/// pg: `gap`'s window, as a multiple of `dram_life` (`PAPER_SAMPLED_GAP_SCALE`, 1).
	pub gap_scale: f64,
	/// mr: a promotion's consumer makes the fast tier's room before its copy (`PAPER_SAMPLED_PROMOTER_ROOM=1`).
	pub promoter_room: bool,
	/// mr: the background thread's marks (`PAPER_SAMPLED_BG_FAST_LOW`, share of eff; `PAPER_SAMPLED_BG_TOTAL_LOW`,
	/// share of max_size; 0 = off), its sleep when idle (`PAPER_SAMPLED_BG_SLEEP_US`, 50), its threads
	/// (`PAPER_SAMPLED_BG_THREADS`, 1).
	pub bg_fast_low: f64,
	pub bg_total_low: f64,
	pub bg_sleep_us: u64,
	pub bg_threads: usize,
	/// st: static placement (`PAPER_SAMPLED_STATIC=1`): no promotion, no demotion, evictions from both tables.
	pub fixed: bool,
	/// sv: with `fixed`, slow hits promote again under `promote`; the promoter makes its own room (`PAPER_SAMPLED_STATIC_PROMOTE=1`).
	pub fixed_promote: bool,
	/// q3: three-queue S3-FIFO (`PAPER_SAMPLED_POLICY=s3`): small and main on the slow tier, the fast tier a hot
	/// pool fed by promotions. Small's share of max_size (`PAPER_S3_SMALL`, 0.10), the hits that move small's
	/// oldest to main (`PAPER_S3_MOVE`, 1), the counter at which a slow hit promotes a main item (`PAPER_S3_HOT`,
	/// 3), main samples per eviction before the fallback (`PAPER_S3_TRIES`, 16), the ghost's size in bits
	/// (`PAPER_S3_GHOST_BITS`; unset = the object count at the first ghost entry).
	pub s3: bool,
	pub s3_small: f64,
	pub s3_move: u32,
	pub s3_hot: u32,
	pub s3_tries: usize,
	pub s3_ghost_bits: Option<u32>,
}

fn parse<T: std::str::FromStr>(key: &str) -> Option<T> {
	std::env::var(key).ok().and_then(|v| v.trim().parse::<T>().ok())
}

fn frac(key: &str) -> Option<f64> {
	parse::<f64>(key).filter(|f| *f > 0.0 && *f <= 1.0)
}

/// The mode's settings, read once; `None` (off) unless `PAPER_SAMPLED=1`.
pub fn config() -> Option<&'static Config> {
	static C: OnceLock<Option<Config>> = OnceLock::new();

	C.get_or_init(|| {
		if !std::env::var("PAPER_SAMPLED").is_ok_and(|v| v.trim() == "1") {
			return None;
		}

		let tick_us = parse::<u64>("PAPER_SAMPLED_TICK_US").filter(|&t| t > 0).unwrap_or(1000);
		let decay_ms_set = parse::<u64>("PAPER_SAMPLED_LFU_DECAY_MS");
		let lfu_decay = decay_ms_set != Some(0);
		let decay_ms = decay_ms_set.filter(|&d| d > 0).unwrap_or(1000);
		let c = Config {
			n: parse::<usize>("PAPER_SAMPLED_N").filter(|&n| n > 0).unwrap_or(8),
			demote_n: parse::<usize>("PAPER_SAMPLED_DEMOTE_N")
				.filter(|&n| n > 0)
				.unwrap_or_else(|| parse::<usize>("PAPER_SAMPLED_N").filter(|&n| n > 0).unwrap_or(8)),
			tick: Duration::from_micros(tick_us),
			lfu: std::env::var("PAPER_SAMPLED_POLICY").is_ok_and(|v| v.trim().eq_ignore_ascii_case("lfu")),
			lfu_log_factor: parse::<f64>("PAPER_SAMPLED_LFU_LOG_FACTOR").filter(|f| *f >= 0.0).unwrap_or(10.0),
			lfu_decay_ticks: (decay_ms.saturating_mul(1000) / tick_us).clamp(1, u64::from(u32::MAX)) as u32,
			lfu_decay,
			promote: match std::env::var("PAPER_SAMPLED_PROMOTE").map(|v| v.trim().to_ascii_lowercase()).as_deref() {
				Ok("second") => Promote::Second,
				Ok("gap") => Promote::Gap,
				_ => Promote::Every,
			},
			gap_scale: parse::<f64>("PAPER_SAMPLED_GAP_SCALE").filter(|s| *s > 0.0).unwrap_or(1.0),
			promoter_room: std::env::var("PAPER_SAMPLED_PROMOTER_ROOM").is_ok_and(|v| v.trim() == "1"),
			bg_fast_low: frac("PAPER_SAMPLED_BG_FAST_LOW").unwrap_or(0.0),
			bg_total_low: frac("PAPER_SAMPLED_BG_TOTAL_LOW").unwrap_or(0.0),
			bg_sleep_us: parse::<u64>("PAPER_SAMPLED_BG_SLEEP_US").filter(|&t| t > 0).unwrap_or(50),
			bg_threads: parse::<usize>("PAPER_SAMPLED_BG_THREADS").filter(|&t| t > 0).unwrap_or(1).min(16),
			max_per_set: parse::<usize>("PAPER_SAMPLED_MAX_PER_SET").filter(|&m| m > 0).unwrap_or(8),
			fast_frac: frac("PAPER_SAMPLED_FAST_FRAC").or_else(|| frac("FAST_TIER_DRAIN_TARGET")).unwrap_or(0.85),
			high: frac("PAPER_SAMPLED_HIGH").unwrap_or(0.98),
			promoters: parse::<usize>("PAPER_SAMPLED_PROMOTERS").filter(|&p| p > 0).unwrap_or(2),
			pool: parse::<usize>("PAPER_SAMPLED_POOL").unwrap_or(0).min(256),
			fixed: std::env::var("PAPER_SAMPLED_STATIC").is_ok_and(|v| v.trim() == "1"),
			fixed_promote: std::env::var("PAPER_SAMPLED_STATIC_PROMOTE").is_ok_and(|v| v.trim() == "1"),
			s3: std::env::var("PAPER_SAMPLED_POLICY").is_ok_and(|v| v.trim().eq_ignore_ascii_case("s3")),
			s3_small: frac("PAPER_S3_SMALL").unwrap_or(0.10),
			s3_move: parse::<u32>("PAPER_S3_MOVE").unwrap_or(1).clamp(1, 3),
			s3_hot: parse::<u32>("PAPER_S3_HOT").unwrap_or(3).clamp(1, 3),
			s3_tries: parse::<usize>("PAPER_S3_TRIES").filter(|&t| t > 0).unwrap_or(16),
			s3_ghost_bits: parse::<u32>("PAPER_S3_GHOST_BITS"),
		};

		eprintln!(
			"SAMPLED on n={} tick_us={} max_per_set={} fast_frac={} high={} promoters={} pool={} policy={} lfu_log_factor={} lfu_decay_ticks={} promote={} gap_scale={} promoter_room={} bg_fast_low={} bg_total_low={} bg_threads={} lfu_decay={}",
			c.n,
			c.tick.as_micros(),
			c.max_per_set,
			c.fast_frac,
			c.high,
			c.promoters,
			c.pool,
			if c.lfu { "lfu" } else if c.s3 { "s3" } else { "lru" },
			c.lfu_log_factor,
			c.lfu_decay_ticks,
			match c.promote {
				Promote::Every => "every",
				Promote::Second => "second",
				Promote::Gap => "gap",
			},
			c.gap_scale,
			c.promoter_room,
			c.bg_fast_low,
			c.bg_total_low,
			c.bg_threads,
			c.lfu_decay
		);

		if c.fixed {
			eprintln!(
				"SAMPLED STATIC on: no promotions, no demotions; a fast set over fast_frac x eff is built slow; evictions sample both tables (pool {})",
				if c.pool > 0 { "ignored" } else { "off" }
			);
		}

		if c.fixed && c.fixed_promote {
			eprintln!(
				"SAMPLED STATIC promotions on: slow hits promote by the rule; demotions only for a promotion's room (promoter_room={})",
				c.promoter_room
			);
		}

		if c.s3 {
			eprintln!(
				"SAMPLED S3 on: three queues, small + main on the slow tier, the fast tier a hot pool fed by promotions; small={} move={} hot={} tries={} ghost_bits={}",
				c.s3_small,
				c.s3_move,
				c.s3_hot,
				c.s3_tries,
				c.s3_ghost_bits.map_or_else(|| "auto".to_string(), |b| b.to_string())
			);

			if !c.fixed || !c.fixed_promote || !c.promoter_room || c.pool > 0 {
				eprintln!("SAMPLED WARNING: s3 needs PAPER_SAMPLED_STATIC=1 PAPER_SAMPLED_STATIC_PROMOTE=1 PAPER_SAMPLED_PROMOTER_ROOM=1 and no pool");
			}
		}

		Some(c)
	})
	.as_ref()
}

/// Whether the mode is on: one load after the first call.
#[inline]
pub fn on() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();

	*ON.get_or_init(|| config().is_some())
}

/// st: static placement (`PAPER_SAMPLED_STATIC=1`): objects stay in the tier they were built in. One load after
/// the first call.
#[inline]
pub fn fixed() -> bool {
	static F: OnceLock<bool> = OnceLock::new();

	*F.get_or_init(|| config().is_some_and(|c| c.fixed))
}

/// sv: static placement that still promotes (`PAPER_SAMPLED_STATIC_PROMOTE=1`). One load after the first call.
#[inline]
pub fn fixed_promotes() -> bool {
	static F: OnceLock<bool> = OnceLock::new();

	*F.get_or_init(|| config().is_some_and(|c| c.fixed && c.fixed_promote))
}

/// The coarse clock, in ticks since the ticker started. Starts at 1 so a stamp of 0 (an item never stamped) reads
/// as old.
static TICK: AtomicU32 = AtomicU32::new(1);

#[inline]
pub fn now() -> u32 {
	TICK.load(Relaxed)
}

/// The age of `stamp` now, wrapping in 31 bits (a 1 ms tick wraps after 24 days; bit 31 is the flag below).
#[inline]
pub fn age(now: u32, stamp: u32) -> u32 {
	// ldg: under the promotion ledger the tick is the low 28 bits, under P and R (`crate::ledger`).
	if crate::ledger::on() {
		return crate::ledger::age(now, stamp);
	}

	now.wrapping_sub(stamp) & LRU_TIME
}

/// pg: the stamp's HIT-IN-CXL FLAG (`PAPER_SAMPLED_PROMOTE=second`): set by a hit served from the slow tier, cleared
/// by every migration (`moved_stamp`), so it means "hit since it landed in the slow tier". LRU's bit 31 (the tick is
/// the low 31 bits), LFU's bit 23 (the period is the low 23 bits, under the counter's byte). No time reads it.
const LRU_FLAG: u32 = 1 << 31;
const LRU_TIME: u32 = LRU_FLAG - 1;
const LFU_FLAG: u32 = 1 << 23;
const LFU_TIME: u32 = LFU_FLAG - 1;

#[inline]
pub fn flag_bit() -> u32 {
	if lfu() { LFU_FLAG } else { LRU_FLAG }
}

/// pg: when a slow-tier hit promotes (`PAPER_SAMPLED_PROMOTE`): `every` hit (LRU's rule, the default); the
/// `second` hit since the item landed in the slow tier (SLRU's probation, the flag above); or when the `gap` since
/// the item's previous access is shorter than items now last in the fast tier (`dram_life`, times
/// `PAPER_SAMPLED_GAP_SCALE`): it would have stayed fast had it been there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Promote {
	Every,
	Second,
	Gap,
}

#[inline]
pub fn promote() -> Promote {
	static P: OnceLock<Promote> = OnceLock::new();

	*P.get_or_init(|| config().map_or(Promote::Every, |c| c.promote))
}

/// pg: a hit's new stamp, from the one it found (`prev`): the time (LRU) or the decayed and maybe incremented
/// counter (LFU), and the flag -- kept, and set by a slow-tier hit under `second`.
#[inline]
pub fn hit_stamp(prev: u32, now: u32, slow: bool) -> u32 {
	let flag = flag_bit();

	// ldg: under the promotion ledger, its stamp (`crate::ledger::hit_stamp`): the flag as below (a fast hit clears
	// it, counted), P kept, R updated, the tick in 28 bits; `PAPER_SAMPLED_PROMOTE` sets no flag.
	if crate::ledger::on() {
		if !slow && prev & flag != 0 {
			count(Stat::PromotedHit, 1);
		}

		return crate::ledger::hit_stamp(prev, now, slow);
	}

	let base = if lfu() {
		lfu_hit(prev, now) & !LFU_FLAG
	} else if s3() {
		// q3: a hit only counts (`s3_bump`): no time is written.
		s3_bump(prev) & !LRU_FLAG
	} else {
		now & LRU_TIME
	};
	let set = if slow && promote() == Promote::Second { flag } else { 0 };

	// pw: a fast hit clears the flag ("promoted, not hit since"), counting the promotion as used once.
	if !slow && prev & flag != 0 {
		count(Stat::PromotedHit, 1);
	}

	base | (if slow { prev & flag } else { 0 }) | set
}

/// pg: a migrated copy's stamp: the original's, flag cleared.
#[inline]
pub fn moved_stamp(stamp: u32) -> u32 {
	stamp & !flag_bit()
}

/// pw: the stamp of a copy landing in the fast tier (`fast`, a promotion) or the slow one (a demotion): the
/// original's time, with the flag SET by a promotion ("promoted, not hit since") and CLEARED by a demotion, which
/// first counts a still-flagged victim as a wasted round trip. Counted before the swap, so a swap that loses (the
/// cache's `demote_noop`) still counts: an over-count of at most that many.
#[inline]
pub fn landed_stamp(stamp: u32, fast: bool) -> u32 {
	// epr: the read counter travels with the copy (`crate::epoch`).
	if crate::epoch::on() {
		return crate::epoch::landed(stamp);
	}

	let flag = flag_bit();

	// ldg: under the promotion ledger a promotion also sets P and a demotion clears it (`crate::ledger::landed`); R
	// and the tick are kept.
	if crate::ledger::on() {
		if !fast && stamp & flag != 0 {
			count(Stat::PromotedDemotedUnhit, 1);
		}

		return crate::ledger::landed(stamp, fast);
	}

	// q3: a copy joins its queue afresh: the hot pool (a promotion) or main (a demotion), counter 0, time now.
	if s3() {
		if fast {
			return s3_requeue(stamp, true, 0, now()) | flag;
		}

		if stamp & flag != 0 {
			count(Stat::PromotedDemotedUnhit, 1);
		}

		return s3_requeue(stamp & !flag, true, 0, now());
	}

	if fast {
		return stamp | flag;
	}

	if stamp & flag != 0 {
		count(Stat::PromotedDemotedUnhit, 1);
	}

	stamp & !flag
}

thread_local! {
	/// pg: the stamp this thread's last hit found, for its promotion's rule (`admits_promotion`).
	static PREV: Cell<u32> = const { Cell::new(0) };
}

#[inline]
pub fn set_prev(stamp: u32) {
	PREV.with(|p| p.set(stamp));
}

#[inline]
pub fn prev() -> u32 {
	PREV.with(Cell::get)
}

/// pg: ticks since `stamp`'s access (LFU: whole decay periods, in ticks).
#[inline]
pub fn since(now: u32, stamp: u32) -> u32 {
	if lfu() {
		let d = config().map_or(1, |c| c.lfu_decay_ticks.max(1));

		lfu_decayed(lfu_period(now), stamp).0.saturating_mul(d)
	} else {
		age(now, stamp)
	}
}

/// pg: `since` from a victim's `rank` (LRU: the rank is the age; LFU: its low 24 bits are the periods).
#[inline]
pub fn since_from_rank(rank: u32) -> u32 {
	if lfu() {
		let d = config().map_or(1, |c| c.lfu_decay_ticks.max(1));

		(rank & 0xFF_FFFF).saturating_mul(d)
	} else {
		rank
	}
}

/// pg: how long items last in the fast tier now: a running mean (1/64 weight) of demoted victims' `since`, in
/// ticks; 0 before the first demotion.
static DRAM_LIFE: AtomicU32 = AtomicU32::new(0);

#[inline]
pub fn note_demoted(since: u32) {
	// lct: the victim's age on the logical clock, for DRAM turnover (`crate::lct::note_demoted`; off: nothing).
	crate::lct::note_demoted(since);

	let old = DRAM_LIFE.load(Relaxed);

	DRAM_LIFE.store(if old == 0 { since.max(1) } else { (old - old / 64 + since / 64).max(1) }, Relaxed);
}

#[inline]
pub fn dram_life() -> u32 {
	DRAM_LIFE.load(Relaxed)
}

/// pg: whether this thread's slow-tier hit (its stamp before the hit: `prev`) promotes, by `promote()`.
#[inline]
pub fn admits_promotion(now: u32) -> bool {
	// ldg: the promotion ledger's per-class gate replaces the rule (`crate::ledger::admits`).
	if crate::ledger::on() {
		return crate::ledger::admits();
	}

	// lct: time-based tiering's gate (`crate::lct::admits`): the gap on the logical clock against DRAM turnover.
	if crate::lct::on() {
		return crate::lct::admits(now, prev());
	}

	// q3: a main item whose counter this hit leaves at the hot mark or more.
	if s3() {
		let after = s3_bump(prev());
		let ok = s3_is_main(after) && s3_freq(after) >= config().map_or(3, |c| c.s3_hot);

		if !ok {
			count(Stat::S3HotRefused, 1);
		}

		return ok;
	}

	match promote() {
		Promote::Every => true,
		Promote::Second => {
			let ok = prev() & flag_bit() != 0;

			if !ok {
				count(Stat::PromoteFirstHit, 1);
			}

			ok
		},
		Promote::Gap => {
			let life = dram_life();
			let scale = config().map_or(1.0, |c| c.gap_scale);
			let ok = life == 0 || f64::from(since(now, prev())) < f64::from(life) * scale;

			if !ok {
				count(Stat::PromoteGapTooLong, 1);
			}

			ok
		},
	}
}

/// sq: how good a victim `stamp` is now, larger = better. LRU: its age in ticks. LFU: 255 minus its decayed counter
/// (the high byte), then the periods since its last access (the low 24 bits: the oldest of equal counters first).
#[inline]
pub fn rank(now: u32, stamp: u32) -> u32 {
	// epr: the fewest reads first (`crate::epoch::rank`).
	if crate::epoch::on() {
		return crate::epoch::rank(stamp);
	}

	if lfu() {
		lfu_rank_at(lfu_period(now), stamp)
	} else if s3() {
		// q3: main by queue time (the oldest first); small 0, as no candidate (small is its own FIFO).
		if s3_is_main(stamp) { 1 + s3_age(now, stamp) } else { 0 }
	} else {
		age(now, stamp)
	}
}

/// sq: a new item's stamp: now (LRU), or the initial counter at the period now (LFU).
#[inline]
pub fn new_stamp() -> u32 {
	// epr: one read (the miss that set it), this epoch.
	if crate::epoch::on() {
		return crate::epoch::new_stamp();
	}

	let now = now();

	if lfu() {
		lfu_pack(LFU_INIT, lfu_period(now))
	} else if s3() {
		now & S3_TIME
	} else if crate::ledger::on() {
		// ldg: the tick in 28 bits; no flag, P or R (`crate::ledger`).
		crate::ledger::new_stamp(now)
	} else {
		now & LRU_TIME
	}
}

/// sq: SAMPLED LFU (`PAPER_SAMPLED_POLICY=lfu`), after Redis's: the stamp is an 8-bit logarithmic counter (high
/// byte) and the decay period of the item's last access (low 24 bits). A new item starts at `LFU_INIT`.
pub const LFU_INIT: u8 = 5;

/// Whether the stamps are LFU counters: one load after the first call.
#[inline]
pub fn lfu() -> bool {
	static LFU: OnceLock<bool> = OnceLock::new();

	*LFU.get_or_init(|| config().is_some_and(|c| c.lfu))
}

/// The decay period of tick `now`, in 24 bits.
#[inline]
fn lfu_period(now: u32) -> u32 {
	let d = config().map_or(1, |c| c.lfu_decay_ticks.max(1));

	(now / d) & LFU_TIME
}

#[inline]
pub fn lfu_pack(counter: u8, period: u32) -> u32 {
	(u32::from(counter) << 24) | (period & LFU_TIME)
}

/// The periods since `stamp`'s last access, and its counter less one per period, not below 0 (Redis's
/// `LFUDecrAndReturn`).
#[inline]
pub fn lfu_decayed(period_now: u32, stamp: u32) -> (u32, u8) {
	lfu_decayed_with(period_now, stamp, lfu_decays())
}

/// nd: `lfu_decayed` with the decay on or off (off: the counter as stored, the periods still counted).
#[inline]
pub fn lfu_decayed_with(period_now: u32, stamp: u32, decay: bool) -> (u32, u8) {
	let periods = period_now.wrapping_sub(stamp) & LFU_TIME;
	let counter = (stamp >> 24) as u8;

	(periods, if decay { counter.saturating_sub(periods.min(255) as u8) } else { counter })
}

/// nd: whether LFU counters decay (on unless `PAPER_SAMPLED_LFU_DECAY_MS=0`): one load after the first call.
#[inline]
pub fn lfu_decays() -> bool {
	static D: OnceLock<bool> = OnceLock::new();

	*D.get_or_init(|| config().is_none_or(|c| c.lfu_decay))
}

/// A hit's new stamp: the decay, then Redis's `LFULogIncr` (+1 with probability 1 / ((counter - 5) x factor + 1),
/// none at 255), at the period now. `r` is uniform in [0, 1).
#[inline]
pub fn lfu_hit_with(stamp: u32, period_now: u32, factor: f64, r: f64) -> u32 {
	let (_, mut counter) = lfu_decayed(period_now, stamp);

	if counter < 255 && r < 1.0 / (f64::from(counter.saturating_sub(LFU_INIT)) * factor + 1.0) {
		counter += 1;
	}

	lfu_pack(counter, period_now)
}

/// A hit's new LFU stamp now (`lfu_hit_with` with this thread's random draw).
#[inline]
pub fn lfu_hit(stamp: u32, now: u32) -> u32 {
	let factor = config().map_or(10.0, |c| c.lfu_log_factor);
	let r = (rand() >> 11) as f64 / (1u64 << 53) as f64;

	lfu_hit_with(stamp, lfu_period(now), factor, r)
}

/// The LFU rank at a period: 255 minus the decayed counter, then the periods since the last access.
#[inline]
pub fn lfu_rank_at(period_now: u32, stamp: u32) -> u32 {
	let (periods, counter) = lfu_decayed(period_now, stamp);

	(u32::from(255 - counter) << 24) | periods
}

/// Of `(key, stamp)` candidates, the oldest as `(key, age)`: the largest age, the first of equals.
pub fn oldest<K: Copy>(now: u32, candidates: &[(K, u32)]) -> Option<(K, u32)> {
	let mut best: Option<(K, u32)> = None;

	for &(k, s) in candidates {
		let a = rank(now, s);

		if best.is_none_or(|(_, b)| a > b) {
			best = Some((k, a));
		}
	}

	best
}

/// Starts the process's ticker thread, once: the clock is the ticks elapsed since it started, plus one.
pub fn start_ticker() {
	static STARTED: OnceLock<()> = OnceLock::new();

	let Some(cfg) = config().copied() else { return };

	STARTED.get_or_init(|| {
		// ldg: the promotion ledger's controller runs on this thread, every epoch (`crate::ledger::epoch`; off: never).
		let ledger_epoch = crate::ledger::epoch_period();

		std::thread::Builder::new()
			.name("sampled-tick".into())
			.spawn(move || {
				let t0 = Instant::now();
				let tick = cfg.tick.as_nanos().max(1);
				let mut ledger_next = ledger_epoch;

				loop {
					std::thread::sleep(cfg.tick);
					let next = ((t0.elapsed().as_nanos() / tick) as u32).wrapping_add(1).max(1);

					// lct: the logical clock at this tick, recorded before any item can carry it (`crate::lct::tick`).
					crate::lct::tick(next);
					TICK.store(next, Relaxed);

					if let (Some(period), Some(next)) = (ledger_epoch, ledger_next) {
						// ldg2: the cost mode's work every tick (`crate::ledger_cost::tick`: the budget's refill).
						crate::ledger_cost::tick();

						if t0.elapsed() >= next {
							crate::ledger::epoch();
							ledger_next = Some(t0.elapsed() + period);
						}
					}
				}
			})
			.expect("spawn the sampled-tick thread");
	});
}

/// What the mode did, counted per thread and folded into the totals every 4,096 counts and when the thread exits.
#[derive(Clone, Copy)]
#[repr(usize)]
pub enum Stat {
	/// SETs that found the cache over its limit.
	SetsOverMax,
	/// SETs that found the fast tier over its target.
	SetsOverFast,
	/// SETs that stopped at `max_per_set` with work left.
	SetsCapped,
	Demoted,
	/// Demotions that moved nothing (the victim was gone, already slow, or replaced meanwhile).
	DemoteNoop,
	/// Rows read for demotions.
	DemoteSamples,
	/// Demotion samples that found no fast row (four shards tried).
	DemoteEmpty,
	Evicted,
	EvictNoop,
	EvictSamples,
	EvictEmpty,
	/// Eviction samples that found no slow row and took a fast one.
	EvictFromFast,
	/// Promotions queued (completed ones are the cache's `Promotions`).
	PromoteQueued,
	/// Slow hits not queued: a migration of the key's bucket was already in flight.
	PromoteInFlight,
	/// po: pool candidates whose stamp was read again before they went.
	PoolPeeks,
	/// po: pool candidates dropped: gone, or now in the other tier.
	PoolStale,
	/// po: pool candidates touched since they were sampled, put back with their new stamp.
	PoolTouched,
	/// pg: slow hits not promoted under `second`: the first since the item landed slow.
	PromoteFirstHit,
	/// pg: slow hits not promoted under `gap`: the gap since the previous access was past the fast tier's life.
	PromoteGapTooLong,
	/// mr: promotions that found the fast tier full, and the demotions their consumers made for them.
	PromoterRoomCalls,
	PromoterDemoted,
	/// mr: the background thread's demotions and evictions.
	BgDemoted,
	BgEvicted,
	/// pw: promotions hit in the fast tier at least once, and promotions demoted again before any fast hit.
	PromotedHit,
	PromotedDemotedUnhit,
	/// st: fast sets built slow (the fast tier over its target), and evictions by the victim's tier.
	StaticSlowSets,
	StaticEvictFast,
	StaticEvictSlow,
	/// q3: small pushes; ghost hits (new items sent straight to main); small entries moved to main, evicted, or stale
	/// (gone or replaced); main samples re-queued (a hit spent), evicted, or with no main row; fallback evictions
	/// (the oldest of both tables); slow hits not promoted (small, or under the hot mark); hot-pool victims spared.
	S3SmallPushed,
	S3GhostHits,
	S3SmallToMain,
	S3SmallEvicted,
	S3SmallStale,
	S3MainReinserted,
	S3MainEvicted,
	S3MainEmpty,
	S3Fallback,
	S3HotRefused,
	S3HotSpared,
}

const STATS: usize = Stat::S3HotSpared as usize + 1;
const NAMES: [&str; STATS] = [
	"sets_over_max",
	"sets_over_fast",
	"sets_capped",
	"demoted",
	"demote_noop",
	"demote_samples",
	"demote_empty",
	"evicted",
	"evict_noop",
	"evict_samples",
	"evict_empty",
	"evict_from_fast",
	"promote_queued",
	"promote_in_flight",
	"pool_peeks",
	"pool_stale",
	"pool_touched",
	"promote_first_hit",
	"promote_gap_too_long",
	"promoter_room_calls",
	"promoter_demoted",
	"bg_demoted",
	"bg_evicted",
	"promoted_hit",
	"promoted_demoted_unhit",
	"static_slow_sets",
	"static_evict_fast",
	"static_evict_slow",
	"s3_small_pushed",
	"s3_ghost_hits",
	"s3_small_to_main",
	"s3_small_evicted",
	"s3_small_stale",
	"s3_main_reinserted",
	"s3_main_evicted",
	"s3_main_empty",
	"s3_fallback",
	"s3_hot_refused",
	"s3_hot_spared",
];

static TOTALS: [AtomicU64; STATS] = [const { AtomicU64::new(0) }; STATS];

/// One thread's counts.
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

/// The totals so far, this thread's folded in first (other live threads are short by under 4,096 counts each).
pub fn totals() -> [u64; STATS] {
	let _ = LOCAL.try_with(Local::flush);

	std::array::from_fn(|i| TOTALS[i].load(Relaxed))
}

/// `SAMPLED_STATS ...`, with the samples per victim.
pub fn dump() {
	let t = totals();
	let mut line = String::from("SAMPLED_STATS");

	for (i, name) in NAMES.iter().enumerate() {
		line.push_str(&format!(" {}={}", name, t[i]));
	}

	let per = |rows: u64, victims: u64| rows as f64 / victims.max(1) as f64;
	let demotes = t[Stat::Demoted as usize] + t[Stat::DemoteNoop as usize];
	let evicts = t[Stat::Evicted as usize] + t[Stat::EvictNoop as usize];

	line.push_str(&format!(
		" rows_per_demotion={:.2} rows_per_eviction={:.2} tick={} dram_life_ticks={}",
		per(t[Stat::DemoteSamples as usize], demotes),
		per(t[Stat::EvictSamples as usize], evicts),
		now(),
		dram_life()
	));
	if s3() {
		line.push_str(&format!(
			" s3_small_bytes={} s3_small_len={} s3_ghost_slots={}",
			s3_small_bytes(),
			S3_SMALL_LEN.load(Relaxed),
			s3_ghost_slots()
		));
	}

	eprintln!("{line}");
}

/// A per-thread xorshift for the sample's shard and bucket.
#[inline]
pub fn rand() -> u64 {
	thread_local! {
		static S: Cell<u64> = const { Cell::new(0) };
	}

	S.with(|s| {
		let mut x = s.get();

		if x == 0 {
			x = (s as *const Cell<u64> as u64 ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(0xBF58_476D_1CE4_E5B9) | 1;
		}

		x ^= x << 13;
		x ^= x >> 7;
		x ^= x << 17;
		s.set(x);
		x
	})
}

/// po: one thread's candidates for one tier, `(key, stamp)`: at most the caller's `cap`, the oldest kept.
#[derive(Default)]
pub struct Pool {
	e: Vec<(u64, u32)>,
}

impl Pool {
	pub fn len(&self) -> usize {
		self.e.len()
	}

	/// Offers a sampled row. A key already in keeps the newer of its two stamps; a new one goes in while there is
	/// room, else in place of the youngest when it is older than that.
	pub fn offer(&mut self, cap: usize, now: u32, key: u64, stamp: u32) {
		if cap == 0 {
			return;
		}

		if let Some(e) = self.e.iter_mut().find(|e| e.0 == key) {
			if rank(now, stamp) < rank(now, e.1) {
				e.1 = stamp;
			}

			return;
		}

		if self.e.len() < cap {
			self.e.push((key, stamp));
			return;
		}

		let Some((i, young)) = self.e.iter().enumerate().map(|(i, e)| (i, rank(now, e.1))).min_by_key(|&(_, a)| a) else {
			return;
		};

		if rank(now, stamp) > young {
			self.e[i] = (key, stamp);
		}
	}

	/// Takes the oldest out, as `(key, stamp)`.
	pub fn take_oldest(&mut self, now: u32) -> Option<(u64, u32)> {
		let (i, _) = self.e.iter().enumerate().map(|(i, e)| (i, rank(now, e.1))).max_by_key(|&(_, a)| a)?;

		Some(self.e.swap_remove(i))
	}
}

thread_local! {
	static POOLS: RefCell<[Pool; 2]> = RefCell::new(Default::default());
}

/// po: runs `f` on this thread's pool for the slow tier (`slow`) or the fast one. The pools hold keys of whichever
/// cache this thread works for (one per process here; a key of another reads as gone and is dropped).
pub fn with_pool<R>(slow: bool, f: impl FnOnce(&mut Pool) -> R) -> R {
	POOLS.with(|p| f(&mut p.borrow_mut()[slow as usize]))
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_pool_keeps_the_oldest_and_gives_them_oldest_first() {
		let mut p = Pool::default();
		let now = 100;

		for (k, s) in [(1u64, 50u32), (2, 90), (3, 10), (4, 70), (5, 30)] {
			p.offer(3, now, k, s);
		}

		// Kept: 3 (age 90), 5 (70), 1 (50); 2 (age 10) and then 4 (30) gave way to older rows.
		assert_eq!(p.len(), 3);
		assert_eq!(p.take_oldest(now), Some((3, 10)));
		assert_eq!(p.take_oldest(now), Some((5, 30)));
		assert_eq!(p.take_oldest(now), Some((1, 50)));
		assert_eq!(p.take_oldest(now), None);
	}

	#[test]
	fn a_key_offered_again_keeps_its_newer_stamp() {
		let mut p = Pool::default();

		p.offer(4, 100, 7, 20);
		p.offer(4, 100, 7, 60);
		p.offer(4, 100, 7, 40);
		assert_eq!(p.len(), 1);
		assert_eq!(p.take_oldest(100), Some((7, 60)));
	}

	#[test]
	fn the_pool_orders_across_the_wrap_and_a_zero_cap_adds_nothing() {
		let mut p = Pool::default();

		p.offer(4, 5, 1, u32::MAX - 2); // 8 ticks old
		p.offer(4, 5, 2, 1); // 4
		assert_eq!(p.take_oldest(5), Some((1, u32::MAX - 2)));
		p.offer(0, 5, 3, 0);
		assert_eq!(p.len(), 1);
	}

	#[test]
	fn the_flag_bit_changes_no_age_and_a_move_clears_it() {
		// Mode off: LRU stamps, every hit promotes.
		assert_eq!(flag_bit(), LRU_FLAG);
		assert_eq!(age(10, 3 | LRU_FLAG), 7);
		assert_eq!(age(10, 3), 7);
		assert_eq!(moved_stamp(5 | LRU_FLAG), 5);
		assert_eq!(lfu_decayed(7, lfu_pack(10, 3) | LFU_FLAG), (4, 6), "LFU's flag is not a period");
		assert_eq!(lfu_rank_at(7, lfu_pack(10, 3) | LFU_FLAG), lfu_rank_at(7, lfu_pack(10, 3)));
		// A slow hit keeps a flag it finds; under `every` it sets none. pw: a fast hit clears it.
		assert_eq!(hit_stamp(3 | LRU_FLAG, 10, true), 10 | LRU_FLAG);
		assert_eq!(hit_stamp(3 | LRU_FLAG, 10, false), 10);
		// pw: a promotion sets it, a demotion clears it; neither changes the age.
		assert_eq!(landed_stamp(5, true), 5 | LRU_FLAG);
		assert_eq!(landed_stamp(5 | LRU_FLAG, false), 5);
		assert_eq!(landed_stamp(5, false), 5);
		assert_eq!(age(10, landed_stamp(3, true)), 7);
		assert_eq!(hit_stamp(3, 10, true), 10);
		assert!(admits_promotion(10));
	}

	#[test]
	fn the_fast_tier_life_is_a_running_mean_of_victims() {
		assert_eq!(since_from_rank(1234), 1234, "LRU: the rank is the age");
		note_demoted(6400);
		assert_eq!(dram_life(), 6400);
		note_demoted(0);
		assert_eq!(dram_life(), 6300);
	}

	#[test]
	fn a_hit_hands_its_found_stamp_to_its_promotion() {
		set_prev(77);
		assert_eq!(prev(), 77);
	}

	#[test]
	fn the_rank_is_the_age_with_the_mode_off() {
		assert!(!lfu());
		assert_eq!(rank(5, u32::MAX - 2), 8);
	}

	#[test]
	fn lfu_decays_one_per_period_and_never_below_zero() {
		let s = lfu_pack(10, 3);

		assert_eq!(lfu_decayed(3, s), (0, 10));
		assert_eq!(lfu_decayed(7, s), (4, 6));
		assert_eq!(lfu_decayed(300, s), (297, 0));
		// Across the 24-bit wrap: last access at period 0xFF_FFFE, now 1, three periods.
		assert_eq!(lfu_decayed(1, lfu_pack(10, 0xFF_FFFE)), (3, 7));
	}

	#[test]
	fn without_decay_a_counter_stays_and_its_periods_still_order_ties() {
		assert_eq!(lfu_decayed_with(300, lfu_pack(10, 3), false), (297, 10));
		assert_eq!(lfu_decayed_with(300, lfu_pack(10, 3), true), (297, 0));
		assert!(lfu_decays(), "mode off: the default decays");
		// A log factor of 0 counts every hit, as exact LFU does (up to 255).
		assert_eq!(lfu_hit_with(lfu_pack(40, 2), 2, 0.0, 0.999), lfu_pack(41, 2));
	}

	#[test]
	fn lfu_hits_increment_logarithmically_and_saturate() {
		// At the initial counter the increment is certain; at 15 it is 1 in 101; 255 stays.
		assert_eq!(lfu_hit_with(lfu_pack(5, 2), 2, 10.0, 0.999), lfu_pack(6, 2));
		assert_eq!(lfu_hit_with(lfu_pack(15, 2), 2, 10.0, 0.5), lfu_pack(15, 2));
		assert_eq!(lfu_hit_with(lfu_pack(15, 2), 2, 10.0, 0.005), lfu_pack(16, 2));
		assert_eq!(lfu_hit_with(lfu_pack(255, 2), 2, 10.0, 0.0), lfu_pack(255, 2));
		// The decay comes first: 12 at period 2, hit at period 6 -> 8 (1 in 31 for +1), stamped period 6.
		assert_eq!(lfu_hit_with(lfu_pack(12, 2), 6, 10.0, 0.999), lfu_pack(8, 6));
	}

	#[test]
	fn lfu_rank_puts_the_lowest_counter_first_then_the_oldest() {
		let cold = lfu_rank_at(50, lfu_pack(3, 50));
		let warm = lfu_rank_at(50, lfu_pack(9, 50));
		let warm_older = lfu_rank_at(50, lfu_pack(10, 49)); // decays to 9, one period older

		assert!(cold > warm_older && warm_older > warm);
	}

	#[test]
	fn each_tier_has_its_own_pool_per_thread() {
		with_pool(true, |p| p.offer(2, 10, 9, 1));
		assert_eq!(with_pool(false, |p| p.len()), 0);
		assert_eq!(with_pool(true, |p| p.take_oldest(10)), Some((9, 1)));
	}

	#[test]
	fn oldest_is_the_largest_age_across_the_wrap() {
		// now = 5 after a wrap: stamp u32::MAX - 2 is 8 ticks old, stamp 1 is 4, stamp 5 is 0.
		let c = [(1u64, 1u32), (2, u32::MAX - 2), (3, 5)];

		assert_eq!(oldest(5, &c), Some((2, 8)));
		assert_eq!(oldest::<u64>(5, &[]), None);
	}

	#[test]
	fn oldest_keeps_the_first_of_equal_ages() {
		assert_eq!(oldest(10, &[(7u64, 3u32), (8, 3)]), Some((7, 7)));
	}

	#[test]
	fn rand_moves_and_is_never_zero() {
		let a = rand();
		let b = rand();

		assert_ne!(a, b);
		assert_ne!(a, 0);
		assert_ne!(b, 0);
	}

	#[test]
	fn counts_reach_the_totals() {
		let before = totals()[Stat::EvictEmpty as usize];

		count(Stat::EvictEmpty, 3);
		assert_eq!(totals()[Stat::EvictEmpty as usize], before + 3);
	}
}

// ---------------------------------------------------------------------------------------------------------------
// SCRATCH (bp-promoload, q3): THREE-QUEUE S3-FIFO (`PAPER_SAMPLED_POLICY=s3`, with `PAPER_SAMPLED_STATIC=1`,
// `PAPER_SAMPLED_STATIC_PROMOTE=1` and `PAPER_SAMPLED_PROMOTER_ROOM=1`). S3-FIFO's small FIFO and main queue both
// live on the SLOW tier; the FAST tier is a third queue, a hot pool that only promotions fill:
//
// * a new item is built slow: in main if its key is in the ghost, else in small (`s3_admit`), whose FIFO is kept
//   exactly, as 256 rings of (key, time, bytes) popped round robin;
// * a hit adds one to the item's 2-bit counter (at most 3); nothing moves and no time is written;
// * an eviction (`sampled_room::s3_evict_one`) takes small's oldest while small holds more than `PAPER_S3_SMALL`
//   (0.10) of max_size: with at least `PAPER_S3_MOVE` (1) hits it moves to main (a bit, no copy), else it goes and
//   its key enters the ghost. Otherwise main's sampled oldest (by queue time, as sampled LRU's age): with hits left
//   it is re-queued (one spent, time now: CLOCK), else it goes;
// * a slow hit that leaves a MAIN item's counter at `PAPER_S3_HOT` (3) or more promotes it into the hot pool; the
//   promoter makes the pool's room by the pool's own CLOCK (`sampled_room::s3_hot_victim`), demoting into main;
// * the ghost is a direct-mapped table of 16-bit fingerprints, sized at its first entry to the live object count
//   rounded up to a power of two (`PAPER_S3_GHOST_BITS` fixes it).
//
// The stamp: bit 31 the promotion flag (LRU's), bit 30 main, bits 28-29 the counter, bits 0-27 the queue time.
// ---------------------------------------------------------------------------------------------------------------

pub const S3_MAIN: u32 = 1 << 30;
const S3_FREQ_SHIFT: u32 = 28;
const S3_FREQ: u32 = 3 << S3_FREQ_SHIFT;
pub const S3_TIME: u32 = (1 << S3_FREQ_SHIFT) - 1;

/// q3: whether the policy is three-queue S3-FIFO: one load after the first call.
#[inline]
pub fn s3() -> bool {
	static S: OnceLock<bool> = OnceLock::new();

	*S.get_or_init(|| config().is_some_and(|c| c.s3))
}

#[inline]
pub fn s3_freq(stamp: u32) -> u32 {
	(stamp & S3_FREQ) >> S3_FREQ_SHIFT
}

#[inline]
pub fn s3_is_main(stamp: u32) -> bool {
	stamp & S3_MAIN != 0
}

#[inline]
pub fn s3_age(now: u32, stamp: u32) -> u32 {
	now.wrapping_sub(stamp) & S3_TIME
}

/// q3: a hit's stamp: the counter plus one, at most 3; everything else kept.
#[inline]
pub fn s3_bump(stamp: u32) -> u32 {
	if s3_freq(stamp) >= 3 { stamp } else { stamp + (1 << S3_FREQ_SHIFT) }
}

/// q3: a re-queued stamp: main (or small), counter `freq` (at most 3), queue time `now`, the promotion flag kept.
#[inline]
pub fn s3_requeue(stamp: u32, main: bool, freq: u32, now: u32) -> u32 {
	(stamp & LRU_FLAG) | (if main { S3_MAIN } else { 0 }) | (freq.min(3) << S3_FREQ_SHIFT) | (now & S3_TIME)
}

struct SmallEntry {
	key: u64,
	time: u32,
	bytes: u32,
}

const S3_RINGS: usize = 256;

fn s3_rings() -> &'static [parking_lot::Mutex<VecDeque<SmallEntry>>] {
	static R: OnceLock<Box<[parking_lot::Mutex<VecDeque<SmallEntry>>]>> = OnceLock::new();

	R.get_or_init(|| (0..S3_RINGS).map(|_| parking_lot::Mutex::new(VecDeque::new())).collect())
}

static S3_SMALL_BYTES: AtomicI64 = AtomicI64::new(0);
static S3_SMALL_LEN: AtomicI64 = AtomicI64::new(0);
static S3_POP: AtomicUsize = AtomicUsize::new(0);

/// q3: the bytes small's FIFO holds, as charged when pushed (an entry whose item is gone counts until popped).
#[inline]
pub fn s3_small_bytes() -> i64 {
	S3_SMALL_BYTES.load(Relaxed)
}

/// q3: a new item's stamp: main when its key is in the ghost (the slot is cleared), else small -- pushed on small's
/// FIFO with `bytes`, its charged size.
pub fn s3_admit(key: u64, bytes: u64) -> u32 {
	let time = now() & S3_TIME;

	if s3_ghost_take(key) {
		count(Stat::S3GhostHits, 1);
		return S3_MAIN | time;
	}

	let bytes = bytes.min(u64::from(u32::MAX)) as u32;

	s3_rings()[(key >> 40) as usize % S3_RINGS].lock().push_back(SmallEntry { key, time, bytes });
	S3_SMALL_BYTES.fetch_add(i64::from(bytes), Relaxed);
	S3_SMALL_LEN.fetch_add(1, Relaxed);
	count(Stat::S3SmallPushed, 1);
	time
}

/// q3: small's next entry, `(key, queue time)`: the rings' heads round robin, so about the oldest. Its bytes leave
/// `s3_small_bytes` here, whatever its item has become.
pub fn s3_pop_small() -> Option<(u64, u32)> {
	let rings = s3_rings();

	for _ in 0..S3_RINGS {
		let i = S3_POP.fetch_add(1, Relaxed) % S3_RINGS;
		let entry = rings[i].lock().pop_front();

		if let Some(e) = entry {
			S3_SMALL_BYTES.fetch_sub(i64::from(e.bytes), Relaxed);
			S3_SMALL_LEN.fetch_sub(1, Relaxed);
			return Some((e.key, e.time));
		}
	}

	None
}

static S3_GHOST: OnceLock<Box<[AtomicU16]>> = OnceLock::new();

#[inline]
fn s3_ghost_slot(ghost: &[AtomicU16], key: u64) -> (usize, u16) {
	((key as usize) & (ghost.len() - 1), ((key >> 48) as u16) | 1)
}

/// q3: an evicted small item's key enters the ghost. The first call sizes it: `objects` (the live count) rounded up
/// to a power of two, or `PAPER_S3_GHOST_BITS`.
pub fn s3_ghost_put(key: u64, objects: u64) {
	let ghost = S3_GHOST.get_or_init(|| {
		let slots = match config().and_then(|c| c.s3_ghost_bits) {
			Some(bits) => 1usize << bits.clamp(10, 30),
			None => (objects.max(1024) as usize).next_power_of_two(),
		};

		eprintln!("SAMPLED S3 ghost: {} slots ({} MiB) at {} objects", slots, (slots * 2) >> 20, objects);
		(0..slots).map(|_| AtomicU16::new(0)).collect()
	});
	let (i, fp) = s3_ghost_slot(ghost, key);

	ghost[i].store(fp, Relaxed);
}

fn s3_ghost_take(key: u64) -> bool {
	let Some(ghost) = S3_GHOST.get() else { return false };
	let (i, fp) = s3_ghost_slot(ghost, key);

	ghost[i].load(Relaxed) == fp && ghost[i].compare_exchange(fp, 0, Relaxed, Relaxed).is_ok()
}

pub fn s3_ghost_slots() -> usize {
	S3_GHOST.get().map_or(0, |g| g.len())
}

#[cfg(test)]
mod s3_tests {
	use super::*;

	#[test]
	fn s3_stamp_fields() {
		let s = s3_requeue(LRU_FLAG, true, 2, 1234);

		assert!(s3_is_main(s));
		assert_eq!(s3_freq(s), 2);
		assert_eq!(s & S3_TIME, 1234);
		assert_ne!(s & LRU_FLAG, 0, "the flag is kept");

		let b = s3_bump(s3_bump(s));

		assert_eq!(s3_freq(b), 3, "the counter stops at 3");
		assert_eq!(b & !S3_FREQ, s & !S3_FREQ, "a hit changes only the counter");

		let small = s3_requeue(0, false, 9, 7);

		assert!(!s3_is_main(small));
		assert_eq!(s3_freq(small), 3, "a counter is at most 3");
		assert_eq!(s3_age(10, small), 3);
		assert_eq!(s3_age(2, s3_requeue(0, true, 0, S3_TIME)), 3, "the time wraps in 28 bits");
	}

	#[test]
	fn s3_ghost_sends_a_returning_key_to_main_once() {
		let key = 0xABCD_0000_0000_1235u64;

		assert_eq!(s3_admit(key ^ 0x10, 100) & S3_MAIN, 0, "an unknown key goes to small");
		s3_ghost_put(key, 4096);
		assert_ne!(s3_admit(key, 100) & S3_MAIN, 0, "a ghost key goes to main");
		assert_eq!(s3_admit(key, 100) & S3_MAIN, 0, "the ghost slot is used once");
	}

	#[test]
	fn s3_small_fifo_returns_what_it_was_given() {
		let a = 0x1111_0000_0000_0001u64;
		let b = 0x2222_0000_0000_0003u64;

		s3_admit(a, 10);
		s3_admit(b, 20);

		let mut seen = (false, false);

		for _ in 0..100_000 {
			match s3_pop_small() {
				Some((k, _)) if k == a => seen.0 = true,
				Some((k, _)) if k == b => seen.1 = true,
				Some(_) => {},
				None => break,
			}
		}

		assert!(seen.0 && seen.1, "both pushed keys come back");
	}
}

/// SCRATCH (bp-promoload, sf): `PAPER_SAMPLED_SET_SLOW_AFTER_FILL=1`, with fixed placement: once DRAM has filled the
/// first time ([`mark_dram_filled`]), every SET is built on the slow tier, so the room evictions free in DRAM is left to
/// promotions. Read once; prints `SAMPLED set_slow_after_fill on: ...` when set.
pub fn set_slow_after_fill() -> bool {
	static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

	*ON.get_or_init(|| {
		let on = std::env::var("PAPER_SAMPLED_SET_SLOW_AFTER_FILL").is_ok_and(|v| v.trim() == "1");

		if on {
			eprintln!("SAMPLED set_slow_after_fill on: after DRAM first fills, every SET goes to CXL (DRAM room is left to promotions)");
		}

		on
	})
}

/// sf: whether DRAM has filled once (a fixed-placement SET found no room in it).
static DRAM_FILLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// sf: whether DRAM has filled once ([`mark_dram_filled`]).
#[inline]
pub fn dram_filled() -> bool {
	DRAM_FILLED.load(std::sync::atomic::Ordering::Relaxed)
}

/// sf: a fixed-placement SET found DRAM full. The first call marks it filled (one read-modify-write, then loads only)
/// and, under [`set_slow_after_fill`], prints `SAMPLED DRAM first filled`.
#[inline]
pub fn mark_dram_filled() {
	if !DRAM_FILLED.load(std::sync::atomic::Ordering::Relaxed)
		&& !DRAM_FILLED.swap(true, std::sync::atomic::Ordering::Relaxed)
		&& set_slow_after_fill()
	{
		eprintln!("SAMPLED DRAM first filled: every later SET goes to CXL");
	}
}
