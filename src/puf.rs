/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, puf): PROMOTE UNTIL FULL (user 2026-12-01). Off unless `PAPER_PUF=1`, and only with the
//! fixed mode (`PAPER_WORKER_FIXED=1`) and no fast tier at set time (`PAPER_NO_FAST_TIER=1`); without them it stays
//! off and says why.
//!
//! * New objects land on CXL: every set is built slow (`PAPER_NO_FAST_TIER`). Where the index rows, the LRU list and
//!   the worker messages live is the run's choice; the intended one is values-only-CXL (`SPLIT_WARM_ROWS=inf`, a
//!   build without `eviction_stacks_pmem`, no `PAPER_EVENTS_CXL`), so the hash table and the eviction stack are in DRAM.
//! * A GET hit served from the slow tier MARKS the item: bit 63 of its count word (`TieredValue::mark_slow_hit`), the
//!   stamp half that only the sampled mode writes, so the mark costs no memory. A slow hit that finds the mark -- the
//!   item's SECOND hit since it landed on CXL -- promotes it. `PAPER_PUF_HITS=1` promotes on the first slow hit instead.
//!   A new item (a set, an overwrite) starts unmarked.
//! * A promotion copies the value into the fast tier while the fast tier's value bytes P plus its charge stay within
//!   `PAPER_PUF_FULL` (default 1.0) x the BUDGET (`PAPER_PUF_BUDGET`): `eff` (default) -- the gate's value budget,
//!   the fast tier (`--fast-gb`) less the DRAM metadata it publishes, so "full" means index + LRU + promoted values
//!   reach `--fast-gb`, as every other tiered arm counts DRAM -- or `whole`, the fast tier itself, metadata on top.
//!   `PAPER_PUF_BYTES=<n>` replaces both with an explicit target of n bytes of promoted values (the sweep's knob:
//!   the DRAM given to promoted objects, the index and the LRU list being in DRAM in every arm; `--fast-gb` then only
//!   has to hold the metadata, so the gate's key ceiling never binds).
//!   The first one that does not fit closes the LATCH, for good: from then on a slow hit marks nothing and promotes
//!   nothing (one relaxed load), and a queued promotion is dropped.
//! * Nothing is ever demoted: the fixed mode starts no migration consumers of its own and drops every move its stack
//!   decides. The policy worker still evicts (exact LRU over both tiers); a fast victim frees DRAM and the latch stays
//!   closed ("never again, for now").
//! * Who copies (`PAPER_PUF_PROMOTER`): `thread` (default) -- the hit queues the key on a migration queue of
//!   `PAPER_PUF_THREADS` consumers (default 1), which checks the room and the latch, then copies and swaps; `inline` --
//!   the client whose hit promotes checks them and copies before its GET returns.
//!
//! Counters are per thread (one padded slot each), counted per item event (a mark, a promotion), never per plain GET;
//! `PUF_STATS` at shutdown, `PUF LATCHED` when the latch closes.

use std::{
	cell::Cell,
	sync::{
		OnceLock,
		atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed},
	},
	time::Instant,
};

use crate::{HashedKey, ObjectMapRef, StatusRef, Tier};

/// Who copies a promotion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Promoter {
	/// A migration queue's consumer threads (`PAPER_PUF_THREADS`).
	Thread,
	/// The client whose hit promotes, before its GET returns.
	Inline,
}

/// What "the fast tier is full" is measured against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Budget {
	/// The gate's published value budget, F less the DRAM metadata (`AtomicStatus::effective_fast_capacity`).
	Eff,
	/// The fast tier's whole capacity F (`whole_fast_tier_capacity`), metadata not counted.
	Whole,
}

/// The mode's settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
	/// The slow hit that promotes: 2 (the second since the item landed slow; the default) or 1.
	pub hits: u8,
	/// The share of the budget promotions may fill, in (0, 1].
	pub full: f64,
	pub budget: Budget,
	/// An explicit target in bytes of promoted values (`PAPER_PUF_BYTES`): when set, `full` and `budget` are unused.
	pub bytes: Option<u64>,
	pub promoter: Promoter,
	/// Consumer threads under `Promoter::Thread`, 1 to 64.
	pub threads: usize,
}

impl Config {
	/// The settings from `get` (the environment, or a test's map): `PAPER_PUF_HITS`, `PAPER_PUF_FULL`,
	/// `PAPER_PUF_BUDGET`, `PAPER_PUF_BYTES`, `PAPER_PUF_PROMOTER`, `PAPER_PUF_THREADS`. A value out of range is an error, not a default.
	pub fn parse(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
		let hits = match get("PAPER_PUF_HITS").as_deref().map(str::trim) {
			None | Some("") | Some("2") => 2,
			Some("1") => 1,
			Some(v) => return Err(format!("PAPER_PUF_HITS={v}: 1 or 2")),
		};

		let full = match get("PAPER_PUF_FULL").as_deref().map(str::trim) {
			None | Some("") => 1.0,
			Some(v) => match v.parse::<f64>() {
				Ok(f) if f > 0.0 && f <= 1.0 => f,
				_ => return Err(format!("PAPER_PUF_FULL={v}: a share in (0, 1]")),
			},
		};

		let budget = match get("PAPER_PUF_BUDGET").as_deref().map(str::trim) {
			None | Some("") | Some("eff") => Budget::Eff,
			Some("whole") => Budget::Whole,
			Some(v) => return Err(format!("PAPER_PUF_BUDGET={v}: eff or whole")),
		};

		let bytes = match get("PAPER_PUF_BYTES").as_deref().map(str::trim) {
			None | Some("") => None,
			Some(v) => match v.parse::<u64>() {
				Ok(n) if n > 0 => Some(n),
				_ => return Err(format!("PAPER_PUF_BYTES={v}: whole bytes, at least 1")),
			},
		};

		let promoter = match get("PAPER_PUF_PROMOTER").as_deref().map(str::trim) {
			None | Some("") | Some("thread") => Promoter::Thread,
			Some("inline") => Promoter::Inline,
			Some(v) => return Err(format!("PAPER_PUF_PROMOTER={v}: thread or inline")),
		};

		let threads = match get("PAPER_PUF_THREADS").as_deref().map(str::trim) {
			None | Some("") => 1,
			Some(v) => match v.parse::<usize>() {
				Ok(n) if (1..=64).contains(&n) => n,
				_ => return Err(format!("PAPER_PUF_THREADS={v}: 1 to 64")),
			},
		};

		Ok(Config { hits, full, budget, bytes, promoter, threads })
	}
}

/// The settings when the mode is on. Read once; the first call (the policy worker's construction, `announce`) also
/// starts the clock the latch line reads.
pub fn config() -> Option<&'static Config> {
	static CONFIG: OnceLock<Option<Config>> = OnceLock::new();

	CONFIG
		.get_or_init(|| {
			if !std::env::var("PAPER_PUF").is_ok_and(|v| v.trim() == "1") {
				return None;
			}

			if !crate::worker_fixed::on() {
				eprintln!("PUF WARNING: PAPER_PUF=1 is ignored without PAPER_WORKER_FIXED=1 (or with PAPER_SAMPLED=1)");
				return None;
			}

			if !crate::worker_fixed::no_fast_tier() {
				eprintln!("PUF WARNING: PAPER_PUF=1 is ignored without PAPER_NO_FAST_TIER=1: new objects must land slow");
				return None;
			}

			let _ = start();

			Some(Config::parse(|name| std::env::var(name).ok()).unwrap_or_else(|e| panic!("PUF: {e}")))
		})
		.as_ref()
}

/// Whether the mode is on. One load after the first call.
#[inline]
pub fn on() -> bool {
	config().is_some()
}

fn start() -> Instant {
	static START: OnceLock<Instant> = OnceLock::new();

	*START.get_or_init(Instant::now)
}

/// Closed for good by the first promotion that does not fit.
static LATCHED: AtomicBool = AtomicBool::new(false);

/// When it closed: seconds since the mode started, P then, the target, promotions landed by then.
static LATCH_AT: OnceLock<(f64, i64, i64, u64)> = OnceLock::new();

/// Whether promotions may still happen. One relaxed load.
#[inline]
pub fn open() -> bool {
	!LATCHED.load(Relaxed)
}

// ---------------------------------------------------------------------------------------------------------------------
// Counters: one padded slot per thread (round robin over 64), summed at the dump.
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Stat {
	/// Slow hits that marked an unmarked item (its first).
	Marked,
	/// Slow hits that promote (found the mark, or any under `PAPER_PUF_HITS=1`).
	Promoting,
	/// Promotions queued for the consumers.
	Queued,
	/// Promoting hits not queued: a migration of the key's bucket was in flight (most often its own promotion).
	InFlight,
	/// Promotions that landed, and their charges.
	Landed,
	LandedBytes,
	/// Admitted promotions that did not land: the object was gone, already fast, or replaced during the copy.
	NotLanded,
	/// Promotions refused for room (the one that closed the latch, and any racing it).
	NoRoom,
	/// Promotions dropped because the latch was already closed when they reached the room check.
	AfterLatch,
}

const NSTATS: usize = 9;
const SLOTS: usize = 64;

#[repr(align(128))]
struct Slot([AtomicU64; NSTATS]);

static COUNTS: [Slot; SLOTS] = [const { Slot([const { AtomicU64::new(0) }; NSTATS]) }; SLOTS];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
	static MY_SLOT: Cell<usize> = const { Cell::new(usize::MAX) };
}

#[inline]
fn add(stat: Stat, n: u64) {
	let i = MY_SLOT.with(|slot| match slot.get() {
		usize::MAX => {
			let i = NEXT_SLOT.fetch_add(1, Relaxed) % SLOTS;

			slot.set(i);
			i
		},

		i => i,
	});

	COUNTS[i].0[stat as usize].fetch_add(n, Relaxed);
}

fn total(stat: Stat) -> u64 {
	COUNTS.iter().map(|slot| slot.0[stat as usize].load(Relaxed)).sum()
}

// ---------------------------------------------------------------------------------------------------------------------
// The rule.
// ---------------------------------------------------------------------------------------------------------------------

/// A GET hit served from the slow tier: whether it promotes. Off or latched, no (and nothing is written). Otherwise
/// under `PAPER_PUF_HITS=2` `mark` marks the item and answers whether it was already marked (an earlier slow hit);
/// under `PAPER_PUF_HITS=1` every slow hit promotes and nothing is marked.
#[inline]
pub(crate) fn on_slow_hit(mark: impl FnOnce() -> bool) -> bool {
	let Some(cfg) = config() else { return false };

	if !open() {
		return false;
	}

	if cfg.hits == 1 || mark() {
		add(Stat::Promoting, 1);
		return true;
	}

	add(Stat::Marked, 1);
	false
}

/// The promotions' level: `PAPER_PUF_BYTES`, else `PAPER_PUF_FULL` x the budget (the gate's eff, or the whole fast
/// tier).
fn target(status: &StatusRef) -> i64 {
	let Some(cfg) = config() else { return 0 };

	if let Some(bytes) = cfg.bytes {
		return bytes as i64;
	}

	let budget = match cfg.budget {
		Budget::Eff => status.effective_fast_capacity() as u64,
		Budget::Whole => status.whole_fast_tier_capacity() as u64,
	};

	(budget as f64 * cfg.full) as i64
}

/// Whether a promotion of `charge` bytes may copy now: the latch open, and P (exact) plus it within the target. The
/// first that does not fit closes the latch.
pub(crate) fn room(status: &StatusRef, charge: u64) -> bool {
	if !open() {
		add(Stat::AfterLatch, 1);
		return false;
	}

	let target = target(status);
	let p = crate::phys::fast_bytes_signed();

	if p + charge as i64 <= target {
		return true;
	}

	add(Stat::NoRoom, 1);

	if !LATCHED.swap(true, Relaxed) {
		let secs = start().elapsed().as_secs_f64();
		let landed = total(Stat::Landed);

		let _ = LATCH_AT.set((secs, p, target, landed));

		eprintln!(
			"PUF LATCHED at {secs:.3} s: the fast tier is full (P {p} + {charge} > target {target}; eff {} whole {}); {landed} promotions landed; none from now on",
			status.effective_fast_capacity(),
			status.whole_fast_tier_capacity(),
		);
	}

	false
}

/// What an admitted promotion did.
pub(crate) fn landed(landed: bool, charge: u64) {
	match landed {
		true => {
			add(Stat::Landed, 1);
			add(Stat::LandedBytes, charge);
		},

		false => add(Stat::NotLanded, 1),
	}
}

pub(crate) fn queued() {
	add(Stat::Queued, 1);
}

pub(crate) fn in_flight() {
	add(Stat::InFlight, 1);
}

/// A migration consumer's question before it copies (`migration_queue`): a promotion while the mode is on is the
/// mode's, and copies only with room (`room`, on the charge read from the map now). Anything else goes ahead as
/// before, uncounted.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Admit {
	/// The charge when this is the mode's promotion of a slow value.
	charge: Option<u64>,
	go: bool,
}

impl Admit {
	#[inline]
	pub(crate) fn go(&self) -> bool {
		self.go
	}

	/// The migration's outcome, counted when it was the mode's and was admitted.
	#[inline]
	pub(crate) fn done(&self, applied: bool) {
		if let (Some(charge), true) = (self.charge, self.go) {
			landed(applied, charge);
		}
	}
}

#[inline]
pub(crate) fn consumer_admit<K: Clone, V>(
	objects: &ObjectMapRef<K, V>,
	status: &StatusRef,
	key: HashedKey,
	tier: Tier,
) -> Admit {
	if tier != Tier::Fast || !on() {
		return Admit { charge: None, go: true };
	}

	// Read and let go: the guard holds the shard's read lock, and the swap wants its write lock.
	let found = objects.get_ref(&key).map(|object| (object.value().tier(), object.value().fast_charge()));

	match found {
		Some((Tier::Slow, charge)) => Admit { charge: Some(charge), go: room(status, charge) },

		// Gone, or fast already: the migration declines it and counts it; nothing to charge.
		_ => {
			add(Stat::NotLanded, 1);
			Admit { charge: None, go: false }
		},
	}
}

// ---------------------------------------------------------------------------------------------------------------------
// Lines.
// ---------------------------------------------------------------------------------------------------------------------

/// The startup line (the policy worker's construction in the fixed mode), with the fast tier's capacity then.
pub(crate) fn announce(fast_capacity: u64) {
	let Some(cfg) = config() else { return };

	let which = match cfg.hits {
		1 => "first",
		_ => "second",
	};

	let promoter = match cfg.promoter {
		Promoter::Thread => format!("thread threads={}", cfg.threads),
		Promoter::Inline => "inline".to_string(),
	};

	let mark = match cfg!(feature = "fused_thin") {
		true => "bit 63 of the item's count word",
		false => "NONE (no fused_thin: every slow hit counts as a repeat)",
	};

	let budget = match (cfg.bytes, cfg.budget) {
		(Some(bytes), _) => format!("an explicit {bytes} B of promoted values (PAPER_PUF_BYTES)"),
		(None, Budget::Eff) => "eff (the fast tier less its DRAM metadata, as the gate publishes it)".to_string(),
		(None, Budget::Whole) => "whole (the fast tier, metadata not counted)".to_string(),
	};

	eprintln!(
		"PUF on: new objects built slow (PAPER_NO_FAST_TIER); a key promotes on its {which} slow hit since it landed (mark: {mark}) while P + v <= {} x the budget, {budget}; fast tier {fast_capacity} B; the first promotion that does not fit latches promotions off for good; nothing is demoted; promoter={promoter} hits={} full={} budget={} bytes={}",
		cfg.full,
		cfg.hits,
		cfg.full,
		match cfg.budget {
			Budget::Eff => "eff",
			Budget::Whole => "whole",
		},
		cfg.bytes.map_or("-".to_string(), |b| b.to_string()),
	);
}

/// `PUF_STATS`, at the policy worker's shutdown, with the fast tier's capacity and the gate's eff then.
pub(crate) fn dump(whole: u64, eff: u64) {
	let Some(cfg) = config() else { return };

	let (latch_s, latch_p, latch_target, latch_landed) = match LATCH_AT.get() {
		Some(&(s, p, t, l)) => (format!("{s:.3}"), p.to_string(), t.to_string(), l.to_string()),
		None => ("-".into(), "-".into(), "-".into(), "-".into()),
	};

	eprintln!(
		"PUF_STATS promoter={} threads={} hits={} full={} budget={} bytes={} whole={whole} eff_end={eff} marked={} promoting={} queued={} in_flight={} landed={} landed_bytes={} not_landed={} no_room={} after_latch={} latched={} latch_s={latch_s} latch_p={latch_p} latch_target={latch_target} latch_landed={latch_landed} p_end={}",
		match cfg.promoter {
			Promoter::Thread => "thread",
			Promoter::Inline => "inline",
		},
		cfg.threads,
		cfg.hits,
		cfg.full,
		match cfg.budget {
			Budget::Eff => "eff",
			Budget::Whole => "whole",
		},
		cfg.bytes.map_or("-".to_string(), |b| b.to_string()),
		total(Stat::Marked),
		total(Stat::Promoting),
		total(Stat::Queued),
		total(Stat::InFlight),
		total(Stat::Landed),
		total(Stat::LandedBytes),
		total(Stat::NotLanded),
		total(Stat::NoRoom),
		total(Stat::AfterLatch),
		!open(),
		crate::phys::fast_bytes_signed(),
	);
}

#[cfg(test)]
mod tests {
	use super::*;

	use std::collections::HashMap;

	use crate::{CacheTierSize, PaperCache, PaperPolicy, TieredBuffer};

	use Tier::{Fast, Slow};

	fn parse(pairs: &[(&str, &str)]) -> Result<Config, String> {
		let map: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();

		Config::parse(|name| map.get(name).cloned())
	}

	#[test]
	fn the_defaults_are_the_second_hit_the_whole_tier_and_one_thread() {
		assert_eq!(parse(&[]), Ok(Config { hits: 2, full: 1.0, budget: Budget::Eff, bytes: None, promoter: Promoter::Thread, threads: 1 }));
	}

	#[test]
	fn every_setting_is_read() {
		let cfg = parse(&[
			("PAPER_PUF_HITS", "1"),
			("PAPER_PUF_FULL", "0.5"),
			("PAPER_PUF_BUDGET", "whole"),
			("PAPER_PUF_BYTES", "123456"),
			("PAPER_PUF_PROMOTER", "inline"),
			("PAPER_PUF_THREADS", "3"),
		]);

		assert_eq!(cfg, Ok(Config { hits: 1, full: 0.5, budget: Budget::Whole, bytes: Some(123456), promoter: Promoter::Inline, threads: 3 }));
	}

	#[test]
	fn a_value_out_of_range_is_an_error() {
		for (name, value) in [
			("PAPER_PUF_HITS", "3"),
			("PAPER_PUF_HITS", "0"),
			("PAPER_PUF_FULL", "0"),
			("PAPER_PUF_FULL", "1.5"),
			("PAPER_PUF_FULL", "half"),
			("PAPER_PUF_BUDGET", "dram"),
			("PAPER_PUF_BYTES", "0"),
			("PAPER_PUF_BYTES", "1GiB"),
			("PAPER_PUF_PROMOTER", "worker"),
			("PAPER_PUF_THREADS", "0"),
			("PAPER_PUF_THREADS", "65"),
		] {
			assert!(parse(&[(name, value)]).is_err(), "{name}={value} was accepted");
		}
	}

	// -----------------------------------------------------------------------------------------------------------------
	// Through a real cache. These need the mode on, so they run only as their own process with PAPER_WORKER_FIXED=1
	// PAPER_NO_FAST_TIER=1 PAPER_PUF=1 (puf_tests.sh, one test per process: the latch and P are process-global); in
	// any other run they print PUF E2E SKIPPED and pass.
	// -----------------------------------------------------------------------------------------------------------------

	type Cache = PaperCache<u64, TieredBuffer>;

	fn mode() -> Option<&'static Config> {
		let cfg = config();

		if cfg.is_none() {
			eprintln!("PUF E2E SKIPPED: the mode is off (PAPER_WORKER_FIXED=1 PAPER_NO_FAST_TIER=1 PAPER_PUF=1)");
		}

		cfg
	}

	/// A fast tier of `fast` bytes must hold the cache's own DRAM metadata first, or the gate refuses every set
	/// (`MetadataOverflow`): 4 MiB does, with room for values.
	fn cache(fast: u64) -> Cache {
		PaperCache::<u64, TieredBuffer>::new(64 << 20, CacheTierSize::Bytes(fast), PaperPolicy::LruCompactHybrid)
			.expect("a cache")
	}

	/// Whatever the consumers hold has landed (inline: nothing to wait for).
	fn settle(cache: &Cache) {
		if let Some(queue) = cache.sampled_promoter.get() {
			queue.flush();
		}
	}

	fn hit(cache: &Cache, key: u64, value: &[u8]) {
		assert_eq!(cache.get(&key).expect("a hit"), value, "key {key}");
		settle(cache);
	}

	/// A new object lands slow, the hits before the promoting one leave it there, and the promoting one moves it with
	/// its bytes intact; a key hit once less stays slow.
	#[test]
	fn e2e_the_promoting_hit_is_the_configured_one() {
		let Some(cfg) = mode() else { return };
		let cache = cache(4 << 20);
		let (a, b) = (vec![7u8; 1000], vec![9u8; 1000]);

		cache.set(1, &a, None).expect("a set");
		cache.set(2, &b, None).expect("a set");
		assert_eq!((cache.tier_of(&1), cache.tier_of(&2)), (Some(Slow), Some(Slow)), "new objects land slow");

		for _ in 1..cfg.hits {
			hit(&cache, 1, &a);
			hit(&cache, 2, &b);
		}

		assert_eq!((cache.tier_of(&1), cache.tier_of(&2)), (Some(Slow), Some(Slow)), "no promotion before hit {}", cfg.hits);

		hit(&cache, 1, &a);
		assert_eq!(cache.tier_of(&1), Some(Fast), "hit {} promotes", cfg.hits);
		assert_eq!(cache.tier_of(&2), Some(Slow), "a key hit {} times stays slow", cfg.hits - 1);
		hit(&cache, 1, &a);
		assert_eq!(cache.tier_of(&1), Some(Fast));
		assert!(open(), "1 KB in a 4 MiB tier latches nothing");
		assert_eq!(cache.hybrid_stats().demotions, 0);
	}

	/// An overwrite is a new item: it lands slow, unmarked, and needs its own promoting hit.
	#[test]
	fn e2e_an_overwrite_lands_slow_and_starts_over() {
		let Some(cfg) = mode() else { return };
		let cache = cache(4 << 20);
		let (a, b) = (vec![1u8; 500], vec![2u8; 600]);

		cache.set(5, &a, None).expect("a set");

		for _ in 0..cfg.hits {
			hit(&cache, 5, &a);
		}

		assert_eq!(cache.tier_of(&5), Some(Fast));

		cache.set(5, &b, None).expect("an overwrite");
		assert_eq!(cache.tier_of(&5), Some(Slow), "the overwrite is built slow");

		for _ in 1..cfg.hits {
			hit(&cache, 5, &b);
		}

		assert_eq!(cache.tier_of(&5), Some(Slow), "the old item's mark is not the new one's");
		hit(&cache, 5, &b);
		assert_eq!(cache.tier_of(&5), Some(Fast));
	}

	/// 128 keys of 64 KiB (8 MiB) against a 4 MiB tier, promoted in key order: a prefix of them lands, P stays within
	/// the target the latch read, the first that does not fit closes the latch, and after that nothing promotes -- not
	/// even once deletes have freed the whole tier. Nothing is ever demoted.
	#[test]
	fn e2e_promotions_stop_for_good_once_the_fast_tier_is_full() {
		let Some(cfg) = mode() else { return };
		let fast: u64 = 4 << 20;
		let cache = cache(fast);
		let n: u64 = 128;
		let value = |key: u64| vec![key as u8; 64 << 10];

		for key in 0..n {
			cache.set(key, &value(key), None).expect("a set");
		}

		for key in 0..n {
			for _ in 0..cfg.hits {
				hit(&cache, key, &value(key));
			}
		}

		let tiers: Vec<_> = (0..n).map(|key| cache.tier_of(&key).expect("still cached")).collect();
		let promoted = tiers.iter().take_while(|tier| **tier == Fast).count();

		assert!(promoted >= 1 && promoted < n as usize, "promoted {promoted} of {n}: {tiers:?}");
		assert!(tiers[promoted..].iter().all(|tier| *tier == Slow), "a prefix promotes, then nothing: {tiers:?}");
		assert!(!open(), "the latch closed");

		let &(_, _, target, landed) = LATCH_AT.get().expect("the latch says when it closed");

		assert_eq!(landed, promoted as u64, "every promotion landed before the latch");
		let cap = cfg.bytes.map_or((fast as f64 * cfg.full) as i64, |bytes| bytes as i64);

		assert!(target <= cap, "the target {target} is over the configured {cap}");
		assert!(crate::phys::fast_bytes_signed() <= target, "P {} over the target {target}", crate::phys::fast_bytes_signed());

		// Free the whole tier: the latch stays closed.
		for key in 0..promoted as u64 {
			cache.del(&key).expect("a delete");
		}

		for key in promoted as u64..40 {
			for _ in 0..cfg.hits + 1 {
				hit(&cache, key, &value(key));
			}

			assert_eq!(cache.tier_of(&key), Some(Slow), "key {key} promoted after the latch");
		}

		assert_eq!(cache.hybrid_stats().demotions, 0, "nothing demoted");
	}
}
