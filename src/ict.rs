/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, ict): INCLUSIVE COPY TIER (user 2026-12-02). Off unless `PAPER_ICT=1`, and only with the
//! fixed mode (`PAPER_WORKER_FIXED=1`), no fast tier at set time (`PAPER_NO_FAST_TIER=1`), the whole index on CXL
//! (`SPLIT_ALL_CXL=1`) and a DRAM copy table (`SPLIT_COPY_CACHE_MB`); not with `PAPER_PUF=1`. Without them it stays off
//! and says why.
//!
//! * Every object lives on CXL, and its row is in the CXL index: the slow tier is the whole cache. DRAM is a CACHE of
//!   it: a copy of a hot object's item (key, metadata, bytes) in DRAM, and the copy table that finds it -- a TIERED
//!   INDEX: the DRAM table holds only the copied keys, the CXL table every key.
//! * The DRAM table is the copy cache's (`SPLIT_COPY_CACHE_MB`): per shard a fixed array of 64-byte lines, 4 ways of
//!   (key, 8-byte handle), the key's line prefetched before the shard lock. Here a way OWNS its handle, onto a DRAM
//!   copy of the item; the copy cache proper (mode off) keeps a bitwise copy of the row's handle instead.
//! * A GET reads the key's line first: a way holding the key serves the DRAM copy. Else the CXL row serves the CXL item
//!   (a slow hit), and marks it: bit 63 of its count word, PUF's mark (`TieredValue::mark_slow_hit`). A slow hit that
//!   finds the mark -- the item's SECOND slow hit -- queues a copy; `PAPER_ICT_HITS=1` copies on the first.
//! * A copier thread (`PAPER_ICT_THREADS`, default 1; the sampled mode's migration queue, which the fixed mode never
//!   uses) reads the CXL item, makes room (below), copies it into DRAM outside any lock, and installs it under the
//!   shard's write lock if the row still holds the item it copied (same pointer; else the copy is dropped).
//! * Room: the copies' bytes (each its fast charge, P's unit) stay within the budget (`PAPER_ICT_BYTES`, else the gate's
//!   eff: the fast tier less its DRAM metadata). Over it, the copier drops copies chosen by `PAPER_ICT_EVICT`:
//!   `random` (default: a random way of a random line of a random shard), `clock` (a reference bit per way, set by a
//!   DRAM hit; a hand per shard, a shard cursor over the map) or `sampled` (`PAPER_ICT_SAMPLES` ways of one random
//!   shard, default 16: the least recently hit, on a logical clock the fills advance). A full line drops one of its
//!   own four ways the same way (a conflict). Dropping a copy frees DRAM only: the CXL original is untouched, so no
//!   eviction ever writes CXL. The original keeps its mark: its next slow hit copies it again.
//! * Every change to an object drops its copy first, under the same write lock (the copy cache's invalidation points:
//!   an overwrite, a delete, an eviction, a TTL change, a wipe). An overwrite is a new, unmarked CXL item.
//! * The main cache is unchanged: its accounting charges every object once, on CXL; its exact LRU (the fixed mode's
//!   policy worker) evicts over all of them. P is the copies.
//!
//! Counters are per thread (one padded slot each): one per GET hit while on (a copy hit or a slow hit), else per item
//! event. `ICT_STATS` at shutdown; `ICT on:` at start.

use std::{
	cell::Cell,
	sync::{
		OnceLock,
		atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed},
	},
};

use crate::{HashedKey, ObjectMapRef, StatusRef, Tier};

/// Which copy a full table or a full line drops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Evict {
	/// A random way.
	Random,
	/// CLOCK: a reference bit per way, set by a DRAM hit; the hand clears set bits and drops the first clear one.
	Clock,
	/// Sampled LRU: the least recently hit of `samples` ways (a logical clock, advanced by the fills).
	Sampled,
}

impl Evict {
	pub fn name(self) -> &'static str {
		match self {
			Evict::Random => "random",
			Evict::Clock => "clock",
			Evict::Sampled => "sampled",
		}
	}
}

/// The mode's settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
	/// The slow hit that copies: 2 (the second since the item landed; the default) or 1.
	pub hits: u8,
	/// The copies' byte budget (`PAPER_ICT_BYTES`); `None`: the gate's eff.
	pub bytes: Option<u64>,
	pub evict: Evict,
	/// Ways a sampled eviction compares, 2 to 64.
	pub samples: usize,
	/// Copier threads, 1 to 64.
	pub threads: usize,
}

impl Config {
	/// The settings from `get` (the environment, or a test's map): `PAPER_ICT_HITS`, `PAPER_ICT_BYTES`,
	/// `PAPER_ICT_EVICT`, `PAPER_ICT_SAMPLES`, `PAPER_ICT_THREADS`. A value out of range is an error, not a default.
	pub fn parse(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
		let hits = match get("PAPER_ICT_HITS").as_deref().map(str::trim) {
			None | Some("") | Some("2") => 2,
			Some("1") => 1,
			Some(v) => return Err(format!("PAPER_ICT_HITS={v}: 1 or 2")),
		};

		let bytes = match get("PAPER_ICT_BYTES").as_deref().map(str::trim) {
			None | Some("") => None,
			Some(v) => match v.parse::<u64>() {
				Ok(n) if n > 0 => Some(n),
				_ => return Err(format!("PAPER_ICT_BYTES={v}: whole bytes, at least 1")),
			},
		};

		let evict = match get("PAPER_ICT_EVICT").as_deref().map(str::trim) {
			None | Some("") | Some("random") => Evict::Random,
			Some("clock") => Evict::Clock,
			Some("sampled") => Evict::Sampled,
			Some(v) => return Err(format!("PAPER_ICT_EVICT={v}: random, clock or sampled")),
		};

		let samples = match get("PAPER_ICT_SAMPLES").as_deref().map(str::trim) {
			None | Some("") => 16,
			Some(v) => match v.parse::<usize>() {
				Ok(n) if (2..=64).contains(&n) => n,
				_ => return Err(format!("PAPER_ICT_SAMPLES={v}: 2 to 64")),
			},
		};

		let threads = match get("PAPER_ICT_THREADS").as_deref().map(str::trim) {
			None | Some("") => 1,
			Some(v) => match v.parse::<usize>() {
				Ok(n) if (1..=64).contains(&n) => n,
				_ => return Err(format!("PAPER_ICT_THREADS={v}: 1 to 64")),
			},
		};

		Ok(Config { hits, bytes, evict, samples, threads })
	}
}

fn env_on(name: &str) -> bool {
	std::env::var(name).is_ok_and(|v| v.trim() == "1" || v.trim() == "on")
}

/// The settings when the mode is on. Read once.
pub fn config() -> Option<&'static Config> {
	static CONFIG: OnceLock<Option<Config>> = OnceLock::new();

	CONFIG
		.get_or_init(|| {
			if !std::env::var("PAPER_ICT").is_ok_and(|v| v.trim() == "1") {
				return None;
			}

			let why = if !crate::worker_fixed::on() {
				Some("without PAPER_WORKER_FIXED=1 (or with PAPER_SAMPLED=1)")
			} else if !crate::worker_fixed::no_fast_tier() {
				Some("without PAPER_NO_FAST_TIER=1: every object must land on CXL")
			} else if env_on("PAPER_PUF") {
				Some("with PAPER_PUF=1: promote-until-full moves objects; the copy tier copies them")
			} else if !env_on("SPLIT_ALL_CXL") {
				Some("without SPLIT_ALL_CXL=1: the index must be on CXL, the DRAM table holding only copies")
			} else if std::env::var("SPLIT_COPY_CACHE_MB").ok().and_then(|v| v.trim().parse::<f64>().ok()).is_none_or(|mb| mb <= 0.0) {
				Some("without SPLIT_COPY_CACHE_MB=<MiB>: the DRAM copy table's size")
			} else {
				None
			};

			if let Some(why) = why {
				eprintln!("ICT WARNING: PAPER_ICT=1 is ignored {why}");
				return None;
			}

			Some(Config::parse(|name| std::env::var(name).ok()).unwrap_or_else(|e| panic!("ICT: {e}")))
		})
		.as_ref()
}

/// Whether the mode is on. One load after the first call.
#[inline]
pub fn on() -> bool {
	config().is_some()
}

// ---------------------------------------------------------------------------------------------------------------------
// The logical clock the sampled eviction reads: advanced once per TICK_FILLS copies landed.
// ---------------------------------------------------------------------------------------------------------------------

static TICK: AtomicU32 = AtomicU32::new(1);
static TICK_FILLS: AtomicU64 = AtomicU64::new(0);
#[cfg(not(test))]
const TICK_EVERY: u64 = 64;
/// Tests: every fill, so a test of a few hundred fills sees recency.
#[cfg(test)]
const TICK_EVERY: u64 = 1;

/// The clock now (a DRAM hit stamps its way with it). One relaxed load of a line written once per 64 fills.
#[inline]
pub(crate) fn tick() -> u32 {
	TICK.load(Relaxed)
}

fn advance_tick() {
	if TICK_FILLS.fetch_add(1, Relaxed) % TICK_EVERY == TICK_EVERY - 1 {
		TICK.fetch_add(1, Relaxed);
	}
}

// ---------------------------------------------------------------------------------------------------------------------
// Counters: one padded slot per thread (round robin over 64), summed at the dump.
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(crate) enum Stat {
	/// GET hits served by a DRAM copy, and by the CXL item.
	CopyHit,
	SlowHit,
	/// Slow hits that marked an unmarked item (its first).
	Marked,
	/// Slow hits that ask for a copy (found the mark, or any under `PAPER_ICT_HITS=1`).
	Promoting,
	/// Copies queued for the copier, and asks not queued because one for the key's bucket was in flight.
	Queued,
	InFlight,
	/// Copies installed, and their charges.
	Landed,
	LandedBytes,
	/// Copier outcomes that installed nothing: the key gone (or its item not on CXL), a copy already there, the row
	/// replaced while it copied, a value bigger than the whole budget, no room found.
	Gone,
	Already,
	Superseded,
	TooBig,
	NoRoom,
	/// Copies dropped to make room (the budget), and their charges; lines a drop's search read; write locks it took.
	Evicted,
	EvictedBytes,
	EvictProbes,
	EvictLocks,
	/// Copies a full line dropped for a new one (a conflict), and their charges.
	Conflicts,
	ConflictBytes,
	/// Copies dropped because their object changed or went (overwrite, delete, eviction, TTL, wipe), and their charges.
	Invalidated,
	InvalidatedBytes,
}

const NSTATS: usize = 21;
const SLOTS: usize = 64;

#[repr(align(128))]
struct Slot([AtomicU64; NSTATS]);

static COUNTS: [Slot; SLOTS] = [const { Slot([const { AtomicU64::new(0) }; NSTATS]) }; SLOTS];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
	static MY_SLOT: Cell<usize> = const { Cell::new(usize::MAX) };
}

#[inline]
pub(crate) fn add(stat: Stat, n: u64) {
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

pub(crate) fn total(stat: Stat) -> u64 {
	COUNTS.iter().map(|slot| slot.0[stat as usize].load(Relaxed)).sum()
}

// ---------------------------------------------------------------------------------------------------------------------
// The rule.
// ---------------------------------------------------------------------------------------------------------------------

/// A GET hit, served from `tier`: counted, and whether it asks for a copy. Off, no (nothing counted or written). A copy
/// hit asks for nothing. A slow hit under `PAPER_ICT_HITS=2` marks the item (`mark`) and asks when it was already
/// marked; under `PAPER_ICT_HITS=1` every slow hit asks and nothing is marked.
#[inline]
pub(crate) fn on_hit(tier: Tier, mark: impl FnOnce() -> bool) -> bool {
	let Some(cfg) = config() else { return false };

	if tier == Tier::Fast {
		add(Stat::CopyHit, 1);
		return false;
	}

	add(Stat::SlowHit, 1);

	if cfg.hits == 1 || mark() {
		add(Stat::Promoting, 1);
		return true;
	}

	add(Stat::Marked, 1);
	false
}

pub(crate) fn queued() {
	add(Stat::Queued, 1);
}

pub(crate) fn in_flight() {
	add(Stat::InFlight, 1);
}

/// The copies' byte budget: `PAPER_ICT_BYTES`, else the gate's eff.
pub(crate) fn target(status: &StatusRef) -> i64 {
	match config() {
		Some(Config { bytes: Some(bytes), .. }) => *bytes as i64,
		Some(_) => status.effective_fast_capacity() as i64,
		None => 0,
	}
}

/// The most copies one fill drops to make room before it gives up (`NoRoom`).
const MAX_EVICTIONS_PER_FILL: usize = 256;

/// The copier's whole job for `key` (a migration-queue consumer, `tier == Fast`): read the CXL item, make room, copy
/// it into DRAM with no lock held, install it. Whether a copy landed.
pub(crate) fn fill<K: Clone, V>(objects: &ObjectMapRef<K, V>, status: &StatusRef, key: HashedKey) -> bool {
	let Some(cfg) = config() else { return false };

	fill_with(objects, key, target(status), cfg)
}

/// [`fill`] against an explicit budget and settings (the map tests run the mode without the environment).
pub(crate) fn fill_with<K: Clone, V>(
	objects: &crate::tiered_object_map::TieredObjectMap<K, V>,
	key: HashedKey,
	target: i64,
	cfg: &Config,
) -> bool {
	use crate::tiered_object_map::{IctInstall, IctSource};

	let source = match objects.ict_source(key) {
		IctSource::Slow(value) => value,
		IctSource::Gone => {
			add(Stat::Gone, 1);
			return false;
		},
		IctSource::Copied => {
			add(Stat::Already, 1);
			return false;
		},
	};

	let charge = source.fast_charge() as i64;

	if charge > target {
		add(Stat::TooBig, 1);
		return false;
	}

	let mut dropped = 0;

	while objects.ict_bytes() + charge > target {
		if dropped == MAX_EVICTIONS_PER_FILL {
			add(Stat::NoRoom, 1);
			return false;
		}

		objects.ict_evict_one(cfg);
		dropped += 1;
	}

	// The copy: a new DRAM item (P charged by its construction), built with no lock held.
	let copy = source.migrated_to(Tier::Fast);

	match objects.ict_install(key, &source, copy, cfg) {
		IctInstall::Installed => {
			add(Stat::Landed, 1);
			add(Stat::LandedBytes, charge as u64);
			advance_tick();
			true
		},

		IctInstall::Gone => {
			add(Stat::Gone, 1);
			false
		},

		IctInstall::Superseded => {
			add(Stat::Superseded, 1);
			false
		},

		IctInstall::Already => {
			add(Stat::Already, 1);
			false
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

	let mark = match cfg!(feature = "fused_thin") {
		true => "bit 63 of the item's count word",
		false => "NONE (no fused_thin: every slow hit counts as a repeat)",
	};

	let budget = match cfg.bytes {
		Some(bytes) => format!("an explicit {bytes} B of copies (PAPER_ICT_BYTES)"),
		None => "eff (the fast tier less its DRAM metadata, as the gate publishes it)".to_string(),
	};

	eprintln!(
		"ICT on: inclusive copy tier: every object and every index row on CXL; DRAM holds copies of items, found by the copy table (SPLIT_COPY_CACHE_MB); a key is copied on its {which} slow hit since it landed (mark: {mark}) by {} copier thread(s); copies within {budget}; full: drop a copy by {} (no CXL write); fast tier {fast_capacity} B; hits={} bytes={} evict={} samples={} threads={}",
		cfg.threads,
		cfg.evict.name(),
		cfg.hits,
		cfg.bytes.map_or("-".to_string(), |b| b.to_string()),
		cfg.evict.name(),
		cfg.samples,
		cfg.threads,
	);
}

/// `ICT_STATS`, at the policy worker's shutdown: the counters, the copy table now (lines, ways, valid ways, its DRAM
/// bytes, the copies' bytes) and P.
pub(crate) fn dump<K, V>(objects: &crate::tiered_object_map::TieredObjectMap<K, V>, status: &StatusRef) {
	let Some(cfg) = config() else { return };
	let table = objects.ict_table();
	let (copy, slow) = (total(Stat::CopyHit), total(Stat::SlowHit));

	eprintln!(
		"ICT_STATS hits={} bytes={} evict={} samples={} threads={} target={} copy_hits={copy} slow_hits={slow} copy_hit_share={:.4} marked={} promoting={} queued={} in_flight={} landed={} landed_bytes={} gone={} already={} superseded={} too_big={} no_room={} evicted={} evicted_bytes={} evict_probes={} evict_locks={} conflicts={} conflict_bytes={} invalidated={} invalidated_bytes={} lines={} ways={} valid={} table_bytes={} copy_bytes={} p_end={}",
		cfg.hits,
		cfg.bytes.map_or("-".to_string(), |b| b.to_string()),
		cfg.evict.name(),
		cfg.samples,
		cfg.threads,
		target(status),
		if copy + slow == 0 { 0.0 } else { copy as f64 / (copy + slow) as f64 },
		total(Stat::Marked),
		total(Stat::Promoting),
		total(Stat::Queued),
		total(Stat::InFlight),
		total(Stat::Landed),
		total(Stat::LandedBytes),
		total(Stat::Gone),
		total(Stat::Already),
		total(Stat::Superseded),
		total(Stat::TooBig),
		total(Stat::NoRoom),
		total(Stat::Evicted),
		total(Stat::EvictedBytes),
		total(Stat::EvictProbes),
		total(Stat::EvictLocks),
		total(Stat::Conflicts),
		total(Stat::ConflictBytes),
		total(Stat::Invalidated),
		total(Stat::InvalidatedBytes),
		table.lines,
		table.ways,
		table.valid,
		table.table_bytes,
		table.copy_bytes,
		crate::phys::fast_bytes_signed(),
	);
}

#[cfg(test)]
mod tests {
	use super::*;

	use std::collections::HashMap;

	use crate::{
		CacheTierSize, PaperCache, PaperPolicy, TieredBuffer, TieredValue,
		object::Object,
		tiered_object_map::{SplitConfig, TieredObjectMap},
	};

	use Tier::{Fast, Slow};

	fn parse(pairs: &[(&str, &str)]) -> Result<Config, String> {
		let map: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();

		Config::parse(|name| map.get(name).cloned())
	}

	#[test]
	fn the_defaults_are_the_second_hit_eff_random_and_one_thread() {
		assert_eq!(parse(&[]), Ok(Config { hits: 2, bytes: None, evict: Evict::Random, samples: 16, threads: 1 }));
	}

	#[test]
	fn every_setting_is_read() {
		let cfg = parse(&[
			("PAPER_ICT_HITS", "1"),
			("PAPER_ICT_BYTES", "123456"),
			("PAPER_ICT_EVICT", "sampled"),
			("PAPER_ICT_SAMPLES", "8"),
			("PAPER_ICT_THREADS", "3"),
		]);

		assert_eq!(cfg, Ok(Config { hits: 1, bytes: Some(123456), evict: Evict::Sampled, samples: 8, threads: 3 }));
		assert_eq!(parse(&[("PAPER_ICT_EVICT", "clock")]).map(|c| c.evict), Ok(Evict::Clock));
	}

	#[test]
	fn a_value_out_of_range_is_an_error() {
		for (name, value) in [
			("PAPER_ICT_HITS", "3"),
			("PAPER_ICT_HITS", "0"),
			("PAPER_ICT_BYTES", "0"),
			("PAPER_ICT_BYTES", "1GiB"),
			("PAPER_ICT_EVICT", "lru"),
			("PAPER_ICT_SAMPLES", "1"),
			("PAPER_ICT_SAMPLES", "65"),
			("PAPER_ICT_THREADS", "0"),
			("PAPER_ICT_THREADS", "65"),
		] {
			assert!(parse(&[(name, value)]).is_err(), "{name}={value} was accepted");
		}
	}

	// -----------------------------------------------------------------------------------------------------------------
	// The map in the mode, built explicitly (`TieredObjectMap::with_config_ict`): no environment needed. Each test owns
	// its map, so the copies' bytes (`ict_bytes`) are exact; the counters and P are process-wide and not asserted.
	// -----------------------------------------------------------------------------------------------------------------

	type Map = TieredObjectMap<u64, TieredBuffer>;

	fn all_cxl() -> SplitConfig {
		SplitConfig { all_cxl: true, ..SplitConfig::ORIGINAL }
	}

	/// A map of 2 shards whose copy table has `lines` lines a shard.
	fn map(lines: u64) -> Map {
		Map::with_config_ict(2, all_cxl(), lines * 64 * 2)
	}

	fn cfg(evict: Evict) -> Config {
		Config { hits: 2, bytes: None, evict, samples: 4, threads: 1 }
	}

	fn value_of(key: u64, version: u8, len: usize) -> Vec<u8> {
		let mut v = vec![version; len.max(9)];
		v[..8].copy_from_slice(&key.to_le_bytes());
		v
	}

	fn put(map: &Map, key: u64, bytes: &[u8]) {
		map.insert(key, Object::new_in(key, bytes, Slow, None));
	}

	/// What a GET reads: the tier it is served from and the bytes.
	fn read(map: &Map, key: u64) -> Option<(Tier, Vec<u8>)> {
		map.get_read_ref(&key).map(|object| (object.value().tier(), object.bytes().to_vec()))
	}

	fn charge(map: &Map, key: u64) -> i64 {
		map.get_ref(&key).map_or(0, |object| object.value().fast_charge() as i64)
	}

	const BIG: i64 = 1 << 40;

	#[test]
	fn a_copy_serves_the_read_and_the_row_stays_on_cxl() {
		let map = map(16);
		let a = value_of(7, 1, 300);

		put(&map, 7, &a);
		assert_eq!(read(&map, 7), Some((Slow, a.clone())), "no copy yet: the CXL item");
		assert!(fill_with(&map, 7, BIG, &cfg(Evict::Random)), "the copy lands");
		assert!(map.ict_has_copy(7));
		assert_eq!(read(&map, 7), Some((Fast, a.clone())), "the DRAM copy serves");
		assert_eq!(map.get_ref(&7).map(|o| o.value().tier()), Some(Slow), "the row still holds the CXL item");
		assert_eq!(map.ict_bytes(), charge(&map, 7), "the copy's charge is counted");
		assert!(!fill_with(&map, 7, BIG, &cfg(Evict::Random)), "a second fill finds the copy");
		assert_eq!(map.ict_table().valid, 1);
	}

	#[test]
	fn an_overwrite_a_delete_and_a_mutable_borrow_drop_the_copy() {
		let map = map(16);

		for key in [1u64, 2, 3] {
			put(&map, key, &value_of(key, 1, 200));
			assert!(fill_with(&map, key, BIG, &cfg(Evict::Random)));
		}

		assert_eq!(map.ict_table().valid, 3);

		let b = value_of(1, 2, 250);
		put(&map, 1, &b);
		assert!(!map.ict_has_copy(1), "the overwrite dropped key 1's copy");
		assert_eq!(read(&map, 1), Some((Slow, b)), "the new item, from CXL");

		assert!(map.take_if(&2, |_| true).is_some());
		assert!(!map.ict_has_copy(2), "the delete dropped key 2's copy");
		assert_eq!(read(&map, 2), None);

		drop(map.get_mut_ref(&3));
		assert!(!map.ict_has_copy(3), "a mutable borrow (a TTL change) dropped key 3's copy");
		assert_eq!(map.ict_bytes(), 0, "every copy's charge given back");
		assert_eq!(map.ict_table().valid, 0);
	}

	#[test]
	fn a_row_replaced_during_the_copy_is_not_copied() {
		let map = map(16);

		put(&map, 5, &value_of(5, 1, 100));

		let crate::tiered_object_map::IctSource::Slow(source) = map.ict_source(5) else { panic!("a slow source") };
		let copy = source.migrated_to(Fast);

		put(&map, 5, &value_of(5, 2, 100));

		assert!(matches!(map.ict_install(5, &source, copy, &cfg(Evict::Random)), crate::tiered_object_map::IctInstall::Superseded));
		assert!(!map.ict_has_copy(5));
		assert_eq!(map.ict_bytes(), 0);
	}

	/// 64 keys into one shard's worth of 4 lines x 4 ways at a budget of ~8 copies: the copies' bytes never pass the
	/// budget, every read serves the right bytes, and drops happen -- under each eviction rule.
	fn the_budget_holds(evict: Evict) {
		let map = map(4);
		let c = cfg(evict);
		let len = 500;
		let one = {
			put(&map, 0, &value_of(0, 1, len));
			charge(&map, 0)
		};
		let target = one * 8;

		for key in 0..64u64 {
			put(&map, key, &value_of(key, 1, len));
		}

		for round in 0..3 {
			for key in 0..64u64 {
				let _ = fill_with(&map, key, target, &c);
				assert!(map.ict_bytes() <= target, "{evict:?} round {round}: {} over {target}", map.ict_bytes());

				// Hit a few keys so CLOCK and the sampled clock see some recency.
				for hot in 0..4u64 {
					let _ = read(&map, hot);
				}
			}
		}

		let table = map.ict_table();

		assert!(table.valid >= 1 && table.valid <= 8, "{evict:?}: {} copies", table.valid);
		assert_eq!(table.copy_bytes, map.ict_bytes());

		for key in 0..64u64 {
			assert_eq!(read(&map, key).map(|(_, bytes)| bytes), Some(value_of(key, 1, len)), "{evict:?} key {key}");
		}
	}

	#[test]
	fn the_budget_holds_under_random() {
		the_budget_holds(Evict::Random);
	}

	#[test]
	fn the_budget_holds_under_clock() {
		the_budget_holds(Evict::Clock);
	}

	#[test]
	fn the_budget_holds_under_sampled() {
		the_budget_holds(Evict::Sampled);
	}

	/// CLOCK and sampled LRU keep the keys that are hit: 4 hot keys hit between every fill survive a stream of 200 cold
	/// copies through a budget of 8 (random keeps them only by luck, so it is not asked).
	fn recency_keeps_the_hot_keys(evict: Evict) {
		let map = map(64);
		let c = Config { samples: 16, ..cfg(evict) };
		let len = 300;

		// Key 0 is the empty way's key (never copied): keys from 1.
		for key in 1..205u64 {
			put(&map, key, &value_of(key, 1, len));
		}

		let target = charge(&map, 1) * 8;

		for hot in 1..5u64 {
			assert!(fill_with(&map, hot, target, &c));
		}

		for cold in 5..205u64 {
			let _ = fill_with(&map, cold, target, &c);

			for hot in 1..5u64 {
				assert_eq!(read(&map, hot).map(|(_, b)| b), Some(value_of(hot, 1, len)));
			}
		}

		let kept = (1..5u64).filter(|&hot| map.ict_has_copy(hot)).count();

		assert!(kept >= 3, "{evict:?} kept {kept} of 4 hot copies");
	}

	#[test]
	fn clock_keeps_the_hot_keys() {
		recency_keeps_the_hot_keys(Evict::Clock);
	}

	#[test]
	fn sampled_keeps_the_hot_keys() {
		recency_keeps_the_hot_keys(Evict::Sampled);
	}

	#[test]
	fn a_full_line_drops_one_of_its_own_ways() {
		// One line a shard: the fifth copy into a shard must displace one.
		let map = map(1);
		let c = cfg(Evict::Random);
		let mut keys = Vec::new();

		// 5 keys of one shard (2 shards: the shard is the hash's top bits below the tag).
		let mut key = 1u64;

		while keys.len() < 5 {
			if map.shard_of(key) == 0 {
				keys.push(key);
			}

			key += 1;
		}

		for &key in &keys {
			put(&map, key, &value_of(key, 1, 64));
			assert!(fill_with(&map, key, BIG, &c));
		}

		let copied = keys.iter().filter(|&&key| map.ict_has_copy(key)).count();

		assert_eq!(copied, 4, "four ways");
		assert!(map.ict_has_copy(keys[4]), "the newest copy is in");
		assert_eq!(map.ict_bytes(), keys.iter().filter(|&&key| map.ict_has_copy(key)).map(|&key| charge(&map, key)).sum::<i64>());
	}

	#[test]
	fn a_reader_holding_a_dropped_copy_keeps_its_bytes() {
		let map = map(16);
		let a = value_of(9, 3, 4096);

		put(&map, 9, &a);
		assert!(fill_with(&map, 9, BIG, &cfg(Evict::Random)));

		let held: TieredValue<u64> = map.get_read_ref(&9).map(|object| object.snapshot()).expect("a hit");

		assert_eq!(held.tier(), Fast);
		put(&map, 9, &value_of(9, 4, 4096));
		assert!(!map.ict_has_copy(9));
		assert_eq!(held.bytes(), &a[..], "the snapshot outlives the copy's drop");
	}

	#[test]
	fn a_wipe_and_the_maps_drop_free_every_copy() {
		let map = map(16);

		for key in 0..20u64 {
			put(&map, key, &value_of(key, 1, 128));
			let _ = fill_with(&map, key, BIG, &cfg(Evict::Random));
		}

		assert!(map.ict_table().valid > 0);
		map.clear_counted(|_| 0);
		assert_eq!(map.ict_bytes(), 0);
		assert_eq!(map.ict_table().valid, 0);

		for key in 0..20u64 {
			put(&map, key, &value_of(key, 1, 128));
			let _ = fill_with(&map, key, BIG, &cfg(Evict::Random));
		}

		let bytes = map.ict_bytes_handle();

		assert!(bytes.load(Relaxed) > 0);
		drop(map);
		assert_eq!(bytes.load(Relaxed), 0, "the map's drop gave every copy back");
	}

	/// Readers check every value they read is the key's (the key in its first 8 bytes, one version's byte after), while
	/// writers overwrite and delete and a copier fills and drops at a budget of a few copies: no torn or foreign value,
	/// under each rule.
	fn stress(evict: Evict) {
		use std::sync::{
			Arc,
			atomic::{AtomicBool, Ordering},
		};

		let map = Arc::new(map(2));
		let stop = Arc::new(AtomicBool::new(false));
		let keys = 32u64;
		let len = 256;

		for key in 0..keys {
			put(&map, key, &value_of(key, 0, len));
		}

		let target = charge(&map, 0) * 6;
		let mut handles = Vec::new();

		for r in 0..4u64 {
			let (map, stop) = (map.clone(), stop.clone());

			handles.push(std::thread::spawn(move || {
				let mut seen = [0u64; 2];
				let mut i = r;

				while !stop.load(Ordering::Relaxed) {
					let key = i % keys;
					i = i.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407) >> 7;

					if let Some(object) = map.get_read_ref(&key) {
						let bytes = object.bytes();

						assert_eq!(&bytes[..8], &key.to_le_bytes(), "key {key}: a foreign value");
						assert!(bytes[8..].iter().all(|b| *b == bytes[8]), "key {key}: a torn value");
						seen[(object.value().tier() == Fast) as usize] += 1;
					}
				}

				seen
			}));
		}

		{
			let (map, stop) = (map.clone(), stop.clone());

			handles.push(std::thread::spawn(move || {
				let mut v = 1u8;

				while !stop.load(Ordering::Relaxed) {
					for key in (0..keys).step_by(3) {
						put(&map, key, &value_of(key, v, len));
					}

					let _ = map.take_if(&(u64::from(v) % keys), |_| true);
					put(&map, u64::from(v) % keys, &value_of(u64::from(v) % keys, v, len));
					v = v.wrapping_add(1);
					std::thread::yield_now();
				}

				[0, 0]
			}));
		}

		{
			let (map, stop) = (map.clone(), stop.clone());
			let c = cfg(evict);

			handles.push(std::thread::spawn(move || {
				let mut landed = 0u64;

				while !stop.load(Ordering::Relaxed) {
					for key in 0..keys {
						landed += u64::from(fill_with(&map, key, target, &c));
						// One copier: only it adds, and it adds only within the budget.
						assert!(map.ict_bytes() <= target, "{evict:?}: {} over {target}", map.ict_bytes());
					}
				}

				[landed, 0]
			}));
		}

		std::thread::sleep(std::time::Duration::from_millis(1500));
		stop.store(true, Ordering::Relaxed);

		let results: Vec<[u64; 2]> = handles.into_iter().map(|h| h.join().expect("a thread panicked")).collect();
		let fast_reads: u64 = results[..4].iter().map(|s| s[1]).sum();
		let landed = results[5][0];

		assert!(landed > 0, "{evict:?}: no copy landed");
		assert!(fast_reads > 0, "{evict:?}: no read served from a copy");
		assert!(map.ict_bytes() <= target, "{evict:?}: {} over {target} at rest", map.ict_bytes());
		assert_eq!(map.ict_table().copy_bytes, map.ict_bytes(), "{evict:?}: the counter and the table agree");
	}

	#[test]
	fn stress_random() {
		stress(Evict::Random);
	}

	#[test]
	fn stress_clock() {
		stress(Evict::Clock);
	}

	#[test]
	fn stress_sampled() {
		stress(Evict::Sampled);
	}

	// -----------------------------------------------------------------------------------------------------------------
	// Through a real cache. These need the mode on, so they run only as their own process with PAPER_WORKER_FIXED=1
	// PAPER_NO_FAST_TIER=1 SPLIT_ALL_CXL=1 SPLIT_COPY_CACHE_MB=1 PAPER_ICT=1 (ict_build.sh, one test per process: the
	// mode and its counters are process-global); in any other run they print ICT E2E SKIPPED and pass.
	// -----------------------------------------------------------------------------------------------------------------

	type Cache = PaperCache<u64, TieredBuffer>;

	fn mode() -> Option<&'static Config> {
		let cfg = config();

		if cfg.is_none() {
			eprintln!("ICT E2E SKIPPED: the mode is off (PAPER_WORKER_FIXED=1 PAPER_NO_FAST_TIER=1 SPLIT_ALL_CXL=1 SPLIT_COPY_CACHE_MB=1 PAPER_ICT=1)");
		}

		cfg
	}

	fn cache(fast: u64) -> Cache {
		PaperCache::<u64, TieredBuffer>::new(64 << 20, CacheTierSize::Bytes(fast), PaperPolicy::LruCompactHybrid)
			.expect("a cache")
	}

	fn settle(cache: &Cache) {
		if let Some(queue) = cache.sampled_promoter.get() {
			queue.flush();
		}
	}

	fn hit(cache: &Cache, key: u64, value: &[u8]) {
		assert_eq!(cache.get(&key).expect("a hit"), value, "key {key}");
		settle(cache);
	}

	fn copied(cache: &Cache, key: u64) -> bool {
		cache.objects.ict_has_copy(cache.hash_key(&key))
	}

	/// New objects land on CXL; the hits before the copying one copy nothing; the copying one leaves the row on CXL and
	/// a DRAM copy that serves the next GET; a key hit once less is not copied.
	#[test]
	fn e2e_the_copying_hit_is_the_configured_one() {
		let Some(cfg) = mode() else { return };
		let cache = cache(16 << 20);
		let (a, b) = (vec![7u8; 1000], vec![9u8; 1000]);

		cache.set(1, &a, None).expect("a set");
		cache.set(2, &b, None).expect("a set");
		assert_eq!((cache.tier_of(&1), cache.tier_of(&2)), (Some(Slow), Some(Slow)), "new objects land slow");

		for _ in 1..cfg.hits {
			hit(&cache, 1, &a);
			hit(&cache, 2, &b);
		}

		assert!(!copied(&cache, 1) && !copied(&cache, 2), "no copy before hit {}", cfg.hits);

		let (copy_hits, landed) = (total(Stat::CopyHit), total(Stat::Landed));

		hit(&cache, 1, &a);
		assert!(copied(&cache, 1), "hit {} copies", cfg.hits);
		assert!(!copied(&cache, 2), "a key hit {} times is not copied", cfg.hits - 1);
		assert_eq!(cache.tier_of(&1), Some(Slow), "the row keeps the CXL item");
		assert_eq!(total(Stat::Landed), landed + 1);

		hit(&cache, 1, &a);
		assert_eq!(total(Stat::CopyHit), copy_hits + 1, "the next GET is served by the copy");
		assert_eq!(cache.hybrid_stats().promotions, 0, "a copy is not a promotion");
		assert_eq!(cache.hybrid_stats().demotions, 0);
	}

	/// An overwrite drops the copy and is a new, unmarked item: it needs its own copying hits.
	#[test]
	fn e2e_an_overwrite_drops_the_copy_and_starts_over() {
		let Some(cfg) = mode() else { return };
		let cache = cache(16 << 20);
		let (a, b) = (vec![1u8; 500], vec![2u8; 600]);

		cache.set(5, &a, None).expect("a set");

		for _ in 0..cfg.hits {
			hit(&cache, 5, &a);
		}

		assert!(copied(&cache, 5));

		cache.set(5, &b, None).expect("an overwrite");
		assert!(!copied(&cache, 5), "the overwrite dropped the copy");

		for _ in 1..cfg.hits {
			hit(&cache, 5, &b);
		}

		assert!(!copied(&cache, 5), "the old item's mark is not the new one's");
		hit(&cache, 5, &b);
		assert!(copied(&cache, 5), "the new item's own copying hit");
		hit(&cache, 5, &b);
	}

	/// 256 keys of 16 KiB (4 MiB) against a 1 MiB budget (`PAPER_ICT_BYTES=1048576` in ict_build.sh): copies land and
	/// drop, their bytes never pass the budget, every GET returns its key's bytes, and nothing is ever demoted.
	#[test]
	fn e2e_the_budget_holds_and_every_value_is_right() {
		let Some(cfg) = mode() else { return };
		let budget = cfg.bytes.expect("run with PAPER_ICT_BYTES") as i64;
		let cache = cache(16 << 20);
		let n: u64 = 256;
		let value = |key: u64| {
			let mut v = vec![(key % 251) as u8; 16 << 10];
			v[..8].copy_from_slice(&key.to_le_bytes());
			v
		};

		for key in 0..n {
			cache.set(key, &value(key), None).expect("a set");
		}

		for round in 0..3 {
			for key in 0..n {
				for _ in 0..cfg.hits {
					hit(&cache, key, &value(key));
				}

				assert!(cache.objects.ict_bytes() <= budget, "round {round} key {key}: {} > {budget}", cache.objects.ict_bytes());
			}
		}

		assert!(total(Stat::Landed) > 64, "copies landed: {}", total(Stat::Landed));
		assert!(total(Stat::Evicted) + total(Stat::Conflicts) > 0, "copies dropped");
		assert!(total(Stat::CopyHit) > 0);
		assert_eq!(cache.hybrid_stats().demotions, 0);
		assert_eq!(cache.hybrid_stats().promotions, 0);

		for key in 0..n {
			assert_eq!(cache.get(&key).expect("a hit"), value(key));
		}
	}
}
