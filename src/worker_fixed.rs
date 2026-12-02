/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, wf): FIXED PLACEMENT + POLICY-WORKER EVICTION. Off unless `PAPER_WORKER_FIXED=1`, and off
//! while `PAPER_SAMPLED=1` (the sampled mode runs as it is; a warning says this one is ignored).
//!
//! A set is placed by static placement's rule (`PaperCache::sampled_fixed_tier`'s, `fits_fast` here): a value the
//! design would build fast is built fast while the fast tier's physical value bytes plus it are within
//! `fast_frac x eff` (`FAST_TIER_DRAIN_TARGET`, else 0.85; eff the published effective capacity, the whole tier while
//! none is published -- the folded P first, then the exact one), else it is built slow. It never waits on the byte
//! gate: its admission carries no reservation, as the sampled mode's does.
//!
//! Nothing ever moves. The policy worker starts no migration consumers and gives its stack an unlimited fast budget
//! (`UNLIMITED`), so the stack books every key fast, never settles and queues no move; whatever a drain would still
//! carry, and what the events observed for the reconcile and the heal, are dropped unapplied -- no placement probe,
//! no corrective, no retry of declined promotions (counted in `moves_dropped`, which stays 0 for the LRU stack).
//!
//! Evictions are the policy worker's, as in the original design: the stack hears every GET hit, SET and DEL the cache
//! already sends, and the eviction pass erases its victims while the cache is over its limit (0.98 x max_size by
//! default). With `lru-compact-hybrid` the stack is ONE recency queue over every key, whatever tier its bytes are in,
//! and the victim is its tail: exact LRU over both tiers. Here the pass never takes the random `erase(None)` fallback
//! and fast-served hits are never shed (`PAPER_WORKER_SHED_EVENTS`): either would break that order.
//!
//! The stack's own tier gauges mean nothing here (it books every key fast) and are published as 0, as the sampled
//! mode's empty stack leaves them. The physical split: P (`phys_fast_bytes`), SPLITSTATS' rows (fast objects
//! `fast_rows - warm_rows`, slow ones `warm_rows + slow_rows`) and `WORKER_FIXED_STATS`.

use std::{cell::Cell, sync::OnceLock};

use crate::{CacheSize, PaperPolicy, Tier};

/// The stack's fast budget in this mode: never reached, and small enough that no design's arithmetic on it overflows.
pub(crate) const UNLIMITED: CacheSize = 1 << 56;

/// Whether the mode is on: `PAPER_WORKER_FIXED=1` and the sampled mode off. One load after the first call.
#[inline]
pub fn on() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();

	*ON.get_or_init(|| {
		if !std::env::var("PAPER_WORKER_FIXED").is_ok_and(|v| v.trim() == "1") {
			return false;
		}

		if crate::sampled::on() {
			eprintln!("WORKER FIXED WARNING: PAPER_WORKER_FIXED=1 is ignored while PAPER_SAMPLED=1: the sampled mode runs as it is");
			return false;
		}

		true
	})
}

/// nft: `PAPER_NO_FAST_TIER=1`: no fast tier -- every value is built slow, whatever the design or the room says.
/// Read once.
pub(crate) fn no_fast_tier() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();

	*ON.get_or_init(|| std::env::var("PAPER_NO_FAST_TIER").is_ok_and(|v| v.trim() == "1"))
}

/// The fast tier's value target as a share of eff: `FAST_TIER_DRAIN_TARGET` in (0, 1], else 0.85 (the sampled mode's
/// `fast_frac` without its own variable). Read once.
pub(crate) fn fast_frac() -> f64 {
	static F: OnceLock<f64> = OnceLock::new();

	*F.get_or_init(|| {
		std::env::var("FAST_TIER_DRAIN_TARGET")
			.ok()
			.and_then(|v| v.trim().parse::<f64>().ok())
			.filter(|f| *f > 0.0 && *f <= 1.0)
			.unwrap_or(0.85)
	})
}

/// SCRATCH (bp-promoload, pux): an explicit cap in bytes on the fast tier's value bytes (`PAPER_WORKER_FIXED_BYTES`,
/// whole bytes, at least 1), on top of `fast_frac x eff`: a set is built fast only while P + v is within both. Unset:
/// no cap, the mode as before. For a DRAM budget that still holds at the end of a run, when the index and the LRU
/// list keep growing after the fast tier filled: the cap = the fast tier less their size at the end. Read once.
pub(crate) fn fast_bytes_cap() -> Option<i64> {
	static CAP: OnceLock<Option<i64>> = OnceLock::new();

	*CAP.get_or_init(|| match std::env::var("PAPER_WORKER_FIXED_BYTES") {
		Err(_) => None,
		Ok(v) if v.trim().is_empty() => None,
		Ok(v) => match v.trim().parse::<i64>() {
			Ok(n) if n > 0 => Some(n),
			_ => panic!("PAPER_WORKER_FIXED_BYTES={v}: whole bytes, at least 1"),
		},
	})
}

/// SCRATCH (bp-promoload, pux): an explicit cap on eff, the published fast value budget (`PAPER_EFF_CAP_BYTES`, whole
/// bytes, at least 1): `PolicyWorker::publish_gate` publishes min(F - M, cap). Any mode, not only this one. Unset:
/// eff as before. Read once; the first read prints the `EFFCAP on:` line.
pub(crate) fn eff_cap() -> Option<CacheSize> {
	static CAP: OnceLock<Option<CacheSize>> = OnceLock::new();

	*CAP.get_or_init(|| {
		let cap = match std::env::var("PAPER_EFF_CAP_BYTES") {
			Err(_) => None,
			Ok(v) if v.trim().is_empty() => None,
			Ok(v) => match v.trim().parse::<CacheSize>() {
				Ok(n) if n > 0 => Some(n),
				_ => panic!("PAPER_EFF_CAP_BYTES={v}: whole bytes, at least 1"),
			},
		};

		if let Some(cap) = cap {
			eprintln!("EFFCAP on: eff = min(F - M, {cap} B) (PAPER_EFF_CAP_BYTES): the moving stacks' budget, the byte gate, worker-fixed placement and PUF's eff budget get at most {cap} B of fast values");
		}

		cap
	})
}

/// Static placement's rule, `sampled_fixed_tier`'s: whether a value of `value` bytes the design would build fast is
/// built fast -- the fast tier's value bytes plus it within `fast_frac x eff`, eff the published `eff` or, while none
/// is (0), the `whole` tier; the folded P (`approx`) first, the exact one (`exact`) only when that is over.
pub(crate) fn fits_fast(
	eff: u64,
	whole: u64,
	fast_frac: f64,
	value: i64,
	approx: impl FnOnce() -> i64,
	exact: impl FnOnce() -> i64,
) -> bool {
	let eff = match eff {
		0 => whole,
		eff => eff,
	};
	let target = (eff as f64 * fast_frac) as i64;

	// pux: the explicit cap, when set (`fast_bytes_cap`).
	let target = match fast_bytes_cap() {
		Some(cap) => target.min(cap),
		None => target,
	};

	approx() + value <= target || exact() + value <= target
}

/// The startup line, once per cache (the policy worker's construction), and what the settings do not cover.
pub(crate) fn announce(policy: PaperPolicy, eviction: &str, read_rings: bool) {
	let order = match policy {
		PaperPolicy::LruCompactHybrid => "exact LRU over both tiers (one recency queue, the victim its tail)",
		PaperPolicy::FifoCompactHybrid => "FIFO over both tiers (one insertion queue)",
		PaperPolicy::ClockCompactHybrid => "CLOCK over both tiers (one queue)",
		_ => "the design's own victims",
	};
	let warm = std::env::var("SPLIT_WARM_ROWS").unwrap_or_else(|_| "unset".to_string());
	let total_gate = if crate::total_gate::config().on { "on" } else { "off" };

	eprintln!(
		"WORKER FIXED on: policy={policy} placement=static fast_frac={} (built fast while P + v <= fast_frac x eff, else slow; no byte gate, no reservation) moves=none (no migration consumers; stack fast budget unlimited; drains, correctives, heals and retries dropped) evictions=policy worker, {order}; {eviction} fallback=off shed=off warm_rows={warm} total_gate={total_gate} no_fast_tier={}",
		fast_frac(),
		no_fast_tier(),
	);

	if let Some(cap) = fast_bytes_cap() {
		eprintln!("WORKER FIXED BYTES on: a value is built fast only while P + v <= min(fast_frac x eff, {cap} B) (PAPER_WORKER_FIXED_BYTES)");

		if no_fast_tier() {
			eprintln!("WORKER FIXED WARNING: PAPER_WORKER_FIXED_BYTES does nothing with PAPER_NO_FAST_TIER=1: every value is built slow");
		}
	}

	if !matches!(policy, PaperPolicy::LruCompactHybrid | PaperPolicy::FifoCompactHybrid | PaperPolicy::ClockCompactHybrid) {
		eprintln!("WORKER FIXED WARNING: {policy} is not one queue over both tiers: its victims follow that design, and every move it decides is dropped");
	}

	if read_rings {
		eprintln!("WORKER FIXED WARNING: the read rings (PAPER_READ_RING) are lossy: the stack's order is not exact");
	}
}

/// What the mode did on one policy worker (that thread's own, so plain cells), for `WORKER_FIXED_STATS`.
#[derive(Default)]
pub(crate) struct Stats {
	/// `Set`s the worker linked, by where the value was built: fast; slow by the rule (or by the design's own
	/// re-set rule, FIFO's and CLOCK's); slow for being larger than an empty fast tier.
	pub(crate) sets_fast: Cell<u64>,
	pub(crate) sets_slow: Cell<u64>,
	pub(crate) sets_structural: Cell<u64>,

	/// Victims the eviction pass erased, by the tier their bytes were in; and victims the map no longer held.
	pub(crate) evicted_fast: Cell<u64>,
	pub(crate) evicted_slow: Cell<u64>,
	pub(crate) missed: Cell<u64>,

	/// Moves a drain carried, dropped unapplied (0 for the single-queue stacks, whose budget is never reached).
	pub(crate) moves_dropped: Cell<u64>,
}

impl Stats {
	fn add(cell: &Cell<u64>, n: u64) {
		cell.set(cell.get() + n);
	}

	pub(crate) fn set(&self, built: Tier, structural: bool) {
		match (built, structural) {
			(Tier::Fast, _) => Self::add(&self.sets_fast, 1),
			(Tier::Slow, false) => Self::add(&self.sets_slow, 1),
			(Tier::Slow, true) => Self::add(&self.sets_structural, 1),
		}
	}

	pub(crate) fn evicted(&self, tier: Tier) {
		match tier {
			Tier::Fast => Self::add(&self.evicted_fast, 1),
			Tier::Slow => Self::add(&self.evicted_slow, 1),
		}
	}

	pub(crate) fn missed(&self) {
		Self::add(&self.missed, 1);
	}

	pub(crate) fn dropped(&self, moves: u64) {
		Self::add(&self.moves_dropped, moves);
	}

	/// `WORKER_FIXED_STATS`, with the stack's and the map's object counts.
	pub(crate) fn line(&self, stack_len: usize, map_len: u64) -> String {
		let sets = self.sets_fast.get() + self.sets_slow.get() + self.sets_structural.get();
		let evicted = self.evicted_fast.get() + self.evicted_slow.get();

		format!(
			"WORKER_FIXED_STATS sets={sets} sets_fast={} sets_slow={} sets_structural={} evicted={evicted} evicted_fast={} evicted_slow={} evict_missed={} moves_dropped={} stack_len={stack_len} map_len={map_len}",
			self.sets_fast.get(),
			self.sets_slow.get(),
			self.sets_structural.get(),
			self.evicted_fast.get(),
			self.evicted_slow.get(),
			self.missed.get(),
			self.moves_dropped.get(),
		)
	}
}
