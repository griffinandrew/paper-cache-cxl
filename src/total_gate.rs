/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, lx): the TOTAL-SIZE THROTTLE and the EVICTION-CALL CAP. Both are off unless asked for.
//!
//! `PAPER_TOTAL_GATE=1`: before its admission (`begin_set_until`), a set waits while the cache's `used_size` plus
//! the new object's charge (its base size plus the policy's per-object overhead) is above `max_size`, whatever tier
//! it would be built in. The byte gate holds only sets built FAST. A set built slow (LFU once its fast tier is full,
//! 2Q's and S3's new keys) went straight in, so under a miss storm the cache grew past `max_size`, one
//! `apply_evictions` call evicted for minutes, and the worker handled no events meanwhile. The waiter kicks the policy
//! worker on entry and every millisecond, re-checks every `PAPER_TOTAL_GATE_POLL_US` (20) us, and after
//! `PAPER_TOTAL_GATE_STALL_MS` (2000) ms with `used_size` not falling it is admitted anyway (counted in `over`), so a
//! stuck worker cannot hang the clients. A set that fits pays two atomic loads.
//!
//! `PAPER_EVICT_CALL_MAX=N`: one `apply_evictions` call stops after N victims (missed ones included). The pass then
//! counts as backlogged, so the worker goes straight back to its events and evicts again on the next pass instead of
//! sleeping. Unset or 0: no cap, as before.
//!
//! `PAPER_EVICT_NO_FALLBACK=1`: the eviction pass never takes the random `erase(None)` fallback. When the stack
//! names no victim (it has not linked the sets still queued for it) the pass ends there (`exhausted`), and the
//! throttle holds the sets until the worker has caught up, instead of the pass erasing map entries the stack
//! still holds (phantoms). Off unless set.
//!
//! `dump` (at the worker's shutdown) prints `TOTALGATE_STATS`.

use std::{
	cell::Cell,
	sync::{
		atomic::{AtomicU64, Ordering::Relaxed},
		OnceLock,
	},
	time::{Duration, Instant},
};

use crate::{error::CacheError, object::overhead::get_policy_overhead, status::AtomicStatus};

pub(crate) struct Config {
	pub(crate) on: bool,
	pub(crate) poll: Duration,
	pub(crate) stall: Duration,
	pub(crate) evict_call_max: usize,
	pub(crate) no_fallback: bool,
}

pub(crate) fn config() -> &'static Config {
	static C: OnceLock<Config> = OnceLock::new();

	C.get_or_init(|| {
		let num = |k: &str, d: u64| std::env::var(k).ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(d);
		let c = Config {
			on: std::env::var("PAPER_TOTAL_GATE").is_ok_and(|v| v.trim() == "1"),
			poll: Duration::from_micros(num("PAPER_TOTAL_GATE_POLL_US", 20)),
			stall: Duration::from_millis(num("PAPER_TOTAL_GATE_STALL_MS", 2000)),
			evict_call_max: num("PAPER_EVICT_CALL_MAX", 0) as usize,
			no_fallback: std::env::var("PAPER_EVICT_NO_FALLBACK").is_ok_and(|v| v.trim() == "1"),
		};

		if c.on || c.evict_call_max > 0 || c.no_fallback {
			eprintln!(
				"TOTALGATE on={} poll_us={} stall_ms={} evict_call_max={} no_fallback={}",
				c.on,
				c.poll.as_micros(),
				c.stall.as_millis(),
				c.evict_call_max,
				c.no_fallback
			);
		}

		c
	})
}

static WAITS: AtomicU64 = AtomicU64::new(0);
static WAIT_NS: AtomicU64 = AtomicU64::new(0);
static WAIT_MAX_NS: AtomicU64 = AtomicU64::new(0);
static OVER: AtomicU64 = AtomicU64::new(0);
static TIMEOUTS: AtomicU64 = AtomicU64::new(0);
static APPLY_CALLS: AtomicU64 = AtomicU64::new(0);
static CAPPED_CALLS: AtomicU64 = AtomicU64::new(0);
static PEAK_USED: AtomicU64 = AtomicU64::new(0);
static MAX_SIZE: AtomicU64 = AtomicU64::new(0);
static EXHAUSTED: AtomicU64 = AtomicU64::new(0);

/// Whether the eviction pass may take the random fallback (`PAPER_EVICT_NO_FALLBACK` unset).
pub(crate) fn no_fallback() -> bool {
	config().no_fallback
}

/// An eviction pass that ended because the stack named no victim and the fallback is off.
pub(crate) fn note_exhausted() {
	EXHAUSTED.fetch_add(1, Relaxed);
}

/// The worker's `used_size` at the start of each `apply_evictions` call, for the peak in `TOTALGATE_STATS`
/// (recorded whether or not the throttle is on).
pub(crate) fn note_used(used: u64, max: u64) {
	PEAK_USED.fetch_max(used, Relaxed);
	MAX_SIZE.store(max, Relaxed);
}

thread_local! {
	static LAST_CALL_CAPPED: Cell<bool> = const { Cell::new(false) };
}

/// Waits until a new object of `base` bytes fits under `max_size` (see the module doc). Returns at once when the
/// throttle is off or the object fits.
pub(crate) fn wait(status: &AtomicStatus, base: u64, deadline: Option<Instant>) -> Result<(), CacheError> {
	let cfg = config();

	if !cfg.on {
		return Ok(());
	}

	let policy = status.policy();
	let charge = base + get_policy_overhead(&policy) as u64;
	let over = |s: &AtomicStatus| (s.used_size(&policy) as u64).saturating_add(charge) > s.max_size() as u64;

	if !over(status) {
		return Ok(());
	}

	status.kick_policy_worker();

	let t0 = Instant::now();
	let mut low = status.used_size(&policy);
	let (mut progress, mut kicked) = (t0, t0);

	let res = loop {
		std::thread::sleep(cfg.poll);

		if !over(status) {
			break Ok(());
		}

		let now = Instant::now();
		let used = status.used_size(&policy);

		if used < low {
			low = used;
			progress = now;
		}

		if deadline.is_some_and(|d| now >= d) {
			TIMEOUTS.fetch_add(1, Relaxed);
			break Err(CacheError::FastTierStalled);
		}

		if now - progress >= cfg.stall {
			OVER.fetch_add(1, Relaxed);
			break Ok(());
		}

		if now - kicked >= Duration::from_millis(1) {
			status.kick_policy_worker();
			kicked = now;
		}
	};

	let ns = t0.elapsed().as_nanos() as u64;

	WAITS.fetch_add(1, Relaxed);
	WAIT_NS.fetch_add(ns, Relaxed);
	WAIT_MAX_NS.fetch_max(ns, Relaxed);

	res
}

/// The eviction cap for one `apply_evictions` call; 0 is none.
pub(crate) fn evict_call_max() -> usize {
	config().evict_call_max
}

/// Called once per `apply_evictions` call that ran: whether it stopped at the cap.
pub(crate) fn note_call(capped: bool) {
	APPLY_CALLS.fetch_add(1, Relaxed);

	if capped {
		CAPPED_CALLS.fetch_add(1, Relaxed);
	}

	LAST_CALL_CAPPED.with(|c| c.set(capped));
}

/// Whether this thread's last `apply_evictions` call stopped at the cap.
pub(crate) fn last_call_capped() -> bool {
	LAST_CALL_CAPPED.with(Cell::get)
}

pub(crate) fn dump() {
	let cfg = config();
	let (peak, max) = (PEAK_USED.load(Relaxed), MAX_SIZE.load(Relaxed));

	// Printed whatever the switches say, so a run with both off still reports its peak.
	eprintln!(
		"TOTALGATE_STATS on={} evict_call_max={} peak_used={} max_size={} peak_over_max={:.3} waits={} wait_s={:.3} wait_max_ms={:.3} over={} timeouts={} apply_calls={} capped_calls={} no_fallback={} exhausted={}",
		cfg.on,
		cfg.evict_call_max,
		peak,
		max,
		peak as f64 / max.max(1) as f64,
		WAITS.load(Relaxed),
		WAIT_NS.load(Relaxed) as f64 / 1e9,
		WAIT_MAX_NS.load(Relaxed) as f64 / 1e6,
		OVER.load(Relaxed),
		TIMEOUTS.load(Relaxed),
		APPLY_CALLS.load(Relaxed),
		CAPPED_CALLS.load(Relaxed),
		cfg.no_fallback,
		EXHAUSTED.load(Relaxed)
	);
}
