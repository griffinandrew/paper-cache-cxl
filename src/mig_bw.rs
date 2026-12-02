//! SCRATCH (bp-promoload, bw): a bandwidth budget for migration copies (`PAPER_MIG_BW_MBPS`, MiB/s; unset or 0 =
//! no limit). A pacer: each copy of `b` bytes takes `b / rate` of one shared virtual clock, and a copy that would put
//! the clock more than `PAPER_MIG_BW_BURST_US` (1000 us) past now is refused -- except when the clock is idle, so a
//! single copy larger than the burst still goes. Refused promotions are skipped; a refused demotion leaves the fast
//! tier full, and a set that cannot get its room is built slow (`PaperCache::sampled_make_room`).

use std::{
	sync::{
		OnceLock,
		atomic::{AtomicU64, Ordering::Relaxed},
	},
	time::Instant,
};

struct Cfg {
	mbps: f64,
	ns_per_byte: f64,
	burst_ns: u64,
}

fn cfg() -> Option<&'static Cfg> {
	static C: OnceLock<Option<Cfg>> = OnceLock::new();

	C.get_or_init(|| {
		let mbps = std::env::var("PAPER_MIG_BW_MBPS").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| *v > 0.0)?;
		let burst_us = std::env::var("PAPER_MIG_BW_BURST_US")
			.ok()
			.and_then(|v| v.trim().parse::<u64>().ok())
			.filter(|v| *v > 0)
			.unwrap_or(1000);

		eprintln!("MIGBW on: {mbps} MiB/s, burst {burst_us} us");
		Some(Cfg { mbps, ns_per_byte: 1e9 / (mbps * 1_048_576.0), burst_ns: burst_us * 1000 })
	})
	.as_ref()
}

fn now_ns() -> u64 {
	static BASE: OnceLock<Instant> = OnceLock::new();

	BASE.get_or_init(Instant::now).elapsed().as_nanos() as u64
}

static CLOCK: AtomicU64 = AtomicU64::new(0);
static ADMITTED: AtomicU64 = AtomicU64::new(0);
static ADMITTED_BYTES: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static REFUSED_BYTES: AtomicU64 = AtomicU64::new(0);
static SLOW_SETS: AtomicU64 = AtomicU64::new(0);
static CHARGED: AtomicU64 = AtomicU64::new(0);
static CHARGED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Whether a budget is set.
#[inline]
pub fn on() -> bool {
	cfg().is_some()
}

/// Whether a copy could be admitted now (no reservation made): the clock is not past now + burst.
#[inline]
pub fn has_budget() -> bool {
	match cfg() {
		None => true,
		Some(c) => CLOCK.load(Relaxed) <= now_ns() + c.burst_ns,
	}
}

/// Reserves `bytes` of the budget: false, and counted, when that would put the clock past now + burst.
pub fn admit(bytes: u64) -> bool {
	let Some(c) = cfg() else { return true };
	let cost = (bytes as f64 * c.ns_per_byte) as u64;
	let now = now_ns();
	let mut v = CLOCK.load(Relaxed);

	loop {
		let start = v.max(now);

		if start > now && start + cost > now + c.burst_ns {
			REFUSED.fetch_add(1, Relaxed);
			REFUSED_BYTES.fetch_add(bytes, Relaxed);
			return false;
		}

		match CLOCK.compare_exchange_weak(v, start + cost, Relaxed, Relaxed) {
			Ok(_) => {
				ADMITTED.fetch_add(1, Relaxed);
				ADMITTED_BYTES.fetch_add(bytes, Relaxed);
				return true;
			},
			Err(seen) => v = seen,
		}
	}
}

/// bw2: charges `bytes` to the budget without refusing (demotions): the clock moves on from max(clock, now).
pub fn charge(bytes: u64) {
	let Some(c) = cfg() else { return };
	let cost = (bytes as f64 * c.ns_per_byte) as u64;
	let now = now_ns();
	let mut v = CLOCK.load(Relaxed);

	loop {
		match CLOCK.compare_exchange_weak(v, v.max(now) + cost, Relaxed, Relaxed) {
			Ok(_) => break,
			Err(seen) => v = seen,
		}
	}

	CHARGED.fetch_add(1, Relaxed);
	CHARGED_BYTES.fetch_add(bytes, Relaxed);
}

/// A set built slow because its room was refused.
pub fn count_slow_set() {
	SLOW_SETS.fetch_add(1, Relaxed);
}

/// `MIGBW_STATS ...`, when a budget is set.
pub fn dump() {
	if let Some(c) = cfg() {
		eprintln!(
			"MIGBW_STATS mbps={} admitted={} admitted_bytes={} refused={} refused_bytes={} slow_sets={} demotions_charged={} demotion_bytes_charged={} refuses=promotions_only",
			c.mbps,
			ADMITTED.load(Relaxed),
			ADMITTED_BYTES.load(Relaxed),
			REFUSED.load(Relaxed),
			REFUSED_BYTES.load(Relaxed),
			SLOW_SETS.load(Relaxed),
			CHARGED.load(Relaxed),
			CHARGED_BYTES.load(Relaxed)
		);
	}
}

#[cfg(test)]
mod tests {
	#[test]
	fn mig_bw_off_admits_everything() {
		// No PAPER_MIG_BW_MBPS in the test environment: unlimited.
		assert!(!super::on());
		assert!(super::has_budget());
		assert!(super::admit(1 << 30));
	}
}
