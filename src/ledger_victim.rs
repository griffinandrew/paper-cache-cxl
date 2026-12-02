/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, ldg2): THE LEDGER'S VICTIM COMPARISON (`PAPER_LEDGER_VICTIM=1`, with the ledger on, any
//! `PAPER_LEDGER_COST` mode, with or without the warm band; read with the ledger's settings, `LEDGER victim on:
//! ...`). A promotion the ledger's gate passed goes ahead only if the candidate is expected back sooner than the
//! fast-tier object it would displace:
//!
//!   candidate_gap < victim_age x `PAPER_LEDGER_VICTIM_RATIO` (1.0)
//!
//! candidate_gap is the reuse gap of the slow-tier hit that asked for the promotion (`age(now, prev)` at that hit,
//! `ledger::hit_gap`); victim_age is the age of the victim the promoter's room-making would demote first -- the
//! oldest of its fast-tier sample (`sampled_room::make_room_for_promotion`, which then demotes that very victim when
//! the candidate goes). With room in the fast tier (no demotion needed) the promotion goes ahead unasked, and the
//! sample is only taken for a promotion that needs room. A refused candidate is not moved, nothing is demoted for
//! it, and no promotion cost is charged (`victim_refused`).
//!
//! The gap travels from the hit to the promoter in a side table, not in the object: 65,536 direct-mapped slots of
//! (32-bit key fingerprint, gap), written by the hit's thread just before it queues the promotion and taken by the
//! promoter. A slot overwritten meanwhile by another key reads as no gap: that promotion goes ahead
//! (`victim_unknown`). `LEDGER_STATS total` gets `victim_checks`, `victim_refused`, `victim_unknown`,
//! `victim_none` (no fast-tier victim found), `mean_candidate_gap` and `mean_victim_age` (ticks, over the checks).

use std::sync::{
	OnceLock,
	atomic::{AtomicU64, Ordering::Relaxed},
};

/// The side table's slots (a power of two).
pub const SLOTS: usize = 1 << 16;

#[derive(Clone, Copy, Debug)]
pub struct Config {
	/// `PAPER_LEDGER_VICTIM_RATIO` (1.0).
	pub ratio: f64,
}

static CFG: OnceLock<Config> = OnceLock::new();

/// Reads the comparison's settings with the ledger's (`ledger::config`), once: on with `PAPER_LEDGER_VICTIM=1`,
/// printing `LEDGER victim on: ...`. Never called with the ledger off, so it is then off.
pub fn init() {
	if !std::env::var("PAPER_LEDGER_VICTIM").is_ok_and(|v| v.trim() == "1") {
		return;
	}

	CFG.get_or_init(|| {
		let ratio = std::env::var("PAPER_LEDGER_VICTIM_RATIO")
			.ok()
			.and_then(|v| v.trim().parse::<f64>().ok())
			.filter(|r| *r > 0.0)
			.unwrap_or(1.0);

		eprintln!(
			"LEDGER victim on: ratio={ratio} (a promotion that needs room goes only if its hit's gap < the first victim's age x ratio) slots={SLOTS}"
		);
		Config { ratio }
	});
}

/// Whether the comparison is on.
#[inline]
pub fn on() -> bool {
	CFG.get().is_some()
}

/// Whether a promotion goes: always when the fast tier has room (`needs_room` false), when its gap is not known
/// or no victim was found; else iff `gap < victim_age x ratio`.
pub fn goes(needs_room: bool, gap: Option<u32>, victim_age: Option<u32>, ratio: f64) -> bool {
	match (needs_room, gap, victim_age) {
		(true, Some(gap), Some(age)) => f64::from(gap) < f64::from(age) * ratio,
		_ => true,
	}
}

/// The side table: per slot, a key's fingerprint (high 32 bits, never 0) and its gap (low 32).
pub struct Gaps {
	slots: Box<[AtomicU64]>,
}

impl Gaps {
	pub fn new(slots: usize) -> Self {
		Gaps { slots: (0..slots.next_power_of_two()).map(|_| AtomicU64::new(0)).collect() }
	}

	#[inline]
	fn slot(&self, key: u64) -> (&AtomicU64, u64) {
		(&self.slots[(key as usize) & (self.slots.len() - 1)], (key >> 32) | 1)
	}

	/// `key`'s gap, in its slot (over whatever was there).
	#[inline]
	pub fn put(&self, key: u64, gap: u32) {
		let (slot, fp) = self.slot(key);

		slot.store((fp << 32) | u64::from(gap), Relaxed);
	}

	/// `key`'s gap, taken out of its slot; `None` when the slot holds another key's (or none).
	#[inline]
	pub fn take(&self, key: u64) -> Option<u32> {
		let (slot, fp) = self.slot(key);
		let v = slot.load(Relaxed);

		if v >> 32 != fp & 0xFFFF_FFFF {
			return None;
		}

		let _ = slot.compare_exchange(v, 0, Relaxed, Relaxed);
		Some(v as u32)
	}
}

fn gaps() -> &'static Gaps {
	static G: OnceLock<Gaps> = OnceLock::new();

	G.get_or_init(|| Gaps::new(SLOTS))
}

/// The hit's thread, just before it queues `key`'s promotion (`PaperCache::sampled_promote`): the gap of the hit
/// that asked for it (`ledger::hit_gap`), for the promoter.
#[inline]
pub fn note_candidate(key: u64) {
	if on() {
		gaps().put(key, crate::ledger::hit_gap());
	}
}

static CHECKS: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
static UNKNOWN: AtomicU64 = AtomicU64::new(0);
static NONE: AtomicU64 = AtomicU64::new(0);
static GAP_SUM: AtomicU64 = AtomicU64::new(0);
static AGE_SUM: AtomicU64 = AtomicU64::new(0);

/// The promoter, for `key`'s promotion that needs room, with the age of the victim its room would demote first
/// (`None`: no fast-tier victim found): whether it goes (`goes`). Counts the check.
pub fn admits(key: u64, victim_age: Option<u32>) -> bool {
	let Some(c) = CFG.get() else { return true };
	let gap = gaps().take(key);

	match (gap, victim_age) {
		(None, _) => {
			UNKNOWN.fetch_add(1, Relaxed);
		},
		(Some(_), None) => {
			NONE.fetch_add(1, Relaxed);
		},
		(Some(gap), Some(age)) => {
			CHECKS.fetch_add(1, Relaxed);
			GAP_SUM.fetch_add(u64::from(gap), Relaxed);
			AGE_SUM.fetch_add(u64::from(age), Relaxed);
		},
	}

	let ok = goes(true, gap, victim_age, c.ratio);

	if !ok {
		REFUSED.fetch_add(1, Relaxed);
	}

	ok
}

/// The comparison's part of `LEDGER_STATS total`.
pub fn stats() -> String {
	let checks = CHECKS.load(Relaxed);
	let mean = |sum: &AtomicU64| match checks {
		0 => "-".to_string(),
		n => format!("{:.1}", sum.load(Relaxed) as f64 / n as f64),
	};

	format!(
		" victim={} victim_ratio={} victim_checks={checks} victim_refused={} victim_unknown={} victim_none={} mean_candidate_gap={} mean_victim_age={}",
		u8::from(on()),
		CFG.get().map_or(1.0, |c| c.ratio),
		REFUSED.load(Relaxed),
		UNKNOWN.load(Relaxed),
		NONE.load(Relaxed),
		mean(&GAP_SUM),
		mean(&AGE_SUM)
	)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn ldg2_victim_promotion_goes_with_room_or_a_gap_under_the_victims_age() {
		// Room in the fast tier: no comparison, whatever the gap.
		assert!(goes(false, Some(1_000_000), Some(10), 1.0));
		assert!(goes(false, None, None, 1.0));
		// No room: the candidate's gap against the first victim's age.
		assert!(goes(true, Some(5), Some(10), 1.0), "back sooner than the victim: goes");
		assert!(!goes(true, Some(10), Some(10), 1.0), "a gap of the victim's age: not sooner, refused");
		assert!(!goes(true, Some(15), Some(10), 1.0), "back later than the victim: refused");
		assert!(goes(true, Some(15), Some(10), 2.0), "the ratio scales the victim's age");
		assert!(!goes(true, Some(6), Some(10), 0.5));
		assert!(goes(true, Some(0), Some(1), 1.0));
		assert!(!goes(true, Some(0), Some(0), 1.0), "a victim of age 0 refuses everything");
		// Nothing to compare: goes.
		assert!(goes(true, None, Some(10), 1.0), "no gap on record");
		assert!(goes(true, Some(5), None, 1.0), "no victim found");
	}

	#[test]
	fn ldg2_victim_side_table_hands_a_gap_to_its_own_key_once() {
		let g = Gaps::new(16);
		let a = 0xAAAA_0001_0000_0003u64;
		let b = 0xBBBB_0002_0000_0013u64; // the same slot as `a` (low bits 3), another fingerprint

		assert_eq!(g.take(a), None, "nothing on record");
		g.put(a, 77);
		assert_eq!(g.take(b), None, "another key's record is not this one's");
		assert_eq!(g.take(a), Some(77));
		assert_eq!(g.take(a), None, "taken once");
		g.put(a, 5);
		g.put(b, 9);
		assert_eq!(g.take(a), None, "overwritten by a key in the same slot: not known");
		assert_eq!(g.take(b), Some(9));
		g.put(a, 0);
		assert_eq!(g.take(a), Some(0), "a gap of 0 is a gap");
		assert_eq!(Gaps::new(100).slots.len(), 128, "a power of two");
	}

	#[test]
	fn ldg2_victim_is_off_without_the_ledger() {
		// The test environment never reads the ledger's settings.
		assert!(!on());
		assert!(admits(1, Some(0)), "off: every promotion goes");
		note_candidate(1);
		assert!(stats().starts_with(" victim=0 victim_ratio=1 victim_checks=0 victim_refused=0"), "{}", stats());
	}
}
