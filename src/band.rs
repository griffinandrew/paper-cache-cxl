/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, lcb): a PROMOTIONS-ONLY BAND for fixed placement with promotions
//! (`PAPER_SAMPLED_STATIC=1 PAPER_SAMPLED_STATIC_PROMOTE=1 PAPER_SAMPLED_PROMOTER_ROOM=1`). Off by default: with
//! neither knob set nothing here runs and the cache is the one it was built from.
//!
//! Without it, a new SET and a promotion share one line: a SET is built in DRAM while DRAM's value bytes stay under
//! `fast_frac` x eff, and a promotion's room is demoted down to the same line. Room the promoter frees (whole victims,
//! usually more than the promotion needs) is then taken by SETs, and the next promotion demotes again.
//!
//! * `PAPER_BAND_SET_FRAC=f` (0 < f < `fast_frac`): a new SET is built in DRAM only while DRAM's value bytes would
//!   stay under f x eff. Promotions keep `fast_frac`, so DRAM between f and `fast_frac` is filled by promotions only.
//!   Once DRAM holds more than f x eff, SETs go to CXL until evictions or deletes bring it back under f.
//! * `PAPER_BAND_BG_DEMOTE=1` (needs a set line under `PAPER_SAMPLED_BG_FAST_LOW` <= `fast_frac`): the background
//!   threads demote DRAM's sampled oldest down to `bg_fast_low` x eff under fixed placement too (otherwise they only
//!   evict), so a promotion usually finds its room made and the promoter's own room loop is the fallback. Only
//!   promotions can take DRAM over f, so these demotions follow promoted bytes, never SETs.
//! * `PAPER_BAND_SET_ROOM=1` (with both knobs above): the background mark sits UNDER both lines instead
//!   (`bg_fast_low` < min(f, `fast_frac`)), so the threads' demotions also keep room for new SETs, and the set line
//!   may sit ABOVE the promotion line (f < 1, e.g. SETs to 0.95, promotions to 0.85, demotions down to 0.80): a burst
//!   of SETs then takes DRAM past the promotion line and promotions wait for the threads (or make their own room)
//!   rather than SETs going to CXL. SETs then drive demotions.
//!
//! Lines: `BAND on: ...` or `BAND WARNING: ...` (then off), and `BAND_SUMMARY ...` at shutdown.

use std::sync::{
	OnceLock,
	atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed},
};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Band {
	/// The SET line, a share of eff; `None` = `fast_frac` (no band).
	pub set_frac: Option<f64>,
	/// Background demotions under fixed placement, down to `bg_fast_low`.
	pub bg_demote: bool,
	/// The background mark sits under the set line: the demotions keep room for SETs too.
	pub set_room: bool,
	/// The promotion line (`fast_frac`) and the background mark (`bg_fast_low`), as read.
	pub fast_frac: f64,
	pub bg_fast_low: f64,
}

/// What `parse` checks a band against: the sampled mode's settings.
#[derive(Clone, Copy, Debug)]
pub struct Req {
	pub sampled: bool,
	pub fixed: bool,
	pub fixed_promote: bool,
	pub promoter_room: bool,
	pub s3: bool,
	pub fast_frac: f64,
	pub bg_fast_low: f64,
}

/// The band the two knobs ask for: `Ok(None)` when neither is set, `Err` (with why) when it cannot run as asked.
pub fn parse(set: Option<&str>, bg: Option<&str>, room: Option<&str>, r: Req) -> Result<Option<Band>, String> {
	let set = set.map(str::trim).filter(|v| !v.is_empty());
	let bg = bg.map(str::trim).filter(|v| !v.is_empty());
	let room = room.map(str::trim).filter(|v| !v.is_empty());

	if set.is_none() && bg.is_none() && room.is_none() {
		return Ok(None);
	}

	if !(r.sampled && r.fixed && r.fixed_promote && r.promoter_room) || r.s3 {
		return Err("needs PAPER_SAMPLED=1 PAPER_SAMPLED_STATIC=1 PAPER_SAMPLED_STATIC_PROMOTE=1 PAPER_SAMPLED_PROMOTER_ROOM=1 and not s3".into());
	}

	let set_room = match room {
		None | Some("0") => false,
		Some("1") => true,
		Some(v) => return Err(format!("PAPER_BAND_SET_ROOM={v} must be 0 or 1")),
	};

	// With SET room the set line may sit over the promotion line; without it, under.
	let top = if set_room { 1.0 } else { r.fast_frac };
	let set_frac = match set {
		None => None,
		Some(v) => match v.parse::<f64>() {
			Ok(f) if f > 0.0 && f < top => Some(f),
			_ => return Err(format!("PAPER_BAND_SET_FRAC={v} must be a number in (0, {top})")),
		},
	};

	let bg_demote = match bg {
		None | Some("0") => false,
		Some("1") => true,
		Some(v) => return Err(format!("PAPER_BAND_BG_DEMOTE={v} must be 0 or 1")),
	};

	if set_room {
		let (Some(f), true) = (set_frac, bg_demote) else {
			return Err("PAPER_BAND_SET_ROOM=1 needs PAPER_BAND_SET_FRAC and PAPER_BAND_BG_DEMOTE=1".into());
		};

		if !(r.bg_fast_low > 0.0 && r.bg_fast_low < f.min(r.fast_frac)) {
			return Err(format!(
				"PAPER_BAND_SET_ROOM=1 needs 0 < PAPER_SAMPLED_BG_FAST_LOW={} < min(set_frac={f}, fast_frac={})",
				r.bg_fast_low, r.fast_frac
			));
		}
	} else if bg_demote {
		let Some(f) = set_frac else {
			return Err("PAPER_BAND_BG_DEMOTE=1 needs PAPER_BAND_SET_FRAC (else SETs refill what the threads demote)".into());
		};

		if !(r.bg_fast_low > f && r.bg_fast_low <= r.fast_frac) {
			return Err(format!(
				"PAPER_BAND_BG_DEMOTE=1 needs set_frac={f} < PAPER_SAMPLED_BG_FAST_LOW={} <= fast_frac={}",
				r.bg_fast_low, r.fast_frac
			));
		}
	}

	Ok(Some(Band { set_frac, bg_demote, set_room, fast_frac: r.fast_frac, bg_fast_low: r.bg_fast_low }))
}

/// The band this process runs, once (`None`: off, or refused with a `BAND WARNING`).
pub fn config() -> Option<&'static Band> {
	static C: OnceLock<Option<Band>> = OnceLock::new();

	C.get_or_init(|| {
		let set = std::env::var("PAPER_BAND_SET_FRAC").ok();
		let bg = std::env::var("PAPER_BAND_BG_DEMOTE").ok();
		let room = std::env::var("PAPER_BAND_SET_ROOM").ok();

		if set.is_none() && bg.is_none() && room.is_none() {
			return None;
		}

		let c = crate::sampled::config();
		let r = Req {
			sampled: c.is_some(),
			fixed: c.is_some_and(|c| c.fixed),
			fixed_promote: c.is_some_and(|c| c.fixed_promote),
			promoter_room: c.is_some_and(|c| c.promoter_room),
			s3: c.is_some_and(|c| c.s3),
			fast_frac: c.map_or(0.0, |c| c.fast_frac),
			bg_fast_low: c.map_or(0.0, |c| c.bg_fast_low),
		};

		match parse(set.as_deref(), bg.as_deref(), room.as_deref(), r) {
			Ok(Some(b)) => {
				eprintln!(
					"BAND on: set_frac={} promote_line={} bg_demote={} bg_fast_low={} set_room={}",
					b.set_frac.map_or_else(|| "-".into(), |f| f.to_string()),
					b.fast_frac,
					b.bg_demote,
					b.bg_fast_low,
					b.set_room
				);
				Some(b)
			},
			Ok(None) => None,
			Err(why) => {
				eprintln!("BAND WARNING: {why}; the band is OFF");
				None
			},
		}
	})
	.as_ref()
}

/// The SET line for fixed placement: the band's when one is on, else `fast_frac` (passed in).
#[inline]
pub fn set_frac(fast_frac: f64) -> f64 {
	set_frac_of(config(), fast_frac)
}

#[inline]
pub fn set_frac_of(b: Option<&Band>, fast_frac: f64) -> f64 {
	b.and_then(|b| b.set_frac).unwrap_or(fast_frac)
}

/// Whether the background threads demote under fixed placement.
#[inline]
pub fn bg_demote() -> bool {
	config().is_some_and(|b| b.bg_demote)
}

/// Whether a SET built slow was turned away by the band alone: it fit under the promotion line, not the set line.
#[inline]
pub fn blocked_by_band(fast: i64, value: i64, eff: u64, set_frac: f64, fast_frac: f64) -> bool {
	set_frac < fast_frac && fast + value <= (eff as f64 * fast_frac) as i64 && fast + value > (eff as f64 * set_frac) as i64
}

#[repr(align(64))]
struct Pad(AtomicU64);

const SHARDS: usize = 32;

static SETS_SLOW_BY_BAND: [Pad; SHARDS] = [const { Pad(AtomicU64::new(0)) }; SHARDS];
static SETS_SLOW: [Pad; SHARDS] = [const { Pad(AtomicU64::new(0)) }; SHARDS];
static BG_DEMOTED: AtomicU64 = AtomicU64::new(0);
static BG_PASSES: AtomicU64 = AtomicU64::new(0);
static NEXT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
	static SLOT: usize = NEXT.fetch_add(1, Relaxed) % SHARDS;
}

fn add(c: &[Pad; SHARDS], by: u64) {
	let i = SLOT.try_with(|s| *s).unwrap_or(0);

	c[i].0.fetch_add(by, Relaxed);
}

fn sum(c: &[Pad; SHARDS]) -> u64 {
	c.iter().map(|p| p.0.load(Relaxed)).sum()
}

/// A fixed-placement SET built slow (`sampled_fixed_tier`): counted when a band is on, and as turned away by the
/// band when it would have fit under the promotion line.
#[inline]
pub fn note_slow_set(eff: u64, value: i64) {
	let Some(b) = config() else { return };

	add(&SETS_SLOW, 1);

	if blocked_by_band(crate::phys::fast_bytes_signed(), value, eff, set_frac_of(Some(b), b.fast_frac), b.fast_frac) {
		add(&SETS_SLOW_BY_BAND, 1);
	}
}

/// One background pass's demotions under fixed placement (`sampled_room::bg_pass`).
#[inline]
pub fn note_bg_demoted(k: u64) {
	if k > 0 {
		BG_DEMOTED.fetch_add(k, Relaxed);
		BG_PASSES.fetch_add(1, Relaxed);
	}
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
	pub sets_slow: u64,
	pub sets_slow_by_band: u64,
	pub bg_demoted: u64,
	pub bg_passes: u64,
}

pub fn totals() -> Totals {
	Totals {
		sets_slow: sum(&SETS_SLOW),
		sets_slow_by_band: sum(&SETS_SLOW_BY_BAND),
		bg_demoted: BG_DEMOTED.load(Relaxed),
		bg_passes: BG_PASSES.load(Relaxed),
	}
}

/// `BAND_SUMMARY ...` (nothing when no band is on).
pub fn dump() {
	let Some(b) = config() else { return };
	let t = totals();

	eprintln!(
		"BAND_SUMMARY set_frac={} promote_line={} bg_demote={} bg_fast_low={} set_room={} sets_slow={} sets_slow_by_band={} bg_demoted={} bg_passes={} fast_mib_now={:.1}",
		b.set_frac.map_or_else(|| "-".into(), |f| f.to_string()),
		b.fast_frac,
		b.bg_demote,
		b.bg_fast_low,
		b.set_room,
		t.sets_slow,
		t.sets_slow_by_band,
		t.bg_demoted,
		t.bg_passes,
		crate::phys::fast_bytes_signed() as f64 / 1048576.0
	);
}

#[cfg(test)]
mod band_tests {
	use super::*;

	fn req() -> Req {
		Req { sampled: true, fixed: true, fixed_promote: true, promoter_room: true, s3: false, fast_frac: 0.85, bg_fast_low: 0.8 }
	}

	#[test]
	fn band_off_without_either_knob() {
		assert_eq!(parse(None, None, None, req()), Ok(None));
		assert_eq!(parse(Some(" "), Some(""), Some(""), req()), Ok(None));
		assert_eq!(set_frac_of(None, 0.85), 0.85);
	}

	#[test]
	fn band_set_line_under_the_promotion_line() {
		let b = parse(Some("0.7"), None, None, req()).unwrap().unwrap();

		assert_eq!(b.set_frac, Some(0.7));
		assert!(!b.bg_demote);
		assert_eq!(set_frac_of(Some(&b), 0.85), 0.7);
		assert!(parse(Some("0.85"), None, None, req()).is_err(), "the set line must sit under the promotion line");
		assert!(parse(Some("0"), None, None, req()).is_err());
		assert!(parse(Some("x"), None, None, req()).is_err());
	}

	#[test]
	fn band_background_demotion_needs_a_set_line_under_its_mark() {
		let b = parse(Some("0.7"), Some("1"), None, req()).unwrap().unwrap();

		assert!(b.bg_demote);
		assert!(parse(None, Some("1"), None, req()).is_err(), "without a set line SETs would refill what the threads demote");
		assert!(parse(Some("0.8"), Some("1"), None, req()).is_err(), "bg_fast_low must sit above the set line");
		assert!(parse(Some("0.7"), Some("1"), None, Req { bg_fast_low: 0.9, ..req() }).is_err(), "bg_fast_low over the promotion line");
		assert!(parse(Some("0.7"), Some("2"), None, req()).is_err());
		assert_eq!(parse(Some("0.7"), Some("0"), None, req()).unwrap().unwrap().bg_demote, false);
	}

	#[test]
	fn band_set_room_puts_the_background_mark_under_the_set_line() {
		let r = Req { bg_fast_low: 0.75, ..req() };
		let b = parse(Some("0.8"), Some("1"), Some("1"), r).unwrap().unwrap();

		assert!(b.bg_demote && b.set_room);
		assert_eq!(b.set_frac, Some(0.8));
		assert!(parse(Some("0.8"), Some("1"), None, r).is_err(), "without set_room the mark must sit above the set line");
		assert!(parse(Some("0.8"), None, Some("1"), r).is_err(), "set_room needs the background demotion");
		assert!(parse(None, Some("1"), Some("1"), r).is_err(), "set_room needs a set line");
		assert!(parse(Some("0.7"), Some("1"), Some("1"), r).is_err(), "set_room needs the mark under the set line");
		assert!(parse(Some("0.8"), Some("1"), Some("2"), r).is_err());
		assert!(!parse(Some("0.7"), Some("1"), Some("0"), req()).unwrap().unwrap().set_room);

		// SETs over the promotion line: 0.95 against 0.85, the threads down to 0.80 or 0.75.
		for bg in [0.8, 0.75] {
			let b = parse(Some("0.95"), Some("1"), Some("1"), Req { bg_fast_low: bg, ..req() }).unwrap().unwrap();

			assert_eq!((b.set_frac, b.bg_fast_low, b.set_room), (Some(0.95), bg, true));
		}

		assert!(parse(Some("0.95"), Some("1"), None, req()).is_err(), "a set line over the promotion line needs set_room");
		assert!(parse(Some("0.95"), None, None, req()).is_err());
		assert!(parse(Some("1.0"), Some("1"), Some("1"), req()).is_err());
		assert!(parse(Some("0.95"), Some("1"), Some("1"), Req { bg_fast_low: 0.9, ..req() }).is_err(), "the mark must sit under the promotion line");
	}

	#[test]
	fn band_needs_fixed_placement_with_promotions() {
		for r in [
			Req { sampled: false, ..req() },
			Req { fixed: false, ..req() },
			Req { fixed_promote: false, ..req() },
			Req { promoter_room: false, ..req() },
			Req { s3: true, ..req() },
		] {
			assert!(parse(Some("0.7"), None, None, r).is_err(), "{r:?}");
		}
	}

	#[test]
	fn band_blocks_only_sets_between_the_lines() {
		let eff = 1000;

		assert!(!blocked_by_band(600, 50, eff, 0.7, 0.85), "under the set line: built fast");
		assert!(blocked_by_band(700, 50, eff, 0.7, 0.85), "between the lines: the band sends it slow");
		assert!(!blocked_by_band(820, 50, eff, 0.7, 0.85), "over the promotion line: slow without the band too");
		assert!(!blocked_by_band(700, 50, eff, 0.85, 0.85), "no band: nothing blocked by it");
	}
}
