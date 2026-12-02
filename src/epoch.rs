/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, epr): PERIODIC RE-PLACEMENT -- tiersim's `epoch:E:paced:F` rule -- as a background MOVER
//! thread over static placement. Off unless `PAPER_EPOCH=1`, which needs `PAPER_SAMPLED=1 PAPER_SAMPLED_STATIC=1`
//! (LRU stamps, no `PAPER_SAMPLED_STATIC_PROMOTE`, not lfu or s3); otherwise `EPOCH WARNING` and off.
//!
//! * PLACEMENT: static placement's (`PaperCache::sampled_fixed_tier`): a new object is built fast while the fast
//!   tier's value bytes stay under `fast_frac x eff`, else slow. Hits promote nothing.
//! * SCORE: the item's 32-bit stamp (the high half of its `fused_thin` count word) holds an 8-bit LOG READ COUNTER
//!   (bits 31-24), a PUSHED flag (bit 23) and the EPOCH of its last read (bits 22-0). The counter is in half-read
//!   units, exact up to 16 reads, then logarithmic (2^(1/16) a step, stepped with the probability that keeps one
//!   read worth two units on average). Each epoch since the last read halves it, lazily (at the next read or look).
//!   A new item starts at one read (the miss that set it). Density = units / (value bytes + `row_bytes`).
//! * EPOCHS: every `PAPER_EPOCH_GETS` GETs, cache-wide: per-thread counts the mover sums, never a shared atomic.
//! * CANDIDATES: a hit served from the slow tier whose density passes the mover's FILTER pushes its key on its own
//!   thread's list, once per epoch (the flag). At an epoch's end the mover drains the lists and looks each key up
//!   (tier, stamp, length) -- `PAPER_EPOCH_SCAN_THREADS` threads -- and keeps the slow ones, densest first.
//! * THE PLAN: tiersim's choice against a SAMPLE of the fast tier (`PAPER_EPOCH_RESIDENT_SAMPLE` rows' densities,
//!   scaled to the fast tier's bytes): candidates in order while each beats the resident it would displace (the
//!   sample's density at the bytes displaced so far, past the fast tier's free room). The next epoch's filter is
//!   half the density of the next resident to displace (0 while the least dense resident has none).
//! * PACING: the plan is applied over the next `PAPER_EPOCH_PACE` x E GETs at a steady byte rate, one promotion at a
//!   time with the demotions that make its room. A victim is the least dense of `PAPER_EPOCH_N` sampled fast rows,
//!   taken only while less dense than the candidate ("beaten" otherwise; 32 beaten in a row end the plan). What is
//!   left when the next epoch ends is applied then, at once, as tiersim does.
//! * RESERVE: while a promotion makes its room the mover reserves its bytes (`reserved`): a set that would take them
//!   is built slow (`reserve_hits`), so new keys never take room the plan freed (tiersim dropped the promotion).
//!
//! Lines: `EPOCH on: ...`; `EPOCH_STATS ...` at each epoch's end (the previous plan's application, then this
//! epoch's look-up and plan); `EPOCH_TOTALS ...` at shutdown. Moves also count as the cache's promotions/demotions.

use std::{
	cell::{Cell, OnceCell},
	sync::{
		Arc, Mutex, OnceLock,
		atomic::{AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed},
	},
};

use crate::HashedKey;

#[derive(Clone, Copy, Debug)]
pub struct Config {
	/// GETs per epoch (`PAPER_EPOCH_GETS`, 1e8).
	pub gets: u64,
	/// The plan's span, as a share of the next epoch (`PAPER_EPOCH_PACE`, 1.0).
	pub pace: f64,
	/// Fast rows sampled per victim (`PAPER_EPOCH_N`, 32).
	pub n: usize,
	/// Bytes added to a value's length for its density (`PAPER_EPOCH_ROW_BYTES`, 32: the row and the header).
	pub row_bytes: u32,
	/// Candidates kept per epoch, all threads (`PAPER_EPOCH_MAX_CAND`, 16M; each thread's list holds an eighth).
	pub max_cand: usize,
	/// Threads that look the candidates up at an epoch's end (`PAPER_EPOCH_SCAN_THREADS`, 4).
	pub scan_threads: usize,
	/// Fast rows sampled for the plan (`PAPER_EPOCH_RESIDENT_SAMPLE`, 8192).
	pub resident_sample: usize,
	/// The mover's sleep between looks (`PAPER_EPOCH_POLL_US`, 100).
	pub poll_us: u64,
}

fn parse<T: std::str::FromStr>(key: &str) -> Option<T> {
	std::env::var(key).ok().and_then(|v| v.trim().parse::<T>().ok())
}

/// The mode's settings, read once; `None` (off) unless `PAPER_EPOCH=1` over static sampled placement.
pub fn config() -> Option<&'static Config> {
	static C: OnceLock<Option<Config>> = OnceLock::new();

	C.get_or_init(|| {
		if !std::env::var("PAPER_EPOCH").is_ok_and(|v| v.trim() == "1") {
			return None;
		}

		let ok = crate::sampled::config().is_some_and(|s| s.fixed && !s.fixed_promote && !s.lfu && !s.s3);

		if !ok {
			eprintln!(
				"EPOCH WARNING: PAPER_EPOCH=1 needs PAPER_SAMPLED=1 PAPER_SAMPLED_STATIC=1 (LRU stamps, no PAPER_SAMPLED_STATIC_PROMOTE, not lfu or s3): off"
			);
			return None;
		}

		let c = Config {
			gets: parse::<f64>("PAPER_EPOCH_GETS").filter(|g| *g >= 1.0).map_or(100_000_000, |g| g as u64),
			pace: parse::<f64>("PAPER_EPOCH_PACE").filter(|p| *p > 0.0 && *p <= 1.0).unwrap_or(1.0),
			n: parse::<usize>("PAPER_EPOCH_N").filter(|&n| n > 0).unwrap_or(32),
			row_bytes: parse::<u32>("PAPER_EPOCH_ROW_BYTES").unwrap_or(32),
			max_cand: parse::<usize>("PAPER_EPOCH_MAX_CAND").filter(|&m| m > 0).unwrap_or(16 << 20),
			scan_threads: parse::<usize>("PAPER_EPOCH_SCAN_THREADS").filter(|&t| t > 0).unwrap_or(4).min(16),
			resident_sample: parse::<usize>("PAPER_EPOCH_RESIDENT_SAMPLE").filter(|&r| r > 0).unwrap_or(8192),
			poll_us: parse::<u64>("PAPER_EPOCH_POLL_US").filter(|&p| p > 0).unwrap_or(100),
		};

		eprintln!(
			"EPOCH on: E={} pace={} n={} row_bytes={} max_cand={} scan_threads={} resident_sample={} poll_us={} (static placement; every E GETs, slow objects read in the epoch swap in densest first while they beat the fast tier's least dense, reads per byte halved each epoch; applied over pace x E GETs)",
			c.gets, c.pace, c.n, c.row_bytes, c.max_cand, c.scan_threads, c.resident_sample, c.poll_us
		);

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

// --- The stamp ---------------------------------------------------------------------------------------------------

const FLAG: u32 = 1 << 23;
const EP_MASK: u32 = FLAG - 1;
/// The counter's linear range, in half reads (16 reads).
const LIN: u8 = 32;
/// A new item's counter: one read.
const NEW: u8 = 2;

/// The epoch now (starts at 1; the mover adds one at each epoch's end).
static EPOCH: AtomicU32 = AtomicU32::new(1);

#[inline]
pub fn epoch_now() -> u32 {
	EPOCH.load(Relaxed) & EP_MASK
}

#[inline]
pub fn pack(c: u8, flag: bool, e: u32) -> u32 {
	let f = if flag { FLAG } else { 0 };

	(u32::from(c) << 24) | f | (e & EP_MASK)
}

#[inline]
pub fn unpack(s: u32) -> (u8, bool, u32) {
	((s >> 24) as u8, s & FLAG != 0, s & EP_MASK)
}

/// The counter's value in half reads.
pub fn units(c: u8) -> f64 {
	if c <= LIN { f64::from(c) } else { f64::from(LIN) * ((f64::from(c) - f64::from(LIN)) / 16.0).exp2() }
}

/// Per counter: its value, and the chance (x 2^32) that a read steps it (logarithmic range).
fn tables() -> &'static ([f64; 256], [u64; 256]) {
	static T: OnceLock<([f64; 256], [u64; 256])> = OnceLock::new();

	T.get_or_init(|| {
		let est: [f64; 256] = std::array::from_fn(|c| units(c as u8));
		let step: [u64; 256] = std::array::from_fn(|c| {
			if c == 255 {
				return 0;
			}

			let p = 2.0 / (est[c + 1] - est[c]);

			if p >= 1.0 { 1 << 32 } else { (p * (1u64 << 32) as f64) as u64 }
		});

		(est, step)
	})
}

/// The counter halved once: 16 steps off in the logarithmic range, else half its value.
pub fn halve(c: u8) -> u8 {
	if c > LIN + 16 {
		c - 16
	} else if c > LIN {
		(units(c) / 2.0).round() as u8
	} else {
		c / 2
	}
}

/// The counter after `epochs` halvings.
pub fn decayed(c: u8, epochs: u32) -> u8 {
	let mut c = c;

	for _ in 0..epochs.min(32) {
		if c == 0 {
			break;
		}

		c = halve(c);
	}

	c
}

/// The epochs from `el` to `e` (0 when `el` is ahead: a stamp written after a look read the epoch).
#[inline]
fn since(e: u32, el: u32) -> u32 {
	let d = e.wrapping_sub(el) & EP_MASK;

	if d > EP_MASK / 2 { 0 } else { d }
}

/// The counter of stamp `s` at epoch `e`.
#[inline]
pub fn count_at(s: u32, e: u32) -> u8 {
	let (c, _, el) = unpack(s);

	decayed(c, since(e, el))
}

/// A read's step: two units in the linear range, else one step with the chance `tables` holds.
#[inline]
fn incr(c: u8, r: u64) -> u8 {
	if c < LIN - 1 {
		return c + 2;
	}

	if c == LIN - 1 {
		return LIN + 1;
	}

	let t = tables().1[c as usize];

	if (r >> 32) < t { c + 1 } else { c }
}

/// Reads per byte: the counter's units over the value's bytes plus `row_bytes`.
#[inline]
pub fn density(c: u8, len: u32, row_bytes: u32) -> f64 {
	tables().0[c as usize] / f64::from(len.saturating_add(row_bytes).max(1))
}

/// The filter's density, as f64 bits (0: every slow read passes).
static FILTER: AtomicU64 = AtomicU64::new(0);

#[inline]
fn filter() -> f64 {
	f64::from_bits(FILTER.load(Relaxed))
}

/// A hit's new stamp from the one it found (`prev`), and whether to push its key as a candidate: a slow hit whose
/// density passes the filter, not pushed yet this epoch.
#[inline]
pub fn hit(prev: u32, len: u32, slow: bool) -> (u32, bool) {
	let e = epoch_now();
	let (mut c, mut flag, el) = unpack(prev);

	if el != e {
		c = decayed(c, since(e, el));
		flag = false;
	}

	c = incr(c, crate::sampled::rand());

	let row = config().map_or(32, |k| k.row_bytes);
	let push = slow && !flag && density(c, len, row) > filter();

	(pack(c, flag || push, e), push)
}

/// A new item's stamp: one read, this epoch.
#[inline]
pub fn new_stamp() -> u32 {
	pack(NEW, false, epoch_now())
}

/// A migrated copy's stamp: the original's, its pushed flag cleared.
#[inline]
pub fn landed(s: u32) -> u32 {
	s & !FLAG
}

/// How good a victim `s` is now (larger = better), for static placement's evictions: the fewest reads, then the
/// most epochs since the last.
#[inline]
pub fn rank(s: u32) -> u32 {
	let e = epoch_now();
	let (_, _, el) = unpack(s);
	let d = since(e, el);

	(u32::from(255 - count_at(s, e)) << 23) | d.min(EP_MASK)
}

// --- GETs, per thread ----------------------------------------------------------------------------------------------

#[repr(align(128))]
struct Slot(AtomicU64);

const SLOTS: usize = 256;

static GETS: [Slot; SLOTS] = [const { Slot(AtomicU64::new(0)) }; SLOTS];
static NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
	static MY_SLOT: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// Counts one GET on this thread's slot: a plain load and store, no locked instruction (the last slot, shared by
/// threads past the first 255, adds atomically).
#[inline]
pub fn count_get() {
	let i = MY_SLOT.with(|m| {
		let v = m.get();

		if v != usize::MAX {
			return v;
		}

		let n = NEXT_SLOT.fetch_add(1, Relaxed).min(SLOTS - 1);

		m.set(n);
		n
	});
	let s = &GETS[i].0;

	if i < SLOTS - 1 {
		s.store(s.load(Relaxed) + 1, Relaxed);
	} else {
		s.fetch_add(1, Relaxed);
	}
}

/// The GETs counted so far, all threads.
pub fn gets() -> u64 {
	GETS.iter().map(|s| s.0.load(Relaxed)).sum()
}

// --- Candidate lists, per thread ----------------------------------------------------------------------------------

struct List(Mutex<Vec<HashedKey>>);

static LISTS: Mutex<Vec<Arc<List>>> = Mutex::new(Vec::new());
static CAND_DROPPED: AtomicU64 = AtomicU64::new(0);

thread_local! {
	static MY_LIST: OnceCell<Arc<List>> = const { OnceCell::new() };
}

/// Pushes `key` on this thread's candidate list (dropped, and counted, past the list's cap).
pub fn push_candidate(key: HashedKey) {
	let cap = config().map_or(0, |c| c.max_cand / 8).max(1024);

	let _ = MY_LIST.try_with(|l| {
		let l = l.get_or_init(|| {
			let a = Arc::new(List(Mutex::new(Vec::new())));

			LISTS.lock().unwrap_or_else(|p| p.into_inner()).push(a.clone());
			a
		});
		let mut v = l.0.lock().unwrap_or_else(|p| p.into_inner());

		if v.len() < cap {
			v.push(key);
		} else {
			CAND_DROPPED.fetch_add(1, Relaxed);
		}
	});
}

/// Every thread's list, emptied.
fn drain() -> Vec<HashedKey> {
	let lists: Vec<Arc<List>> = LISTS.lock().unwrap_or_else(|p| p.into_inner()).clone();
	let mut out = Vec::new();

	for l in lists {
		let mut v = std::mem::take(&mut *l.0.lock().unwrap_or_else(|p| p.into_inner()));

		out.append(&mut v);
	}

	out
}

// --- The reserve -------------------------------------------------------------------------------------------------

static RESERVED: AtomicI64 = AtomicI64::new(0);
static RESERVE_HITS: AtomicU64 = AtomicU64::new(0);

/// The fast-tier bytes the mover holds for the promotion it is making room for (0 otherwise, and with the mode off).
#[inline]
pub fn reserved() -> i64 {
	RESERVED.load(Relaxed)
}

/// A set built slow because of the reserve alone.
#[inline]
pub fn note_reserve_hit() {
	RESERVE_HITS.fetch_add(1, Relaxed);
}

// --- Totals --------------------------------------------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
struct Run {
	promoted: u64,
	promoted_bytes: u64,
	demoted: u64,
	demoted_bytes: u64,
	beaten: u64,
	dropped: u64,
	gone: u64,
	noop: u64,
	cut: u64,
	leftover: u64,
}

impl Run {
	fn add(&mut self, o: &Run) {
		self.promoted += o.promoted;
		self.promoted_bytes += o.promoted_bytes;
		self.demoted += o.demoted;
		self.demoted_bytes += o.demoted_bytes;
		self.beaten += o.beaten;
		self.dropped += o.dropped;
		self.gone += o.gone;
		self.noop += o.noop;
		self.cut += o.cut;
		self.leftover += o.leftover;
	}

	fn minus(&self, o: &Run) -> Run {
		Run {
			promoted: self.promoted - o.promoted,
			promoted_bytes: self.promoted_bytes - o.promoted_bytes,
			demoted: self.demoted - o.demoted,
			demoted_bytes: self.demoted_bytes - o.demoted_bytes,
			beaten: self.beaten - o.beaten,
			dropped: self.dropped - o.dropped,
			gone: self.gone - o.gone,
			noop: self.noop - o.noop,
			cut: self.cut - o.cut,
			leftover: self.leftover - o.leftover,
		}
	}

	fn line(&self) -> String {
		format!(
			"promoted={} promoted_bytes={} demoted={} demoted_bytes={} beaten={} dropped={} gone={} noop={} cut={} leftover={}",
			self.promoted,
			self.promoted_bytes,
			self.demoted,
			self.demoted_bytes,
			self.beaten,
			self.dropped,
			self.gone,
			self.noop,
			self.cut,
			self.leftover
		)
	}
}

static TOTALS: Mutex<(Run, u64, u64, u64, u64)> = Mutex::new((
	Run {
		promoted: 0,
		promoted_bytes: 0,
		demoted: 0,
		demoted_bytes: 0,
		beaten: 0,
		dropped: 0,
		gone: 0,
		noop: 0,
		cut: 0,
		leftover: 0,
	},
	0,
	0,
	0,
	0,
));

/// Adds what `run` did since `flushed` to the totals (so they hold the plan in progress too).
fn flush(run: &Run, flushed: &mut Run) {
	let d = run.minus(flushed);

	TOTALS.lock().unwrap_or_else(|p| p.into_inner()).0.add(&d);
	*flushed = *run;
}

/// `EPOCH_TOTALS ...` (mode on only): every applied plan's moves, the epochs, the look-up time.
pub fn dump() {
	if !on() {
		return;
	}

	let t = *TOTALS.lock().unwrap_or_else(|p| p.into_inner());

	eprintln!(
		"EPOCH_TOTALS epochs={} {} scan_ms_sum={} scan_ms_max={} planned={} reserve_hits={} cand_dropped={} gets={}",
		t.1,
		t.0.line(),
		t.2,
		t.3,
		t.4,
		RESERVE_HITS.load(Relaxed),
		CAND_DROPPED.load(Relaxed),
		gets()
	);
}

// --- The mover ---------------------------------------------------------------------------------------------------

#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
pub(crate) use mover::mover;

#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
mod mover {
	use std::{
		sync::{Arc, Weak, atomic::Ordering::Relaxed},
		time::{Duration, Instant},
	};

	use super::*;
	use crate::{HashedKey, Tier, status::AtomicStatus, tiered_object_map::TieredObjectMap};

	#[derive(Clone, Copy)]
	struct Cand {
		density: f64,
		key: HashedKey,
		len: u32,
	}

	/// The slow ones of `keys`, as candidates at epoch `e` (counter above 0).
	fn look<K, V>(objects: &TieredObjectMap<K, V>, keys: &[HashedKey], e: u32, row: u32) -> Vec<Cand> {
		let mut out = Vec::new();

		for &key in keys {
			if let Some((Tier::Slow, stamp, len)) = objects.sampled_peek_sized(key) {
				let c = count_at(stamp, e);

				if c > 0 {
					out.push(Cand { density: density(c, len, row), key, len });
				}
			}
		}

		out
	}

	fn look_all<K, V>(objects: &TieredObjectMap<K, V>, keys: &[HashedKey], e: u32, cfg: &Config) -> Vec<Cand>
	where
		TieredObjectMap<K, V>: Sync,
	{
		let threads = cfg.scan_threads.min(keys.len() / 65_536 + 1);

		if threads <= 1 {
			return look(objects, keys, e, cfg.row_bytes);
		}

		let chunk = keys.len().div_ceil(threads);

		std::thread::scope(|s| {
			let parts: Vec<_> = keys.chunks(chunk).map(|part| s.spawn(move || look(objects, part, e, cfg.row_bytes))).collect();

			parts.into_iter().flat_map(|h| h.join().unwrap_or_default()).collect()
		})
	}

	/// The least dense of `n` sampled fast rows, as `(key, density, length)`.
	fn least_dense<K, V>(objects: &TieredObjectMap<K, V>, cfg: &Config) -> Option<(HashedKey, f64, u32)> {
		let e = epoch_now();
		let mut best: Option<(HashedKey, f64, u32)> = None;

		objects.sample_each_sized(Tier::Fast, cfg.n, crate::sampled::rand(), |key, stamp, len| {
			let d = density(count_at(stamp, e), len, cfg.row_bytes);

			if best.is_none_or(|(_, b, _)| d < b) {
				best = Some((key, d, len));
			}
		});

		best
	}

	/// One plan step: `c`'s room (victims less dense than it, the bytes reserved meanwhile), then its promotion.
	/// `false` when a victim was not less dense (beaten).
	fn apply<K: Clone, V>(
		objects: &Arc<TieredObjectMap<K, V>>,
		status: &Arc<AtomicStatus>,
		cfg: &Config,
		frac: f64,
		c: Cand,
		run: &mut Run,
	) -> bool {
		let len = match objects.sampled_peek_sized(c.key) {
			Some((Tier::Slow, _, len)) => len,
			_ => {
				run.gone += 1;
				return true;
			},
		};
		let size = i64::from(len);
		let target = crate::sampled_room::fast_mark(status, frac);
		let mut beaten = false;

		RESERVED.store(size, Relaxed);

		for _ in 0..64 {
			if crate::phys::fast_bytes_signed() + size <= target {
				break;
			}

			let Some((victim, d, vlen)) = least_dense(objects, cfg) else { break };

			if d >= c.density {
				beaten = true;
				break;
			}

			if crate::worker::apply_migration_with(objects, victim, Tier::Slow, status.migstats(), None) {
				status.record_hybrid_demotion();
				run.demoted += 1;
				run.demoted_bytes += u64::from(vlen);
			} else {
				run.noop += 1;
			}
		}

		let ok = if crate::phys::fast_bytes_signed() + size <= target {
			if crate::worker::apply_migration_with(objects, c.key, Tier::Fast, status.migstats(), None) {
				status.record_hybrid_promotion();
				run.promoted += 1;
				run.promoted_bytes += u64::from(len);
			} else {
				run.noop += 1;
			}

			true
		} else if beaten {
			run.beaten += 1;
			false
		} else {
			run.dropped += 1;
			true
		};

		RESERVED.store(0, Relaxed);
		ok
	}

	/// The thread: wakes every `poll_us`, applies the plan up to its share of the span, and at every E GETs ends
	/// the epoch (the plan's rest at once, the look-up, the next plan). Ends with the cache.
	pub(crate) fn mover<K: Clone, V>(objects: Weak<TieredObjectMap<K, V>>, status: Weak<AtomicStatus>)
	where
		TieredObjectMap<K, V>: Sync,
	{
		let Some(cfg) = config().copied() else { return };
		let frac = crate::sampled::config().map_or(0.85, |s| s.fast_frac);
		let t0 = Instant::now();
		let sleep = Duration::from_micros(cfg.poll_us);
		let span = ((cfg.pace * cfg.gets as f64) as u64).max(1);
		let mut next_end = cfg.gets;
		let mut plan: Vec<Cand> = Vec::new();
		let mut pos = 0usize;
		let mut plan_bytes = 0u64;
		let mut done_bytes = 0u64;
		let mut plan_g0 = 0u64;
		let mut run = Run::default();
		let mut flushed = Run::default();
		let mut beaten_row = 0u32;
		let step = |c: &Cand| u64::from(c.len) + u64::from(cfg.row_bytes);

		loop {
			std::thread::sleep(sleep);

			let (Some(objects), Some(status)) = (objects.upgrade(), status.upgrade()) else { return };
			let g = gets();

			// The plan, up to its share of the span.
			if pos < plan.len() {
				let t = g.saturating_sub(plan_g0);
				let due = if t >= span { plan_bytes } else { (u128::from(plan_bytes) * u128::from(t) / u128::from(span)) as u64 };

				while pos < plan.len() && done_bytes < due {
					let c = plan[pos];

					pos += 1;
					done_bytes += step(&c);

					if apply(&objects, &status, &cfg, frac, c, &mut run) {
						beaten_row = 0;
					} else {
						beaten_row += 1;

						if beaten_row >= 32 {
							run.cut += (plan.len() - pos) as u64;
							pos = plan.len();
						}
					}
				}

				flush(&run, &mut flushed);
			}

			if g < next_end {
				continue;
			}

			// The epoch's end: what is left of the plan, at once.
			while pos < plan.len() {
				let c = plan[pos];

				pos += 1;
				run.leftover += 1;

				if apply(&objects, &status, &cfg, frac, c, &mut run) {
					beaten_row = 0;
				} else {
					beaten_row += 1;

					if beaten_row >= 32 {
						run.cut += (plan.len() - pos) as u64;
						pos = plan.len();
					}
				}
			}

			flush(&run, &mut flushed);

			let ended = EPOCH.fetch_add(1, Relaxed) & EP_MASK;
			let e = epoch_now();
			let ts = Instant::now();

			// The candidates: drained, distinct, looked up, densest first.
			let mut keys = drain();
			let drained = keys.len();

			keys.sort_unstable();
			keys.dedup();

			let mut cands = look_all(&objects, &keys, e, &cfg);

			drop(keys);
			cands.sort_unstable_by(|a, b| b.density.total_cmp(&a.density));

			let look_ms = ts.elapsed().as_millis() as u64;

			// The fast tier's densities, sampled, least dense first, as (density, bytes).
			let mut res: Vec<(f64, u32)> = Vec::with_capacity(cfg.resident_sample);

			for _ in 0..(cfg.resident_sample / 32 + 1) * 2 {
				objects.sample_each_sized(Tier::Fast, 64, crate::sampled::rand(), |_, stamp, len| {
					res.push((density(count_at(stamp, e), len, cfg.row_bytes), len));
				});

				if res.len() >= cfg.resident_sample {
					break;
				}
			}

			res.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

			// The plan: candidates while each beats the resident it would displace.
			let fast = crate::phys::fast_bytes_signed().max(0) as f64;
			let target = crate::sampled_room::fast_mark(&status, frac) as f64;
			let free = (target - fast).max(0.0);
			let res_bytes: f64 = res.iter().map(|r| f64::from(r.1)).sum();
			let scale = if res_bytes > 0.0 { fast / res_bytes } else { 0.0 };
			let mut promoted = 0.0f64;
			let mut displaced = 0.0f64;
			let mut i = 0usize;
			let mut planned = 0usize;
			let mut stop = "all";

			for c in &cands {
				let need = promoted + f64::from(c.len) - free;

				while displaced < need && i < res.len() {
					displaced += f64::from(res[i].1) * scale;
					i += 1;
				}

				if need > 0.0 {
					if displaced < need {
						stop = "residents";
						break;
					}

					if c.density <= res[i.saturating_sub(1)].0 {
						stop = "beaten";
						break;
					}
				}

				promoted += f64::from(c.len);
				planned += 1;
			}

			// The next resident to displace sets the next filter (half its density).
			let next = res.get(i).or(res.last()).map_or(0.0, |r| r.0);
			let marginal = if planned > 0 { cands[planned - 1].density } else { 0.0 };

			let ncand = cands.len();

			FILTER.store((next / 2.0).to_bits(), Relaxed);
			cands.truncate(planned);
			cands.shrink_to_fit();

			let scan_ms = ts.elapsed().as_millis() as u64;
			let planned_bytes: u64 = cands.iter().map(|c| u64::from(c.len)).sum();

			{
				let mut t = TOTALS.lock().unwrap_or_else(|p| p.into_inner());

				t.1 += 1;
				t.2 += scan_ms;
				t.3 = t.3.max(scan_ms);
				t.4 += planned as u64;
			}

			eprintln!(
				"EPOCH_STATS epoch={} t_s={:.3} gets={} | applied: {} | drained={} cand={} look_ms={} scan_ms={} res_rows={} fast_bytes={} target={} free={} planned={} planned_bytes={} stop={} marginal={:.3e} next_res={:.3e} filter={:.3e} reserve_hits={} cand_dropped={}",
				ended,
				t0.elapsed().as_secs_f64(),
				g,
				run.line(),
				drained,
				ncand,
				look_ms,
				scan_ms,
				res.len(),
				fast as u64,
				target as u64,
				free as u64,
				planned,
				planned_bytes,
				stop,
				marginal,
				next,
				next / 2.0,
				RESERVE_HITS.load(Relaxed),
				CAND_DROPPED.load(Relaxed)
			);

			run = Run::default();
			flushed = Run::default();
			beaten_row = 0;
			plan = cands;
			pos = 0;
			plan_bytes = plan.iter().map(step).sum();
			done_bytes = 0;
			plan_g0 = gets();
			next_end += cfg.gets;
		}
	}
}

