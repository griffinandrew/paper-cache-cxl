/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, dn): DENSITY-BASED DEMOTION (`PAPER_DENSITY_DEMOTE=1`) and, v5, DENSITY-GATED PROMOTION
//! (`PAPER_DENSITY_PROMOTE=1`, which implies the demotion), both with the promotion ledger (`crate::ledger`).
//!
//! * THE TABLE: per size class (`ledger::class`), R (0..=3, the ledger's short-reuse count, `ledger::r_of`) and age bin
//!   (`bin`: two per octave of ticks since the last access): D = S x (DRAM hits at that age or older) / (DRAM
//!   byte-time at that age or older), in ns saved per byte per ns. Hits: every DRAM hit (`note_hit`, with the R and
//!   age it found). Byte-time: the CENSUS, the bytes of DRAM rows the samplers read (`note_resident`: every density
//!   pick's rows, and with promotion on one in `CENSUS_EVERY` eviction samples), each epoch scaled so that its total
//!   is the fast tier's bytes x the epoch's length (the samplers read DRAM rows uniformly, so by Little's law the
//!   census's share at an age is the byte-time objects spend there). Both decayed by `DECAY` per epoch. A row with
//!   under `MIN_CENSUS` raw census bytes takes its class's pooled row (all R), else the global pooled row.
//! * DEMOTION (`score`): the sampled DRAM row with the lowest D at its class, R and age goes; before the first table,
//!   the oldest. Each chosen victim's D feeds `THR`, an EWMA of what a promotion displaces.
//! * PROMOTION (`admit`, v5, once the table exists; before it the ledger's k gate): a CXL hit of a `len`-byte object
//!   that left R = r promotes iff (D[class, r, age 0] - THR) x len x T > C: the time it saves over the victim it would
//!   displace, for T = the fast tier's life (`sampled::dram_life`, 1 s before it is measured), beats the class's
//!   measured cost per promotion (`ledger::promo_cost_ns`, copy + room).
//!
//! * v5b: CALIBRATION. The model's gain (D x len x T) is checked against what promotions really earn: each class's
//!   mean predicted gross gain of the promotions it made (`note_prediction`, an EWMA per epoch, `PRED_G`) and its
//!   measured benefit per promotion (`ledger::measured_benefit_ns`, from the cohort ledger's books). A candidate
//!   promotes iff its net gain (over the victims) x measured / predicted beats the class's cost per promotion;
//!   without a measurement yet, `Verdict::NoData` and the ledger's k gate decides. A refused candidate with R = 3
//!   still explores at the ledger's rate for its class (`ledger::admits`), so cost and benefit stay measured.
//!
//! No per-object state. Lines: `DENSITY on: ...` (start), `DENSITY table: ...` (every 10 epochs), `DENSITY_STATS ...`
//! (shutdown, from the ledger's).

use std::{
	cell::Cell,
	sync::{
		Mutex, OnceLock, PoisonError,
		atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed},
	},
	time::Instant,
};

use crate::ledger::CLASSES;

/// Age bins: two per octave of ticks; bin 0 for age 0.
pub const BINS: usize = 64;
/// R values (the ledger's short-reuse count).
pub const RS: usize = 4;
/// Table rows: size class x R.
pub const ROWS: usize = CLASSES * RS;
/// The per-epoch decay of the counts.
pub const DECAY: f64 = 0.875;
/// Decayed raw census bytes a row needs for its own densities; else its class's pooled row, else the global one.
pub const MIN_CENSUS: f64 = (1u64 << 20) as f64;
/// With promotion on, one in this many of a thread's eviction samples joins the census.
pub const CENSUS_EVERY: u32 = 4;
/// A thread folds its counts in every this many events.
const FLUSH: u32 = 1024;
/// The victim threshold's EWMA weight per victim.
const THR_W: f64 = 1.0 / 256.0;

fn env1(key: &str) -> bool {
	std::env::var(key).is_ok_and(|v| v.trim() == "1")
}

/// Whether density demotion is on: `PAPER_DENSITY_DEMOTE=1` or `PAPER_DENSITY_PROMOTE=1`, with the ledger.
#[inline]
pub fn on() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();

	*ON.get_or_init(|| {
		let asked = env1("PAPER_DENSITY_DEMOTE") || env1("PAPER_DENSITY_PROMOTE");
		let on = asked && crate::ledger::on();

		if asked && !on {
			eprintln!("DENSITY WARNING: PAPER_DENSITY_DEMOTE / PAPER_DENSITY_PROMOTE need the promotion ledger (PAPER_LEDGER=1): off");
		}

		if on {
			eprintln!(
				"DENSITY on: classes={CLASSES} r={RS} bins={BINS} (2 per octave of ticks) decay={DECAY} min_census_mib={:.1} \
				 density=S x hits / census byte-time from the age on (ns per byte-ns); demotion=lowest of the sample; \
				 promote={} (iff (D[c,r,0] - victims' D) x len x fast-tier life > the class's cost per promotion; k gate \
				 before the first table); census=pick rows{}",
				MIN_CENSUS / 1_048_576.0,
				u8::from(env1("PAPER_DENSITY_PROMOTE")),
				if env1("PAPER_DENSITY_PROMOTE") { format!(" + 1/{CENSUS_EVERY} eviction samples' DRAM rows") } else { String::new() }
			);
		}

		on
	})
}

/// Whether density gates promotion (v5): `PAPER_DENSITY_PROMOTE=1` with the ledger.
#[inline]
pub fn promote_on() -> bool {
	static P: OnceLock<bool> = OnceLock::new();

	*P.get_or_init(|| on() && env1("PAPER_DENSITY_PROMOTE"))
}

/// An age's bin: 0 for 0, else 1 + 2 floor(log2 age) + the bit below the top one, at most `BINS - 1`.
#[inline]
pub fn bin(age: u32) -> usize {
	if age == 0 {
		return 0;
	}

	let l = 31 - age.leading_zeros();
	let half = if l == 0 { 0 } else { (age >> (l - 1)) & 1 };

	((1 + 2 * l + half) as usize).min(BINS - 1)
}

/// A class's representative length, for its S before it is measured (`ledger::s_ns`).
fn class_len(c: usize) -> u32 {
	if c == 0 { 64 } else { (1u32 << (c + 6)) + (1u32 << (c + 5)) }
}

#[inline]
fn row(len: u32, r: u32) -> usize {
	crate::ledger::class(len) * RS + (r as usize).min(RS - 1)
}

static HITS: [[AtomicU64; BINS]; ROWS] = [const { [const { AtomicU64::new(0) }; BINS] }; ROWS];
static BYTES: [[AtomicU64; BINS]; ROWS] = [const { [const { AtomicU64::new(0) }; BINS] }; ROWS];
/// The density table, as f32 bits.
static TABLE: [[AtomicU32; BINS]; ROWS] = [const { [const { AtomicU32::new(0) }; BINS] }; ROWS];
static READY: AtomicBool = AtomicBool::new(false);
static EPOCH: AtomicU32 = AtomicU32::new(0);
/// The victims' density (f64 bits): an EWMA of the chosen victims' D, and how many fed it.
static THR: AtomicU64 = AtomicU64::new(0);
static VICTIMS: AtomicU64 = AtomicU64::new(0);
static PICKS: AtomicU64 = AtomicU64::new(0);
static NOT_OLDEST: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
static ADMIT_CALLS: AtomicU64 = AtomicU64::new(0);
static ADMITTED: AtomicU64 = AtomicU64::new(0);
static NODATA: AtomicU64 = AtomicU64::new(0);
/// v5b: the predicted gross gains (ns) of the promotions made, and how many, per class.
static PRED_NS: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
static PRED_N: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];
/// v5b: each class's mean predicted gross gain per promotion (f64 bits, ns): an EWMA of each epoch's.
static PRED_G: [AtomicU64; CLASSES] = [const { AtomicU64::new(0) }; CLASSES];

/// v5b: a CXL hit's verdict: promote, not, or no measured benefit for its class yet (the k gate decides).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
	Admit,
	Refuse,
	NoData,
}

struct Local {
	hits: [[Cell<u32>; BINS]; ROWS],
	bytes: [[Cell<u64>; BINS]; ROWS],
	dirty: Cell<u64>,
	n: Cell<u32>,
	epoch: Cell<u32>,
	census: Cell<u32>,
	admits: Cell<(u32, u32)>,
	pred_ns: [Cell<u64>; CLASSES],
	pred_n: [Cell<u32>; CLASSES],
}

impl Local {
	fn flush(&self) {
		let mut dirty = self.dirty.replace(0);

		while dirty != 0 {
			let r = dirty.trailing_zeros() as usize;

			dirty &= dirty - 1;

			for b in 0..BINS {
				let h = self.hits[r][b].replace(0);
				let y = self.bytes[r][b].replace(0);

				if h != 0 {
					HITS[r][b].fetch_add(u64::from(h), Relaxed);
				}

				if y != 0 {
					BYTES[r][b].fetch_add(y, Relaxed);
				}
			}
		}

		for c in 0..CLASSES {
			let n = self.pred_n[c].replace(0);
			let x = self.pred_ns[c].replace(0);

			if n != 0 {
				PRED_N[c].fetch_add(u64::from(n), Relaxed);
				PRED_NS[c].fetch_add(x, Relaxed);
			}
		}

		let (calls, admitted) = self.admits.replace((0, 0));

		if calls != 0 {
			ADMIT_CALLS.fetch_add(u64::from(calls), Relaxed);
			ADMITTED.fetch_add(u64::from(admitted), Relaxed);
		}

		self.n.set(0);
	}

	#[inline]
	fn event(&self, row: usize) {
		self.dirty.set(self.dirty.get() | (1u64 << row));

		let n = self.n.get() + 1;
		let epoch = EPOCH.load(Relaxed);

		if n >= FLUSH || epoch != self.epoch.get() {
			self.epoch.set(epoch);
			self.flush();
		} else {
			self.n.set(n);
		}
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
			hits: [const { [const { Cell::new(0) }; BINS] }; ROWS],
			bytes: [const { [const { Cell::new(0) }; BINS] }; ROWS],
			dirty: Cell::new(0),
			n: Cell::new(0),
			epoch: Cell::new(0),
			census: Cell::new(0),
			admits: Cell::new((0, 0)),
			pred_ns: [const { Cell::new(0) }; CLASSES],
			pred_n: [const { Cell::new(0) }; CLASSES],
		}
	};
}

/// A DRAM hit of a `len`-byte value that found R = `r`, `gap` ticks after its previous access (`ledger::hit_stamp`).
#[inline]
pub fn note_hit(len: u32, r: u32, gap: u32) {
	let w = row(len, r);
	let b = bin(gap);

	let _ = LOCAL.try_with(|l| {
		let x = &l.hits[w][b];

		x.set(x.get().saturating_add(1));
		l.event(w);
	});
}

/// A DRAM row a sampler read: a `len`-byte value `age` ticks after its last access, its stamp `stamp` (the census).
#[inline]
pub fn note_resident(len: u32, age: u32, stamp: u32) {
	let w = row(len, crate::ledger::r_of(stamp));
	let b = bin(age);

	let _ = LOCAL.try_with(|l| {
		let x = &l.bytes[w][b];

		x.set(x.get() + u64::from(len.max(1)));
		l.event(w);
	});
}

/// Whether this eviction sample joins the census (with promotion on, one in `CENSUS_EVERY` per thread).
#[inline]
pub fn census_now() -> bool {
	if !promote_on() {
		return false;
	}

	LOCAL.try_with(|l| {
		let n = l.census.get().wrapping_add(1);

		l.census.set(n);
		n % CENSUS_EVERY == 0
	})
	.unwrap_or(false)
}

/// Whether the first table exists.
#[inline]
pub fn ready() -> bool {
	READY.load(Relaxed)
}

/// A row's density at its class, R and age (lower goes first).
#[inline]
pub fn score(len: u32, age: u32, stamp: u32) -> f32 {
	f32::from_bits(TABLE[row(len, crate::ledger::r_of(stamp))][bin(age)].load(Relaxed))
}

/// A pick by density: `not_oldest` when it chose another row than the sample's oldest; its density `sc` feeds the
/// victims' EWMA.
#[inline]
pub fn note_pick(not_oldest: bool, sc: f32) {
	PICKS.fetch_add(1, Relaxed);

	if not_oldest {
		NOT_OLDEST.fetch_add(1, Relaxed);
	}

	let old = f64::from_bits(THR.load(Relaxed));
	let new = if VICTIMS.fetch_add(1, Relaxed) == 0 { f64::from(sc) } else { old + (f64::from(sc) - old) * THR_W };

	THR.store(new.to_bits(), Relaxed);
}

/// A pick before the first table (the oldest).
#[inline]
pub fn note_fallback() {
	FALLBACK.fetch_add(1, Relaxed);
}

/// The promotion rule: the time a `len`-byte object of density `d` saves over a victim of density `thr` in `t_ns` of
/// DRAM, against `cost_ns`.
#[inline]
pub fn admit_with(d: f64, thr: f64, len: u32, t_ns: f64, cost_ns: f64) -> bool {
	(d - thr) * f64::from(len) * t_ns > cost_ns
}

/// The fast tier's life in ns (`sampled::dram_life` ticks; 1 s before it is measured).
fn life_ns() -> f64 {
	let tick = crate::sampled::config().map_or(1e6, |c| c.tick.as_nanos() as f64);

	match crate::sampled::dram_life() {
		0 => 1e9,
		t => f64::from(t) * tick,
	}
}

/// v5: the model's gain (ns) for a `len`-byte object that left R = `r`: its density at age 0 over `thr` (0 for the
/// gross gain), times its bytes and the fast tier's life.
#[inline]
fn predict(len: u32, r: u32, thr: f64) -> f64 {
	let d = f64::from(f32::from_bits(TABLE[row(len, r)][0].load(Relaxed)));

	(d - thr) * f64::from(len) * life_ns()
}

/// v5b: the calibrated rule: the net gain `net` scaled by the class's measured benefit per promotion `mb` over its
/// mean predicted gross gain `pg`, against `cost_ns`.
#[inline]
pub fn calibrated_admit(net: f64, mb: f64, pg: f64, cost_ns: f64) -> bool {
	pg > 0.0 && net > 0.0 && net * mb / pg > cost_ns
}

/// v5b: the verdict on a CXL hit of a `len`-byte object that left R = `r` (`ledger::admits`, once `ready`).
#[inline]
pub fn admit(len: u32, r: u32) -> Verdict {
	let c = crate::ledger::class(len);
	let pg = f64::from_bits(PRED_G[c].load(Relaxed));
	let Some(mb) = crate::ledger::measured_benefit_ns(c).filter(|_| pg > 0.0) else {
		NODATA.fetch_add(1, Relaxed);
		return Verdict::NoData;
	};
	let net = predict(len, r, f64::from_bits(THR.load(Relaxed)));
	let ok = calibrated_admit(net, mb, pg, crate::ledger::promo_cost_ns(c, len));

	let _ = LOCAL.try_with(|l| {
		let (calls, admitted) = l.admits.get();

		l.admits.set((calls + 1, admitted + u32::from(ok)));
	});

	if ok { Verdict::Admit } else { Verdict::Refuse }
}

/// v5b: a promotion made (admitted or explored, by density or the k gate): its predicted gross gain joins its class's
/// (`PRED_G`), the calibration's denominator.
#[inline]
pub fn note_prediction(len: u32, r: u32) {
	if !ready() {
		return;
	}

	let c = crate::ledger::class(len);
	let g = predict(len, r, 0.0).max(0.0);

	let _ = LOCAL.try_with(|l| {
		l.pred_ns[c].set(l.pred_ns[c].get() + g as u64);
		l.pred_n[c].set(l.pred_n[c].get() + 1);
	});
}

fn suffix_ratio(n: &[f64; BINS], d: &[f64; BINS]) -> [f64; BINS] {
	let mut out = [0.0; BINS];
	let (mut sn, mut sd) = (0.0, 0.0);

	for b in (0..BINS).rev() {
		sn += n[b];
		sd += d[b];
		out[b] = if sd > 0.0 { sn / sd } else { 0.0 };
	}

	out
}

/// The density table from decayed hits `h`, scaled census byte-time `y` and raw census bytes `raw` per row and age
/// bin, and each class's S in ns (`s`): per row and bin, S x (hits at that bin or older) / (byte-time at that bin or
/// older). A row with under `MIN_CENSUS` raw bytes takes its class's pooled row (all R) when the class has that many,
/// else the global pooled row; 0 where no byte-time was seen from that bin on.
pub fn densities(
	h: &[[f64; BINS]; ROWS],
	y: &[[f64; BINS]; ROWS],
	raw: &[[f64; BINS]; ROWS],
	s: &[f64; CLASSES],
) -> [[f64; BINS]; ROWS] {
	let mut gh = [0.0; BINS];
	let mut gy = [0.0; BINS];
	let mut out = [[0.0; BINS]; ROWS];

	for w in 0..ROWS {
		for b in 0..BINS {
			gh[b] += s[w / RS] * h[w][b];
			gy[b] += y[w][b];
		}
	}

	let global = suffix_ratio(&gh, &gy);

	for c in 0..CLASSES {
		let mut ch = [0.0; BINS];
		let mut cy = [0.0; BINS];
		let mut craw = 0.0;

		for r in 0..RS {
			let w = c * RS + r;

			craw += raw[w].iter().sum::<f64>();

			for b in 0..BINS {
				ch[b] += s[c] * h[w][b];
				cy[b] += y[w][b];
			}
		}

		let class = if craw >= MIN_CENSUS { suffix_ratio(&ch, &cy) } else { global };

		for r in 0..RS {
			let w = c * RS + r;

			out[w] = if raw[w].iter().sum::<f64>() >= MIN_CENSUS {
				let sh: [f64; BINS] = std::array::from_fn(|b| s[c] * h[w][b]);

				suffix_ratio(&sh, &y[w])
			} else {
				class
			};
		}
	}

	out
}

/// The census's scale for an epoch: the fast tier's bytes x the epoch's ns over the raw census bytes it read (0
/// when it read none).
pub fn census_scale(fast_bytes: u64, epoch_ns: f64, census_bytes: u64) -> f64 {
	if census_bytes == 0 { 0.0 } else { fast_bytes as f64 * epoch_ns / census_bytes as f64 }
}

struct State {
	last_h: [[u64; BINS]; ROWS],
	last_y: [[u64; BINS]; ROWS],
	sm_h: [[f64; BINS]; ROWS],
	sm_y: [[f64; BINS]; ROWS],
	sm_raw: [[f64; BINS]; ROWS],
	epochs: u32,
	at: Option<Instant>,
	last_pred: [(u64, u64); CLASSES],
}

static STATE: Mutex<State> = Mutex::new(State {
	last_h: [[0; BINS]; ROWS],
	last_y: [[0; BINS]; ROWS],
	sm_h: [[0.0; BINS]; ROWS],
	sm_y: [[0.0; BINS]; ROWS],
	sm_raw: [[0.0; BINS]; ROWS],
	epochs: 0,
	at: None,
	last_pred: [(0, 0); CLASSES],
});

/// The epoch's table (from `ledger::epoch`): the counts since the last one into the decayed sums (the census scaled
/// to byte-time), then `densities`; before any victim, the victims' density is half the fast tier's mean.
pub fn epoch() {
	if !on() {
		return;
	}

	EPOCH.fetch_add(1, Relaxed);

	let mut guard = STATE.lock().unwrap_or_else(PoisonError::into_inner);
	let st = &mut *guard;
	let now = Instant::now();
	let epoch_ns = st.at.map_or(1e9, |t| now.duration_since(t).as_nanos() as f64);

	st.at = Some(now);
	st.epochs += 1;

	let mut dh = [[0u64; BINS]; ROWS];
	let mut dy = [[0u64; BINS]; ROWS];
	let mut census = 0u64;

	for w in 0..ROWS {
		for b in 0..BINS {
			let h = HITS[w][b].load(Relaxed);
			let y = BYTES[w][b].load(Relaxed);

			dh[w][b] = h.wrapping_sub(st.last_h[w][b]);
			dy[w][b] = y.wrapping_sub(st.last_y[w][b]);
			st.last_h[w][b] = h;
			st.last_y[w][b] = y;
			census += dy[w][b];
		}
	}

	let scale = census_scale(crate::phys::fast_bytes(), epoch_ns, census);

	// v5b: each class's mean predicted gross gain of this epoch's promotions into its EWMA (20 or more).
	for c in 0..CLASSES {
		let (x, n) = (PRED_NS[c].load(Relaxed), PRED_N[c].load(Relaxed));
		let (dx, dn) = (x.wrapping_sub(st.last_pred[c].0), n.wrapping_sub(st.last_pred[c].1));

		if dn >= 20 {
			let m = dx as f64 / dn as f64;
			let old = f64::from_bits(PRED_G[c].load(Relaxed));

			PRED_G[c].store((if old > 0.0 { 0.75 * old + 0.25 * m } else { m }).to_bits(), Relaxed);
			st.last_pred[c] = (x, n);
		}
	}

	for w in 0..ROWS {
		for b in 0..BINS {
			st.sm_h[w][b] = st.sm_h[w][b] * DECAY + dh[w][b] as f64;
			st.sm_y[w][b] = st.sm_y[w][b] * DECAY + dy[w][b] as f64 * scale;
			st.sm_raw[w][b] = st.sm_raw[w][b] * DECAY + dy[w][b] as f64;
		}
	}

	let s: [f64; CLASSES] = std::array::from_fn(|c| crate::ledger::s_ns(c, class_len(c)) as f64);
	let t = densities(&st.sm_h, &st.sm_y, &st.sm_raw, &s);

	for w in 0..ROWS {
		for b in 0..BINS {
			TABLE[w][b].store((t[w][b] as f32).to_bits(), Relaxed);
		}
	}

	let total_raw: f64 = st.sm_raw.iter().flatten().sum();

	if total_raw > 0.0 {
		READY.store(true, Relaxed);
	}

	// Before any victim: half the fast tier's mean density (every row's S x hits over all byte-time).
	if VICTIMS.load(Relaxed) == 0 {
		let sh: f64 = (0..ROWS).map(|w| s[w / RS] * st.sm_h[w].iter().sum::<f64>()).sum();
		let sy: f64 = st.sm_y.iter().flatten().sum();

		if sy > 0.0 {
			THR.store((0.5 * sh / sy).to_bits(), Relaxed);
		}
	}

	if st.epochs % 10 == 0 {
		// Per class with a census, R = 3 and R = 0: the time one promotion would save over the victims' density in the
		// fast tier's life, at the class's representative length, against its cost per promotion (us).
		let thr = f64::from_bits(THR.load(Relaxed));
		let life = life_ns();
		let mut line = String::new();

		for c in 0..CLASSES {
			let craw: f64 = (0..RS).map(|r| st.sm_raw[c * RS + r].iter().sum::<f64>()).sum();

			if craw < MIN_CENSUS {
				continue;
			}

			let len = class_len(c);
			let pg = f64::from_bits(PRED_G[c].load(Relaxed));
			let mb = crate::ledger::measured_benefit_ns(c).unwrap_or(0.0);
			let kappa = if pg > 0.0 { mb / pg } else { 0.0 };
			let gain = |r: usize| (t[c * RS + r][0] - thr) * f64::from(len) * life * kappa / 1e3;

			line.push_str(&format!(
				" c{c}[r3_gain_us={:.1} r0_gain_us={:.1} cost_us={:.1} kappa={kappa:.2} measured_us={:.1} predicted_us={:.1}]",
				gain(3),
				gain(0),
				crate::ledger::promo_cost_ns(c, len) / 1e3,
				mb / 1e3,
				pg / 1e3
			));
		}

		eprintln!(
			"DENSITY table: epoch={} picks={} not_oldest={} victims_density={thr:.3e} life_ms={:.0} admit_calls={} admitted={}{line}",
			st.epochs,
			PICKS.load(Relaxed),
			NOT_OLDEST.load(Relaxed),
			life / 1e6,
			ADMIT_CALLS.load(Relaxed),
			ADMITTED.load(Relaxed)
		);
	}
}

/// `DENSITY_STATS ...` at shutdown (from `ledger::dump`).
pub fn dump() {
	if !on() {
		return;
	}

	let _ = LOCAL.try_with(Local::flush);

	let picks = PICKS.load(Relaxed);
	let not_oldest = NOT_OLDEST.load(Relaxed);
	let calls = ADMIT_CALLS.load(Relaxed);
	let admitted = ADMITTED.load(Relaxed);
	let hits: u64 = HITS.iter().flatten().map(|x| x.load(Relaxed)).sum();
	let bytes: u64 = BYTES.iter().flatten().map(|x| x.load(Relaxed)).sum();

	eprintln!(
		"DENSITY_STATS picks={picks} not_oldest={not_oldest} not_oldest_pct={:.1} fallback_oldest={} victims={} \
		 victims_density={:.3e} promote={} admit_calls={calls} admitted={admitted} admitted_pct={:.2} nodata={} table_epochs={} \
		 hits={hits} census_gib={:.2}",
		if picks == 0 { 0.0 } else { 100.0 * not_oldest as f64 / picks as f64 },
		FALLBACK.load(Relaxed),
		VICTIMS.load(Relaxed),
		f64::from_bits(THR.load(Relaxed)),
		u8::from(promote_on()),
		if calls == 0 { 0.0 } else { 100.0 * admitted as f64 / calls as f64 },
		NODATA.load(Relaxed),
		STATE.lock().unwrap_or_else(PoisonError::into_inner).epochs,
		bytes as f64 / 1_073_741_824.0
	);
}

#[cfg(test)]
mod dn_tests {
	use super::{BINS, MIN_CENSUS, ROWS, RS, admit_with, bin, calibrated_admit, census_scale, densities};
	use crate::ledger::CLASSES;

	const Z: [[f64; BINS]; ROWS] = [[0.0; BINS]; ROWS];

	#[test]
	fn dn_bins_grow_with_age_and_stay_in_range() {
		assert_eq!(bin(0), 0);
		assert_eq!(bin(1), 1);

		let mut last = 0;

		for a in [1u32, 2, 3, 4, 6, 8, 100, 1000, 1 << 20, 1 << 27, u32::MAX] {
			let b = bin(a);

			assert!(b >= last, "bin({a}) = {b} < {last}");
			assert!(b < BINS);
			last = b;
		}

		assert!(bin(1500) > bin(1000));
	}

	#[test]
	fn dn_an_unread_row_ranks_below_a_read_one() {
		let (mut h, mut y) = (Z, Z);
		let share = (1u64 << 22) as f64 / 19.0;

		for b in 1..20 {
			h[3][b] = 100.0; // class 0, R 3
			y[3][b] = share;
			y[RS * 3][b] = share; // class 3, R 0: never hit
		}

		let d = densities(&h, &y, &y, &[100.0; CLASSES]);

		for b in 1..20 {
			assert!(d[3][b] > d[RS * 3][b], "bin {b}");
			assert_eq!(d[RS * 3][b], 0.0);
		}
	}

	#[test]
	fn dn_density_counts_hits_from_the_age_on() {
		let (mut h, mut y) = (Z, Z);

		h[8][3] = 1000.0;
		y[8][3] = MIN_CENSUS;
		y[8][30] = MIN_CENSUS;

		let d = densities(&h, &y, &y, &[10.0; CLASSES]);

		assert!((d[8][3] - 10.0 * 1000.0 / (2.0 * MIN_CENSUS)).abs() < 1e-9);
		assert_eq!(d[8][30], 0.0);
	}

	#[test]
	fn dn_a_thin_row_takes_its_class_then_the_global_row() {
		let (mut h, mut y) = (Z, Z);

		// Class 1: R 0 thick, R 2 thin (its class row); class 5: thin altogether (the global row).
		h[RS][5] = 10.0;
		y[RS][5] = (1u64 << 22) as f64;
		h[RS + 2][5] = 30.0;
		y[RS + 2][5] = 1000.0;
		h[RS * 5][5] = 10.0;
		y[RS * 5][5] = 1000.0;

		let d = densities(&h, &y, &y, &[50.0; CLASSES]);
		let class1 = 50.0 * (10.0 + 30.0) / ((1u64 << 22) as f64 + 1000.0);
		let global = 50.0 * (10.0 + 30.0 + 10.0) / ((1u64 << 22) as f64 + 2000.0);

		assert!((d[RS][5] - 50.0 * 10.0 / (1u64 << 22) as f64).abs() < 1e-15);
		assert!((d[RS + 2][5] - class1).abs() < 1e-15);
		assert!((d[RS * 5][5] - global).abs() < 1e-15);
	}

	#[test]
	fn dn_census_scales_to_fast_byte_time() {
		// 1 GiB of fast values over a 1 s epoch, 64 MiB of census: each census byte stands for 16 byte-seconds.
		let s = census_scale(1 << 30, 1e9, 1 << 26);

		assert!((s - 16.0 * 1e9).abs() < 1.0);
		assert_eq!(census_scale(1 << 30, 1e9, 0), 0.0);
	}

	#[test]
	fn dn_admit_pays_for_the_move_or_not() {
		// 64 KB, 2e-10 ns per byte-ns above the victims for 1 s: 13.1 us saved against 10 us: promote; against 20: not.
		assert!(admit_with(3e-10, 1e-10, 65536, 1e9, 10_000.0));
		assert!(!admit_with(3e-10, 1e-10, 65536, 1e9, 20_000.0));
		// No denser than the victims: never.
		assert!(!admit_with(1e-10, 1e-10, 65536, 1e9, 0.0));
		// 100 B with the same density gap: 0.02 us, far under a 4 us move.
		assert!(!admit_with(3e-10, 1e-10, 100, 1e9, 4_000.0));
	}

	#[test]
	fn dn_calibration_scales_the_model_to_the_books() {
		// c49's case: the model says 20 us net, its promotions predicted 25 us and earned 100 us: 80 us, over a 30 us move.
		assert!(calibrated_admit(20_000.0, 100_000.0, 25_000.0, 30_000.0));
		// ... but not over a 90 us one.
		assert!(!calibrated_admit(20_000.0, 100_000.0, 25_000.0, 90_000.0));
		// No denser than the victims, or nothing predicted yet: never.
		assert!(!calibrated_admit(0.0, 100_000.0, 25_000.0, 0.0));
		assert!(!calibrated_admit(20_000.0, 100_000.0, 0.0, 0.0));
	}

	#[test]
	fn dn_off_without_the_env() {
		assert!(!super::on());
		assert!(!super::promote_on());
	}
}
