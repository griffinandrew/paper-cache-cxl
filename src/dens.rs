/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, dn): DENSITY-BASED DEMOTION (`PAPER_DENSITY_DEMOTE=1`, with the promotion ledger,
//! `crate::ledger`). A demotion's victim is the sampled DRAM object with the lowest expected time saved per byte and
//! unit time, instead of the oldest: an LHD-style hit density, weighted by the class's S. Eviction (the cache's own
//! policy, sampled LRU over both tiers) and promotion (the ledger) are unchanged.
//!
//! * Per size class (`ledger::class`) and age bin (`bin`: two per octave of the ticks since the last access): the DRAM
//!   hits at that age (`note_hit`, every fast hit) and the bytes of the DRAM rows a pick reads at that age (the
//!   census, `note_resident`). Counted per thread, folded every `FLUSH` events and at an epoch's first event.
//! * Each epoch (`epoch`, from the ledger's controller): both decayed by `DECAY`, then per class and age bin the
//!   density D = S x (hits at that age or older) / (census bytes at that age or older). By Little's law the census
//!   bytes at an age measure the byte-time objects spend there, so D is the class's DRAM hits per byte-time from that
//!   age on, times the time each hit saves: the same scale for every class, as every class is sampled alike. A class
//!   with under `MIN_CENSUS` census bytes takes the pooled row (every class's S x hits over every class's bytes).
//! * The pick (`score`): D of the row's class at its age; the lowest goes. Before the first table: the oldest (the
//!   rows still join the census).
//!
//! No per-object state: the age and length come from the row the sample reads anyway. Lines: `DENSITY on: ...`
//! (start), `DENSITY table: ...` (every 10 epochs), `DENSITY_STATS ...` (shutdown, from the ledger's).

use std::{
	cell::Cell,
	sync::{
		Mutex, OnceLock, PoisonError,
		atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering::Relaxed},
	},
};

use crate::ledger::CLASSES;

/// Age bins: two per octave of ticks; bin 0 for age 0.
pub const BINS: usize = 64;
/// The per-epoch decay of the counts.
pub const DECAY: f64 = 0.875;
/// Decayed census bytes a class needs for its own row; else the pooled one.
pub const MIN_CENSUS: f64 = (1u64 << 20) as f64;
/// A thread folds its counts in every this many events.
const FLUSH: u32 = 1024;

/// Whether density demotion is on: `PAPER_DENSITY_DEMOTE=1` with the ledger; one load after the first call.
#[inline]
pub fn on() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();

	*ON.get_or_init(|| {
		let asked = std::env::var("PAPER_DENSITY_DEMOTE").is_ok_and(|v| v.trim() == "1");
		let on = asked && crate::ledger::on();

		if asked && !on {
			eprintln!("DENSITY WARNING: PAPER_DENSITY_DEMOTE=1 needs the promotion ledger (PAPER_LEDGER=1): off");
		}

		if on {
			eprintln!(
				"DENSITY on: classes={CLASSES} bins={BINS} (2 per octave of ticks) decay={DECAY} min_census_mib={:.1} \
				 density=S x hits / census bytes from the age on; victim = lowest of the sample (oldest before the first \
				 table); eviction and promotion unchanged",
				MIN_CENSUS / 1_048_576.0
			);
		}

		on
	})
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

static HITS: [[AtomicU64; BINS]; CLASSES] = [const { [const { AtomicU64::new(0) }; BINS] }; CLASSES];
static BYTES: [[AtomicU64; BINS]; CLASSES] = [const { [const { AtomicU64::new(0) }; BINS] }; CLASSES];
/// The density table, as f32 bits.
static TABLE: [[AtomicU32; BINS]; CLASSES] = [const { [const { AtomicU32::new(0) }; BINS] }; CLASSES];
static READY: AtomicBool = AtomicBool::new(false);
static EPOCH: AtomicU32 = AtomicU32::new(0);
static PICKS: AtomicU64 = AtomicU64::new(0);
static NOT_OLDEST: AtomicU64 = AtomicU64::new(0);
static FALLBACK: AtomicU64 = AtomicU64::new(0);
/// The classes with census bytes in their own row at the last table, as bits.
static OWN_ROWS: AtomicU16 = AtomicU16::new(0);

struct Local {
	hits: [[Cell<u32>; BINS]; CLASSES],
	bytes: [[Cell<u64>; BINS]; CLASSES],
	dirty: Cell<u16>,
	n: Cell<u32>,
	epoch: Cell<u32>,
}

impl Local {
	fn flush(&self) {
		let mut dirty = self.dirty.replace(0);

		while dirty != 0 {
			let c = dirty.trailing_zeros() as usize;

			dirty &= dirty - 1;

			for b in 0..BINS {
				let h = self.hits[c][b].replace(0);
				let y = self.bytes[c][b].replace(0);

				if h != 0 {
					HITS[c][b].fetch_add(u64::from(h), Relaxed);
				}

				if y != 0 {
					BYTES[c][b].fetch_add(y, Relaxed);
				}
			}
		}

		self.n.set(0);
	}

	#[inline]
	fn event(&self, c: usize) {
		self.dirty.set(self.dirty.get() | (1 << c));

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
			hits: [const { [const { Cell::new(0) }; BINS] }; CLASSES],
			bytes: [const { [const { Cell::new(0) }; BINS] }; CLASSES],
			dirty: Cell::new(0),
			n: Cell::new(0),
			epoch: Cell::new(0),
		}
	};
}

/// A DRAM hit of a `len`-byte value `gap` ticks after its previous access (`ledger::hit_stamp`).
#[inline]
pub fn note_hit(len: u32, gap: u32) {
	let c = crate::ledger::class(len);
	let b = bin(gap);

	let _ = LOCAL.try_with(|l| {
		let x = &l.hits[c][b];

		x.set(x.get().saturating_add(1));
		l.event(c);
	});
}

/// A DRAM row a pick read: a `len`-byte value `age` ticks after its last access (the census).
#[inline]
pub fn note_resident(len: u32, age: u32) {
	let c = crate::ledger::class(len);
	let b = bin(age);

	let _ = LOCAL.try_with(|l| {
		let x = &l.bytes[c][b];

		x.set(x.get() + u64::from(len.max(1)));
		l.event(c);
	});
}

/// Whether the first table exists.
#[inline]
pub fn ready() -> bool {
	READY.load(Relaxed)
}

/// A row's density: its class's at its age (lower goes first).
#[inline]
pub fn score(len: u32, age: u32) -> f32 {
	f32::from_bits(TABLE[crate::ledger::class(len)][bin(age)].load(Relaxed))
}

/// A pick by density: `not_oldest` when it chose another row than the sample's oldest.
#[inline]
pub fn note_pick(not_oldest: bool) {
	PICKS.fetch_add(1, Relaxed);

	if not_oldest {
		NOT_OLDEST.fetch_add(1, Relaxed);
	}
}

/// A pick before the first table (the oldest).
#[inline]
pub fn note_fallback() {
	FALLBACK.fetch_add(1, Relaxed);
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

/// The density table from decayed hits `h` and census bytes `y` per class and age bin, and each class's S in ns
/// (`s`): per class and bin, S x (hits at that bin or older) / (bytes at that bin or older); a class with under
/// `MIN_CENSUS` bytes takes the pooled row (every class's S x hits over every class's bytes); 0 where no bytes were
/// seen from that bin on.
pub fn densities(h: &[[f64; BINS]; CLASSES], y: &[[f64; BINS]; CLASSES], s: &[f64; CLASSES]) -> [[f64; BINS]; CLASSES] {
	let mut ph = [0.0; BINS];
	let mut py = [0.0; BINS];

	for c in 0..CLASSES {
		for b in 0..BINS {
			ph[b] += s[c] * h[c][b];
			py[b] += y[c][b];
		}
	}

	let pooled = suffix_ratio(&ph, &py);
	let mut out = [[0.0; BINS]; CLASSES];

	for c in 0..CLASSES {
		if y[c].iter().sum::<f64>() < MIN_CENSUS {
			out[c] = pooled;
			continue;
		}

		let sh: [f64; BINS] = std::array::from_fn(|b| s[c] * h[c][b]);

		out[c] = suffix_ratio(&sh, &y[c]);
	}

	out
}

struct State {
	last_h: [[u64; BINS]; CLASSES],
	last_y: [[u64; BINS]; CLASSES],
	sm_h: [[f64; BINS]; CLASSES],
	sm_y: [[f64; BINS]; CLASSES],
	epochs: u32,
}

static STATE: Mutex<State> = Mutex::new(State {
	last_h: [[0; BINS]; CLASSES],
	last_y: [[0; BINS]; CLASSES],
	sm_h: [[0.0; BINS]; CLASSES],
	sm_y: [[0.0; BINS]; CLASSES],
	epochs: 0,
});

/// The epoch's table (from `ledger::epoch`): the counts since the last one into the decayed sums, then `densities`.
pub fn epoch() {
	if !on() {
		return;
	}

	EPOCH.fetch_add(1, Relaxed);

	let mut guard = STATE.lock().unwrap_or_else(PoisonError::into_inner);
	let st = &mut *guard;

	st.epochs += 1;

	for c in 0..CLASSES {
		for b in 0..BINS {
			let h = HITS[c][b].load(Relaxed);
			let y = BYTES[c][b].load(Relaxed);

			st.sm_h[c][b] = st.sm_h[c][b] * DECAY + h.wrapping_sub(st.last_h[c][b]) as f64;
			st.sm_y[c][b] = st.sm_y[c][b] * DECAY + y.wrapping_sub(st.last_y[c][b]) as f64;
			st.last_h[c][b] = h;
			st.last_y[c][b] = y;
		}
	}

	let s: [f64; CLASSES] = std::array::from_fn(|c| crate::ledger::s_ns(c, class_len(c)) as f64);
	let t = densities(&st.sm_h, &st.sm_y, &s);
	let mut own = 0u16;

	for c in 0..CLASSES {
		if st.sm_y[c].iter().sum::<f64>() >= MIN_CENSUS {
			own |= 1 << c;
		}

		for b in 0..BINS {
			TABLE[c][b].store((t[c][b] as f32).to_bits(), Relaxed);
		}
	}

	OWN_ROWS.store(own, Relaxed);
	READY.store(true, Relaxed);

	if st.epochs % 10 == 0 {
		// The classes with their own row: density at about 1 ms, 10 ms, 100 ms, 1 s and 10 s of age, relative to the
		// pooled row's at 1 ms (so >1 is worth more per byte than the cache's average young object).
		let mut ph = [0.0; BINS];
		let mut py = [0.0; BINS];

		for c in 0..CLASSES {
			for b in 0..BINS {
				ph[b] += s[c] * st.sm_h[c][b];
				py[b] += st.sm_y[c][b];
			}
		}

		let base = suffix_ratio(&ph, &py)[bin(1)];
		let ages = [1u32, 10, 100, 1000, 10_000];
		let mut line = String::new();

		for c in 0..CLASSES {
			if own & (1 << c) == 0 {
				continue;
			}

			let row: Vec<String> =
				ages.iter().map(|&a| if base > 0.0 { format!("{:.2}", t[c][bin(a)] / base) } else { "-".into() }).collect();

			line.push_str(&format!(" c{c}=[{}]", row.join(",")));
		}

		eprintln!(
			"DENSITY table: epoch={} picks={} not_oldest={} rel_density_at_1ms,10ms,100ms,1s,10s:{line}",
			st.epochs,
			PICKS.load(Relaxed),
			NOT_OLDEST.load(Relaxed)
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
	let hits: u64 = HITS.iter().flatten().map(|x| x.load(Relaxed)).sum();
	let bytes: u64 = BYTES.iter().flatten().map(|x| x.load(Relaxed)).sum();

	eprintln!(
		"DENSITY_STATS picks={picks} not_oldest={not_oldest} not_oldest_pct={:.1} fallback_oldest={} table_epochs={} \
		 hits={hits} census_gib={:.2} own_rows={:#06x}",
		if picks == 0 { 0.0 } else { 100.0 * not_oldest as f64 / picks as f64 },
		FALLBACK.load(Relaxed),
		STATE.lock().unwrap_or_else(PoisonError::into_inner).epochs,
		bytes as f64 / 1_073_741_824.0,
		OWN_ROWS.load(Relaxed)
	);
}

#[cfg(test)]
mod dn_tests {
	use super::{BINS, CLASSES, MIN_CENSUS, bin, densities};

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

		// Two bins per octave: 1000 and 1500 ticks differ.
		assert!(bin(1500) > bin(1000));
	}

	#[test]
	fn dn_an_unread_class_ranks_below_a_read_one() {
		let mut h = [[0.0; BINS]; CLASSES];
		let mut y = [[0.0; BINS]; CLASSES];
		let share = (1u64 << 22) as f64 / 19.0;

		for b in 1..20 {
			h[0][b] = 100.0;
			y[0][b] = share;
			y[3][b] = share;
		}

		let d = densities(&h, &y, &[100.0; CLASSES]);

		for b in 1..20 {
			assert!(d[0][b] > d[3][b], "bin {b}");
			assert_eq!(d[3][b], 0.0);
		}
	}

	#[test]
	fn dn_density_counts_hits_from_the_age_on() {
		let mut h = [[0.0; BINS]; CLASSES];
		let mut y = [[0.0; BINS]; CLASSES];

		// Hits only at young ages: an old object of the class has none ahead.
		h[2][3] = 1000.0;
		y[2][3] = MIN_CENSUS;
		y[2][30] = MIN_CENSUS;

		let d = densities(&h, &y, &[10.0; CLASSES]);

		assert!(d[2][3] > 0.0);
		assert_eq!(d[2][30], 0.0);
		assert!((d[2][3] - 10.0 * 1000.0 / (2.0 * MIN_CENSUS)).abs() < 1e-9);
	}

	#[test]
	fn dn_a_thin_class_takes_the_pooled_row() {
		let mut h = [[0.0; BINS]; CLASSES];
		let mut y = [[0.0; BINS]; CLASSES];

		h[0][5] = 10.0;
		y[0][5] = (1u64 << 22) as f64;
		h[7][5] = 10.0;
		y[7][5] = 1000.0;

		let d = densities(&h, &y, &[50.0; CLASSES]);
		let pooled = (50.0 * 10.0 + 50.0 * 10.0) / ((1u64 << 22) as f64 + 1000.0);

		assert!((d[7][5] - pooled).abs() < 1e-15);
		assert!((d[0][5] - 50.0 * 10.0 / (1u64 << 22) as f64).abs() < 1e-15);
	}

	#[test]
	fn dn_off_without_the_env() {
		// No PAPER_LEDGER / PAPER_DENSITY_DEMOTE in the test environment.
		assert!(!super::on());
	}
}
