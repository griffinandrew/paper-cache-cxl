/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, wl): W-TinyLFU, Caffeine's policy, tier-segmented over [`TieredStack`]. Einziger, Friedman
//! and Manes, "TinyLFU: A Highly Efficient Cache Admission Policy" (ACM ToS 2017); the adaptive window: Einziger,
//! Eytan, Friedman and Manes, "Adaptive Software Cache Management" (Middleware 2018).
//!
//! | lane | role | tier |
//! |---|---|---|
//! | `WINDOW` | LRU of brand-new keys, `w x max_size` (1% in Caffeine) | FAST: a carve-out of the fast tier |
//! | `PROBATION` | main's SLRU probation: keys the window let in, and protected's overflow | SLOW |
//! | `PROTECTED` | main's SLRU protected, 80% of main: keys hit again in main | SPLIT: its MRU prefix fast |
//! | `REJECTED` | the losers of TinyLFU's duels, waiting for the eviction that is coming | SPLIT, never settled |
//!
//! * FREQUENCY: every hit and every brand-new key counts one access in a 4-bit CountMin sketch (Caffeine's
//!   `FrequencySketch`: 4 counters per key in a table of one 64-bit word per entry, all halved every 10 x its words
//!   of increments). In this lookaside replay every miss is followed by the set of its key, so hits plus new keys
//!   count each request once. The sketch sits in the layer's `Ghost` slot only so that its table is charged in the
//!   DRAM reservation; it remembers no keys.
//! * ADMISSION: a brand-new key enters the window's front, in DRAM. While the window is over its budget its LRU tail
//!   X leaves. Until the first eviction (the cache is not full yet) X goes to probation's front, demoted. After it, X
//!   DUELS main's victim V (probation's tail, else protected's): X wins only if its estimated frequency is higher
//!   (or, at 6 or more, by a 1-in-128 chance: Caffeine's guard against a hash flood). The winner X goes to
//!   probation's front, demoted; the loser goes to REJECTED, which eviction empties first. A losing X stays in DRAM
//!   there, so a key about to be evicted is never copied to CXL first.
//! * HITS: in the window, LRU within the window (no migration). In probation (or rejected), to protected's front,
//!   fast: a promotion. In protected, to its front, promoted if it was slow. Then, while protected is over 80% of
//!   main, its LRU tail goes to probation's front, slow.
//! * EVICTION: REJECTED's tail, then probation's, then protected's, then the window's.
//! * ADAPTIVE (`w-tinylfu-adaptive-compact-hybrid-<w>`): Caffeine's hill climber. Every sample (the sketch's 10 x
//!   words requests) it compares the hit rate with the last sample's and moves the window a step the way that
//!   helped, reversing when it hurt; the step starts at -6.25% of the cache, decays by 0.98 per sample, and restarts
//!   at 6.25% when the hit rate moves by 5 points or more. The window stays within [0, the fast tier].
//! * A SHRINK (a climb down, a resize) hands the window's surplus to probation's front, slow, WITHOUT a duel, as
//!   Caffeine's `decreaseWindow` does: main grew by the same bytes, so nothing has to be evicted for them. (Dueling
//!   them sent ~84% to REJECTED, fast, all at once: on c7 a 174 MB climb down filled the fast tier with keys nothing
//!   would demote or evict, and the fast gate stalled.)
//! * REJECTED's fast bytes come out of protected's fast budget, so the lanes' fast budgets never add up to more than
//!   the tier: a fast loser waiting for its eviction pushes protected's fast tail to CXL rather than over the tier.
//! * A STRUCTURAL new key (S5) cannot be fast: it goes to probation's front, slow, without a duel.
//! * One `WTLFU` line every 2^24 requests, and one `WTLFUCLIMB` line per climb.

use crate::PaperPolicy;

use super::{
	drain_target,
	tiered_stack::{newly_fills, End, Ghost, Lane, Layout, Meta, Push, Shares, TierPolicy, TieredStack},
	CacheSize, HashedKey, PolicyStack, Tier,
};

pub const WINDOW: Lane = 0;
pub const PROBATION: Lane = 1;
pub const PROTECTED: Lane = 2;
pub const REJECTED: Lane = 3;

/// Caffeine's constants.
const PROTECTED_SHARE: f64 = 0.8;
const ADMIT_HASHDOS_THRESHOLD: u32 = 6;
const CLIMBER_RESTART_THRESHOLD: f64 = 0.05;
const CLIMBER_STEP_PERCENT: f64 = 0.0625;
const CLIMBER_STEP_DECAY_RATE: f64 = 0.98;

/// A `WTLFU` line every this many requests.
const REPORT_EVERY: u64 = 1 << 24;

const MB: f64 = 1048576.0;

/// The window (fast), probation (slow), protected (split) and the rejected (split, never settled).
pub struct WindowProbationProtected;

impl Layout for WindowProbationProtected {
	const LANES: usize = 4;
	const SPLIT: u8 = 0b1100;
	const FAST: u8 = 0b0001;
}

/// Caffeine's 4-bit CountMin sketch (its original layout): a table of 64-bit words, 16 counters each; a key's four
/// counters are one nibble in each of four words, the nibble picked by the key's hash.
pub struct FrequencySketch {
	table: Vec<u64>,

	/// Increments since the last aging.
	size: u64,

	/// Agings so far.
	pub resets: u64,
}

impl FrequencySketch {
	const SEED: [u64; 4] = [0xc3a5_c85c_97cb_3127, 0xb492_b66f_be98_f273, 0x9ae1_6a3b_2f90_404f, 0xcbf2_9ce4_8422_2325];
	const RESET_MASK: u64 = 0x7777_7777_7777_7777;
	const ONE_MASK: u64 = 0x1111_1111_1111_1111;
	const MIN_WORDS: usize = 64;

	pub fn with_capacity(entries: usize) -> Self {
		let mut sketch = FrequencySketch { table: Vec::new(), size: 0, resets: 0 };

		sketch.ensure_capacity(entries);
		sketch
	}

	/// Grows the table to the next power of two at or over `entries` words, clearing it: the history is lost, as in
	/// Caffeine's `ensureCapacity`.
	pub fn ensure_capacity(&mut self, entries: usize) {
		let want = entries.max(Self::MIN_WORDS).next_power_of_two();

		if want > self.table.len() {
			self.table = vec![0; want];
			self.size = 0;
		}
	}

	/// Increments between agings, and the hill climber's sample: 10 x the table's words.
	pub fn sample_size(&self) -> u64 {
		10 * self.table.len() as u64
	}

	pub fn words(&self) -> usize {
		self.table.len()
	}

	/// murmur3's finalizer: the object map hashes the same key for its shards and buckets.
	fn spread(key: HashedKey) -> u64 {
		let mut h = key;

		h ^= h >> 33;
		h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
		h ^= h >> 33;
		h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);

		h ^ (h >> 33)
	}

	fn index_of(&self, h: u64, i: usize) -> usize {
		let mut x = h.wrapping_add(Self::SEED[i]).wrapping_mul(Self::SEED[i]);

		x = x.wrapping_add(x >> 32);

		(x as usize) & (self.table.len() - 1)
	}

	/// The estimate: the least of the key's four counters, 0..=15.
	pub fn frequency(&self, key: HashedKey) -> u32 {
		let h = Self::spread(key);
		let start = ((h & 3) << 2) as u32;

		(0..4)
			.map(|i| ((self.table[self.index_of(h, i)] >> ((start + i as u32) << 2)) & 0xf) as u32)
			.min()
			.unwrap_or(0)
	}

	/// One access: each of the key's counters not yet at 15 goes up by one; at the sample size every counter halves.
	pub fn increment(&mut self, key: HashedKey) {
		let h = Self::spread(key);
		let start = ((h & 3) << 2) as u32;
		let mut added = false;

		for i in 0..4 {
			let index = self.index_of(h, i);
			let offset = (start + i as u32) << 2;
			let mask = 0xf_u64 << offset;

			if self.table[index] & mask != mask {
				self.table[index] += 1 << offset;
				added = true;
			}
		}

		if added {
			self.size += 1;

			if self.size >= self.sample_size() {
				self.reset();
			}
		}
	}

	/// Halves every counter (Caffeine's aging), and the increment count by what the halving took off.
	fn reset(&mut self) {
		let mut odd = 0u64;

		for word in &mut self.table {
			odd += u64::from((*word & Self::ONE_MASK).count_ones());
			*word = (*word >> 1) & Self::RESET_MASK;
		}

		self.size = (self.size >> 1).saturating_sub(odd >> 2);
		self.resets += 1;
	}
}

/// In the layer's ghost slot only for its DRAM: it remembers no keys.
impl Ghost for FrequencySketch {
	const PRESENT: bool = false;

	fn sized_for(_max_size: CacheSize) -> Self {
		FrequencySketch::with_capacity(0)
	}

	fn contains(&self, _key: HashedKey) -> bool {
		false
	}

	fn insert(&mut self, _key: HashedKey) {}
	fn remove(&mut self, _key: HashedKey) {}

	fn clear(&mut self) {
		self.table.iter_mut().for_each(|word| *word = 0);
		self.size = 0;
	}

	fn set_window(&mut self, _entries: usize) {}

	fn dram_bytes(&self) -> CacheSize {
		(self.table.len() * 8) as CacheSize
	}

	fn allocated_bytes(&self) -> u64 {
		(self.table.capacity() * 8) as u64
	}
}

/// W-TinyLFU's state.
pub struct WTinyLfu {
	/// The policy string's window share, and whether the hill climber moves the window from there.
	share: f64,
	adaptive: bool,

	max_size: CacheSize,
	window_capacity: CacheSize,

	/// Whether the last check found the window at least the whole fast tier (warned).
	filled: bool,

	/// Set at the first eviction: the cache is full, so a key leaving the window duels for its place.
	evicting: bool,

	rng: u64,

	// The hill climber.
	hits: u64,
	misses: u64,
	prev_hit_rate: f64,
	step: f64,

	// Counters for the `WTLFU` lines.
	requests: u64,
	pub duels: u64,
	pub admitted: u64,
	pub rejected: u64,
	pub random_admits: u64,
	pub climbs: u64,
	pub shrink_moves: u64,
}

/// `PaperPolicy::WTinyLfuCompactHybrid` and `PaperPolicy::WTinyLfuAdaptiveCompactHybrid`.
pub type WTinyLfuCompactHybridStack = TieredStack<WTinyLfu>;

impl TieredStack<WTinyLfu> {
	pub fn new(share: f64, adaptive: bool, max_size: CacheSize, fast_capacity: CacheSize) -> Self {
		let policy = WTinyLfu {
			share,
			adaptive,
			max_size,
			window_capacity: (share * max_size as f64) as CacheSize,
			filled: false,
			evicting: false,
			rng: 0x9E37_79B9_7F4A_7C15,
			hits: 0,
			misses: 0,
			prev_hit_rate: 0.0,
			step: -CLIMBER_STEP_PERCENT * max_size as f64,
			requests: 0,
			duels: 0,
			admitted: 0,
			rejected: 0,
			random_admits: 0,
			climbs: 0,
			shrink_moves: 0,
		};

		TieredStack::with_ghost(policy, fast_capacity, FrequencySketch::with_capacity(0))
	}

	pub fn window_capacity(&self) -> CacheSize {
		self.policy.window_capacity
	}
}

impl WTinyLfu {
	/// The window's budget and main's: the carve-out clamped to the tier, the reservation charged main first.
	fn budgets(s: &TieredStack<Self>) -> (CacheSize, CacheSize) {
		s.carve_budgets(s.policy.window_capacity, Shares::MainFirst)
	}

	fn protected_capacity(&self) -> CacheSize {
		(PROTECTED_SHARE * self.max_size.saturating_sub(self.window_capacity) as f64) as CacheSize
	}

	/// xorshift64*.
	fn random(&mut self) -> u64 {
		let mut x = self.rng;

		x ^= x >> 12;
		x ^= x << 25;
		x ^= x >> 27;
		self.rng = x;

		x.wrapping_mul(0x2545_F491_4F6C_DD1D)
	}

	/// TinyLFU's admission (Caffeine's `admit`): the candidate is let in over the victim if it is more frequent, or,
	/// warm (6+), by a 1-in-128 chance.
	fn admits(s: &mut TieredStack<Self>, candidate: HashedKey, victim: HashedKey) -> bool {
		let (c, v) = (s.ghost.frequency(candidate), s.ghost.frequency(victim));

		if c > v {
			return true;
		}

		if c >= ADMIT_HASHDOS_THRESHOLD && s.policy.random() & 127 == 0 {
			s.policy.random_admits += 1;

			return true;
		}

		false
	}

	/// Makes room in the window for `incoming` bytes: its LRU tail leaves while it is over its drain target.
	fn make_window_room(s: &mut TieredStack<Self>, incoming: CacheSize) {
		let target = drain_target::bytes(<Self as TierPolicy>::budget(s, WINDOW));

		while s.lane_bytes(WINDOW) + incoming > target {
			let Some(x) = s.tail(WINDOW) else { break };

			Self::leave_window(s, x);
		}
	}

	/// The window shrank (a climb down, a resize): its LRU tail goes to probation's front, slow, with no duel, while it
	/// is over its drain target (Caffeine's `decreaseWindow`).
	fn shrink_window(s: &mut TieredStack<Self>) {
		let target = drain_target::bytes(<Self as TierPolicy>::budget(s, WINDOW));

		while s.lane_bytes(WINDOW) > target {
			let Some(x) = s.tail(WINDOW) else { break };

			s.policy.shrink_moves += 1;
			s.to_front(x, PROBATION, true, Push::IfPromoted);
		}
	}

	/// The window's tail `x` leaves: to probation while the cache is not full, else by a duel with main's victim.
	fn leave_window(s: &mut TieredStack<Self>, x: HashedKey) {
		let victim = match s.policy.evicting {
			true => s.tail(PROBATION).or_else(|| s.tail(PROTECTED)),
			false => None,
		};

		let Some(v) = victim else {
			s.to_front(x, PROBATION, true, Push::IfPromoted);

			return;
		};

		s.policy.duels += 1;

		if Self::admits(s, x, v) {
			s.policy.admitted += 1;
			Self::reject(s, v);
			s.to_front(x, PROBATION, true, Push::IfPromoted);
		} else {
			s.policy.rejected += 1;
			Self::reject(s, x);
		}
	}

	/// A duel's loser to REJECTED's front, in the tier it is in: no migration for a key about to be evicted. A fast
	/// one shrinks protected's fast budget (see `budget`), so protected settles against it.
	fn reject(s: &mut TieredStack<Self>, key: HashedKey) {
		let slow = s.tier_of(key) != Some(Tier::Fast);

		s.to_front(key, REJECTED, slow, Push::IfPromoted);

		if !slow {
			s.settle(PROTECTED);
		}
	}

	/// Protected's LRU tail to probation's front, slow, while protected is over its share of main.
	fn cap_protected(s: &mut TieredStack<Self>) {
		let cap = s.policy.protected_capacity();

		while s.lane_bytes(PROTECTED) > cap {
			let Some(tail) = s.tail(PROTECTED) else { break };

			s.to_front(tail, PROBATION, true, Push::IfPromoted);
		}
	}

	/// One request: the sketch, the climber's sample, the report.
	fn count(s: &mut TieredStack<Self>, key: HashedKey, hit: bool) {
		s.ghost.increment(key);

		match hit {
			true => s.policy.hits += 1,
			false => s.policy.misses += 1,
		}

		s.policy.requests += 1;

		if s.policy.adaptive {
			Self::climb(s);
		}

		if s.policy.requests % REPORT_EVERY == 0 {
			Self::report(s);
		}
	}

	/// Caffeine's hill climber (`determineAdjustment` and the window resize it drives).
	fn climb(s: &mut TieredStack<Self>) {
		let sample = s.ghost.sample_size();
		let limit = s.policy.max_size.min(s.fast_capacity()) as f64;
		let p = &mut s.policy;
		let requests = p.hits + p.misses;

		if requests < sample {
			return;
		}

		let rate = p.hits as f64 / requests as f64;
		let change = rate - p.prev_hit_rate;
		let amount = if change >= 0.0 { p.step } else { -p.step };

		p.step = match change.abs() >= CLIMBER_RESTART_THRESHOLD {
			true => CLIMBER_STEP_PERCENT * p.max_size as f64 * amount.signum(),
			false => CLIMBER_STEP_DECAY_RATE * amount,
		};
		p.prev_hit_rate = rate;
		p.hits = 0;
		p.misses = 0;
		p.climbs += 1;

		let before = p.window_capacity;

		p.window_capacity = (before as f64 + amount).clamp(0.0, limit) as CacheSize;

		eprintln!(
			"WTLFUCLIMB climb={} requests={} hit_rate={rate:.4} change={change:+.4} amount_mb={:.1} window_mb={:.1}->{:.1} next_step_mb={:.1}",
			p.climbs,
			requests,
			amount / MB,
			before as f64 / MB,
			p.window_capacity as f64 / MB,
			p.step / MB,
		);

		Self::shrink_window(s);
	}

	fn report(s: &TieredStack<Self>) {
		let p = &s.policy;

		eprintln!(
			"WTLFU requests={} entries={} window_mb={:.1} window_used_mb={:.1} probation_mb={:.1} protected_mb={:.1} rejected_waiting={} duels={} admitted={} rejected={} random_admits={} climbs={} sketch_mb={:.1} sketch_resets={} shrink_moves={} rejected_fast_mb={:.1} protected_fast_mb={:.1}",
			p.requests,
			s.len(),
			p.window_capacity as f64 / MB,
			s.lane_bytes(WINDOW) as f64 / MB,
			s.lane_bytes(PROBATION) as f64 / MB,
			s.lane_bytes(PROTECTED) as f64 / MB,
			s.lane_len(REJECTED),
			p.duels,
			p.admitted,
			p.rejected,
			p.random_admits,
			p.climbs,
			s.ghost.dram_bytes() as f64 / MB,
			s.ghost.resets,
			p.shrink_moves,
			s.lane_fast_bytes(REJECTED) as f64 / MB,
			s.lane_fast_bytes(PROTECTED) as f64 / MB,
		);
	}

	/// One warning when the window is at least the whole fast tier (protected then has no fast segment).
	fn warn(s: &mut TieredStack<Self>) {
		let fast = s.fast_capacity();

		if newly_fills(s.policy.window_capacity, fast, &mut s.policy.filled) {
			eprintln!(
				"w-tinylfu-compact-hybrid: the window ({} bytes) meets or exceeds the fast tier ({fast} bytes); protected gets no fast segment.",
				s.policy.window_capacity,
			);
		}
	}
}

impl TierPolicy for WTinyLfu {
	type Layout = WindowProbationProtected;
	type Ghost = FrequencySketch;

	const ADMIT: Lane = WINDOW;

	/// The window is policed by its own admissions (it has no spill); protected is the split lane to settle.
	const RESETTLE: &'static [Lane] = &[PROTECTED];
	const ON_TIER_RESIZE: &'static [Lane] = &[PROTECTED];
	const ON_RESIZE: &'static [Lane] = &[PROTECTED];

	fn is_policy(&self, policy: &PaperPolicy) -> bool {
		match policy {
			PaperPolicy::WTinyLfuCompactHybrid(w) => !self.adaptive && *w == self.share,
			PaperPolicy::WTinyLfuAdaptiveCompactHybrid(w) => self.adaptive && *w == self.share,
			_ => false,
		}
	}

	fn hit(s: &mut TieredStack<Self>, key: HashedKey) {
		Self::count(s, key, true);

		if let Some(structural) = s.structural_of(key) {
			Self::touch(s, key, structural);
		}
	}

	/// A re-set is an access: counted in the sketch (not in the climber's sample, which counts requests), resized,
	/// touched; a window key that grew re-polices the window.
	fn overwrite(s: &mut TieredStack<Self>, key: HashedKey, m: Meta) {
		s.ghost.increment(key);

		let Some((lane, grew)) = s.resize_key(key, m) else { return };

		Self::touch(s, key, m.structural);

		if grew && lane == WINDOW {
			Self::make_window_room(s, 0);
		}
	}

	fn admit(s: &mut TieredStack<Self>, key: HashedKey, m: Meta) {
		// Grown first: a resize clears the table, and would take this access with it.
		let entries = s.len() + 1;

		s.ghost.ensure_capacity(entries);
		Self::count(s, key, false);

		if m.structural {
			s.place(key, m, PROBATION, End::Front);

			return;
		}

		Self::make_window_room(s, m.migrating());
		s.place(key, m, WINDOW, End::Front);
	}

	fn touch(s: &mut TieredStack<Self>, key: HashedKey, structural: bool) {
		match s.lane_of(key) {
			None => {},
			Some(WINDOW) if !structural => s.to_front(key, WINDOW, false, Push::IfPromoted),
			Some(WINDOW) => s.to_front(key, PROBATION, true, Push::IfPromoted),
			Some(PROTECTED) => s.to_front(key, PROTECTED, structural, Push::IfPromoted),
			Some(_) => {
				s.to_front(key, PROTECTED, structural, Push::IfPromoted);
				Self::cap_protected(s);
			},
		}
	}

	fn victim(s: &mut TieredStack<Self>) -> Option<HashedKey> {
		s.policy.evicting = true;

		s.evict_tail(REJECTED)
			.or_else(|| s.evict_tail(PROBATION))
			.or_else(|| s.evict_tail(PROTECTED))
			.or_else(|| s.evict_tail(WINDOW))
	}

	/// The window and protected settle against their carve of the fast tier, protected less REJECTED's fast bytes;
	/// REJECTED never settles.
	fn budget(s: &TieredStack<Self>, lane: Lane) -> CacheSize {
		let (window, main) = Self::budgets(s);

		match lane {
			WINDOW => window,
			REJECTED => s.fast_capacity(),
			_ => main.saturating_sub(s.lane_fast_bytes(REJECTED)),
		}
	}

	fn resized(s: &mut TieredStack<Self>, max_size: CacheSize) {
		s.policy.max_size = max_size;
		s.policy.window_capacity = match s.policy.adaptive {
			true => s.policy.window_capacity.min(max_size),
			false => (s.policy.share * max_size as f64) as CacheSize,
		};

		Self::warn(s);
		Self::shrink_window(s);
	}

	fn tier_resized(s: &mut TieredStack<Self>) {
		Self::warn(s);
		Self::shrink_window(s);
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use super::super::tiered_stack::testing::{audit, books_match_the_queue_after_every_operation};

	const MAX: CacheSize = 100_000;
	const FAST: CacheSize = 50_000;

	/// A 10% window (10 keys of 1,000 B) over a 100-key cache, half of it fast. Tests pin the drain target at the
	/// fixture's 0.95 (the default is 0.85), so the window holds 9 keys.
	fn stack() -> WTinyLfuCompactHybridStack {
		WTinyLfuCompactHybridStack::new(0.1, false, MAX, FAST)
	}

	fn migrations(s: &mut WTinyLfuCompactHybridStack) -> Vec<(HashedKey, Tier)> {
		s.drain_tier_migrations()
	}

	#[test]
	fn the_sketch_counts_saturates_at_15_and_halves() {
		let mut sk = FrequencySketch::with_capacity(1024);

		for _ in 0..5 {
			sk.increment(42);
		}

		assert_eq!(sk.frequency(42), 5);
		assert_eq!(sk.frequency(43), 0);

		for _ in 0..20 {
			sk.increment(42);
		}

		assert_eq!(sk.frequency(42), 15);

		sk.reset();
		assert_eq!(sk.frequency(42), 7);
		assert_eq!(sk.resets, 1);
		assert_eq!(sk.dram_bytes(), 1024 * 8);
	}

	#[test]
	fn the_sketch_ages_itself_after_ten_times_its_words() {
		let mut sk = FrequencySketch::with_capacity(64);

		for key in 0..(10 * 64) as HashedKey {
			sk.increment(key);
		}

		assert!(sk.resets >= 1, "640 distinct increments in a 64-word sketch age it");
	}

	#[test]
	fn the_sketch_grows_and_forgets() {
		let mut sk = FrequencySketch::with_capacity(0);

		assert_eq!(sk.words(), 64);
		sk.increment(7);
		sk.ensure_capacity(100);
		assert_eq!(sk.words(), 128);
		assert_eq!(sk.frequency(7), 0);
		sk.ensure_capacity(50);
		assert_eq!(sk.words(), 128, "never shrinks");
	}

	#[test]
	fn new_keys_fill_the_window_in_dram_and_spill_to_probation_slow_before_the_cache_is_full() {
		let _pin = drain_target::pin(drain_target::FIXTURE_RATIO);
		let mut s = stack();

		for key in 1..=12 {
			s.insert(key, 1_000);
		}

		// A 10,000 B window at a 0.95 drain target holds 9 keys: the three oldest went to probation, demoted.
		assert_eq!(s.lane_len(WINDOW), 9);
		assert_eq!(s.lane_len(PROBATION), 3);
		assert_eq!(s.placement_of(1), Some(Tier::Slow));
		assert_eq!(s.placement_of(12), Some(Tier::Fast));
		assert_eq!(migrations(&mut s), vec![(1, Tier::Slow), (2, Tier::Slow), (3, Tier::Slow)]);
		assert_eq!(s.policy.duels, 0, "no duel before the first eviction");
		audit(&s, 0);
	}

	#[test]
	fn a_probation_hit_is_promoted_to_protected_and_a_window_hit_moves_nothing() {
		let _pin = drain_target::pin(drain_target::FIXTURE_RATIO);
		let mut s = stack();

		for key in 1..=12 {
			s.insert(key, 1_000);
		}

		migrations(&mut s);
		s.update(2);
		assert_eq!((s.lane_of(2), s.placement_of(2)), (Some(PROTECTED), Some(Tier::Fast)));
		assert_eq!(migrations(&mut s), vec![(2, Tier::Fast)]);

		s.update(12);
		assert_eq!(s.lane_of(12), Some(WINDOW));
		assert!(migrations(&mut s).is_empty());
		audit(&s, 0);
	}

	/// Fill the cache, start evicting, then send a frequent key and a one-hit key through the window.
	#[test]
	fn after_the_first_eviction_the_window_tail_duels_and_the_loser_is_evicted_next() {
		let _pin = drain_target::pin(drain_target::FIXTURE_RATIO);
		let mut s = stack();

		// Sized up front: a resize at the 65th key would clear the counts and leave main's keys at 0.
		s.ghost.ensure_capacity(1024);

		for key in 1..=100 {
			s.insert(key, 1_000);
		}

		// Main's keys get a little history: two hits each for keys 1..=40.
		for key in 1..=40 {
			s.update(key);
			s.update(key);
		}

		s.evict_one();
		assert!(s.policy.evicting);
		migrations(&mut s);

		// Key 500 has 5 accesses before its set (6 with it): when it reaches the window's tail it beats probation's
		// tail, while the one-access keys ahead of it tie theirs and lose.
		for _ in 0..5 {
			s.ghost.increment(500);
		}

		s.insert(500, 1_000);

		// Push 500 to the window's tail with brand-new one-access keys, and count the duels.
		let before = s.policy.duels;

		for key in 1001..=1009 {
			s.insert(key, 1_000);
		}

		assert!(s.policy.duels > before, "keys leaving a full cache's window duel");

		// 500 (6 accesses) beat whatever it met; the one-access keys that left before it lost or tied.
		assert_eq!(s.lane_of(500), Some(PROBATION), "the frequent key was admitted");
		assert!(s.policy.rejected > 0);

		// Every loser waits in REJECTED, and eviction takes them first.
		let waiting = s.lane_len(REJECTED);

		assert!(waiting > 0);

		for _ in 0..waiting {
			let victim = s.evict_one().expect("a victim");

			assert!(victim != 500);
		}

		assert_eq!(s.lane_len(REJECTED), 0);
		audit(&s, 0);
	}

	#[test]
	fn a_rejected_window_key_is_never_copied_to_cxl() {
		let _pin = drain_target::pin(drain_target::FIXTURE_RATIO);
		let mut s = stack();

		s.ghost.ensure_capacity(1024);

		for key in 1..=100 {
			s.insert(key, 1_000);
		}

		// Make main's victims frequent, so new one-access keys lose.
		for _ in 0..3 {
			for key in 1..=100 {
				s.ghost.increment(key);
			}
		}

		s.evict_one();
		migrations(&mut s);

		for key in 2001..=2020 {
			s.insert(key, 1_000);
		}

		let rejected_new: Vec<HashedKey> = (2001..=2020).filter(|k| s.lane_of(*k) == Some(REJECTED)).collect();

		assert!(!rejected_new.is_empty(), "one-access keys lost their duels");

		let moved = migrations(&mut s);

		for key in &rejected_new {
			assert_eq!(s.placement_of(*key), Some(Tier::Fast), "a losing window key stays in DRAM");
			assert!(!moved.iter().any(|(k, _)| k == key), "and no migration is queued for it");
		}

		audit(&s, 0);
	}

	#[test]
	fn protected_over_eighty_percent_of_main_spills_its_tail_to_probation() {
		let _pin = drain_target::pin(drain_target::FIXTURE_RATIO);
		// No window to speak of: main is the whole cache, protected at most 80 keys of 1,000 B.
		let mut s = WTinyLfuCompactHybridStack::new(0.0, false, MAX, 1_000_000);

		for key in 1..=100 {
			s.insert(key, 1_000);
		}

		// Key 100, the newest, is the window's one key (a zero window still holds the key just set).
		for key in 1..=99 {
			s.update(key);
		}

		assert_eq!(s.lane_of(100), Some(WINDOW));
		assert_eq!(s.lane_bytes(PROTECTED), 80_000);
		assert_eq!((s.lane_len(PROTECTED), s.lane_len(PROBATION)), (80, 19));
		// The oldest protected keys were the first ones hit: they went back to probation.
		assert_eq!(s.lane_of(1), Some(PROBATION));
		assert_eq!(s.lane_of(99), Some(PROTECTED));
		audit(&s, 0);
	}

	#[test]
	fn eviction_order_is_rejected_probation_protected_window() {
		let _pin = drain_target::pin(drain_target::FIXTURE_RATIO);
		let mut s = stack();

		for key in 1..=12 {
			s.insert(key, 1_000);
		}

		s.update(3);
		// Probation holds 1 and 2 (3 is protected); the window 4..=12.
		assert_eq!(s.evict_one(), Some(1));
		assert_eq!(s.evict_one(), Some(2));
		assert_eq!(s.evict_one(), Some(3));
		assert_eq!(s.evict_one(), Some(4));
	}

	#[test]
	fn a_structural_new_key_goes_to_probation_slow() {
		let mut s = WTinyLfuCompactHybridStack::new(0.1, false, MAX, 5_000);

		s.insert(1, 6_000);
		assert_eq!((s.lane_of(1), s.placement_of(1)), (Some(PROBATION), Some(Tier::Slow)));
		assert!(migrations(&mut s).is_empty());
	}

	#[test]
	fn the_climber_moves_the_window_once_a_sample_is_counted() {
		let mut s = WTinyLfuCompactHybridStack::new(0.01, true, 1_000_000, 500_000);
		let start = s.window_capacity();
		// The sketch is 64 words until there are more keys: a sample is 640 requests.
		let sample = s.ghost.sample_size();

		for key in 0..sample as HashedKey {
			s.insert(key % 50, 100);
			s.update(key % 50);
		}

		assert!(s.policy.climbs >= 1, "{} requests climb at least once", 2 * sample);
		// The first step is -6.25% of the cache from 1%: down to 0.
		assert!(s.window_capacity() < start, "{} -> {}", start, s.window_capacity());
	}

	/// The c7 crash: a climb down in a full cache whose main is frequent. Dueled, every key the window gives up would
	/// lose and wait in REJECTED, fast; handed over, they go to probation, slow, and the fast tier gets its bytes back.
	#[test]
	fn a_climb_down_hands_the_window_to_probation_without_a_duel() {
		let _pin = drain_target::pin(drain_target::FIXTURE_RATIO);
		let mut s = WTinyLfuCompactHybridStack::new(0.1, true, MAX, FAST);

		s.ghost.ensure_capacity(1024);

		for key in 1..=100 {
			s.insert(key, 1_000);
		}

		for _ in 0..3 {
			for key in 1..=100 {
				s.ghost.increment(key);
			}
		}

		s.evict_one();
		assert!(s.policy.evicting);
		migrations(&mut s);
		assert_eq!(s.lane_len(WINDOW), 9);

		let before = (s.policy.duels, s.policy.rejected, s.lane_len(REJECTED));

		// A sample that did better than the last keeps the first step's direction: -6.25% of the cache, 10,000 B to
		// 3,750 B, which holds 3 keys at the 0.95 drain target.
		s.policy.hits = s.ghost.sample_size();
		WTinyLfu::climb(&mut s);
		assert_eq!(s.window_capacity(), 3_750);
		assert_eq!(s.lane_len(WINDOW), 3);
		assert_eq!((s.policy.duels, s.policy.rejected, s.lane_len(REJECTED)), before, "no duel, no loser");
		assert_eq!(s.policy.shrink_moves, 6);

		// The window's six oldest (92..=97) went to probation, slow: six demotions.
		for key in 92..=97 {
			assert_eq!((s.lane_of(key), s.placement_of(key)), (Some(PROBATION), Some(Tier::Slow)), "key {key}");
		}

		let moved = migrations(&mut s);

		assert_eq!(moved, (92..=97).map(|k| (k, Tier::Slow)).collect::<Vec<_>>());
		assert_eq!(s.lane_fast_bytes(WINDOW), 3_000);
		audit(&s, 0);
	}

	/// Fast losers waiting in REJECTED come out of protected's fast budget, so the lanes' fast bytes stay within the
	/// window's carve plus main's.
	#[test]
	fn rejected_fast_bytes_come_out_of_protecteds_fast_budget() {
		let _pin = drain_target::pin(drain_target::FIXTURE_RATIO);
		let mut s = stack();

		s.ghost.ensure_capacity(1024);

		for key in 1..=100 {
			s.insert(key, 1_000);
		}

		// Thirty probation hits fill protected's fast segment.
		for key in 1..=30 {
			s.update(key);
		}

		let main = WTinyLfu::budgets(&s).1;

		assert_eq!(<WTinyLfu as TierPolicy>::budget(&s, PROTECTED), main);
		assert!(s.lane_fast_bytes(PROTECTED) > 0);

		// Main frequent, the cache evicting: one-access keys leave the window, lose, and wait in REJECTED, fast.
		for _ in 0..3 {
			for key in 1..=100 {
				s.ghost.increment(key);
			}
		}

		s.evict_one();

		for key in 2001..=2020 {
			s.insert(key, 1_000);
		}

		let rejected_fast = s.lane_fast_bytes(REJECTED);
		let (window, main) = WTinyLfu::budgets(&s);

		assert!(rejected_fast > 0, "one-access keys lost and wait in DRAM");
		assert_eq!(<WTinyLfu as TierPolicy>::budget(&s, PROTECTED), main.saturating_sub(rejected_fast));
		assert!(
			s.lane_fast_bytes(PROTECTED) <= drain_target::bytes(main.saturating_sub(rejected_fast)),
			"protected's fast segment {} settled against {} less {rejected_fast}",
			s.lane_fast_bytes(PROTECTED),
			main,
		);

		let fast: CacheSize = (0..4).map(|lane| s.lane_fast_bytes(lane)).sum();

		assert!(fast <= window + main, "fast {fast} over window {window} + main {main}");
		audit(&s, 0);
	}

	#[test]
	fn the_policy_strings_parse_print_and_are_hybrid() {
		use std::str::FromStr;

		for (text, policy) in [
			("w-tinylfu-compact-hybrid-0.01", PaperPolicy::WTinyLfuCompactHybrid(0.01)),
			("w-tinylfu-adaptive-compact-hybrid-0.01", PaperPolicy::WTinyLfuAdaptiveCompactHybrid(0.01)),
			("w-tinylfu-compact-hybrid-0.2", PaperPolicy::WTinyLfuCompactHybrid(0.2)),
		] {
			let parsed = PaperPolicy::from_str(text).unwrap_or_else(|_| panic!("{text} parses"));

			assert_eq!(parsed, policy);
			assert_eq!(parsed.to_string(), text);
			assert!(parsed.is_hybrid());
		}

		assert!(PaperPolicy::from_str("w-tinylfu-compact-hybrid-1.5").is_err());
		assert!(PaperPolicy::from_str("w-tinylfu-compact-hybrid-x").is_err());
	}

	#[test]
	fn is_policy_names_the_share_and_the_mode() {
		let fixed = WTinyLfuCompactHybridStack::new(0.01, false, MAX, FAST);
		let adaptive = WTinyLfuCompactHybridStack::new(0.01, true, MAX, FAST);

		assert!(fixed.is_policy(&PaperPolicy::WTinyLfuCompactHybrid(0.01)));
		assert!(!fixed.is_policy(&PaperPolicy::WTinyLfuCompactHybrid(0.02)));
		assert!(!fixed.is_policy(&PaperPolicy::WTinyLfuAdaptiveCompactHybrid(0.01)));
		assert!(adaptive.is_policy(&PaperPolicy::WTinyLfuAdaptiveCompactHybrid(0.01)));
	}

	#[test]
	fn the_books_match_the_queues_after_every_operation() {
		let (demoted, promoted) = books_match_the_queue_after_every_operation(WTinyLfuCompactHybridStack::new(0.05, false, 200_000, 20_000));

		assert!(demoted > 0 && promoted > 0, "demoted {demoted}, promoted {promoted}");

		let (demoted, promoted) = books_match_the_queue_after_every_operation(WTinyLfuCompactHybridStack::new(0.05, true, 200_000, 20_000));

		assert!(demoted > 0 && promoted > 0, "adaptive: demoted {demoted}, promoted {promoted}");
	}
}
