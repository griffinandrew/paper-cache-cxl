/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, sw): THE SWITCHBACK GUARD (`PAPER_SWITCHBACK=1`, with the promotion ledger,
//! `crate::ledger`). Promotion as a whole is switched on and off in windows of `WINDOW` ledger epochs (1 s each), and
//! each window's client time per request is measured end to end, with no model of S, cost or interference: the
//! sampled GET time (every `GET_STAGES_EVERY`-th GET of a thread, every outcome, hash to event, `get_stages`) plus
//! the sampled SET time (one in `SET_EVERY` of a thread's tiered `set` calls, admission to commit) times the sampled
//! SETs per sampled GET. A window's first `WASHOUT` epochs are not measured (the previous window's moves and their
//! DRAM state still run off).
//!
//! * LEARNING: the first `LEARN` windows alternate on, off.
//! * THEN: the chosen state is the faster one by the mean, over the last `PAIRS` sandwiches, of each window that ran
//!   between two windows of the other state against their mean (on minus off): a linear drift both states share
//!   cancels, whichever order they ran in. A test window runs the other state between two of the chosen one: every
//!   `TEST_EVERY`-th window, or every `TEST_EVERY_SURE`-th once the choice is SURE (the last 4 sandwiches agree in
//!   sign with the mean, which is at least 2 standard errors from 0).
//! * OFF: a slow hit skips the promotion check (`PaperCache::send_get`, swc), and `ledger::admits` refuses any hit
//!   checked just before the switch (the ledger's rule and its explorations): fixed placement.
//!
//! Lines: `SWITCHBACK on: ...` (start), `SWITCHBACK window ...` (each window), `SWITCHBACK_STATS ...` (shutdown).

use std::{
	cell::Cell,
	sync::{
		Mutex, OnceLock, PoisonError,
		atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
	},
};

/// Ledger epochs per window.
pub const WINDOW: u32 = 5;
/// Epochs at a window's start that are not measured.
pub const WASHOUT: u32 = 1;
/// Windows of the learning phase (alternating on, off).
pub const LEARN: u32 = 4;
/// Pairs the decision averages over.
pub const PAIRS: usize = 8;
/// After learning, every this-many-th window runs the other state; once the choice is sure, every
/// `TEST_EVERY_SURE`-th.
pub const TEST_EVERY: u32 = 4;
pub const TEST_EVERY_SURE: u32 = 12;
/// One in this many of a thread's SETs is timed.
pub const SET_EVERY: u32 = 16;
/// A thread folds its samples in every this many.
const FLUSH: u32 = 64;

fn env1(key: &str) -> bool {
	std::env::var(key).is_ok_and(|v| v.trim() == "1")
}

/// Whether the switchback guard is on: `PAPER_SWITCHBACK=1` with the ledger; one load after the first call.
#[inline]
pub fn on() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();

	*ON.get_or_init(|| {
		let asked = env1("PAPER_SWITCHBACK");
		let on = asked && crate::ledger::on();

		if asked && !on {
			eprintln!("SWITCHBACK WARNING: PAPER_SWITCHBACK=1 needs the promotion ledger (PAPER_LEDGER=1): off");
		}

		if on {
			eprintln!(
				"SWITCHBACK on: window_epochs={WINDOW} washout_epochs={WASHOUT} learn_windows={LEARN} pairs={PAIRS} \
				 test_every={TEST_EVERY} set_every={SET_EVERY} metric=sampled GET ns + SETs per GET x sampled SET ns; \
				 off = slow hits skip the promotion check (swc)"
			);
		}

		on
	})
}

/// Promotion's state for this window (on outside the guard).
static PROMO_ON: AtomicBool = AtomicBool::new(true);

/// Whether promotions may go now: always without the guard, else the window's state (`ledger::admits`).
#[inline]
pub fn promotions_allowed() -> bool {
	!on() || PROMO_ON.load(Relaxed)
}

static GET_TICKS: AtomicU64 = AtomicU64::new(0);
static GET_N: AtomicU64 = AtomicU64::new(0);
static SET_TICKS: AtomicU64 = AtomicU64::new(0);
static SET_N: AtomicU64 = AtomicU64::new(0);

struct Local {
	get: Cell<(u64, u32)>,
	set: Cell<(u64, u32)>,
	set_tick: Cell<u32>,
}

impl Local {
	fn flush(&self) {
		let (t, n) = self.get.replace((0, 0));

		if n != 0 {
			GET_TICKS.fetch_add(t, Relaxed);
			GET_N.fetch_add(u64::from(n), Relaxed);
		}

		let (t, n) = self.set.replace((0, 0));

		if n != 0 {
			SET_TICKS.fetch_add(t, Relaxed);
			SET_N.fetch_add(u64::from(n), Relaxed);
		}
	}
}

impl Drop for Local {
	fn drop(&mut self) {
		self.flush();
	}
}

thread_local! {
	static LOCAL: Local = const { Local { get: Cell::new((0, 0)), set: Cell::new((0, 0)), set_tick: Cell::new(0) } };
}

/// A timed GET's total ticks, any outcome (`get_stages::finish`).
#[inline]
pub fn note_get(ticks: u64) {
	if !on() {
		return;
	}

	let _ = LOCAL.try_with(|l| {
		let (t, n) = l.get.get();

		l.get.set((t + ticks, n + 1));

		if n + 1 >= FLUSH {
			l.flush();
		}
	});
}

/// A SET's start: its tick when this thread times it (one in `SET_EVERY`), else 0.
#[inline]
pub fn set_begin() -> u64 {
	if !on() {
		return 0;
	}

	LOCAL
		.try_with(|l| {
			let n = l.set_tick.get().wrapping_add(1);

			l.set_tick.set(n);

			if n % SET_EVERY == 0 { crate::get_stages::ticks().max(1) } else { 0 }
		})
		.unwrap_or(0)
}

/// A SET's end (`t0` from `set_begin`; 0: not timed).
#[inline]
pub fn set_end(t0: u64) {
	if t0 == 0 {
		return;
	}

	let ticks = crate::get_stages::ticks().saturating_sub(t0);

	let _ = LOCAL.try_with(|l| {
		let (t, n) = l.set.get();

		l.set.set((t + ticks, n + 1));

		if n + 1 >= FLUSH {
			l.flush();
		}
	});
}

/// A window's client ticks per GET: mean GET + (SETs per GET) x mean SET; `None` without GET samples.
pub fn window_allin(get_ticks: u64, get_n: u64, set_ticks: u64, set_n: u64) -> Option<f64> {
	if get_n == 0 {
		return None;
	}

	let get = get_ticks as f64 / get_n as f64;
	let set = if set_n == 0 { 0.0 } else { set_ticks as f64 / set_n as f64 };

	Some(get + set_n as f64 / get_n as f64 * set)
}

/// The guard's decisions, apart from the clock and the counters.
#[derive(Default)]
pub struct Controller {
	/// Windows ended so far.
	pub windows: u32,
	/// Each window: its state and its measure.
	pub history: Vec<(bool, Option<f64>)>,
	/// Sandwich differences, on minus off (ticks per GET).
	pub pairs: Vec<f64>,
	pub chosen: bool,
	/// Whether the choice is sure (`sure`), and windows of the chosen state since the last test.
	pub sure: bool,
	pub since_test: u32,
}

impl Controller {
	/// The mean of the last `PAIRS` sandwich differences.
	pub fn recent_mean(&self) -> Option<f64> {
		let k = self.pairs.len().min(PAIRS);

		if k == 0 { None } else { Some(self.pairs[self.pairs.len() - k..].iter().sum::<f64>() / k as f64) }
	}

	/// Whether the last 4 sandwiches agree in sign with the mean of the last `PAIRS`, and that mean is at least 2
	/// standard errors from 0.
	pub fn sure_now(&self) -> bool {
		let k = self.pairs.len().min(PAIRS);

		if k < 4 {
			return false;
		}

		let tail = &self.pairs[self.pairs.len() - k..];
		let mean = tail.iter().sum::<f64>() / k as f64;
		let var = tail.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / (k - 1) as f64;
		let se = (var / k as f64).sqrt();

		self.pairs[self.pairs.len() - 4..].iter().all(|d| (*d < 0.0) == (mean < 0.0)) && mean.abs() >= 2.0 * se
	}

	/// The state of learning window `w` (alternating on, off); after learning, the chosen one.
	pub fn state_of(&self, w: u32) -> bool {
		if w < LEARN { w % 2 == 0 } else { self.chosen }
	}

	/// A window in state `state` ended with measure `v`: when the window before it ran the other state between two of
	/// this one's, its sandwich difference (on minus off) is kept; then the choice and the next window's state.
	pub fn end_window(&mut self, state: bool, v: Option<f64>) -> bool {
		self.history.push((state, v));

		let n = self.history.len();

		if n >= 3 {
			let (s0, v0) = self.history[n - 3];
			let (s1, v1) = self.history[n - 2];

			if s0 != s1 && state != s1 {
				if let (Some(a), Some(b), Some(c)) = (v0, v1, v) {
					let around = (a + c) / 2.0;

					self.pairs.push(if s1 { b - around } else { around - b });
				}
			}
		}

		self.windows += 1;
		self.chosen = self.recent_mean().is_none_or(|m| m < 0.0);
		self.sure = self.sure_now();

		if self.windows < LEARN {
			return self.state_of(self.windows);
		}

		// A test only after a window of the chosen state (so it sits between two): `every - 1` chosen windows, then
		// one test, at the current rate.
		let every = if self.sure { TEST_EVERY_SURE } else { TEST_EVERY };

		if state == self.chosen {
			self.since_test += 1;

			if self.since_test + 1 >= every {
				self.since_test = 0;

				return !self.chosen;
			}
		}

		self.chosen
	}
}

struct State {
	ctl: Controller,
	epoch_in_window: u32,
	acc: [u64; 4],
	last: [u64; 4],
	on_windows: u32,
	started: bool,
}

static STATE: Mutex<State> = Mutex::new(State {
	ctl: Controller { windows: 0, history: Vec::new(), pairs: Vec::new(), chosen: true, sure: false, since_test: 0 },
	epoch_in_window: 0,
	acc: [0; 4],
	last: [0; 4],
	on_windows: 0,
	started: false,
});

fn totals() -> [u64; 4] {
	[GET_TICKS.load(Relaxed), GET_N.load(Relaxed), SET_TICKS.load(Relaxed), SET_N.load(Relaxed)]
}

/// The epoch's step (from `ledger::epoch`): the epoch's samples into the window (after the washout), and at a
/// window's end its measure, the pairing, the choice and the next window's state.
pub fn epoch() {
	if !on() {
		return;
	}

	let _ = LOCAL.try_with(Local::flush);

	let mut guard = STATE.lock().unwrap_or_else(PoisonError::into_inner);
	let st = &mut *guard;
	let now = totals();

	if !st.started {
		st.started = true;
		st.last = now;
		PROMO_ON.store(st.ctl.state_of(0), Relaxed);
		return;
	}

	if st.epoch_in_window >= WASHOUT {
		for i in 0..4 {
			st.acc[i] += now[i].wrapping_sub(st.last[i]);
		}
	}

	st.last = now;
	st.epoch_in_window += 1;

	if st.epoch_in_window < WINDOW {
		return;
	}

	let state = PROMO_ON.load(Relaxed);
	let v = window_allin(st.acc[0], st.acc[1], st.acc[2], st.acc[3]);
	let next = st.ctl.end_window(state, v);
	let per_ns = crate::ledger::ticks_per_ns().unwrap_or(1.0);
	let ns = |t: f64| t / per_ns;

	st.on_windows += u32::from(state);
	PROMO_ON.store(next, Relaxed);

	eprintln!(
		"SWITCHBACK window={} state={} allin_ns={} get_samples={} set_samples={} pairs={} recent_mean_diff_ns={} chosen={} sure={} next={}",
		st.ctl.windows - 1,
		if state { "on" } else { "off" },
		v.map_or("-".into(), |x| format!("{:.0}", ns(x))),
		st.acc[1],
		st.acc[3],
		st.ctl.pairs.len(),
		st.ctl.recent_mean().map_or("-".into(), |m| format!("{:.1}", ns(m))),
		if st.ctl.chosen { "on" } else { "off" },
		u8::from(st.ctl.sure),
		if next { "on" } else { "off" }
	);

	st.acc = [0; 4];
	st.epoch_in_window = 0;
}

/// `SWITCHBACK_STATS ...` at shutdown (from `ledger::dump`).
pub fn dump() {
	if !on() {
		return;
	}

	let _ = LOCAL.try_with(Local::flush);

	let st = STATE.lock().unwrap_or_else(PoisonError::into_inner);
	let per_ns = crate::ledger::ticks_per_ns().unwrap_or(1.0);
	let all = if st.ctl.pairs.is_empty() { None } else { Some(st.ctl.pairs.iter().sum::<f64>() / st.ctl.pairs.len() as f64) };
	let t = totals();

	eprintln!(
		"SWITCHBACK_STATS windows={} on_windows={} off_windows={} on_pct={:.1} pairs={} mean_diff_ns={} recent_mean_diff_ns={} \
		 final_chosen={} get_samples={} set_samples={}",
		st.ctl.windows,
		st.on_windows,
		st.ctl.windows - st.on_windows,
		if st.ctl.windows == 0 { 0.0 } else { 100.0 * f64::from(st.on_windows) / f64::from(st.ctl.windows) },
		st.ctl.pairs.len(),
		all.map_or("-".into(), |m| format!("{:.1}", m / per_ns)),
		st.ctl.recent_mean().map_or("-".into(), |m| format!("{:.1}", m / per_ns)),
		if st.ctl.chosen { "on" } else { "off" },
		t[1],
		t[3]
	);
}

#[cfg(test)]
mod sw_tests {
	use super::{Controller, LEARN, PAIRS, TEST_EVERY, TEST_EVERY_SURE, window_allin};

	#[test]
	fn sw_window_allin_weights_sets_per_get() {
		// 100 GETs of 1000 ticks, 10 SETs of 2000: 1000 + 0.1 x 2000.
		assert_eq!(window_allin(100_000, 100, 20_000, 10), Some(1200.0));
		assert_eq!(window_allin(100_000, 100, 0, 0), Some(1000.0));
		assert_eq!(window_allin(0, 0, 20_000, 10), None);
	}

	fn run(mut on_cost: impl FnMut(u32) -> f64, mut off_cost: impl FnMut(u32) -> f64, windows: u32) -> Controller {
		let mut c = Controller { chosen: true, ..Default::default() };
		let mut state = c.state_of(0);

		for w in 0..windows {
			let v = if state { on_cost(w) } else { off_cost(w) };

			state = c.end_window(state, Some(v));
		}

		c
	}

	#[test]
	fn sw_learning_alternates_then_tests_less_once_sure() {
		let c = Controller { chosen: true, ..Default::default() };

		for w in 0..LEARN {
			assert_eq!(c.state_of(w), w % 2 == 0);
		}

		// A clear, steady difference: once sure, about one window in TEST_EVERY_SURE tests the other state.
		let c = run(|w| 900.0 + f64::from(w % 3), |w| 1000.0 + f64::from(w % 3), 200);
		let late = &c.history[100..];
		let tests = late.iter().filter(|(s, _)| !s).count();

		assert!(c.sure);
		assert!(tests * (TEST_EVERY_SURE as usize - 1) <= late.len() && tests * (TEST_EVERY_SURE as usize + 1) >= late.len(), "{tests} of {}", late.len());

		// Sandwiches that flip sign, or a mean within 2 standard errors of 0: not sure (tests stay one in TEST_EVERY).
		let mut c = Controller { chosen: true, ..Default::default() };

		c.pairs = vec![-10.0, 12.0, -8.0, 9.0, -11.0, 10.0, -9.0, 8.0];
		assert!(!c.sure_now());
		c.pairs = vec![-1.0, -30.0, -2.0, -40.0];
		assert!(!c.sure_now(), "agree in sign but noisy");
		c.pairs = vec![-100.0, -95.0, -105.0, -98.0];
		assert!(c.sure_now());
		c.pairs = vec![-100.0, -95.0, -105.0];
		assert!(!c.sure_now(), "under 4 sandwiches");
		assert!(TEST_EVERY < TEST_EVERY_SURE);
	}

	#[test]
	fn sw_keeps_promotion_on_when_on_is_faster() {
		let c = run(|_| 900.0, |_| 1000.0, 40);

		assert!(c.chosen);
		assert!(c.recent_mean().unwrap() < 0.0);
		assert!(c.pairs.len() >= (LEARN / 2) as usize);
		assert!(c.sure);
	}

	#[test]
	fn sw_turns_promotion_off_when_off_is_faster() {
		let c = run(|_| 1020.0, |_| 1000.0, 40);

		assert!(!c.chosen);
		// After learning, most windows run off.
		let off = c.history.iter().skip(LEARN as usize).filter(|(s, _)| !s).count();

		assert!(off * 2 > c.history.len() - LEARN as usize);
		assert!(c.sure);
	}

	#[test]
	fn sw_sandwiches_cancel_a_drift_both_share() {
		// Both states drift up 10 ticks a window; on is 5 ticks faster: every sandwich sees exactly -5, not the drift.
		let c = run(|w| 1000.0 + 10.0 * f64::from(w) - 5.0, |w| 1000.0 + 10.0 * f64::from(w), 200);

		assert!(c.chosen);
		assert!(c.pairs.iter().all(|d| (d + 5.0).abs() < 1e-9), "{:?}", c.pairs);
		assert!(PAIRS <= c.pairs.len());

		// The same drift with off 5 ticks faster: off, though every test now runs later than the window before it.
		let c = run(|w| 1000.0 + 10.0 * f64::from(w) + 5.0, |w| 1000.0 + 10.0 * f64::from(w), 200);

		assert!(!c.chosen);
	}
}
