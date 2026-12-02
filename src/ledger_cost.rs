/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, ldg2): THE LEDGER'S COST MODES (`PAPER_LEDGER_COST`, with the ledger on -- `crate::ledger`;
//! read with its settings, `LEDGER cost on: ...`). What a promotion is charged in its class's window:
//!
//! * `full` (the default): its measured move time -- its `apply_migration_with` call and its room's demotions --
//!   exactly as without this module (SU3L).
//! * `busy`: that time x w, w = clamp((u - FREE) / (1 - FREE), W_MIN, 1), u the busy fraction of the CPUs in the
//!   process's affinity mask (`/proc/self/status` `Cpus_allowed_list`) over the epoch: from `/proc/stat` deltas,
//!   (total - idle - iowait) summed over those CPUs over total summed over them (total = user + nice + system + idle
//!   + iowait + irq + softirq + steal; guest time is in user already), read once an epoch on the tick thread. FREE is
//!   `PAPER_LEDGER_FREE_UTIL` (0.5: under about one busy hardware thread a physical core, moves run on spare
//!   cores), W_MIN `PAPER_LEDGER_W_MIN` (0.1: never quite free -- memory bandwidth). The controller charges an
//!   epoch's measured time at that epoch's w (a count a thread folds in late takes the next epoch's).
//!   `LEDGER cpu u=.. w=..` every 10 epochs.
//! * `budget`: promotions get a fixed budget of spare capacity: a token bucket of move time refilled at
//!   `PAPER_LEDGER_BUDGET_CORES` (0.5) core-seconds a second (every tick, on the tick thread), capped at one epoch's
//!   worth, full at start. The gate refuses a promotion while the bucket is at or under 0 (`budget_refused`); each
//!   promotion's measured move time (its room's demotions included) is debited when it finishes; promotions are
//!   charged 0 to the ledger (they run on capacity set aside for them), so a class with any benefit drifts to k = 1
//!   and the budget decides how many go through. u and w are measured as under busy, for the stats only.
//!
//! `LEDGER_STATS total` gets `mode`, `mean_u`, `mean_w` (over the epochs measured), `u_epochs`,
//! `budget_spent_core_s` and `budget_level_ms`; the ledger adds `budget_refused` and `charged_cost_us`.

use std::{
	str::FromStr,
	sync::{
		Mutex, OnceLock, PoisonError,
		atomic::{AtomicI64, AtomicU64, Ordering::Relaxed},
	},
	time::Duration,
};

/// What a promotion costs the ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
	Full,
	Busy,
	Budget,
}

impl Mode {
	/// `PAPER_LEDGER_COST`'s value, any case.
	pub fn parse(s: &str) -> Option<Mode> {
		match s.trim().to_ascii_lowercase().as_str() {
			"full" => Some(Mode::Full),
			"busy" => Some(Mode::Busy),
			"budget" => Some(Mode::Budget),
			_ => None,
		}
	}

	pub fn name(self) -> &'static str {
		match self {
			Mode::Full => "full",
			Mode::Busy => "busy",
			Mode::Budget => "budget",
		}
	}
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
	pub mode: Mode,
	/// busy: the utilisation under which moves are (nearly) free, and w's floor.
	pub free: f64,
	pub w_min: f64,
	/// budget: the bucket's refill, in cores, and its cap (one epoch's worth), in ns of move time.
	pub cores: f64,
	pub cap_ns: i64,
}

fn parse<T: FromStr>(key: &str) -> Option<T> {
	std::env::var(key).ok().and_then(|v| v.trim().parse::<T>().ok())
}

static CFG: OnceLock<Config> = OnceLock::new();

/// Reads the cost mode's settings, once, with the ledger's (`ledger::config`, which passes its epoch); prints
/// `LEDGER cost on: ...`. Never called with the ledger off, so the mode is then `full`.
pub fn init(epoch: Duration) {
	CFG.get_or_init(|| {
		let raw = std::env::var("PAPER_LEDGER_COST").ok();
		let mode = match raw.as_deref().map(Mode::parse) {
			None => Mode::Full,
			Some(Some(mode)) => mode,
			Some(None) => {
				eprintln!("LEDGER WARNING: PAPER_LEDGER_COST={} is not full, busy or budget: full", raw.as_deref().unwrap_or(""));
				Mode::Full
			},
		};
		let free = parse::<f64>("PAPER_LEDGER_FREE_UTIL").filter(|f| (0.0..1.0).contains(f)).unwrap_or(0.5);
		let w_min = parse::<f64>("PAPER_LEDGER_W_MIN").filter(|w| (0.0..=1.0).contains(w)).unwrap_or(0.1);
		let cores = parse::<f64>("PAPER_LEDGER_BUDGET_CORES").filter(|c| *c > 0.0).unwrap_or(0.5);
		let cap_ns = (cores * epoch.as_nanos() as f64).min(i64::MAX as f64) as i64;

		eprintln!(
			"LEDGER cost on: mode={} free_util={free} w_min={w_min} budget_cores={cores} budget_cap_ms={:.1}",
			mode.name(),
			cap_ns as f64 / 1e6
		);

		if mode != Mode::Full {
			// The first epoch's u is from here.
			CPU.lock().unwrap_or_else(PoisonError::into_inner).prev = read_stat().unwrap_or_default();
		}

		if mode == Mode::Budget {
			BUCKET.set(cap_ns);
			LAST_TICK_NS.store(crate::ledger::clock(), Relaxed);
		}

		Config { mode, free, w_min, cores, cap_ns }
	});
}

/// The cost mode (`full` until `init`, and with the ledger off).
#[inline]
pub fn mode() -> Mode {
	CFG.get().map_or(Mode::Full, |c| c.mode)
}

/// busy's weight at utilisation `u`: clamp((u - free) / (1 - free), w_min, 1); `w_min` for a `free` of 1 or more.
pub fn weight(u: f64, free: f64, w_min: f64) -> f64 {
	if !(free < 1.0) {
		return w_min;
	}

	((u - free) / (1.0 - free)).clamp(w_min, 1.0)
}

/// What a measured `raw_ns` of move time is charged at `factor` (the raw time itself at 1).
#[inline]
pub fn charge(raw_ns: u64, factor: f64) -> u64 {
	if factor == 1.0 { raw_ns } else { (raw_ns as f64 * factor.max(0.0)) as u64 }
}

/// A `/proc/stat` sample: per CPU line (`cpuN ...`; not the `cpu` total), its id, its total jiffies (user + nice +
/// system + idle + iowait + irq + softirq + steal) and its idle ones (idle + iowait).
pub fn parse_stat(text: &str) -> Vec<(usize, u64, u64)> {
	let mut cpus = Vec::new();

	for line in text.lines() {
		let Some(rest) = line.strip_prefix("cpu") else { continue };

		if !rest.starts_with(|ch: char| ch.is_ascii_digit()) {
			continue;
		}

		let mut words = rest.split_whitespace();
		let Some(id) = words.next().and_then(|w| w.parse::<usize>().ok()) else { continue };
		let jiffies: Vec<u64> = words.take(8).map(|w| w.parse::<u64>().unwrap_or(0)).collect();

		if jiffies.len() < 4 {
			continue;
		}

		let total = jiffies.iter().sum();
		let idle = jiffies[3] + jiffies.get(4).copied().unwrap_or(0);

		cpus.push((id, total, idle));
	}

	cpus
}

/// u between two samples over the CPUs in `cpus` (every CPU when empty): their busy jiffies (total - idle - iowait)
/// over their total; `None` when no time passed on them.
pub fn busy_fraction(prev: &[(usize, u64, u64)], now: &[(usize, u64, u64)], cpus: &[usize]) -> Option<f64> {
	let (mut busy, mut total) = (0u64, 0u64);

	for &(id, t, i) in now {
		if !cpus.is_empty() && !cpus.contains(&id) {
			continue;
		}

		let Some(&(_, pt, pi)) = prev.iter().find(|p| p.0 == id) else { continue };
		let dt = t.saturating_sub(pt);
		let di = i.saturating_sub(pi).min(dt);

		total += dt;
		busy += dt - di;
	}

	(total > 0).then(|| busy as f64 / total as f64)
}

/// A CPU list as `Cpus_allowed_list` writes it ("0-11,24-35").
pub fn parse_cpu_list(s: &str) -> Vec<usize> {
	let mut cpus = Vec::new();

	for part in s.trim().split(',').map(str::trim).filter(|p| !p.is_empty()) {
		match part.split_once('-') {
			Some((a, b)) => {
				if let (Ok(a), Ok(b)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
					cpus.extend(a..=b.min(a + 65_536));
				}
			},
			None => {
				if let Ok(a) = part.parse::<usize>() {
					cpus.push(a);
				}
			},
		}
	}

	cpus
}

/// The CPUs in this process's affinity mask, empty when `/proc/self/status` says nothing.
fn affinity() -> Vec<usize> {
	std::fs::read_to_string("/proc/self/status")
		.ok()
		.and_then(|s| s.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:").map(parse_cpu_list)))
		.unwrap_or_default()
}

fn read_stat() -> Option<Vec<(usize, u64, u64)>> {
	std::fs::read_to_string("/proc/stat").ok().map(|t| parse_stat(&t)).filter(|v| !v.is_empty())
}

/// The tick thread's CPU readings: the last `/proc/stat` sample, the sums for the means, the last ten epochs'.
struct Cpu {
	prev: Vec<(usize, u64, u64)>,
	u_sum: f64,
	w_sum: f64,
	n: u64,
	ten_u: f64,
	ten_w: f64,
	ten_n: u32,
	cpus: usize,
	warned: bool,
}

static CPU: Mutex<Cpu> = Mutex::new(Cpu {
	prev: Vec::new(),
	u_sum: 0.0,
	w_sum: 0.0,
	n: 0,
	ten_u: 0.0,
	ten_w: 0.0,
	ten_n: 0,
	cpus: 0,
	warned: false,
});

/// The cost factor of the epoch that just ended (`ledger::epoch`, on the tick thread): `full` 1; `busy` its w, from
/// its u (1 when u cannot be read); `budget` 0 (u and w measured for the stats). `LEDGER cpu ...` every 10 epochs
/// under busy.
pub fn epoch_factor(epoch: u32) -> f64 {
	let Some(c) = CFG.get() else { return 1.0 };

	if c.mode == Mode::Full {
		return 1.0;
	}

	let cpus = affinity();
	let now = read_stat();
	let mut cpu = CPU.lock().unwrap_or_else(PoisonError::into_inner);
	let u = match &now {
		Some(now) if !cpu.prev.is_empty() => busy_fraction(&cpu.prev, now, &cpus),
		_ => None,
	};

	if let Some(now) = now {
		cpu.prev = now;
	}

	cpu.cpus = cpus.len();

	let w = match u {
		Some(u) => {
			let w = weight(u, c.free, c.w_min);

			cpu.u_sum += u;
			cpu.w_sum += w;
			cpu.n += 1;
			cpu.ten_u += u;
			cpu.ten_w += w;
			cpu.ten_n += 1;
			w
		},
		None => {
			if !cpu.warned {
				eprintln!("LEDGER WARNING: no busy fraction from /proc/stat this epoch: w = 1 (charged in full)");
				cpu.warned = true;
			}

			1.0
		},
	};

	if c.mode == Mode::Busy && epoch % 10 == 0 {
		let ten = f64::from(cpu.ten_n.max(1));

		eprintln!(
			"LEDGER cpu u={:.3} w={w:.3} mean10_u={:.3} mean10_w={:.3} cpus={} epoch={epoch}",
			u.unwrap_or(f64::NAN),
			cpu.ten_u / ten,
			cpu.ten_w / ten,
			cpu.cpus
		);
		cpu.ten_u = 0.0;
		cpu.ten_w = 0.0;
		cpu.ten_n = 0;
	}

	match c.mode {
		Mode::Busy => w,
		_ => 0.0,
	}
}

/// A token bucket of move time, in ns: refilled to at most a cap, debited by each promotion when it finishes. A
/// promotion is admitted while it holds more than 0.
pub struct Bucket {
	level: AtomicI64,
}

impl Bucket {
	pub const fn new(level: i64) -> Self {
		Bucket { level: AtomicI64::new(level) }
	}

	pub fn level(&self) -> i64 {
		self.level.load(Relaxed)
	}

	pub fn set(&self, level: i64) {
		self.level.store(level, Relaxed);
	}

	/// `elapsed_ns` of `cores`' move time, to at most `cap`.
	pub fn refill(&self, elapsed_ns: u64, cores: f64, cap: i64) {
		let add = (elapsed_ns as f64 * cores).min(i64::MAX as f64) as i64;
		let mut level = self.level.load(Relaxed);

		loop {
			let next = level.saturating_add(add).min(cap);

			if next <= level {
				return;
			}

			match self.level.compare_exchange_weak(level, next, Relaxed, Relaxed) {
				Ok(_) => return,
				Err(seen) => level = seen,
			}
		}
	}

	/// Whether a promotion may go: the bucket holds more than 0.
	#[inline]
	pub fn admits(&self) -> bool {
		self.level.load(Relaxed) > 0
	}

	/// A finished promotion's move time comes off (the bucket may go under 0).
	#[inline]
	pub fn debit(&self, ns: u64) {
		self.level.fetch_sub(ns.min(i64::MAX as u64) as i64, Relaxed);
	}
}

static BUCKET: Bucket = Bucket::new(0);
static SPENT_NS: AtomicU64 = AtomicU64::new(0);
/// The ledger's clock at the last refill.
static LAST_TICK_NS: AtomicU64 = AtomicU64::new(0);

/// The tick thread's work every tick: under `budget`, the refill for the time since the last.
pub fn tick() {
	let Some(c) = CFG.get() else { return };

	if c.mode != Mode::Budget {
		return;
	}

	let now = crate::ledger::clock();
	let last = LAST_TICK_NS.swap(now, Relaxed);

	BUCKET.refill(now.saturating_sub(last), c.cores, c.cap_ns);
}

/// Whether the cost mode lets a promotion the gate admitted go: under `budget` while the bucket holds time; else
/// always.
#[inline]
pub fn budget_admits() -> bool {
	match CFG.get() {
		Some(c) if c.mode == Mode::Budget => BUCKET.admits(),
		_ => true,
	}
}

/// A promotion finished after `ns` of move time (its room's demotions included): under `budget`, debited.
#[inline]
pub fn debit(ns: u64) {
	if CFG.get().is_some_and(|c| c.mode == Mode::Budget) {
		BUCKET.debit(ns);
		SPENT_NS.fetch_add(ns, Relaxed);
	}
}

/// The cost mode's part of `LEDGER_STATS total`.
pub fn stats() -> String {
	let cpu = CPU.lock().unwrap_or_else(PoisonError::into_inner);
	let mean = |sum: f64| match cpu.n {
		0 => "-".to_string(),
		n => format!("{:.3}", sum / n as f64),
	};

	format!(
		" mode={} mean_u={} mean_w={} u_epochs={} budget_spent_core_s={:.3} budget_level_ms={:.1}",
		mode().name(),
		mean(cpu.u_sum),
		mean(cpu.w_sum),
		cpu.n,
		SPENT_NS.load(Relaxed) as f64 / 1e9,
		BUCKET.level() as f64 / 1e6
	)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn ldg2_busy_weight_clamps_between_w_min_and_1() {
		let w = |u| weight(u, 0.5, 0.1);

		assert_eq!(w(0.0), 0.1, "an idle box: w_min, never free");
		assert_eq!(w(0.3), 0.1, "under FREE: w_min");
		assert_eq!(w(0.5), 0.1, "at FREE: 0, so w_min");
		assert!((w(0.55) - 0.1).abs() < 1e-12, "0.1 itself");
		assert!((w(0.75) - 0.5).abs() < 1e-12, "halfway from FREE to saturated: 0.5");
		assert!((w(0.9) - 0.8).abs() < 1e-12);
		assert_eq!(w(1.0), 1.0, "saturated: the full time");
		assert_eq!(w(1.2), 1.0, "at most 1");
		assert!((weight(0.6, 0.5, 0.0) - 0.2).abs() < 1e-12, "no floor");
		assert!((weight(0.6, 0.0, 0.1) - 0.6).abs() < 1e-12, "FREE 0: w = u");
		assert_eq!(weight(0.9, 1.0, 0.1), 0.1, "FREE 1 is guarded: w_min");
		assert_eq!(charge(1000, 1.0), 1000);
		assert_eq!(charge(1000, 0.25), 250);
		assert_eq!(charge(1000, 0.0), 0, "budget charges nothing");
		assert_eq!(charge(u64::MAX, 1.0), u64::MAX, "full is the raw time, exactly");
	}

	#[test]
	fn ldg2_proc_stat_deltas_give_the_busy_fraction_of_the_mask() {
		let before = "cpu  1000 0 500 8000 100 0 0 0 0 0\n\
			cpu0 100 0 50 800 50 0 0 0 0 0\n\
			cpu1 200 0 100 600 100 0 0 0 0 0\n\
			cpu2 300 10 40 640 0 5 5 0 7 0\n\
			intr 12345 1 2 3\n\
			ctxt 999\n\
			btime 1700000000\n\
			processes 4242\n";
		// cpu0: +100 user +100 idle; cpu1: +300 user +100 iowait; cpu2: nothing.
		let after = "cpu  1500 0 500 8100 200 0 0 0 0 0\n\
			cpu0 200 0 50 900 50 0 0 0 0 0\n\
			cpu1 500 0 100 600 200 0 0 0 0 0\n\
			cpu2 300 10 40 640 0 5 5 0 7 0\n\
			intr 23456 1 2 3\n";
		let b = parse_stat(before);
		let a = parse_stat(after);

		assert_eq!(b.len(), 3, "the per-CPU lines only, not the total or the rest");
		assert_eq!(b[0], (0, 1000, 850));
		assert_eq!(b[2], (2, 1000, 640), "guest time (7) is in user already, not counted twice");
		assert_eq!(busy_fraction(&b, &a, &[0]), Some(0.5), "cpu0: 100 busy of 200");
		assert_eq!(busy_fraction(&b, &a, &[1]), Some(0.75), "cpu1: iowait is not busy: 300 of 400");
		assert_eq!(busy_fraction(&b, &a, &[0, 1]), Some(400.0 / 600.0), "summed over the mask");
		assert_eq!(busy_fraction(&b, &a, &[0, 1, 2]), Some(400.0 / 600.0), "an idle-and-unchanged CPU adds nothing");
		assert_eq!(busy_fraction(&b, &a, &[]), Some(400.0 / 600.0), "no mask: every CPU");
		assert_eq!(busy_fraction(&b, &a, &[2]), None, "no time passed on the mask");
		assert_eq!(busy_fraction(&b, &a, &[7]), None, "a CPU missing from the samples");
		assert_eq!(busy_fraction(&[], &a, &[0]), None, "no earlier sample");
		assert!(parse_stat("cpu 1 2 3 4\nnot a cpu\n").is_empty());
	}

	#[test]
	fn ldg2_cpu_lists_parse_as_the_kernel_writes_them() {
		assert_eq!(parse_cpu_list("0-11,24-35\n").len(), 24);
		assert_eq!(parse_cpu_list("0-11,24-35")[12], 24);
		assert_eq!(parse_cpu_list("3"), vec![3]);
		assert_eq!(parse_cpu_list("0,2-3"), vec![0, 2, 3]);
		assert!(parse_cpu_list("").is_empty());
		assert!(parse_cpu_list("x-y,z").is_empty());
	}

	#[test]
	fn ldg2_budget_bucket_refills_to_its_cap_refuses_when_spent_and_debits() {
		let cap = 1000;
		let b = Bucket::new(cap);

		assert!(b.admits(), "full at start");
		b.debit(1500);
		assert_eq!(b.level(), -500, "a debit may take it under 0");
		assert!(!b.admits(), "spent: refused");
		b.refill(400, 0.5, cap);
		assert_eq!(b.level(), -300, "400 ns at half a core is 200");
		assert!(!b.admits());
		b.refill(2000, 0.5, cap);
		assert_eq!(b.level(), 700);
		assert!(b.admits());
		b.refill(10_000, 0.5, cap);
		assert_eq!(b.level(), cap, "capped at one epoch's worth");
		b.refill(10_000, 0.5, cap);
		assert_eq!(b.level(), cap);
		b.debit(1000);
		assert_eq!(b.level(), 0);
		assert!(!b.admits(), "an empty bucket refuses: at or under 0");
		b.refill(1, 0.5, cap);
		assert_eq!(b.level(), 0, "under a whole ns of refill: nothing");
		b.refill(2, 0.5, cap);
		assert!(b.admits());
	}

	#[test]
	fn ldg2_reads_this_hosts_proc_stat_and_affinity_when_it_has_them() {
		if !std::path::Path::new("/proc/stat").exists() {
			return;
		}

		let before = read_stat().expect("this host's /proc/stat has per-CPU lines");
		let cpus = affinity();

		assert!(!cpus.is_empty(), "Cpus_allowed_list read");
		assert!(cpus.iter().all(|c| before.iter().any(|s| s.0 == *c)), "every allowed CPU has a line");

		// Busy for 50 ms (several jiffies) so that time passes on the mask.
		let t = std::time::Instant::now();

		while t.elapsed() < Duration::from_millis(50) {
			std::hint::black_box(0u64);
		}

		let after = read_stat().expect("again");
		let u = busy_fraction(&before, &after, &cpus).expect("time passed on the mask");

		assert!((0.0..=1.0).contains(&u), "u = {u}");
	}

	#[test]
	fn ldg2_cost_mode_parses_and_is_full_without_the_ledger() {
		assert_eq!(Mode::parse("full"), Some(Mode::Full));
		assert_eq!(Mode::parse(" BUSY "), Some(Mode::Busy));
		assert_eq!(Mode::parse("budget"), Some(Mode::Budget));
		assert_eq!(Mode::parse("cheap"), None);
		assert_eq!(Mode::Budget.name(), "budget");
		// The test environment never reads the ledger's settings: full, no budget, factor 1.
		assert_eq!(mode(), Mode::Full);
		assert!(budget_admits());
		assert_eq!(epoch_factor(10), 1.0);
		debit(1 << 20);
		assert_eq!(SPENT_NS.load(Relaxed), 0, "nothing debited off budget");
		assert!(stats().starts_with(" mode=full mean_u=- mean_w=- u_epochs=0"), "{}", stats());
	}
}
