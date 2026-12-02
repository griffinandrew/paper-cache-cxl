//! SCRATCH (bp-promoload, rtp phase 2): STACK-DRIVEN ROW TIERING -- "an experiment to see how bad it is". With
//! `SPLIT_ROW_POLICY=stack` (and `SPLIT_ROW_DRAM_MB`, `PAPER_WORKER_FIXED=1`) the map files new rows in DRAM and moves
//! a row only when asked (`TieredObjectMap::move_row`), and the policy worker's hybrid stack decides which rows
//! belong in DRAM: it charges every key [`ROW_UNIT`] instead of its object's size, with its fast budget set to the
//! budget's rows (global, not per shard; its metadata reservation held at 0), so its fast part is the top-N keys by
//! its policy. The migrations it would have dropped in the worker-fixed mode go to row movers instead: one bounded
//! queue and thread per mover, a key always to the same one (so a key's moves apply in order), each moving the ROW
//! between the shard's DRAM and CXL tables under the shard's write lock. Objects never move. A request for a key
//! gone, or whose row is already there, is counted (`stale_gone`, `stale_in_place`) and skipped.
//!
//! How far behind it gets (`ROWMOVES` at shutdown): each request is stamped when the worker emits it, and its delay
//! to the end of its move is recorded (mean, p50/p99/p99.9 from a log histogram of 4 steps an octave, max); the
//! deepest any queue got, and the worker's waits on a full queue; and one in [`SAMPLE_EVERY`] GET hits the worker
//! handles, checked BEFORE the stack hears it: where the stack wants the key's row against the table it is in.
//! The event delay itself (client to worker) is `DIVERGE` / `event_lag.py`, as before.

use std::{
	cell::Cell,
	sync::{
		Arc,
		atomic::{AtomicU64, Ordering},
	},
	thread::JoinHandle,
	time::{Duration, Instant},
};

use crossbeam_channel::{Receiver, Sender, TrySendError, bounded};

use crate::{HashedKey, Tier};

/// What one row move found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowMove {
	Moved,
	/// The row was already in that table.
	InPlace,
	/// The key is gone.
	Gone,
	/// rsa: a demotion recorded lazily (the row stays in DRAM, unwanted, until its way is needed).
	Lazy,
	/// rsa: a promotion whose DRAM line had all 4 ways wanted: the row stays on CXL.
	Conflict,
	/// rf14: a promotion into a shard whose F14 table was full: the row stays on CXL.
	Full,
}

/// What the stack charges a key in this mode (an object size, in the stack's bytes).
pub(crate) const ROW_UNIT: crate::object::ObjectSize = 16;

/// One GET hit in this many is checked against the stack's placement.
pub(crate) const SAMPLE_EVERY: u64 = 64;

/// Requests a mover's queue holds.
pub(crate) const QUEUE: usize = 1 << 16;

pub(crate) type ApplyFn = Arc<dyn Fn(HashedKey, Tier) -> RowMove + Send + Sync>;
pub(crate) type ProbeFn = Arc<dyn Fn(HashedKey) -> Option<Tier> + Send + Sync>;

type Request = (HashedKey, Tier, Instant);

/// `SPLIT_ROW_MOVERS` (default 2, 1 to 16): mover threads.
pub(crate) fn movers() -> usize {
	std::env::var("SPLIT_ROW_MOVERS").ok().and_then(|v| v.trim().parse().ok()).filter(|n| (1..=16).contains(n)).unwrap_or(2)
}

/// Delay histogram: 4 steps an octave of nanoseconds.
const BUCKETS: usize = 256;

#[inline]
fn bucket(ns: u64) -> usize {
	if ns < 8 {
		return ns as usize;
	}

	let octave = 63 - ns.leading_zeros() as u64;

	(4 * octave + ((ns >> (octave - 2)) & 3)) as usize
}

/// The upper bound of bucket `b`'s delays (ns).
fn bucket_top(b: usize) -> u64 {
	if b < 8 {
		return b as u64;
	}

	let (octave, step) = (b as u64 / 4, b as u64 % 4);

	((4 + step + 1) << (octave - 2)) - 1
}

/// One mover thread's own counts, summed at the end.
#[derive(Clone)]
struct Local {
	to_dram: u64,
	to_cxl: u64,
	in_place: u64,
	gone: u64,
	lazy: u64,
	conflict: u64,
	full: u64,
	delay_sum: u64,
	delay_max: u64,
	hist: Vec<u64>,
}

impl Default for Local {
	fn default() -> Self {
		Local { to_dram: 0, to_cxl: 0, in_place: 0, gone: 0, lazy: 0, conflict: 0, full: 0, delay_sum: 0, delay_max: 0, hist: vec![0; BUCKETS] }
	}
}

impl Local {
	fn applied(&self) -> u64 {
		self.to_dram + self.to_cxl + self.in_place + self.gone + self.lazy + self.conflict + self.full
	}

	fn merge(&mut self, other: &Local) {
		self.to_dram += other.to_dram;
		self.to_cxl += other.to_cxl;
		self.in_place += other.in_place;
		self.gone += other.gone;
		self.lazy += other.lazy;
		self.conflict += other.conflict;
		self.full += other.full;
		self.delay_sum += other.delay_sum;
		self.delay_max = self.delay_max.max(other.delay_max);

		for (a, b) in self.hist.iter_mut().zip(&other.hist) {
			*a += b;
		}
	}

	/// The delay (µs) at quantile `q`: its bucket's upper bound.
	fn quantile_us(&self, q: f64) -> f64 {
		let n = self.applied();

		if n == 0 {
			return 0.0;
		}

		let want = ((n as f64) * q).ceil() as u64;
		let mut seen = 0;

		for (b, count) in self.hist.iter().enumerate() {
			seen += count;

			if seen >= want {
				return bucket_top(b) as f64 / 1000.0;
			}
		}

		self.delay_max as f64 / 1000.0
	}
}

/// The row movers and the worker's side of their bookkeeping (the worker's own thread: plain cells).
pub(crate) struct RowMover {
	senders: Vec<Sender<Request>>,
	threads: Vec<JoinHandle<Local>>,
	/// Requests applied, all movers (for `flush`).
	applied: Arc<AtomicU64>,
	probe: ProbeFn,
	rows: u64,
	/// The DRAM row table, for the `ROWSTACK` line (`TieredObjectMap::row_table_note`).
	pub(crate) note: String,

	submitted: Cell<u64>,
	/// Of them, LFU's latched new keys, which its stack files slow without a push (`submit_unpushed`).
	unpushed: Cell<u64>,
	depth_max: Cell<usize>,
	full_waits: Cell<u64>,
	full_wait_ns: Cell<u64>,

	gets: Cell<u64>,
	sampled: Cell<u64>,
	agree: Cell<u64>,
	cxl_wants_dram: Cell<u64>,
	dram_wants_cxl: Cell<u64>,
	untracked: Cell<u64>,
	absent: Cell<u64>,
}

impl RowMover {
	/// `movers` threads, each with its queue of [`QUEUE`], applying moves with `apply`; `probe` answers which table
	/// a key's row is in (the GET sample). `rows`: the budget's DRAM rows.
	pub(crate) fn spawn(rows: u64, movers: usize, apply: ApplyFn, probe: ProbeFn) -> Self {
		let applied = Arc::new(AtomicU64::new(0));
		let mut senders = Vec::with_capacity(movers);
		let mut threads = Vec::with_capacity(movers);

		for n in 0..movers {
			let (tx, rx): (Sender<Request>, Receiver<Request>) = bounded(QUEUE);
			let (apply, applied) = (apply.clone(), applied.clone());

			senders.push(tx);
			threads.push(
				std::thread::Builder::new()
					.name(format!("row-mover-{n}"))
					.spawn(move || {
						let mut local = Local::default();

						for (key, tier, stamp) in rx.iter() {
							match (apply(key, tier), tier) {
								(RowMove::Moved, Tier::Fast) => local.to_dram += 1,
								(RowMove::Moved, Tier::Slow) => local.to_cxl += 1,
								(RowMove::InPlace, _) => local.in_place += 1,
								(RowMove::Gone, _) => local.gone += 1,
								(RowMove::Lazy, _) => local.lazy += 1,
								(RowMove::Conflict, _) => local.conflict += 1,
								(RowMove::Full, _) => local.full += 1,
							}

							let ns = stamp.elapsed().as_nanos() as u64;
							local.delay_sum += ns;
							local.delay_max = local.delay_max.max(ns);
							local.hist[bucket(ns).min(BUCKETS - 1)] += 1;
							applied.fetch_add(1, Ordering::Release);
						}

						local
					})
					.expect("spawn a row mover"),
			);
		}

		RowMover {
			senders,
			threads,
			applied,
			probe,
			rows,
			note: String::new(),
			submitted: Cell::new(0),
			unpushed: Cell::new(0),
			depth_max: Cell::new(0),
			full_waits: Cell::new(0),
			full_wait_ns: Cell::new(0),
			gets: Cell::new(0),
			sampled: Cell::new(0),
			agree: Cell::new(0),
			cxl_wants_dram: Cell::new(0),
			dram_wants_cxl: Cell::new(0),
			untracked: Cell::new(0),
			absent: Cell::new(0),
		}
	}

	/// The budget's DRAM rows.
	pub(crate) fn rows(&self) -> u64 {
		self.rows
	}

	pub(crate) fn movers(&self) -> usize {
		self.senders.len()
	}

	/// Queues `key`'s row for the `tier` table, stamped now; waits (counted) while its queue is full.
	pub(crate) fn submit(&self, key: HashedKey, tier: Tier) {
		let n = self.senders.len();

		if n == 0 {
			return;
		}

		let tx = &self.senders[(key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize % n];

		match tx.try_send((key, tier, Instant::now())) {
			Ok(()) => {},
			Err(TrySendError::Full(request)) => {
				let started = Instant::now();
				self.full_waits.set(self.full_waits.get() + 1);
				let _ = tx.send(request);
				self.full_wait_ns.set(self.full_wait_ns.get() + started.elapsed().as_nanos() as u64);
			},
			Err(TrySendError::Disconnected(_)) => return,
		}

		self.submitted.set(self.submitted.get() + 1);

		let depth = tx.len();

		if depth > self.depth_max.get() {
			self.depth_max.set(depth);
		}
	}

	/// `submit` for a new key the stack filed slow without pushing a move (LFU's shut admission latch).
	pub(crate) fn submit_unpushed(&self, key: HashedKey, tier: Tier) {
		self.unpushed.set(self.unpushed.get() + 1);
		self.submit(key, tier);
	}

	/// Whether this GET hit is the one in [`SAMPLE_EVERY`] to check.
	#[inline]
	pub(crate) fn sample_due(&self) -> bool {
		let n = self.gets.get() + 1;
		self.gets.set(n);

		n % SAMPLE_EVERY == 0
	}

	/// A sampled GET hit of `key`: `wanted`, the stack's placement before it hears the hit, against the table the
	/// row is in now.
	pub(crate) fn sample(&self, key: HashedKey, wanted: Option<Tier>) {
		self.sampled.set(self.sampled.get() + 1);

		let cell = match (wanted, (self.probe)(key)) {
			(None, _) => &self.untracked,
			(_, None) => &self.absent,
			(Some(Tier::Fast), Some(Tier::Slow)) => &self.cxl_wants_dram,
			(Some(Tier::Slow), Some(Tier::Fast)) => &self.dram_wants_cxl,
			_ => &self.agree,
		};

		cell.set(cell.get() + 1);
	}

	/// Waits until every request queued so far is applied (tests; a minute at most).
	pub(crate) fn flush(&self) {
		let deadline = Instant::now() + Duration::from_secs(60);

		while self.applied.load(Ordering::Acquire) < self.submitted.get() && Instant::now() < deadline {
			std::thread::yield_now();
		}
	}

	/// Closes the queues, waits for the movers to drain them, and the `ROWMOVES` line.
	pub(crate) fn finish(mut self) -> String {
		let movers = self.senders.len();
		self.senders.clear();

		let mut total = Local::default();

		for thread in self.threads.drain(..) {
			if let Ok(local) = thread.join() {
				total.merge(&local);
			}
		}

		let applied = total.applied();

		format!(
			"ROWMOVES rows={} movers={} queue_cap={QUEUE} submitted={} unpushed_sets={} applied={applied} moved_to_dram={} moved_to_cxl={} stale_in_place={} stale_gone={} lazy_demotions={} conflicts={} shard_full={} delay_mean_us={:.2} delay_p50_us={:.2} delay_p99_us={:.2} delay_p999_us={:.2} delay_max_us={:.2} queue_max={} full_waits={} full_wait_ms={:.2} get_samples={} get_agree={} get_row_cxl_stack_dram={} get_row_dram_stack_cxl={} get_untracked={} get_absent={} (1 in {SAMPLE_EVERY} GET hits, before the stack hears the hit)",
			self.rows,
			movers,
			self.submitted.get(),
			self.unpushed.get(),
			total.to_dram,
			total.to_cxl,
			total.in_place,
			total.gone,
			total.lazy,
			total.conflict,
			total.full,
			if applied == 0 { 0.0 } else { total.delay_sum as f64 / applied as f64 / 1000.0 },
			total.quantile_us(0.50),
			total.quantile_us(0.99),
			total.quantile_us(0.999),
			total.delay_max as f64 / 1000.0,
			self.depth_max.get(),
			self.full_waits.get(),
			self.full_wait_ns.get() as f64 / 1e6,
			self.sampled.get(),
			self.agree.get(),
			self.cxl_wants_dram.get(),
			self.dram_wants_cxl.get(),
			self.untracked.get(),
			self.absent.get(),
		)
	}
}

impl Drop for RowMover {
	fn drop(&mut self) {
		self.senders.clear();

		for thread in self.threads.drain(..) {
			let _ = thread.join();
		}
	}
}

#[cfg(test)]
mod tests {
	use std::sync::Mutex;

	use super::*;

	#[test]
	fn rtp_mover_buckets_bound_their_delays() {
		for ns in [0u64, 1, 7, 8, 9, 15, 16, 100, 1_000, 123_456, 10_000_000_000] {
			let b = bucket(ns);
			assert!(ns < bucket_top(b) + 1 && (b == 0 || ns > bucket_top(b - 1)), "{ns} ns in bucket {b} ({}..{})", if b == 0 { 0 } else { bucket_top(b - 1) + 1 }, bucket_top(b));
		}
	}

	#[test]
	fn rtp_mover_applies_each_keys_moves_in_order_and_counts_them() {
		let log: Arc<Mutex<Vec<(HashedKey, Tier)>>> = Arc::new(Mutex::new(Vec::new()));
		let applied = log.clone();
		let mover = RowMover::spawn(
			10,
			3,
			Arc::new(move |key: HashedKey, tier: Tier| {
				applied.lock().unwrap().push((key, tier));
				if key == 0 { RowMove::Gone } else { RowMove::Moved }
			}),
			Arc::new(|key: HashedKey| (key % 2 == 0).then_some(Tier::Fast)),
		);

		for round in 0..100u64 {
			for key in 0..20u64 {
				mover.submit(key, if (round + key) % 2 == 0 { Tier::Fast } else { Tier::Slow });
			}
		}

		mover.flush();

		let log = log.lock().unwrap().clone();
		assert_eq!(log.len(), 2_000);

		for key in 0..20u64 {
			let tiers: Vec<_> = log.iter().filter(|(k, _)| *k == key).map(|(_, t)| *t).collect();
			let want: Vec<_> = (0..100u64).map(|round| if (round + key) % 2 == 0 { Tier::Fast } else { Tier::Slow }).collect();
			assert_eq!(tiers, want, "key {key}'s moves out of order");
		}

		mover.sample(2, Some(Tier::Slow));
		mover.sample(3, Some(Tier::Fast));
		mover.sample(4, None);

		let line = mover.finish();

		assert!(line.contains(" submitted=2000 unpushed_sets=0 applied=2000 "), "{line}");
		assert!(line.contains(" stale_gone=100 "), "{line}");
		assert!(line.contains(" get_samples=3 get_agree=0 get_row_cxl_stack_dram=0 get_row_dram_stack_cxl=1 get_untracked=1 get_absent=1 "), "{line}");
	}
}
