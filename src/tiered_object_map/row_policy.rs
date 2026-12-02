//! SCRATCH (bp-promoload, rtp): ROW TIERING for the split map's index -- `SPLIT_ROW_POLICY=lru|lfu|s3fifo|stack`
//! with `SPLIT_ROW_DRAM_MB=<MiB>`, read once by the env-built map (`TieredObjectMap::new` / `with_shard_amount`);
//! an explicit `with_config` never has one. Off when unset: every shard as before. Refused (a `ROWPOLICY refused:`
//! line, then the map as configured) on anything but the split map's two hashbrown tables, with warm rows,
//! whole-shard placement or the copy cache, and (`stack`) without `PAPER_WORKER_FIXED=1`.
//!
//! On, every shard files its rows by the policy, never by its objects' tiers (objects are static for it): a DRAM
//! (fast) table and the CXL (slow) table, any row in either. A lookup probes DRAM, then CXL (`SPLIT_PREFETCH_SLOW=1`
//! starts the CXL line before the lock). The budget's rows are `SPLIT_ROW_DRAM_MB` at [`SplitConfig::ROW_DRAM_BYTES`]
//! a row; each shard keeps at most its share, `cap` = rows / shards.
//!
//! The INLINE policies move rows in the reads themselves. The DRAM table is fixed-size: allocated for `cap` rows at
//! construction, never grown or shrunk -- when tombstones use up its room it is rebuilt at the same size
//! (`row_rebuilds`), the access bits carried over. A read that finds its row on CXL and that the policy promotes
//! takes the shard's write lock if it is free at once (else `promote_skips`, the row stays), makes room by demoting
//! the policy's victim to CXL and moves the row to DRAM, all under that one lock (`row_promotions`,
//! `row_demotions`).
//!
//! - `lru`: CLOCK over the DRAM table's buckets, one access bit a bucket set by a DRAM read (the warm-row CLOCK's
//!   bits). A new row goes to DRAM; every CXL read promotes; the hand demotes the first row whose bit is clear.
//! - `lfu`: a count-min sketch per shard in DRAM ([`Sketch`]: 4 counters a key in one 64-byte block, saturating at
//!   15, conservative increments, all halved every 10 x `cap` increments), counting every read and set. A new row
//!   goes to DRAM while there is room, else to CXL. A CXL read promotes only when its key's estimate beats the
//!   lowest of [`LFU_SAMPLE`] DRAM rows from a moving hand, that row the victim; else `admit_declines`.
//! - `s3fifo`: S3-FIFO over the DRAM rows: a small FIFO (10% of `cap`) and a main one of keys, an access bit a bucket,
//!   and a ghost FIFO of fingerprints of rows the small queue demoted unread. A new row and every CXL read go to
//!   small, or to main on a ghost hit (`ghost_hits`). Making room: from small while it holds its 10% (a row read
//!   since moves to main, else is demoted into the ghost), else from main (read: back to its tail; else demoted).
//!   Entries for rows that left or changed queue are skipped when they come up (`stale_skips`); a queue holding over
//!   twice its rows is compacted.
//! - `stack`: the policy worker's stack decides (`crate::row_mover`): new rows go to DRAM, and a row moves only when
//!   the row movers ask ([`TieredObjectMap::move_row`]); the DRAM table is an ordinary one.
//!
//! The sketch, queues, bits and ghost are DRAM, on the shard's counter (the map's DRAM bytes), beyond the budget.

use std::sync::{
	Arc, OnceLock,
	atomic::{AtomicI64, AtomicU64, AtomicU8, AtomicUsize, Ordering},
};

use hashbrown::HashTable;

use super::*;
use crate::object::Object;
use crate::row_mover::RowMove;
use crate::{HashedKey, Tier};

/// A shard's row policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowPolicyKind {
	Lru,
	Lfu,
	S3Fifo,
	Stack,
}

impl RowPolicyKind {
	pub fn name(self) -> &'static str {
		match self {
			RowPolicyKind::Lru => "lru",
			RowPolicyKind::Lfu => "lfu",
			RowPolicyKind::S3Fifo => "s3fifo",
			RowPolicyKind::Stack => "stack",
		}
	}

	/// `SPLITSTATS`' `row_policy`: 0 off, then 1 to 4.
	pub fn code(self) -> u64 {
		match self {
			RowPolicyKind::Lru => 1,
			RowPolicyKind::Lfu => 2,
			RowPolicyKind::S3Fifo => 3,
			RowPolicyKind::Stack => 4,
		}
	}

	/// Whether rows move in the reads (not by the policy worker's stack).
	pub fn inline(self) -> bool {
		self != RowPolicyKind::Stack
	}
}

/// DRAM rows a CXL read's LFU check compares against (the victim is the lowest).
pub const LFU_SAMPLE: usize = 4;

/// A sketch counter's ceiling (TinyLFU's 4 bits, in a byte).
const SKETCH_MAX: u8 = 15;

/// A small or main queue holding over twice its rows plus this is compacted.
const COMPACT_SLACK: usize = 1024;

/// `SPLIT_ROW_POLICY` and `SPLIT_ROW_DRAM_MB`, read once: the policy and the budget's rows, all shards together.
pub(crate) fn row_policy_env() -> Option<(RowPolicyKind, u64)> {
	static ENV: OnceLock<Option<(RowPolicyKind, u64)>> = OnceLock::new();

	*ENV.get_or_init(|| {
		let var = |name: &str| std::env::var(name).ok().map(|v| v.trim().to_ascii_lowercase()).filter(|v| !v.is_empty());

		let kind = match var("SPLIT_ROW_POLICY")?.as_str() {
			"lru" => RowPolicyKind::Lru,
			"lfu" => RowPolicyKind::Lfu,
			"s3fifo" | "s3-fifo" => RowPolicyKind::S3Fifo,
			"stack" => RowPolicyKind::Stack,
			other => panic!("SPLIT_ROW_POLICY: lru, lfu, s3fifo or stack, not {other}"),
		};

		let Some(mb) = var("SPLIT_ROW_DRAM_MB") else {
			eprintln!("ROWPOLICY refused: SPLIT_ROW_POLICY={} needs SPLIT_ROW_DRAM_MB=<MiB>", kind.name());
			return None;
		};
		let mb: f64 = mb.parse().expect("SPLIT_ROW_DRAM_MB: MiB");

		Some((kind, (mb * 1_048_576.0 / SplitConfig::ROW_DRAM_BYTES) as u64))
	})
}

/// The policy a map of `amount` shards under `config` runs, if `asked` is allowed: the policy, the budget's rows and
/// each shard's share. `env`: asked by the environment, where `stack` also needs the worker-fixed mode.
pub(super) fn row_policy_for(
	config: &SplitConfig,
	copy_lines: usize,
	amount: usize,
	asked: Option<(RowPolicyKind, u64)>,
	env: bool,
) -> Option<(RowPolicyKind, u64, usize)> {
	let (kind, rows) = asked?;

	#[cfg(feature = "hybrid_cache_common")]
	let fixed = crate::worker_fixed::on();
	#[cfg(not(feature = "hybrid_cache_common"))]
	let fixed = false;

	let why = if config.buckets || config.f14 || config.bucket_slots.is_some() {
		Some("needs the split map's two hashbrown tables (not SPLIT_BUCKETS, SPLIT_F14 or SPLIT_BUCKET_SLOTS)")
	} else if config.whole_shards() {
		Some("not with whole-shard placement (SPLIT_ALL_CXL, SPLIT_INDEX_DRAM_PCT)")
	} else if config.warm_rows != 0 {
		Some("not with warm rows (SPLIT_WARM_ROWS / SPLIT_WARM_MB)")
	} else if copy_lines != 0 {
		Some("not with the copy cache (SPLIT_COPY_CACHE_MB)")
	} else if env && kind == RowPolicyKind::Stack && !fixed {
		Some("stack needs PAPER_WORKER_FIXED=1 (the policy worker's stack decides)")
	} else if rows == 0 {
		Some("the budget is under one row")
	} else {
		None
	};

	if let Some(why) = why {
		eprintln!("ROWPOLICY refused: policy={} rows={rows}: {why} (config {config:?}, copy_lines={copy_lines}); the map runs as configured", kind.name());
		return None;
	}

	Some((kind, rows, (rows / amount as u64).max(1) as usize))
}

/// The `ROWPOLICY on` line, once per process.
pub(super) fn announce<K, V>(map: &TieredObjectMap<K, V>, kind: RowPolicyKind, rows: u64, cap: usize) {
	static SAID: std::sync::Once = std::sync::Once::new();

	SAID.call_once(|| {
		let shard = map.shards[0].0.lock.read();
		let (buckets, table, own) = (shard.fast.num_buckets(), shard.fast.allocation_size(), shard.rp_bytes() + vec_bytes(&shard.touched));
		let shards = map.shards.len();
		let mode = match kind {
			RowPolicyKind::Stack => "the policy worker's stack decides, row movers apply (crate::row_mover); new rows to DRAM",
			_ => "moves inline in the read under try_write (skipped if busy); DRAM table fixed-size",
		};

		eprintln!(
			"ROWPOLICY on: policy={} budget_rows={rows} shards={shards} rows_per_shard={cap} dram_buckets_per_shard={buckets} dram_table_bytes={} policy_bytes={} ({:.2} B/row) lfu_sample={LFU_SAMPLE} prefetch_slow={}; {mode}; objects static",
			kind.name(),
			table * shards,
			own as usize * shards,
			if cap == 0 { 0.0 } else { own as f64 / cap as f64 },
			map.prefetch_slow,
		);
	});
}

/// A shard's policy state (`Shard::rp`).
pub(super) struct RowPolicy {
	pub(super) kind: RowPolicyKind,
	/// DRAM rows the shard keeps at most (inline policies; the stack's share for `stack`, not enforced here).
	pub(super) cap: usize,
	sketch: Option<Sketch>,
	s3: Option<S3>,
	/// `lfu`: where the next CXL read's sample starts (read lock: advanced atomically).
	hand: AtomicUsize,
}

impl RowPolicy {
	/// S3-FIFO: entries in the ghost now.
	pub(super) fn ghost_len(&self) -> usize {
		self.s3.as_ref().map_or(0, |s3| s3.ghost.len())
	}
}

/// What a read that found its row on CXL asks of the write lock ([`Shard::rp_wants`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Want {
	/// Promote, the victim (if one is needed) chosen under the write lock.
	Room,
	/// `lfu`: promote in place of this DRAM row, which the key's estimate beat.
	Victim(HashedKey),
}

/// A count-min sketch over one shard's keys: 4 byte counters a key, all in one 64-byte block (one line a lookup),
/// each from its own 16-counter quarter; saturating at [`SKETCH_MAX`]; an increment raises only the key's lowest
/// counters (conservative); every `period` increments that changed a counter, all counters are halved (under the
/// write lock).
pub(super) struct Sketch {
	cells: DramVec<AtomicU8>,
	blocks_mask: usize,
	adds: AtomicU64,
	period: u64,
}

impl Sketch {
	fn new(dram: &Counted<crate::numa_alloc::DramIndex>, cap: usize) -> Self {
		let cells = (4 * cap).next_power_of_two().max(64);
		let mut v = DramVec::with_capacity_in(cells, dram.clone());
		v.resize_with(cells, || AtomicU8::new(0));

		Sketch { cells: v, blocks_mask: cells / 64 - 1, adds: AtomicU64::new(0), period: (10 * cap as u64).max(64) }
	}

	#[inline]
	fn slots(&self, key: HashedKey) -> [usize; 4] {
		let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
		let base = ((h >> 40) as usize & self.blocks_mask) * 64;

		[base + (h & 15) as usize, base + 16 + ((h >> 4) & 15) as usize, base + 32 + ((h >> 8) & 15) as usize, base + 48 + ((h >> 12) & 15) as usize]
	}

	#[inline]
	pub(super) fn estimate(&self, key: HashedKey) -> u8 {
		self.slots(key).iter().map(|&i| self.cells[i].load(Ordering::Relaxed)).min().unwrap_or(0)
	}

	#[inline]
	fn add(&self, key: HashedKey) {
		let slots = self.slots(key);
		let counts = slots.map(|i| self.cells[i].load(Ordering::Relaxed));
		let low = *counts.iter().min().unwrap_or(&0);

		if low >= SKETCH_MAX {
			return;
		}

		let mut added = false;

		for j in 0..4 {
			if counts[j] == low && self.cells[slots[j]].compare_exchange(low, low + 1, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
				added = true;
			}
		}

		if added {
			self.adds.fetch_add(1, Ordering::Relaxed);
		}
	}

	fn due(&self) -> bool {
		self.adds.load(Ordering::Relaxed) >= self.period
	}

	fn halve(&mut self) {
		for cell in self.cells.iter_mut() {
			*cell.get_mut() >>= 1;
		}

		*self.adds.get_mut() = 0;
	}

	fn clear(&mut self) {
		for cell in self.cells.iter_mut() {
			*cell.get_mut() = 0;
		}

		*self.adds.get_mut() = 0;
	}
}

/// A FIFO of u64s on the shard's DRAM counter, a power of two long, doubled when full.
pub(super) struct Ring {
	buf: DramVec<u64>,
	head: usize,
	len: usize,
}

impl Ring {
	fn new(dram: &Counted<crate::numa_alloc::DramIndex>, room: usize) -> Self {
		let n = room.next_power_of_two().max(16);
		let mut buf = DramVec::with_capacity_in(n, dram.clone());
		buf.resize(n, 0);

		Ring { buf, head: 0, len: 0 }
	}

	fn push(&mut self, dram: &Counted<crate::numa_alloc::DramIndex>, value: u64) {
		if self.len == self.buf.len() {
			let mut grown = Ring::new(dram, self.buf.len() * 2);

			while let Some(v) = self.pop() {
				grown.push(dram, v);
			}

			*self = grown;
		}

		let mask = self.buf.len() - 1;
		self.buf[(self.head + self.len) & mask] = value;
		self.len += 1;
	}

	fn pop(&mut self) -> Option<u64> {
		if self.len == 0 {
			return None;
		}

		let value = self.buf[self.head];
		self.head = (self.head + 1) & (self.buf.len() - 1);
		self.len -= 1;

		Some(value)
	}

	/// Oldest first.
	fn iter(&self) -> impl DoubleEndedIterator<Item = u64> + '_ {
		let mask = self.buf.len() - 1;

		(0..self.len).map(move |i| self.buf[(self.head + i) & mask])
	}

	fn clear(&mut self) {
		self.head = 0;
		self.len = 0;
	}

	pub(super) fn len(&self) -> usize {
		self.len
	}
}

/// S3-FIFO's ghost: fingerprints of the rows the small queue demoted unread, FIFO, at most `cap` of them. The set maps
/// a fingerprint to the sequence number of its newest FIFO entry, so an older entry leaving takes nothing with it.
pub(super) struct Ghost {
	ring: Ring,
	set: HashTable<(u32, u32), Counted<crate::numa_alloc::DramIndex>>,
	seq: u32,
	cap: usize,
}

impl Ghost {
	#[inline]
	fn fp(key: HashedKey) -> u32 {
		(key ^ (key >> 32)) as u32
	}

	#[inline]
	fn hash(fp: u32) -> u64 {
		u64::from(fp).wrapping_mul(0x9E37_79B9_7F4A_7C15)
	}

	fn insert(&mut self, dram: &Counted<crate::numa_alloc::DramIndex>, key: HashedKey) {
		let fp = Self::fp(key);
		let seq = self.seq;
		self.seq = self.seq.wrapping_add(1);

		if self.ring.len >= self.cap {
			if let Some(old) = self.ring.pop() {
				let (ofp, oseq) = ((old >> 32) as u32, old as u32);

				if let Ok(entry) = self.set.find_entry(Self::hash(ofp), |&(f, _)| f == ofp) {
					if entry.get().1 == oseq {
						let _ = entry.remove();
					}
				}
			}
		}

		match self.set.find_mut(Self::hash(fp), |&(f, _)| f == fp) {
			Some(entry) => entry.1 = seq,
			None => {
				self.set.insert_unique(Self::hash(fp), (fp, seq), |&(f, _)| Self::hash(f));
			},
		}

		self.ring.push(dram, (u64::from(fp) << 32) | u64::from(seq));
	}

	/// Whether `key` was in the ghost; it leaves it.
	fn take(&mut self, key: HashedKey) -> bool {
		let fp = Self::fp(key);

		match self.set.find_entry(Self::hash(fp), |&(f, _)| f == fp) {
			Ok(entry) => {
				let _ = entry.remove();
				true
			},
			Err(_) => false,
		}
	}

	fn bytes(&self) -> u64 {
		let set = match self.set.allocation_size() {
			0 => 0,
			size => crate::meta::usable(size, 16),
		};

		vec_bytes(&self.ring.buf) + set
	}

	fn clear(&mut self) {
		self.ring.clear();
		self.set.clear();
	}

	pub(super) fn len(&self) -> usize {
		self.set.len()
	}
}

/// S3-FIFO's queues over one shard's DRAM rows. Every DRAM row is in exactly one of them (its main bit), and has
/// an entry in it; `s_count + m_count` is the DRAM table's length.
pub(super) struct S3 {
	pub(super) small: Ring,
	pub(super) main: Ring,
	pub(super) s_count: usize,
	pub(super) m_count: usize,
	small_cap: usize,
	/// One bit a DRAM bucket: its row is in main.
	main_bits: DramVec<u64>,
	pub(super) ghost: Ghost,
}

impl S3 {
	fn new(dram: &Counted<crate::numa_alloc::DramIndex>, cap: usize, buckets: usize) -> Self {
		let mut main_bits = DramVec::with_capacity_in(buckets.div_ceil(64), dram.clone());
		main_bits.resize(buckets.div_ceil(64), 0);

		S3 {
			small: Ring::new(dram, cap / 10 + 16),
			main: Ring::new(dram, cap),
			s_count: 0,
			m_count: 0,
			small_cap: (cap / 10).max(1),
			main_bits,
			ghost: Ghost { ring: Ring::new(dram, cap), set: HashTable::new_in(dram.clone()), seq: 0, cap: cap.max(1) },
		}
	}

	#[inline]
	pub(super) fn in_main(&self, index: usize) -> bool {
		self.main_bits.get(index / 64).is_some_and(|w| w & (1 << (index % 64)) != 0)
	}

	#[inline]
	fn set_main(&mut self, index: usize, on: bool) {
		if let Some(w) = self.main_bits.get_mut(index / 64) {
			match on {
				true => *w |= 1 << (index % 64),
				false => *w &= !(1 << (index % 64)),
			}
		}
	}

	fn bytes(&self) -> u64 {
		vec_bytes(&self.small.buf) + vec_bytes(&self.main.buf) + vec_bytes(&self.main_bits) + self.ghost.bytes()
	}
}

/// Clears bucket `index`'s access bit; whether it was set.
#[inline]
fn take_bit(bits: &DramVec<AtomicU64>, index: usize) -> bool {
	let Some(word) = bits.get(index / 64) else { return false };
	let bit = 1u64 << (index % 64);
	let was = word.load(Ordering::Relaxed) & bit != 0;

	if was {
		word.fetch_and(!bit, Ordering::Relaxed);
	}

	was
}

#[inline]
fn bit_of(bits: &DramVec<AtomicU64>, index: usize) -> bool {
	bits.get(index / 64).is_some_and(|w| w.load(Ordering::Relaxed) & (1 << (index % 64)) != 0)
}

impl<K, V> Shard<K, V> {
	/// Turns `kind` on with `cap` DRAM rows: for an inline policy the DRAM table at its fixed size, and the policy's
	/// state. On an empty shard, at construction.
	pub(super) fn rp_install(&mut self, kind: RowPolicyKind, cap: usize) {
		debug_assert!(self.fast.is_empty() && self.slow.is_empty());

		self.home = RowHome::Policy;

		if kind.inline() {
			let alloc = self.fast.allocator().clone();
			self.fast = HashTable::with_capacity_in(cap, alloc);
		}

		if matches!(kind, RowPolicyKind::Lru | RowPolicyKind::S3Fifo) {
			self.fit_touched();
		}

		let sketch = (kind == RowPolicyKind::Lfu).then(|| Sketch::new(&self.dram, cap));
		let s3 = (kind == RowPolicyKind::S3Fifo).then(|| S3::new(&self.dram, cap, self.fast.num_buckets()));

		self.rp = Some(Box::new(RowPolicy { kind, cap, sketch, s3, hand: AtomicUsize::new(0) }));
	}

	#[inline]
	fn rp_kind(&self) -> Option<RowPolicyKind> {
		self.rp.as_deref().map(|rp| rp.kind)
	}

	/// The policy's own DRAM: sketch, queues, main bits and ghost (the access bits are `touched`).
	pub(super) fn rp_bytes(&self) -> u64 {
		self.rp.as_deref().map_or(0, |rp| rp.sketch.as_ref().map_or(0, |s| vec_bytes(&s.cells)) + rp.s3.as_ref().map_or(0, S3::bytes))
	}

	/// A read found `key`'s row in DRAM bucket `index` (read lock): its access bit, or LFU's count.
	#[inline]
	pub(super) fn rp_hit(&self, index: usize, key: HashedKey) {
		let Some(rp) = self.rp.as_deref() else { return };

		match rp.kind {
			RowPolicyKind::Lru | RowPolicyKind::S3Fifo => self.touch(index),
			RowPolicyKind::Lfu => {
				if let Some(sketch) = &rp.sketch {
					sketch.add(key);
				}
			},
			RowPolicyKind::Stack => {},
		}
	}

	/// A read found `key`'s row on CXL (read lock): LFU counts it.
	#[inline]
	pub(super) fn rp_cold(&self, key: HashedKey) {
		if let Some(sketch) = self.rp.as_deref().and_then(|rp| rp.sketch.as_ref()) {
			sketch.add(key);
		}
	}

	/// A set of `key` (write lock, before the insert): LFU counts it; a DRAM row's access bit is set.
	pub(super) fn rp_note_set(&mut self, key: HashedKey) {
		match self.rp_kind() {
			Some(RowPolicyKind::Lfu) => self.rp_cold(key),
			Some(RowPolicyKind::Lru | RowPolicyKind::S3Fifo) => {
				if let Some(index) = self.fast.find_bucket_index(key, eq(key)) {
					self.touch(index);
				}
			},
			_ => {},
		}
	}

	/// Whether a read that found `key`'s row on CXL promotes it (read lock). `lfu` decides here, from the sketch
	/// and a sample of DRAM rows: a decline costs no write lock.
	pub(super) fn rp_wants(&self, key: HashedKey) -> Option<Want> {
		let rp = self.rp.as_deref()?;

		match rp.kind {
			RowPolicyKind::Stack => None,
			RowPolicyKind::Lru | RowPolicyKind::S3Fifo => Some(Want::Room),
			RowPolicyKind::Lfu => {
				if self.fast.len() < rp.cap {
					return Some(Want::Room);
				}

				let sketch = rp.sketch.as_ref()?;
				let Some((victim, low)) = self.lfu_sample() else { return Some(Want::Room) };

				if sketch.estimate(key) > low {
					Some(Want::Victim(victim))
				} else {
					bump(&self.counters.admit_declines);
					None
				}
			},
		}
	}

	/// `lfu`: the lowest-estimate row of up to [`LFU_SAMPLE`] DRAM rows from the hand, and its estimate.
	fn lfu_sample(&self) -> Option<(HashedKey, u8)> {
		let rp = self.rp.as_deref()?;
		let sketch = rp.sketch.as_ref()?;
		let buckets = self.fast.num_buckets();

		if self.fast.is_empty() || buckets == 0 {
			return None;
		}

		let start = rp.hand.fetch_add(LFU_SAMPLE * 2, Ordering::Relaxed);
		let mut best: Option<(HashedKey, u8)> = None;
		let mut got = 0;

		for v in 0..(LFU_SAMPLE * 16).min(buckets) {
			if got == LFU_SAMPLE {
				break;
			}

			let Some(row) = self.fast.get_bucket(start.wrapping_add(v) % buckets) else { continue };
			got += 1;

			let estimate = sketch.estimate(row.0);

			if best.is_none_or(|(_, b)| estimate < b) {
				best = Some((row.0, estimate));
			}
		}

		best
	}

	/// The CXL row of `key` to DRAM, if the policy still wants it there, a victim demoted to make room (write lock).
	pub(super) fn rp_promote(&mut self, key: HashedKey, want: Want) {
		let Some((kind, cap)) = self.rp.as_deref().map(|rp| (rp.kind, rp.cap)) else { return };

		if !kind.inline() {
			return;
		}

		if self.slow.find(key, eq(key)).is_none() {
			// Promoted by another read since, or gone.
			bump(&self.counters.promote_raced);
			return;
		}

		self.rp_halve_if_due();

		if self.fast.len() >= cap {
			let room = match kind {
				RowPolicyKind::Lru => self.clock_demote(),
				RowPolicyKind::S3Fifo => self.s3_evict(),
				RowPolicyKind::Lfu => {
					let victim = match want {
						Want::Victim(v) if self.fast.find(v, eq(v)).is_some() => Some(v),
						_ => self.lfu_sample().map(|(v, _)| v),
					};
					let Some(victim) = victim else { return };
					let sketch = self.rp.as_deref().and_then(|rp| rp.sketch.as_ref()).expect("lfu has a sketch");

					if sketch.estimate(key) <= sketch.estimate(victim) {
						bump(&self.counters.admit_declines);
						return;
					}

					self.rp_demote(victim)
				},
				RowPolicyKind::Stack => false,
			};

			if !room {
				return;
			}
		}

		let row = self.remove_from(Tier::Slow, key).expect("the row found above");
		let main = kind == RowPolicyKind::S3Fifo && self.s3_ghost_take(key);

		self.rp_insert_fast(row, main);
		bump(&self.counters.row_promotions);
	}

	/// A new row (write lock, from the map's insert): where the policy files it.
	pub(super) fn rp_place(&mut self, row: Row<K, V>) {
		let Some((kind, cap)) = self.rp.as_deref().map(|rp| (rp.kind, rp.cap)) else { return self.put_slow(row) };

		self.rp_halve_if_due();

		match kind {
			// rsa: the stack's rows on the set-associative DRAM table.
			RowPolicyKind::Stack if self.sa.is_some() => self.sa_place(row),
			// rf14: the stack's rows on the fixed F14 DRAM table.
			RowPolicyKind::Stack if self.rf.is_some() => self.rf_place(row),
			RowPolicyKind::Stack => hb_insert(&mut self.fast, &mut self.hb_fast, row),
			RowPolicyKind::Lru => {
				if self.fast.len() >= cap {
					self.clock_demote();
				}

				self.rp_insert_fast(row, false);
			},
			RowPolicyKind::Lfu => {
				if self.fast.len() < cap {
					self.rp_insert_fast(row, false);
				} else {
					self.put_slow(row);
				}
			},
			RowPolicyKind::S3Fifo => {
				let main = self.s3_ghost_take(row.0);

				if self.fast.len() >= cap {
					self.s3_evict();
				}

				self.rp_insert_fast(row, main);
			},
		}
	}

	/// `row` into the fixed-size DRAM table (rebuilt first if tombstones used up its room) with the policy's mark:
	/// LRU's access bit; S3-FIFO's queue (main if `main`), the access bit clear.
	fn rp_insert_fast(&mut self, row: Row<K, V>, main: bool) {
		if self.fast.capacity() == self.fast.len() {
			self.rp_rebuild();
		}

		let key = row.0;
		let index = self.fast.insert_unique(key, row, rehash).bucket_index();

		match self.rp_kind() {
			Some(RowPolicyKind::Lru) => self.touch(index),
			Some(RowPolicyKind::S3Fifo) => {
				let Shard { ref mut rp, ref dram, .. } = *self;
				let s3 = rp.as_deref_mut().and_then(|rp| rp.s3.as_mut()).expect("s3fifo has queues");

				s3.set_main(index, main);

				if main {
					s3.m_count += 1;
					s3.main.push(dram, key);
				} else {
					s3.s_count += 1;
					s3.small.push(dram, key);
				}

				self.s3_compact_if_due();
			},
			_ => {},
		}
	}

	/// Removes `key`'s DRAM row, its bits with it (inline policies; the DRAM table never shrinks).
	pub(super) fn rp_remove_fast(&mut self, key: HashedKey) -> Option<Row<K, V>> {
		let index = self.fast.find_bucket_index(key, eq(key))?;

		self.rp_forget_bucket(index);

		self.fast.get_bucket_entry(index).ok().map(|entry| entry.remove().0)
	}

	/// Bucket `index`'s row is leaving DRAM: its access bit and (S3-FIFO) its queue's count.
	fn rp_forget_bucket(&mut self, index: usize) {
		take_bit(&self.touched, index);

		if let Some(s3) = self.rp.as_deref_mut().and_then(|rp| rp.s3.as_mut()) {
			if s3.in_main(index) {
				s3.set_main(index, false);
				s3.m_count -= 1;
			} else {
				s3.s_count -= 1;
			}
		}
	}

	/// `key`'s DRAM row to CXL; whether it was in DRAM.
	fn rp_demote(&mut self, key: HashedKey) -> bool {
		let Some(row) = self.rp_remove_fast(key) else { return false };

		self.put_slow(row);
		bump(&self.counters.row_demotions);

		true
	}

	/// LRU's CLOCK: from the hand, the first DRAM row whose access bit is clear (a set bit is cleared and passed) goes
	/// to CXL. Whether one went (no: the table is empty).
	fn clock_demote(&mut self) -> bool {
		let buckets = self.fast.num_buckets();
		let limit = 2 * buckets + 1;
		let mut visits = 0;

		while visits < limit && !self.fast.is_empty() {
			let index = self.hand % buckets;
			self.hand = index + 1;
			visits += 1;

			if self.fast.get_bucket(index).is_none() || take_bit(&self.touched, index) {
				continue;
			}

			self.rp_forget_bucket(index);

			let Ok(entry) = self.fast.get_bucket_entry(index) else { continue };
			let (row, _) = entry.remove();

			self.put_slow(row);
			bump(&self.counters.row_demotions);
			self.counters.sweep_visits.fetch_add(visits as u64, Ordering::Relaxed);

			return true;
		}

		self.counters.sweep_visits.fetch_add(visits as u64, Ordering::Relaxed);

		false
	}

	/// S3-FIFO: whether `key` was in the ghost (it leaves it; counted).
	fn s3_ghost_take(&mut self, key: HashedKey) -> bool {
		let Some(s3) = self.rp.as_deref_mut().and_then(|rp| rp.s3.as_mut()) else { return false };

		let hit = s3.ghost.take(key);

		if hit {
			bump(&self.counters.ghost_hits);
		}

		hit
	}

	/// S3-FIFO's eviction: one DRAM row to CXL. Whether one went.
	fn s3_evict(&mut self) -> bool {
		match self.s3_victim() {
			Some(row) => {
				self.put_slow(row);
				bump(&self.counters.row_demotions);
				true
			},
			None => {
				// The queues had no live entry (never expected): any row, by the hand.
				bump(&self.counters.rp_fallbacks);
				self.clock_demote()
			},
		}
	}

	/// S3-FIFO's victim, out of the DRAM table: from small while it holds its share (a row read since moves to
	/// main, else it is the victim and goes into the ghost), else from main (read: back to its tail).
	fn s3_victim(&mut self) -> Option<Row<K, V>> {
		let Shard { ref mut fast, ref mut rp, ref touched, ref dram, ref counters, .. } = *self;
		let s3 = rp.as_deref_mut().and_then(|rp| rp.s3.as_mut())?;
		let mut budget = 2 * (s3.small.len + s3.main.len) + 16;

		while budget > 0 {
			budget -= 1;

			// From small while it holds its share (or main is empty); the other queue if that one ran dry.
			let small_first = s3.s_count >= s3.small_cap || s3.m_count == 0;
			let first = if small_first { s3.small.pop() } else { s3.main.pop() };
			let (key, from_small) = match first {
				Some(key) => (key, small_first),
				None => {
					let other = if small_first { s3.main.pop() } else { s3.small.pop() };
					(other?, !small_first)
				},
			};

			let Some(index) = fast.find_bucket_index(key, eq(key)) else {
				bump(&counters.stale_skips);
				continue;
			};
			let in_main = s3.in_main(index);

			if in_main == from_small {
				// The row changed queue since this entry.
				bump(&counters.stale_skips);
				continue;
			}

			if take_bit(touched, index) {
				if from_small {
					s3.set_main(index, true);
					s3.s_count -= 1;
					s3.m_count += 1;
				}

				s3.main.push(dram, key);
				continue;
			}

			if in_main {
				s3.set_main(index, false);
				s3.m_count -= 1;
			} else {
				s3.s_count -= 1;
				s3.ghost.insert(dram, key);
			}

			let (row, _) = fast.get_bucket_entry(index).ok()?.remove();

			return Some(row);
		}

		None
	}

	/// S3-FIFO: a queue holding over twice its rows (plus [`COMPACT_SLACK`]) keeps only each row's newest entry.
	fn s3_compact_if_due(&mut self) {
		let Shard { ref fast, ref mut rp, ref dram, ref counters, .. } = *self;
		let Some(s3) = rp.as_deref_mut().and_then(|rp| rp.s3.as_mut()) else { return };

		for main in [false, true] {
			let (ring, count) = match main {
				false => (&s3.small, s3.s_count),
				true => (&s3.main, s3.m_count),
			};

			if ring.len <= 2 * count + COMPACT_SLACK {
				continue;
			}

			let mut seen = vec![0u64; fast.num_buckets().div_ceil(64)];
			let mut keep = Vec::with_capacity(count);

			for key in ring.iter().rev() {
				let Some(index) = fast.find_bucket_index(key, eq(key)) else { continue };

				if s3.main_bits.get(index / 64).is_some_and(|w| w & (1 << (index % 64)) != 0) != main || seen[index / 64] & (1 << (index % 64)) != 0 {
					continue;
				}

				seen[index / 64] |= 1 << (index % 64);
				keep.push(key);
			}

			let mut fresh = Ring::new(dram, keep.len().max(count) * 2);

			for key in keep.into_iter().rev() {
				fresh.push(dram, key);
			}

			match main {
				false => s3.small = fresh,
				true => s3.main = fresh,
			}

			bump(&counters.s3_compactions);
		}
	}

	/// LFU: the sketch halved when its period is up (write lock).
	fn rp_halve_if_due(&mut self) {
		let Some(sketch) = self.rp.as_deref_mut().and_then(|rp| rp.sketch.as_mut()) else { return };

		if sketch.due() {
			sketch.halve();
			bump(&self.counters.lfu_halvings);
		}
	}

	/// The DRAM table again at its fixed size: its rows re-inserted into a fresh one, each row's access and main bits
	/// carried to its new bucket. When tombstones have used up the table's room (an insert would otherwise grow it).
	pub(super) fn rp_rebuild(&mut self) {
		let started = std::time::Instant::now();
		let cap = self.rp.as_deref().map_or(0, |rp| rp.cap).max(self.fast.len());
		let alloc = self.fast.allocator().clone();
		let mut fresh: FastTable<K, V> = HashTable::with_capacity_in(cap, alloc);
		let words = fresh.num_buckets().div_ceil(64);
		let (mut touched, mut main) = (vec![0u64; words], vec![0u64; words]);
		let indices: Vec<usize> = self.fast.iter_buckets().collect();

		for index in indices {
			let bit = bit_of(&self.touched, index);
			let in_main = self.rp.as_deref().and_then(|rp| rp.s3.as_ref()).is_some_and(|s3| s3.in_main(index));
			let Ok(entry) = self.fast.get_bucket_entry(index) else { continue };
			let (row, _) = entry.remove();
			let j = fresh.insert_unique(row.0, row, rehash).bucket_index();

			if bit {
				touched[j / 64] |= 1 << (j % 64);
			}

			if in_main {
				main[j / 64] |= 1 << (j % 64);
			}
		}

		self.fast = fresh;

		let mut bits = DramVec::with_capacity_in(words, self.dram.clone());
		bits.extend(touched.into_iter().map(AtomicU64::new));
		self.touched = bits;

		if let Some(s3) = self.rp.as_deref_mut().and_then(|rp| rp.s3.as_mut()) {
			s3.main_bits.clear();
			s3.main_bits.extend(main);
		}

		bump(&self.counters.row_rebuilds);
		self.counters.row_rebuild_ns.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
	}

	/// After the map's clear (write lock): the policy's state empty, its allocations kept.
	pub(super) fn rp_clear(&mut self) {
		let Some(rp) = self.rp.as_deref_mut() else { return };

		if let Some(sketch) = rp.sketch.as_mut() {
			sketch.clear();
		}

		if let Some(s3) = rp.s3.as_mut() {
			s3.small.clear();
			s3.main.clear();
			s3.s_count = 0;
			s3.m_count = 0;
			s3.main_bits.iter_mut().for_each(|w| *w = 0);
			s3.ghost.clear();
		}
	}
}

impl<K, V> TieredObjectMap<K, V> {
	/// `amount` shards under `config` with the row policy `kind` and a budget of `rows` DRAM rows, all shards
	/// together (refused, and none, as the environment's would be: see the module doc). No copy cache.
	pub fn with_row_policy(amount: usize, config: SplitConfig, kind: RowPolicyKind, rows: u64) -> Self {
		Self::with_parts(amount, config, 0, Some((kind, rows)), false, None, None)
	}

	/// The row policy, if one is on.
	pub fn row_policy(&self) -> Option<RowPolicyKind> {
		self.rp_kind
	}

	/// `stack`: the budget's DRAM rows, all shards together (`None` unless the stack-driven policy is on).
	pub fn row_stack_rows(&self) -> Option<u64> {
		(self.rp_kind == Some(RowPolicyKind::Stack)).then_some(self.rp_rows)
	}

	/// `stack`: moves `key`'s ROW to the `to` table under its shard's write lock (the object stays as it is). A key
	/// gone, or a row already there, is answered and nothing done.
	pub fn move_row(&self, key: HashedKey, to: Tier) -> RowMove {
		let mut shard = self.shard(key).write();

		// rsa: on the set-associative DRAM table (lazy demotions, conflicts).
		if shard.sa.is_some() {
			return shard.sa_move(key, to);
		}

		// rf14: on the fixed F14 DRAM table (eager demotions, promotions refused when the shard is full).
		if shard.rf.is_some() {
			return shard.rf_move(key, to);
		}

		let Some((table, _)) = shard.find(key) else { return RowMove::Gone };

		if table == to {
			return RowMove::InPlace;
		}

		let row = shard.remove_from(table, key).expect("the row found above");

		match to {
			Tier::Fast => {
				let shard = &mut *shard;
				hb_insert(&mut shard.fast, &mut shard.hb_fast, row);
			},
			Tier::Slow => shard.put_slow(row),
		}

		RowMove::Moved
	}

	/// Test builds: per shard, (DRAM rows, cap, S3-FIFO's s+m counts) and whether any key has a row in both tables.
	#[cfg(test)]
	pub(crate) fn rp_census(&self) -> (Vec<(usize, usize, Option<usize>)>, u64) {
		let mut both = 0;
		let shards = self
			.shards
			.iter()
			.map(|slot| {
				let shard = slot.0.lock.read();

				both += shard.fast.iter().filter(|row| shard.slow.find(row.0, eq(row.0)).is_some()).count() as u64;

				let rp = shard.rp.as_deref();
				(shard.fast.len(), rp.map_or(0, |rp| rp.cap), rp.and_then(|rp| rp.s3.as_ref()).map(|s3| s3.s_count + s3.m_count))
			})
			.collect();

		(shards, both)
	}
}

#[cfg(test)]
mod tests {
	use std::sync::atomic::AtomicBool;

	use super::*;

	type Map = TieredObjectMap<u64, crate::TieredBuffer>;

	const LEN: usize = 64;

	fn key(i: u64) -> HashedKey {
		i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1
	}

	fn keyed(k: u64, version: u64, tier: Tier) -> Object<u64, crate::TieredBuffer> {
		let mut bytes = [0u8; LEN];
		bytes[..8].copy_from_slice(&k.to_le_bytes());
		bytes[8..16].copy_from_slice(&version.to_le_bytes());
		Object::new_in(k, &bytes, tier, None)
	}

	fn read_back(map: &Map, k: u64) -> Option<(u64, u64)> {
		map.get_ref(&k).map(|object| {
			let bytes = object.bytes();
			let bytes: &[u8] = &bytes[..];
			(u64::from_le_bytes(bytes[..8].try_into().unwrap()), u64::from_le_bytes(bytes[8..16].try_into().unwrap()))
		})
	}

	fn tier_of(i: u64) -> Tier {
		if i % 3 == 0 { Tier::Slow } else { Tier::Fast }
	}

	fn in_shard(map: &Map, index: usize, count: usize) -> Vec<HashedKey> {
		(0..).map(key).filter(|k| map.shard_index(*k) == index).take(count).collect()
	}

	const INLINE: [RowPolicyKind; 3] = [RowPolicyKind::Lru, RowPolicyKind::Lfu, RowPolicyKind::S3Fifo];

	/// Per shard: DRAM rows within the cap; S3-FIFO's queues count every DRAM row; no key in both tables; the
	/// audit's tables hold every key once.
	fn assert_sound(map: &Map, kind: RowPolicyKind, keys: u64) {
		let (shards, both) = map.rp_census();

		assert_eq!(both, 0, "{kind:?}: a key with a row in both tables");

		for (index, (fast, cap, s3)) in shards.into_iter().enumerate() {
			if kind.inline() {
				assert!(fast <= cap, "{kind:?}: shard {index} holds {fast} DRAM rows over its cap {cap}");
			}

			if let Some(counted) = s3 {
				assert_eq!(counted, fast, "{kind:?}: shard {index}'s queues count {counted} of {fast} DRAM rows");
			}
		}

		let audit = map.audit();

		assert_eq!(audit.fast_rows + audit.slow_rows, keys, "{kind:?}: {audit:?}");
		assert_eq!((audit.misplaced_in_fast, audit.misplaced_in_slow), (0, 0), "{audit:?}");
		assert_eq!(map.len() as u64, keys);
	}

	#[test]
	fn rtp_default_is_off_and_explicit_configs_never_have_one() {
		let map = Map::with_config(4, SplitConfig::ORIGINAL);

		assert_eq!(map.row_policy(), None);
		assert!(map.shards.iter().all(|slot| {
			let shard = slot.0.lock.read();
			shard.home == RowHome::Object && shard.rp.is_none()
		}));
		assert_eq!(map.split_stats().row_policy, 0);
	}

	#[test]
	fn rtp_refused_beside_the_copy_cache_whole_shards_warm_rows_and_other_maps() {
		for config in [
			SplitConfig { all_cxl: true, ..SplitConfig::ORIGINAL },
			SplitConfig { index_dram_pct: Some(50), ..SplitConfig::ORIGINAL },
			SplitConfig { warm_rows: 100, rewarm: true, ..SplitConfig::ORIGINAL },
			SplitConfig::BUCKETS,
		] {
			assert_eq!(Map::with_row_policy(4, config, RowPolicyKind::Lru, 1000).row_policy(), None, "{config:?}");
		}

		let copy = Map::with_parts(4, SplitConfig { all_cxl: true, ..SplitConfig::ORIGINAL }, 64 * 1024, Some((RowPolicyKind::Lfu, 1000)), false, None, None);
		assert_eq!(copy.row_policy(), None);
		assert!(copy.split_stats().copy_lines > 0, "the copy cache stays");

		assert_eq!(Map::with_row_policy(4, SplitConfig::ORIGINAL, RowPolicyKind::Lru, 0).row_policy(), None);
	}

	#[test]
	fn rtp_every_policy_keeps_its_budget_and_finds_every_key() {
		for kind in INLINE {
			let map = Map::with_row_policy(4, SplitConfig::ORIGINAL, kind, 4 * 32);
			let n = 2_000u64;

			// The hot set (keys 0..100) last: LFU finds no room left for it and must promote it.
			for i in (0..n).rev() {
				map.insert(key(i), keyed(key(i), 0, tier_of(i)));
			}

			assert_sound(&map, kind, n);

			// A hot set read over and over, the rest now and then.
			let mut x = 0x2545_F491_4F6C_DD1Du64;

			for step in 0..40_000u64 {
				x ^= x << 13;
				x ^= x >> 7;
				x ^= x << 17;

				let i = if step % 4 == 0 { x % n } else { x % 100 };

				assert_eq!(read_back(&map, key(i)), Some((key(i), 0)), "{kind:?}: key {i}");
			}

			assert_sound(&map, kind, n);

			for i in 0..n {
				assert!(map.contains_key(&key(i)), "{kind:?}: key {i} lost");
			}

			let stats = map.split_stats();

			assert_eq!(stats.row_policy, kind.code());
			assert_eq!(stats.row_cap, 4 * 32);
			assert!(stats.dram_rows <= 4 * 32 && stats.dram_rows > 0, "{stats:?}");
			assert!(stats.row_promotions > 0 && stats.row_demotions > 0, "{kind:?}: {stats:?}");
			assert!(stats.cold_hits > 0, "{stats:?}");
			assert!(stats.row_policy_bytes > 0 || kind == RowPolicyKind::Lru, "{stats:?}");

			// The hot set ends up in DRAM: most of its keys' rows.
			let hot_dram = (0..100).filter(|&i| map.table_of(&key(i)) == Some(Tier::Fast)).count();
			assert!(hot_dram >= 60, "{kind:?}: only {hot_dram} of the 100 hot keys in DRAM ({stats:?})");
		}
	}

	#[test]
	fn rtp_lru_promotes_every_cxl_read_and_demotes_by_clock() {
		let map = Map::with_row_policy(2, SplitConfig::ORIGINAL, RowPolicyKind::Lru, 2 * 4);
		let keys = in_shard(&map, 0, 6);

		for &k in &keys {
			map.insert(k, keyed(k, 0, Tier::Slow));
		}

		// New rows go to DRAM: the first four, then each new one demotes by the hand.
		let in_dram = |map: &Map| keys.iter().filter(|k| map.table_of(k) == Some(Tier::Fast)).count();
		assert_eq!(in_dram(&map), 4);

		let cold = *keys.iter().find(|k| map.table_of(k) == Some(Tier::Slow)).expect("two on CXL");
		let before = map.split_stats();

		assert!(read_back(&map, cold).is_some());
		assert_eq!(map.table_of(&cold), Some(Tier::Fast), "a CXL read promotes");

		let after = map.split_stats();
		assert_eq!((after.row_promotions - before.row_promotions, after.row_demotions - before.row_demotions), (1, 1));
		assert_eq!(in_dram(&map), 4);
		assert_sound(&map, RowPolicyKind::Lru, 6);
	}

	#[test]
	fn rtp_lfu_admits_only_a_key_that_beats_the_sampled_rows() {
		let map = Map::with_row_policy(2, SplitConfig::ORIGINAL, RowPolicyKind::Lfu, 2 * 4);
		let keys = in_shard(&map, 0, 5);

		for &k in &keys[..4] {
			map.insert(k, keyed(k, 0, Tier::Fast));

			for _ in 0..3 {
				read_back(&map, k);
			}
		}

		// No room: the fifth goes to CXL, and one read does not beat rows read three times.
		let cold = keys[4];
		map.insert(cold, keyed(cold, 0, Tier::Fast));
		assert_eq!(map.table_of(&cold), Some(Tier::Slow));

		read_back(&map, cold);
		assert_eq!(map.table_of(&cold), Some(Tier::Slow), "one read is not enough");
		assert!(map.split_stats().admit_declines >= 1);

		for _ in 0..10 {
			read_back(&map, cold);
		}

		assert_eq!(map.table_of(&cold), Some(Tier::Fast), "a key read more than the DRAM rows is admitted");
		let stats = map.split_stats();
		assert_eq!((stats.row_promotions, stats.row_demotions), (1, 1), "{stats:?}");
		assert_sound(&map, RowPolicyKind::Lfu, 5);
	}

	#[test]
	fn rtp_lfu_sketch_saturates_and_halves() {
		let dram = Counted { inner: crate::numa_alloc::DramIndex, bytes: Arc::new(AtomicI64::new(0)) };
		let mut sketch = Sketch::new(&dram, 8);

		for _ in 0..100 {
			sketch.add(7);
		}

		assert_eq!(sketch.estimate(7), SKETCH_MAX);
		assert_eq!(sketch.estimate(8 << 40), 0);

		sketch.halve();
		assert_eq!(sketch.estimate(7), SKETCH_MAX / 2);
		assert!(dram.bytes.load(Ordering::Relaxed) >= 64, "the sketch is on the shard's counter");
	}

	#[test]
	fn rtp_s3fifo_demotes_unread_small_rows_into_the_ghost_and_a_ghost_hit_goes_to_main() {
		let map = Map::with_row_policy(2, SplitConfig::ORIGINAL, RowPolicyKind::S3Fifo, 2 * 10);
		let keys = in_shard(&map, 0, 30);

		for &k in &keys {
			map.insert(k, keyed(k, 0, Tier::Fast));
		}

		assert_sound(&map, RowPolicyKind::S3Fifo, 30);

		// Twenty never-read keys went from small to CXL, the last ten of them into the ghost (its size, the cap): a
		// read of the last one is a ghost hit, into main.
		let k = keys[19];
		assert_eq!(map.table_of(&keys[0]), Some(Tier::Slow));
		assert_eq!(map.table_of(&k), Some(Tier::Slow));
		assert_eq!(map.shards[0].0.lock.read().rp.as_deref().unwrap().s3.as_ref().unwrap().ghost.len(), 10);
		assert!(read_back(&map, k).is_some());
		assert_eq!(map.table_of(&k), Some(Tier::Fast));

		let stats = map.split_stats();
		assert!(stats.ghost_hits >= 1, "{stats:?}");

		let shard = map.shards[0].0.lock.read();
		let index = shard.fast.find_bucket_index(k, eq(k)).expect("in DRAM");
		assert!(shard.rp.as_deref().unwrap().s3.as_ref().unwrap().in_main(index), "a ghost hit goes to main");
		drop(shard);

		assert_sound(&map, RowPolicyKind::S3Fifo, 30);
	}

	#[test]
	fn rtp_s3fifo_a_read_small_row_moves_to_main_instead_of_leaving() {
		let map = Map::with_row_policy(2, SplitConfig::ORIGINAL, RowPolicyKind::S3Fifo, 2 * 10);
		let keys = in_shard(&map, 0, 12);

		map.insert(keys[0], keyed(keys[0], 0, Tier::Fast));
		read_back(&map, keys[0]);

		for &k in &keys[1..] {
			map.insert(k, keyed(k, 0, Tier::Fast));
		}

		assert_eq!(map.table_of(&keys[0]), Some(Tier::Fast), "read in small: kept, in main");
		assert_eq!(map.table_of(&keys[1]), Some(Tier::Slow), "unread: demoted");
		assert_sound(&map, RowPolicyKind::S3Fifo, 12);
	}

	#[test]
	fn rtp_the_rebuild_keeps_every_row_and_its_bits() {
		for kind in [RowPolicyKind::Lru, RowPolicyKind::S3Fifo] {
			let map = Map::with_row_policy(2, SplitConfig::ORIGINAL, kind, 2 * 64);
			let keys = in_shard(&map, 0, 40);

			for (n, &k) in keys.iter().enumerate() {
				map.insert(k, keyed(k, 0, Tier::Fast));

				if n % 3 == 0 {
					read_back(&map, k);
				}
			}

			let marks = |map: &Map| {
				let shard = map.shards[0].0.lock.read();
				keys.iter()
					.map(|&k| {
						let index = shard.fast.find_bucket_index(k, eq(k)).expect("in DRAM");
						(bit_of(&shard.touched, index), shard.rp.as_deref().unwrap().s3.as_ref().is_some_and(|s3| s3.in_main(index)))
					})
					.collect::<Vec<_>>()
			};

			let before = marks(&map);
			map.shards[0].0.lock.write().rp_rebuild();

			assert_eq!(marks(&map), before, "{kind:?}");
			assert_eq!(map.split_stats().row_rebuilds, 1);
			assert_sound(&map, kind, 40);
		}
	}

	#[test]
	fn rtp_churn_rebuilds_the_table_and_never_grows_it() {
		let map = Map::with_row_policy(2, SplitConfig::ORIGINAL, RowPolicyKind::Lru, 2 * 200);
		let keys = in_shard(&map, 0, 2_000);
		let buckets = map.shards[0].0.lock.read().fast.num_buckets();

		for &k in &keys {
			map.insert(k, keyed(k, 0, Tier::Fast));
		}

		for round in 0..20 {
			for &k in keys.iter().skip(round * 37 % 100).step_by(3) {
				read_back(&map, k);
			}
		}

		assert_eq!(map.shards[0].0.lock.read().fast.num_buckets(), buckets, "the DRAM table kept its size");
		assert_sound(&map, RowPolicyKind::Lru, 2_000);
	}

	#[test]
	fn rtp_overwrites_removals_and_the_clear() {
		for kind in INLINE {
			let map = Map::with_row_policy(4, SplitConfig::ORIGINAL, kind, 4 * 16);

			for i in 0..500 {
				map.insert(key(i), keyed(key(i), 0, tier_of(i)));
			}

			for i in (0..500).step_by(2) {
				map.insert(key(i), keyed(key(i), 1, tier_of(i + 1)));
			}

			for i in (0..500).step_by(5) {
				assert!(map.take_evict(&key(i)).is_some());
			}

			for i in 0..500 {
				let want = (i % 5 != 0).then(|| (key(i), u64::from(i % 2 == 0)));
				assert_eq!(read_back(&map, key(i)), want, "{kind:?}: key {i}");
			}

			assert_sound(&map, kind, 400);

			let cleared = map.clear_counted(|_| 1);
			assert_eq!(cleared.objects, 400);
			assert_sound(&map, kind, 0);

			for i in 0..100 {
				map.insert(key(i), keyed(key(i), 2, Tier::Fast));
			}

			assert_sound(&map, kind, 100);
		}
	}

	#[test]
	fn rtp_stack_files_new_rows_in_dram_and_moves_only_when_asked() {
		let map = Map::with_row_policy(4, SplitConfig::ORIGINAL, RowPolicyKind::Stack, 1000);

		assert_eq!(map.row_stack_rows(), Some(1000));

		for i in 0..50 {
			map.insert(key(i), keyed(key(i), 0, tier_of(i)));
		}

		assert!((0..50).all(|i| map.table_of(&key(i)) == Some(Tier::Fast)), "new rows go to DRAM");

		assert_eq!(map.move_row(key(1), Tier::Slow), RowMove::Moved);
		assert_eq!(map.move_row(key(1), Tier::Slow), RowMove::InPlace);
		assert_eq!(map.table_of(&key(1)), Some(Tier::Slow));

		// Reads move nothing.
		for _ in 0..5 {
			assert_eq!(read_back(&map, key(1)), Some((key(1), 0)));
		}

		assert_eq!(map.table_of(&key(1)), Some(Tier::Slow));
		assert_eq!(map.move_row(key(1), Tier::Fast), RowMove::Moved);

		assert!(map.take_evict(&key(2)).is_some());
		assert_eq!(map.move_row(key(2), Tier::Fast), RowMove::Gone);

		let stats = map.split_stats();
		assert_eq!((stats.row_policy, stats.row_promotions, stats.row_demotions), (4, 0, 0));
		assert_sound(&map, RowPolicyKind::Stack, 49);
	}

	/// Readers check every read against the key it asked for and its writer's versions; writers insert, overwrite,
	/// remove and re-insert their own keys (some reads promoting, a mover thread under `stack`); at the end every
	/// writer's key reads back its last version, and the tables are sound.
	#[test]
	fn rtp_concurrent_reads_writes_and_moves_keep_rows_unique_and_findable() {
		const KEYS: u64 = 512;
		const WRITERS: u64 = 2;

		for kind in [RowPolicyKind::Lru, RowPolicyKind::Lfu, RowPolicyKind::S3Fifo, RowPolicyKind::Stack] {
			let map = Arc::new(Map::with_row_policy(4, SplitConfig::ORIGINAL, kind, 4 * 24));

			for i in 0..KEYS {
				map.insert(key(i), keyed(key(i), 0, tier_of(i)));
			}

			let stop = Arc::new(AtomicBool::new(false));
			let readers: Vec<_> = (0..4u64)
				.map(|r| {
					let (map, stop) = (map.clone(), stop.clone());

					std::thread::spawn(move || {
						let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ (r + 1);

						while !stop.load(Ordering::Relaxed) {
							x ^= x << 13;
							x ^= x >> 7;
							x ^= x << 17;

							let i = if x & 3 == 0 { x % KEYS } else { (x >> 8) % 64 };

							if let Some((got, _)) = read_back(&map, key(i)) {
								assert_eq!(got, key(i), "a read found another key's object");
							}

							if kind == RowPolicyKind::Stack && x & 7 == 1 {
								let to = if x & 8 == 0 { Tier::Fast } else { Tier::Slow };
								map.move_row(key(i), to);
							}
						}
					})
				})
				.collect();

			let writers: Vec<_> = (0..WRITERS)
				.map(|w| {
					let map = map.clone();

					std::thread::spawn(move || {
						let mut x = 0xD6E8_FEB8_6659_FD93u64 ^ (w + 1);
						let mut last = vec![0u64; KEYS as usize];

						for step in 0..30_000u64 {
							x ^= x << 13;
							x ^= x >> 7;
							x ^= x << 17;

							let i = (x % (KEYS / WRITERS)) * WRITERS + w;
							let v = step + 1;

							match (x >> 8) % 3 {
								0 => drop(map.insert(key(i), keyed(key(i), v, tier_of(v)))),
								1 => {
									drop(map.take_evict(&key(i)));
									map.insert(key(i), keyed(key(i), v, tier_of(v)));
								},
								_ => {
									assert_eq!(read_back(&map, key(i)).map(|(_, version)| version), Some(last[i as usize]), "the owner reads its own last write");
									continue;
								},
							}

							last[i as usize] = v;
						}

						(w, last)
					})
				})
				.collect();

			let lasts: Vec<_> = writers.into_iter().map(|t| t.join().expect("a writer panicked")).collect();
			stop.store(true, Ordering::Relaxed);

			for reader in readers {
				reader.join().expect("a reader panicked");
			}

			for (w, last) in lasts {
				for i in (w..KEYS).step_by(WRITERS as usize) {
					assert_eq!(read_back(&map, key(i)), Some((key(i), last[i as usize])), "{kind:?}: key {i}");
				}
			}

			assert_sound(&map, kind, KEYS);

			let stats = map.split_stats();
			assert!(kind == RowPolicyKind::Stack || stats.row_promotions > 0, "{kind:?}: {stats:?}");
		}
	}
}
