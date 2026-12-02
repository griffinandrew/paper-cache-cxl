/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! A per-tier object map (`tiered_object_map`): the object map's ROWS live in
//! the tier their values live in.
//!
//! # Shape
//!
//! `N` shards (a power of two, DashMap's default count: four per CPU, rounded
//! up), each one lock (in DRAM) over TWO `hashbrown::HashTable`s of
//! `(HashedKey, Object)` rows:
//!
//!   * the FAST table, on the global allocator (DRAM, node 0), holding every key
//!     whose value's bytes are in the fast tier;
//!   * the SLOW table, on the slow-tier allocator (`crate::Hybrid`, the node-2
//!     arenas), holding every key whose value's bytes are in the slow tier.
//!
//! A key is in exactly one of the two, chosen by its value's tag
//! (`TieredValue::tier`, which a value never changes: a migration installs a
//! NEW value). The shard is picked from the hash's bits below the top seven, as
//! DashMap picks it, and both tables index on the low bits (the `NoHasher`'d key
//! is the hash).
//!
//! # Keeping the invariant
//!
//! Every way an object's value can change goes through this map under the
//! shard's write lock, and each one re-files the row:
//!
//!   * `insert` places the row in the new value's table and removes it from the
//!     other one if it was there;
//!   * `swap_value` (the migration's check-and-act, `crate::removal::SwapValue`)
//!     checks `ptr_eq`, swaps, and moves the row;
//!   * `get_mut_ref` hands out a guard ([`TieredRefMut`]) that, when it drops --
//!     still under the write lock -- moves the row if the value it guards now
//!     has a different tier. So `object.set_data(..)` through ANY mutable handle
//!     (the tests' and anything added later) cannot leave a row misfiled. The
//!     production `get_mut_ref` caller (`ttl`) does not change the tier.
//!
//! [`TieredObjectMap::audit`] checks the invariant (a diagnostic: it read-locks
//! every shard in turn).
//!
//! # Reads
//!
//! The shard's read lock, then the fast table, then the slow table: a fast hit
//! is one probe, a slow hit or a miss two. The slow probe touches CXL (the
//! slow table's control bytes and the row).
//!
//! Under `SPLIT_CTRL_DRAM=1` ([`SlowAlloc`]) a slow table's control bytes are
//! in DRAM and only its rows on CXL, so the slow probe reads CXL only for a
//! bucket whose 7-bit tag matches: a miss or a new key's insert reads none
//! (but for tag collisions), a slow hit one line, the row.
//!
//! # Accounting
//!
//! Each table allocates through a counting wrapper ([`Counted`]) that charges
//! the allocation's usable size (`crate::meta::layout_bytes`, jemalloc's size
//! class with the crate's alignment flags) to its tier's counter at the
//! allocation and takes it off at the free. So the map knows its own bytes per
//! tier exactly, with no shard re-reading (`crate::meta::map_bytes` under this
//! feature): the fast tables and the shard array are DRAM metadata (in M), the
//! slow tables are reported apart, on the slow node (`DramMetadata::slow`).
//!
//! # Warm rows and tags (`SPLIT_*`, off by default)
//!
//! [`SplitConfig`] relaxes the one-table-per-tier rule, both parts off unless
//! the environment asks:
//!
//!   * WARM ROWS: a slow value's row may stay in the FAST table -- a row is ~16
//!     bytes against a value's hundreds, so DRAM holds many rows for the price
//!     of one value, and a slow hit on a warm row reads the slow tier once
//!     (the value), not twice (row, then value). A budget bounds them
//!     ([`TieredObjectMap::set_warm_budget`], all shards together): a shard
//!     over its share spills rows to the slow table by a CLOCK hand over its
//!     fast table, a warm row read since the hand last passed keeping its
//!     place once; a read that finds a cold row moves it back. A fast value's
//!     row is always in the fast table. Budget `0` is the original rule,
//!     `u64::MAX` never tiers the index.
//!   * TAGS: a per-shard cuckoo filter in DRAM ([`TagFilter`]) answers for
//!     every slow-table row, so a lookup that misses the fast table reads the
//!     slow table only when the key's tag is there: a miss, or a new key's
//!     insert, costs no slow-tier read (false positives ~8 / 2^16).
//!
//! Both are charged as DRAM metadata (warm rows in the fast tables, tags and
//! the CLOCK's access bits through the fast tables' counter), so the budget
//! trades value room in the fast tier for rows. [`TieredObjectMap::split_stats`]
//! counts warm hits, cold hits, tag skips and false positives, spills and
//! rewarms (`SPLITSTATS` in the benchmark's report).
//!
//! # Buckets (`SPLIT_BUCKETS=1`, off by default)
//!
//! [`SplitConfig::buckets`] replaces each shard's two tables with ONE bucket
//! table across both tiers ([`buckets`]): every bucket a DRAM head (tags and a
//! location for every entry, the fast objects' slots) and a CXL tail (the slow
//! objects' slots). A lookup reads the head; a tail slot only when its tag
//! matches; a miss reads no CXL at all. A migration moves the slot between the
//! head and the tail of the same bucket. Here the "fast table" of `table_of`,
//! `tier_lens` and the audit is the heads and the "slow table" the tails; the
//! heads go on the fast (DRAM) byte counter, the tails on the slow one. It
//! turns every other `SPLIT_*` placement rule off.

use std::{
	ops::{Deref, DerefMut},
	ptr::NonNull,
	sync::{
		Arc, OnceLock, Weak,
		atomic::{AtomicI64, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering},
	},
	time::Duration,
};

use allocator_api2::alloc::{AllocError, Allocator, Global, Layout};
use hashbrown::HashTable;
use parking_lot::{MappedRwLockReadGuard, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::{CacheError, CacheSize, HashedKey, Tier, TieredValue};
use crate::object::{Object, ObjectSize};
use crate::status::Cleared;

type Row<K, V> = (HashedKey, Object<K, V>);

pub mod buckets;
pub mod f14;
pub mod buckets8;

// rtp: row tiering policies (`SPLIT_ROW_POLICY`).
pub mod row_policy;
pub use row_policy::RowPolicyKind;

// rsa: the set-associative fixed-size DRAM row table (`SPLIT_ROW_TABLE=sa`, stack only).
pub mod row_sa;

// rf14: the fixed-size F14 DRAM row table (`SPLIT_ROW_TABLE=f14`, stack only).
pub mod row_f14;

use buckets::{BucketTable, Placed};

/// How the cache hashes an object's key (`SplitConfig::f14`): the F14
/// tables store no hash, so a tag match is confirmed, and a resize re-placed,
/// by hashing the key in the object's item again.
pub trait RehashKey<K, V>: Send + Sync {
	fn rehash(&self, object: &Object<K, V>) -> HashedKey;
}

pub type Rehash<K, V> = Arc<dyn RehashKey<K, V>>;

const NO_REHASH: &str = "SPLIT_F14 needs the map's rehash (TieredObjectMap::set_rehash) before its first entry";

/// The map tests' rehash: their objects' keys are their hashes.
#[cfg(test)]
struct KeyIsHash;

#[cfg(test)]
impl<K, V> RehashKey<K, V> for KeyIsHash {
	fn rehash(&self, object: &Object<K, V>) -> HashedKey {
		assert_eq!(core::any::type_name::<K>(), "u64");
		// SAFETY: `K` is `u64`, checked above.
		unsafe { *(object.key() as *const K).cast::<u64>() }
	}
}

impl<K, V> f14::F14Item for Object<K, V> {
	/// The item's first line, where the key starts.
	#[inline]
	fn prefetch_key(&self) {
		#[cfg(feature = "thin_header")]
		self.value().prefetch_key();
	}
}

/// A shard's two F14 tables (`SplitConfig::f14`): the fast one counted as
/// DRAM metadata, the slow one on the slow pool; and the rehash.
struct F14Pair<K, V> {
	fast: f14::F14Table<Object<K, V>, Counted<crate::numa_alloc::DramIndex>>,
	slow: f14::F14Table<Object<K, V>, SlowAlloc, Counted<crate::numa_alloc::DramIndex>>,
	rehash: Option<Rehash<K, V>>,
}

/// A shard's 8-byte-slot bucket table (`SplitConfig::bucket_slots`): heads
/// counted as DRAM metadata, tail chunks on the slow pool; and the rehash.
struct B8Pair<K, V> {
	table: buckets8::BucketTable8<Object<K, V>, Counted<crate::numa_alloc::DramIndex>, SlowAlloc>,
	rehash: Option<Rehash<K, V>>,
}

impl<K, V> Placed for Object<K, V> {
	/// The handle's tier bit: no item read.
	#[inline]
	fn is_fast(&self) -> bool {
		self.value().tier() == Tier::Fast
	}
}

/// A shard's bucket table (`SplitConfig::buckets`): heads on the fast
/// tables' allocator (DRAM, counted fast), tails on the slow tables' (the slow
/// pool, counted slow).
type Buckets<K, V> = BucketTable<Object<K, V>, Hinted<Counted<crate::numa_alloc::DramIndex>>, Hinted<SlowAlloc>>;

#[inline]
fn tier_of(fast: bool) -> Tier {
	if fast { Tier::Fast } else { Tier::Slow }
}

/// An allocator that charges every allocation's usable size to a shared
/// counter and takes it off at the free, delegating the memory to `A`. The
/// `allocator_api2` twin of `crate::meta::Metered`, which `hashbrown` takes.
#[derive(Clone)]
pub struct Counted<A> {
	inner: A,
	bytes: Arc<AtomicI64>,
}

// SAFETY: every block comes from `inner` and goes back to it with the layout it
// was allocated with; the counter only counts.
unsafe impl<A: Allocator> Allocator for Counted<A> {
	fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
		let block = self.inner.allocate(layout)?;
		self.bytes.fetch_add(crate::meta::layout_bytes(layout) as i64, Ordering::Relaxed);

		Ok(block)
	}

	unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
		self.bytes.fetch_sub(crate::meta::layout_bytes(layout) as i64, Ordering::Relaxed);

		// SAFETY: forwarded as the caller gave it.
		unsafe { self.inner.deallocate(ptr, layout) }
	}
}

/// Where one table's single allocation is: its base and length, written by
/// the table's allocator ([`Hinted`]) at every (re)allocation and read with no
/// lock by [`TieredObjectMap::prefetch_rows`]. Both 0 while the table has no
/// allocation. A reader may see a torn or stale pair (a resize in flight); it
/// only ever prefetches from it, and a prefetch never faults, so the worst is
/// a wasted fetch.
#[derive(Debug, Default)]
pub struct TableHint {
	base: AtomicUsize,
	len: AtomicUsize,
}

/// hashbrown's control-group width: 16 bytes with SSE2 on x86, else 8 (the
/// NEON and generic groups). Checked against real tables by the tests.
const GROUP_WIDTH: usize = if cfg!(all(target_feature = "sse2", any(target_arch = "x86", target_arch = "x86_64"))) { 16 } else { 8 };

impl TableHint {
	/// The table's control bytes and bucket count, from its block as
	/// hashbrown lays it out (0.16, `RawTableInner::new_uninitialized`):
	/// `buckets` rows of `T`, then the control bytes at the next multiple of
	/// `max(align T, GROUP_WIDTH)`, then `buckets + GROUP_WIDTH` control
	/// bytes. An oversized block holds the most buckets that fit, which is
	/// what `(len - GROUP_WIDTH) / (size T + 1)` rounded down to a power of two
	/// gives -- and gives the exact count too, for rows of 15 bytes or more.
	/// `None` without an allocation.
	fn geometry<T>(&self) -> Option<(usize, usize)> {
		let (base, len) = (self.base.load(Ordering::Relaxed), self.len.load(Ordering::Relaxed));
		let row = core::mem::size_of::<T>();

		if base == 0 || len <= GROUP_WIDTH || row == 0 {
			return None;
		}

		let fit = (len - GROUP_WIDTH) / (row + 1);

		if fit == 0 {
			return None;
		}

		let buckets = 1usize << (usize::BITS - 1 - fit.leading_zeros());
		let ctrl_align = core::mem::align_of::<T>().max(GROUP_WIDTH);

		Some((base + (row * buckets).next_multiple_of(ctrl_align), buckets))
	}
}

/// A table's allocator that records the table's one block in a [`TableHint`].
#[derive(Clone)]
pub struct Hinted<A> {
	inner: A,
	hint: Arc<TableHint>,
}

// SAFETY: every block comes from `inner` and goes back to it as given; the
// hint only records addresses.
unsafe impl<A: Allocator> Allocator for Hinted<A> {
	fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
		let block = self.inner.allocate(layout)?;

		self.hint.len.store(block.len(), Ordering::Relaxed);
		self.hint.base.store(block.as_ptr() as *mut u8 as usize, Ordering::Relaxed);

		Ok(block)
	}

	unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
		// A resize allocates the new block before it frees the old one: forget
		// only the block being freed.
		if self.hint.base.load(Ordering::Relaxed) == ptr.as_ptr() as usize {
			self.hint.base.store(0, Ordering::Relaxed);
			self.hint.len.store(0, Ordering::Relaxed);
		}

		// SAFETY: forwarded as the caller gave it.
		unsafe { self.inner.deallocate(ptr, layout) }
	}
}

/// The page size the control-byte split assumes (checked by the tests).
const PAGE: usize = 4096;

/// One map's control-bytes-in-DRAM state ([`SplitConfig::ctrl_dram`]), shared
/// by its slow tables' allocators: the DRAM counter the control pages are
/// charged to, the DRAM node they are bound to, and counts for `SPLITSTATS`.
pub struct CtrlSplit {
	dram: Arc<AtomicI64>,
	fast_node: u32,
	tables: AtomicI64,
	bytes: AtomicI64,
	bind_failed: AtomicU64,
}

impl CtrlSplit {
	fn new(dram: Arc<AtomicI64>) -> Self {
		CtrlSplit {
			dram,
			fast_node: crate::numa_alloc::fast_node_physical(),
			tables: AtomicI64::new(0),
			bytes: AtomicI64::new(0),
			bind_failed: AtomicU64::new(0),
		}
	}
}

/// Binds the pages of `[addr, addr + len)` to `node` (`MPOL_BIND |
/// MPOL_F_STATIC_NODES`, as the slow arenas' extent hooks do), before any of
/// them is faulted, so every fault is placed by it. Whether the kernel took it.
fn bind_pages(addr: *mut libc::c_void, len: usize, node: u32) -> bool {
	const WORDS: usize = 16;
	let mut mask = [0 as libc::c_ulong; WORDS];
	mask[node as usize / 64] |= 1 << (node % 64);

	// SAFETY: `addr..addr + len` is a mapping of the caller's own; mbind only
	// sets its policy.
	let rc = unsafe {
		libc::syscall(
			libc::SYS_mbind,
			addr,
			len as libc::c_ulong,
			(libc::MPOL_BIND | libc::MPOL_F_STATIC_NODES) as libc::c_int,
			mask.as_ptr(),
			(WORDS * 64) as libc::c_ulong,
			0 as libc::c_uint,
		)
	};

	rc == 0
}

/// The slow tables' allocator: the slow pool (`crate::Hybrid`, counted to the
/// slow counter) -- or, under [`SplitConfig::ctrl_dram`], for a whole table of
/// at least 256 buckets (16-byte rows), a mapping of the table's own whose ROW
/// pages are bound to the slow node and whose CONTROL pages are bound to the
/// DRAM node. hashbrown lays a table out as one block: `buckets` rows, then the
/// control bytes from `size_of(row) * buckets` (rounded to the control
/// alignment) on, which at that size is a whole number of pages, so the two
/// never share a page. The control pages are charged to the DRAM counter (DRAM
/// metadata, in M), the row pages to the slow one. A layout decides the path,
/// so a block goes back the way it came.
#[derive(Clone)]
pub struct SlowAlloc {
	cxl: Counted<crate::numa_alloc::IndexSlow>,
	ctrl: Option<Arc<CtrlSplit>>,
	row: usize,
	ctrl_align: usize,
}

impl SlowAlloc {
	fn for_rows<T>(cxl: Counted<crate::numa_alloc::IndexSlow>, ctrl: Option<Arc<CtrlSplit>>) -> Self {
		SlowAlloc { cxl, ctrl, row: core::mem::size_of::<T>(), ctrl_align: core::mem::align_of::<T>().max(GROUP_WIDTH) }
	}

	/// Where the control bytes start in a block of `layout`, when the split is
	/// on and `layout` is a whole table of this allocator's rows (`buckets` a
	/// power of two, `offset + buckets + GROUP_WIDTH` bytes, as
	/// `TableHint::geometry` reads it) whose control offset is a whole number
	/// of pages. `None` sends the block to the slow pool whole.
	fn split_at(&self, layout: Layout) -> Option<usize> {
		if self.ctrl.is_none() || self.row == 0 || layout.align() > PAGE || layout.size() <= GROUP_WIDTH {
			return None;
		}

		let buckets = (layout.size() - GROUP_WIDTH) / (self.row + 1);

		if !buckets.is_power_of_two() {
			return None;
		}

		let offset = (self.row * buckets).next_multiple_of(self.ctrl_align);

		(offset + buckets + GROUP_WIDTH == layout.size() && offset % PAGE == 0).then_some(offset)
	}
}

// SAFETY: a split block is a fresh mapping of its own, unmapped at its free
// with the length its layout gives (the same layout both times); every other
// block comes from `cxl` and goes back to it as given.
unsafe impl Allocator for SlowAlloc {
	fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
		let (Some(ctrl), Some(offset)) = (&self.ctrl, self.split_at(layout)) else {
			return self.cxl.allocate(layout);
		};
		let len = layout.size().next_multiple_of(PAGE);

		// SAFETY: a new private anonymous mapping; nothing else refers to it.
		let base = unsafe {
			libc::mmap(core::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
		};

		if base == libc::MAP_FAILED {
			return Err(AllocError);
		}

		let rows = bind_pages(base, offset, crate::numa_alloc::NODE_SLOW);
		// SAFETY: `offset < len`: inside the mapping.
		let control = bind_pages(unsafe { base.cast::<u8>().add(offset) }.cast(), len - offset, ctrl.fast_node);

		ctrl.bind_failed.fetch_add(u64::from(!rows) + u64::from(!control), Ordering::Relaxed);
		ctrl.tables.fetch_add(1, Ordering::Relaxed);
		ctrl.bytes.fetch_add((len - offset) as i64, Ordering::Relaxed);
		ctrl.dram.fetch_add((len - offset) as i64, Ordering::Relaxed);
		self.cxl.bytes.fetch_add(offset as i64, Ordering::Relaxed);

		let ptr = NonNull::new(base.cast::<u8>()).ok_or(AllocError)?;

		Ok(NonNull::slice_from_raw_parts(ptr, layout.size()))
	}

	unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
		let (Some(ctrl), Some(offset)) = (&self.ctrl, self.split_at(layout)) else {
			// SAFETY: forwarded as the caller gave it.
			return unsafe { self.cxl.deallocate(ptr, layout) };
		};
		let len = layout.size().next_multiple_of(PAGE);

		ctrl.tables.fetch_sub(1, Ordering::Relaxed);
		ctrl.bytes.fetch_sub((len - offset) as i64, Ordering::Relaxed);
		ctrl.dram.fetch_sub((len - offset) as i64, Ordering::Relaxed);
		self.cxl.bytes.fetch_sub(offset as i64, Ordering::Relaxed);

		// SAFETY: the mapping `allocate` made for this layout, `len` long.
		unsafe { libc::munmap(ptr.as_ptr().cast(), len) };
	}
}

type FastTable<K, V> = HashTable<Row<K, V>, Hinted<Counted<crate::numa_alloc::DramIndex>>>;
type SlowTable<K, V> = HashTable<Row<K, V>, Hinted<SlowAlloc>>;

type DramVec<T> = allocator_api2::vec::Vec<T, Counted<crate::numa_alloc::DramIndex>>;

/// The per-tier map's placement rules beyond its original one, read once from
/// the environment by [`SplitConfig::from_env`] (`TieredObjectMap::new`).
/// With [`SplitConfig::ORIGINAL`] (every variable unset) the map files every
/// row by its value's tier, exactly as before these existed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitConfig {
	/// `SPLIT_TAGS=1`: keep a 16-bit DRAM tag for every slow-table row (a
	/// cuckoo filter per shard, [`TagFilter`]) and read the slow table only
	/// when the key's tag is there -- a miss, or a new key's insert, then
	/// costs no slow-tier read.
	pub tags: bool,
	/// The warm-row budget at construction: how many rows of SLOW values the
	/// fast tables may keep, all shards together (`SPLIT_WARM_ROWS`, or
	/// `SPLIT_WARM_MB` at [`SplitConfig::ROW_DRAM_BYTES`] a row; `inf` for no
	/// limit). `0` files a slow value's row in the slow table, the original
	/// rule; `u64::MAX` never moves a row to the slow table (the index does
	/// not tier). Changeable at run time: [`TieredObjectMap::set_warm_budget`].
	pub warm_rows: u64,
	/// `SPLIT_REWARM` (default on when `warm_rows > 0`): a read that finds its
	/// row in the slow table moves it back to the fast table, if the shard's
	/// write lock is free.
	pub rewarm: bool,
	/// `SPLIT_ALL_CXL=1`: every row in the slow table, whatever its value's
	/// tier -- the whole index on CXL, the fast tables empty. A migration then
	/// swaps the value in place and moves no row. Forces `warm_rows = 0` and
	/// `rewarm = false`; tags (if on) cover every row.
	pub all_cxl: bool,
	/// `SPLIT_INDEX_DRAM_PCT=<0..100>`: WHOLE-SHARD placement. That share of
	/// the shards (the first ones) keep every row in DRAM, the rest every row
	/// on CXL, whatever the values' tiers: the index tiers by shard, apart
	/// from the objects, and a migration moves no row. Moved at run time
	/// with [`TieredObjectMap::set_dram_shards`]. Forces `warm_rows = 0` and
	/// `rewarm = false`; tags (if on) cover the CXL shards' rows.
	pub index_dram_pct: Option<u8>,
	/// `SPLIT_SHARD_HEAT_MS=<ms>` (with `index_dram_pct`): pick the DRAM
	/// shards by heat instead of by number. Every access adds one to its
	/// shard's counter (8 bytes a shard, on the cache line of the shard's
	/// lock, which the access writes anyway); a thread of the map's own wakes
	/// every `ms`, decays each shard's score by half and adds the accesses
	/// since, and swaps a CXL shard into DRAM when its score beats the coldest
	/// DRAM shard's by [`HEAT_MARGIN`]. It never touches the policy worker.
	pub heat_ms: Option<u32>,
	/// `SPLIT_CTRL_DRAM=1`: the slow tables' control bytes in DRAM, their rows
	/// on CXL ([`SlowAlloc`]): a slow-table probe reads CXL only for a bucket
	/// whose tag matches. Charged as DRAM metadata (~1-2 bytes a slow row).
	pub ctrl_dram: bool,
	/// `SPLIT_BUCKETS=1`: one bucket table per shard across both tiers
	/// ([`buckets`]) instead of the two tables. Forces every other rule off.
	pub buckets: bool,
	/// `SPLIT_BUCKETS=2`: the bucket table with two candidate buckets per key
	/// instead of walking to the next bucket ([`buckets::alt`]).
	pub two_choice: bool,
	/// `SPLIT_BUCKETS_DRAM_PCT=<0..100>` (with `buckets`): that share of the
	/// shards (the first ones) keep DRAM-only bucket tables (heads only, no
	/// tails: an untiered index), the rest tiered ones. `100` = untiered.
	/// Moved at run time by [`TieredObjectMap::set_bucket_dram_shards`].
	pub bucket_dram_pct: Option<u8>,
	/// `SPLIT_BUCKET_CHUNKS=1` (with `SPLIT_BUCKETS=2`): bucket tails from a
	/// pool of 4-slot CXL chunks sized to need, not one 8-slot tail per bucket
	/// ([`buckets`], "Chunked tails").
	pub bucket_chunks: bool,
	/// `SPLIT_BUCKET_CHUNK_PACK=held|room|room2` (with chunked tails; `room`
	/// if unset): how a slow entry picks between its two buckets
	/// ([`buckets::ChunkPack`]).
	pub bucket_pack: buckets::ChunkPack,
	/// `SPLIT_F14=1`: the split map's two tables as F14-style chunk tables of
	/// 8-byte handles that store no hash ([`f14`]); a row still follows its
	/// object. Needs the map's rehash ([`TieredObjectMap::set_rehash`]).
	/// Forces every other rule off.
	pub f14: bool,
	/// `SPLIT_F14_DRAM_TAGS=1` (with `f14`): the slow table keeps a DRAM copy
	/// of its chunk headers (tags and overflow counts), charged as DRAM
	/// metadata, so a miss reads no CXL ([`f14::F14Table::with_mirror`]).
	pub f14_dram_tags: bool,
	/// `SPLIT_BUCKET_SLOTS=6` or `5`: one two-choice bucket table per shard
	/// with 8-byte slots and no stored hash ([`buckets8`]): six head slots
	/// with 8-bit tags, or five with 16-bit tail tags. Needs the map's rehash;
	/// forces every other rule off.
	pub bucket_slots: Option<u8>,
}

/// A CXL shard replaces a DRAM one only when its decayed access score is this
/// many times the DRAM shard's: near-equal shards (a hash spreads keys evenly)
/// never trade places on noise.
pub const HEAT_MARGIN: f64 = 1.10;

/// Below this decayed score (accesses) a shard is too idle to rank.
const HEAT_FLOOR: f64 = 64.0;

/// Where a shard files its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowHome {
	/// By the value's tier (the split map; warm rows if budgeted).
	Object,
	/// Every row in the fast table (DRAM).
	Dram,
	/// Every row in the slow table (CXL).
	Cxl,
	/// rtp: by the shard's row policy (`row_policy`), whatever the value's tier.
	Policy,
}

impl SplitConfig {
	/// Every variable unset: the original placement.
	pub const ORIGINAL: SplitConfig =
		SplitConfig { tags: false, warm_rows: 0, rewarm: false, all_cxl: false, index_dram_pct: None, heat_ms: None, ctrl_dram: false, buckets: false, two_choice: false, bucket_dram_pct: None, bucket_chunks: false, bucket_pack: buckets::ChunkPack::Room, f14: false, f14_dram_tags: false, bucket_slots: None };

	/// The bucket layout, every other rule off.
	pub const BUCKETS: SplitConfig = SplitConfig { buckets: true, ..Self::ORIGINAL };

	/// Whether shards keep all their rows in one tier (`all_cxl`,
	/// `index_dram_pct`) instead of filing rows by their values' tiers.
	pub fn whole_shards(&self) -> bool {
		self.all_cxl || self.index_dram_pct.is_some()
	}

	/// The home of shard `index` of `amount`.
	fn home(&self, index: usize, amount: usize) -> RowHome {
		match (self.all_cxl, self.index_dram_pct) {
			(true, _) => RowHome::Cxl,
			(false, Some(pct)) if index < dram_shard_count(pct, amount) => RowHome::Dram,
			(false, Some(_)) => RowHome::Cxl,
			(false, None) => RowHome::Object,
		}
	}

	/// The DRAM one warm row costs, for `SPLIT_WARM_MB`: the 16-byte row and
	/// its control byte at hashbrown's 7/8 load.
	pub const ROW_DRAM_BYTES: f64 = 17.0 * 8.0 / 7.0;

	/// From `SPLIT_TAGS`, `SPLIT_WARM_ROWS` / `SPLIT_WARM_MB` and
	/// `SPLIT_REWARM`, read once per process. Prints `SPLITCONFIG` to stderr
	/// when it is not the original.
	pub fn from_env() -> SplitConfig {
		static CONFIG: OnceLock<SplitConfig> = OnceLock::new();

		*CONFIG.get_or_init(|| {
			let var = |name: &str| std::env::var(name).ok().map(|v| v.trim().to_ascii_lowercase()).filter(|v| !v.is_empty());
			let unlimited = |v: &str| v == "inf" || v == "max";

			let tags = var("SPLIT_TAGS").is_some_and(|v| v == "1" || v == "on");

			let warm_rows = match (var("SPLIT_WARM_ROWS"), var("SPLIT_WARM_MB")) {
				(Some(v), _) if unlimited(&v) => u64::MAX,
				(Some(v), _) => v.parse().expect("SPLIT_WARM_ROWS: a row count or inf"),
				(None, Some(v)) if unlimited(&v) => u64::MAX,
				(None, Some(v)) => (v.parse::<f64>().expect("SPLIT_WARM_MB: megabytes or inf") * 1_048_576.0 / Self::ROW_DRAM_BYTES) as u64,
				(None, None) => 0,
			};

			let rewarm = var("SPLIT_REWARM").map_or(warm_rows > 0, |v| v == "1" || v == "on");
			let all_cxl = var("SPLIT_ALL_CXL").is_some_and(|v| v == "1" || v == "on");

			if let Some(n) = crate::numa_alloc::index_node_from_env() {
				eprintln!("ICX index pool: the slow tables on node {n} (PAPER_INDEX_NODE), apart from the slow tier's values");
			}
			if let Some(n) = crate::numa_alloc::dram_index_node_from_env() {
				eprintln!("DRAMINDEX pool: the index's DRAM tables and copy cache on node {n} (PAPER_INDEX_DRAM_NODE), the global allocator on node {}", crate::numa_alloc::fast_node_physical());
			}
			let index_dram_pct = var("SPLIT_INDEX_DRAM_PCT").map(|v| {
				let pct: u8 = v.parse().expect("SPLIT_INDEX_DRAM_PCT: a percentage, 0 to 100");
				assert!(pct <= 100, "SPLIT_INDEX_DRAM_PCT: a percentage, 0 to 100");
				pct
			});
			let heat_ms = var("SPLIT_SHARD_HEAT_MS").map(|v| {
				let ms: u32 = v.parse().expect("SPLIT_SHARD_HEAT_MS: milliseconds");
				assert!(ms > 0, "SPLIT_SHARD_HEAT_MS: milliseconds, more than 0");
				assert!(index_dram_pct.is_some() && !all_cxl, "SPLIT_SHARD_HEAT_MS needs SPLIT_INDEX_DRAM_PCT (and not SPLIT_ALL_CXL)");
				ms
			});
			let ctrl_dram = var("SPLIT_CTRL_DRAM").is_some_and(|v| v == "1" || v == "on");
			let buckets = var("SPLIT_BUCKETS");
			let two_choice = buckets.as_deref() == Some("2");
			let buckets = two_choice || buckets.is_some_and(|v| v == "1" || v == "on");
			let bucket_dram_pct = var("SPLIT_BUCKETS_DRAM_PCT").map(|v| {
				let pct: u8 = v.parse().expect("SPLIT_BUCKETS_DRAM_PCT: a percentage, 0 to 100");
				assert!(pct <= 100 && buckets, "SPLIT_BUCKETS_DRAM_PCT: a percentage, 0 to 100, with SPLIT_BUCKETS");
				pct
			});
			let bucket_chunks = var("SPLIT_BUCKET_CHUNKS").is_some_and(|v| v == "1" || v == "on");
			assert!(!bucket_chunks || two_choice, "SPLIT_BUCKET_CHUNKS needs SPLIT_BUCKETS=2");
			let pack = var("SPLIT_BUCKET_CHUNK_PACK");
			assert!(pack.is_none() || bucket_chunks, "SPLIT_BUCKET_CHUNK_PACK needs SPLIT_BUCKET_CHUNKS=1");
			let f14 = var("SPLIT_F14").is_some_and(|v| v == "1" || v == "on");
			assert!(!(f14 && buckets), "SPLIT_F14 and SPLIT_BUCKETS are two different maps");
			let f14_dram_tags = var("SPLIT_F14_DRAM_TAGS").is_some_and(|v| v == "1" || v == "on");
			assert!(!f14_dram_tags || f14, "SPLIT_F14_DRAM_TAGS needs SPLIT_F14=1");
			let bucket_slots = var("SPLIT_BUCKET_SLOTS").map(|v| match v.as_str() {
				"6" => 6u8,
				"5" => 5,
				other => panic!("SPLIT_BUCKET_SLOTS: 6 or 5, not {other}"),
			});
			assert!(bucket_slots.is_none() || !(f14 || buckets), "SPLIT_BUCKET_SLOTS is a map of its own (not with SPLIT_F14 or SPLIT_BUCKETS)");
			let bucket_pack = match pack.as_deref() {
				None | Some("room") => buckets::ChunkPack::Room,
				Some("held") => buckets::ChunkPack::Held,
				Some("room2") => buckets::ChunkPack::Room2,
				Some(other) => panic!("SPLIT_BUCKET_CHUNK_PACK: held, room or room2, not {other}"),
			};
			let mut config = SplitConfig { tags, warm_rows, rewarm, all_cxl, index_dram_pct, heat_ms, ctrl_dram, buckets, two_choice, bucket_dram_pct, bucket_chunks, bucket_pack, f14, f14_dram_tags, bucket_slots };

			if config.buckets {
				config = SplitConfig { two_choice, bucket_dram_pct, bucket_chunks, bucket_pack, ..SplitConfig::BUCKETS };
			}

			if config.f14 {
				config = SplitConfig { f14: true, f14_dram_tags, ..SplitConfig::ORIGINAL };
			}

			if config.bucket_slots.is_some() {
				config = SplitConfig { bucket_slots, ..SplitConfig::ORIGINAL };
			}

			if config.whole_shards() {
				config.warm_rows = 0;
				config.rewarm = false;
			}

			if config != Self::ORIGINAL {
				eprintln!("SPLITCONFIG {config:?}");
			}

			config
		})
	}
}

/// Prefetches where a lookup of `key` starts in the table `hint` names: the
/// control group it probes first (both lines if it straddles two) and the rows
/// of that group's first four buckets. No lock; a stale hint wastes the fetch.
#[inline]
fn prefetch_table<T>(hint: &TableHint, key: HashedKey) {
	let Some((ctrl, buckets)) = hint.geometry::<T>() else { return };
	let pos = key as usize & (buckets - 1);
	let group = ctrl + pos;
	let row = core::mem::size_of::<T>();

	crate::read_path::prefetch_lines(group, 1 + u32::from(group % 64 + GROUP_WIDTH > 64));

	// Bucket i's row is at ctrl - (i + 1) * row: rows run downward.
	let high = ctrl - pos * row;
	let low = high.saturating_sub(4 * row);

	crate::read_path::prefetch_lines(low, ((high - 1) / 64 - low / 64 + 1) as u32);
}

/// cfi: `SPLIT_COPY_FORGET_ALL=1` clears the key's copy on every insert, as before; unset, only an insert that
/// replaces an existing row clears it (a fresh key cannot have a copy). Read once; prints
/// `SPLITCOPYFORGET all` when set.
fn copy_forget_all_env() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();

	*ON.get_or_init(|| {
		let on = std::env::var("SPLIT_COPY_FORGET_ALL").is_ok_and(|v| v.trim() == "1");

		if on {
			eprintln!("SPLITCOPYFORGET all");
		}

		on
	})
}

/// cpf: `SPLIT_COPY_PREFETCH=0` (or off / false / no) skips the copy line's prefetch before the shard lock; on by
/// default. Read once; prints `SPLITCOPYPREFETCH off` when off.
fn copy_prefetch_env() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();

	*ON.get_or_init(|| {
		let off = std::env::var("SPLIT_COPY_PREFETCH")
			.is_ok_and(|v| ["0", "off", "false", "no"].iter().any(|o| v.trim().eq_ignore_ascii_case(o)));

		if off {
			eprintln!("SPLITCOPYPREFETCH off");
		}

		!off
	})
}

/// pff: `SPLIT_PREFETCH_FAST=1` (`TieredObjectMap::prefetch_fast`), read once;
/// prints `SPLITPREFETCH fast=1` when on.
fn prefetch_fast_env() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();

	*ON.get_or_init(|| {
		let on = std::env::var("SPLIT_PREFETCH_FAST").is_ok_and(|v| v.trim() == "1");

		if on {
			eprintln!("SPLITPREFETCH fast=1");
		}

		on
	})
}

/// `SPLIT_PREFETCH_SLOW=1` (`TieredObjectMap::prefetch_slow`), read once;
/// prints `SPLITPREFETCH slow=1` when on.
fn prefetch_slow_env() -> bool {
	static ON: OnceLock<bool> = OnceLock::new();

	*ON.get_or_init(|| {
		let on = std::env::var("SPLIT_PREFETCH_SLOW").is_ok_and(|v| v.trim() == "1");

		if on {
			eprintln!("SPLITPREFETCH slow=1");
		}

		on
	})
}

/// cpc: one 64-byte line of the DRAM copy cache (`SPLIT_COPY_CACHE_MB`): [`COPY_WAYS`] ways, each a key and a
/// bitwise copy of its row's object. Written only under the shard's write lock.
#[repr(C, align(64))]
struct CopyLine<K, V> {
	ways: [CopyWay<K, V>; COPY_WAYS],
}

/// cpc: one way of a [`CopyLine`].
#[repr(C)]
struct CopyWay<K, V> {
	/// The row's key; [`COPY_EMPTY`] when the way holds nothing.
	key: HashedKey,
	/// A bitwise copy of the row's object: never dropped (the row owns the object) and valid exactly while `key` is
	/// set, because every change to the row's object clears `key` first, under the same write lock.
	///
	/// ict (`Shard::copy_owned`): instead an OWNED object, onto a DRAM copy of the row's CXL item (`crate::ict`):
	/// initialized exactly while `key` is set, dropped when the way is cleared (`Shard::ict_drop_way`).
	object: core::mem::MaybeUninit<Object<K, V>>,
}

/// cpc: ways per copy line.
const COPY_WAYS: usize = 4;

/// cpc: an empty way's key (a key that hashes to 0 is never copied).
const COPY_EMPTY: HashedKey = 0;

/// cpc: a shard's copy lines, every way empty; no allocation when `lines` is 0.
fn copy_array<K, V>(dram: &Counted<crate::numa_alloc::DramIndex>, lines: usize) -> DramVec<CopyLine<K, V>> {
	let mut copy = DramVec::with_capacity_in(lines, dram.clone());

	for _ in 0..lines {
		copy.push(CopyLine { ways: core::array::from_fn(|_| CopyWay { key: COPY_EMPTY, object: core::mem::MaybeUninit::uninit() }) });
	}

	copy
}

/// cpc: the copy line `key` maps to, of `lines` (any count): a multiplicative hash of the key, scaled to the line
/// count by its high 64 bits (apart from the shard's and hashbrown's bits).
#[inline]
fn copy_index_of(key: HashedKey, lines: usize) -> usize {
	((u128::from(key.wrapping_mul(0xD6E8_FEB8_6659_FD93)) * lines as u128) >> 64) as usize
}

/// cpc: `SPLIT_COPY_CACHE_MB=<MiB>`, read once: the copy cache's DRAM bytes, all shards together (0: off).
fn copy_cache_env_bytes() -> u64 {
	static BYTES: OnceLock<u64> = OnceLock::new();

	*BYTES.get_or_init(|| match std::env::var("SPLIT_COPY_CACHE_MB").ok().map(|v| v.trim().to_owned()).filter(|v| !v.is_empty()) {
		Some(v) => (v.parse::<f64>().expect("SPLIT_COPY_CACHE_MB: MiB") * 1_048_576.0) as u64,
		None => 0,
	})
}

/// cpc: copy lines a shard for `bytes` over `amount` shards (rounded down, at least 1; 0 when off or refused).
fn copy_lines_for<K, V>(config: &SplitConfig, amount: usize, bytes: u64) -> usize {
	if bytes == 0 {
		return 0;
	}

	let object = core::mem::size_of::<Object<K, V>>();
	let fits = object == 8 && core::mem::size_of::<CopyLine<K, V>>() == 64;

	if !(config.all_cxl && !config.buckets && !config.f14 && config.bucket_slots.is_none() && fits) {
		eprintln!("COPYCACHE refused: needs SPLIT_ALL_CXL=1 on hashbrown tables and 8-byte objects (all_cxl={} buckets={} f14={} slots={:?} object={object} B)", config.all_cxl, config.buckets, config.f14, config.bucket_slots);
		return 0;
	}

	let per_shard = (bytes / 64 / amount as u64).max(1);
	let lines = per_shard as usize;

	static SAID: std::sync::Once = std::sync::Once::new();
	SAID.call_once(|| eprintln!("COPYCACHE on: {lines} lines x {amount} shards = {} B DRAM, {COPY_WAYS} ways, random eviction", lines * amount * 64));

	lines
}

/// How many of `amount` shards `pct` percent is, rounded to nearest.
fn dram_shard_count(pct: u8, amount: usize) -> usize {
	(amount * pct as usize + 50) / 100
}

/// A cuckoo filter (Fan et al., CoNEXT 2014) over one shard's slow-table keys,
/// in DRAM: 4-way buckets of 16-bit fingerprints (the hash's bits 32-47), a
/// key's two buckets its home (the low bits) and the home XOR a hash of the
/// fingerprint.
///
/// No false negatives. Deleting a key that was inserted never changes another
/// key's answer: two keys with one fingerprint that share a bucket share BOTH
/// buckets (the alternate is a function of the bucket and the fingerprint
/// alone), so the filter is a multiset over (bucket pair, fingerprint) and
/// either copy answers for both. An absent key matches with probability about
/// 8 / 2^16. A kick chain that gives up leaves one fingerprint homeless; the
/// shard then rebuilds the filter, larger, from the slow table, which already
/// holds the row.
pub(crate) struct TagFilter {
	slots: DramVec<u16>,
	/// Buckets - 1 (a power of two).
	mask: usize,
	len: usize,
}

const WAYS: usize = 4;
const MAX_KICKS: usize = 500;
const TAG_FLOOR_BUCKETS: usize = 16;

/// The bytes `vec`'s allocation holds (none for an unallocated one).
fn vec_bytes<T>(vec: &DramVec<T>) -> u64 {
	match vec.capacity() {
		0 => 0,
		capacity => crate::meta::usable(capacity * core::mem::size_of::<T>(), core::mem::align_of::<T>()),
	}
}

impl TagFilter {
	/// No buckets and nothing allocated: what a shard holds until its first
	/// slow row (the first `tag` finds it crowded and rebuilds).
	fn empty(alloc: Counted<crate::numa_alloc::DramIndex>) -> TagFilter {
		TagFilter { slots: DramVec::new_in(alloc), mask: 0, len: 0 }
	}

	fn new(alloc: Counted<crate::numa_alloc::DramIndex>, buckets: usize) -> TagFilter {
		let buckets = buckets.max(TAG_FLOOR_BUCKETS).next_power_of_two();
		let mut slots = DramVec::with_capacity_in(buckets * WAYS, alloc);
		slots.resize(buckets * WAYS, 0);

		TagFilter { slots, mask: buckets - 1, len: 0 }
	}

	#[inline]
	fn fingerprint(key: HashedKey) -> u16 {
		match (key >> 32) as u16 {
			0 => 1,
			fp => fp,
		}
	}

	#[inline]
	fn home(&self, key: HashedKey) -> usize {
		key as usize & self.mask
	}

	#[inline]
	fn alternate(&self, bucket: usize, fp: u16) -> usize {
		(bucket ^ (fp as usize).wrapping_mul(0x5bd1_e995)) & self.mask
	}

	#[inline]
	fn bucket(&self, bucket: usize) -> &[u16] {
		&self.slots[bucket * WAYS..bucket * WAYS + WAYS]
	}

	#[inline]
	fn contains(&self, key: HashedKey) -> bool {
		if self.slots.is_empty() {
			return false;
		}

		let fp = Self::fingerprint(key);
		let home = self.home(key);

		self.bucket(home).contains(&fp) || self.bucket(self.alternate(home, fp)).contains(&fp)
	}

	#[inline]
	fn put(&mut self, bucket: usize, fp: u16) -> bool {
		match self.slots[bucket * WAYS..bucket * WAYS + WAYS].iter_mut().find(|slot| **slot == 0) {
			Some(slot) => {
				*slot = fp;
				true
			},
			None => false,
		}
	}

	/// `Err` when the kick chain gave up: one fingerprint is then homeless and
	/// the filter must be rebuilt.
	fn insert(&mut self, key: HashedKey) -> Result<(), ()> {
		let mut fp = Self::fingerprint(key);
		let home = self.home(key);
		let alternate = self.alternate(home, fp);

		if self.put(home, fp) || self.put(alternate, fp) {
			self.len += 1;
			return Ok(());
		}

		let mut bucket = if fp & 1 == 0 { home } else { alternate };

		for kick in 0..MAX_KICKS {
			std::mem::swap(&mut fp, &mut self.slots[bucket * WAYS + kick % WAYS]);
			bucket = self.alternate(bucket, fp);

			if self.put(bucket, fp) {
				self.len += 1;
				return Ok(());
			}
		}

		Err(())
	}

	/// Removes one copy of `key`'s fingerprint; whether there was one.
	fn remove(&mut self, key: HashedKey) -> bool {
		let fp = Self::fingerprint(key);
		let home = self.home(key);
		let alternate = self.alternate(home, fp);

		for bucket in [home, alternate] {
			if let Some(slot) = self.slots[bucket * WAYS..bucket * WAYS + WAYS].iter_mut().find(|slot| **slot == fp) {
				*slot = 0;
				self.len -= 1;
				return true;
			}
		}

		false
	}

	/// Over 90% full: rebuild larger before the next insert.
	#[inline]
	fn crowded(&self) -> bool {
		(self.len + 1) * 10 > self.slots.len() * 9
	}

	/// Under 1/8 full and above the floor: rebuild smaller.
	#[inline]
	fn sparse(&self) -> bool {
		self.mask + 1 > TAG_FLOOR_BUCKETS && self.len * 8 < self.slots.len()
	}

	fn bytes(&self) -> u64 {
		vec_bytes(&self.slots)
	}
}

/// One shard's read and placement counters (relaxed; summed by
/// [`TieredObjectMap::split_stats`]). Only the slow paths count: a fast hit
/// counts nothing.
#[derive(Default)]
struct ShardCounters {
	warm_hits: AtomicU64,
	cold_hits: AtomicU64,
	tag_skips: AtomicU64,
	tag_false_positives: AtomicU64,
	spills: AtomicU64,
	rewarms: AtomicU64,
	tag_rebuilds: AtomicU64,
	sweep_visits: AtomicU64,
	/// Whole-shard moves (`Shard::rehome`).
	shard_moves: AtomicU64,
	/// Buckets: heads a read read after its home one.
	extra_heads: AtomicU64,
	/// F14: tag matches that were another key (an item read and a rehash),
	/// and chunks lookups read past their home one.
	f14_false_tags: AtomicU64,
	f14_extra_chunks: AtomicU64,
	/// 8-byte buckets: false tag matches in heads and tails, tails read (a
	/// CXL chunk), and fast entries found in a tail.
	b8_false_head: AtomicU64,
	b8_false_tail: AtomicU64,
	b8_tail_reads: AtomicU64,
	b8_fast_tail_hits: AtomicU64,
	/// cpc: reads answered by the copy cache; copies made; copies a fill overwrote; copies dropped because their
	/// row changed or went; cold reads whose copy was skipped (the write lock was taken).
	copy_hits: AtomicU64,
	copy_fills: AtomicU64,
	copy_evictions: AtomicU64,
	copy_invalidations: AtomicU64,
	copy_fill_skips: AtomicU64,
	/// rtp: the row policy's moves (`row_policy`): rows to DRAM and to CXL; CXL reads the policy declined (LFU);
	/// promotions skipped because the write lock was taken, or whose row had moved by then; ghost hits (S3-FIFO);
	/// DRAM-table rebuilds and their write-lock time; queue entries skipped as stale and queue compactions
	/// (S3-FIFO); sketch halvings (LFU); evictions that found no live queue entry (S3-FIFO).
	row_promotions: AtomicU64,
	row_demotions: AtomicU64,
	admit_declines: AtomicU64,
	promote_skips: AtomicU64,
	promote_raced: AtomicU64,
	ghost_hits: AtomicU64,
	row_rebuilds: AtomicU64,
	row_rebuild_ns: AtomicU64,
	stale_skips: AtomicU64,
	s3_compactions: AtomicU64,
	lfu_halvings: AtomicU64,
	rp_fallbacks: AtomicU64,
	/// rsa: promotions (and new keys) whose line had all 4 ways wanted; lazy demotions; lazy rows wanted again.
	conflicts: AtomicU64,
	lazy_demotions: AtomicU64,
	rewanted: AtomicU64,
	/// rs2: rows put in their second line; lookups that read the second line, and found the row there.
	sa_second_placed: AtomicU64,
	sa_line2_probes: AtomicU64,
	sa_second_hits: AtomicU64,
	/// rf14: promotions refused and new keys filed on CXL because the shard's F14 table was full; lookups that
	/// probed more than one chunk and the longest probe (chunks); tag matches that were another key.
	rf_full_promotions: AtomicU64,
	rf_full_new: AtomicU64,
	rf_multi_probe: AtomicU64,
	rf_probe_max: AtomicU64,
	rf_false_tags: AtomicU64,
}

/// cto: PAPER_MAP_COUNTERS -- whether the per-shard read/placement counters are kept: `on`, or off by DEFAULT outside
/// tests (every GET hit bumped its shard's counter, a line every client reading that shard writes). Read once;
/// announces itself.
fn map_counters_on() -> bool {
	static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

	*ON.get_or_init(|| {
		let on = match std::env::var("PAPER_MAP_COUNTERS").ok().as_deref().map(str::trim) {
			Some("on") | Some("1") => true,
			Some("off") | Some("0") => false,
			_ => cfg!(test),
		};
		eprintln!("MAPCOUNTERS {}: the split map's per-shard read/placement counters (SPLITSTATS hits) {}", if on { "on" } else { "off" }, if on { "kept" } else { "not kept (0)" });
		on
	})
}

#[inline]
fn bump(counter: &AtomicU64) {
	if map_counters_on() {
		counter.fetch_add(1, Ordering::Relaxed);
	}
}

/// Where a read found its key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Found {
	/// A fast value's row, in the fast table.
	Fast,
	/// A slow value's row kept in the fast table (a warm row).
	Warm,
	/// A slow value's row in the slow table (a cold row).
	Cold,
}

impl Found {
	/// The table the row is in.
	#[inline]
	fn table(self) -> Tier {
		match self {
			Found::Fast | Found::Warm => Tier::Fast,
			Found::Cold => Tier::Slow,
		}
	}
}

/// One shard: the lock (the `RwLock` around this), the two tables, and the
/// warm-row and tag state.
pub struct Shard<K, V> {
	fast: FastTable<K, V>,
	slow: SlowTable<K, V>,
	/// Tags of the slow table's rows (`SplitConfig::tags`).
	tags: Option<TagFilter>,
	/// Rows in the fast table whose value is slow (warm rows).
	warm: u64,
	/// One access bit per fast-table bucket for the warm rows' CLOCK sweep:
	/// set by a read that finds a warm row, cleared by the hand. Sized to the
	/// table lazily (a rehash moves rows, so the bits then mean nothing and
	/// are dropped); empty unless the budget is finite and non-zero.
	touched: DramVec<AtomicU64>,
	/// The sweep's next bucket.
	hand: usize,
	/// The shard's own DRAM allocations (tags, bits), charged with the fast
	/// tables to the fast tier's metadata.
	dram: Counted<crate::numa_alloc::DramIndex>,
	counters: ShardCounters,
	/// Where this shard files its rows (`SplitConfig::whole_shards`).
	home: RowHome,
	/// `SplitConfig::buckets`: the shard's one table (the two above stay
	/// empty and allocate nothing).
	bucketed: bool,
	bk: Buckets<K, V>,
	/// `SplitConfig::f14`: the shard's two tables (the hashbrown ones stay
	/// empty and allocate nothing).
	f14: Option<F14Pair<K, V>>,
	/// The hashbrown tables' resizes and in-place rehashes (diagnostics).
	hb_fast: HbResizes,
	hb_slow: HbResizes,
	/// `SplitConfig::bucket_slots`: the shard's one table.
	b8: Option<B8Pair<K, V>>,
	/// cpc: the DRAM copy cache's lines (`SPLIT_COPY_CACHE_MB`; empty when off), a power of two of them.
	copy: DramVec<CopyLine<K, V>>,
	/// cpc: log2 of the copy lines.
	copy_bits: u32,
	/// cpc: random eviction's generator, advanced under the write lock.
	copy_rng: u64,
	/// ict: whether the ways OWN their objects -- DRAM copies of the CXL items (`crate::ict`) -- rather than holding
	/// bitwise copies of the rows' objects (the copy cache). Fixed at construction.
	copy_owned: bool,
	/// ict: the copies' charges (P's unit), the whole map's: shared by its shards.
	ict_bytes: Arc<AtomicI64>,
	/// ict: copies this shard holds, shared with its slot so the evictor skips an empty shard without its lock.
	/// Written under the write lock.
	ict_count: Arc<AtomicU64>,
	/// ict: CLOCK's reference bits, one byte a line (bit i: way i), set by a DRAM hit under the read lock. Empty
	/// unless the rule reads them.
	ict_refs: DramVec<AtomicU8>,
	/// ict: the sampled rule's stamps, one a way: the logical clock at its last DRAM hit (`crate::ict::tick`). Empty
	/// unless the rule reads them.
	ict_stamps: DramVec<[AtomicU32; COPY_WAYS]>,
	/// ict: CLOCK's hand, a line. Under the write lock.
	ict_hand: usize,
	/// rtp: the row policy (`row_policy`; `None`: off).
	rp: Option<Box<row_policy::RowPolicy>>,
	/// rsa: the set-associative DRAM rows (`row_sa`; `None`: off), in place of the hashbrown DRAM table.
	sa: Option<Box<row_sa::SaTable<K, V>>>,
	/// rf14: the fixed F14 DRAM rows (`row_f14`; `None`: off), in place of the hashbrown DRAM table.
	rf: Option<Box<row_f14::F14Rows<K, V>>>,
}

/// ict: the copies' own drops: copy-dropping happens in the shard's `Drop` (its map's), which a copy cache of bitwise
/// copies must not run.
impl<K, V> Drop for Shard<K, V> {
	fn drop(&mut self) {
		if self.copy_owned {
			self.copy_clear();
		}
	}
}

/// ict: what [`TieredObjectMap::ict_source`] found for the copier.
pub(crate) enum IctSource<K> {
	/// The row's CXL item (a strong handle: it stays readable with no lock held).
	Slow(TieredValue<K>),
	/// The key already has a copy.
	Copied,
	/// No row, or its item not on CXL.
	Gone,
}

/// ict: what [`TieredObjectMap::ict_install`] did with a copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum IctInstall {
	Installed,
	/// The row went.
	Gone,
	/// The row holds another item now (an overwrite during the copy).
	Superseded,
	/// A copy of the key was installed meanwhile.
	Already,
}

/// ict: the copy table at a moment (`TieredObjectMap::ict_table`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct IctTable {
	pub lines: u64,
	pub ways: u64,
	pub valid: u64,
	/// The table's DRAM: lines, reference bits, stamps.
	pub table_bytes: u64,
	/// The valid ways' charges, summed from the ways themselves.
	pub copy_bytes: i64,
}

/// ict: the evictor's random numbers (any thread's own).
fn ict_rand() -> u64 {
	use std::cell::Cell;

	thread_local! {
		static STATE: Cell<u64> = Cell::new({
			// A different seed a thread: its stack's address and the clock.
			let local = 0u8;
			let addr = &local as *const u8 as u64;
			let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
			((addr ^ now) ^ 0x9E37_79B9_7F4A_7C15).wrapping_mul(0xD6E8_FEB8_6659_FD93) | 1
		});
	}

	STATE.with(|state| {
		let mut x = state.get();
		x ^= x << 13;
		x ^= x >> 7;
		x ^= x << 17;
		state.set(x);
		x
	})
}

/// ict: a random set bit of a way mask (non-zero).
#[inline]
fn ict_random_way(mask: u8, random: u64) -> usize {
	let mut k = (random % u64::from(mask.count_ones())) as u32;
	let mut m = mask;

	while k > 0 {
		m &= m - 1;
		k -= 1;
	}

	m.trailing_zeros() as usize
}

/// The most buckets one sweep visits beyond four per row it must spill.
const SWEEP_VISITS: usize = 256;

#[inline]
fn eq<K, V>(key: HashedKey) -> impl Fn(&Row<K, V>) -> bool {
	move |row| row.0 == key
}

#[inline]
fn rehash<K, V>(row: &Row<K, V>) -> u64 {
	row.0
}

/// A table this small is never shrunk.
const SHRINK_FLOOR: usize = 128;

/// One hashbrown table's resizes under the shard's write lock (diagnostics):
/// an insert with no growth left either rehashes in place (its tombstones
/// reclaimed: the same buckets, room again) or grows; a sparse table shrinks.
/// Counts and time, in all and the longest (ns).
#[derive(Clone, Copy, Debug, Default)]
struct HbResizes {
	in_place: u64,
	in_place_ns: u64,
	in_place_max: u64,
	grows: u64,
	grow_ns: u64,
	grow_max: u64,
	shrinks: u64,
	shrink_ns: u64,
	shrink_max: u64,
}

/// `table.insert_unique` of `row`, counting a rehash or growth it does.
#[inline]
fn hb_insert<K, V, A: Allocator>(table: &mut HashTable<Row<K, V>, A>, stats: &mut HbResizes, row: Row<K, V>) {
	if table.len() < table.capacity() {
		table.insert_unique(row.0, row, rehash);
		return;
	}

	// No growth left: a free slot rehashes or grows the table, a tombstone
	// takes the row as it is.
	let buckets = table.num_buckets();
	let started = std::time::Instant::now();
	table.insert_unique(row.0, row, rehash);
	let ns = started.elapsed().as_nanos() as u64;

	if table.num_buckets() != buckets {
		stats.grows += 1;
		stats.grow_ns += ns;
		stats.grow_max = stats.grow_max.max(ns);
	} else if table.capacity() > table.len() {
		stats.in_place += 1;
		stats.in_place_ns += ns;
		stats.in_place_max = stats.in_place_max.max(ns);
	}
}

/// [`shrink_if_sparse`], timed.
#[inline]
fn shrink_timed<K, V, A: Allocator>(table: &mut HashTable<Row<K, V>, A>, stats: &mut HbResizes) {
	let capacity = table.capacity();

	if capacity > SHRINK_FLOOR && table.len() * 8 < capacity * 3 {
		let started = std::time::Instant::now();
		shrink_if_sparse(table);
		let ns = started.elapsed().as_nanos() as u64;
		stats.shrinks += 1;
		stats.shrink_ns += ns;
		stats.shrink_max = stats.shrink_max.max(ns);
	}
}

/// Shrinks `table` to fit its rows when they fill under 3/8 of its capacity.
///
/// The one place this map departs from DashMap, which never shrinks a shard.
/// Rows FLOW between the two tables here -- a burst of new keys is admitted
/// fast and then demoted -- so a table that kept its high-water allocation
/// would hold DRAM for rows that now live in the slow table: measured before
/// this existed, lru-compact-hybrid with half of 4M objects demoted kept fast
/// tables as large as a DashMap holding all 4M (168 MB) next to 84 MB of slow
/// tables, and saved no DRAM at all.
///
/// The hysteresis: a table grows when full (hashbrown's 7/8 load) to half
/// full, and shrinks below 3/8 full to between 3/8 and 3/4 full -- so a
/// table must lose a quarter of its rows after a growth, or gain a third
/// after a shrink, before it resizes again. A shrink rehashes the table's rows
/// under the shard's write lock.
#[inline]
fn shrink_if_sparse<K, V, A: Allocator>(table: &mut HashTable<Row<K, V>, A>) {
	let capacity = table.capacity();

	if capacity > SHRINK_FLOOR && table.len() * 8 < capacity * 3 {
		table.shrink_to(table.len(), rehash);
	}
}

impl<K, V> Shard<K, V> {
	fn new(
		fast_bytes: &Arc<AtomicI64>,
		slow_bytes: &Arc<AtomicI64>,
		config: SplitConfig,
		home: RowHome,
		hints: &[Arc<TableHint>; 2],
		ctrl: &Option<Arc<CtrlSplit>>,
		dram_only: bool,
		copy_lines: usize,
		seed: u64,
		ict: Option<(bool, bool)>,
		ict_bytes: &Arc<AtomicI64>,
		ict_count: &Arc<AtomicU64>,
	) -> Self {
		let dram = Counted { inner: crate::numa_alloc::DramIndex, bytes: fast_bytes.clone() };
		let slow = SlowAlloc::for_rows::<Row<K, V>>(Counted { inner: crate::numa_alloc::IndexSlow, bytes: slow_bytes.clone() }, ctrl.clone());
		let copy = copy_array::<K, V>(&dram, copy_lines);
		let (refs, stamps) = ict.unwrap_or((false, false));
		let mut ict_refs = DramVec::with_capacity_in(if refs { copy_lines } else { 0 }, dram.clone());
		let mut ict_stamps = DramVec::with_capacity_in(if stamps { copy_lines } else { 0 }, dram.clone());

		for _ in 0..ict_refs.capacity().min(copy_lines) {
			ict_refs.push(AtomicU8::new(0));
		}

		for _ in 0..ict_stamps.capacity().min(copy_lines) {
			ict_stamps.push([const { AtomicU32::new(0) }; COPY_WAYS]);
		}

		Shard {
			fast: HashTable::new_in(Hinted { inner: dram.clone(), hint: hints[0].clone() }),
			slow: HashTable::new_in(Hinted { inner: slow.clone(), hint: hints[1].clone() }),
			tags: config.tags.then(|| TagFilter::empty(dram.clone())),
			warm: 0,
			touched: DramVec::new_in(dram.clone()),
			hand: 0,
			f14: config.f14.then(|| {
				let table = f14::F14Table::new_in(slow.clone());
				let slow = if config.f14_dram_tags { table.with_mirror(dram.clone()) } else { table };

				F14Pair { fast: f14::F14Table::new_in(dram.clone()), slow, rehash: None }
			}),
			hb_fast: HbResizes::default(),
			hb_slow: HbResizes::default(),
			b8: config.bucket_slots.map(|slots| B8Pair {
				table: buckets8::BucketTable8::new_in(if slots == 5 { buckets8::Shape::FIVE } else { buckets8::Shape::SIX }, dram.clone(), slow.clone()),
				rehash: None,
			}),
			bucketed: config.buckets,
			bk: BucketTable::new_in(Hinted { inner: dram.clone(), hint: hints[0].clone() }, Hinted { inner: slow, hint: hints[1].clone() })
				.with_two_choice(config.two_choice)
				.with_chunks(config.bucket_chunks)
				.with_chunk_pack(config.bucket_pack)
				.with_dram_only(dram_only),
			copy,
			copy_bits: copy_lines.max(1).trailing_zeros(),
			copy_rng: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
			copy_owned: ict.is_some() && copy_lines != 0,
			ict_bytes: ict_bytes.clone(),
			ict_count: ict_count.clone(),
			ict_refs,
			ict_stamps,
			ict_hand: 0,
			dram,
			counters: ShardCounters::default(),
			home,
			rp: None,
			sa: None,
			rf: None,
		}
	}

	/// cpc: the copy line `key` maps to.
	#[inline]
	fn copy_index(&self, key: HashedKey) -> usize {
		copy_index_of(key, self.copy.len())
	}

	/// cpc: `key`'s object from the copy cache, if a way of its line holds it. Under the read lock.
	#[inline]
	fn copy_find(&self, key: HashedKey) -> Option<&Object<K, V>> {
		if self.copy.is_empty() || key == COPY_EMPTY {
			return None;
		}

		let line = &self.copy[self.copy_index(key)];

		for way in &line.ways {
			if way.key == key {
				// SAFETY: a way's key is set only together with its object (`copy_fill`), and cleared
				// (`copy_forget`, `copy_clear`) under the write lock before the row's object changes or goes. The
				// caller holds this shard, so the row and its object are alive and unchanged while the borrow lasts.
				return Some(unsafe { way.object.assume_init_ref() });
			}
		}

		None
	}

	/// cpc: copies `key`'s row's object into its line: an empty way first, else a random one. Under the write lock.
	/// Whether it copied.
	fn copy_fill(&mut self, key: HashedKey) -> bool {
		if self.copy.is_empty() || key == COPY_EMPTY || self.copy_owned {
			return false;
		}

		let Some((_, object)) = self.find(key) else { return false };
		// SAFETY: a bitwise copy that is never dropped (`MaybeUninit`): the row keeps owning the object.
		let copy = core::mem::MaybeUninit::new(unsafe { core::ptr::read(object) });

		let index = self.copy_index(key);
		self.copy_rng = self.copy_rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
		let random = (self.copy_rng >> 62) as usize;
		let line = &mut self.copy[index];

		if line.ways.iter().any(|way| way.key == key) {
			return false;
		}

		let way = line.ways.iter().position(|way| way.key == COPY_EMPTY).unwrap_or(random);

		if line.ways[way].key != COPY_EMPTY {
			bump(&self.counters.copy_evictions);
		}

		line.ways[way] = CopyWay { key, object: copy };
		bump(&self.counters.copy_fills);

		true
	}

	/// cpc: drops `key`'s copy, if any. Under the write lock, before the row's object changes or goes.
	#[inline]
	fn copy_forget(&mut self, key: HashedKey) {
		if self.copy.is_empty() || key == COPY_EMPTY {
			return;
		}

		let index = self.copy_index(key);

		if self.copy_owned {
			for way in 0..COPY_WAYS {
				if self.copy[index].ways[way].key == key {
					self.ict_drop_way(index, way, crate::ict::Stat::Invalidated, crate::ict::Stat::InvalidatedBytes);
					bump(&self.counters.copy_invalidations);
				}
			}

			return;
		}

		for way in self.copy[index].ways.iter_mut() {
			if way.key == key {
				way.key = COPY_EMPTY;
				bump(&self.counters.copy_invalidations);
			}
		}
	}

	/// cpc: drops every copy. Under the write lock.
	fn copy_clear(&mut self) {
		if self.copy_owned {
			for line in 0..self.copy.len() {
				for way in 0..COPY_WAYS {
					if self.copy[line].ways[way].key != COPY_EMPTY {
						self.ict_drop_way(line, way, crate::ict::Stat::Invalidated, crate::ict::Stat::InvalidatedBytes);
					}
				}
			}

			return;
		}

		for line in self.copy.iter_mut() {
			for way in line.ways.iter_mut() {
				way.key = COPY_EMPTY;
			}
		}
	}

	/// cpc: ways holding a copy.
	fn copy_valid(&self) -> u64 {
		self.copy.iter().map(|line| line.ways.iter().filter(|way| way.key != COPY_EMPTY).count() as u64).sum()
	}

	/// ict: `key`'s copy -- its line, way and object -- if a way holds it. Under the read lock.
	#[inline]
	fn copy_find_way(&self, key: HashedKey) -> Option<(usize, usize, &Object<K, V>)> {
		if self.copy.is_empty() || key == COPY_EMPTY {
			return None;
		}

		let line = self.copy_index(key);

		for (way, slot) in self.copy[line].ways.iter().enumerate() {
			if slot.key == key {
				// SAFETY: as `copy_find`: set together with its object, cleared under the write lock before the
				// object goes; the caller holds the shard.
				return Some((line, way, unsafe { slot.object.assume_init_ref() }));
			}
		}

		None
	}

	/// ict: a DRAM hit's mark for the eviction rule -- CLOCK's bit, the sampled stamp -- each written only when it
	/// changes. Under the read lock (atomics).
	#[inline]
	fn ict_touch(&self, line: usize, way: usize) {
		if let Some(bits) = self.ict_refs.get(line) {
			let bit = 1u8 << way;

			if bits.load(Ordering::Relaxed) & bit == 0 {
				bits.fetch_or(bit, Ordering::Relaxed);
			}
		}

		if let Some(stamps) = self.ict_stamps.get(line) {
			let now = crate::ict::tick();

			if stamps[way].load(Ordering::Relaxed) != now {
				stamps[way].store(now, Ordering::Relaxed);
			}
		}
	}

	/// ict: the mask of a line's valid ways.
	#[inline]
	fn ict_valid_mask(&self, line: usize) -> u8 {
		let mut mask = 0u8;

		for (way, slot) in self.copy[line].ways.iter().enumerate() {
			if slot.key != COPY_EMPTY {
				mask |= 1 << way;
			}
		}

		mask
	}

	/// ict: clears a valid owned way and drops its copy, counted as `count` / `bytes`; the charge it gave back.
	/// Under the write lock.
	fn ict_drop_way(&mut self, line: usize, way: usize, count: crate::ict::Stat, bytes: crate::ict::Stat) -> u64 {
		let slot = &mut self.copy[line].ways[way];

		debug_assert!(self.copy_owned && slot.key != COPY_EMPTY);
		slot.key = COPY_EMPTY;

		// SAFETY: an owned way's object is initialized exactly while its key is set; the key was set and is now
		// cleared, so this is the one read that takes it.
		let object = unsafe { slot.object.assume_init_read() };
		let charge = object.value().fast_charge();

		drop(object);
		self.ict_bytes.fetch_sub(charge as i64, Ordering::Relaxed);
		self.ict_count.fetch_sub(1, Ordering::Relaxed);
		crate::ict::add(count, 1);
		crate::ict::add(bytes, charge);

		charge
	}

	/// ict: the way of a FULL line a new copy displaces, by the rule. Under the write lock.
	fn ict_line_victim(&mut self, line: usize, evict: crate::ict::Evict) -> usize {
		use crate::ict::Evict;

		match evict {
			Evict::Clock if !self.ict_refs.is_empty() => {
				let bits = self.ict_refs[line].load(Ordering::Relaxed);

				match (0..COPY_WAYS).find(|way| bits & (1 << way) == 0) {
					Some(way) => way,
					None => {
						// Every way hit since the hand passed: their second chance is used up.
						self.ict_refs[line].store(0, Ordering::Relaxed);
						ict_random_way(0b1111, ict_rand())
					},
				}
			},

			Evict::Sampled if !self.ict_stamps.is_empty() => {
				let now = crate::ict::tick();
				let stamps = &self.ict_stamps[line];

				(0..COPY_WAYS).max_by_key(|&way| now.wrapping_sub(stamps[way].load(Ordering::Relaxed))).unwrap_or(0)
			},

			_ => ict_random_way(0b1111, ict_rand()),
		}
	}

	/// ict: drops one of this shard's copies by the rule, for room: its charge (none if the shard holds none), and
	/// the lines the search read. Under the write lock.
	fn ict_evict_here(&mut self, evict: crate::ict::Evict, samples: usize) -> (Option<u64>, u64) {
		use crate::ict::{Evict, Stat};

		let lines = self.copy.len();

		if lines == 0 || !self.copy_owned || self.ict_count.load(Ordering::Relaxed) == 0 {
			return (None, 0);
		}

		match evict {
			// The hand: a line's referenced ways lose their bit as it passes, its first unreferenced way goes. Two
			// passes at most: the first may only clear bits (no reader runs under the write lock to set them again).
			Evict::Clock if !self.ict_refs.is_empty() => {
				for probe in 0..2 * lines {
					let line = self.ict_hand;
					self.ict_hand = (self.ict_hand + 1) % lines;

					let mask = self.ict_valid_mask(line);

					if mask == 0 {
						continue;
					}

					let bits = self.ict_refs[line].fetch_and(!mask, Ordering::Relaxed);
					let unreferenced = mask & !bits;

					if unreferenced != 0 {
						let way = unreferenced.trailing_zeros() as usize;

						return (Some(self.ict_drop_way(line, way, Stat::Evicted, Stat::EvictedBytes)), probe as u64 + 1);
					}
				}

				(None, 2 * lines as u64)
			},

			// The least recently hit of `samples` valid ways, read from consecutive lines from a random one (the
			// keys are hashed to lines, so neighbours are unrelated).
			Evict::Sampled if !self.ict_stamps.is_empty() => {
				let now = crate::ict::tick();
				let start = (ict_rand() % lines as u64) as usize;
				let mut best: Option<(u32, usize, usize)> = None;
				let mut seen = 0;
				let mut probes = 0;

				for i in 0..lines {
					let line = (start + i) % lines;
					let mask = self.ict_valid_mask(line);

					probes += 1;

					for way in 0..COPY_WAYS {
						if mask & (1 << way) == 0 {
							continue;
						}

						let age = now.wrapping_sub(self.ict_stamps[line][way].load(Ordering::Relaxed));

						if best.is_none_or(|(oldest, _, _)| age > oldest) {
							best = Some((age, line, way));
						}

						seen += 1;
					}

					if seen >= samples {
						break;
					}
				}

				match best {
					Some((_, line, way)) => (Some(self.ict_drop_way(line, way, Stat::Evicted, Stat::EvictedBytes)), probes),
					None => (None, probes),
				}
			},

			// A random way of a random line: four random lines, then the first valid line from a random one.
			_ => {
				for probe in 0..4u64 {
					let line = (ict_rand() % lines as u64) as usize;
					let mask = self.ict_valid_mask(line);

					if mask != 0 {
						let way = ict_random_way(mask, ict_rand());

						return (Some(self.ict_drop_way(line, way, Stat::Evicted, Stat::EvictedBytes)), probe + 1);
					}
				}

				let start = (ict_rand() % lines as u64) as usize;

				for i in 0..lines {
					let line = (start + i) % lines;
					let mask = self.ict_valid_mask(line);

					if mask != 0 {
						let way = ict_random_way(mask, ict_rand());

						return (Some(self.ict_drop_way(line, way, Stat::Evicted, Stat::EvictedBytes)), 5 + i as u64);
					}
				}

				(None, 4 + lines as u64)
			},
		}
	}

	/// ict: installs `copy` as `key`'s copy if the row still holds `source` (the item it was copied from) and the
	/// key has none: a free way of its line, else one the rule displaces (a conflict). The copy takes the row's expiry
	/// now (a TTL change between the read and here). Under the write lock; a copy not installed is dropped.
	fn ict_install_here(&mut self, key: HashedKey, source: &TieredValue<K>, copy: TieredValue<K>, evict: crate::ict::Evict) -> IctInstall {
		use crate::ict::Stat;

		if !self.copy_owned || key == COPY_EMPTY {
			return IctInstall::Gone;
		}

		let expiry = match self.find(key) {
			None => return IctInstall::Gone,
			Some((_, object)) if !TieredValue::ptr_eq(object.value(), source) => return IctInstall::Superseded,
			Some((_, object)) => object.value().expiry(),
		};

		if copy.expiry() != expiry {
			copy.set_expiry(expiry);
		}

		let line = self.copy_index(key);

		if self.copy[line].ways.iter().any(|way| way.key == key) {
			return IctInstall::Already;
		}

		let way = match self.copy[line].ways.iter().position(|way| way.key == COPY_EMPTY) {
			Some(way) => way,
			None => {
				let way = self.ict_line_victim(line, evict);

				self.ict_drop_way(line, way, Stat::Conflicts, Stat::ConflictBytes);
				way
			},
		};

		let charge = copy.fast_charge();

		// The way is empty: nothing to drop under the new one.
		self.copy[line].ways[way] = CopyWay { key, object: core::mem::MaybeUninit::new(Object::from_value(copy)) };

		if let Some(bits) = self.ict_refs.get(line) {
			bits.fetch_and(!(1u8 << way), Ordering::Relaxed);
		}

		if let Some(stamps) = self.ict_stamps.get(line) {
			stamps[way].store(crate::ict::tick(), Ordering::Relaxed);
		}

		self.ict_bytes.fetch_add(charge as i64, Ordering::Relaxed);
		self.ict_count.fetch_add(1, Ordering::Relaxed);
		bump(&self.counters.copy_fills);

		IctInstall::Installed
	}

	/// A read's own bucket lookup: counts what it touched past the head.
	#[inline]
	fn bk_lookup(&self, key: HashedKey) -> Option<&Object<K, V>> {
		let (loc, probe) = self.bk.probe::<true>(key);

		if probe.extra_heads != 0 {
			self.counters.extra_heads.fetch_add(u64::from(probe.extra_heads), Ordering::Relaxed);
		}

		if probe.tail_false != 0 {
			self.counters.tag_false_positives.fetch_add(u64::from(probe.tail_false), Ordering::Relaxed);
		}

		let loc = loc?;
		let object = self.bk.get(loc);

		if !loc.in_head() {
			bump(&self.counters.cold_hits);
		} else if !object.is_fast() {
			bump(&self.counters.warm_hits);
		}

		Some(object)
	}

	/// Where `key`'s row is, and the row. `count`: a read's own lookup, which
	/// counts what it found and sets a warm row's access bit.
	#[inline]
	fn lookup(&self, key: HashedKey, count: bool) -> Option<(Found, &Object<K, V>)> {
		// rsa: the set-associative DRAM rows: the key's one line (4 ways), then the CXL table.
		if let Some(sa) = self.sa.as_deref() {
			// rs2: with two choices a key missing from its first line is looked for in its second.
			let (at, second) = sa.find_probe(key);

			if count && second {
				bump(&self.counters.sa_line2_probes);

				if at.is_some() {
					bump(&self.counters.sa_second_hits);
				}
			}

			if let Some((line, way)) = at {
				#[cfg(feature = "get_stages")]
				crate::get_stages::mark(crate::get_stages::FAST_PROBE);

				return Some((Found::Fast, sa.object(line, way)));
			}
		}

		// rf14: the fixed F14 DRAM rows: the key's home chunk (and its probe path), then the CXL table.
		if self.rf.is_some() {
			if let Some(object) = self.rf_lookup(key, count) {
				#[cfg(feature = "get_stages")]
				crate::get_stages::mark(crate::get_stages::FAST_PROBE);

				return Some((Found::Fast, object));
			}
		}

		// cpc: an all-CXL shard never allocates a DRAM table: nothing to probe there.
		let fast = if self.home == RowHome::Cxl || self.sa.is_some() || self.rf.is_some() { None } else { self.fast.find_bucket_index(key, eq(key)) };

		#[cfg(feature = "get_stages")]
		crate::get_stages::mark(crate::get_stages::FAST_PROBE);

		if let Some(index) = fast {
			let row = self.fast.get_bucket(index)?;

			if self.warm != 0 && row.1.value().tier() == Tier::Slow {
				if count {
					self.touch(index);
					bump(&self.counters.warm_hits);
				}

				return Some((Found::Warm, &row.1));
			}

			// rtp: a row policy's DRAM hit: its access bit, or LFU's count.
			if count && self.rp.is_some() {
				self.rp_hit(index, key);
			}

			return Some((Found::Fast, &row.1));
		}

		if let Some(tags) = &self.tags {
			if !tags.contains(key) {
				if count {
					bump(&self.counters.tag_skips);
				}

				return None;
			}
		}

		let slow = self.slow.find(key, eq(key));

		#[cfg(feature = "get_stages")]
		crate::get_stages::mark(crate::get_stages::SLOW_PROBE);

		match slow {
			Some(row) => {
				if count {
					bump(&self.counters.cold_hits);

					// rtp: LFU counts a CXL hit too.
					if self.rp.is_some() {
						self.rp_cold(key);
					}
				}

				Some((Found::Cold, &row.1))
			},
			None => {
				if count && self.tags.is_some() {
					bump(&self.counters.tag_false_positives);
				}

				None
			},
		}
	}

	/// `SplitConfig::bucket_slots`: a read's lookup of `key`'s object, counted.
	#[inline]
	fn b8_lookup(&self, key: HashedKey) -> Option<&Object<K, V>> {
		let pair = self.b8.as_ref()?;
		let rk = pair.rehash.as_deref()?;
		let (loc, probe) = pair.table.probe::<true>(key, &|object: &Object<K, V>| rk.rehash(object));

		if probe.false_head != 0 {
			self.counters.b8_false_head.fetch_add(u64::from(probe.false_head), Ordering::Relaxed);
		}
		if probe.false_tail != 0 {
			self.counters.b8_false_tail.fetch_add(u64::from(probe.false_tail), Ordering::Relaxed);
		}
		if probe.tails != 0 {
			self.counters.b8_tail_reads.fetch_add(u64::from(probe.tails), Ordering::Relaxed);
		}

		let loc = loc?;
		let object = pair.table.get(loc);

		if !loc.in_head() {
			bump(&self.counters.cold_hits);

			if object.is_fast() {
				bump(&self.counters.b8_fast_tail_hits);
			}
		} else if !object.is_fast() {
			bump(&self.counters.warm_hits);
		}

		Some(object)
	}

	/// `SplitConfig::f14`: where `key`'s object is, and the object. `count`:
	/// a read's own lookup, which counts a slow hit.
	#[inline]
	fn f14_lookup(&self, key: HashedKey, count: bool) -> Option<(Found, &Object<K, V>)> {
		let pair = self.f14.as_ref()?;
		// No rehash yet: no entry yet.
		let rk = pair.rehash.as_deref()?;
		let hash = |object: &Object<K, V>| rk.rehash(object);

		// A mirrored slow table: its DRAM header loads while the fast table
		// is probed (a hit there wastes one DRAM line).
		pair.slow.prefetch_home(key);

		let (fast, probe) = pair.fast.find(key, &hash);
		self.note_f14(probe);

		#[cfg(feature = "get_stages")]
		crate::get_stages::mark(crate::get_stages::FAST_PROBE);

		if let Some(object) = fast {
			return Some((Found::Fast, object));
		}

		let (slow, probe) = pair.slow.find(key, &hash);
		self.note_f14(probe);

		#[cfg(feature = "get_stages")]
		crate::get_stages::mark(crate::get_stages::SLOW_PROBE);

		let object = slow?;

		if count {
			bump(&self.counters.cold_hits);
		}

		Some((Found::Cold, object))
	}

	#[inline]
	fn note_f14(&self, probe: f14::Probe) {
		if probe.false_tags != 0 {
			self.counters.f14_false_tags.fetch_add(u64::from(probe.false_tags), Ordering::Relaxed);
		}

		if probe.chunks > 1 {
			self.counters.f14_extra_chunks.fetch_add(u64::from(probe.chunks - 1), Ordering::Relaxed);
		}
	}

	/// The table `key` is in (buckets: its slot's part), and its object.
	#[inline]
	fn find(&self, key: HashedKey) -> Option<(Tier, &Object<K, V>)> {
		if let Some(pair) = self.b8.as_ref() {
			let rk = pair.rehash.as_deref()?;
			let loc = pair.table.find(key, &|object: &Object<K, V>| rk.rehash(object))?;
			return Some((tier_of(loc.in_head()), pair.table.get(loc)));
		}

		if self.f14.is_some() {
			return self.f14_lookup(key, false).map(|(found, object)| (found.table(), object));
		}

		if self.bucketed {
			return self.bk.find(key).map(|loc| (tier_of(loc.in_head()), self.bk.get(loc)));
		}

		self.lookup(key, false).map(|(found, object)| (found.table(), object))
	}

	/// Whether `key` may have a row in the slow table: always, without tags.
	#[inline]
	fn maybe_slow(&self, key: HashedKey) -> bool {
		self.tags.as_ref().is_none_or(|tags| tags.contains(key))
	}

	/// The table `key` is in, and a pointer to its object, valid while the
	/// caller holds this shard exclusively and changes neither table.
	#[inline]
	fn find_ptr(&mut self, key: HashedKey) -> Option<(Tier, NonNull<Object<K, V>>)> {
		if let Some(pair) = self.b8.as_ref() {
			let rk = pair.rehash.as_deref()?;
			let loc = pair.table.find(key, &|object: &Object<K, V>| rk.rehash(object))?;
			return Some((tier_of(loc.in_head()), pair.table.item_ptr(loc)));
		}

		if let Some(pair) = self.f14.as_mut() {
			let rk = pair.rehash.as_deref()?;
			let hash = |object: &Object<K, V>| rk.rehash(object);

			if let Some(object) = pair.fast.find_mut(key, &hash) {
				return Some((Tier::Fast, NonNull::from(object)));
			}

			return pair.slow.find_mut(key, &hash).map(|object| (Tier::Slow, NonNull::from(object)));
		}

		if self.bucketed {
			let loc = self.bk.find(key)?;
			return Some((tier_of(loc.in_head()), self.bk.item_ptr(loc)));
		}

		// rf14: a row in the fixed F14 DRAM table.
		if self.rf.is_some() {
			if let Some(object) = self.rf_find_ptr(key) {
				return Some((Tier::Fast, object));
			}
		}

		// rsa: a row in the set-associative DRAM table.
		if let Some(sa) = self.sa.as_deref_mut() {
			if let Some((line, way)) = sa.find(key) {
				return Some((Tier::Fast, sa.object_ptr(line, way)));
			}
		}

		if let Some(row) = self.fast.find_mut(key, eq(key)) {
			return Some((Tier::Fast, NonNull::from(&mut row.1)));
		}

		if !self.maybe_slow(key) {
			return None;
		}

		self.slow.find_mut(key, eq(key)).map(|row| (Tier::Slow, NonNull::from(&mut row.1)))
	}

	/// Removes `key`'s row from the `tier` table (a slow row's tag with it),
	/// and shrinks that table if the removal left it sparse (see
	/// [`shrink_if_sparse`]). The warm count is the caller's to keep.
	#[inline]
	fn remove_from(&mut self, tier: Tier, key: HashedKey) -> Option<Row<K, V>> {
		self.copy_forget(key);

		if let Some(pair) = self.f14.as_mut() {
			let rk = pair.rehash.as_deref()?;
			let hash = |object: &Object<K, V>| rk.rehash(object);
			// The table shrinks itself when sparse.
			let object = match tier {
				Tier::Fast => pair.fast.remove(key, &hash),
				Tier::Slow => pair.slow.remove(key, &hash),
			};

			return object.map(|object| (key, object));
		}

		match tier {
			Tier::Fast => {
				// rf14: the fixed F14 DRAM table (no marker left).
				if self.rf.is_some() {
					return self.rf_remove(key);
				}

				// rsa: the set-associative DRAM table: the way cleared.
				if self.sa.is_some() {
					return self.sa_remove(key);
				}

				// rtp: an inline row policy's DRAM table: its bits with the row, and never shrunk.
				if self.rp.as_deref().is_some_and(|rp| rp.kind.inline()) {
					return self.rp_remove_fast(key);
				}

				let row = self.fast.find_entry(key, eq(key)).ok().map(|entry| entry.remove().0);
				shrink_timed(&mut self.fast, &mut self.hb_fast);
				row
			},
			Tier::Slow => {
				if !self.maybe_slow(key) {
					return None;
				}

				let row = self.slow.find_entry(key, eq(key)).ok().map(|entry| entry.remove().0);
				shrink_timed(&mut self.slow, &mut self.hb_slow);

				if row.is_some() {
					self.untag(key);
				}

				row
			},
		}
	}

	/// Files a row the shard does not hold: a fast value's in the fast table;
	/// a slow value's in the fast table as a warm row while the budget allows
	/// any (`share > 0`), else in the slow table with its tag.
	#[inline]
	fn place(&mut self, row: Row<K, V>, share: u64) {
		if self.f14.is_some() {
			// No warm rows: every row is filed by its value's tier.
			let _ = share;

			return match row.1.value().tier() {
				Tier::Fast => self.insert_fast(row),
				Tier::Slow => self.put_slow(row),
			};
		}

		match self.home {
			RowHome::Cxl => return self.put_slow(row),
			RowHome::Dram => {
				hb_insert(&mut self.fast, &mut self.hb_fast, row);
				return;
			},
			RowHome::Policy => return self.rp_place(row),
			RowHome::Object => {},
		}

		match row.1.value().tier() {
			Tier::Fast => {
				hb_insert(&mut self.fast, &mut self.hb_fast, row);
			},
			Tier::Slow if share > 0 => {
				hb_insert(&mut self.fast, &mut self.hb_fast, row);
				self.warm += 1;
			},
			Tier::Slow => self.put_slow(row),
		}
	}

	/// Files `row` in the slow table and tags it.
	#[inline]
	fn put_slow(&mut self, row: Row<K, V>) {
		if let Some(pair) = self.f14.as_mut() {
			let rk = pair.rehash.as_deref().expect(NO_REHASH);
			pair.slow.insert(row.0, row.1, &|object: &Object<K, V>| rk.rehash(object));
			return;
		}

		let key = row.0;

		hb_insert(&mut self.slow, &mut self.hb_slow, row);
		self.tag(key);
	}

	/// Files `row` in the fast table.
	#[inline]
	fn insert_fast(&mut self, row: Row<K, V>) {
		if let Some(pair) = self.f14.as_mut() {
			let rk = pair.rehash.as_deref().expect(NO_REHASH);
			pair.fast.insert(row.0, row.1, &|object: &Object<K, V>| rk.rehash(object));
			return;
		}

		hb_insert(&mut self.fast, &mut self.hb_fast, row);
	}

	/// Tags `key`, whose row the slow table now holds.
	fn tag(&mut self, key: HashedKey) {
		let Some(tags) = self.tags.as_mut() else { return };

		if tags.crowded() || tags.insert(key).is_err() {
			self.rebuild_tags();
		}
	}

	/// Takes `key`'s tag off: its row has left the slow table.
	fn untag(&mut self, key: HashedKey) {
		let Some(tags) = self.tags.as_mut() else { return };

		let removed = tags.remove(key);
		debug_assert!(removed, "a slow-table row without a tag");

		if tags.sparse() {
			self.rebuild_tags();
		}
	}

	/// The filter, rebuilt from the slow table at about half full.
	fn rebuild_tags(&mut self) {
		let Some(tags) = self.tags.as_mut() else { return };

		bump(&self.counters.tag_rebuilds);

		if self.slow.is_empty() {
			*tags = TagFilter::empty(self.dram.clone());
			return;
		}

		let mut buckets = (self.slow.len() * 2 / WAYS + 1).next_power_of_two();

		*tags = loop {
			let mut fresh = TagFilter::new(self.dram.clone(), buckets);

			if self.slow.iter().all(|row| fresh.insert(row.0).is_ok()) {
				break fresh;
			}

			buckets *= 2;
		};
	}

	/// Re-files `key`'s row after its value went from tier `old` to `new`
	/// while the row sat in the `table` table; whether the row changed tables.
	fn refile(&mut self, key: HashedKey, table: Tier, old: Tier, new: Tier, share: u64) -> bool {
		if let Some(pair) = self.b8.as_mut() {
			// The slot moves between the head and the tail (or to the other bucket).
			let _ = (table, new, share);
			let rk = pair.rehash.as_deref().expect(NO_REHASH);
			let hash = |object: &Object<K, V>| rk.rehash(object);
			let loc = pair.table.find(key, &hash).expect("the entry the guard names");
			return pair.table.retier(loc, old == Tier::Fast, &hash);
		}

		if self.bucketed {
			// The slot moves between the head and the tail of its bucket.
			let loc = self.bk.find(key).expect("the entry the guard names");
			let _ = (table, new, share);
			return self.bk.retier(loc, old == Tier::Fast);
		}

		if self.home != RowHome::Object {
			// The row stays in its shard's table: only its value moved.
			return false;
		}

		match (table, old, new) {
			(_, before, after) if before == after => false,
			(Tier::Fast, Tier::Fast, Tier::Slow) if share > 0 => {
				self.warm += 1;
				false
			},
			(Tier::Fast, Tier::Fast, Tier::Slow) => {
				let row = self.remove_from(Tier::Fast, key).expect("the row the guard names is in the table it was found in");
				self.put_slow(row);
				true
			},
			(Tier::Fast, Tier::Slow, Tier::Fast) => {
				self.warm -= 1;
				false
			},
			(Tier::Slow, Tier::Slow, Tier::Fast) => {
				let row = self.remove_from(Tier::Slow, key).expect("the row the guard names is in the table it was found in");
				self.insert_fast(row);
				true
			},
			_ => unreachable!("a fast value's row is never in the slow table"),
		}
	}

	/// Sets bucket `index`'s access bit (a read, under the shared lock), if
	/// the bits cover it.
	#[inline]
	fn touch(&self, index: usize) {
		if let Some(word) = self.touched.get(index / 64) {
			let bit = 1u64 << (index % 64);

			if word.load(Ordering::Relaxed) & bit == 0 {
				word.fetch_or(bit, Ordering::Relaxed);
			}
		}
	}

	/// Clears bucket `index`'s access bit; whether it was set.
	#[inline]
	fn clear_touch(&mut self, index: usize) -> bool {
		let Some(word) = self.touched.get(index / 64) else { return false };
		let bit = 1u64 << (index % 64);
		let was = word.load(Ordering::Relaxed) & bit != 0;

		if was {
			word.fetch_and(!bit, Ordering::Relaxed);
		}

		was
	}

	/// Sizes the access bits to the fast table, zeroed, if they no longer
	/// match it.
	fn fit_touched(&mut self) {
		let words = self.fast.num_buckets().div_ceil(64);

		if self.touched.len() != words {
			let mut touched = DramVec::with_capacity_in(words, self.dram.clone());
			touched.resize_with(words, || AtomicU64::new(0));
			self.touched = touched;
		}
	}

	/// Spills warm rows to the slow table while the shard holds more than
	/// `share` of them (down to 15/16 of it): a CLOCK hand over the fast
	/// table's buckets, where a warm row whose access bit is set keeps its
	/// place once. Bounded work per call; the caller holds the write lock.
	fn maintain(&mut self, share: u64) {
		if self.home != RowHome::Object {
			return;
		}

		if share != 0 && share != u64::MAX {
			self.fit_touched();
		}

		if self.warm <= share {
			return;
		}

		let target = share - share / 16;
		let buckets = self.fast.num_buckets();
		let limit = buckets.min(SWEEP_VISITS.max(4 * (self.warm - target) as usize));
		let mut visits = 0;

		while self.warm > target && visits < limit {
			let index = self.hand % buckets;
			self.hand = index + 1;
			visits += 1;

			if !matches!(self.fast.get_bucket(index), Some(row) if row.1.value().tier() == Tier::Slow) {
				continue;
			}

			if self.clear_touch(index) {
				continue;
			}

			let Ok(entry) = self.fast.get_bucket_entry(index) else { continue };
			let (row, _) = entry.remove();

			self.warm -= 1;
			self.put_slow(row);
			bump(&self.counters.spills);
		}

		self.counters.sweep_visits.fetch_add(visits as u64, Ordering::Relaxed);
		shrink_timed(&mut self.fast, &mut self.hb_fast);
	}

	/// A read found `key`'s row in the slow table: back to the fast table as
	/// a warm row with its access bit set, and a sweep if that put the shard
	/// well over its share. Under the write lock.
	fn rewarm(&mut self, key: HashedKey, share: u64) {
		let Some(row) = self.remove_from(Tier::Slow, key) else { return };

		debug_assert_eq!(row.1.value().tier(), Tier::Slow);

		hb_insert(&mut self.fast, &mut self.hb_fast, row);
		self.warm += 1;
		bump(&self.counters.rewarms);

		if share != u64::MAX {
			self.fit_touched();

			if let Some(index) = self.fast.find_bucket_index(key, eq(key)) {
				self.touch(index);
			}

			if self.warm > share + share / 8 + 16 {
				self.maintain(share);
			}
		}
	}

	/// The row's own removal, from whichever table holds it, if `pred` holds
	/// of it: the check and the removal under the caller's write lock.
	fn take_if(&mut self, key: HashedKey, pred: impl FnOnce(&Object<K, V>) -> bool) -> Option<Object<K, V>> {
		self.copy_forget(key);

		if let Some(pair) = self.b8.as_mut() {
			let rk = pair.rehash.as_deref()?;
			let hash = |object: &Object<K, V>| rk.rehash(object);
			let loc = pair.table.find(key, &hash)?;

			if !pred(pair.table.get(loc)) {
				return None;
			}

			return Some(pair.table.remove_at(loc, &hash));
		}

		if self.bucketed {
			let loc = self.bk.find(key)?;

			if !pred(self.bk.get(loc)) {
				return None;
			}

			return Some(self.bk.remove_at(loc));
		}

		let (table, object) = self.find(key)?;

		if !pred(object) {
			return None;
		}

		let warm = self.home == RowHome::Object && table == Tier::Fast && object.value().tier() == Tier::Slow;
		let row = self.remove_from(table, key)?;

		if warm {
			self.warm -= 1;
		}

		Some(row.1)
	}

	/// Moves every row to `home`'s table (a whole-shard move: one table
	/// drained into the other under the caller's write lock), the emptied
	/// table freed and the tags rebuilt. Whether anything moved.
	fn rehome(&mut self, home: RowHome) -> bool {
		debug_assert!(home != RowHome::Object && self.home != RowHome::Object);

		if self.home == home {
			return false;
		}

		match home {
			RowHome::Dram => {
				self.fast.reserve(self.slow.len(), rehash);

				for row in self.slow.drain() {
					hb_insert(&mut self.fast, &mut self.hb_fast, row);
				}

				self.slow.shrink_to(0, rehash);
			},
			RowHome::Cxl => {
				self.slow.reserve(self.fast.len(), rehash);

				for row in self.fast.drain() {
					hb_insert(&mut self.slow, &mut self.hb_slow, row);
				}

				self.fast.shrink_to(0, rehash);
			},
			RowHome::Object | RowHome::Policy => unreachable!("whole-shard moves only"),
		}

		self.home = home;
		self.rebuild_tags();
		bump(&self.counters.shard_moves);

		true
	}
}

/// Cache-line padded, as DashMap pads its shards.
#[repr(align(128))]
struct Padded<T>(T);

/// A shard and its access counter, the counter first so it shares the cache
/// line of the lock word (which every access writes anyway).
#[repr(C)]
struct Slot<K, V> {
	/// Accesses since the heat thread last read it (`SplitConfig::heat_ms`
	/// only; 0 otherwise).
	heat: AtomicU64,
	lock: RwLock<Shard<K, V>>,
	/// Where the fast and the slow table are ([`TableHint`]), for
	/// [`TieredObjectMap::prefetch_rows`]: after the shard, off the lock's
	/// line, which every access writes.
	hints: [Arc<TableHint>; 2],
	/// cpc: the address of the shard's first copy line (0: no copy cache), fixed for the map's life: the copy line
	/// is prefetched before the lock.
	copy_base: usize,
	/// ict: the shard's copies (`Shard::ict_count`), read without the lock.
	ict_count: Arc<AtomicU64>,
	/// rsa: the set-associative DRAM table's first line (0: none), fixed for the map's life: the key's line is
	/// prefetched before the lock.
	sa_base: usize,
	/// rf14: the fixed F14 DRAM table's chunk array (0: none), fixed for the map's life: the key's home chunk is
	/// prefetched before the lock.
	rf_base: usize,
}

/// The heat thread's state (`SplitConfig::heat_ms`): its scores, which shards
/// it has in DRAM, and the run's totals for `SPLITSTATS`.
#[derive(Default)]
struct HeatState {
	/// Per shard: accesses, halved at every pass.
	scores: Vec<f64>,
	/// Per shard: whether it is in DRAM (kept in step with the shards' homes).
	dram: Vec<bool>,
	/// How many shards belong in DRAM.
	target: usize,
	/// Per shard: accesses this run (a diagnostic).
	totals: Vec<u64>,
	/// Accesses to shards that were in DRAM at the time, and to all shards.
	dram_accesses: u64,
	all_accesses: u64,
	passes: u64,
}

/// The per-tier object map. See the module doc.
pub struct TieredObjectMap<K, V> {
	shards: Box<[Padded<Slot<K, V>>]>,
	shift: u32,
	/// Heat ranking (`SplitConfig::heat_ms`).
	heat: Mutex<HeatState>,
	/// `SPLIT_PREFETCH_SLOW=1` (split placement only): every lookup first
	/// prefetches where its key would be in the shard's SLOW table, before it
	/// takes the shard's lock -- so a key the fast table does not hold (a slow
	/// object, a miss) finds that line on its way. Ported from the pf2/pf3
	/// prototype (cache_pf3 3de3035: slow hits -105..-330 ns, misses -100..-200,
	/// fast hits inside the ~40 ns noise). Off for whole shards, whose rows
	/// are in one table.
	prefetch_slow: bool,
	/// pff: `SPLIT_PREFETCH_FAST=1`: every lookup first prefetches where its key would be in the shard's FAST (DRAM)
	/// table, before it takes the shard's lock, as `prefetch_slow` does for the slow table. With every row in DRAM
	/// (`SPLIT_WARM_ROWS=inf`) that is the whole index. Not for the bucket, F14 or bucket-slot tables.
	prefetch_fast: bool,
	/// `SplitConfig::ctrl_dram`'s shared state (`None` when off).
	ctrl_split: Option<Arc<CtrlSplit>>,

	/// Usable bytes of every fast table, and of every slow table.
	fast_bytes: Arc<AtomicI64>,
	slow_bytes: Arc<AtomicI64>,

	/// Rows moved between the tables (a tier-changing insert, swap or guard):
	/// a diagnostic, counted only with `stats`.
	moves: AtomicU64,

	config: SplitConfig,
	/// Warm rows allowed, all shards together ([`SplitConfig::warm_rows`] at
	/// construction, [`TieredObjectMap::set_warm_budget`] after).
	warm_budget: AtomicU64,
	/// cpc: copy lines a shard (0: no copy cache), and their log2.
	copy_lines: usize,
	copy_bits: u32,
	/// ict: the inclusive copy tier (`crate::ict`): the copy table's ways own DRAM copies of CXL items.
	ict: bool,
	/// ict: the copies' charges, all shards.
	ict_bytes: Arc<AtomicI64>,
	/// ict: CLOCK's shard cursor.
	ict_cursor: AtomicUsize,
	/// rtp: the row policy (`row_policy`; `None`: off) and its budget's rows, all shards together.
	rp_kind: Option<RowPolicyKind>,
	rp_rows: u64,
	/// rsa: lines a shard of the set-associative DRAM table (0: none).
	sa_lines: usize,
	/// rs2: candidate lines a key has in the SA table (1 or 2).
	sa_choices: usize,
	/// rf14: chunks a shard of the fixed F14 DRAM table (0: none).
	rf_chunks: usize,
}

/// What [`TieredObjectMap::audit`] found: rows per table, and the rows filed
/// wrongly -- `misplaced_in_fast`: the fast tables' slow-value rows that the
/// shards' warm counts do not account for (either way); `misplaced_in_slow`: a
/// fast value in the slow table; `untagged_slow`: a slow row the shard's tags
/// do not answer for; `tag_count_mismatch`: tags held minus slow rows (either
/// way). All four zero always: every change re-files under the shard's write
/// lock, so this holds at every instant, not only at quiescence.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MapAudit {
	pub fast_rows: u64,
	pub slow_rows: u64,
	pub misplaced_in_fast: u64,
	pub misplaced_in_slow: u64,
	/// Rows of slow values in the fast tables.
	pub warm_rows: u64,
	pub untagged_slow: u64,
	pub tag_count_mismatch: u64,
	/// Buckets: fast objects whose slot is in a tail (their heads full of fast
	/// objects), and slow objects whose slot is in a head. Not misplacements.
	pub bucket_fast_in_tail: u64,
	pub bucket_slow_in_head: u64,
}

/// The map's warm-row and tag counters (`SPLITSTATS`), summed over the shards.
/// `dram_map_bytes` is every fast table, tag filter and access-bit array (all
/// in M); `slow_map_bytes` the slow tables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SplitStats {
	// (see `SplitStats::without_times`)
	pub tags: bool,
	pub rewarm: bool,
	pub warm_budget: u64,
	/// Whole-shard placement: shards whose rows are all in DRAM, and shard
	/// moves so far.
	pub dram_shards: u64,
	pub shard_moves: u64,
	/// Heat ranking (`SplitConfig::heat_ms`; all 0 without it): passes of
	/// the heat thread; per million accesses, those that found their shard in
	/// DRAM, those the FIRST `target` shards got (the fixed placement's
	/// share), and those the `target` hottest shards of the whole run got (the
	/// best any whole-shard placement could have done); the hottest shard's
	/// accesses per thousand of the mean, and the shards' coefficient of
	/// variation per thousand.
	pub heat_passes: u64,
	pub dram_access_ppm: u64,
	pub first_n_access_ppm: u64,
	pub best_n_access_ppm: u64,
	pub heat_max_milli: u64,
	pub heat_cv_milli: u64,
	pub fast_rows: u64,
	pub warm_rows: u64,
	pub slow_rows: u64,
	/// Reads that found a warm row (a slow value, its row in DRAM).
	pub warm_hits: u64,
	/// Reads that found a cold row (in the slow table).
	pub cold_hits: u64,
	/// cpc: the copy cache: lines (all shards), their DRAM bytes, ways holding a copy now, and the counters.
	pub copy_lines: u64,
	pub copy_bytes: u64,
	pub copy_valid: u64,
	pub copy_hits: u64,
	pub copy_fills: u64,
	pub copy_evictions: u64,
	pub copy_invalidations: u64,
	pub copy_fill_skips: u64,
	/// Reads the tags answered "absent" with no slow-table read.
	pub tag_skips: u64,
	/// Reads whose tag matched but whose key the slow table did not hold.
	pub tag_false_positives: u64,
	pub spills: u64,
	pub rewarms: u64,
	pub tag_rebuilds: u64,
	pub sweep_visits: u64,
	pub tag_bytes: u64,
	pub touched_bytes: u64,
	pub dram_map_bytes: u64,
	pub slow_map_bytes: u64,
	/// `SplitConfig::ctrl_dram`: slow tables whose control bytes are in DRAM
	/// (mappings of their own), the DRAM those control pages hold (inside
	/// `dram_map_bytes`), and page bindings the kernel refused (0 expected).
	pub ctrl_dram: bool,
	pub ctrl_tables: u64,
	pub ctrl_dram_bytes: u64,
	pub ctrl_bind_failed: u64,
	/// `SplitConfig::buckets`: buckets in all, entries away from their home
	/// bucket, the farthest one (buckets), buckets with an overflow count,
	/// fast objects with a tail slot and slow objects with a head slot,
	/// resizes, heads reads read past their home one, tables whose invariant
	/// check failed (0 expected); the head and tail array bytes.
	pub buckets: bool,
	pub bk_two_choice: bool,
	/// Shards whose bucket table is DRAM-only (heads, no tails).
	pub bk_dram_only_shards: u64,
	/// Chunked tails: whether on, chunks held (64 B each), and the pools'
	/// segments (64 KiB each; their bytes are in `bk_tail_bytes`).
	pub bk_chunked: bool,
	pub bk_chunks: u64,
	pub bk_chunk_segments: u64,
	pub bk_buckets: u64,
	pub bk_spilled: u64,
	pub bk_max_steps: u64,
	pub bk_overflowed: u64,
	pub bk_fast_in_tail: u64,
	pub bk_slow_in_head: u64,
	pub bk_resizes: u64,
	/// Time resizes held a shard's write lock: in all, and the longest (ns).
	pub bk_resize_ns_total: u64,
	pub bk_resize_ns_max: u64,
	/// Inserts that found no room in either candidate (or in reach) and
	/// doubled the table, resize attempts that did so again, and shards whose
	/// table has more buckets than its loads need.
	pub bk_place_failures: u64,
	pub bk_resize_retries: u64,
	pub bk_oversized_shards: u64,
	/// What made the shards' tables grow, summed (see
	/// [`buckets::BucketTable`]'s `grow_*`), shrinks, and the largest and
	/// smallest peak fast count and largest peak slow count of a shard.
	/// `SPLIT_BUCKET_SHARD_DUMP=1` prints a `BKSHARD` line per shard.
	pub bk_grow_first: u64,
	pub bk_grow_head: u64,
	pub bk_grow_tail: u64,
	pub bk_grow_dram: u64,
	pub bk_grow_other: u64,
	pub bk_shrinks: u64,
	pub bk_fast_peak_max: u64,
	pub bk_fast_peak_min: u64,
	pub bk_slow_peak_max: u64,
	/// `SplitConfig::f14`: on; each table's chunks (128 B each), the shards'
	/// peak entries summed, growths, shrinks and resize time (in all, the
	/// longest: ns); false tag matches and chunks read past a home one.
	pub f14: bool,
	pub f14_fast_chunks: u64,
	pub f14_slow_chunks: u64,
	pub f14_fast_peak_rows: u64,
	pub f14_slow_peak_rows: u64,
	pub f14_fast_grows: u64,
	pub f14_fast_shrinks: u64,
	pub f14_slow_grows: u64,
	pub f14_slow_shrinks: u64,
	pub f14_fast_resize_ns_total: u64,
	pub f14_fast_resize_ns_max: u64,
	pub f14_slow_resize_ns_total: u64,
	pub f14_slow_resize_ns_max: u64,
	pub f14_false_tags: u64,
	pub f14_extra_chunks: u64,
	/// `f14_dram_tags`: on, and the header copies' bytes (DRAM, in `dram_map_bytes`).
	pub f14_dram_tags: bool,
	pub f14_tag_copy_bytes: u64,
	/// `SplitConfig::bucket_slots`: its head slots (0: off); buckets, tail
	/// chunks held and pool segments, head and tail bytes; growths, shrinks,
	/// inserts that found both candidates full, resize time (in all, the
	/// longest: ns); peak fast and slow entries summed over shards; false tag
	/// matches (heads, tails), tails read, fast entries found in a tail; fast
	/// entries in tails and slow ones in heads at the end.
	pub b8_slots: u64,
	pub b8_buckets: u64,
	pub b8_chunks: u64,
	pub b8_chunk_segments: u64,
	pub b8_head_bytes: u64,
	pub b8_tail_bytes: u64,
	pub b8_grows: u64,
	pub b8_shrinks: u64,
	pub b8_place_failures: u64,
	pub b8_resize_ns_total: u64,
	pub b8_resize_ns_max: u64,
	pub b8_fast_peak: u64,
	pub b8_slow_peak: u64,
	pub b8_false_head: u64,
	pub b8_false_tail: u64,
	pub b8_tail_reads: u64,
	pub b8_fast_tail_hits: u64,
	pub b8_fast_in_tail: u64,
	pub b8_slow_in_head: u64,
	pub b8_check_failed: u64,
	/// The hashbrown tables (fast, slow): in-place rehashes (tombstones),
	/// growths and shrinks, with their write-lock time in all and the longest
	/// (ns).
	pub hb_fast_in_place: u64,
	pub hb_fast_in_place_ns: u64,
	pub hb_fast_in_place_max: u64,
	pub hb_fast_grows: u64,
	pub hb_fast_grow_ns: u64,
	pub hb_fast_grow_max: u64,
	pub hb_fast_shrinks: u64,
	pub hb_fast_shrink_ns: u64,
	pub hb_fast_shrink_max: u64,
	pub hb_slow_in_place: u64,
	pub hb_slow_in_place_ns: u64,
	pub hb_slow_in_place_max: u64,
	pub hb_slow_grows: u64,
	pub hb_slow_grow_ns: u64,
	pub hb_slow_grow_max: u64,
	pub hb_slow_shrinks: u64,
	pub hb_slow_shrink_ns: u64,
	pub hb_slow_shrink_max: u64,
	pub bk_extra_heads: u64,
	pub bk_check_failed: u64,
	pub bk_head_bytes: u64,
	pub bk_tail_bytes: u64,
	/// rtp: the row policy (`row_policy`): 0 off, 1 lru, 2 lfu, 3 s3fifo, 4 stack; the shards' DRAM-row caps
	/// summed; DRAM rows now; the moves and their counters (see `ShardCounters`); the policy's own DRAM (sketch,
	/// queues, main bits, ghost; the access bits are `touched_bytes`); ghost entries now.
	pub row_policy: u64,
	pub row_cap: u64,
	pub dram_rows: u64,
	pub row_promotions: u64,
	pub row_demotions: u64,
	pub admit_declines: u64,
	pub promote_skips: u64,
	pub promote_raced: u64,
	pub ghost_hits: u64,
	pub row_rebuilds: u64,
	pub row_rebuild_ns: u64,
	pub stale_skips: u64,
	pub s3_compactions: u64,
	pub lfu_halvings: u64,
	pub rp_fallbacks: u64,
	pub row_policy_bytes: u64,
	pub ghost_len: u64,
	/// rsa: the set-associative DRAM table: lines, ways and DRAM bytes (all shards); ways holding a row and those
	/// the stack wants; conflicts, lazy demotions, lazy rows wanted again; the distinct conflicted keys (HyperLogLog).
	pub sa_lines: u64,
	pub sa_ways: u64,
	pub sa_bytes: u64,
	pub ways_used: u64,
	pub ways_wanted: u64,
	pub conflicts: u64,
	pub lazy_demotions: u64,
	pub rewanted: u64,
	pub conflict_keys: u64,
	/// rs2: candidate lines a key has (1 or 2); rows put in their second line; lookups that read the second line,
	/// and those that found their row there.
	pub sa_choices: u64,
	pub sa_second_placed: u64,
	pub sa_line2_probes: u64,
	pub sa_second_hits: u64,
	/// rf14: the fixed F14 DRAM tables: chunks, capacity (rows), rows held and DRAM bytes (all shards); promotions
	/// refused and new keys filed on CXL for a full shard; lookups that probed more than one chunk, the longest
	/// probe, and false tag matches.
	pub rf_chunks: u64,
	pub rf_capacity: u64,
	pub rf_rows: u64,
	pub rf_bytes: u64,
	pub rf_shard_full: u64,
	pub rf_full_new: u64,
	pub rf_multi_probe: u64,
	pub rf_probe_max: u64,
	pub rf_false_tags: u64,
}

impl SplitStats {
	/// These stats with every timing zeroed (resize and rehash lock times):
	/// what two runs of one workload agree on.
	pub fn without_times(mut self) -> Self {
		for ns in [
			&mut self.bk_resize_ns_total, &mut self.bk_resize_ns_max,
			&mut self.f14_fast_resize_ns_total, &mut self.f14_fast_resize_ns_max, &mut self.f14_slow_resize_ns_total, &mut self.f14_slow_resize_ns_max,
			&mut self.b8_resize_ns_total, &mut self.b8_resize_ns_max,
			&mut self.hb_fast_in_place_ns, &mut self.hb_fast_in_place_max, &mut self.hb_fast_grow_ns, &mut self.hb_fast_grow_max, &mut self.hb_fast_shrink_ns, &mut self.hb_fast_shrink_max,
			&mut self.hb_slow_in_place_ns, &mut self.hb_slow_in_place_max, &mut self.hb_slow_grow_ns, &mut self.hb_slow_grow_max, &mut self.hb_slow_shrink_ns, &mut self.hb_slow_shrink_max,
			&mut self.row_rebuild_ns,
		] {
			*ns = 0;
		}

		self
	}
}

/// DashMap's default shard count: four per CPU, rounded up to a power of two
/// (at least 2, so `shift` stays under 64).
fn default_shard_amount() -> usize {
	static AMOUNT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

	*AMOUNT.get_or_init(|| (std::thread::available_parallelism().map_or(1, usize::from) * 4).next_power_of_two().max(2))
}

/// ict: the inclusive copy tier's mode from the environment: with the mode on, the copy table's ways own DRAM copies,
/// with the arrays its eviction rule reads (CLOCK's bits, the sampled stamps).
fn ict_env() -> Option<(bool, bool)> {
	crate::ict::config().map(|cfg| (cfg.evict == crate::ict::Evict::Clock, cfg.evict == crate::ict::Evict::Sampled))
}

impl<K, V> Default for TieredObjectMap<K, V> {
	fn default() -> Self {
		Self::new()
	}
}

impl<K, V> TieredObjectMap<K, V> {
	pub fn new() -> Self {
		Self::with_shard_amount(default_shard_amount())
	}

	/// `amount` shards: a power of two, at least 2. The placement rules from
	/// the environment ([`SplitConfig::from_env`]).
	pub fn with_shard_amount(amount: usize) -> Self {
		// rtp: the row policy from the environment (`SPLIT_ROW_POLICY`) is the env-built map's only.
		// ict: and the inclusive copy tier's mode from the environment (`PAPER_ICT`), as `with_config` reads it.
		Self::with_parts_ict(amount, SplitConfig::from_env(), copy_cache_env_bytes(), row_policy::row_policy_env(), true, row_sa::sa_lines_env(amount), row_f14::rf_chunks_env(amount), ict_env())
	}

	/// `amount` shards (a power of two, at least 2) under `config`.
	pub fn with_config(amount: usize, config: SplitConfig) -> Self {
		Self::with_parts_ict(amount, config, copy_cache_env_bytes(), None, false, None, None, ict_env())
	}

	/// cpc: [`Self::with_config`] with a DRAM copy cache of `copy_bytes` in all (0: none; refused unless
	/// `config.all_cxl` on hashbrown tables).
	pub fn with_config_copy(amount: usize, config: SplitConfig, copy_bytes: u64) -> Self {
		Self::with_parts(amount, config, copy_bytes, None, false, None, None)
	}

	/// ict: [`Self::with_config_copy`] in the inclusive copy tier's mode, with both eviction arrays (any rule runs):
	/// the tests' map.
	#[cfg(test)]
	pub(crate) fn with_config_ict(amount: usize, config: SplitConfig, copy_bytes: u64) -> Self {
		Self::with_parts_ict(amount, config, copy_bytes, None, false, None, None, Some((true, true)))
	}

	/// rtp: [`Self::with_parts_ict`] without the inclusive copy tier (the row policy's, SA and F14 tables' own callers).
	fn with_parts(amount: usize, config: SplitConfig, copy_bytes: u64, rp_asked: Option<(RowPolicyKind, u64)>, env: bool, sa_asked: Option<usize>, rf_asked: Option<usize>) -> Self {
		Self::with_parts_ict(amount, config, copy_bytes, rp_asked, env, sa_asked, rf_asked, None)
	}

	/// The constructor (merge of rtp's `with_parts` and ict's `with_config_mode`). `rp_asked`: a row policy and its
	/// budget's rows (`row_policy`, refused unless the config allows one); `env`: asked by the environment;
	/// `sa_asked`: the SA table's lines; `rf_asked`: the fixed F14 table's chunks; `ict`: the inclusive copy tier's
	/// mode (`Some`: owned copies, with CLOCK's bits and the sampled stamps as asked) or the copy cache's (`None`).
	fn with_parts_ict(amount: usize, config: SplitConfig, copy_bytes: u64, rp_asked: Option<(RowPolicyKind, u64)>, env: bool, sa_asked: Option<usize>, rf_asked: Option<usize>, ict: Option<(bool, bool)>) -> Self {
		assert!(amount >= 2 && amount.is_power_of_two(), "shard amount must be a power of two >= 2");
		let copy_lines = copy_lines_for::<K, V>(&config, amount, copy_bytes);
		let rp = row_policy::row_policy_for(&config, copy_lines, amount, rp_asked, env);
		// rsa: the SA table asked (lines a shard): stack only, refused (no policy at all) otherwise.
		let (rp, sa_lines) = row_sa::sa_for::<K, V>(rp, sa_asked, amount);
		// rf14: the fixed F14 DRAM table asked (chunks a shard): stack only, refused (no policy at all) otherwise.
		let (rp, rf_chunks) = row_f14::rf_for::<K, V>(rp, rf_asked, amount);
		// rs2: the SA table's candidate lines a key (`SPLIT_SA_CHOICES`).
		let sa_choices = row_sa::choices_for(sa_lines);

		assert!(
			ict.is_none() || (rp.is_none() && sa_lines == 0 && rf_chunks == 0),
			"ICT: the inclusive copy tier and a row policy (SPLIT_ROW_POLICY, the SA or F14 table) both use the DRAM copy table; set one",
		);
		assert!(
			ict.is_none() || copy_lines != 0,
			"ICT: the inclusive copy tier needs its DRAM copy table: SPLIT_ALL_CXL=1 and SPLIT_COPY_CACHE_MB on hashbrown tables (see COPYCACHE refused)",
		);

		let ict_bytes = Arc::new(AtomicI64::new(0));

		let fast_bytes = Arc::new(AtomicI64::new(0));
		let slow_bytes = Arc::new(AtomicI64::new(0));
		let ctrl = config.ctrl_dram.then(|| Arc::new(CtrlSplit::new(fast_bytes.clone())));

		let shards = (0..amount)
			.map(|index| {
				let home = config.home(index, amount);
				let hints = [Arc::new(TableHint::default()), Arc::new(TableHint::default())];
				let dram_only = config.buckets && config.bucket_dram_pct.is_some_and(|pct| index < dram_shard_count(pct, amount));
				let ict_count = Arc::new(AtomicU64::new(0));
				let mut shard = Shard::new(&fast_bytes, &slow_bytes, config, home, &hints, &ctrl, dram_only, copy_lines, index as u64, ict, &ict_bytes, &ict_count);

				if let Some((kind, _, cap)) = rp {
					shard.rp_install(kind, cap);
				}

				if sa_lines != 0 {
					shard.sa_install(sa_lines, sa_choices);
				}

				if rf_chunks != 0 {
					shard.rf_install(rf_chunks);
				}

				let copy_base = if copy_lines == 0 { 0 } else { shard.copy.as_ptr() as usize };
				let sa_base = shard.sa.as_deref().map_or(0, row_sa::SaTable::base);
				let rf_base = shard.rf.as_deref().map_or(0, row_f14::F14Rows::base);

				Padded(Slot { heat: AtomicU64::new(0), lock: RwLock::new(shard), hints, copy_base, ict_count, sa_base, rf_base })
			})
			.collect::<Vec<_>>()
			.into_boxed_slice();

		let heat = match config.heat_ms {
			Some(_) => HeatState {
				scores: vec![0.0; amount],
				dram: (0..amount).map(|index| config.home(index, amount) == RowHome::Dram).collect(),
				target: dram_shard_count(config.index_dram_pct.unwrap_or(0), amount),
				totals: vec![0; amount],
				..HeatState::default()
			},
			None => HeatState::default(),
		};

		let map = TieredObjectMap {
			shards,
			shift: 64 - amount.trailing_zeros(),
			heat: Mutex::new(heat),
			prefetch_slow: prefetch_slow_env() && (!config.whole_shards() || config.all_cxl) && !config.buckets && !config.f14 && config.bucket_slots.is_none(),
			prefetch_fast: prefetch_fast_env() && !config.buckets && !config.f14 && config.bucket_slots.is_none(),
			ctrl_split: ctrl,
			fast_bytes,
			slow_bytes,
			moves: AtomicU64::new(0),
			config,
			warm_budget: AtomicU64::new(config.warm_rows),
			copy_lines,
			copy_bits: copy_lines.max(1).trailing_zeros(),
			ict: ict.is_some() && copy_lines != 0,
			ict_bytes,
			ict_cursor: AtomicUsize::new(0),
			rp_kind: rp.map(|(kind, _, _)| kind),
			sa_lines,
			sa_choices,
			rf_chunks,
			rp_rows: rp.map_or(0, |(_, rows, _)| rows),
		};

		#[cfg(test)]
		if (config.f14 || config.bucket_slots.is_some() || rf_chunks != 0) && core::any::type_name::<K>() == "u64" {
			map.set_rehash(Arc::new(KeyIsHash));
		}

		if let Some((kind, rows, cap)) = rp {
			row_policy::announce(&map, kind, rows, cap);

			if sa_lines != 0 {
				row_sa::announce_sa(&map, rows, sa_lines);
			}

			if rf_chunks != 0 {
				row_f14::announce_f14(&map, rows, rf_chunks);
			}
		}

		map
	}

	pub fn config(&self) -> SplitConfig {
		self.config
	}

	/// `SplitConfig::f14`: how to hash an object's key, as the cache hashes
	/// keys (the F14 tables store no hash). Set before the first insert; a
	/// map without F14 tables ignores it.
	pub fn set_rehash(&self, rehash: Rehash<K, V>) {
		for slot in self.shards.iter() {
			let mut shard = slot.0.lock.write();

			if let Some(pair) = shard.f14.as_mut() {
				pair.rehash = Some(rehash.clone());
			}

			if let Some(pair) = shard.b8.as_mut() {
				pair.rehash = Some(rehash.clone());
			}

			// rf14: the fixed F14 DRAM rows confirm their tag matches with it too.
			if let Some(rf) = shard.rf.as_deref_mut() {
				rf.rehash = Some(rehash.clone());
			}
		}
	}

	/// The warm-row budget: rows of slow values the fast tables may keep, all
	/// shards together (`u64::MAX`: no limit).
	pub fn warm_budget(&self) -> u64 {
		self.warm_budget.load(Ordering::Relaxed)
	}

	/// Sets the warm-row budget. Each shard spills down to its share at its
	/// next write, and (under `SplitConfig::rewarm`) takes rows back on cold
	/// reads while it is under it: a run-time dial, `0` to `u64::MAX`.
	pub fn set_warm_budget(&self, rows: u64) {
		self.warm_budget.store(rows, Ordering::Relaxed);
	}

	/// Shards that keep every row in DRAM (whole-shard placement; 0 for the
	/// split map).
	pub fn dram_shards(&self) -> usize {
		self.shards.iter().filter(|shard| shard.0.lock.read().home == RowHome::Dram).count()
	}

	/// Whole-shard placement: the first `n` shards keep their rows in DRAM,
	/// the rest on CXL, each shard that changes moved as a unit under its
	/// write lock. Shards moved; 0, and nothing done, for the split map.
	pub fn set_dram_shards(&self, n: usize) -> usize {
		if !self.config.whole_shards() {
			return 0;
		}

		// The heat thread's view moves with the shards (its lock first, as in
		// `rank_by_heat`), and its target becomes `n`.
		let mut heat = self.heat.lock();
		let mut moved = 0;

		for (index, shard) in self.shards.iter().enumerate() {
			let home = if index < n { RowHome::Dram } else { RowHome::Cxl };
			let mut shard = shard.0.lock.write();

			if shard.rehome(home) {
				moved += 1;
			}
		}

		if self.config.heat_ms.is_some() {
			heat.target = n.min(self.shards.len());
			heat.dram.iter_mut().enumerate().for_each(|(index, dram)| *dram = index < n);
		}

		moved
	}

	/// Bucket tables (`SplitConfig::buckets`): the first `n` shards keep
	/// DRAM-only tables (heads only: an untiered index), the rest tiered ones
	/// (heads and CXL tails); each shard that changes is rebuilt under its
	/// write lock. Shards changed; 0 without buckets.
	pub fn set_bucket_dram_shards(&self, n: usize) -> usize {
		if !self.config.buckets {
			return 0;
		}

		self.shards.iter().enumerate().filter(|(index, shard)| shard.0.lock.write().bk.set_dram_only(*index < n)).count()
	}

	/// Shards whose bucket table is DRAM-only.
	pub fn bucket_dram_shards(&self) -> usize {
		self.shards.iter().filter(|shard| shard.0.lock.read().bk.dram_only()).count()
	}

	/// One pass of the heat thread (`SplitConfig::heat_ms`; nothing
	/// otherwise): reads and zeroes every shard's access counter, halves each
	/// score and adds the accesses, then swaps the hottest CXL shard with the
	/// coldest DRAM shard while the first's score beats the second's by
	/// [`HEAT_MARGIN`] (the CXL-bound shard first, so DRAM never holds more
	/// than its target). Shards moved.
	///
	/// Blocks on each moving shard's write lock: the thread holds no other
	/// shard lock, and nobody holding a shard lock waits for the heat lock.
	pub fn rank_by_heat(&self) -> usize {
		if self.config.heat_ms.is_none() {
			return 0;
		}

		let mut heat = self.heat.lock();
		let heat = &mut *heat;
		heat.passes += 1;

		for (index, slot) in self.shards.iter().enumerate() {
			let accesses = slot.0.heat.swap(0, Ordering::Relaxed);

			heat.totals[index] += accesses;
			heat.all_accesses += accesses;

			if heat.dram[index] {
				heat.dram_accesses += accesses;
			}

			heat.scores[index] = heat.scores[index] * 0.5 + accesses as f64;
		}

		let scores = &heat.scores;
		let mut order: Vec<usize> = (0..self.shards.len()).collect();
		order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));

		// Hottest first among the CXL shards; coldest first among the DRAM ones.
		let mut incoming = order.iter().copied().filter(|index| !heat.dram[*index]).collect::<Vec<_>>().into_iter();
		let mut outgoing = order.iter().rev().copied().filter(|index| heat.dram[*index]).collect::<Vec<_>>().into_iter();
		let mut moved = 0;
		let mut in_dram = heat.dram.iter().filter(|dram| **dram).count();

		let mut rehome = |index: usize, home: RowHome, dram: &mut Vec<bool>| {
			if self.shards[index].0.lock.write().rehome(home) {
				moved += 1;
			}

			dram[index] = home == RowHome::Dram;
		};

		// Under the target (only after `set_dram_shards` raised it): fill.
		while in_dram < heat.target {
			let Some(hot) = incoming.next() else { break };
			rehome(hot, RowHome::Dram, &mut heat.dram);
			in_dram += 1;
		}

		// Over it: empty, coldest first.
		while in_dram > heat.target {
			let Some(cold) = outgoing.next() else { break };
			rehome(cold, RowHome::Cxl, &mut heat.dram);
			in_dram -= 1;
		}

		// At it: trade while the hottest CXL shard clearly beats the coldest DRAM one.
		while let (Some(hot), Some(cold)) = (incoming.next(), outgoing.next()) {
			if heat.scores[hot] < HEAT_FLOOR || heat.scores[hot] <= heat.scores[cold] * HEAT_MARGIN {
				break;
			}

			rehome(cold, RowHome::Cxl, &mut heat.dram);
			rehome(hot, RowHome::Dram, &mut heat.dram);
		}

		moved
	}

	/// Starts the map's heat thread (`SplitConfig::heat_ms`; nothing
	/// otherwise): a pass of [`TieredObjectMap::rank_by_heat`] every `ms`,
	/// on a thread of its own named `index-heat`, until the map is dropped.
	pub fn start_heat_thread(map: &Arc<Self>)
	where
		Self: Send + Sync + 'static,
	{
		let Some(ms) = map.config.heat_ms else { return };
		let weak: Weak<Self> = Arc::downgrade(map);

		std::thread::Builder::new()
			.name("index-heat".into())
			.spawn(move || {
				loop {
					std::thread::sleep(Duration::from_millis(u64::from(ms)));

					match weak.upgrade() {
						Some(map) => {
							map.rank_by_heat();
						},
						None => return,
					}
				}
			})
			.expect("spawn the index-heat thread");
	}

	/// SCRATCH (bp-promoload, sl): the sampled-LRU victim (`crate::sampled`). Reads up to `n` rows of `tier`'s
	/// values, consecutively from a random bucket of a random shard's table for that tier (the fast table for
	/// `Fast`, stepping over warm rows; the slow table for `Slow`), under the shard's read lock, and answers
	/// the one whose access stamp is oldest: `(key, age, rows read)`. Up to four shards are tried when one has
	/// none (the rows read count them all). `None` when none of them had one, or the layout is not the split
	/// map's two hashbrown tables (buckets, F14, whole shards and all-CXL keep their rows elsewhere).
	pub fn sample_oldest(&self, tier: Tier, n: usize, rand: u64, now: u32) -> Option<(HashedKey, u32, usize)> {
		let c = &self.config;

		if c.whole_shards() || c.buckets || c.all_cxl || c.bucket_slots.is_some() {
			static SAID: std::sync::OnceLock<()> = std::sync::OnceLock::new();

			SAID.get_or_init(|| eprintln!("SAMPLED WARNING: sample_oldest needs the split map's hashbrown tables"));
			return None;
		}

		let mut read = 0usize;
		// q3i: with warm rows a slow object's row may sit in the fast table (every one of them under
		// SPLIT_WARM_ROWS=inf, the slow table then empty).
		let warm = self.warm_budget() > 0;

		for attempt in 0..4u32 {
			let r = rand.rotate_left(attempt * 16) ^ u64::from(attempt).wrapping_mul(0x9E37_79B9_7F4A_7C15);
			let shard = self.shards[(r as usize) & (self.shards.len() - 1)].0.lock.read();
			let (best, got) = if let Some(pair) = shard.f14.as_ref() {
				Self::sample_f14(pair, tier, n, r >> 32, now)
			} else {
				match tier {
					Tier::Fast => Self::sample_table(&shard.fast, tier, n, r >> 32, now),
					// q3i: both tables' rows of slow values, each from its own start, the older kept.
					Tier::Slow if warm => {
						let (a, got_a) = Self::sample_table(&shard.slow, tier, n, r >> 32, now);
						let (b, got_b) =
							Self::sample_table(&shard.fast, tier, n, r.wrapping_mul(0xD6E8_FEB8_6659_FD93) >> 32, now);
						let best = match (a, b) {
							(Some(x), Some(y)) => Some(if y.1 > x.1 { y } else { x }),
							(x, y) => x.or(y),
						};

						(best, got_a + got_b)
					},
					Tier::Slow => Self::sample_table(&shard.slow, tier, n, r >> 32, now),
				}
			};

			read += got;

			if let Some((key, age)) = best {
				return Some((key, age, read));
			}
		}

		None
	}

	/// SCRATCH (bp-promoload, dn): `sample_oldest` keeping the row with the LOWEST `score(len, age)` instead (density
	/// demotion, `crate::dens`), each row read handed to `seen(len, age)` first (its census): `(key, age, rows read,
	/// whether it is also the oldest read)`. The split map's hashbrown tables only, and not under F14 (`None` there).
	pub fn sample_min_by(
		&self,
		tier: Tier,
		n: usize,
		rand: u64,
		now: u32,
		mut seen: impl FnMut(u32, u32, u32),
		score: impl Fn(u32, u32, u32) -> f32,
	) -> Option<(HashedKey, u32, usize, bool, f32)> {
		let c = &self.config;

		if c.whole_shards() || c.buckets || c.all_cxl || c.bucket_slots.is_some() {
			return None;
		}

		let mut read = 0usize;

		for attempt in 0..4u32 {
			let r = rand.rotate_left(attempt * 16) ^ u64::from(attempt).wrapping_mul(0x9E37_79B9_7F4A_7C15);
			let shard = self.shards[(r as usize) & (self.shards.len() - 1)].0.lock.read();

			if shard.f14.is_some() {
				return None;
			}

			// The two tables' allocators differ (DRAM, CXL): one call each.
			let (best, got) = match tier {
				Tier::Fast => Self::sample_table_by(&shard.fast, tier, n, r >> 32, now, &mut seen, &score),
				Tier::Slow => Self::sample_table_by(&shard.slow, tier, n, r >> 32, now, &mut seen, &score),
			};

			read += got;

			if let Some((key, age, oldest, sc)) = best {
				return Some((key, age, read, oldest, sc));
			}
		}

		None
	}

	/// SCRATCH (bp-promoload, dn): `sample_min_by`'s read of one table, as `sample_table`'s rows.
	fn sample_table_by<A: Allocator>(
		table: &HashTable<Row<K, V>, A>,
		tier: Tier,
		n: usize,
		start: u64,
		now: u32,
		seen: &mut impl FnMut(u32, u32, u32),
		score: &impl Fn(u32, u32, u32) -> f32,
	) -> (Option<(HashedKey, u32, bool, f32)>, usize) {
		if table.is_empty() {
			return (None, 0);
		}

		let buckets = table.num_buckets();
		let start = (start as usize) % buckets;
		let visits = buckets.min(n.saturating_mul(16).max(64));
		let mut best: Option<(HashedKey, u32, f32)> = None;
		let mut oldest = 0u32;
		let mut got = 0usize;

		for v in 0..visits {
			if got >= n {
				break;
			}

			let Some(row) = table.get_bucket((start + v) % buckets) else { continue };
			let value = row.1.value();

			// A warm row: a slow value's row kept in the fast table.
			if value.tier() != tier {
				continue;
			}

			got += 1;

			let age = crate::sampled::rank(now, value.stamp());
			let len = u32::try_from(value.len()).unwrap_or(u32::MAX);

			let stamp = value.stamp();

			seen(len, age, stamp);

			let sc = score(len, age, stamp);

			if best.is_none_or(|(_, _, b)| sc < b) {
				best = Some((row.0, age, sc));
			}

			oldest = oldest.max(age);
		}

		(best.map(|(key, age, sc)| (key, age, age >= oldest, sc)), got)
	}

	/// SCRATCH (bp-promoload, st): static placement's victim (`PAPER_SAMPLED_STATIC=1`): up to `n` rows from EACH
	/// of a random shard's two tables, whatever their value's tier (the fast table's warm rows included, so a slow
	/// object whose row is warm can still go), and the oldest of them all: `(key, age, its value's tier, rows
	/// read)`. Up to four shards are tried when one has none. `None` as `sample_oldest`.
	pub fn sample_oldest_any(&self, n: usize, rand: u64, now: u32) -> Option<(HashedKey, u32, Tier, usize)> {
		let c = &self.config;

		// icx: all-CXL and whole-shard maps keep every row of a shard in ONE of its two hashbrown tables; both are
		// read below, so they are sampled as the split map is.
		if c.buckets || c.bucket_slots.is_some() {
			static SAID: std::sync::OnceLock<()> = std::sync::OnceLock::new();

			SAID.get_or_init(|| eprintln!("SAMPLED WARNING: sample_oldest_any needs the split map's hashbrown tables"));
			return None;
		}

		let mut read = 0usize;

		for attempt in 0..4u32 {
			let r = rand.rotate_left(attempt * 16) ^ u64::from(attempt).wrapping_mul(0x9E37_79B9_7F4A_7C15);
			let shard = self.shards[(r as usize) & (self.shards.len() - 1)].0.lock.read();

			if shard.f14.is_some() {
				static SAID: std::sync::OnceLock<()> = std::sync::OnceLock::new();

				SAID.get_or_init(|| eprintln!("SAMPLED WARNING: sample_oldest_any does not read F14 tables"));
				return None;
			}

			let (fast, got_fast) = Self::sample_table_any(&shard.fast, n, r >> 32, now);
			let (slow, got_slow) = Self::sample_table_any(&shard.slow, n, r.wrapping_mul(0xD6E8_FEB8_6659_FD93) >> 32, now);

			read += got_fast + got_slow;

			let best = match (fast, slow) {
				(Some(f), Some(s)) => Some(if s.1 > f.1 { s } else { f }),
				(f, s) => f.or(s),
			};

			if let Some((key, age, tier)) = best {
				return Some((key, age, tier, read));
			}
		}

		None
	}

	/// SCRATCH (bp-promoload, st): `sample_table` without the tier filter: up to `n` rows from bucket
	/// `start % buckets` on (16 visits a row at most, 64 at least), and the oldest of them with its value's tier.
	fn sample_table_any<A: Allocator>(
		table: &HashTable<Row<K, V>, A>,
		n: usize,
		start: u64,
		now: u32,
	) -> (Option<(HashedKey, u32, Tier)>, usize) {
		if table.is_empty() {
			return (None, 0);
		}

		let buckets = table.num_buckets();
		let start = (start as usize) % buckets;
		let visits = buckets.min(n.saturating_mul(16).max(64));
		let mut best: Option<(HashedKey, u32, Tier)> = None;
		// v5: one in a few eviction samples' DRAM rows join density's census (`crate::dens::census_now`).
		let census = crate::dens::census_now();
		let mut got = 0usize;

		for v in 0..visits {
			if got >= n {
				break;
			}

			let Some(row) = table.get_bucket((start + v) % buckets) else { continue };
			let value = row.1.value();

			got += 1;

			let age = crate::sampled::rank(now, value.stamp());

			if census && value.tier() == Tier::Fast {
				crate::dens::note_resident(u32::try_from(value.len()).unwrap_or(u32::MAX), age, value.stamp());
			}

			if best.is_none_or(|(_, b, _)| age > b) {
				best = Some((row.0, age, value.tier()));
			}
		}

		(best, got)
	}

	/// SCRATCH (bp-promoload, sl): `sample_oldest`'s read of one table: up to `n` rows of `tier`'s values from
	/// bucket `start % buckets` on (16 visits a row at most, 64 at least), and the oldest of them.
	fn sample_table<A: Allocator>(
		table: &HashTable<Row<K, V>, A>,
		tier: Tier,
		n: usize,
		start: u64,
		now: u32,
	) -> (Option<(HashedKey, u32)>, usize) {
		if table.is_empty() {
			return (None, 0);
		}

		let buckets = table.num_buckets();
		let start = (start as usize) % buckets;
		let visits = buckets.min(n.saturating_mul(16).max(64));
		let mut best: Option<(HashedKey, u32)> = None;
		let mut got = 0usize;

		for v in 0..visits {
			if got >= n {
				break;
			}

			let Some(row) = table.get_bucket((start + v) % buckets) else { continue };
			let value = row.1.value();

			// A warm row: a slow value's row kept in the fast table.
			if value.tier() != tier {
				continue;
			}

			got += 1;

			let age = crate::sampled::rank(now, value.stamp());

			if best.is_none_or(|(_, b)| age > b) {
				best = Some((row.0, age));
			}
		}

		(best, got)
	}

	/// SCRATCH (bp-promoload, po): `sample_oldest`'s rows, each handed to `f` as `(key, stamp)` instead of only
	/// the oldest kept -- the same rows for the same `rand`. Answers the rows read: 0 when none was found in four
	/// shards, or the layout is not the split map's two hashbrown tables.
	pub fn sample_each(&self, tier: Tier, n: usize, rand: u64, mut f: impl FnMut(HashedKey, u32)) -> usize {
		let c = &self.config;

		if c.whole_shards() || c.buckets || c.all_cxl || c.bucket_slots.is_some() {
			static SAID: std::sync::OnceLock<()> = std::sync::OnceLock::new();

			SAID.get_or_init(|| eprintln!("SAMPLED WARNING: sample_each needs the split map's hashbrown tables"));
			return 0;
		}

		for attempt in 0..4u32 {
			let r = rand.rotate_left(attempt * 16) ^ u64::from(attempt).wrapping_mul(0x9E37_79B9_7F4A_7C15);
			let shard = self.shards[(r as usize) & (self.shards.len() - 1)].0.lock.read();
			let got = if let Some(pair) = shard.f14.as_ref() {
				Self::sample_f14_rows(pair, tier, n, r >> 32, &mut f)
			} else {
				match tier {
					Tier::Fast => Self::sample_rows(&shard.fast, tier, n, r >> 32, &mut f),
					Tier::Slow => Self::sample_rows(&shard.slow, tier, n, r >> 32, &mut f),
				}
			};

			if got > 0 {
				return got;
			}
		}

		0
	}

	/// SCRATCH (bp-promoload, po): `sample_each`'s read of one table, as `sample_table`'s.
	fn sample_rows<A: Allocator>(
		table: &HashTable<Row<K, V>, A>,
		tier: Tier,
		n: usize,
		start: u64,
		f: &mut impl FnMut(HashedKey, u32),
	) -> usize {
		if table.is_empty() {
			return 0;
		}

		let buckets = table.num_buckets();
		let start = (start as usize) % buckets;
		let visits = buckets.min(n.saturating_mul(16).max(64));
		let mut got = 0usize;

		for v in 0..visits {
			if got >= n {
				break;
			}

			let Some(row) = table.get_bucket((start + v) % buckets) else { continue };
			let value = row.1.value();

			if value.tier() != tier {
				continue;
			}

			got += 1;
			f(row.0, value.stamp());
		}

		got
	}

	/// SCRATCH (bp-promoload, fx): `sample_table` for a shard's F14 tables: up to `n` entries of `tier`'s table
	/// from chunk `start % chunks` on (at most `max(n, 4)` chunks; occupancy from the DRAM header copy when
	/// mirrored), the best-ranked of them, its key hashed again from its item (the tables store no hash).
	fn sample_f14<'p>(pair: &'p F14Pair<K, V>, tier: Tier, n: usize, start: u64, now: u32) -> (Option<(HashedKey, u32)>, usize) {
		let Some(rk) = pair.rehash.as_deref() else { return (None, 0) };
		let mut best: Option<(&'p Object<K, V>, u32)> = None;
		let mut got = 0usize;
		let mut visit = |object: &'p Object<K, V>| {
			let value = object.value();

			if value.tier() != tier {
				return;
			}

			got += 1;

			let rank = crate::sampled::rank(now, value.stamp());

			if best.is_none_or(|(_, b)| rank > b) {
				best = Some((object, rank));
			}
		};

		match tier {
			Tier::Fast => pair.fast.sample(start as usize, n, n.max(4), &mut visit),
			Tier::Slow => pair.slow.sample(start as usize, n, n.max(4), &mut visit),
		};

		(best.map(|(object, rank)| (rk.rehash(object), rank)), got)
	}

	/// SCRATCH (bp-promoload, fx): `sample_rows` for a shard's F14 tables: each entry `sample_f14` would read
	/// handed to `f` as `(key, stamp)`, its key hashed again from its item.
	fn sample_f14_rows(pair: &F14Pair<K, V>, tier: Tier, n: usize, start: u64, f: &mut impl FnMut(HashedKey, u32)) -> usize {
		let Some(rk) = pair.rehash.as_deref() else { return 0 };
		let mut got = 0usize;
		let mut visit = |object: &Object<K, V>| {
			let value = object.value();

			if value.tier() == tier {
				got += 1;
				f(rk.rehash(object), value.stamp());
			}
		};

		match tier {
			Tier::Fast => pair.fast.sample(start as usize, n, n.max(4), &mut visit),
			Tier::Slow => pair.slow.sample(start as usize, n, n.max(4), &mut visit),
		};

		got
	}

	/// SCRATCH (bp-promoload, po): `key`'s value's tier and access stamp now, under the shard's read lock.
	pub fn sampled_peek(&self, key: HashedKey) -> Option<(Tier, u32)> {
		self.shard(key).read().find(key).map(|(_, object)| (object.value().tier(), object.value().stamp()))
	}

	/// SCRATCH (bp-promoload, epr): `sampled_peek` with the value's length.
	pub fn sampled_peek_sized(&self, key: HashedKey) -> Option<(Tier, u32, u32)> {
		self.shard(key).read().find(key).map(|(_, object)| (object.value().tier(), object.value().stamp(), object.value().len()))
	}

	/// SCRATCH (bp-promoload, epr): `sample_each` with each row's value length, `f(key, stamp, length)`, for the
	/// re-placement mover (`crate::epoch`). The split map's two hashbrown tables only (0 rows otherwise, once warned).
	pub fn sample_each_sized(&self, tier: Tier, n: usize, rand: u64, mut f: impl FnMut(HashedKey, u32, u32)) -> usize {
		let c = &self.config;

		if c.whole_shards() || c.buckets || c.all_cxl || c.bucket_slots.is_some() {
			static SAID: std::sync::OnceLock<()> = std::sync::OnceLock::new();

			SAID.get_or_init(|| eprintln!("EPOCH WARNING: sample_each_sized needs the split map's hashbrown tables"));
			return 0;
		}

		for attempt in 0..4u32 {
			let r = rand.rotate_left(attempt * 16) ^ u64::from(attempt).wrapping_mul(0x9E37_79B9_7F4A_7C15);
			let shard = self.shards[(r as usize) & (self.shards.len() - 1)].0.lock.read();

			if shard.f14.is_some() {
				static SAID: std::sync::OnceLock<()> = std::sync::OnceLock::new();

				SAID.get_or_init(|| eprintln!("EPOCH WARNING: sample_each_sized does not read F14 tables"));
				return 0;
			}

			let got = match tier {
				Tier::Fast => Self::sample_rows_sized(&shard.fast, tier, n, r >> 32, &mut f),
				Tier::Slow => Self::sample_rows_sized(&shard.slow, tier, n, r >> 32, &mut f),
			};

			if got > 0 {
				return got;
			}
		}

		0
	}

	/// SCRATCH (bp-promoload, epr): `sample_rows` with each row's value length.
	fn sample_rows_sized<A: Allocator>(
		table: &HashTable<Row<K, V>, A>,
		tier: Tier,
		n: usize,
		start: u64,
		f: &mut impl FnMut(HashedKey, u32, u32),
	) -> usize {
		if table.is_empty() {
			return 0;
		}

		let buckets = table.num_buckets();
		let start = (start as usize) % buckets;
		let visits = buckets.min(n.saturating_mul(16).max(64));
		let mut got = 0usize;

		for v in 0..visits {
			if got >= n {
				break;
			}

			let Some(row) = table.get_bucket((start + v) % buckets) else { continue };
			let value = row.1.value();

			if value.tier() != tier {
				continue;
			}

			got += 1;
			f(row.0, value.stamp(), value.len());
		}

		got
	}

	/// One shard's share of the warm-row budget.
	#[inline]
	fn warm_share(&self) -> u64 {
		if self.config.whole_shards() {
			return 0;
		}

		match self.warm_budget.load(Ordering::Relaxed) {
			u64::MAX => u64::MAX,
			budget => budget.div_ceil(self.shards.len() as u64),
		}
	}

	/// The shard index: the hash's bits below the top seven (hashbrown's tag),
	/// as DashMap picks it.
	#[inline]
	fn shard_index(&self, key: HashedKey) -> usize {
		((key << 7) >> self.shift) as usize
	}

	#[inline]
	fn shard(&self, key: HashedKey) -> &RwLock<Shard<K, V>> {
		let slot = &self.shards[self.shard_index(key)].0;

		// Every access counts toward its shard's heat (heat ranking only).
		if self.config.heat_ms.is_some() {
			slot.heat.fetch_add(1, Ordering::Relaxed);
		}

		// pff: the fast (DRAM) table's line, also before the lock.
		if self.prefetch_fast {
			prefetch_table::<Row<K, V>>(&slot.hints[0], key);
		}

		// The slow table's line, started before the lock and the fast probe.
		if self.prefetch_slow {
			prefetch_table::<Row<K, V>>(&slot.hints[1], key);
		}

		// cpc: the key's copy line, also before the lock.
		if self.copy_lines != 0 && copy_prefetch_env() {
			crate::read_path::prefetch_lines(slot.copy_base + copy_index_of(key, self.copy_lines) * 64, 1);
		}

		// rsa: the key's set-associative DRAM line, its address exact, also before the lock.
		if self.sa_lines != 0 {
			// rs2: and its second line, with two choices.
			let (first, second) = row_sa::lines_of(key, self.sa_lines, self.sa_choices);

			crate::read_path::prefetch_lines(slot.sa_base + first * 64, 1);

			if let Some(second) = second {
				crate::read_path::prefetch_lines(slot.sa_base + second * 64, 1);
			}
		}

		// rf14: the key's F14 home chunk, both lines (header and slots), its address exact, also before the lock.
		if self.rf_chunks != 0 {
			crate::read_path::prefetch_lines(slot.rf_base + f14::home_chunk(key, self.rf_chunks) * f14::CHUNK_BYTES, 2);
		}

		&slot.lock
	}

	pub fn shard_amount(&self) -> usize {
		self.shards.len()
	}

	/// Prefetches where a lookup of `key` starts in each of its shard's two
	/// tables: the control group it probes first, and the rows of that
	/// group's first four buckets (a row sits in the first free bucket from
	/// its probe start, so almost always among those). A hint for a lookup
	/// soon to come -- the first stage of the migration consumers' lookahead
	/// (`PAPER_MIG_PREFETCH`): a migration finds the row in one table and, in
	/// the split map, files it in the other. Takes no lock and reads nothing
	/// but the tables' addresses; a stale address wastes the fetch, no more.
	pub fn prefetch_rows(&self, key: HashedKey) {
		let slot = &self.shards[self.shard_index(key)].0;

		if self.config.buckets {
			// The home head (one line) and the home tail, from the arrays'
			// addresses; a stale or torn hint wastes the fetch.
			let (head, tail) = (&slot.hints[0], &slot.hints[1]);
			let (head_base, head_len) = (head.base.load(Ordering::Relaxed), head.len.load(Ordering::Relaxed));
			let (tail_base, tail_len) = (tail.base.load(Ordering::Relaxed), tail.len.load(Ordering::Relaxed));

			if head_base == 0 || head_len < 64 {
				return;
			}

			let buckets = 1usize << (usize::BITS - 1 - (head_len / 64).leading_zeros());
			let bucket = buckets::home(key, buckets - 1);
			let tail_bytes = buckets::TAIL_SLOTS * 16;

			crate::read_path::prefetch_lines(head_base + bucket * 64, 1);

			if self.config.two_choice {
				crate::read_path::prefetch_lines(head_base + buckets::alt(key, buckets - 1) * 64, 1);
			}

			// Chunked tails: the tail's address is in the head, not computable here.
			if !self.config.bucket_chunks && tail_base != 0 && (bucket + 1) * tail_bytes <= tail_len {
				crate::read_path::prefetch_lines(tail_base + bucket * tail_bytes, tail_bytes.div_ceil(64) as u32);
			}

			return;
		}

		for hint in &slot.hints {
			prefetch_table::<Row<K, V>>(hint, key);
		}
	}

	/// Prefetches every line of `key`'s value, from its row: the second stage
	/// of the lookahead, after [`Self::prefetch_rows`] has brought the row
	/// near. Under the shard's read lock if it is free at once, else not at
	/// all; counts nothing.
	pub fn prefetch_value(&self, key: HashedKey) {
		let Some(shard) = self.shards[self.shard_index(key)].0.lock.try_read() else { return };

		if let Some((_, object)) = shard.find(key) {
			object.value().prefetch(crate::read_path::ReadKnobs::EVERYTHING);
		}
	}

	/// A read-only handle to `key`'s object, under the shard's read lock. A
	/// read that finds a cold row moves it back to the fast table first
	/// (`SplitConfig::rewarm`, a non-zero budget, the write lock free).
	#[inline]
	pub fn get_ref(&self, key: &HashedKey) -> Option<MappedRwLockReadGuard<'_, Object<K, V>>> {
		let key = *key;
		let lock = self.shard(key);

		if self.config.bucket_slots.is_some() {
			return RwLockReadGuard::try_map(lock.read(), |shard| {
				#[cfg(feature = "get_stages")]
				crate::get_stages::mark(crate::get_stages::LOCK);

				shard.b8_lookup(key)
			})
			.ok();
		}

		if self.config.f14 {
			return RwLockReadGuard::try_map(lock.read(), |shard| {
				#[cfg(feature = "get_stages")]
				crate::get_stages::mark(crate::get_stages::LOCK);

				shard.f14_lookup(key, true).map(|(_, object)| object)
			})
			.ok();
		}

		if self.config.buckets {
			return RwLockReadGuard::try_map(lock.read(), |shard| {
				#[cfg(feature = "get_stages")]
				crate::get_stages::mark(crate::get_stages::LOCK);

				shard.bk_lookup(key)
			})
			.ok();
		}

		let mut cold = false;
		// cpc: the DRAM copy cache first; a copy is always its row's current object (`Shard::copy_find`).
		let copy_on = self.copy_lines != 0 && !self.ict;
		let mut copied = false;
		// rtp: a row policy: whether a CXL row is to be promoted, decided under the read lock.
		let rp_on = self.rp_kind.is_some();
		let mut want: Option<row_policy::Want> = None;

		let found = RwLockReadGuard::try_map(lock.read(), |shard| {
			#[cfg(feature = "get_stages")]
			crate::get_stages::mark(crate::get_stages::LOCK);

			if copy_on {
				if let Some(object) = shard.copy_find(key) {
					copied = true;
					bump(&shard.counters.copy_hits);

					#[cfg(feature = "get_stages")]
					crate::get_stages::mark(crate::get_stages::FAST_PROBE);

					return Some(object);
				}
			}

			shard.lookup(key, true).map(|(found, object)| {
				cold = found == Found::Cold;

				if cold && rp_on {
					want = shard.rp_wants(key);
				}

				object
			})
		})
		.ok()?;

		// rtp: a row policy (`row_policy`): a CXL row it promotes moves to DRAM now, under the write lock if that is
		// free at once (else `promote_skips`: it stays), then the read again under the downgraded lock.
		if rp_on {
			let Some(want) = want else { return Some(found) };

			drop(found);

			let guard = match lock.try_write() {
				Some(mut shard) => {
					shard.rp_promote(key, want);
					RwLockWriteGuard::downgrade(shard)
				},
				None => {
					let shard = lock.read();
					bump(&shard.counters.promote_skips);
					shard
				},
			};

			return RwLockReadGuard::try_map(guard, |shard| shard.find(key).map(|(_, object)| object)).ok();
		}

		if copy_on {
			if copied || !cold {
				return Some(found);
			}

			// A row found on CXL: copy it into DRAM under the write lock, if that is free at once (else no copy this
			// time), then read again under the downgraded lock -- the key may have gone in between.
			drop(found);

			let guard = match lock.try_write() {
				Some(mut shard) => {
					shard.copy_fill(key);
					RwLockWriteGuard::downgrade(shard)
				},
				None => {
					let shard = lock.read();
					bump(&shard.counters.copy_fill_skips);
					shard
				},
			};

			return RwLockReadGuard::try_map(guard, |shard| shard.copy_find(key).or_else(|| shard.find(key).map(|(_, object)| object))).ok();
		}

		if !cold || !self.config.rewarm {
			return Some(found);
		}

		let share = self.warm_share();

		if share == 0 {
			return Some(found);
		}

		drop(found);

		let guard = match lock.try_write() {
			Some(mut shard) => {
				shard.rewarm(key, share);
				RwLockWriteGuard::downgrade(shard)
			},
			None => lock.read(),
		};

		RwLockReadGuard::try_map(guard, |shard| shard.find(key).map(|(_, object)| object)).ok()
	}

	/// ict: a GET's lookup. With the inclusive copy tier on, the key's DRAM copy if its line holds one (a DRAM hit
	/// marks it for the eviction rule), else its row; otherwise [`Self::get_ref`]. Every other reader keeps
	/// `get_ref`, the row: the copy is a cache of it, never the object the cache changes.
	#[inline]
	pub fn get_read_ref(&self, key: &HashedKey) -> Option<MappedRwLockReadGuard<'_, Object<K, V>>> {
		if !self.ict {
			return self.get_ref(key);
		}

		let key = *key;
		let lock = self.shard(key);

		RwLockReadGuard::try_map(lock.read(), |shard| {
			#[cfg(feature = "get_stages")]
			crate::get_stages::mark(crate::get_stages::LOCK);

			if let Some((line, way, object)) = shard.copy_find_way(key) {
				shard.ict_touch(line, way);

				#[cfg(feature = "get_stages")]
				crate::get_stages::mark(crate::get_stages::FAST_PROBE);

				return Some(object);
			}

			shard.lookup(key, true).map(|(_, object)| object)
		})
		.ok()
	}

	/// ict: the copier's read: `key`'s CXL item (a strong handle), unless the key has a copy or no CXL item.
	pub(crate) fn ict_source(&self, key: HashedKey) -> IctSource<K> {
		let shard = self.shard(key).read();

		if shard.copy_find_way(key).is_some() {
			return IctSource::Copied;
		}

		match shard.find(key) {
			Some((_, object)) if object.value().tier() == Tier::Slow => IctSource::Slow(object.snapshot()),
			_ => IctSource::Gone,
		}
	}

	/// ict: the copier's install (`Shard::ict_install_here`), under the key's shard's write lock.
	pub(crate) fn ict_install(&self, key: HashedKey, source: &TieredValue<K>, copy: TieredValue<K>, cfg: &crate::ict::Config) -> IctInstall {
		if !self.ict {
			return IctInstall::Gone;
		}

		self.shard(key).write().ict_install_here(key, source, copy, cfg.evict)
	}

	/// ict: drops one copy for room, by the rule: from the first shard holding any, from a random one (CLOCK: from
	/// the cursor, which then moves past the shard it took from); its charge, none if no copy was found.
	pub(crate) fn ict_evict_one(&self, cfg: &crate::ict::Config) -> Option<u64> {
		use crate::ict::{Evict, Stat, add};

		if !self.ict {
			return None;
		}

		let n = self.shards.len();
		let start = match cfg.evict {
			Evict::Clock => self.ict_cursor.load(Ordering::Relaxed) % n,
			_ => (ict_rand() % n as u64) as usize,
		};

		for i in 0..n {
			let index = (start + i) % n;
			let slot = &self.shards[index].0;

			if slot.ict_count.load(Ordering::Relaxed) == 0 {
				continue;
			}

			add(Stat::EvictLocks, 1);
			let (dropped, probes) = slot.lock.write().ict_evict_here(cfg.evict, cfg.samples);
			add(Stat::EvictProbes, probes);

			if dropped.is_some() {
				if cfg.evict == Evict::Clock {
					self.ict_cursor.store(index + 1, Ordering::Relaxed);
				}

				return dropped;
			}
		}

		None
	}

	/// ict: whether `key` has a copy.
	pub(crate) fn ict_has_copy(&self, key: HashedKey) -> bool {
		self.ict && self.shard(key).read().copy_find_way(key).is_some()
	}

	/// ict: the copies' charges now, all shards.
	pub(crate) fn ict_bytes(&self) -> i64 {
		self.ict_bytes.load(Ordering::Relaxed)
	}

	/// ict: the copies' counter itself (a test reads it after the map is gone).
	#[cfg(test)]
	pub(crate) fn ict_bytes_handle(&self) -> Arc<AtomicI64> {
		self.ict_bytes.clone()
	}

	/// ict: the copy table now, shard by shard under each read lock.
	pub(crate) fn ict_table(&self) -> IctTable {
		let mut table = IctTable::default();

		for slot in self.shards.iter() {
			let shard = slot.0.lock.read();

			table.lines += shard.copy.len() as u64;
			table.ways += (shard.copy.len() * COPY_WAYS) as u64;
			table.valid += shard.copy_valid();
			table.table_bytes += vec_bytes(&shard.copy) + vec_bytes(&shard.ict_refs) + vec_bytes(&shard.ict_stamps);

			if shard.copy_owned {
				for line in shard.copy.iter() {
					for way in line.ways.iter().filter(|way| way.key != COPY_EMPTY) {
						// SAFETY: a valid owned way's object is initialized; the read lock is held.
						table.copy_bytes += unsafe { way.object.assume_init_ref() }.value().fast_charge() as i64;
					}
				}
			}
		}

		table
	}

	/// ict: the shard `key` is in (tests).
	#[cfg(test)]
	pub(crate) fn shard_of(&self, key: HashedKey) -> usize {
		self.shard_index(key)
	}

	/// A mutable handle to `key`'s object, under the shard's write lock. The
	/// handle re-files the row if the object's tier changed when it drops.
	#[inline]
	pub fn get_mut_ref(&self, key: &HashedKey) -> Option<TieredRefMut<'_, K, V>> {
		let key = *key;
		let mut guard = self.shard(key).write();

		#[cfg(feature = "mig_stages")]
		crate::mig_stages::mark(crate::mig_stages::WLOCK);

		guard.copy_forget(key);
		let (table, object) = guard.find_ptr(key)?;

		#[cfg(feature = "mig_stages")]
		crate::mig_stages::mark(crate::mig_stages::FIND);
		// SAFETY: see `TieredRefMut::object`.
		let old = unsafe { object.as_ref() }.value().tier();

		Some(TieredRefMut { guard, key, table, old, object, share: self.warm_share(), moves: &self.moves })
	}

	pub fn contains_key(&self, key: &HashedKey) -> bool {
		self.shard(*key).read().find(*key).is_some()
	}

	/// The tier whose table holds `key`, if either does.
	pub fn table_of(&self, key: &HashedKey) -> Option<Tier> {
		self.shard(*key).read().find(*key).map(|(tier, _)| tier)
	}

	/// Inserts `object` at `key`, returning the object it replaced, and files
	/// the row by the placement rules: a fast value's row in the fast table; a
	/// slow value's row where it already was if it was a row, else warm while
	/// the budget allows any, else in the slow table. One write lock.
	pub fn insert(&self, key: HashedKey, object: Object<K, V>) -> Option<Object<K, V>> {
		let new = object.value().tier();
		let share = self.warm_share();
		let mut shard = self.shard(key).write();

		// cfi: a fresh key has no copy; only a replaced row's copy is cleared (below, same write lock).
		if copy_forget_all_env() {
			shard.copy_forget(key);
		}

		// rtp: a set counts for the row policy (LFU's sketch; a DRAM row's access bit).
		if shard.rp.is_some() {
			shard.rp_note_set(key);
		}

		if let Some(pair) = shard.b8.as_mut() {
			let rk = pair.rehash.as_deref().expect(NO_REHASH);
			let hash = |object: &Object<K, V>| rk.rehash(object);
			let _ = (new, share);

			let Some(loc) = pair.table.find(key, &hash) else {
				pair.table.insert_new(key, object, &hash);
				return None;
			};
			let was_fast = pair.table.get(loc).is_fast();
			let old = std::mem::replace(pair.table.get_mut(loc), object);

			if pair.table.retier(loc, was_fast, &hash) {
				stat!(self.moves.fetch_add(1, Ordering::Relaxed););
			}

			shard.copy_forget(key);
			return Some(old);
		}

		if shard.f14.is_some() {
			let Some((table, object_ptr)) = shard.find_ptr(key) else {
				shard.place((key, object), 0);
				return None;
			};
			// SAFETY: the write lock is held and neither table changed since.
			let old = std::mem::replace(unsafe { &mut *object_ptr.as_ptr() }, object);
			shard.copy_forget(key);

			if shard.refile(key, table, old.value().tier(), new, 0) {
				stat!(self.moves.fetch_add(1, Ordering::Relaxed););
			}

			let _ = share;
			return Some(old);
		}

		if shard.bucketed {
			let Some(loc) = shard.bk.find(key) else {
				shard.bk.insert_new(key, object);
				return None;
			};
			let was_fast = shard.bk.get(loc).is_fast();
			let old = std::mem::replace(shard.bk.get_mut(loc), object);
			shard.copy_forget(key);

			if shard.bk.retier(loc, was_fast) {
				stat!(self.moves.fetch_add(1, Ordering::Relaxed););
			}

			return Some(old);
		}

		// rf14: the fixed F14 DRAM table and the CXL one (`Shard::rf_insert`).
		if shard.rf.is_some() {
			return shard.rf_insert(key, object);
		}

		// rsa: the set-associative DRAM table and the CXL one: a held row's object replaced where it is, a new row
		// placed (`Shard::sa_insert`).
		if shard.sa.is_some() {
			return shard.sa_insert(key, object);
		}

		if let Some(row) = shard.fast.find_mut(key, eq(key)) {
			let old = std::mem::replace(&mut row.1, object);
			shard.copy_forget(key);

			// A whole-shard home keeps the row where it is: `(new, new)` files
			// nothing.
			let change = if shard.home == RowHome::Object { (old.value().tier(), new) } else { (new, new) };

			match change {
				(Tier::Slow, Tier::Fast) => shard.warm -= 1,
				(Tier::Fast, Tier::Slow) if share > 0 => shard.warm += 1,
				(Tier::Fast, Tier::Slow) => {
					let row = shard.remove_from(Tier::Fast, key).expect("the row just replaced");
					shard.put_slow(row);
					stat!(self.moves.fetch_add(1, Ordering::Relaxed););
				},
				_ => {},
			}

			shard.maintain(share);
			return Some(old);
		}

		if shard.maybe_slow(key) {
			if let Some(row) = shard.slow.find_mut(key, eq(key)) {
				let old = std::mem::replace(&mut row.1, object);
				shard.copy_forget(key);

				if new == Tier::Fast && shard.home == RowHome::Object {
					let row = shard.remove_from(Tier::Slow, key).expect("the row just replaced");
					let shard = &mut *shard;
					hb_insert(&mut shard.fast, &mut shard.hb_fast, row);
					stat!(self.moves.fetch_add(1, Ordering::Relaxed););
				}

				return Some(old);
			}
		}

		shard.place((key, object), share);
		shard.maintain(share);

		None
	}

	/// The migration's check-and-act (`crate::removal::SwapValue`): under the
	/// shard's write lock, if `key`'s value is still `expected` (the same
	/// header, `TieredValue::ptr_eq`), `swap` replaces it and the row moves to
	/// the table of the new value's tier.
	pub fn swap_value<R>(
		&self,
		key: &HashedKey,
		expected: &TieredValue<K>,
		swap: impl FnOnce(&mut Object<K, V>) -> R,
	) -> crate::removal::Swap<R> {
		let Some(mut object) = self.get_mut_ref(key) else {
			return crate::removal::Swap::Gone;
		};

		if !TieredValue::ptr_eq(object.value(), expected) {
			return crate::removal::Swap::Superseded;
		}

		// The guard re-files the row as it drops, under the same lock.
		crate::removal::Swap::Swapped(swap(&mut *object))
	}

	/// Removes and returns `key`'s object if `pred` holds of it, the check and
	/// the removal under one write lock.
	pub fn take_if(&self, key: &HashedKey, pred: impl FnOnce(&Object<K, V>) -> bool) -> Option<Object<K, V>> {
		self.shard(*key).write().take_if(*key, pred)
	}

	/// Removes and returns `key`'s object, live or not.
	pub fn take_evict(&self, key: &HashedKey) -> Option<Object<K, V>> {
		self.shard(*key).write().take_if(*key, |_| true)
	}

	/// The first key the map iterates (shards in order, fast table first): the
	/// eviction fallback's victim, as DashMap's `iter().next()` names one.
	pub fn first_key(&self) -> Option<HashedKey> {
		for shard in self.shards.iter() {
			let shard = shard.0.lock.read();

			if let Some(pair) = shard.b8.as_ref() {
				if let Some(object) = pair.table.first() {
					return Some(pair.rehash.as_deref().expect(NO_REHASH).rehash(object));
				}

				continue;
			}

			if let Some(pair) = shard.f14.as_ref() {
				if let Some(object) = pair.fast.first().or_else(|| pair.slow.first()) {
					return Some(pair.rehash.as_deref().expect(NO_REHASH).rehash(object));
				}

				continue;
			}

			if shard.bucketed {
				match shard.bk.first_hash() {
					Some(key) => return Some(key),
					None => continue,
				}
			}

			if let Some(key) = shard.rf.as_deref().and_then(row_f14::F14Rows::first_key) {
				return Some(key);
			}

			if let Some(key) = shard.sa.as_deref().and_then(row_sa::SaTable::first_key) {
				return Some(key);
			}

			if let Some(row) = shard.fast.iter().next().or_else(|| shard.slow.iter().next()) {
				return Some(row.0);
			}
		}

		None
	}

	/// Rows in both tables, read-locking each shard in turn (DashMap's `len`).
	pub fn len(&self) -> usize {
		self.shards.iter().map(|shard| {
			let shard = shard.0.lock.read();
			shard.fast.len() + shard.sa.as_deref().map_or(0, |sa| sa.len) + shard.rf.as_deref().map_or(0, |rf| rf.len()) + shard.slow.len() + shard.bk.len() + shard.f14.as_ref().map_or(0, |pair| pair.fast.len() + pair.slow.len()) + shard.b8.as_ref().map_or(0, |pair| pair.table.len())
		}).sum()
	}

	pub fn is_empty(&self) -> bool {
		self.len() == 0
	}

	/// Rows per table, `(fast, slow)`.
	pub fn tier_lens(&self) -> (usize, usize) {
		self.shards.iter().fold((0, 0), |(fast, slow), shard| {
			let shard = shard.0.lock.read();
			let (head, tail) = shard.bk.location_lens();
			let (f14_fast, f14_slow) = shard.f14.as_ref().map_or((0, 0), |pair| (pair.fast.len(), pair.slow.len()));
			let (b8_head, b8_tail) = shard.b8.as_ref().map_or((0, 0), |pair| pair.table.location_lens());
			(fast + shard.fast.len() + shard.sa.as_deref().map_or(0, |sa| sa.len) + shard.rf.as_deref().map_or(0, |rf| rf.len()) + head + f14_fast + b8_head, slow + shard.slow.len() + tail + f14_slow + b8_tail)
		})
	}

	/// Every row against its table. See [`MapAudit`].
	pub fn audit(&self) -> MapAudit {
		let mut audit = MapAudit::default();

		for shard in self.shards.iter() {
			let shard = shard.0.lock.read();

			if let Some(pair) = shard.b8.as_ref() {
				// Heads are the fast "table", tails the slow one; a fast entry in a
				// tail or a slow one in a head is counted apart (no misplacement).
				let (head, tail) = pair.table.location_lens();
				audit.fast_rows += head as u64;
				audit.slow_rows += tail as u64;

				if let Some(rk) = pair.rehash.as_deref() {
					match pair.table.check(&|object: &Object<K, V>| rk.rehash(object)) {
						Ok(census) => {
							audit.bucket_fast_in_tail += census.fast_in_tail;
							audit.bucket_slow_in_head += census.slow_in_head;
						},
						Err(error) => {
							log::error!("8-byte bucket table: {error}");
							audit.misplaced_in_slow += 1;
						},
					}
				}

				continue;
			}

			if let Some(pair) = shard.f14.as_ref() {
				audit.fast_rows += pair.fast.len() as u64;
				audit.slow_rows += pair.slow.len() as u64;
				pair.fast.for_each(|object| audit.misplaced_in_fast += u64::from(object.value().tier() != Tier::Fast));
				pair.slow.for_each(|object| audit.misplaced_in_slow += u64::from(object.value().tier() != Tier::Slow));

				// The tables' own invariants (a rehash of every entry: tests only).
				#[cfg(test)]
				if let Some(rk) = pair.rehash.as_deref() {
					let hash = |object: &Object<K, V>| rk.rehash(object);

					if let Err(error) = pair.fast.check(&hash) {
						log::error!("f14 fast table: {error}");
						audit.misplaced_in_fast += 1;
					}

					if let Err(error) = pair.slow.check(&hash) {
						log::error!("f14 slow table: {error}");
						audit.misplaced_in_slow += 1;
					}
				}

				continue;
			}

			if shard.bucketed {
				// The heads are the fast "table", the tails the slow one. A fast
				// object's slot may sit in a tail only while its head holds
				// three fast objects, and a slow one's in a head (free): both
				// are counted apart; a broken invariant is a misplacement.
				let (head, tail) = shard.bk.location_lens();
				audit.fast_rows += head as u64;
				audit.slow_rows += tail as u64;

				match shard.bk.check() {
					Ok(census) => {
						audit.bucket_fast_in_tail += census.fast_in_tail;
						audit.bucket_slow_in_head += census.slow_in_head;
					},
					Err(error) => {
						log::error!("bucket table: {error}");
						audit.misplaced_in_slow += 1;
					},
				}

				continue;
			}

			let slow_in_fast = shard.fast.iter().filter(|row| row.1.value().tier() != Tier::Fast).count() as u64;

			audit.fast_rows += (shard.fast.len() + shard.sa.as_deref().map_or(0, |sa| sa.len) + shard.rf.as_deref().map_or(0, |rf| rf.len())) as u64;
			audit.slow_rows += shard.slow.len() as u64;
			audit.warm_rows += shard.warm;
			match shard.home {
				// Every row belongs in the shard's one table, whatever its value's tier.
				RowHome::Cxl => audit.misplaced_in_fast += shard.fast.len() as u64,
				RowHome::Dram => audit.misplaced_in_slow += shard.slow.len() as u64,
				// rtp: a row policy files any row in either table.
				RowHome::Policy => {},
				RowHome::Object => {
					audit.misplaced_in_fast += slow_in_fast.abs_diff(shard.warm);
					audit.misplaced_in_slow += shard.slow.iter().filter(|row| row.1.value().tier() != Tier::Slow).count() as u64;
				},
			}

			if let Some(tags) = &shard.tags {
				audit.untagged_slow += shard.slow.iter().filter(|row| !tags.contains(row.0)).count() as u64;
				audit.tag_count_mismatch += (tags.len as u64).abs_diff(shard.slow.len() as u64);
			}
		}

		audit
	}

	/// The warm-row and tag counters, read-locking each shard in turn.
	pub fn split_stats(&self) -> SplitStats {
		self.split_stats_timed()
	}

	fn split_stats_timed(&self) -> SplitStats {
		let (dram_map_bytes, slow_map_bytes) = self.table_bytes();

		let mut stats = SplitStats {
			tags: self.config.tags,
			rewarm: self.config.rewarm,
			warm_budget: self.warm_budget(),
			dram_map_bytes,
			slow_map_bytes,
			ctrl_dram: self.config.ctrl_dram,
			ctrl_tables: self.ctrl_split.as_ref().map_or(0, |c| c.tables.load(Ordering::Relaxed).max(0) as u64),
			ctrl_dram_bytes: self.ctrl_split.as_ref().map_or(0, |c| c.bytes.load(Ordering::Relaxed).max(0) as u64),
			ctrl_bind_failed: self.ctrl_split.as_ref().map_or(0, |c| c.bind_failed.load(Ordering::Relaxed)),
			buckets: self.config.buckets,
			bk_two_choice: self.config.two_choice,
			bk_chunked: self.config.bucket_chunks,
			f14: self.config.f14,
			f14_dram_tags: self.config.f14_dram_tags,
			b8_slots: u64::from(self.config.bucket_slots.unwrap_or(0)),
			..SplitStats::default()
		};

		let get = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
		// rsa: the shards' conflict registers, merged.
		let mut conflicted: Vec<u8> = Vec::new();

		for (index, shard) in self.shards.iter().enumerate() {
			let shard = shard.0.lock.read();
			let counters = &shard.counters;

			stats.fast_rows += shard.fast.len() as u64;
			stats.warm_rows += shard.warm;
			stats.slow_rows += shard.slow.len() as u64;
			stats.bk_extra_heads += get(&counters.extra_heads);
			stats.f14_false_tags += get(&counters.f14_false_tags);
			stats.b8_false_head += get(&counters.b8_false_head);
			stats.b8_false_tail += get(&counters.b8_false_tail);
			stats.b8_tail_reads += get(&counters.b8_tail_reads);
			stats.b8_fast_tail_hits += get(&counters.b8_fast_tail_hits);

			if let Some(pair) = shard.b8.as_ref() {
				let table = &pair.table;
				let (head, tail) = table.location_lens();
				stats.fast_rows += head as u64;
				stats.slow_rows += tail as u64;
				stats.b8_buckets += table.buckets() as u64;
				let (chunks, segments, segment) = table.chunk_census();
				stats.b8_chunks += chunks;
				stats.b8_chunk_segments += segments;
				stats.b8_head_bytes += table.head_array_layout().map_or(0, |layout| crate::meta::layout_bytes(layout) as u64);
				stats.b8_tail_bytes += segments * crate::meta::layout_bytes(segment) as u64;
				stats.b8_grows += table.grows;
				stats.b8_shrinks += table.shrinks;
				stats.b8_place_failures += table.place_failures;
				stats.b8_resize_ns_total += table.resize_ns_total;
				stats.b8_resize_ns_max = stats.b8_resize_ns_max.max(table.resize_ns_max);
				stats.b8_fast_peak += table.fast_peak as u64;
				stats.b8_slow_peak += table.slow_peak as u64;

				if let Some(rk) = pair.rehash.as_deref() {
					match table.check(&|object: &Object<K, V>| rk.rehash(object)) {
						Ok(census) => {
							stats.b8_fast_in_tail += census.fast_in_tail;
							stats.b8_slow_in_head += census.slow_in_head;
						},
						Err(error) => {
							eprintln!("B8CHECK failed: {error}");
							stats.b8_check_failed += 1;
						},
					}
				}
			}
			stats.f14_extra_chunks += get(&counters.f14_extra_chunks);

			if let Some(pair) = shard.f14.as_ref() {
				stats.fast_rows += pair.fast.len() as u64;
				stats.slow_rows += pair.slow.len() as u64;
				stats.f14_fast_chunks += pair.fast.chunk_count() as u64;
				stats.f14_slow_chunks += pair.slow.chunk_count() as u64;
				stats.f14_fast_peak_rows += pair.fast.peak_len as u64;
				stats.f14_slow_peak_rows += pair.slow.peak_len as u64;
				stats.f14_fast_grows += pair.fast.grows;
				stats.f14_fast_shrinks += pair.fast.shrinks;
				stats.f14_slow_grows += pair.slow.grows;
				stats.f14_slow_shrinks += pair.slow.shrinks;
				stats.f14_fast_resize_ns_total += pair.fast.resize_ns_total;
				stats.f14_fast_resize_ns_max = stats.f14_fast_resize_ns_max.max(pair.fast.resize_ns_max);
				stats.f14_slow_resize_ns_total += pair.slow.resize_ns_total;
				stats.f14_slow_resize_ns_max = stats.f14_slow_resize_ns_max.max(pair.slow.resize_ns_max);
				stats.f14_tag_copy_bytes += pair.slow.mirror_array_layout().map_or(0, |layout| crate::meta::layout_bytes(layout) as u64);
			}

			let hb = &shard.hb_fast;
			stats.hb_fast_in_place += hb.in_place;
			stats.hb_fast_in_place_ns += hb.in_place_ns;
			stats.hb_fast_in_place_max = stats.hb_fast_in_place_max.max(hb.in_place_max);
			stats.hb_fast_grows += hb.grows;
			stats.hb_fast_grow_ns += hb.grow_ns;
			stats.hb_fast_grow_max = stats.hb_fast_grow_max.max(hb.grow_max);
			stats.hb_fast_shrinks += hb.shrinks;
			stats.hb_fast_shrink_ns += hb.shrink_ns;
			stats.hb_fast_shrink_max = stats.hb_fast_shrink_max.max(hb.shrink_max);

			let hb = &shard.hb_slow;
			stats.hb_slow_in_place += hb.in_place;
			stats.hb_slow_in_place_ns += hb.in_place_ns;
			stats.hb_slow_in_place_max = stats.hb_slow_in_place_max.max(hb.in_place_max);
			stats.hb_slow_grows += hb.grows;
			stats.hb_slow_grow_ns += hb.grow_ns;
			stats.hb_slow_grow_max = stats.hb_slow_grow_max.max(hb.grow_max);
			stats.hb_slow_shrinks += hb.shrinks;
			stats.hb_slow_shrink_ns += hb.shrink_ns;
			stats.hb_slow_shrink_max = stats.hb_slow_shrink_max.max(hb.shrink_max);

			if shard.bucketed {
				let (head, tail) = shard.bk.location_lens();
				stats.fast_rows += head as u64;
				stats.slow_rows += tail as u64;
				stats.bk_resizes += shard.bk.resizes;
				stats.bk_resize_ns_total += shard.bk.resize_ns_total;
				stats.bk_resize_ns_max = stats.bk_resize_ns_max.max(shard.bk.resize_ns_max);
				stats.bk_place_failures += shard.bk.place_failures;
				stats.bk_resize_retries += shard.bk.resize_retries;
				stats.bk_oversized_shards += u64::from(shard.bk.oversized());
				let bk = &shard.bk;
				stats.bk_grow_first += bk.grow_first;
				stats.bk_grow_head += bk.grow_head;
				stats.bk_grow_tail += bk.grow_tail;
				stats.bk_grow_dram += bk.grow_dram;
				stats.bk_grow_other += bk.grow_other;
				stats.bk_shrinks += bk.shrinks;
				stats.bk_fast_peak_max = stats.bk_fast_peak_max.max(bk.fast_peak as u64);
				stats.bk_fast_peak_min = if index == 0 { bk.fast_peak as u64 } else { stats.bk_fast_peak_min.min(bk.fast_peak as u64) };
				stats.bk_slow_peak_max = stats.bk_slow_peak_max.max(bk.slow_peak as u64);

				if std::env::var_os("SPLIT_BUCKET_SHARD_DUMP").is_some() {
					let (fast, slow) = bk.tier_counts();
					eprintln!(
						"BKSHARD {index} buckets={} fast={fast} slow={slow} fast_peak={} fast_peak_ms={} slow_peak={} grow_first={} grow_head={} grow_tail={} grow_other={} place_failures={} resize_retries={} shrinks={} resizes={} last_grow_ms={} last_shrink_ms={} chunks={}",
						bk.buckets(), bk.fast_peak, bk.fast_peak_ms, bk.slow_peak, bk.grow_first, bk.grow_head, bk.grow_tail, bk.grow_other, bk.place_failures, bk.resize_retries, bk.shrinks, bk.resizes, bk.last_grow_ms, bk.last_shrink_ms, bk.chunk_census().0,
					);
				}

				stats.bk_dram_only_shards += u64::from(shard.bk.dram_only());

				if let Some((heads, tails)) = shard.bk.array_layouts() {
					stats.bk_head_bytes += crate::meta::layout_bytes(heads) as u64;
					stats.bk_tail_bytes += tails.map_or(0, |tails| crate::meta::layout_bytes(tails) as u64);
				}

				let (chunks, segments, segment) = shard.bk.chunk_census();
				stats.bk_chunks += chunks;
				stats.bk_chunk_segments += segments;
				stats.bk_tail_bytes += segments * crate::meta::layout_bytes(segment) as u64;

				match shard.bk.check() {
					Ok(census) => {
						stats.bk_buckets += census.buckets;
						stats.bk_spilled += census.spilled;
						stats.bk_max_steps = stats.bk_max_steps.max(census.max_steps);
						stats.bk_overflowed += census.overflowed;
						stats.bk_fast_in_tail += census.fast_in_tail;
						stats.bk_slow_in_head += census.slow_in_head;
					},
					Err(error) => {
						eprintln!("BUCKETCHECK failed: {error}");
						stats.bk_check_failed += 1;
					},
				}
			}
			stats.warm_hits += get(&counters.warm_hits);
			stats.cold_hits += get(&counters.cold_hits);
			stats.copy_lines += shard.copy.len() as u64;
			stats.copy_bytes += vec_bytes(&shard.copy);
			stats.copy_valid += shard.copy_valid();
			stats.copy_hits += get(&counters.copy_hits);
			stats.copy_fills += get(&counters.copy_fills);
			stats.copy_evictions += get(&counters.copy_evictions);
			stats.copy_invalidations += get(&counters.copy_invalidations);
			stats.copy_fill_skips += get(&counters.copy_fill_skips);
			stats.tag_skips += get(&counters.tag_skips);
			stats.tag_false_positives += get(&counters.tag_false_positives);
			stats.spills += get(&counters.spills);
			stats.rewarms += get(&counters.rewarms);
			stats.tag_rebuilds += get(&counters.tag_rebuilds);
			stats.sweep_visits += get(&counters.sweep_visits);
			stats.shard_moves += get(&counters.shard_moves);
			stats.dram_shards += u64::from(shard.home == RowHome::Dram);
			stats.tag_bytes += shard.tags.as_ref().map_or(0, TagFilter::bytes);

			stats.touched_bytes += vec_bytes(&shard.touched);

			// rtp: the row policy.
			if let Some(rp) = shard.rp.as_deref() {
				stats.row_policy = rp.kind.code();
				stats.row_cap += rp.cap as u64;
				stats.dram_rows += shard.fast.len() as u64;
				stats.row_policy_bytes += shard.rp_bytes();
				stats.ghost_len += rp.ghost_len() as u64;
			}

			stats.row_promotions += get(&counters.row_promotions);
			stats.row_demotions += get(&counters.row_demotions);
			stats.admit_declines += get(&counters.admit_declines);
			stats.promote_skips += get(&counters.promote_skips);
			stats.promote_raced += get(&counters.promote_raced);
			stats.ghost_hits += get(&counters.ghost_hits);
			stats.row_rebuilds += get(&counters.row_rebuilds);
			stats.row_rebuild_ns += get(&counters.row_rebuild_ns);
			stats.stale_skips += get(&counters.stale_skips);
			stats.s3_compactions += get(&counters.s3_compactions);
			stats.lfu_halvings += get(&counters.lfu_halvings);
			stats.rp_fallbacks += get(&counters.rp_fallbacks);

			// rsa: the set-associative DRAM rows.
			if let Some(sa) = shard.sa.as_deref() {
				stats.sa_lines += sa.line_count() as u64;
				stats.sa_choices = sa.choices as u64;
				stats.sa_ways += (sa.line_count() * row_sa::SA_WAYS) as u64;
				stats.sa_bytes += sa.bytes();
				stats.ways_used += sa.len as u64;
				stats.ways_wanted += sa.wanted_count();
				stats.fast_rows += sa.len as u64;
				stats.dram_rows += sa.len as u64;

				if conflicted.len() < sa.hll().len() {
					conflicted.resize(sa.hll().len(), 0);
				}

				for (merged, &register) in conflicted.iter_mut().zip(sa.hll()) {
					*merged = (*merged).max(register);
				}
			}

			stats.conflicts += get(&counters.conflicts);
			stats.lazy_demotions += get(&counters.lazy_demotions);
			stats.rewanted += get(&counters.rewanted);
			stats.sa_second_placed += get(&counters.sa_second_placed);
			stats.sa_line2_probes += get(&counters.sa_line2_probes);
			stats.sa_second_hits += get(&counters.sa_second_hits);

			// rf14: the fixed F14 DRAM rows.
			if let Some(rf) = shard.rf.as_deref() {
				stats.rf_chunks += rf.chunk_count() as u64;
				stats.rf_capacity += rf.cap as u64;
				stats.rf_rows += rf.len() as u64;
				stats.rf_bytes += rf.bytes();
				stats.fast_rows += rf.len() as u64;
				stats.dram_rows += rf.len() as u64;
			}

			stats.rf_shard_full += get(&counters.rf_full_promotions);
			stats.rf_full_new += get(&counters.rf_full_new);
			stats.rf_multi_probe += get(&counters.rf_multi_probe);
			stats.rf_probe_max = stats.rf_probe_max.max(get(&counters.rf_probe_max));
			stats.rf_false_tags += get(&counters.rf_false_tags);
		}

		stats.conflict_keys = row_sa::hll_estimate(&conflicted);

		if self.config.heat_ms.is_some() {
			self.fill_heat_stats(&mut stats);
		}

		stats
	}

	/// The heat fields of [`SplitStats`]: the heat thread's totals plus the
	/// accesses counted since its last pass.
	fn fill_heat_stats(&self, stats: &mut SplitStats) {
		let heat = self.heat.lock();
		let totals: Vec<u64> = heat.totals.iter().zip(self.shards.iter()).map(|(total, slot)| total + slot.0.heat.load(Ordering::Relaxed)).collect();
		let all: u64 = totals.iter().sum();

		stats.heat_passes = heat.passes;

		if all == 0 {
			return;
		}

		let ppm = |part: u64, whole: u64| if whole == 0 { 0 } else { (part as u128 * 1_000_000 / whole as u128) as u64 };
		let mut sorted = totals.clone();
		sorted.sort_unstable_by(|a, b| b.cmp(a));

		let mean = all as f64 / totals.len() as f64;
		let variance = totals.iter().map(|total| (*total as f64 - mean).powi(2)).sum::<f64>() / totals.len() as f64;

		stats.dram_access_ppm = ppm(heat.dram_accesses, heat.all_accesses);
		stats.first_n_access_ppm = ppm(totals[..heat.target].iter().sum(), all);
		stats.best_n_access_ppm = ppm(sorted[..heat.target].iter().sum(), all);
		stats.heat_max_milli = (sorted[0] as f64 / mean * 1000.0) as u64;
		stats.heat_cv_milli = (variance.sqrt() / mean * 1000.0) as u64;
	}

	/// Rows moved between the tables so far. Stats-only (`stats`): 0 without
	/// it.
	pub fn moves(&self) -> u64 {
		self.moves.load(Ordering::Relaxed)
	}

	/// Removes every object, shard by shard under each write lock, counting
	/// each as it goes (`ObjectStore::clear_counted`). The tables keep their
	/// allocations, as DashMap's `retain` does (a wipe keeps every table's
	/// capacity: `meta`'s published-reading test holds it); the next removal
	/// from an emptied table shrinks it (`shrink_if_sparse`).
	pub fn clear_counted(&self, base_size: impl Fn(&Object<K, V>) -> ObjectSize) -> Cleared {
		let mut cleared = Cleared::default();

		for shard in self.shards.iter() {
			let mut shard = shard.0.lock.write();
			shard.copy_clear();

			let mut count = |row: &mut Row<K, V>| {
				cleared.objects += 1;
				cleared.base_bytes += base_size(&row.1) as CacheSize;

				false
			};

			shard.fast.retain(&mut count);
			shard.slow.retain(&mut count);

			if let Some(rf) = shard.rf.as_deref_mut() {
				rf.clear_with(|object| {
					cleared.objects += 1;
					cleared.base_bytes += base_size(object) as CacheSize;
				});
			}

			if let Some(sa) = shard.sa.as_deref_mut() {
				sa.clear_with(|object| {
					cleared.objects += 1;
					cleared.base_bytes += base_size(object) as CacheSize;
				});
			}

			if let Some(pair) = shard.b8.as_mut() {
				pair.table.clear_with(|object| {
					cleared.objects += 1;
					cleared.base_bytes += base_size(object) as CacheSize;
				});
			}

			if let Some(pair) = shard.f14.as_mut() {
				let mut count_object = |object: &Object<K, V>| {
					cleared.objects += 1;
					cleared.base_bytes += base_size(object) as CacheSize;
				};

				pair.fast.clear_with(&mut count_object);
				pair.slow.clear_with(&mut count_object);
			}

			if shard.bucketed {
				shard.bk.clear_with(|object| {
					cleared.objects += 1;
					cleared.base_bytes += base_size(object) as CacheSize;
				});
			}

			// Like the tables, the tags and bits keep their allocations.
			shard.warm = 0;
			shard.hand = 0;
			shard.rp_clear();
			shard.touched.iter().for_each(|word| word.store(0, Ordering::Relaxed));

			if let Some(tags) = shard.tags.as_mut() {
				tags.slots.iter_mut().for_each(|slot| *slot = 0);
				tags.len = 0;
			}
		}

		cleared
	}

	/// `f(key, tier, charge)` for every object, under each shard's read lock.
	pub fn for_each_value(&self, mut f: impl FnMut(HashedKey, Tier, ObjectSize)) {
		for shard in self.shards.iter() {
			let shard = shard.0.lock.read();

			for row in shard.fast.iter().chain(shard.slow.iter()) {
				f(row.0, row.1.value().tier(), crate::object::overhead::resident_item_bytes(&row.1));
			}

			if let Some(rf) = shard.rf.as_deref() {
				rf.for_each(|key, object| f(key, object.value().tier(), crate::object::overhead::resident_item_bytes(object)));
			}

			if let Some(sa) = shard.sa.as_deref() {
				sa.for_each(|key, object| f(key, object.value().tier(), crate::object::overhead::resident_item_bytes(object)));
			}

			shard.bk.for_each(|key, object, _| f(key, object.value().tier(), crate::object::overhead::resident_item_bytes(object)));

			if let Some(pair) = shard.b8.as_ref() {
				if let Some(rk) = pair.rehash.as_deref() {
					pair.table.for_each(|object, _| f(rk.rehash(object), object.value().tier(), crate::object::overhead::resident_item_bytes(object)));
				}
			}

			if let Some(pair) = shard.f14.as_ref() {
				if let Some(rk) = pair.rehash.as_deref() {
					let mut each = |object: &Object<K, V>| f(rk.rehash(object), object.value().tier(), crate::object::overhead::resident_item_bytes(object));
					pair.fast.for_each(&mut each);
					pair.slow.for_each(&mut each);
				}
			}
		}
	}

	/// The usable bytes of every fast table (DRAM) and every slow table (the
	/// slow node), as their allocators counted them.
	pub fn table_bytes(&self) -> (u64, u64) {
		(
			self.fast_bytes.load(Ordering::Relaxed).max(0) as u64,
			self.slow_bytes.load(Ordering::Relaxed).max(0) as u64,
		)
	}

	/// The shard array's own allocation (DRAM).
	pub fn shard_array_bytes(&self) -> u64 {
		crate::meta::usable(core::mem::size_of_val(&*self.shards), core::mem::align_of::<Padded<Slot<K, V>>>())
	}

	/// The map's own bytes by node: the shard array and the fast tables in
	/// DRAM, the slow tables on the slow node. Not the `Arc` it lives in.
	pub fn structure_bytes(&self) -> crate::meta::NodeBytes {
		let (fast, slow) = self.table_bytes();

		crate::meta::NodeBytes { dram: self.shard_array_bytes() + fast, slow }
	}

	/// Test support: the bytes each table's allocation holds, asked of the
	/// tables (`HashTable::allocation_size`, rounded the way the allocator
	/// rounds it), for the accounting test to hold the counters to.
	#[cfg(test)]
	pub(crate) fn table_bytes_by_layout(&self) -> (u64, u64) {
		// hashbrown aligns a table's allocation to max(align_of::<T>(), the
		// SIMD group width): 16 with SSE2.
		let align = core::mem::align_of::<Row<K, V>>().max(16);

		self.shards.iter().fold((0, 0), |(fast, slow), shard| {
			let shard = shard.0.lock.read();
			// The fast side's counter also carries the shard's tags and access
			// bits (DRAM metadata like the fast table).
			let own = shard.tags.as_ref().map_or(0, TagFilter::bytes) + vec_bytes(&shard.touched) + vec_bytes(&shard.copy) + shard.rp_bytes() + shard.sa.as_deref().map_or(0, row_sa::SaTable::bytes) + shard.rf.as_deref().map_or(0, row_f14::F14Rows::bytes);

			// A slow table split by `SplitConfig::ctrl_dram` ([`SlowAlloc`]): its
			// control pages are DRAM, its row pages the slow node's.
			let size = shard.slow.allocation_size();
			let split = Layout::from_size_align(size, align).ok().filter(|_| size > 0).and_then(|layout| shard.slow.allocator().inner.split_at(layout));
			let (slow_in_dram, slow_on_node) = match split {
				Some(offset) => ((size.next_multiple_of(PAGE) - offset) as u64, offset as u64),
				None => (0, crate::meta::usable(size, align)),
			};

			// Buckets: the heads' array is DRAM, the tails' the slow node's.
			let (bk_heads, bk_tails) = shard.bk.array_layouts().map_or((0, 0), |(heads, tails)| (crate::meta::layout_bytes(heads) as u64, tails.map_or(0, |tails| crate::meta::layout_bytes(tails) as u64)));
			// Chunked tails: the pool's segments, on the tails' allocator.
			let (_, segments, segment) = shard.bk.chunk_census();
			let bk_tails = bk_tails + segments * crate::meta::layout_bytes(segment) as u64;

			// F14: each table's chunk array, on its table's allocator.
			let bytes = |layout: Option<Layout>| layout.map_or(0, |layout| crate::meta::layout_bytes(layout) as u64);
			let (f14_fast, f14_slow) = shard.f14.as_ref().map_or((0, 0), |pair| (bytes(pair.fast.array_layout()) + bytes(pair.slow.mirror_array_layout()), bytes(pair.slow.array_layout())));

			// 8-byte buckets: heads DRAM, the pool's segments on the slow node.
			let (b8_heads, b8_tails) = shard.b8.as_ref().map_or((0, 0), |pair| {
				let (_, segments, segment) = pair.table.chunk_census();
				(bytes(pair.table.head_array_layout()), segments * crate::meta::layout_bytes(segment) as u64)
			});

			(fast + crate::meta::usable(shard.fast.allocation_size(), align) + own + slow_in_dram + bk_heads + f14_fast + b8_heads, slow + slow_on_node + bk_tails + f14_slow + b8_tails)
		})
	}
}

/// [`TieredObjectMap::get_mut_ref`]'s handle: the shard's write guard and the
/// object. Dropping it re-files the row if the object's tier changed.
pub struct TieredRefMut<'a, K, V> {
	guard: RwLockWriteGuard<'a, Shard<K, V>>,
	key: HashedKey,
	/// The table the row was found in.
	table: Tier,
	/// The value's tier when the handle was taken.
	old: Tier,
	/// The row's object: valid while `guard` is held and neither table
	/// changes, which nothing but this handle's own drop can do.
	object: NonNull<Object<K, V>>,
	/// The shard's warm-row share when the handle was taken.
	share: u64,
	moves: &'a AtomicU64,
}

impl<K, V> Deref for TieredRefMut<'_, K, V> {
	type Target = Object<K, V>;

	#[inline]
	fn deref(&self) -> &Object<K, V> {
		// SAFETY: see the field's doc.
		unsafe { self.object.as_ref() }
	}
}

impl<K, V> DerefMut for TieredRefMut<'_, K, V> {
	#[inline]
	fn deref_mut(&mut self) -> &mut Object<K, V> {
		// SAFETY: see the field's doc; `&mut self` makes this the only borrow.
		unsafe { self.object.as_mut() }
	}
}

impl<K, V> Drop for TieredRefMut<'_, K, V> {
	fn drop(&mut self) {
		// SAFETY: see the field's doc; the pointer is not used after this.
		let new = unsafe { self.object.as_ref() }.value().tier();

		if self.guard.refile(self.key, self.table, self.old, new, self.share) {
			stat!(self.moves.fetch_add(1, Ordering::Relaxed););
		}

		#[cfg(feature = "mig_stages")]
		crate::mig_stages::mark(crate::mig_stages::REFILE);

		self.guard.maintain(self.share);

		#[cfg(feature = "mig_stages")]
		crate::mig_stages::mark(crate::mig_stages::MAINTAIN);
	}
}

// ---------------------------------------------------------------------
// The object-map traits.
// ---------------------------------------------------------------------

#[cfg(any(feature = "all_dram", feature = "key_value_pmem"))]
impl<K, V> crate::object_store::ObjectStore<K, V> for TieredObjectMap<K, V> {
	fn get_ref(&self, key: &HashedKey) -> Option<impl Deref<Target = Object<K, V>> + '_> {
		TieredObjectMap::get_ref(self, key)
	}

	fn get_mut_ref(&self, key: &HashedKey) -> Option<impl DerefMut<Target = Object<K, V>> + '_> {
		TieredObjectMap::get_mut_ref(self, key)
	}

	fn insert(&self, key: HashedKey, object: Object<K, V>) -> Option<Object<K, V>> {
		TieredObjectMap::insert(self, key, object)
	}

	fn clear_counted(&self, base_size: impl Fn(&Object<K, V>) -> ObjectSize) -> Cleared {
		TieredObjectMap::clear_counted(self, base_size)
	}

	fn len(&self) -> usize {
		TieredObjectMap::len(self)
	}

	fn for_each_value(&self, f: impl FnMut(HashedKey, Tier, ObjectSize)) {
		TieredObjectMap::for_each_value(self, f)
	}
}

impl<K, V> crate::removal::Removal<K, V> for TieredObjectMap<K, V> {
	fn take_if(&self, key: &HashedKey, pred: impl FnOnce(&Object<K, V>) -> bool) -> Option<Object<K, V>> {
		TieredObjectMap::take_if(self, key, pred)
	}

	fn take_evict(&self, key: &HashedKey) -> Option<Object<K, V>> {
		TieredObjectMap::take_evict(self, key)
	}

	/// The first key the map iterates, counted like DashMap's fallback.
	fn fallback_victim(&self, _fallbacks: &AtomicU64) -> Result<HashedKey, CacheError> {
		stat! {
			crate::ERASE_FALLBACK.fetch_add(1, Ordering::Relaxed);
			_fallbacks.fetch_add(1, Ordering::Relaxed);
		}

		self.first_key().ok_or_else(|| {
			log::error!("Object store is empty with non-zero used size");
			CacheError::Internal
		})
	}
}

impl<K, V> crate::removal::SwapValue<K, V> for TieredObjectMap<K, V> {
	fn swap_value<R>(
		&self,
		key: &HashedKey,
		expected: &TieredValue<K>,
		swap: impl FnOnce(&mut Object<K, V>) -> R,
	) -> crate::removal::Swap<R> {
		TieredObjectMap::swap_value(self, key, expected, swap)
	}
}

#[cfg(test)]
mod tests;
