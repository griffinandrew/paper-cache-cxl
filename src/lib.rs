/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 * correct
 */

#![cfg_attr(any(feature = "all_dram", feature = "key_value_pmem", feature = "eviction_stacks_pmem", feature = "merged_object_store", feature = "hybrid_cache_common"), feature(allocator_api), feature(btreemap_alloc))]

// S9: `PendingSet::read_exact_from` reads a request body straight into the
// value's uninitialized allocation through `BorrowedBuf`, so that no zero-fill
// is ever written (to CXL, for a slow value). Nightly, as the allocator API is.
#![cfg_attr(feature = "hybrid_cache_common", feature(read_buf, core_io_borrowed_buf))]

/// A STATS-ONLY update: the statements run in a `stats` build and compile to
/// nothing otherwise (the `stats` feature, off by default; FEATURE_FLAGS.md).
///
/// For a counter, gauge, peak or histogram that only the reports read --
/// `HybridStats`, the MIGSTATS and DIVERGE lines, the gate's and the
/// reconcile's counters, the served-hit split -- never for anything a
/// decision reads (the byte accounting, M, the gate's reservations, lanes,
/// word and progress marks, the migration queue's in-flight, pending and
/// flush counts, the event backlog). The field it writes stays, so every
/// getter compiles either way and reads 0 when the feature is off.
///
/// Defined before every `mod`, so every module sees it.
macro_rules! stat {
	($($body:tt)*) => {
		#[cfg(feature = "stats")]
		{
			$($body)*
		}
	};
}

/// Whether this build counts its stats-only counters (the `stats` feature).
/// Without it every such counter reads 0: `HybridStats::stats_enabled` says
/// which, so a report can print "not counted" rather than a zero.
pub const STATS_ENABLED: bool = cfg!(feature = "stats");


/// Node-0-bound jemalloc arenas as the process allocator.
///
/// Covers everything Rust allocates. It does NOT cover glibc's heap, the C
/// libraries reached through bindgen, or pthread stacks --
/// jemalloc is built `JEMALLOC_PREFIX=_rjem_` and so does not interpose
/// `malloc`. Pair with `numactl --membind=0` when the whole process must be
/// bound.
#[cfg(not(feature = "stock_jemalloc"))]
#[global_allocator]
static GLOBAL: numa_alloc::FastAlloc = numa_alloc::NumaAlloc;

#[cfg(feature = "stock_jemalloc")]
#[global_allocator]
static GLOBAL_STOCK: numa_alloc::StockAlloc = numa_alloc::StockAlloc;

pub mod numa_alloc;
#[cfg(feature = "get_stages")]
pub mod get_stages;
#[cfg(feature = "mig_stages")]
pub mod mig_stages;
#[cfg(feature = "gate_wake")]
pub mod gate_wake;

// `Hybrid` is the crate-wide PMEM allocator alias: every PMEM feature routes
// through `NODE_SLOW`-bound jemalloc arenas (`numa_alloc::SlowAlloc`).
//
// This was UMF's TBB-backed pool. Both place memory on NUMA node 1 -- the
// "PMEM" features were never using persistent-memory hardware, only far
// memory -- so the swap is an equivalent placement, not an approximation.
// jemalloc measured 16% lower SET latency and 17% lower peak RSS on
// cluster12, and TBB retained ~1.75x the memory in use without returning it.
#[cfg(any(
    feature = "key_value_pmem",
    feature = "eviction_stacks_pmem",
    feature = "segregated_value_arena",
))]
pub(crate) use crate::numa_alloc::SlowObjects as Hybrid;


mod error;
mod worker;

/// The read path's prefetch of a hit's first cache lines
/// (`THIN_PREFETCH_LINES`, `THIN_PREFETCH_FAST`). See the module doc.
mod read_path;

/// Microbenchmarks of the get and set paths, `#[ignore]`d. See the module doc.
#[cfg(all(test, feature = "hybrid_cache_common", feature = "key_value_pmem"))]
mod value_bench;

/// The v5 value representation: an entire cached value in one eight-byte
/// tagged pointer, with no refcount and no per-value allocation header. The
/// ONLY module in this crate holding unsafe value code -- see `value`.
///
/// Compiled in every configuration on purpose. A partial feature list is how
/// this tree loses test coverage silently, and the one module that owns every
/// `alloc`, `dealloc` and pointer reinterpretation for values is the last one
/// that should be skippable.
/// The cached value. Two layouts, chosen at compile time; the public surface
/// is identical, so nothing outside this module changes with the choice.
///
/// * default -- a DRAM-resident refcounted header pointing at bytes that live
///   in their own allocation, on whichever tier the policy put them.
/// * `thin_header` -- a 16-byte DRAM header holding only the count and a
///   tagged pointer, in front of one tiered item holding the length, the
///   expiry, the key and the bytes.
///
/// The default is not an accident: see `value.rs`'s "Why the bytes are a
/// SECOND allocation" for the measurements that chose it.
#[cfg(not(feature = "thin_header"))]
#[path = "value.rs"]
pub mod value;

// Under `stock_jemalloc` the global allocator is not `NumaAlloc`, so the fast
// pool would read ZERO while the slow one still worked -- a green build with
// the measurement silently disabled on exactly the tier being bounded.
#[cfg(all(feature = "measured_accounting", feature = "stock_jemalloc"))]
compile_error!(
	"measured_accounting requires the NUMA allocator; under stock_jemalloc the \
	 fast-pool counter would silently read zero"
);

#[cfg(feature = "thin_header")]
#[path = "value_thin.rs"]
pub mod value;

/// Byte-string keys, borrowed: `PaperCache`'s `*_borrowed` methods take the
/// key as `&[u8]`, for a cache keyed by `Box<[u8]>`, `Vec<u8>` or `String`.
mod key_bytes;

/// SCRATCH (bp-promoload, ntc): streaming-store copies into the slow tier (`PAPER_NT_DEMOTE`, `PAPER_NT_SET`,
/// `PAPER_NT_MIN`). See the module.
pub(crate) mod nt_copy;

pub use crate::key_bytes::KeyBytes;

/// `paper_cache::TieredValue`, alongside `paper_cache::TieredBuffer`.
pub use crate::value::TieredValue;

/// The two non-hybrid cache SHAPES. Since v5 both store a `TieredValue`; the
/// marker only says which tier `set()` allocates in -- see `value::ValueShape`.
pub use crate::value::{BufferDRAM, BufferPMEM};

mod object;
mod policy;
mod status;
mod flat_gate;

/// M, the bytes the cache's own DRAM metadata structures hold -- the object
/// map's, the policy stack's and the value headers' -- counted from the
/// structures (S5a). Public for its unit helpers (`usable`, `vec_bytes`) and
/// for `DramMetadata`; see the module doc.
pub mod meta;

#[cfg(feature = "hybrid_cache_common")]
pub use crate::meta::DramMetadata;

/// S5: the admission path of a tiered cache's set -- the size checks, the
/// metadata cap, structural slow placement (B1), the byte gate that holds a
/// fast set to the tier's budget (B2) -- and the figures it reads.
#[cfg(feature = "hybrid_cache_common")]
pub mod gate;

// SCRATCH (bp-promoload, lx): the total-size throttle and the eviction-call cap (off unless asked for).
mod total_gate;

// SCRATCH (bp-promoload, rg): the lossy read rings (off unless PAPER_READ_RING is set).
#[cfg(feature = "hybrid_cache_common")]
pub(crate) mod read_ring;

#[cfg(feature = "hybrid_cache_common")]
pub use crate::gate::{GateConfig, GateMode, GateState, MetadataModel, MetadataOverflow, OnStall, PromotionGate};

/// S9: a set admitted before its value is read -- `PaperCache::reserve_set`,
/// the permit it returns, the value's allocation the permit hands out to be
/// written in place, and the live-setter count a server feeds the gate.
#[cfg(feature = "hybrid_cache_common")]
pub mod permit;

#[cfg(feature = "hybrid_cache_common")]
pub use crate::permit::{PendingSet, SetPermit, SetterGuard};

// Shared object-map storage-backend abstraction and value-buffer
// abstraction (see each module's doc comment) -- used by the generic
// `impl<K, V, S> PaperCache<K, V, S>` blocks below to replace what used to
// be one impl block per (object-map shape, value-buffer type) combination.
#[cfg(any(feature = "all_dram", feature = "key_value_pmem"))]
mod object_store;

// What `erase` removes an object with, per object map (the DashMap's and the merged store's).
mod removal;
use crate::removal::Removal;

// What differs between the flat and the tiered cache on the read side: the hooks the shared
// `impl<K, V, S> PaperCache<K, V, S>` below calls through its value shape.
#[cfg(any(feature = "all_dram", feature = "key_value_pmem", feature = "hybrid_cache_common"))]
mod cache_shape;

/// Object map, recency order and tier placement in ONE structure.
///
/// Gated, which it was not originally. Compiled unconditionally, a syntax error
/// in this module broke EVERY configuration -- including builds that do not use
/// it at all. That is not hypothetical: a refactor of this file took out an
/// unrelated `lru_compact_hybrid_cache` build mid-flight. Nothing outside the
/// feature references it, so there was never a reason for it to be reachable
/// from a build that has the feature off.
#[cfg(feature = "merged_object_store")]
pub mod merged_store;

/// The per-tier object map (`tiered_object_map`): each shard holds a DRAM table
/// for the keys whose values are fast and a slow-tier table for the rest. See
/// the module doc.
#[cfg(feature = "tiered_object_map")]
pub mod tiered_object_map;

// SCRATCH (bp-promoload, sl): sampled LRU (off unless PAPER_SAMPLED=1).
pub mod sampled;

// SCRATCH (bp-promoload, wf): fixed placement + policy-worker eviction (off unless PAPER_WORKER_FIXED=1).
#[cfg(feature = "hybrid_cache_common")]
pub mod worker_fixed;

// SCRATCH (bp-promoload, puf): promote until full (off unless PAPER_PUF=1, with the fixed mode and no fast tier).
#[cfg(feature = "hybrid_cache_common")]
pub mod puf;

// SCRATCH (bp-promoload, pu2): exact LRU with promotion on the second hit, Linux's active/inactive lists over the
// hybrid LRU stack (off unless PAPER_LRU_AI=1).
pub mod lru_ai;
// SCRATCH (bp-promoload, ict): the inclusive copy tier (off unless PAPER_ICT=1, with the fixed mode, no fast tier, the
// index on CXL and a DRAM copy table).
#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
pub mod ict;
// SCRATCH (bp-promoload, rtp phase 2): stack-driven row movers (off unless SPLIT_ROW_POLICY=stack).
#[allow(dead_code)]
pub(crate) mod row_mover;
// SCRATCH (bp-promoload, bw): a bandwidth budget for migration copies (PAPER_MIG_BW_MBPS).
pub mod mig_bw;

// SCRATCH (bp-promoload, ldg): the promotion ledger (off unless PAPER_LEDGER=1, with sampled static promotions).
pub mod ledger;

// SCRATCH (bp-promoload, ldg2): the ledger's cost modes (PAPER_LEDGER_COST) and victim comparison (PAPER_LEDGER_VICTIM).
pub mod ledger_cost;
pub mod ledger_victim;
// SCRATCH (bp-promoload, dn): density-based demotion (`PAPER_DENSITY_DEMOTE=1`).
pub mod dens;
// SCRATCH (bp-promoload, sw): the switchback guard (`PAPER_SWITCHBACK=1`).
pub mod swb;
// SCRATCH (bp-promoload, st): the SET path's and demotion's step timers (`get_stages`).
#[cfg(feature = "get_stages")]
pub mod set_stages;

// SCRATCH (bp-promoload, lct): time-based tiering on a logical clock (off unless PAPER_LCT=1 or PAPER_LCT_STATS=1).
pub mod lct;
// lcb: a promotions-only band for fixed placement (PAPER_BAND_SET_FRAC, PAPER_BAND_BG_DEMOTE; off by default).
pub mod band;

// SCRATCH (bp-promoload, mr): sampled tiering's room off the set path.
#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
pub(crate) mod sampled_room;

// SCRATCH (bp-promoload, epr): periodic re-placement over static placement (off unless PAPER_EPOCH=1).
pub mod epoch;

#[cfg(all(feature = "tiered_object_map", feature = "merged_object_store"))]
compile_error!("tiered_object_map and merged_object_store are two different object maps: enable one");

#[cfg(all(feature = "tiered_object_map", not(feature = "hybrid_cache_common")))]
compile_error!("tiered_object_map needs a tiered build: enable a *_hybrid_cache feature with it");

#[cfg(any(feature = "all_dram", feature = "key_value_pmem"))]
use crate::object_store::ObjectStore;
#[cfg(any(feature = "all_dram", feature = "key_value_pmem", feature = "hybrid_cache_common"))]
use crate::cache_shape::CacheShape;
#[cfg(any(feature = "all_dram", feature = "key_value_pmem"))]
use crate::value::ValueShape;

// Shared tier-size unit type (bytes/Mb/Gb), used by every hybrid design so
// none of them has to depend on any of the others for it.
#[cfg(feature = "hybrid_cache_common")]
mod size;

#[cfg(feature = "hybrid_cache_common")]
pub use crate::size::CacheTierSize;

// Shared value type for every hybrid design: `paper_cache::TieredBuffer`.
// The per-design `<design>_hybrid_cache` shim modules that used to re-export
// it are gone, along with the designs they named.
#[cfg(feature = "hybrid_cache_common")]
mod tiered_buffer;

#[cfg(feature = "hybrid_cache_common")]
pub use crate::tiered_buffer::TieredBuffer;

// Design-neutral view of whichever hybrid design a cache is running. The only
// stats accessor: the per-design `<design>_hybrid_stats()` methods and the
// `<Design>HybridStats` aliases are gone. See `hybrid_stats.rs`'s module doc.
#[cfg(feature = "hybrid_cache_common")]
mod hybrid_stats;

#[cfg(feature = "hybrid_cache_common")]
pub use crate::hybrid_stats::HybridStats;

// PHYS_FAST -- the bytes physically allocated in the fast tier's value pool,
// charged and refunded by the value constructors and destructors -- and the
// count of live tiered caches it is meaningful under. Public so a harness or
// a test can read it directly; see `phys.rs`'s module doc.
#[cfg(feature = "hybrid_cache_common")]
pub mod phys;

// Re-exported so `PaperCache::tier_of`'s return type is nameable by callers
// without reaching into the private `worker` module tree directly.
//
// Unconditional, where it used to be gated on `hybrid_cache_common`:
// `value::TieredValue::tier()` is `pub`, is compiled in every configuration,
// and returns this type, so it must be publicly nameable in every
// configuration too.
pub use crate::worker::Tier;

// The one thing that still differs per design on the `set()` path: which tier
// a value is built in. A runtime `match` over the cache's `PaperPolicy` -- see
// `hybrid_policy.rs`'s module doc.
#[cfg(feature = "hybrid_cache_common")]
mod hybrid_policy;

use std::{
	sync::{
		Arc,
		atomic::AtomicU64,
	},
	hash::{
		Hash,
		RandomState,
		BuildHasher,
		BuildHasherDefault,
	},
};

#[cfg(not(any(feature = "merged_object_store", feature = "tiered_object_map")))]
use dashmap::DashMap;

use typesize::TypeSize;
use nohash_hasher::NoHashHasher;
use log::info;

/// INSTRUMENTATION: times the eviction loop fell back to evicting a random
/// object because the policy stack had no candidate. That path drops the
/// object from the map WITHOUT removing it from the stack. The PROCESS-WIDE
/// total, over every cache; each cache's own count is in its statistics
/// (`HybridStats::erase_fallbacks`, and the DIVERGE line's `fallback`).
pub static ERASE_FALLBACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);



use kwik::{
	fmt,
	math::set::Multiset,
};

use crate::{
	status::{AtomicStatus, Status},
	object::{
		Object,
		ObjectSize,
		overhead::OverheadManager,
	},
	worker::{
		WorkerEvent,
		WorkerFanout,
		WorkerHandles,
	},
};

pub use crate::{
	error::CacheError,
	policy::PaperPolicy,
};

pub type CacheSize = u64;
pub type AtomicCacheSize = AtomicU64;


/// Serialises every test that reads a process-global counter as a delta.
///
/// `PENDING_DEMOTE` and the allocator-routing counters are process-global, and
/// cargo runs tests in parallel by default, so a test that samples one, does an
/// operation, and asserts the difference is racing every other test that
/// touches the same counter. `PENDING_DEMOTE` and a value-free counter (since
/// removed) were both observed failing that way in a six-run sweep -- two
/// flakes in six, on tests that are individually correct.
///
/// One lock rather than one per module, because the races are BETWEEN modules:
/// a value dropped by a `value` test moves the counter an `object` test is
/// asserting on. Poisoning is ignored -- a panic in one such test must not
/// convert every other one into a failure that hides it.
#[cfg(test)]
pub(crate) fn global_counter_lock() -> std::sync::MutexGuard<'static, ()> {
	static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

	LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub type HashedKey = u64;
pub type NoHasher = BuildHasherDefault<NoHashHasher<HashedKey>>;



// Both tiers are allocated by `numa_alloc` (src/numa_alloc.rs): node-0-bound
// jemalloc arenas back the fast tier and the process allocator, `NODE_SLOW`-bound
// arenas back `Hybrid`/`TieredBuffer::Slow`. This replaced a jemalloc pool per
// node, which held ~1.75x the memory in use and would not return it; see the
// numa_alloc module doc for the placement guarantee and its failure modes.

/// Samples jemalloc's internal accounting, for diagnosing where resident
/// memory goes relative to what the cache thinks it holds.
///
/// Returns `None` unless the process actually links jemalloc
/// (`numa_jemalloc`) and it was built with stats support.
///
/// The three ratios this exposes decompose resident memory into its causes,
/// which `used_size` alone cannot distinguish:
///
/// - `allocated` -- bytes the application asked for and still holds.
/// - `active` / `allocated` -- **external fragmentation**: pages in slabs that
///   hold at least one live allocation. A slab cannot be released while any
///   object in it is live, so under high churn this rises even though live
///   bytes are flat.
/// - `resident` / `active` -- pages the allocator has not yet returned to the
///   OS (dirty/muzzy, subject to decay).
/// - `retained` -- address space mapped but madvised away; costs no RSS.
///
/// `stats_print:true` via `_RJEM_MALLOC_CONF` cannot answer this: it runs from
/// jemalloc's atexit handler, by which point the cache has been dropped and
/// `allocated` has fallen to a few MB. This can be called at peak.
///
/// A second line, `numa_alloc::tcache_report`'s `TCACHE ...`, gives the
/// effective `tcache_max` and the allocator knobs as read
/// (`ALLOC_NATURAL_ALIGN`, `SLOW_TCACHE`), so a run log says which it ran.
#[cfg(feature = "numa_jemalloc")]
pub fn jemalloc_stats() -> Option<String> {
	unsafe extern "C" {
		#[link_name = "_rjem_mallctl"]
		fn mallctl(
			name: *const std::os::raw::c_char,
			oldp: *mut std::ffi::c_void,
			oldlenp: *mut usize,
			newp: *mut std::ffi::c_void,
			newlen: usize,
		) -> std::os::raw::c_int;
	}

	// jemalloc's stats are cached; advancing `epoch` refreshes them.
	unsafe {
		let mut epoch: u64 = 1;
		let mut epoch_len = std::mem::size_of::<u64>();

		mallctl(
			c"epoch".as_ptr(),
			(&raw mut epoch).cast(),
			&raw mut epoch_len,
			(&raw mut epoch).cast(),
			std::mem::size_of::<u64>(),
		);
	}

	fn read(name: &std::ffi::CStr) -> Option<usize> {
		let mut value: usize = 0;
		let mut len = std::mem::size_of::<usize>();

		let rc = unsafe {
			mallctl(
				name.as_ptr(),
				(&raw mut value).cast(),
				&raw mut len,
				std::ptr::null_mut(),
				0,
			)
		};

		(rc == 0).then_some(value)
	}

	let allocated = read(c"stats.allocated")?;
	let active = read(c"stats.active")?;
	let resident = read(c"stats.resident")?;
	let mapped = read(c"stats.mapped")?;
	let retained = read(c"stats.retained")?;

	let ratio = |numerator: usize, denominator: usize| {
		if denominator == 0 { 0.0 } else { numerator as f64 / denominator as f64 }
	};

	Some(format!(
		"JEMALLOC allocated={allocated} active={active} resident={resident} \
mapped={mapped} retained={retained} \
active/allocated={:.4} resident/active={:.4} resident/allocated={:.4}\n{}",
		ratio(active, allocated),
		ratio(resident, active),
		ratio(resident, allocated),
		numa_alloc::tcache_report(),
	))
}

/// Not linking jemalloc: nothing to sample.
#[cfg(not(feature = "numa_jemalloc"))]
pub fn jemalloc_stats() -> Option<String> {
	None
}





#[cfg(not(any(feature = "merged_object_store", feature = "tiered_object_map")))]
pub type ObjectMapRef<K, V> = Arc<DashMap<HashedKey, Object<K, V>, NoHasher>>;

/// One map per tier per shard -- see `tiered_object_map`.
#[cfg(feature = "tiered_object_map")]
pub type ObjectMapRef<K, V> = Arc<crate::tiered_object_map::TieredObjectMap<K, V>>;

/// Object map and LRU eviction order in ONE structure -- see `merged_store`.
/// Measured 208 B/object against the split design's 280.
#[cfg(feature = "merged_object_store")]
pub type ObjectMapRef<K, V> = Arc<crate::merged_store::MergedStore<K, V>>;


pub type StatusRef = Arc<AtomicStatus>;
pub type OverheadManagerRef = Arc<OverheadManager>;


pub struct PaperCache<K, V, S = RandomState> {
	objects: ObjectMapRef<K, V>,
	status: StatusRef,

	/// Routes each `WorkerEvent` to the background workers that consume it,
	/// inline on the calling thread -- see `WorkerFanout` for why this is not
	/// a thread of its own.
	workers: Arc<WorkerFanout>,
	/// Join handles for every background thread spawned on this cache's
	/// behalf (`PolicyWorker`/`TtlWorker`). `Drop` sends `WorkerEvent::Shutdown`
	/// through `workers`
	/// and then joins these, so that by the time a `PaperCache` has finished
	/// dropping, none of its background threads are still running --
	/// closing the real race this fixes: before this existed, no worker
	/// thread was ever joined at all, so a `PaperCache` being dropped (or a
	/// process exiting without explicitly dropping one) could leave a
	/// `PolicyWorker` thread genuinely still executing, mid-allocation,
	/// concurrently with the global allocator's own process-exit teardown
	/// -- confirmed directly via a real SIGSEGV inside a jemalloc pool's
	/// allocations, racing that pool's own teardown.
	worker_handles: WorkerHandles,
	overhead_manager: OverheadManagerRef,

	/// SCRATCH (bp-promoload, sl): sampled LRU's promotion queue, spawned at the first slow hit.
	#[cfg(feature = "hybrid_cache_common")]
	sampled_promoter: std::sync::OnceLock<crate::worker::MigrationQueue>,

	/// SCRATCH (bp-promoload, mr): sampled tiering's background threads (`crate::sampled_room`), started once.
	#[cfg(feature = "hybrid_cache_common")]
	sampled_bg: std::sync::OnceLock<()>,

	hasher: S,
}

impl<K, V, S> PaperCache<K, V, S> {
	/// Turns the flat byte gate (`crate::flat_gate`) on or off at run time:
	/// on, a flat `set` waits until its bytes fit under the maximum size; off
	/// (the default unless `PAPER_FLAT_GATE=1`) it never waits, and turning it
	/// off releases every waiter. A tiered `set` is held by its own gate
	/// (`crate::gate`) and never by this one.
	pub fn set_flat_gate(&self, on: bool) {
		self.status.flat_gate().set_on(on);
	}

	/// The flat byte gate's counters as one line: `FLATGATE on=.. waits=..
	/// wait_ns_total=.. wait_ns_max=.. stalls=.. used_max=..`, or `FLATGATE
	/// off` if it was never on.
	pub fn flat_gate_stats(&self) -> String {
		self.status.flat_gate().line()
	}
}

impl<K, V, S> Drop for PaperCache<K, V, S> {
	fn drop(&mut self) {
		// Best-effort: if a worker thread already exited on its own for some
		// other reason, its channel is already disconnected; `send` returning
		// `Err` here just means there's nothing left to signal, not a bug.
		let _ = self.workers.send(WorkerEvent::Shutdown);

		for handle in self.worker_handles.drain(..) {
			// A worker thread's own `Err`/panic is already logged from
			// inside `run()` (or by the default panic hook); nothing
			// further to do with the join result here beyond waiting for
			// it, which is this loop's entire purpose.
			let _ = handle.join();
		}

		// The object map goes next, in the compiler-generated field drops
		// after this body returns, and every object it holds defers its
		// value's free. Advancing the epoch here first retires whatever the
		// workers left behind, so that the last flush -- from a thread with
		// no pins outstanding, all workers joined -- has the best chance of
		// actually running the deferrals rather than parking them in a bag
		// that nothing will ever drain again.
	}
}




//////////////////////////////////////////////////////////
/// 
/// 

/// What every constructor ends in: the struct, from the parts it built.
#[cfg(any(feature = "all_dram", feature = "key_value_pmem", feature = "hybrid_cache_common"))]
impl<K, V, S> PaperCache<K, V, S> {
	fn assemble(
		objects: ObjectMapRef<K, V>,
		status: StatusRef,
		overhead_manager: OverheadManagerRef,
		(worker_fanout, worker_handles): (WorkerFanout, WorkerHandles),
		hasher: S,
	) -> Self {
		PaperCache {
			objects,
			status,

			workers: Arc::new(worker_fanout),
			worker_handles,
			overhead_manager,

			#[cfg(feature = "hybrid_cache_common")]
			sampled_promoter: std::sync::OnceLock::new(),
			#[cfg(feature = "hybrid_cache_common")]
			sampled_bg: std::sync::OnceLock::new(),

			hasher,
		}
	}
}

// ---------------------------------------------------------------------
// The read side, written once. The flat cache (`V` a `ValueShape`: `all_dram`,
// `key_value_pmem`) and the tiered one (`V` = `TieredBuffer`) run the same
// bodies over whichever object map the build selects; `CacheShape` carries
// the two places they differ (a hit served from a tier is counted by the
// tiered cache; a resize is checked against the queue budgets of the
// policies it can run).
// ---------------------------------------------------------------------
#[cfg(any(feature = "all_dram", feature = "key_value_pmem", feature = "hybrid_cache_common"))]
impl<K, V, S> PaperCache<K, V, S>
where
	K: 'static + Eq + Hash + TypeSize + Clone + Send + Sync,
	V: CacheShape,
	S: Default + Clone + BuildHasher + Send + Sync + 'static,
{

	/// Returns the current cache version.
	///
	/// # Examples
	/// ```
	/// use paper_cache::{BufferDRAM, PaperCache, PaperPolicy};
	///
	/// let mut cache = PaperCache::<u32, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact
	/// ).unwrap();
	///
	/// assert_eq!(cache.version(), env!("CARGO_PKG_VERSION"));
	/// ```
	#[must_use]
	pub fn version(&self) -> String {
		env!("CARGO_PKG_VERSION").to_owned()
	}

	/// Returns the current statistics.
	///
	/// # Examples
	/// ```
	/// use paper_cache::{BufferDRAM, PaperCache, PaperPolicy};
	///
	/// let mut cache = PaperCache::<u32, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	/// ).unwrap();
	///
	/// cache.set(0, &[0], None);
	///
	/// let status = cache.status().unwrap();
	/// assert!(status.used_size() > 0);
	/// ```
	pub fn status(&self) -> Result<Status, CacheError> {
		self.status.try_to_status()
	}


	/// Gets the value associated with the supplied key.
	/// If the key was not found in the cache, returns a [`CacheError`].
	///
	/// # Examples
	/// ```
	/// use paper_cache::{BufferDRAM, PaperCache, PaperPolicy};
	///
	/// let mut cache = PaperCache::<u32, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	/// ).unwrap();
	///
	/// cache.set(0, &[0], None);
	///
	/// // Getting a key which exists in the cache will return the associated value.
	/// assert!(cache.get(&0).is_ok());
	/// // Getting a key which does not exist in the cache will return a CacheError.
	/// assert!(cache.get(&1).is_err());
	/// ```
	///
	/// The object-map guard is deliberately released *before* the value bytes
	/// are copied out, so the shard lock is only held for the lookup and the
	/// validation, not for the copy -- at this crate's real object sizes (~16 KB
	/// average on the benchmark traces) by far the expensive part, and a slow-tier
	/// read whenever the object is slow-tier resident. `PolicyWorker::
	/// apply_tier_migrations` takes a *write* guard on the same shards to move
	/// bytes between tiers: holding a read guard across the copy would stall it
	/// (and the readers queued behind it), which shows up as GET tail latency
	/// rather than a uniform slowdown. Releasing early means a concurrent
	/// migration or eviction can retire the object while the copy is in flight,
	/// which is correct, not a race: the handle owns a strong reference, so a
	/// writer that unpublishes this value decrements a count that is not yet zero
	/// and frees nothing, and the caller gets a snapshot that was live at the
	/// moment of the lookup.
	pub fn get(&self, key: &K) -> Result<Vec<u8>, CacheError> {
		self.get_hashed(self.hash_key(key), |object| object.key_matches(key))
	}

	/// ict: the GET paths' lookup: with the inclusive copy tier on (`crate::ict`), the key's DRAM copy if it has one,
	/// else its row; otherwise exactly the map's `get_ref`.
	#[inline(always)]
	fn read_ref(&self, hashed_key: &HashedKey) -> Option<impl std::ops::Deref<Target = Object<K, V>> + '_> {
		#[cfg(feature = "tiered_object_map")]
		{
			self.objects.get_read_ref(hashed_key)
		}

		#[cfg(not(feature = "tiered_object_map"))]
		{
			self.objects.get_ref(hashed_key)
		}
	}

	/// `get` once the key is hashed, with `matches` the comparison of the
	/// object found at the hash against the key: the one body behind `get` and
	/// `get_borrowed`.
	fn get_hashed(
		&self,
		hashed_key: HashedKey,
		matches: impl Fn(&Object<K, V>) -> bool,
	) -> Result<Vec<u8>, CacheError> {
		// Take the value handle under the shard guard, release the guard, and
		// only then copy. The prefetch (`crate::read_path`) is issued from the
		// DRAM header before the checks read the first line it fetches.
		let knobs = crate::read_path::knobs();

		// ctn: PAPER_GET_UNDER_LOCK=1 -- copy the value while the shard read guard is held, with no reference-count
		// bump and drop: every path that removes, replaces or moves an object takes the shard's write lock, so the
		// map's own reference keeps the object alive for as long as the guard is held, and the bytes are immutable.
		if crate::read_path::under_lock() && !crate::sampled::on() {
			// puf: the promotion this hit makes (`crate::puf`), once the guard is gone.
			#[cfg(feature = "hybrid_cache_common")]
			let mut puf_charge: Option<u64> = None;

			// ict: whether this hit asks for a copy (`crate::ict`), queued once the guard is gone.
			#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
			let mut ict_fill = false;

			let (served, result) = match self.read_ref(&hashed_key) {
				Some(object) => {
					object.value().prefetch(knobs);

					match matches(&*object) && !object.is_expired() {
						true => {
							let value = object.value();
							let tier = value.tier();

							#[cfg(feature = "get_stages")]
							crate::get_stages::mark(crate::get_stages::CHECK);

							self.status.incr_hits();
							V::hit_served(&self.status, tier);

							// puf: a slow hit marks the item, and its second promotes (`crate::puf`).
							#[cfg(feature = "hybrid_cache_common")]
							if tier == Tier::Slow && crate::puf::on_slow_hit(|| value.mark_slow_hit()) {
								puf_charge = Some(value.fast_charge());
							}

							// ict: the hit's tier counted; a slow hit marks the item, and its second asks for a copy.
							#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
							{
								ict_fill = crate::ict::on_hit(tier, || value.mark_slow_hit());
							}

							(Some(tier), Ok(value.bytes().to_vec()))
						},

						false => (None, Err(CacheError::KeyNotFound)),
					}
				},

				None => (None, Err(CacheError::KeyNotFound)),
			};

			if result.is_err() {
				#[cfg(feature = "get_stages")]
				crate::get_stages::mark(crate::get_stages::CHECK);

				self.status.incr_misses();
			}

			#[cfg(feature = "get_stages")]
			crate::get_stages::mark(crate::get_stages::COPY);

			self.send_get(hashed_key, served)?;

			#[cfg(feature = "get_stages")]
			{
				crate::get_stages::mark(crate::get_stages::EVENT);
				crate::get_stages::finish(served);
			}

			#[cfg(feature = "hybrid_cache_common")]
			if let Some(charge) = puf_charge {
				self.puf_promote(hashed_key, charge);
			}

			#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
			if ict_fill {
				self.ict_promote(hashed_key);
			}

			return result;
		}

		let snapshot = match self.read_ref(&hashed_key) {
			Some(object) => {
				object.value().prefetch(knobs);

				match matches(&*object) && !object.is_expired() {
					true => Some(object.snapshot()),
					false => None,
				}
			},

			None => None,
		};

		#[cfg(feature = "get_stages")]
		crate::get_stages::mark(crate::get_stages::CHECK);

		// The tier the hit is served from -- the snapshot's tag -- or `None`
		// on a miss: the policy worker's heal needs it (`WorkerEvent::Get`).
		let served = snapshot.as_ref().map(|value| value.tier());

		// sl: a hit's access stamp (`crate::sampled`), on the count's line the snapshot just wrote.
		if crate::sampled::on() {
			if let Some(value) = &snapshot {
				let prev = value.stamp();

				crate::sampled::set_prev(prev);

				// ldg: the hit value's length, for the promotion ledger's size class (`crate::ledger`).
				if crate::ledger::on() {
					crate::ledger::set_len(value.len());
				}

				// epr: periodic re-placement (`crate::epoch`): the read counter, and a candidate push.
				if crate::epoch::on() {
					let (stamp, push) = crate::epoch::hit(prev, value.len(), served == Some(Tier::Slow));

					value.touch(stamp);

					if push {
						crate::epoch::push_candidate(hashed_key);
					}
				} else {
					value.touch(crate::sampled::hit_stamp(prev, crate::sampled::now(), served == Some(Tier::Slow)));
				}
			}
		}

		// puf: promote until full (`crate::puf`): a slow hit marks the item, and its second promotes -- after the copy.
		#[cfg(feature = "hybrid_cache_common")]
		let puf_charge = match (&snapshot, served) {
			(Some(value), Some(Tier::Slow)) if crate::puf::on_slow_hit(|| value.mark_slow_hit()) => Some(value.fast_charge()),
			_ => None,
		};

		// ict: the inclusive copy tier (`crate::ict`): the hit's tier counted; a slow hit marks the item, and its second
		// asks for a copy -- queued after the copy.
		#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
		let ict_fill = match (&snapshot, served) {
			(Some(value), Some(tier)) => crate::ict::on_hit(tier, || value.mark_slow_hit()),
			_ => false,
		};

		let result = match snapshot {
			Some(value) => {
				self.status.incr_hits();
				// The tier the copy below reads from: the snapshot's tag.
				V::hit_served(&self.status, value.tier());
				Ok(value.bytes().to_vec())
			},

			None => {
				self.status.incr_misses();
				Err(CacheError::KeyNotFound)
			},
		};


		#[cfg(feature = "get_stages")]
		crate::get_stages::mark(crate::get_stages::COPY);

		self.send_get(hashed_key, served)?;

		#[cfg(feature = "get_stages")]
		{
			crate::get_stages::mark(crate::get_stages::EVENT);
			crate::get_stages::finish(served);
		}

		#[cfg(feature = "hybrid_cache_common")]
		if let Some(charge) = puf_charge {
			self.puf_promote(hashed_key, charge);
		}

		#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
		if ict_fill {
			self.ict_promote(hashed_key);
		}

		result
	}

	/// Diagnostic twin of [`Self::get`] that copies a hit into a caller-owned
	/// buffer instead of allocating a fresh `Vec` per call.
	///
	/// `get()` fuses two independent costs: locating and reading the value --
	/// which is what a tiering design changes -- and allocating the buffer to
	/// return it in, which is what the allocator configuration changes. Measured
	/// on Twitter cluster13 (2026-08-28) the second term dominated the first at
	/// the median, because the median value is 123 B while the mean is 4.9 KB.
	/// Comparing two cache designs through `get()` therefore compares their
	/// allocator behaviour as much as their cache behaviour; this method exists
	/// to measure them apart. See the `segregated_value_arena` feature.
	pub fn get_into(&self, key: &K, out: &mut Vec<u8>) -> Result<(), CacheError> {
		self.get_into_hashed(self.hash_key(key), |object| object.key_matches(key), out)
	}

	/// `get_into` once the key is hashed (see `get_hashed`).
	fn get_into_hashed(
		&self,
		hashed_key: HashedKey,
		matches: impl Fn(&Object<K, V>) -> bool,
		out: &mut Vec<u8>,
	) -> Result<(), CacheError> {
		let knobs = crate::read_path::knobs();

		let snapshot = match self.read_ref(&hashed_key) {
			Some(object) => {
				object.value().prefetch(knobs);

				match matches(&*object) && !object.is_expired() {
					true => Some(object.snapshot()),
					false => None,
				}
			},

			None => None,
		};

		#[cfg(feature = "get_stages")]
		crate::get_stages::mark(crate::get_stages::CHECK);

		// The tier the hit is served from -- the snapshot's tag -- or `None`
		// on a miss: the policy worker's heal needs it (`WorkerEvent::Get`).
		let served = snapshot.as_ref().map(|value| value.tier());

		// sl: a hit's access stamp (`crate::sampled`), on the count's line the snapshot just wrote.
		if crate::sampled::on() {
			if let Some(value) = &snapshot {
				let prev = value.stamp();

				crate::sampled::set_prev(prev);

				// ldg: the hit value's length, for the promotion ledger's size class (`crate::ledger`).
				if crate::ledger::on() {
					crate::ledger::set_len(value.len());
				}

				// epr: periodic re-placement (`crate::epoch`): the read counter, and a candidate push.
				if crate::epoch::on() {
					let (stamp, push) = crate::epoch::hit(prev, value.len(), served == Some(Tier::Slow));

					value.touch(stamp);

					if push {
						crate::epoch::push_candidate(hashed_key);
					}
				} else {
					value.touch(crate::sampled::hit_stamp(prev, crate::sampled::now(), served == Some(Tier::Slow)));
				}
			}
		}

		// puf: promote until full (`crate::puf`): a slow hit marks the item, and its second promotes -- after the copy.
		#[cfg(feature = "hybrid_cache_common")]
		let puf_charge = match (&snapshot, served) {
			(Some(value), Some(Tier::Slow)) if crate::puf::on_slow_hit(|| value.mark_slow_hit()) => Some(value.fast_charge()),
			_ => None,
		};

		// ict: the inclusive copy tier (`crate::ict`): the hit's tier counted; a slow hit marks the item, and its second
		// asks for a copy -- queued after the copy.
		#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
		let ict_fill = match (&snapshot, served) {
			(Some(value), Some(tier)) => crate::ict::on_hit(tier, || value.mark_slow_hit()),
			_ => false,
		};

		let result = match snapshot {
			Some(value) => {
				self.status.incr_hits();
				V::hit_served(&self.status, value.tier());
				out.clear();
				out.extend_from_slice(value.bytes());
				Ok(())
			},

			None => {
				self.status.incr_misses();
				Err(CacheError::KeyNotFound)
			},
		};

		#[cfg(feature = "get_stages")]
		crate::get_stages::mark(crate::get_stages::COPY);

		self.send_get(hashed_key, served)?;

		#[cfg(feature = "get_stages")]
		{
			crate::get_stages::mark(crate::get_stages::EVENT);
			crate::get_stages::finish(served);
		}

		#[cfg(feature = "hybrid_cache_common")]
		if let Some(charge) = puf_charge {
			self.puf_promote(hashed_key, charge);
		}

		#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
		if ict_fill {
			self.ict_promote(hashed_key);
		}

		result
	}


	/// Deletes the object associated with the supplied key in the cache.
	/// Returns a [`CacheError`] if the key was not found in the cache.
	///
	/// # Examples
	/// ```
	/// use paper_cache::{BufferDRAM, PaperCache, PaperPolicy};
	///
	/// let mut cache = PaperCache::<u32, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	/// ).unwrap();
	///
	/// cache.set(0, &[0], None);
	/// assert!(cache.del(&0).is_ok());
	///
	/// // Deleting a key which does not exist in the cache will return a CacheError.
	/// assert!(cache.del(&1).is_err());
	/// ```
	pub fn del(&self, key: &K) -> Result<(), CacheError> {
		self.del_hashed(self.hash_key(key), |object| object.key_matches(key))
	}

	/// `del` once the key is hashed: removes the object at the hash if `matches`
	/// holds of it -- the check and the removal under one lock, as
	/// `EraseKey::Original` does -- and takes it off the status.
	fn del_hashed(
		&self,
		hashed_key: HashedKey,
		matches: impl FnOnce(&Object<K, V>) -> bool,
	) -> Result<(), CacheError> {
		let taken = Removal::take_if(&*self.objects, &hashed_key, matches);

		let (removed_hashed_key, object, _) =
			erased(&self.status, &self.overhead_manager, hashed_key, taken)?;

		self.status.incr_dels();
		self.broadcast(WorkerEvent::Del(removed_hashed_key, object.expiry()))?;

		Ok(())
	}

	/// Checks if an object with the supplied key exists in the cache without
	/// altering any of the cache's internal queues.
	///
	/// # Examples
	/// ```
	/// use paper_cache::{BufferDRAM, PaperCache, PaperPolicy};
	///
	/// let mut cache = PaperCache::<u32, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	/// ).unwrap();
	///
	/// cache.set(0, &[0], None);
	///
	/// assert!(cache.has(&0));
	/// assert!(!cache.has(&1));
	/// ```
	pub fn has(&self, key: &K) -> bool {
		self.has_hashed(self.hash_key(key), |object| object.key_matches(key))
	}

	/// `has` once the key is hashed (see `get_hashed`).
	fn has_hashed(&self, hashed_key: HashedKey, matches: impl Fn(&Object<K, V>) -> bool) -> bool {
		// No epoch pin, deliberately -- unlike `get`/`get_into`/`peek`. This
		// reads the key, the expiry, the length and the tag bit, never the
		// value's bytes, and the shard guard it holds while doing so keeps the
		// object -- and through its handle everything those live in -- alive.
		// A pin would protect nothing that is read here. (Under `thin_header`
		// the first three are in the tiered item: one remote cache line for a
		// slow object.)
		self.objects
			.get_ref(&hashed_key)
			.is_some_and(|object| matches(&*object) && !object.is_expired())
	}

	/// Gets (peeks) the value associated with the supplied key without altering
	/// any of the cache's internal queues.
	/// If the key was not found in the cache, returns a [`CacheError`].
	///
	/// # Examples
	/// ```
	/// use paper_cache::{BufferDRAM, PaperCache, PaperPolicy};
	///
	/// let mut cache = PaperCache::<u32, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	/// ).unwrap();
	///
	/// cache.set(0, &[0], None);
	/// cache.set(1, &[0], None);
	///
	/// // Peeking a key which exists in the cache will return the associated value.
	/// assert!(cache.peek(&0).is_ok());
	/// // Peeking a key which does not exist in the cache will return a CacheError.
	/// assert!(cache.peek(&2).is_err());
	///
	/// cache.set(2, &[0], None);
	///
	/// // Peeking a key will not alter the eviction order of the objects.
	/// assert!(cache.peek(&1).is_ok());
	/// assert!(cache.peek(&2).is_ok());
	/// ```
	/// # API change (v5)
	///
	/// This returned a `Shared<V>` -- a refcounted handle onto the value --
	/// until the refcount was removed. It now returns an owned `Vec<u8>`, the
	/// same thing [`Self::get`] returns.
	///
	/// It cannot return a borrow. A value is now a bare pointer whose lifetime
	/// is managed by epoch reclamation, so the only two honest return types
	/// are a copy or a guard object holding the pin open -- and a guard held by
	/// a caller that then blocks would pin the epoch and stall reclamation for
	/// every thread, which is the one failure mode this design has to avoid.
	/// A copy has the same semantics the `Shared` did anyway: a snapshot that
	/// was live at the moment of the lookup.
	pub fn peek(&self, key: &K) -> Result<Vec<u8>, CacheError> {
		self.peek_hashed(self.hash_key(key), |object| object.key_matches(key))
	}

	/// `peek` once the key is hashed (see `get_hashed`).
	fn peek_hashed(
		&self,
		hashed_key: HashedKey,
		matches: impl Fn(&Object<K, V>) -> bool,
	) -> Result<Vec<u8>, CacheError> {
		let snapshot = match self.objects.get_ref(&hashed_key) {
			Some(object) if matches(&*object) && !object.is_expired() =>
				Some(object.snapshot()),

			_ => None,
		};

		let result = match snapshot {
			Some(value) => Ok(value.bytes().to_vec()),
			None => Err(CacheError::KeyNotFound),
		};


		result
	}

	/// Sets the TTL associated with the supplied key.
	/// If the key was not found in the cache, returns a [`CacheError`].
	///
	/// # Examples
	/// ```
	/// use paper_cache::{BufferDRAM, PaperCache, PaperPolicy};
	///
	/// let mut cache = PaperCache::<u32, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	/// ).unwrap();
	///
	/// cache.set(0, &[0], None); // value will not expire
	/// cache.ttl(&0, Some(5)); // value will expire in 5 seconds
	/// ```
	pub fn ttl(&self, key: &K, ttl: Option<u32>) -> Result<(), CacheError> {
		self.ttl_hashed(self.hash_key(key), |object| object.key_matches(key), ttl)
	}

	/// `ttl` once the key is hashed (see `get_hashed`).
	fn ttl_hashed(
		&self,
		hashed_key: HashedKey,
		matches: impl Fn(&Object<K, V>) -> bool,
		ttl: Option<u32>,
	) -> Result<(), CacheError> {
		let mut object = match self.objects.get_mut_ref(&hashed_key) {
			Some(object) if matches(&*object) && !object.is_expired() => object,
			_ => return Err(CacheError::KeyNotFound),
		};

		let old_expiry = object.expiry();
		let old_base_size = self.overhead_manager.base_size(&object);

		object.expires(ttl);

		let new_expiry = object.expiry();
		let new_base_size = self.overhead_manager.base_size(&object);

		self.status.update_base_used_size(new_base_size as i64 - old_base_size as i64);
		self.broadcast(WorkerEvent::Ttl(hashed_key, old_expiry, new_expiry))?;

		Ok(())
	}

	/// Gets the size of the value associated with the supplied key in bytes.
	/// If the key was not found in the cache, returns a [`CacheError`].
	///
	/// # Examples
	/// ```
	/// use paper_cache::{BufferDRAM, PaperCache, PaperPolicy};
	///
	/// let mut cache = PaperCache::<u32, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	/// ).unwrap();
	///
	/// cache.set(0, &[0], None);
	///
	/// // Sizing a key which exists in the cache will return the size of the associated value.
	/// assert!(cache.size(&0).is_ok());
	/// // Sizing a key which does not exist in the cache will return a CacheError.
	/// assert!(cache.size(&1).is_err());
	/// ```
	pub fn size(&self, key: &K) -> Result<ObjectSize, CacheError> {
		self.size_hashed(self.hash_key(key), |object| object.key_matches(key))
	}

	/// `size` once the key is hashed (see `get_hashed`).
	fn size_hashed(
		&self,
		hashed_key: HashedKey,
		matches: impl Fn(&Object<K, V>) -> bool,
	) -> Result<ObjectSize, CacheError> {
		// No epoch pin, deliberately -- unlike `get`/`get_into`/`peek`. This
		// reads the key, the expiry, the length and the tag bit, never the
		// value's bytes, and the shard guard it holds while doing so keeps the
		// object -- and through its handle everything those live in -- alive.
		// A pin would protect nothing that is read here. (Under `thin_header`
		// the first three are in the tiered item: one remote cache line for a
		// slow object.)
		match self.objects.get_ref(&hashed_key) {
			Some(object) if matches(&*object) && !object.is_expired() =>
				Ok(self.overhead_manager.total_size(&object)),

			_ => Err(CacheError::KeyNotFound),
		}
	}

	/// Deletes all objects in the cache and sets the cache's used size to zero.
	/// Returns a [`CacheError`] if the objects could not be wiped.
	///
	/// The policy worker does it -- the object map, its stack, the status
	/// counters and the tier gauges -- and this returns when it has: at once
	/// after it the cache reads empty, and a set racing it cannot leave a key
	/// in the map that the stack does not track. It waits for the events queued
	/// ahead of the wipe; a worker idle on its long poll is kicked. `Err` if the
	/// policy worker is gone (the cache is then wiped here), or if another
	/// worker could not be told.
	///
	/// # Examples
	/// ```
	/// use paper_cache::{BufferDRAM, PaperCache, PaperPolicy};
	///
	/// let mut cache = PaperCache::<u32, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	/// ).unwrap();
	///
	/// cache.wipe();
	/// ```
	pub fn wipe(&self) -> Result<(), CacheError> {
		info!("Wiping cache");

		// The policy worker wipes -- the object map, its stack, the status
		// counters and the tier gauges -- and answers when it is done
		// (`PolicyWorker::handle_wipe`); this thread waits for the answer. It
		// used to clear the map and the status here and leave the stack to
		// the worker, and a `Set` the worker handled in between left a live
		// key its stack no longer tracked. The kick wakes a worker parked on
		// its idle poll (up to 1 s); the wait still includes the events queued
		// ahead of the `Wipe`. The values `clear_counted` drops retire into the
		// worker's epoch bag, which its pass flushes.
		let (ack, done) = crossbeam_channel::bounded(1);
		let sent = self.broadcast(WorkerEvent::Wipe(Some(ack)));

		self.status.kick_policy_worker();

		match done.recv() {
			// Wiped. A failed delivery to another subscriber (a dead TTL
			// worker) is still reported, as it always was.
			Ok(()) => sent,

			// Every sender is gone without an answer: the policy worker is dead
			// (its channel dropped, with the event in it) and the other
			// subscribers have handled or dropped their copies -- the TTL
			// worker within its poll, 1 s at most. Wipe here so the cache is
			// empty all the same, and say it failed.
			Err(_) => {
				// The heap bytes behind the keys are summed here: the stores are not bound to `K: 'static`.
				let key_bytes = std::cell::Cell::new(0u64);
				let cleared = self.objects.clear_counted(|object| {
					key_bytes.set(key_bytes.get() + object.key_heap_bytes());
					self.overhead_manager.base_size(object)
				});
				let cleared = crate::status::Cleared { key_bytes: key_bytes.get(), ..cleared };
				self.status.clear(cleared);

				Err(CacheError::Internal)
			},
		}
	}

	/// Resizes the cache's overall maximum size.
	/// If the supplied size is zero, returns a [`CacheError`].
	///
	/// A tiered cache's overall capacity is independent of its fast-tier
	/// budget -- see `set_fast_tier_size`. (The 2Q designs additionally rescale
	/// their FIFO queue's byte budget proportionally, inside
	/// `TwoQCompactHybridStack::resize` -- not this method.)
	///
	/// # Errors
	///
	/// [`CacheError::ZeroCacheSize`] if `max_size` is zero, and
	/// [`CacheError::InvalidPolicy`] if the active policy's queue budgets would
	/// not survive the new size (an s3-fifo design's main queue truncating to
	/// zero) -- the same condition `new` rejects, reported the same way.
	///
	/// # Examples
	/// ```
	/// use paper_cache::{BufferDRAM, PaperCache, PaperPolicy};
	///
	/// let mut cache = PaperCache::<u32, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	/// ).unwrap();
	///
	/// assert!(cache.resize(1).is_ok());
	///
	/// // Resizing to a size of zero will return a CacheError.
	/// assert!(cache.resize(0).is_err());
	/// ```
	pub fn resize(&self, max_size: CacheSize) -> Result<(), CacheError> {
		if max_size == 0 {
			return Err(CacheError::ZeroCacheSize);
		}

		// The stack recomputes its queue budgets against the NEW size, so a
		// resize can starve a queue that was fine at construction -- a
		// zero-capacity main queue spins the eviction loop. The size is legal
		// and the policy is legal; it is the pair that is not, so this is
		// checked here as well as in `new` (the shape knows which policies
		// carry such a budget).
		if V::resize_refused(&self.status, max_size) {
			return Err(CacheError::InvalidPolicy);
		}

		let current_max_size = self.status.max_size();

		if max_size == current_max_size {
			return Ok(());
		}

		info!(
			"Resizing cache from {} to {}",
			fmt::memory(current_max_size, Some(2)),
			fmt::memory(max_size, Some(2)),
		);

		self.status.set_max_size(max_size);
		self.broadcast(WorkerEvent::Resize(max_size))?;

		Ok(())
	}

	fn broadcast(&self, event: WorkerEvent) -> Result<(), CacheError> {
		// eb: this thread's batched gets first, so the worker sees its events in the order it made them.
		if crate::event_batch::size().is_some() {
			crate::event_batch::flush_own(&self.workers);
		}

		self.workers.send(event)
	}

	/// A read's `Get`: not sent for a hit served from the FAST tier while the
	/// policy worker sheds them (`worker::policy::worker_load`: by default
	/// while its backlog is at least 1M events, until under 250K;
	/// `PAPER_WORKER_SHED_EVENTS=0` is off) -- one relaxed load otherwise --
	/// except one in `PAPER_WORKER_SHED_SAMPLE` (default 8) per client
	/// thread. This is the only place a worker event is ever skipped:
	/// slow-served hits and misses (`served` not `Some(Fast)`) always send
	/// their `Get`, and sets, deletes and every other event are broadcast
	/// elsewhere, unconditionally.
	#[inline]
	fn send_get(&self, hashed_key: HashedKey, served: Option<Tier>) -> Result<(), CacheError> {
		// sl: sampled LRU (`crate::sampled`): no policy events. A hit served from the slow tier queues its promotion.
		#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
		if crate::sampled::on() {
			// epr: every GET counts toward the epoch, on this thread's own slot (`crate::epoch`).
			if crate::epoch::on() {
				crate::epoch::count_get();
			}

			// lct: every hit served from the slow tier (`crate::lct`; off: nothing).
			if served == Some(Tier::Slow) && crate::lct::active() {
				crate::lct::note_cxl_hit();
			}

			// swc: while the switchback guard has promotion off (`crate::swb`), a slow hit skips the promotion check
			// entirely (`sampled_promote`: the ledger's gate and its counts), so off takes fixed placement's path.
			if served == Some(Tier::Slow)
				&& (!crate::sampled::fixed() || crate::sampled::fixed_promotes())
				&& crate::swb::promotions_allowed()
			{
				self.sampled_promote(hashed_key);
			}

			return Ok(());
		}

		// ms: a miss -- no stack reads it (`PolicyStack::record_access` ignores a miss, and the heal looks only at
		// slow-served hits). Skipped by default; `PAPER_SKIP_MISS_EVENTS=0` sends it (port of a187fc6).
		if served.is_none() && skip_miss_events() {
			return Ok(());
		}

		// rg: a hit goes to this thread's lossy read ring instead (`crate::read_ring`), when the rings are on.
		#[cfg(feature = "hybrid_cache_common")]
		if let (Some(rings), Some(tier)) = (self.status.read_rings(), served) {
			rings.push(hashed_key, tier);

			return Ok(());
		}

		#[cfg(feature = "hybrid_cache_common")]
		if matches!(served, Some(Tier::Fast)) && self.status.gate().shedding() {
			thread_local! {
				static TICK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
			}

			let sample = crate::worker::shed_sample();
			let send = sample != usize::MAX && TICK.with(|tick| {
				let n = tick.get() + 1;
				tick.set(if n >= sample { 0 } else { n });
				n >= sample
			});

			if !send {
				self.status.gate().count_shed();
				return Ok(());
			}
		}

		// eb: PAPER_EVENT_BATCH=<n>: this thread's gets go out n at a time (`event_batch`), in its own order.
		if let Some(n) = crate::event_batch::size() {
			if crate::event_batch::push(&self.workers, hashed_key, served, n) {
				return Ok(());
			}
		}

		self.broadcast(WorkerEvent::Get(hashed_key, served))
	}

	fn hash_key(&self, key: &K) -> HashedKey {
		self.hasher.hash_one(key)
	}

	/// SCRATCH (bp-promoload, sl): a slow hit's promotion, on sampled LRU's own migration queue (spawned at the
	/// first; `PAPER_SAMPLED_PROMOTERS` threads). Not queued while a migration of the key's bucket is in flight
	/// (most often this key's own promotion, from an earlier hit).
	#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
	fn sampled_promote(&self, key: HashedKey) {
		use crate::sampled::{self, Stat};

		// pg: the promotion rule (`PAPER_SAMPLED_PROMOTE`), on the stamp this hit found.
		if !sampled::admits_promotion(sampled::now()) {
			return;
		}

		if self.status.migration_in_flight().pending(key) != 0 {
			sampled::count(Stat::PromoteInFlight, 1);
			return;
		}

		let queue = self.sampled_promoter.get_or_init(|| {
			let threads = sampled::config().map_or(2, |c| c.promoters);

			crate::worker::MigrationQueue::spawn(self.objects.clone(), threads, self.status.clone())
				.expect("at least one promotion thread")
		});

		// ldg2: the candidate's reuse gap, for the promoter's victim comparison (`crate::ledger_victim`; off: nothing).
		crate::ledger_victim::note_candidate(key);

		queue.push((key, Tier::Fast));
		sampled::count(Stat::PromoteQueued, 1);
	}

	/// SCRATCH (bp-promoload, puf): a promoting slow hit's promotion (`crate::puf`): the client copies it now
	/// (`inline`), or queues it on the mode's migration queue (`thread`, spawned at the first: the sampled mode's
	/// field, which the fixed mode never uses), unless a migration of the key's bucket is in flight.
	#[cfg(feature = "hybrid_cache_common")]
	#[inline(never)]
	fn puf_promote(&self, key: HashedKey, charge: u64) {
		let Some(cfg) = crate::puf::config() else { return };

		match cfg.promoter {
			crate::puf::Promoter::Inline => {
				if !crate::puf::room(&self.status, charge) {
					return;
				}

				let landed = crate::worker::apply_migration_with(
					&self.objects,
					key,
					Tier::Fast,
					self.status.migstats(),
					Some(self.status.gate()),
				);

				if landed {
					self.status.record_hybrid_promotion();
				}

				crate::puf::landed(landed, charge);
			},

			crate::puf::Promoter::Thread => {
				if self.status.migration_in_flight().pending(key) != 0 {
					crate::puf::in_flight();
					return;
				}

				let queue = self.sampled_promoter.get_or_init(|| {
					crate::worker::MigrationQueue::spawn(self.objects.clone(), cfg.threads, self.status.clone())
						.expect("PAPER_PUF_THREADS is at least 1")
				});

				queue.push((key, Tier::Fast));
				crate::puf::queued();
			},
		}
	}

	/// SCRATCH (bp-promoload, ict): a copying slow hit's copy (`crate::ict`), queued on the mode's migration queue
	/// (the sampled mode's field, which the fixed mode never uses; spawned at the first, `PAPER_ICT_THREADS`), unless
	/// one for the key's bucket is in flight. Its consumers copy instead of moving (`crate::ict::fill`).
	#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
	#[inline(never)]
	fn ict_promote(&self, key: HashedKey) {
		let Some(cfg) = crate::ict::config() else { return };

		if self.status.migration_in_flight().pending(key) != 0 {
			crate::ict::in_flight();
			return;
		}

		let queue = self.sampled_promoter.get_or_init(|| {
			crate::worker::MigrationQueue::spawn(self.objects.clone(), cfg.threads, self.status.clone())
				.expect("PAPER_ICT_THREADS is at least 1")
		});

		queue.push((key, Tier::Fast));
		crate::ict::queued();
	}
}

/// Whether a GET that misses skips its policy event (`PaperCache::send_get`): yes by default, since no stack reads
/// one. `PAPER_SKIP_MISS_EVENTS=0` sends them again. Read once; prints `MISSEVENTS skip` or `MISSEVENTS send`.
fn skip_miss_events() -> bool {
	static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

	*ON.get_or_init(|| {
		let skip = std::env::var("PAPER_SKIP_MISS_EVENTS").map_or(true, |v| v.trim() != "0");

		eprintln!("MISSEVENTS {}", if skip { "skip" } else { "send" });

		skip
	})
}

// ---------------------------------------------------------------------
// The read side by a BORROWED key: the same bodies as above (the `*_hashed`
// helpers), reached with the key as `&[u8]` -- see `key_bytes`. The hash is
// `hash_key`'s of the key that holds those bytes, so an object stored under an
// owned key is found by the borrowed one and the other way round; nothing is
// built to look an object up.
// ---------------------------------------------------------------------
#[cfg(any(feature = "all_dram", feature = "key_value_pmem", feature = "hybrid_cache_common"))]
impl<K, V, S> PaperCache<K, V, S>
where
	K: KeyBytes,
	V: CacheShape,
	S: Default + Clone + BuildHasher + Send + Sync + 'static,
{
	/// [`PaperCache::get`] with the key given as its bytes: nothing is built
	/// to look it up. A key no cache of this type can hold (a `String` cache,
	/// bytes that are not UTF-8) is a miss.
	///
	/// # Examples
	/// ```
	/// use paper_cache::{BufferDRAM, PaperCache, PaperPolicy};
	///
	/// let cache = PaperCache::<Box<[u8]>, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	/// ).unwrap();
	///
	/// cache.set(Box::from(&b"key"[..]), &[1, 2], None).unwrap();
	///
	/// // The same entry, by owned key and by bytes.
	/// assert_eq!(cache.get(&Box::from(&b"key"[..])).unwrap(), [1, 2]);
	/// assert_eq!(cache.get_borrowed(b"key").unwrap(), [1, 2]);
	/// assert!(cache.get_borrowed(b"other").is_err());
	/// ```
	pub fn get_borrowed(&self, key: &[u8]) -> Result<Vec<u8>, CacheError> {
		#[cfg(feature = "get_stages")]
		crate::get_stages::begin();

		let hashed_key = self.hash_key_bytes(key);

		#[cfg(feature = "get_stages")]
		crate::get_stages::mark(crate::get_stages::HASH);

		self.get_hashed(hashed_key, |object| object.key_matches_bytes(key))
	}

	/// [`PaperCache::get_into`] with the key given as its bytes.
	pub fn get_into_borrowed(&self, key: &[u8], out: &mut Vec<u8>) -> Result<(), CacheError> {
		#[cfg(feature = "get_stages")]
		crate::get_stages::begin();

		let hashed_key = self.hash_key_bytes(key);

		#[cfg(feature = "get_stages")]
		crate::get_stages::mark(crate::get_stages::HASH);

		self.get_into_hashed(hashed_key, |object| object.key_matches_bytes(key), out)
	}

	/// [`PaperCache::del`] with the key given as its bytes.
	pub fn del_borrowed(&self, key: &[u8]) -> Result<(), CacheError> {
		self.del_hashed(self.hash_key_bytes(key), |object| object.key_matches_bytes(key))
	}

	/// [`PaperCache::has`] with the key given as its bytes.
	pub fn has_borrowed(&self, key: &[u8]) -> bool {
		self.has_hashed(self.hash_key_bytes(key), |object| object.key_matches_bytes(key))
	}

	/// [`PaperCache::peek`] with the key given as its bytes.
	pub fn peek_borrowed(&self, key: &[u8]) -> Result<Vec<u8>, CacheError> {
		self.peek_hashed(self.hash_key_bytes(key), |object| object.key_matches_bytes(key))
	}

	/// [`PaperCache::ttl`] with the key given as its bytes.
	pub fn ttl_borrowed(&self, key: &[u8], ttl: Option<u32>) -> Result<(), CacheError> {
		self.ttl_hashed(self.hash_key_bytes(key), |object| object.key_matches_bytes(key), ttl)
	}

	/// [`PaperCache::size`] with the key given as its bytes.
	pub fn size_borrowed(&self, key: &[u8]) -> Result<ObjectSize, CacheError> {
		self.size_hashed(self.hash_key_bytes(key), |object| object.key_matches_bytes(key))
	}

	/// The hash of the key that holds `key`'s bytes: `hash_key` of it, without
	/// building it (`KeyBytes::hash_key_bytes`).
	fn hash_key_bytes(&self, key: &[u8]) -> HashedKey {
		K::hash_key_bytes(&self.hasher, key)
	}
}

// ---------------------------------------------------------------------
// DashMap-backed object map. Covers `all_dram` (V = BufferDRAM) and
// `key_value_pmem` (V = BufferPMEM) -- see `ObjectMapRef`'s DashMap arm above.
// One generic-over-`V: ValueBuffer` block replaces what used to be two
// nearly-identical impl blocks (one per concrete V).
// ---------------------------------------------------------------------
#[cfg(any(feature = "all_dram", feature = "key_value_pmem"))]
impl<K, V, S> PaperCache<K, V, S>
where
	K: 'static + Eq + Hash + TypeSize + Clone + Send + Sync,
	V: ValueShape,
	S: Default + Clone + BuildHasher + Send + Sync + 'static,
{
	/// Creates an empty `PaperCache` with maximum size `max_size` and
	/// eviction policy `policy`. If the maximum size is zero, a
	/// [`CacheError`] will be returned.
	///
	/// # Examples
	///
	/// ```
	/// use paper_cache::{BufferDRAM, PaperCache, PaperPolicy};
	///
	/// let cache = PaperCache::<u32, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	/// );
	///
	/// assert!(cache.is_ok());
	///
	/// // Supplying a maximum size of zero will return a `CacheError`.
	/// let cache = PaperCache::<u32, BufferDRAM>::new(
	///     0,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	/// );
	///
	/// assert!(cache.is_err());
	///
	/// // Supplying duplicate policies will return a `CacheError`.
	/// let cache = PaperCache::<u32, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact, PaperPolicy::LruCompact, PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	/// );
	///
	/// assert!(cache.is_err());
	///
	/// // Supplying a non-configured policy will return a `CacheError`.
	/// let cache = PaperCache::<u32, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LruCompact,
	/// );
	///
	/// assert!(cache.is_err());
	/// ```
	pub fn new(
		max_size: CacheSize,
		policies: &[PaperPolicy],
		policy: PaperPolicy,
	) -> Result<Self, CacheError> {
		Self::with_hasher(
			max_size,
			policies,
			policy,
			Default::default(),
		)
	}

	/// Creates an empty `PaperCache` with the supplied hasher.
	///
	/// # Examples
	///
	/// ```
	/// use std::hash::RandomState;
	/// use paper_cache::{BufferDRAM, PaperCache, PaperPolicy};
	///
	/// let cache = PaperCache::<u32, BufferDRAM>::with_hasher(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	///     RandomState::default(),
	/// );
	///
	/// assert!(cache.is_ok());
	/// ```
	pub fn with_hasher(
		max_size: CacheSize,
		policies: &[PaperPolicy],
		policy: PaperPolicy,
		hasher: S,
	) -> Result<Self, CacheError> {
		if max_size == 0 {
			return Err(CacheError::ZeroCacheSize);
		}

		if policies.is_empty() {
			return Err(CacheError::EmptyPolicies);
		}

		if policies.iter().is_multiset() {
			return Err(CacheError::DuplicatePolicies);
		}

		if !policies.contains(&policy) {
			return Err(CacheError::UnconfiguredPolicy);
		}

		// Every configured policy is checked, not just the active one: the
		// list is validated whole, as it always was, though only `policy`
		// ever runs -- a cache's policy is fixed when it is built.
		if policies
			.iter()
			.any(|configured| s_three_fifo_starves_main(*configured, max_size))
			|| s_three_fifo_starves_main(policy, max_size)
		{
			return Err(CacheError::InvalidPolicy);
		}

		#[cfg(not(any(feature = "merged_object_store", feature = "tiered_object_map")))]
		let objects = Arc::new(DashMap::with_hasher(NoHasher::default()));

		#[cfg(feature = "tiered_object_map")]
		let objects = Arc::new(crate::tiered_object_map::TieredObjectMap::new());

		// The merged store is both the object map and the eviction order; the
		// worker builds its `PolicyStack` from this same `Arc`.
		#[cfg(feature = "merged_object_store")]
		let objects = Arc::new(crate::merged_store::MergedStore::new());
		let status = Arc::new(AtomicStatus::new(max_size, policies, policy)?);
		let overhead_manager = Arc::new(OverheadManager::new(&status));

		// A flat cache whose values are FAST builds them through the same
		// `TieredValue::new_in` as a tiered one, so PHYS_FAST counts them:
		// counted in `phys::live_flat_fast_caches` until the status is freed,
		// since P describes one tiered cache only while that reads 0.
		#[cfg(feature = "hybrid_cache_common")]
		if matches!(V::TIER, crate::Tier::Fast) {
			status.register_flat_fast_cache();
		}

		let workers = WorkerFanout::new(
			&objects,
			&status,
			&overhead_manager,
		)?;

		Ok(Self::assemble(objects, status, overhead_manager, workers, hasher))
	}

	/// A flat cache has no tiers to audit: `None`. See the tiered cache's
	/// `placement_audit`.
	#[cfg(feature = "hybrid_cache_common")]
	#[must_use]
	pub fn placement_audit(&self) -> Option<crate::phys::PlacementAudit> {
		None
	}

	/// Sets the supplied key and value in the cache.
	/// Returns a [`CacheError`] if the value size is zero or too large for the
	/// cache to hold: [`CacheError::ExceedingValueSize`] when the object's
	/// accounted size is over the level capacity eviction holds the cache at
	/// (`EVICTION_HIGH_WATERMARK`, 0.98 of the maximum size by default).
	///
	/// If the key already exists in the cache, the associated value is updated
	/// to the supplied value.
	///
	/// # Examples
	/// ```
	/// use paper_cache::{BufferDRAM, PaperCache, PaperPolicy};
	///
	/// let mut cache = PaperCache::<u32, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	/// ).unwrap();
	///
	/// assert!(cache.set(0, &[0], None).is_ok());
	/// ```
	pub fn set(&self, key: K, value: &[u8], ttl: Option<u32>) -> Result<(), CacheError> {
		let hashed_key = self.hash_key(&key);

		// The size checks before anything is allocated (S5), with the
		// predicates they always had: the length's base size
		// (`OverheadManager::base_size_for`, which `base_size` of the object
		// built below equals) -- a value too large is refused unbuilt.
		match self.overhead_manager.base_size_for(&key, value.len(), ttl) {
			None => return Err(CacheError::ExceedingValueSize),
			Some(0) => return Err(CacheError::ZeroValueSize),
			Some(base) if self.status.exceeds_eviction_threshold(base) => return Err(CacheError::ExceedingValueSize),
			Some(_) => {},
		}

		// The one thing the shape still decides: which allocator the value
		// comes from. `BufferDRAM` names the fast tier, `BufferPMEM` the slow
		// one -- see `value::ValueShape`.
		let object = Object::new_in(key, value, V::TIER, ttl);

		self.insert_flat(hashed_key, object)
	}

	/// [`PaperCache::set`] with the key given as its bytes. Under `thin_header`
	/// the item holds the key as bytes, so they are copied from `key` into it
	/// and no `K` is built; under the default layout the key is stored as a
	/// `K`, and one is built from them, once.
	///
	/// # Errors
	///
	/// As `set`, and [`CacheError::InvalidKey`] if no key of this cache's type
	/// holds the bytes (a `String` cache, bytes that are not UTF-8).
	///
	/// # Examples
	/// ```
	/// use paper_cache::{BufferDRAM, PaperCache, PaperPolicy};
	///
	/// let cache = PaperCache::<String, BufferDRAM>::new(
	///     1000,
	///     &[PaperPolicy::LfuCompact],
	///     PaperPolicy::LfuCompact,
	/// ).unwrap();
	///
	/// assert!(cache.set_borrowed(b"key", &[1, 2], None).is_ok());
	/// assert_eq!(cache.get(&String::from("key")).unwrap(), [1, 2]);
	///
	/// // A `String` cache holds no key that is not UTF-8.
	/// assert!(cache.set_borrowed(&[0xff], &[1], None).is_err());
	/// ```
	pub fn set_borrowed(&self, key: &[u8], value: &[u8], ttl: Option<u32>) -> Result<(), CacheError>
	where
		K: KeyBytes,
	{
		if !K::holds(key) {
			return Err(CacheError::InvalidKey);
		}

		let hashed_key = K::hash_key_bytes(&self.hasher, key);

		// The size checks of `set`, from the figures its key would give.
		let base = self.overhead_manager.base_size_with(
			crate::value::TieredValue::<K>::key_accounted_size_for_bytes(key.len()),
			crate::value::TieredValue::<K>::item_prefix_bytes_for_bytes(key.len()),
			value.len(),
			ttl,
		);

		match base {
			None => return Err(CacheError::ExceedingValueSize),
			Some(0) => return Err(CacheError::ZeroValueSize),
			Some(base) if self.status.exceeds_eviction_threshold(base) => return Err(CacheError::ExceedingValueSize),
			Some(_) => {},
		}

		let object = Object::new_in_bytes(key, value, V::TIER, ttl);

		self.insert_flat(hashed_key, object)
	}

	/// The publish half of a flat set: `object` is inserted, sized, and its
	/// `Set` sent.
	fn insert_flat(&self, hashed_key: HashedKey, object: Object<K, V>) -> Result<(), CacheError> {
		let base_size = self.overhead_manager.base_size(&object);
		let dram_resident = self.overhead_manager.dram_resident_size(&object);
		let expiry = object.expiry();
		// Where the bytes were allocated, for the worker's reconcile
		// (`WorkerEvent::Set`).
		let built = object.value().tier();

		// The flat byte gate (`crate::flat_gate`, `PAPER_FLAT_GATE`): waits
		// until this set's bytes fit under the maximum size. Off, one load.
		self.status.flat_gate().admit(u64::from(base_size), self.status.max_size(), || self.status.used_size(&self.status.policy()));

		self.status.incr_sets();

		let key_heap = object.key_heap_bytes();
		let mut old_key_heap = 0;

		let old_object_info = self.objects
			.insert(hashed_key, object)
			.map(|old_object| {
				// From the DRAM word where it can (`thin_header`): the replaced
				// item -- slow or fast -- is not read, and its drop below frees it
				// without reading it either.
				let (base_size, expiry) = self.overhead_manager.replaced_size_and_expiry(&old_object);

				// The map now holds the new object's key, not this one's.
				old_key_heap = old_object.key_heap_bytes();

				(base_size, expiry)
			});

		self.status.update_key_heap_bytes(key_heap as i64 - old_key_heap as i64);

		let base_size_delta = if let Some((old_object_size, _)) = old_object_info {
			base_size as i64 - old_object_size as i64
		} else {
			// the object is new, so increase the number of objects count
			self.status.incr_num_objects();
			base_size as i64
		};

		self.status.update_base_used_size(base_size_delta);
		self.status.flat_gate().note_used(|| self.status.used_size(&self.status.policy()));
		self.broadcast(WorkerEvent::Set(
			hashed_key,
			base_size,
			dram_resident,
			expiry,
			old_object_info,
			built,
			// A flat cache queues no migration: nothing to mark.
			0,
			// Nor places anything by tier.
			crate::worker::Placement::Normal,
		))?;

		Ok(())
	}
}



pub enum EraseKey<'a, K> {
	/// Remove the object stored under this key, after checking that the
	/// object at the hash really is this key's -- a hash collision is not.
	Original(&'a K, HashedKey),

	/// Remove whatever object is stored at this hash, live or not. Capacity
	/// eviction's path: the stack chose the victim and it must go.
	Hashed(HashedKey),

	/// Remove the object at this hash only if it has expired; otherwise leave
	/// it in place and answer `KeyNotFound`. The TTL reaper's path.
	///
	/// A due index entry can be stale. `set` writes the object map and only
	/// then sends the event that retires the old entry, and `ttl` extends the
	/// object's expiry in place before its event moves the entry. In between,
	/// the index still holds the old deadline while the map already holds a
	/// live object -- a re-set with no TTL or a later one, or the same object
	/// with its TTL extended. `Hashed` would delete it. The expiry is tested
	/// under the same lock as the removal, so nothing can replace the object
	/// between the check and the erase.
	Expired(HashedKey),
}


/// Removes an object from the map and takes its bytes off the status: the one
/// path a delete, a capacity eviction and a TTL reap all take.
///
/// The store does the removal ([`Removal`]): the check and the removal happen
/// under ONE lock, so a hash collision does not evict the wrong object and a
/// reap does not take an object that is live again. Checking through `get_ref`
/// and then removing would release the lock in between, and a `set` landing
/// there would have its new object removed.
pub fn erase<K, V>(
	objects: &ObjectMapRef<K, V>,
	status: &StatusRef,
	overhead_manager: &OverheadManagerRef,
	maybe_key: Option<EraseKey<K>>,
) -> Result<(HashedKey, Object<K, V>), CacheError>
where
	K: 'static + Eq + TypeSize,
{
	erase_sized(objects, status, overhead_manager, maybe_key).map(|(key, object, _)| (key, object))
}

/// [`erase`], also returning the removed object's base size -- the figure it
/// took off the status, already computed -- for the eviction pass's statistics.
pub(crate) fn erase_sized<K, V>(
	objects: &ObjectMapRef<K, V>,
	status: &StatusRef,
	overhead_manager: &OverheadManagerRef,
	maybe_key: Option<EraseKey<K>>,
) -> Result<(HashedKey, Object<K, V>, ObjectSize), CacheError>
where
	K: 'static + Eq + TypeSize,
{
	let hashed_key = match maybe_key {
		Some(EraseKey::Original(_, hashed_key)) => hashed_key,
		Some(EraseKey::Hashed(hashed_key)) => hashed_key,
		Some(EraseKey::Expired(hashed_key)) => hashed_key,

		// No key: the stack has none to nominate. The store names the victim
		// it falls back to, or none at all.
		None => Removal::fallback_victim(&**objects, &status.migstats().erase_fallbacks)?,
	};

	let taken = match maybe_key {
		Some(EraseKey::Original(key, _)) =>
			Removal::take_if(&**objects, &hashed_key, |object| object.key_matches(key)),

		Some(EraseKey::Expired(_)) =>
			Removal::take_if(&**objects, &hashed_key, |object| object.is_expired()),

		Some(EraseKey::Hashed(_)) | None => Removal::take_evict(&**objects, &hashed_key),
	};

	erased(status, overhead_manager, hashed_key, taken)
}

/// What every removal does once the store has handed back the object it took
/// (or none): takes its bytes off the status, and answers `KeyNotFound` for no
/// object, or for one that had already expired. The tail of `erase_sized`, and
/// of `del` by a borrowed key, which removes by its own comparison.
fn erased<K, V>(
	status: &StatusRef,
	overhead_manager: &OverheadManagerRef,
	hashed_key: HashedKey,
	taken: Option<Object<K, V>>,
) -> Result<(HashedKey, Object<K, V>, ObjectSize), CacheError>
where
	K: 'static + Eq + TypeSize,
{
	let Some(object) = taken else {
		return Err(CacheError::KeyNotFound);
	};

	let base_size = overhead_manager.base_size(&object);

	status.update_base_used_size(-(base_size as i64));
	status.decr_num_objects();
	status.update_key_heap_bytes(-(object.key_heap_bytes() as i64));

	// Room freed: a flat set waiting at the byte gate may now fit.
	status.flat_gate().freed(|| status.used_size(&status.policy()), status.max_size());

	match !object.is_expired() {
		true => Ok((hashed_key, object, base_size)),
		false => Err(CacheError::KeyNotFound),
	}
}

unsafe impl<K, V, S> Send for PaperCache<K, V, S> {}
// SAFETY: `PaperCache` uses a `DashMap` (internally sharded, `Sync`)
// for the object store and `Arc`-wrapped atomics / `crossbeam_channel`
// senders for all shared state.  No unsynchronised mutable access
// is exposed, so sharing a `&PaperCache` across threads is safe.
unsafe impl<K, V, S> Sync for PaperCache<K, V, S> {}

/// Builds the object map every hybrid-cache design stores its objects in. The
/// return type (`ObjectMapRef<K, V>`) is picked by the cfg that selects it
/// crate-wide -- this just has to build a matching value.
/// `SPLIT_F14`: the cache's own key hash, for the map's F14 tables (see
/// `tiered_object_map::RehashKey`).
#[cfg(feature = "tiered_object_map")]
struct CacheRehash<S>(S);

#[cfg(feature = "tiered_object_map")]
impl<K: 'static + Hash, V, S: BuildHasher + Send + Sync> crate::tiered_object_map::RehashKey<K, V> for CacheRehash<S> {
	fn rehash(&self, object: &Object<K, V>) -> HashedKey {
		// An item that holds its key as bytes: `KeyBytes` is sealed, and its
		// `Box<[u8]>` and `Vec<u8>` hash as their slice, a `String` as its
		// `str` (`KeyBytes::hash_key_bytes`).
		#[cfg(feature = "thin_header")]
		if let Some(bytes) = object.value().key_bytes() {
			if core::any::TypeId::of::<K>() == core::any::TypeId::of::<String>() {
				if let Ok(key) = core::str::from_utf8(bytes) {
					return self.0.hash_one(key);
				}
			}

			return self.0.hash_one(bytes);
		}

		self.0.hash_one(object.key())
	}
}

#[cfg(feature = "hybrid_cache_common")]
fn new_hybrid_object_map<K, V>() -> ObjectMapRef<K, V> {
	#[cfg(not(any(feature = "merged_object_store", feature = "tiered_object_map")))]
	{
		Arc::new(DashMap::with_hasher(NoHasher::default()))
	}

	#[cfg(feature = "tiered_object_map")]
	{
		Arc::new(crate::tiered_object_map::TieredObjectMap::new())
	}

	#[cfg(feature = "merged_object_store")]
	{
		Arc::new(crate::merged_store::MergedStore::new())
	}
}

/// Installs a tiered cache's admission configuration on its status, before its
/// policy worker is built (S5): validated; pinned to the per-object model on a
/// thread a lib test pinned (`test_overheads`); and FORCED to it under
/// `PAPER_DISABLE_SHARED_OVERHEAD=1`, the mechanics tests' switch, which also
/// makes omega 0 -- so those caches run exactly the reservation they ran
/// before S5: none, beyond a ghost's.
///
/// `gate` is `None` from a plain constructor, which takes the default
/// configuration with the `PAPER_GATE_*` environment variables applied
/// (`GateConfig::from_env`; an explicit configuration is used as given and the
/// environment is not consulted for it -- the precedence is in `crate::gate`'s
/// module doc). That one is not refused when its byte-gate levels cannot
/// hold under an environment-chosen drain target (`FAST_TIER_DRAIN_TARGET` of
/// 0.99 or more, against the default 1% near band): the cache starts with the
/// byte gate disabled (`GateState::Bands`) and says so once on stderr (design
/// Q10). An explicit configuration is refused (`InvalidGateConfig`).
#[cfg(feature = "hybrid_cache_common")]
fn install_gate(status: &AtomicStatus, gate: Option<GateConfig>) -> Result<(), CacheError> {
	let explicit = gate.is_some();

	#[allow(unused_mut)]
	let mut gate = gate.unwrap_or_else(GateConfig::from_env);

	match gate.validate() {
		Ok(()) => {},

		Err(_) if !explicit && !gate.bands_hold() => eprintln!(
			"paper-cache: the fast-tier byte gate is disabled (GateState::Bands): the drain target {} plus \
			 the gate's near band {} is at least 1, so the settle target would not be below the near level",
			crate::worker::drain_target::ratio(),
			gate.near_frac,
		),

		Err(error) => return Err(error),
	}

	#[cfg(test)]
	if crate::object::overhead::test_overheads::per_object_pinned() {
		gate.metadata_model = crate::gate::MetadataModel::PerObject;
	}

	status.gate().set_config(gate);

	if std::env::var_os("PAPER_DISABLE_SHARED_OVERHEAD").is_some_and(|v| v == "1") {
		status.gate().force_per_object();
	}

	Ok(())
}

/// True when `policy` sizes its main queue from `1 - ratio` and that budget
/// truncates to zero at `max_size` -- the configuration that spins
/// `apply_evictions`, since `Stack::is_full` is `used >= max` and so an empty
/// zero-capacity queue reports itself full.
///
/// Covers the non-tiered `SThreeFifoCompact` design only. The hybrid designs
/// go through `s3_fifo_queue_budgets`, which additionally has to tell the
/// stacks that size a main queue apart from the reprieve stacks that do not.
fn s_three_fifo_starves_main(policy: PaperPolicy, max_size: CacheSize) -> bool {
	let PaperPolicy::SThreeFifoCompact(ratio) = policy else {
		return false;
	};

	((1.0 - ratio) * max_size as f64) as CacheSize == 0
}

/// For an s3-fifo design: its one-access ratio, and whether it also sizes a
/// main queue at `(1 - ratio) * max_size`. `None` for anything else.
///
/// Exists so `new_hybrid` can reject a config whose computed queue budget
/// rounds to zero. The second field is not cosmetic: the four reprieve stacks
/// size `one_access_capacity` and nothing else -- they derive no budget from
/// `1 - ratio` and never gate eviction on main fullness -- so a main budget
/// truncating to zero means nothing to them, and checking it would refuse a
/// config that works. The 2Q designs are absent for the same reason, one step
/// further: they derive no budget from `1 - k_in` at all.
#[cfg(feature = "hybrid_cache_common")]
/// Parameter ranges the per-design constructors used to enforce. Extracted
/// from `new_hybrid` so it can be CALLED: the `_ => true` arm below fails
/// OPEN, so a design missing from it is silently ACCEPTED with parameters
/// its baseline rejects, and as a `let` inside the constructor that could
/// not be asserted on.
fn params_ok(policy: PaperPolicy) -> bool {
	match policy {
		PaperPolicy::LruLfuCompactHybrid(promote_k) => promote_k != 0,

		// The one two-ratio design: BOTH must be in range, so it cannot
		// join the single-ratio group below.
		PaperPolicy::TwoQFullFastAdmissionCompactHybrid(k_in, k_out) => {
			(0.0..=1.0).contains(&k_in) && (0.0..=1.0).contains(&k_out)
		},

		// SCRATCH (bp-promoload, wl): the window's share.
		PaperPolicy::WTinyLfuCompactHybrid(w) | PaperPolicy::WTinyLfuAdaptiveCompactHybrid(w) => (0.0..=1.0).contains(&w),

		// The 2Q family keeps an INCLUSIVE upper bound. No 2Q stack
		// derives a budget from `1 - k_in`: `fifo_capacity` is
		// `k_in * max_size` and the main queue is bounded by the
		// cache's overall `max_size`, so `k_in == 1.0` gives the FIFO
		// queue the whole cache -- extreme, but every queue still has
		// capacity and eviction drains the FIFO tail unconditionally.
		PaperPolicy::TwoQCompactHybrid(r)
		| PaperPolicy::TwoQFastAdmissionReprieveCompactHybrid(r)
		| PaperPolicy::TwoQGhostCompactHybrid(r) => (0.0..=1.0).contains(&r),

		// The s3-fifo family EXCLUDES 1.0. These stacks size the main
		// queue at `(1 - ratio) * max_size`, mirroring
		// `SThreeFifoCompactStack`, so a ratio of exactly 1 leaves it zero
		// bytes. `Stack::is_full` is `used >= max`, so an *empty* main
		// queue then reports itself full: `evict_one` skips the
		// one-access queue and `evict_main` pops nothing, returning
		// `None` while the cache is still over budget, and
		// `apply_evictions` spins on it. Rejecting the endpoint makes
		// that unreachable rather than guarding it after the fact.
		// (`SThreeFifoCompactStack` has the same degeneracy at 1.0; its own
		// parser is tightened to match.)
		PaperPolicy::S3FifoFaithfulCompactHybrid(r)
		| PaperPolicy::S3FifoFaithfulFastAdmissionCompactHybrid(r)
		| PaperPolicy::S3FifoFaithfulReprieveCompactHybrid(r)
		| PaperPolicy::S3FifoFaithfulFastAdmissionReprieveCompactHybrid(r)
		| PaperPolicy::S3FifoCompactHybrid(r)
		| PaperPolicy::S3FifoGhostCompactHybrid(r)
		| PaperPolicy::S3FifoGhostLazyDemotionCompactHybrid(r)
		| PaperPolicy::S3FifoGhostLazyDemotionFastAdmissionCompactHybrid(r)
		| PaperPolicy::S3FifoGhostLazyDemotionFastAdmissionMidpointCompactHybrid(r) => {
			(0.0..1.0).contains(&r)
		},

		// The four reprieve designs keep the INCLUSIVE bound, for the
		// same reason the 2Q family does: they derive no budget from
		// `1 - ratio`. Their `evict_one` is purely the main queue's tail
		// loop -- the one-access queue never reaches it, being drained
		// synchronously by `settle_one_access()` against its own
		// capacity -- so the `!main.is_full()` dispatch gate that
		// `main_capacity` exists to serve is absent here, and no queue
		// can report itself full at zero capacity. Their real budgets
		// (`one_access_capacity` and `fast_capacity`) partition the
		// DRAM/PMEM axis instead, which `1 - ratio` says nothing about.
		PaperPolicy::S3FifoLazyDemotionFastAdmissionMidpointReprieveCompactHybrid(r)
		| PaperPolicy::S3FifoLazyDemotionFastAdmissionReprieveCompactHybrid(r)
		| PaperPolicy::S3FifoLazyDemotionReprieveCompactHybrid(r)
		| PaperPolicy::S3FifoLazyDemotionFastAdmissionSplitSlowReprieveCompactHybrid(r) => {
			(0.0..=1.0).contains(&r)
		},

		_ => true,
	}
}

fn s3_fifo_queue_budgets(policy: PaperPolicy) -> Option<(f64, bool)> {
	match policy {
		// These nine size main at `(1 - ratio) * max_size`, mirroring
		// `SThreeFifoCompactStack`, and gate eviction on its fullness.
		PaperPolicy::S3FifoCompactHybrid(r)
		| PaperPolicy::S3FifoGhostCompactHybrid(r)
		| PaperPolicy::S3FifoGhostLazyDemotionCompactHybrid(r)
		| PaperPolicy::S3FifoGhostLazyDemotionFastAdmissionCompactHybrid(r)
		| PaperPolicy::S3FifoFaithfulCompactHybrid(r)
		| PaperPolicy::S3FifoFaithfulFastAdmissionCompactHybrid(r)
		| PaperPolicy::S3FifoFaithfulReprieveCompactHybrid(r)
		| PaperPolicy::S3FifoFaithfulFastAdmissionReprieveCompactHybrid(r)
		| PaperPolicy::S3FifoGhostLazyDemotionFastAdmissionMidpointCompactHybrid(r) => Some((r, true)),

		// The reprieve stacks: one-access budget only.
		PaperPolicy::S3FifoLazyDemotionFastAdmissionMidpointReprieveCompactHybrid(r)
		| PaperPolicy::S3FifoLazyDemotionFastAdmissionReprieveCompactHybrid(r)
		| PaperPolicy::S3FifoLazyDemotionReprieveCompactHybrid(r)
		| PaperPolicy::S3FifoLazyDemotionFastAdmissionSplitSlowReprieveCompactHybrid(r) => Some((r, false)),

		_ => None,
	}
}

/// The engine every hybrid design runs on: `new`/`with_hasher`, the cache
/// operations, and the single `hybrid_stats()` accessor. The design is not
/// chosen here -- it arrives as the `PaperPolicy` argument to `new`, is stored
/// in `AtomicStatus`, and is consulted at runtime for the two things that
/// still vary: which stack `init_policy_stack` builds, and which arm
/// `hybrid_policy::admission_tier` takes inside `set()`.
///
/// Only one other impl block on this type exists, below: the size-split
/// design's `new_sized_compact`/`with_hasher_sized_compact`, which take three sizing scalars
/// instead of one and so cannot share this block's constructor.
#[cfg(feature = "hybrid_cache_common")]
impl<K, S> PaperCache<K, TieredBuffer, S>
where
	K: 'static + Eq + Hash + TypeSize + Clone + Send + Sync,
	S: Default + Clone + BuildHasher + Send + Sync + 'static,
{
	/// Creates an empty tiered cache running the given hybrid `policy`, with
	/// overall byte budget `max_size` and initial fast-tier budget
	/// `fast_tier_size` (adjustable afterward via
	/// [`Self::set_fast_tier_size`]). Policy parameters (`k_in`, ghost
	/// ratios, `promote_k`, ...) travel inside the [`PaperPolicy`] value.
	///
	/// The size-split design has its own constructor,
	/// [`Self::new_sized_compact`], because it takes three sizing scalars
	/// rather than one.
	///
	/// # Errors
	///
	/// [`CacheError::InvalidPolicy`] if `policy` is not a hybrid design (or
	/// is the size-split design, which `new_sized_compact` serves), if its
	/// parameters are
	/// out of range, or -- for the s3-fifo designs that size a main queue at
	/// `(1 - ratio) * max_size` -- if that budget truncates to zero at this
	/// `max_size`, which would leave the eviction loop unable to free
	/// anything. Note the ratio bound alone cannot catch the last case, since
	/// it depends on a `max_size` the policy never sees; a zero-length
	/// ONE-ACCESS queue is legal, being exactly what `ratio == 0.0` asks for.
	/// [`CacheError::ZeroCacheSize`]/[`CacheError::InvalidFastTierSize`] as
	/// for every other constructor.
	pub fn new(
		max_size: CacheSize,
		fast_tier_size: CacheTierSize,
		policy: PaperPolicy,
	) -> Result<Self, CacheError> {
		Self::with_hasher(max_size, fast_tier_size, policy, Default::default())
	}

	/// Creates an empty tiered cache with the supplied hasher. See [`Self::new`].
	pub fn with_hasher(
		max_size: CacheSize,
		fast_tier_size: CacheTierSize,
		policy: PaperPolicy,
		hasher: S,
	) -> Result<Self, CacheError> {
		Self::new_hybrid(max_size, fast_tier_size, policy, hasher, None)
	}

	/// [`Self::new`], with an admission configuration (S5): the metadata
	/// model, the metadata floor, what a new key whose metadata would not fit
	/// gets, and the waits. See [`GateConfig`]. The configuration is used as
	/// given: the `PAPER_GATE_*` environment variables, which a cache built
	/// with [`Self::new`] applies over the defaults, are not consulted for it.
	///
	/// # Errors
	///
	/// As [`Self::new`], and [`CacheError::InvalidGateConfig`] for a
	/// configuration `GateConfig::validate` refuses.
	pub fn new_with_gate(
		max_size: CacheSize,
		fast_tier_size: CacheTierSize,
		policy: PaperPolicy,
		gate: GateConfig,
	) -> Result<Self, CacheError> {
		Self::new_hybrid(max_size, fast_tier_size, policy, Default::default(), Some(gate))
	}

	/// [`Self::new_with_gate`] with the supplied hasher.
	pub fn with_hasher_and_gate(
		max_size: CacheSize,
		fast_tier_size: CacheTierSize,
		policy: PaperPolicy,
		hasher: S,
		gate: GateConfig,
	) -> Result<Self, CacheError> {
		Self::new_hybrid(max_size, fast_tier_size, policy, hasher, Some(gate))
	}

	/// The construction every tiered constructor shares, once its arguments are
	/// validated: the object map, the status, the overhead manager, the
	/// registration as a tiered cache, the admission configuration, whatever
	/// sizes `configure` records on the status -- all before the workers exist,
	/// since the policy worker's construction publishes the first figures -- and
	/// the worker fanout with the tier migration.
	///
	/// The caller broadcasts the sizes to the workers afterwards.
	fn build_tiered(
		max_size: CacheSize,
		policy: PaperPolicy,
		hasher: S,
		gate: Option<GateConfig>,
		configure: impl FnOnce(&AtomicStatus),
	) -> Result<Self, CacheError> {
		let policies = [policy];

		let objects = new_hybrid_object_map();

		// SPLIT_F14: the map's tables store no hash and rehash keys as the
		// cache does (a map without them ignores this).
		#[cfg(feature = "tiered_object_map")]
		objects.set_rehash(Arc::new(CacheRehash(hasher.clone())));

		// Whole-shard heat ranking (SPLIT_SHARD_HEAT_MS): the map ranks its
		// shards on a thread of its own, apart from the policy worker.
		#[cfg(feature = "tiered_object_map")]
		crate::tiered_object_map::TieredObjectMap::start_heat_thread(&objects);
		let status = Arc::new(AtomicStatus::new(max_size, &policies, policy)?);

		// SCRATCH (bp-promoload, sl): sampled LRU's clock (`crate::sampled`; nothing unless PAPER_SAMPLED=1).
		crate::sampled::start_ticker();

		// ldg: the promotion ledger's settings, read once (`LEDGER on` / `LEDGER WARNING`; its controller runs on the
		// ticker's thread).
		let _ = crate::ledger::on();

		let overhead_manager = Arc::new(OverheadManager::new(&status));

		// A TIERED cache: counted in `phys::live_tiered_caches` until its
		// status is freed, and its per-object reservation recorded for
		// `effective_fast_capacity` -- the figure `init_policy_stack` hands
		// the stack, from the same function.
		status.register_tiered_cache(
			crate::object::overhead::get_hybrid_dram_shared_overhead(&policy) as CacheSize,
		);

		// S5: the admission configuration, on the status before the policy
		// worker exists -- its construction publishes the first figures.
		install_gate(&status, gate)?;

		configure(&status);

		// The worker migrates a value by reallocating it into the target tier's
		// representation. That must preserve byte length exactly: both
		// `status.base_used_size` and the active stack's own per-key size
		// bookkeeping assume a migration never changes an object's accounted
		// size. The migration returns `None` when the value is already in the
		// requested tier, in which case the worker skips the swap entirely.
		//
		// This is the only place the check can live: the worker is generic
		// over `V` and cannot ask an arbitrary value which tier it occupies,
		// which is why a stack emitting a migration for an already-correctly
		// -placed object used to cost a full allocate-and-memcpy that produced
		// a byte-identical object at a new address. `LfuCompactHybridStack`
		// did exactly that on every latched admission (445,465,067 migrations
		// against ~448M sets on cluster12 before it was fixed at source), and
		// `TwoQCompactHybridStack` still reaches this case legitimately under a
		// lookaside workload: `admission_tier` returns `Fast` for a re-set --
		// correct, since the key is now MRU -- so `set()` has already built
		// the bytes in DRAM by the time `touch_main_fast` emits its
		// `(key, Tier::Fast)` promotion.
		let workers = WorkerFanout::new_with_tier_migration(
			&objects,
			&status,
			&overhead_manager,
		)?;

		// Annotated, and load-bearing: it pins `V` to `TieredBuffer` for the
		// `broadcast` calls after this returns, where nothing else would.
		#[cfg(all(feature = "gate_ts", feature = "hybrid_cache_common"))]
		status.start_gate_ts();

		// ldg: the fast tier's capacity, for the promotion ledger's warm band (`crate::ledger::note_fast_capacity`:
		// prints `LEDGER warm on` once; nothing unless PAPER_LEDGER_WARM=1 took).
		crate::ledger::note_fast_capacity(match status.effective_fast_capacity() as u64 {
			0 => status.whole_fast_tier_capacity() as u64,
			eff => eff,
		});

		let cache: Self = Self::assemble(objects, status, overhead_manager, workers, hasher);

		Ok(cache)
	}

	// The size-split design doesn't call this: it needs three sizing
	// scalars (two independent fast-segment capacities + a threshold)
	// threaded to three different places rather than this method's single
	// `CacheTierSize`, so it has its own bespoke `new_sized_hybrid` instead
	// (see the size-split impl block below).
	#[cfg(feature = "hybrid_cache_common")]
	fn new_hybrid(
		max_size: CacheSize,
		fast_tier_size: CacheTierSize,
		policy: PaperPolicy,
		hasher: S,
		gate: Option<GateConfig>,
	) -> Result<Self, CacheError> {
		if max_size == 0 {
			return Err(CacheError::ZeroCacheSize);
		}

		// The size-split design needs three sizing scalars and has its own
		// constructor (`new_sized_compact`); everything non-hybrid is simply
		// not a tiered design.
		if !policy.is_hybrid()
			|| matches!(policy, PaperPolicy::LruSizedCompactHybrid)
		{
			return Err(CacheError::InvalidPolicy);
		}

		// Parameter ranges the per-design constructors used to enforce:
		// every ratio-shaped parameter lives in [0, 1], and a promotion
		// threshold of zero degenerates to plain LRU and is rejected rather
		// than silently meaning something else.
		if !params_ok(policy) {
			return Err(CacheError::InvalidPolicy);
		}

		let fast_capacity = fast_tier_size.to_bytes();

		if fast_capacity == 0 || fast_capacity > max_size {
			return Err(CacheError::InvalidFastTierSize);
		}

		// The main budget is a truncating cast, so a ratio well inside (0, 1)
		// still rounds it to zero when `max_size` is small enough: 1 - 0.9995
		// of 1_000 is 0.5, which truncates to 0. That is the same
		// zero-capacity main queue the endpoint exclusion above prevents,
		// reached by a different route, and no bound on the ratio alone can
		// catch it -- whether a ratio is too extreme depends on `max_size`,
		// which the policy parser never sees. This is the only place both are
		// known.
		//
		// Only the MAIN budget is checked. A one-access budget of zero is not
		// a failure: it is what `ratio == 0.0` asks for, it is documented and
		// tested as legal, and it degrades cleanly -- every insert goes
		// straight to main, which holds the entire budget. Rejecting it here
		// would have made this contradict the parser.
		//
		// Deliberately after the `max_size == 0` and fast-tier checks, so a
		// zero-sized cache still reports `ZeroCacheSize`/`InvalidFastTierSize`
		// rather than being re-diagnosed as a bad ratio.
		if let Some((ratio, sizes_main)) = s3_fifo_queue_budgets(policy) {
			if sizes_main && ((1.0 - ratio) * max_size as f64) as CacheSize == 0 {
				return Err(CacheError::InvalidPolicy);
			}
		}

		// Requirement: fast-tier size is runtime-configurable (not baked
		// into the policy string, unlike e.g. `TwoQ`/`SThreeFifo`), so the
		// requested capacity is recorded on the shared status immediately;
		// `init_policy_stack`'s 20%-of-max_size default (see
		// `policy_stack/mod.rs`) is overridden below via `ResizeFastTier`.
		let cache = Self::build_tiered(max_size, policy, hasher, gate, |status| {
			status.set_fast_tier_capacity(fast_capacity);
		})?;

		cache.broadcast(WorkerEvent::ResizeFastTier(fast_capacity))?;

		Ok(cache)
	}

	/// Sets the supplied key and value in the cache.
	///
	/// Decided from the value's LENGTH before anything is allocated
	/// (`begin_set`, S5): the size checks; for a NEW key near the metadata
	/// ceiling, the metadata cap; the tier, by `hybrid_policy::admission_tier`,
	/// whose match arm for the cache's policy carries that design's admission
	/// rule; structural slow placement -- a value larger than an empty fast
	/// tier is built in the slow tier and placed there; and, for a value to be
	/// built in the fast tier, the byte gate, which holds it to the tier's
	/// budget and WAITS, FIFO, while the tier is over it, until demotions free
	/// room (`GateConfig::mode`). Then the value is built and published
	/// (`commit`). It is `reserve_set` with no deadline, the value copied from
	/// `value` into its allocation, and `commit`: a server that would rather
	/// admit a set BEFORE it reads the value's bytes does those steps itself
	/// (see [`PaperCache::reserve_set`]).
	///
	/// # Errors
	///
	/// [`CacheError::ExceedingValueSize`] for a value the cache could not hold:
	/// its accounted size is over the eviction threshold, `EVICTION_HIGH_WATERMARK`
	/// (0.98 by default) of the cache's maximum size (refused before it is
	/// built); [`CacheError::ZeroValueSize`]
	/// as before (a zero base size, which no object has -- an empty value is
	/// stored); [`CacheError::MetadataOverflow`] for a new key whose metadata
	/// would not fit (see [`GateConfig::on_metadata_overflow`]);
	/// [`CacheError::FastTierStalled`] when the set waited for room in the fast
	/// tier and nothing was freed for the gate's `stall_window` once the policy
	/// worker had caught up, or the worker hung (see
	/// [`GateConfig::on_stall`]); [`CacheError::Internal`] if the policy worker
	/// is gone while this set waits, or a worker could not be told.
	pub fn set(&self, key: K, value: &[u8], ttl: Option<u32>) -> Result<(), CacheError> {
		// sw: one in a few of a thread's SETs is timed for the switchback guard (`crate::swb`; off: nothing).
		let t0 = crate::swb::set_begin();
		let out = self
			.begin_set(&key, value.len(), ttl)
			.and_then(|admission| self.commit(admission, crate::permit::PermitKey::Owned(key), value));

		crate::swb::set_end(t0);
		out
	}

	/// The admission half of `set` (S5): everything decided from `key`, the
	/// value's length and its ttl, before anything is allocated -- the size
	/// checks, the metadata cap (waiting in the metadata lane under
	/// `EvictToFit`), `admission_tier`, the structural check
	/// (`gate::decide`) -- and, for a value to be built fast, the byte gate
	/// (`admit_bytes`, B2), which may wait in the bytes lane. No lock is held
	/// across a wait, and nothing has been allocated or sent by then.
	pub(crate) fn begin_set(&self, key: &K, len: usize, ttl: Option<u32>) -> Result<crate::gate::Admission<'_>, CacheError> {
		self.begin_set_until(self.key_figures(key), len, ttl, None)
	}

	/// What admission asks of a set's key, read off an owned one: its hash and the
	/// two figures the layout charges for it. `begin_set_until` takes these and
	/// not the key, so that a key that is not a `K` (`reserve_set_borrowed`)
	/// is admitted by the same code.
	pub(crate) fn key_figures(&self, key: &K) -> KeyFigures {
		KeyFigures {
			hashed: self.hash_key(key),
			key_size: crate::value::TieredValue::<K>::key_accounted_size_for(key),
			prefix: crate::value::TieredValue::<K>::item_prefix_bytes_for(key),
		}
	}

	/// `begin_set` with a deadline (S9, `reserve_set`): the waits -- in the
	/// metadata lane, and in the bytes lane -- end at `deadline` at the latest,
	/// each with its own lane's error: `MetadataOverflow` from the metadata
	/// lane, `FastTierStalled` from the bytes lane, exactly what each returns
	/// when its own watchdog gives up -- and, unlike the watchdog's, never an
	/// `on_stall` action (a set that is out of time is not built slow or
	/// admitted over the budget). A deadline that has already passed waits not
	/// at all: a set that would wait fails at once. `None` is `begin_set`.
	pub(crate) fn begin_set_until(
		&self,
		key: KeyFigures,
		len: usize,
		ttl: Option<u32>,
		deadline: Option<std::time::Instant>,
	) -> Result<crate::gate::Admission<'_>, CacheError> {
		use crate::gate::{self, Verdict};

		let hashed = key.hashed;

		// 0. The size checks, with today's predicates.
		let Some(base) = self.overhead_manager.base_size_with(key.key_size, key.prefix, len, ttl) else {
			return Err(CacheError::ExceedingValueSize);
		};

		if base == 0 {
			return Err(CacheError::ZeroValueSize);
		}

		if self.status.exceeds_eviction_threshold(base) {
			return Err(CacheError::ExceedingValueSize);
		}

		// SCRATCH (bp-promoload, lx): the total-size throttle (`crate::total_gate`, PAPER_TOTAL_GATE=1): wait,
		// before anything else is decided, while this object would put the cache over max_size, whatever its tier.
		crate::total_gate::wait(&self.status, base as u64, deadline)?;

		let sizes = gate::Sizes {
			base,
			resident: self.overhead_manager.dram_resident_size_with(key.key_size, ttl),
			value: crate::phys::value_charge_with(key.prefix, len as ObjectSize),
		};

		let gate = self.status.gate();
		let mut lane: Option<gate::LaneGuard<'_>> = None;
		let mut last_evicted: Option<u64> = None;

		// 1-3. The metadata cap -- a new key at the ceiling waits in the
		// metadata lane under `EvictToFit` -- the design's tier and the
		// structural check.
		let (tier, placement) = loop {
			let head = lane.as_ref().is_some_and(|place| place.is_head());

			match gate::decide(&self.status, &self.objects, hashed, &sizes, head)? {
				Verdict::Admit { tier, placement } => break (tier, placement),

				// `EvictToFit`: a new key at the ceiling waits in FIFO order.
				Verdict::NeedsRoom => {
					if gate.worker_gone() {
						return Err(CacheError::Internal);
					}

					let config = gate.config();

					// `stall_window` 0 never waits: a MakeRoom would evict the
					// policy's victim for a set that then fails without waiting
					// for it (the correctness review). It fails at once and
					// evicts nothing, as `Error` does.
					if config.stall_window.is_zero() {
						gate.count_overflow();
						return Err(CacheError::MetadataOverflow);
					}

					// S9: out of time. The same error as the lane's watchdog.
					if deadline.is_some_and(|deadline| std::time::Instant::now() >= deadline) {
						gate.count_overflow();
						return Err(CacheError::MetadataOverflow);
					}

					match &lane {
						None => lane = Some(gate.meta_lane.enqueue()),

						// Behind another new key: woken when the head leaves.
						Some(place) if !place.is_head() => {
							gate::park(gate::until(std::time::Duration::from_millis(100), deadline))
						},

						// The head: ask the worker to evict for it, and wait. A
						// request that evicted nothing, with the ceiling still
						// shut, is the end: there is nothing to make room from.
						Some(_) => {
							if last_evicted == Some(0) {
								gate.count_make_room_failure();
								return Err(CacheError::MetadataOverflow);
							}

							let request = gate.next_room_request();

							gate.count_make_room_request();
							self.broadcast(WorkerEvent::MakeRoom(request))?;
							self.status.kick_policy_worker();

							last_evicted = Some(gate::await_room(gate, request, &config, deadline)?);
						},
					}
				},
			}
		};

		// The metadata lane's place, if any, is released here -- waking the
		// next -- before the byte gate: a set never waits in one lane holding a
		// place in the other.
		drop(lane);

		// SCRATCH (bp-promoload, sl): sampled LRU (`crate::sampled`): this set makes its own room -- evicts
		// while it would put the cache over its limit, demotes while a fast value would put the fast tier over its
		// target -- and takes no byte-gate reservation.
		#[cfg(feature = "tiered_object_map")]
		if crate::sampled::on() {
			#[cfg(feature = "get_stages")]
			crate::set_stages::mark(crate::set_stages::ADMIT);

			let tier = self.sampled_make_room(&sizes, tier);

			#[cfg(feature = "get_stages")]
			{
				crate::set_stages::mark(crate::set_stages::PLACE);
				crate::set_stages::set_tier(tier);
			}

			return Ok(gate::Admission { hashed, tier, placement, len, ttl, sizes, reservation: gate::Reservation::none() });
		}

		// SCRATCH (bp-promoload, wf): fixed placement + policy-worker eviction (`crate::worker_fixed`): static
		// placement's tier and no byte-gate reservation -- a set never waits on the gate. The policy worker evicts;
		// nothing moves.
		if crate::worker_fixed::on() {
			let tier = self.worker_fixed_tier(&sizes, tier);

			return Ok(gate::Admission { hashed, tier, placement, len, ttl, sizes, reservation: gate::Reservation::none() });
		}

		// 4. The byte gate (B2), for a value to be built fast.
		let (tier, placement, reservation) = match tier {
			Tier::Fast => self.admit_bytes(hashed, &sizes, deadline)?,
			Tier::Slow => (tier, placement, gate::Reservation::none()),
		};

		Ok(gate::Admission { hashed, tier, placement, len, ttl, sizes, reservation })
	}

	/// SCRATCH (bp-promoload, mr): starts sampled tiering's background threads once, when either low mark is
	/// set: each runs `sampled_room::bg_pass` on weak handles (it ends with the cache), sleeping `bg_sleep_us`
	/// after a pass that found nothing to do.
	#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
	fn sampled_bg_start(&self, cfg: &crate::sampled::Config) {
		if cfg.bg_fast_low <= 0.0 && cfg.bg_total_low <= 0.0 {
			return;
		}

		self.sampled_bg.get_or_init(|| {
			for i in 0..cfg.bg_threads {
				let objects = Arc::downgrade(&self.objects);
				let status = Arc::downgrade(&self.status);
				let overhead_manager = self.overhead_manager.clone();
				let cfg = *cfg;
				let sleep = std::time::Duration::from_micros(cfg.bg_sleep_us);

				std::thread::Builder::new()
					.name(format!("sampled-bg-{i}"))
					.spawn(move || loop {
						let (Some(objects), Some(status)) = (objects.upgrade(), status.upgrade()) else { return };
						let did = crate::sampled_room::bg_pass(&objects, &status, &overhead_manager, &cfg);

						drop((objects, status));

						if did == 0 {
							std::thread::sleep(sleep);
						}
					})
					.expect("spawn a sampled-bg thread");
			}
		});
	}

	/// SCRATCH (bp-promoload, epr): starts periodic re-placement's mover thread once, when `PAPER_EPOCH=1`
	/// (`crate::epoch::mover`, on weak handles: it ends with the cache).
	#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
	fn epoch_start(&self) {
		if !crate::epoch::on() {
			return;
		}

		static STARTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();

		STARTED.get_or_init(|| {
			let objects = Arc::downgrade(&self.objects);
			let status = Arc::downgrade(&self.status);

			std::thread::Builder::new()
				.name("epoch-mover".into())
				.spawn(move || crate::epoch::mover(objects, status))
				.expect("spawn the epoch-mover thread");
		});
	}

	/// SCRATCH (bp-promoload, sl): `begin_set`'s room in sampled mode (`crate::sampled`): evicts the oldest
	/// sampled slow object while this set would put the cache over `high x max_size`, then -- for a value to be
	/// built fast -- demotes the oldest sampled fast object while it would put the fast tier's value bytes over
	/// `fast_frac x eff`. At most `max_per_set` victims in all; the next set carries on.
	#[cfg(feature = "tiered_object_map")]
	fn sampled_make_room(&self, sizes: &crate::gate::Sizes, tier: Tier) -> Tier {
		use crate::sampled::{self, Stat};

		let Some(cfg) = sampled::config() else { return tier };

		// mr: the background threads, when asked for (`crate::sampled_room`).
		#[cfg(feature = "hybrid_cache_common")]
		self.sampled_bg_start(cfg);

		// epr: the re-placement mover, when asked for (`crate::epoch`).
		#[cfg(feature = "hybrid_cache_common")]
		self.epoch_start();

		let mut left = cfg.max_per_set;
		let policy = self.status.policy();
		let limit = (self.status.max_size() as f64 * cfg.high) as u64;
		let base = sizes.base as u64;

		if self.status.used_size(&policy) as u64 + base > limit {
			sampled::count(Stat::SetsOverMax, 1);

			while self.status.used_size(&policy) as u64 + base > limit {
				if left == 0 {
					sampled::count(Stat::SetsCapped, 1);
					return self.sampled_fixed_tier(cfg, sizes, tier);
				}

				left -= 1;

				if !self.sampled_evict_one(cfg.n) {
					break;
				}
			}
		}

		#[cfg(feature = "get_stages")]
		crate::set_stages::mark(crate::set_stages::EVICT);

		if cfg.fixed || tier != Tier::Fast {
			return self.sampled_fixed_tier(cfg, sizes, tier);
		}

		let eff = match self.status.effective_fast_capacity() as u64 {
			0 => self.status.whole_fast_tier_capacity() as u64,
			eff => eff,
		};
		let target = (eff as f64 * cfg.fast_frac) as i64;
		let value = sizes.value as i64;

		// The folded total first (one load, within 2 MiB), then the exact one while demoting: the folded one need
		// not move for a single demotion.
		if crate::phys::fast_bytes_approx() + value <= target {
			return tier;
		}

		sampled::count(Stat::SetsOverFast, 1);
		#[cfg(feature = "get_stages")]
		crate::set_stages::note_exact();

		while crate::phys::fast_bytes_signed() + value > target {
			if left == 0 {
				sampled::count(Stat::SetsCapped, 1);
				return tier;
			}

			left -= 1;

			if !self.sampled_demote_one(cfg.demote_n) {
				break;
			}
		}

		// bw: the move budget refused this set's room: build it slow rather than past the fast tier's target.
		if crate::mig_bw::on() && crate::phys::fast_bytes_signed() + value > target {
			crate::mig_bw::count_slow_set();
			return Tier::Slow;
		}

		tier
	}

	/// SCRATCH (bp-promoload, wf): fixed placement's tier (`crate::worker_fixed`, PAPER_WORKER_FIXED=1): static
	/// placement's rule (`sampled_fixed_tier`'s, `worker_fixed::fits_fast`) -- a value the design would build fast is
	/// built slow when it would put the fast tier's value bytes over `fast_frac x eff`. Nothing is demoted or evicted
	/// for it here: the policy worker evicts. A slow value, as it came.
	fn worker_fixed_tier(&self, sizes: &crate::gate::Sizes, tier: Tier) -> Tier {
		if tier != Tier::Fast {
			return tier;
		}

		// nft: no fast tier (`PAPER_NO_FAST_TIER=1`): every value slow.
		if crate::worker_fixed::no_fast_tier() {
			return Tier::Slow;
		}

		let fits = crate::worker_fixed::fits_fast(
			self.status.effective_fast_capacity() as u64,
			self.status.whole_fast_tier_capacity() as u64,
			crate::worker_fixed::fast_frac(),
			sizes.value as i64,
			crate::phys::fast_bytes_approx,
			crate::phys::fast_bytes_signed,
		);

		match fits {
			true => Tier::Fast,
			false => Tier::Slow,
		}
	}

	/// SCRATCH (bp-promoload, st): static placement's tier (`PAPER_SAMPLED_STATIC=1`): a value the design would
	/// build fast is built slow when it would put the fast tier's value bytes over `fast_frac x eff`; nothing is
	/// demoted for it. Off (or a slow value), `tier` as it came.
	#[cfg(feature = "tiered_object_map")]
	fn sampled_fixed_tier(&self, cfg: &crate::sampled::Config, sizes: &crate::gate::Sizes, tier: Tier) -> Tier {
		use crate::sampled::{self, Stat};

		// q3: three-queue S3-FIFO: every new item is built slow (small and main are slow); the fast tier is the hot
		// pool, which only promotions fill.
		if sampled::s3() {
			if tier == Tier::Fast {
				sampled::count(Stat::StaticSlowSets, 1);
			}

			return Tier::Slow;
		}

		if !cfg.fixed || tier != Tier::Fast {
			// lct: a SET the design builds slow is a SET to CXL (`crate::lct::note_set`; off: nothing).
			if cfg.fixed && crate::lct::active() {
				crate::lct::note_set(tier == Tier::Fast, false);
			}

			return tier;
		}

		// sf: `PAPER_SAMPLED_SET_SLOW_AFTER_FILL=1`: once DRAM has filled the first time, every SET goes to CXL, so
		// the DRAM room evictions free is left to promotions.
		if sampled::set_slow_after_fill() && sampled::dram_filled() {
			sampled::count(Stat::StaticSlowSets, 1);
			return Tier::Slow;
		}

		let eff = match self.status.effective_fast_capacity() as u64 {
			0 => self.status.whole_fast_tier_capacity() as u64,
			eff => eff,
		};
		// lcb: the SET line -- the band's when one is on (`crate::band`, PAPER_BAND_SET_FRAC), else fast_frac.
		let target = (eff as f64 * crate::band::set_frac(cfg.fast_frac)) as i64;
		let value = sizes.value as i64;
		// epr: the bytes the re-placement mover holds for a promotion's room (0 unless it is making one).
		let reserved = crate::epoch::reserved();
		let lct = crate::lct::active();

		if lct {
			crate::lct::note_target(target);
		}

		if crate::phys::fast_bytes_approx() + value + reserved <= target {
			if lct {
				crate::lct::note_set(true, false);
			}

			return tier;
		}

		// st: the estimate says DRAM is full, so the exact count is read (`crate::set_stages::note_exact`).
		#[cfg(feature = "get_stages")]
		crate::set_stages::note_exact();

		if crate::phys::fast_bytes_signed() + value + reserved <= target {
			if lct {
				crate::lct::note_set(true, false);
			}

			return tier;
		}

		if reserved > 0 && crate::phys::fast_bytes_signed() + value <= target {
			crate::epoch::note_reserve_hit();
		}

		if lct {
			crate::lct::note_set(false, true);
		}

		// lcb: a slow SET under a band, and whether the band alone sent it slow (`crate::band`; off: nothing).
		crate::band::note_slow_set(eff, value);

		// sf: DRAM is full: the first time marks it filled (`sampled::dram_filled`).
		sampled::mark_dram_filled();
		sampled::count(Stat::StaticSlowSets, 1);
		Tier::Slow
	}

	/// SCRATCH (bp-promoload, po): the victim of `tier` and the rows its sample read. Without a pool
	/// (`PAPER_SAMPLED_POOL=0`), the sample's oldest. With one, every row the sample read is offered to this
	/// thread's pool for `tier`, and the pool's oldest goes once a fresh read of it agrees: a candidate gone or now
	/// in the other tier is dropped, one touched since goes back in with its new stamp, and the next is tried (the
	/// pool's size and one more at most). Nothing live in the pool: a fresh sample's oldest, as without one.
	#[cfg(feature = "tiered_object_map")]
	fn sampled_pick(&self, tier: Tier, n: usize, now: u32) -> Option<(HashedKey, u32, usize)> {
		use crate::sampled::{self, Stat};

		let cap = sampled::config().map_or(0, |c| c.pool);

		if cap == 0 {
			return self.objects.sample_oldest(tier, n, sampled::rand(), now);
		}

		sampled::with_pool(tier == Tier::Slow, |pool| {
			let read = self.objects.sample_each(tier, n, sampled::rand(), |key, stamp| pool.offer(cap, now, key, stamp));

			for _ in 0..=cap {
				let Some((key, stamp)) = pool.take_oldest(now) else { break };

				sampled::count(Stat::PoolPeeks, 1);

				match self.objects.sampled_peek(key) {
					Some((t, s)) if t == tier && s == stamp => return Some((key, sampled::rank(now, stamp), read)),
					Some((t, s)) if t == tier => {
						sampled::count(Stat::PoolTouched, 1);
						pool.offer(cap, now, key, s);
					},
					_ => sampled::count(Stat::PoolStale, 1),
				}
			}

			self.objects.sample_oldest(tier, n, sampled::rand(), now).map(|(key, rank, more)| (key, rank, read + more))
		})
	}

	/// SCRATCH (bp-promoload, sl): evicts the oldest of a sample of slow objects (of fast ones when no slow row
	/// is found), as the policy worker's eviction does: the map's removal and the status refund. `false` when
	/// the samples found nothing at all.
	#[cfg(feature = "tiered_object_map")]
	fn sampled_evict_one(&self, n: usize) -> bool {
		use crate::sampled::{self, Stat};

		// q3: three-queue S3-FIFO's own rules (`crate::sampled_room::s3_evict_one`).
		#[cfg(feature = "hybrid_cache_common")]
		if sampled::s3() {
			return crate::sampled_room::s3_evict_one(&self.objects, &self.status, &self.overhead_manager, n);
		}

		// st: static placement (`PAPER_SAMPLED_STATIC=1`): the oldest of both tables' samples, whatever its tier.
		if sampled::fixed() {
			let Some((key, _rank, tier, read)) = self.objects.sample_oldest_any(n, sampled::rand(), sampled::now()) else {
				sampled::count(Stat::EvictEmpty, 1);
				return false;
			};

			sampled::count(Stat::EvictSamples, read as u64);
			sampled::count(if tier == Tier::Fast { Stat::StaticEvictFast } else { Stat::StaticEvictSlow }, 1);

			match erase_sized(&self.objects, &self.status, &self.overhead_manager, Some(EraseKey::Hashed(key))) {
				Ok(_) => {
					self.status.record_hybrid_eviction();
					sampled::count(Stat::Evicted, 1);
				},
				Err(_) => sampled::count(Stat::EvictNoop, 1),
			}

			return true;
		}

		let now = sampled::now();
		let pick = match self.sampled_pick(Tier::Slow, n, now) {
			Some(pick) => Some(pick),
			None => {
				sampled::count(Stat::EvictFromFast, 1);
				self.sampled_pick(Tier::Fast, n, now)
			},
		};

		let Some((key, _rank, read)) = pick else {
			sampled::count(Stat::EvictEmpty, 1);
			return false;
		};

		sampled::count(Stat::EvictSamples, read as u64);

		match erase_sized(&self.objects, &self.status, &self.overhead_manager, Some(EraseKey::Hashed(key))) {
			Ok(_) => {
				self.status.record_hybrid_eviction();
				sampled::count(Stat::Evicted, 1);
			},
			Err(_) => sampled::count(Stat::EvictNoop, 1),
		}

		true
	}

	/// SCRATCH (bp-promoload, sl): demotes the oldest of a sample of fast objects, here and now, through the
	/// migration consumers' own apply (copy to the slow tier, swap under the shard's write lock). `false` when
	/// the samples found nothing at all.
	#[cfg(feature = "tiered_object_map")]
	fn sampled_demote_one(&self, n: usize) -> bool {
		use crate::sampled::{self, Stat};

		// bw: no move budget left (`crate::mig_bw`): no sample, no demotion.
		if !crate::mig_bw::has_budget() {
			return false;
		}

		let Some((key, rank, read)) = self.sampled_pick(Tier::Fast, n, sampled::now()) else {
			sampled::count(Stat::DemoteEmpty, 1);
			return false;
		};

		sampled::count(Stat::DemoteSamples, read as u64);

		if crate::worker::apply_migration_with(&self.objects, key, Tier::Slow, self.status.migstats(), None) {
			self.status.record_hybrid_demotion();
			sampled::count(Stat::Demoted, 1);
			sampled::note_demoted(sampled::since_from_rank(rank));
		} else {
			sampled::count(Stat::DemoteNoop, 1);
		}

		true
	}

	/// Step 4 of `begin_set` (S5, commit B2): the byte gate, for a value to be
	/// built FAST (see `crate::gate`'s module doc). One attempt -- the fast
	/// path, one relaxed load, or the exact path -- and, when the tier is over
	/// its budget, a WAIT in FIFO order in the bytes lane, until demotions free
	/// room: woken by a consumer's landed demotion, the worker's pass, a
	/// released reservation or a wipe, and at every wake the tier and the
	/// structural check decided again (a value that no longer fits even an
	/// empty tier leaves as a structural set, built slow). The no-progress
	/// watchdog ends a wait with nothing freed per `GateConfig::on_stall`;
	/// `stall_window` 0 acts at once, without waiting. `Internal` if the policy
	/// worker is gone. Returns the tier and placement to build with and the
	/// bytes held for the value until it is built. A `deadline` (S9) ends the
	/// wait with `FastTierStalled` -- before it starts, if it has passed --
	/// whatever `on_stall` is.
	fn admit_bytes(
		&self,
		hashed: HashedKey,
		sizes: &crate::gate::Sizes,
		deadline: Option<std::time::Instant>,
	) -> Result<(Tier, crate::worker::Placement, crate::gate::Reservation<'_>), CacheError> {
		use crate::gate::{self, Bytes, Watch};
		use crate::worker::Placement;

		let gate = self.status.gate();
		let v = sizes.value;
		let p = crate::phys::fast_bytes_signed;
		let kick = || self.status.kick_policy_worker();

		if let Bytes::Admit(reservation) = gate.admit_bytes(v, false, p, kick) {
			return Ok((Tier::Fast, Placement::Normal, reservation));
		}

		let config = gate.config();

		// S9: out of time before a wait begins.
		if deadline.is_some_and(|deadline| std::time::Instant::now() >= deadline) {
			return Err(CacheError::FastTierStalled);
		}

		// `stall_window` 0: never wait -- a set that would wait acts at once.
		if config.stall_window.is_zero() {
			return gate.on_stall(v, config.on_stall);
		}

		let mut waiter = gate::Waiter::enqueue(gate);
		self.status.kick_policy_worker();

		// `PAPER_GATE_HANDOFF`: spin before parking; admit followers that fit.
		let handoff = gate::handoff();

		if handoff.batch {
			waiter.describe(v, hashed);
		}

		// `gate_wake`: this wait's record, ended (admitted or not) on drop.
		#[cfg(feature = "gate_wake")]
		let mut record = crate::gate_wake::Record::new(gate.wake_lane_len());

		loop {
			if gate.worker_gone() {
				return Err(CacheError::Internal);
			}

			// 2-3 again: the tier and the structural check can have moved while
			// this set waited.
			let (tier, placement) = gate::place(&self.status, &self.objects, hashed, sizes, gate.word());

			// A batch grant: bytes already reserved for this set. Slow now: they
			// go back (the reservation dropped at once).
			if let Some(granted) = waiter.take_grant() {
				let reservation = gate.granted_reservation(granted);

				if tier == Tier::Slow {
					drop(reservation);
					return Ok((tier, placement, gate::Reservation::none()));
				}

				waiter.admitted();
				#[cfg(feature = "gate_wake")]
				record.admitted();
				gate.grant_followers(&waiter, hashed);
				return Ok((Tier::Fast, Placement::Normal, reservation));
			}

			if tier == Tier::Slow {
				return Ok((tier, placement, gate::Reservation::none()));
			}

			// No kick from inside the wait: the worker polls SHORT while any
			// set waits and every pass it ends wakes the head, so a kick here
			// only started its next pass at once -- the head and the worker
			// woke each other flat out, ~165,000 passes a second, for the whole
			// wait (the critic of commit C's review). The first attempt's near
			// kick and the kick at enqueue stay.
			let head = waiter.is_head();

			#[cfg(feature = "gate_wake")]
			record.try_as(head);

			if let Bytes::Admit(reservation) = gate.admit_bytes(v, head, p, || {}) {
				waiter.admitted();
				#[cfg(feature = "gate_wake")]
				record.admitted();

				if handoff.batch {
					gate.grant_followers(&waiter, hashed);
				}

				return Ok((Tier::Fast, Placement::Normal, reservation));
			}

			#[cfg(feature = "gate_wake")]
			if head {
				let (p, r, b) = gate.head_state();
				crate::gate_wake::head_waited(p, r, v, b);
			}

			let config = gate.config();

			// S9: out of time.
			if deadline.is_some_and(|deadline| std::time::Instant::now() >= deadline) {
				return Err(CacheError::FastTierStalled);
			}

			match waiter.watch(&config) {
				#[cfg(not(feature = "gate_wake"))]
				Watch::Park(timeout) => match handoff.spin {
					Some(spin) => waiter.spin_then_park(gate::until(timeout, deadline), spin, head),
					None => gate::park(gate::until(timeout, deadline)),
				},
				#[cfg(feature = "gate_wake")]
				Watch::Park(timeout) => {
					let timeout = gate::until(timeout, deadline);
					let parked = crate::gate_wake::tsc();
					match handoff.spin {
						Some(spin) => waiter.spin_then_park(timeout, spin, head),
						None => gate::park(timeout),
					}
					// Only the head takes the mark: every wake but `All` is the head's.
					let mark = if waiter.is_head() { gate.take_wake_mark() } else { 0 };
					crate::gate_wake::returned(head, parked, crate::gate_wake::ticks(timeout), mark);
				},
				Watch::Stalled => return gate.on_stall(v, config.on_stall),
			}
		}
	}

	/// The build-and-publish half of `set` (S5): builds exactly the object
	/// `begin_set` decided on -- in its tier -- inserts it, and sends its
	/// `Set`, carrying the placement. Then the set-path kick: a policy worker
	/// parked on its long idle poll is woken by the first set after it.
	///
	/// Since S9 the build is the permit's own steps -- the value's allocation
	/// (`allocate`, charged to P, the byte gate's reservation released), the
	/// copy of `value` into it, and the commit of the filled value (`PendingSet`)
	/// -- so a set from a slice and a set a server fills in place are one path.
	pub(crate) fn commit(
		&self,
		admission: crate::gate::Admission<'_>,
		key: crate::permit::PermitKey<'_, K>,
		value: &[u8],
	) -> Result<(), CacheError> {
		debug_assert_eq!(value.len(), admission.len, "commit builds the value begin_set checked");

		let mut pending = self.allocate(admission, key);

		#[cfg(feature = "get_stages")]
		crate::set_stages::mark(crate::set_stages::ALLOC);

		pending.write(value);

		#[cfg(feature = "get_stages")]
		crate::set_stages::mark(crate::set_stages::COPY);

		let committed = pending.commit();

		#[cfg(feature = "get_stages")]
		crate::set_stages::mark(crate::set_stages::INSERT);

		committed
	}

	/// The publish half of a set: `object` -- built from a value copied from a
	/// slice or written in place -- is inserted, its size charged, and its
	/// `Set` sent with `placement`; `base_size` and `dram_resident` are its
	/// `OverheadManager` figures (`begin_set`'s, or the object's own when its
	/// TTL changed after admission).
	pub(crate) fn publish_set(
		&self,
		hashed_key: HashedKey,
		object: Object<K, TieredBuffer>,
		placement: crate::worker::Placement,
		base_size: ObjectSize,
		dram_resident: ObjectSize,
	) -> Result<(), CacheError> {
		let expiry = object.expiry();
		// Where the bytes were allocated, for the worker's reconcile
		// (`WorkerEvent::Set`).
		let built = object.value().tier();

		debug_assert_eq!(self.overhead_manager.base_size(&object), base_size, "base_size_for is base_size");
		debug_assert_eq!(self.overhead_manager.dram_resident_size(&object), dram_resident);

		self.status.incr_sets();

		// The new-key rule's mark (`WorkerEvent::Set`): the landed count of
		// this key's migration bucket, read BEFORE the insert publishes the
		// value, so that a migration landing on the value is ordered after
		// this read. One load -- and none with the corrections off (the
		// default, `MIG_CORRECTIONS`), where the worker never reads it: 0.
		let mark = match self.status.corrections() {
			true => self.status.migration_in_flight().mark(hashed_key),
			false => 0,
		};

		let key_heap = object.key_heap_bytes();
		let mut old_key_heap = 0;

		// sl: a new item's access stamp (`crate::sampled`): now. q3: under S3-FIFO, small's FIFO or -- a key in the
		// ghost -- main (`crate::sampled::s3_admit`).
		if crate::sampled::on() {
			let stamp = match crate::sampled::s3() {
				true => crate::sampled::s3_admit(hashed_key, base_size as u64),
				false => crate::sampled::new_stamp(),
			};

			object.value().set_stamp(stamp);
		}

		let old_object_info = self.objects
			.insert(hashed_key, object)
			.map(|old_object| {
				// From the DRAM word where it can (`thin_header`): the replaced
				// item -- slow or fast -- is not read, and its drop below frees it
				// without reading it either.
				let (base_size, expiry) = self.overhead_manager.replaced_size_and_expiry(&old_object);

				// The map now holds the new object's key, not this one's.
				old_key_heap = old_object.key_heap_bytes();

				(base_size, expiry)
			});

		self.status.update_key_heap_bytes(key_heap as i64 - old_key_heap as i64);

		let base_size_delta = if let Some((old_object_size, _)) = old_object_info {
			base_size as i64 - old_object_size as i64
		} else {
			// A new object: near the key ceiling, the next new key's set
			// checks it (`gate::META_NEAR`).
			let before = self.status.incr_num_objects();
			self.status.gate().note_count(before.saturating_add(1));

			base_size as i64
		};

		self.status.update_base_used_size(base_size_delta);
		// sl: sampled LRU: the policy worker hears nothing (`crate::sampled`).
		if crate::sampled::on() {
			return Ok(());
		}

		self.broadcast(WorkerEvent::Set(
			hashed_key,
			base_size,
			dram_resident,
			expiry,
			old_object_info,
			built,
			mark,
			placement,
		))?;

		self.kick_idle_worker();

		Ok(())
	}

	/// The set-path kick (S5): after a `Set` is in the policy worker's
	/// channel, wakes the worker if it is parked on its long idle poll. A
	/// Dekker pair with `PolicyWorker::delay_event_loop`: the worker writes
	/// its idle bit, fences, and parks only if its channel is empty; this
	/// thread wrote the channel, fences, and reads the bit -- so at least one
	/// sees the other: the worker does not park, or it is kicked. The `swap`
	/// makes it one kick per idle spell. Per set: a fence and a relaxed load;
	/// the kick (a lock and an unpark) only on the first set after an idle
	/// spell. It restores the real-time bound S4 removed for the merged store
	/// and closes S1's up-to-1 s window in both stores.
	fn kick_idle_worker(&self) {
		std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);

		let gate = self.status.gate();

		if gate.worker_idle.load(std::sync::atomic::Ordering::Relaxed)
			&& gate.worker_idle.swap(false, std::sync::atomic::Ordering::AcqRel)
		{
			self.status.kick_policy_worker();
			gate.count_idle_kick();
		}
	}

	/// The cache's admission configuration (S5). See [`GateConfig`].
	#[must_use]
	pub fn gate_config(&self) -> GateConfig {
		self.status.gate().config()
	}

	/// Replaces the cache's admission configuration (S5): validated, stored at
	/// once (a set reads the overflow mode, `on_stall` and the waits at once),
	/// and the policy worker kicked; the metadata model and floor, and the byte
	/// gate's mode and levels, take effect at its next pass, which republishes
	/// eff, the key ceiling and the levels -- except that turning the byte gate
	/// `Off` disables it at once, releasing every waiter. The model is forced to
	/// `PerObject` under `PAPER_DISABLE_SHARED_OVERHEAD=1` whatever this says.
	///
	/// # Errors
	///
	/// [`CacheError::InvalidGateConfig`] for a configuration
	/// `GateConfig::validate` refuses.
	pub fn set_gate_config(&self, gate: GateConfig) -> Result<(), CacheError> {
		gate.validate()?;

		self.status.gate().set_config(gate);

		if gate.mode == crate::gate::GateMode::Off {
			self.status.gate().disable(crate::gate::GateState::Off);
		}

		self.status.kick_policy_worker();

		Ok(())
	}

	/// Runtime-adjusts the fast-tier byte budget. Shrinking it may trigger
	/// immediate demotions (see the active policy stack's `settle_fast_tier`).
	///
	/// # Errors
	///
	/// Returns [`CacheError::InvalidFastTierSize`] if `size` resolves to
	/// zero bytes or exceeds the cache's overall `max_size`.
	pub fn set_fast_tier_size(&self, size: CacheTierSize) -> Result<(), CacheError> {
		let bytes = size.to_bytes();

		if bytes == 0 || bytes > self.status.max_size() {
			return Err(CacheError::InvalidFastTierSize);
		}

		self.status.set_fast_tier_capacity(bytes);
		self.broadcast(WorkerEvent::ResizeFastTier(bytes))?;

		// S5: eff moved with F; the worker republishes it at its next pass.
		self.status.kick_policy_worker();

		Ok(())
	}

	/// Returns the current fast-tier byte budget.
	#[must_use]
	pub fn fast_tier_size(&self) -> CacheSize {
		self.status.fast_tier_capacity()
	}

	/// eff (S5): the fast tier's budget for VALUE bytes, `F - M_model`,
	/// saturating, as the policy worker last published it -- the figure the
	/// settles, the structural check and the metadata cap read. See
	/// `AtomicStatus::effective_fast_capacity`.
	#[must_use]
	pub fn effective_fast_capacity(&self) -> CacheSize {
		self.status.effective_fast_capacity()
	}

	/// M, the bytes this cache's own DRAM metadata structures hold (S5a), in
	/// jemalloc's usable-size unit: the object map's, the policy stack's and
	/// one value header per live object, as the policy worker last published
	/// it. See `crate::meta`.
	#[must_use]
	pub fn dram_metadata_bytes(&self) -> u64 {
		self.status.dram_metadata_bytes()
	}

	/// M's parts, and the structures on the slow node reported apart. See
	/// [`DramMetadata`].
	#[must_use]
	pub fn dram_metadata(&self) -> DramMetadata {
		self.status.dram_metadata()
	}

	/// `F - M`, saturating: the fast tier's budget for value bytes with the
	/// MEASURED metadata taken off, beside `effective_fast_capacity`'s
	/// modelled `F - L * omega`. Reporting only at this step (S5a); S5
	/// switches the budget's consumers onto it.
	#[must_use]
	pub fn effective_fast_capacity_measured(&self) -> CacheSize {
		self.status.effective_fast_capacity_measured()
	}

	/// Returns the active hybrid design's tier-movement counters and live
	/// tier gauges, in a design-neutral shape.
	///
	/// The only stats accessor there is: the per-design
	/// `<design>_hybrid_stats()` methods and the `<Design>HybridStats` aliases
	/// were removed with the runtime-policy unification, leaving this one
	/// `HybridStats` struct. The 8 size-split gauges read zero unless the
	/// cache is running `LruSizedCompactHybrid`.
	#[must_use]
	pub fn hybrid_stats(&self) -> HybridStats {
		self.status.hybrid_stats()
	}

	/// DIAGNOSTIC: every live value's bytes against where the policy stack
	/// places its key -- how many values, and how many bytes (the stacks'
	/// unit), are stranded (in DRAM, placed slow), lagging (in CXL, placed
	/// fast) or untracked. See [`phys::PlacementAudit`].
	///
	/// It BLOCKS THE POLICY WORKER for the whole run, and this thread waits for
	/// it: the worker first lands every migration it has decided -- its pending
	/// drain, then a flush that waits for the migration consumers to finish
	/// their backlog -- and then walks the entire object map, one
	/// `placement_of` lookup per value, before it takes another event. It is
	/// handled where its event falls, possibly mid-batch: the eviction pass
	/// that ends each batch has not run, so a cache over its size still holds
	/// -- and the audit counts -- the values that pass will evict. The walk
	/// holds each map shard's read lock while it reads that shard, so a writer
	/// to it waits. For end-of-run checks and tests, not for a hot path.
	///
	/// EXACT ONLY AT CLIENT QUIESCENCE. While clients run, a value set, moved
	/// or deleted during the walk is read before or after the change, and a
	/// value whose `Set` the worker has not taken yet is reported untracked
	/// (or, over a tracked key, against its old placement).
	///
	/// `None` if the policy worker is gone.
	/// DIAGNOSTIC (`tiered_object_map`): every row of the object map against
	/// the table it is filed in -- see `tiered_object_map::MapAudit`.
	#[cfg(feature = "tiered_object_map")]
	pub fn object_map_audit(&self) -> crate::tiered_object_map::MapAudit {
		self.objects.audit()
	}

	/// DIAGNOSTIC (`tiered_object_map`): the object map's own bytes by node --
	/// the shard array and fast tables (DRAM), the slow tables (slow node).
	#[cfg(feature = "tiered_object_map")]
	pub fn object_map_bytes(&self) -> crate::meta::NodeBytes {
		self.objects.structure_bytes()
	}

	/// DIAGNOSTIC (`tiered_object_map`): the map's warm-row and tag counters
	/// (`SPLITSTATS`) -- see `tiered_object_map::SplitStats`.
	#[cfg(feature = "tiered_object_map")]
	pub fn object_map_split_stats(&self) -> crate::tiered_object_map::SplitStats {
		self.objects.split_stats()
	}

	/// `tiered_object_map`: sets the warm-row budget -- rows of slow values the
	/// map's DRAM tables may keep, all shards together (`u64::MAX`: no limit).
	#[cfg(feature = "tiered_object_map")]
	pub fn set_object_map_warm_budget(&self, rows: u64) {
		self.objects.set_warm_budget(rows)
	}

	pub fn placement_audit(&self) -> Option<phys::PlacementAudit> {
		let (reply, answer) = crossbeam_channel::bounded(1);

		self.broadcast(WorkerEvent::Audit(reply)).ok()?;

		// A worker parked on its idle poll would otherwise take up to 1 s to
		// see the request.
		self.status.kick_policy_worker();

		answer.recv().ok()
	}

	/// DIAGNOSTIC: migrations handed to this cache's consumers and not
	/// finished yet, summed over the per-key buckets the reconcile's new-key
	/// and heal rules read (`migration_queue::InFlight`). The hand-offs and
	/// the finishes balance, so this is 0 whenever the queue is idle -- at
	/// quiescence, and after an audit's flush -- and always 0 with
	/// `MIGRATION_QUEUE_THREADS=0`. The exception is a migration consumer
	/// thread that has died: the entries still in its channel are never
	/// finished, and stay counted here for the cache's life -- the same class
	/// as the queue's `processed` count, which then never catches up, so a
	/// flush (an audit's included) would not return. One load per bucket
	/// (16,384).
	pub fn migrations_in_flight(&self) -> u64 {
		self.status.migration_in_flight().total_pending()
	}

	/// Returns which tier `key` currently lives in, or `None` if the key
	/// isn't present (or has expired). Useful for tests/diagnostics — unlike
	/// an external two-cache composition's `has_in_dram`/`has_in_pmem` pair, there's only
	/// one object map here, so tier is a property read off the object itself.
	#[must_use]
	pub fn tier_of(&self, key: &K) -> Option<Tier> {
		self.tier_of_hashed(self.hash_key(key), |object| object.key_matches(key))
	}

	/// `tier_of` once the key is hashed (see `get_hashed`).
	fn tier_of_hashed(&self, hashed_key: HashedKey, matches: impl Fn(&Object<K, TieredBuffer>) -> bool) -> Option<Tier> {
		self.objects.get_ref(&hashed_key).and_then(|object| {
			if !matches(&*object) || object.is_expired() {
				return None;
			}

			// The tag bit, read off the word inside the object under the shard
			// guard. No pin: nothing here follows the pointer.
			Some(object.value().tier())
		})
	}
}

/// The tiered cache's set, and tier query, by a BORROWED key -- see `key_bytes`.
#[cfg(feature = "hybrid_cache_common")]
impl<K, S> PaperCache<K, TieredBuffer, S>
where
	K: KeyBytes,
	S: Default + Clone + BuildHasher + Send + Sync + 'static,
{
	/// [`PaperCache::set`] with the key given as its bytes. Under `thin_header`
	/// they are copied from `key` into the item, once, and no `K` is built --
	/// no key buffer is allocated for the set; under the default layout the
	/// header stores the key as a `K`, and one is built from them, once, when
	/// the value is allocated -- so a set the cache refuses builds none.
	///
	/// # Errors
	///
	/// As `set`, and [`CacheError::InvalidKey`] if no key of this cache's type
	/// holds the bytes (a `String` cache, bytes that are not UTF-8).
	pub fn set_borrowed(&self, key: &[u8], value: &[u8], ttl: Option<u32>) -> Result<(), CacheError> {
		// sw: the bench's SET path; one in a few is timed for the switchback guard (`crate::swb`; off: nothing).
		let t0 = crate::swb::set_begin();
		#[cfg(feature = "get_stages")]
		crate::set_stages::begin();
		let out = self
			.begin_set_borrowed(key, value.len(), ttl, None)
			.and_then(|admission| self.commit(admission, crate::permit::PermitKey::Borrowed(key), value));

		#[cfg(feature = "get_stages")]
		crate::set_stages::finish(out.is_ok());
		crate::swb::set_end(t0);
		out
	}

	/// [`PaperCache::tier_of`] with the key given as its bytes.
	#[must_use]
	pub fn tier_of_borrowed(&self, key: &[u8]) -> Option<Tier> {
		self.tier_of_hashed(K::hash_key_bytes(&self.hasher, key), |object| object.key_matches_bytes(key))
	}

	/// The admission half of a set by a borrowed key: `begin_set_until` from
	/// the figures the key's bytes give -- its hash, and what the layout
	/// charges for a key of that length -- with nothing built. Refuses bytes
	/// no key of this type holds, before it looks at anything else.
	pub(crate) fn begin_set_borrowed(
		&self,
		key: &[u8],
		len: usize,
		ttl: Option<u32>,
		deadline: Option<std::time::Instant>,
	) -> Result<crate::gate::Admission<'_>, CacheError> {
		if !K::holds(key) {
			return Err(CacheError::InvalidKey);
		}

		let figures = KeyFigures {
			hashed: K::hash_key_bytes(&self.hasher, key),
			key_size: crate::value::TieredValue::<K>::key_accounted_size_for_bytes(key.len()),
			prefix: crate::value::TieredValue::<K>::item_prefix_bytes_for_bytes(key.len()),
		};

		#[cfg(feature = "get_stages")]
		crate::set_stages::mark(crate::set_stages::HASH);

		self.begin_set_until(figures, len, ttl, deadline)
	}
}

/// What the admission of a set asks of its key, so that it is asked of an owned
/// `K` and of a borrowed byte string by one body (`begin_set_until`): the key's
/// hash, the bytes the layout charges for the key itself, and the length of the
/// item's prefix the key makes (`TieredValue::item_prefix_bytes_for`).
#[cfg(feature = "hybrid_cache_common")]
pub(crate) struct KeyFigures {
	pub(crate) hashed: HashedKey,
	pub(crate) key_size: usize,
	pub(crate) prefix: usize,
}

/// Single-instance, segmented-LRU hybrid cache with a size-split fast AND
/// slow tier: same `PaperCache<K, TieredBuffer>` architecture and LRU
/// admission/promotion/demotion/eviction semantics as the plain segmented-LRU
/// design, but each tier's bookkeeping is split into two independently-tracked
/// segments ("small"/"large") by object size. See
/// `lru_sized_compact_hybrid_stack.rs`'s module doc.
///
/// Sizing knobs: [`Self::set_fast_tier_size`]/[`Self::fast_tier_size`]
/// (defined on the shared generic block above) resize/read the SMALL fast
/// segment specifically for this design -- unlike every other hybrid, where
/// they mean the whole fast tier -- because this design has a second,
/// independent fast segment with no shared-block equivalent.
/// [`Self::set_large_fast_tier_size`]/[`Self::large_fast_tier_size`] and
/// [`Self::set_size_threshold`]/[`Self::size_threshold`] are this design's
/// own bespoke accessors, defined here.
#[cfg(feature = "hybrid_cache_common")]
impl<K, S> PaperCache<K, TieredBuffer, S>
where
	K: 'static + Eq + Hash + TypeSize + Clone + Send + Sync,
	S: Default + Clone + BuildHasher + Send + Sync + 'static,
{
	/// Creates an empty `PaperCache` running
	/// `PaperPolicy::LruSizedCompactHybrid`, with the given overall `max_size`
	/// and initial small/large fast-segment byte budgets and
	/// size-classification threshold (each independently adjustable afterward
	/// via [`Self::set_fast_tier_size`]/[`Self::set_large_fast_tier_size`]/
	/// [`Self::set_size_threshold`]). An object whose size is strictly below
	/// `size_threshold` routes to the small segment on admission, promotion,
	/// or a reclassifying overwrite; at or above routes to the large segment.
	///
	/// # Errors
	///
	/// Returns [`CacheError::ZeroCacheSize`] if `max_size` is zero, or
	/// [`CacheError::InvalidFastTierSize`] if either `small_fast_tier_size`
	/// or `large_fast_tier_size` resolves to zero bytes or exceeds
	/// `max_size` (checked independently -- there is no requirement that
	/// their sum stay under `max_size`). `size_threshold` is never rejected.
	pub fn new_sized_compact(
		max_size: CacheSize,
		small_fast_tier_size: CacheTierSize,
		large_fast_tier_size: CacheTierSize,
		size_threshold: CacheTierSize,
	) -> Result<Self, CacheError> {
		Self::with_hasher_sized_compact(max_size, small_fast_tier_size, large_fast_tier_size, size_threshold, Default::default())
	}

	/// Creates an empty compact size-split cache with the supplied hasher. See
	/// [`Self::new_sized_compact`].
	pub fn with_hasher_sized_compact(
		max_size: CacheSize,
		small_fast_tier_size: CacheTierSize,
		large_fast_tier_size: CacheTierSize,
		size_threshold: CacheTierSize,
		hasher: S,
	) -> Result<Self, CacheError> {
		Self::new_sized_hybrid(max_size, small_fast_tier_size, large_fast_tier_size, size_threshold, PaperPolicy::LruSizedCompactHybrid, hasher, None)
	}

	/// [`Self::new_sized_compact`], with an admission configuration (S5).
	/// See [`Self::new_with_gate`].
	pub fn new_sized_compact_with_gate(
		max_size: CacheSize,
		small_fast_tier_size: CacheTierSize,
		large_fast_tier_size: CacheTierSize,
		size_threshold: CacheTierSize,
		gate: GateConfig,
	) -> Result<Self, CacheError> {
		Self::new_sized_hybrid(max_size, small_fast_tier_size, large_fast_tier_size, size_threshold, PaperPolicy::LruSizedCompactHybrid, Default::default(), Some(gate))
	}

	/// `new_hybrid`'s twin for the size-split design, which needs three sizing
	/// scalars (two fast-segment capacities + a threshold) threaded to three
	/// places -- `AtomicStatus` fields, recorded through `build_tiered`'s
	/// `configure` hook, and three `WorkerEvent` broadcasts -- rather than
	/// `new_hybrid`'s single `CacheTierSize` and one broadcast.
	fn new_sized_hybrid(
		max_size: CacheSize,
		small_fast_tier_size: CacheTierSize,
		large_fast_tier_size: CacheTierSize,
		size_threshold: CacheTierSize,
		policy: PaperPolicy,
		hasher: S,
		gate: Option<GateConfig>,
	) -> Result<Self, CacheError> {
		if max_size == 0 {
			return Err(CacheError::ZeroCacheSize);
		}

		let small_capacity = small_fast_tier_size.to_bytes();
		let large_capacity = large_fast_tier_size.to_bytes();
		let threshold = size_threshold.to_bytes();

		if small_capacity == 0 || small_capacity > max_size {
			return Err(CacheError::InvalidFastTierSize);
		}

		if large_capacity == 0 || large_capacity > max_size {
			return Err(CacheError::InvalidFastTierSize);
		}

		// As in `new_hybrid`: a tiered cache, its admission configuration
		// before the worker, and the sizes on the status -- three scalars
		// here, two of them this design's own.
		let cache = Self::build_tiered(max_size, policy, hasher, gate, |status| {
			status.set_fast_tier_capacity(small_capacity);
			status.set_hybrid_large_fast_capacity(large_capacity);
			status.set_hybrid_size_threshold(threshold);
		})?;

		cache.broadcast(WorkerEvent::ResizeFastTier(small_capacity))?;
		cache.broadcast(WorkerEvent::ResizeLargeFastTier(large_capacity))?;
		cache.broadcast(WorkerEvent::ResizeSizeThreshold(threshold))?;

		Ok(cache)
	}

	/// Runtime-adjusts the LARGE fast segment's byte budget. The SMALL
	/// segment is adjusted via the shared [`Self::set_fast_tier_size`]
	/// instead (see this impl block's own doc for why).
	pub fn set_large_fast_tier_size(&self, size: CacheTierSize) -> Result<(), CacheError> {
		let bytes = size.to_bytes();

		if bytes == 0 || bytes > self.status.max_size() {
			return Err(CacheError::InvalidFastTierSize);
		}

		self.status.set_hybrid_large_fast_capacity(bytes);
		self.broadcast(WorkerEvent::ResizeLargeFastTier(bytes))?;

		// S5: as `set_fast_tier_size`.
		self.status.kick_policy_worker();

		Ok(())
	}

	/// Returns the LARGE fast segment's current byte budget.
	#[must_use]
	pub fn large_fast_tier_size(&self) -> CacheSize {
		self.status.hybrid_large_fast_capacity()
	}

	/// Runtime-adjusts the small/large size-classification threshold. Only
	/// affects future admissions, overwrites, and slow-to-fast promotions --
	/// already-tracked keys are not retroactively rescanned/reclassified.
	pub fn set_size_threshold(&self, threshold: CacheTierSize) -> Result<(), CacheError> {
		let bytes = threshold.to_bytes();

		self.status.set_hybrid_size_threshold(bytes);
		self.broadcast(WorkerEvent::ResizeSizeThreshold(bytes))?;

		// S5: a class's structural figure is chosen by the threshold.
		self.status.kick_policy_worker();

		Ok(())
	}

	/// Returns the current size-classification threshold, in bytes.
	#[must_use]
	pub fn size_threshold(&self) -> CacheSize {
		self.status.hybrid_size_threshold()
	}
}

/// Unit tests verifying structural compilation and initialization with new feature flags.
/// These tests prove that eviction_stacks_pmem allocations integrate correctly with
/// the cache initialization path.
///
/// Gate on `all_dram` to get a DashMap-backed PaperCache<K, BufferDRAM> that is
/// available without any PMEM hardware. The `eviction_stacks_pmem` feature is
/// exercised by the compact stacks' own tests, built with it.
#[cfg(all(test, feature = "all_dram"))]
mod test_new_features {
    use crate::{BufferDRAM, PaperCache, PaperPolicy};
    use std::hash::RandomState;

    /// Verify that the cache initializes and operates correctly with the LFU policy.
    /// The `LfuCompactStack` used for eviction is backed by DRAM or PMEM depending on the
    /// `eviction_stacks_pmem` feature flag — both paths must initialize correctly.
    #[test]
    fn test_cache_init_with_lfu_eviction() {
        let cache: PaperCache<u32, BufferDRAM, RandomState> = PaperCache::new(
            1_000_000,
            &[PaperPolicy::LfuCompact],
            PaperPolicy::LfuCompact,
        ).expect("Cache with LFU policy must initialize successfully");

        let value: Vec<u8> = vec![10, 20, 30];
        cache.set(1u32, &value, None).expect("set must succeed");
        assert!(cache.has(&1u32), "inserted key must be present");

        let retrieved = cache.get(&1u32).expect("get must return value");
        assert_eq!(retrieved, value, "retrieved value must match inserted value");

        cache.del(&1u32).expect("del must succeed");
        assert!(!cache.has(&1u32), "deleted key must not be present");
    }

    /// Verify multiple policies work at initialization.
    #[test]
    fn test_cache_init_with_multiple_policies() {
        let cache: PaperCache<u32, BufferDRAM, RandomState> = PaperCache::new(
            1_000_000,
            &[PaperPolicy::LfuCompact, PaperPolicy::LruCompact],
            PaperPolicy::LfuCompact,
        ).expect("Cache with multiple policies must initialize successfully");

        cache.set(42u32, b"hello", None).expect("set must succeed");
        assert!(cache.has(&42u32));
    }
}

/// Exercises the real public `PaperCache<K, TieredBuffer>` API for
/// `lru_sized_compact_hybrid_cache` end to end. Deliberately stays on the
/// fast-tier-only path (both fast-segment capacities == max_size, tiny values)
/// so no object ever demotes: `TieredBuffer::new_slow` allocates through the
/// `Hybrid` slow-tier allocator, which needs real far-memory hardware. Full
/// tier-crossing coverage lives in this design's integration test.
#[cfg(all(test, feature = "lru_sized_compact_hybrid_cache"))]
mod test_lru_sized_compact_hybrid_cache {
    use crate::{PaperCache, PaperPolicy, TieredBuffer, CacheTierSize, Tier, CacheError};

    #[test]
    fn basic_construction_and_fast_tier_only_roundtrip() {
        let cache = PaperCache::<u32, TieredBuffer>::new_sized_compact(
            1_000_000,
            CacheTierSize::Bytes(1_000_000), // small segment == whole cache
            CacheTierSize::Bytes(1_000_000), // large segment == whole cache
            CacheTierSize::Bytes(1_000_000), // threshold huge -> everything classifies small
        ).expect("cache should construct");

        cache.set(1u32, b"hello world", None).expect("set should succeed");
        assert!(cache.has(&1u32));
        assert_eq!(cache.get(&1u32).unwrap(), b"hello world");
        assert_eq!(cache.tier_of(&1u32), Some(Tier::Fast));

        let stats = cache.hybrid_stats();
        assert_eq!(stats.demotions, 0);
        assert_eq!(stats.promotions, 0);
        assert_eq!(stats.evictions, 0);

        assert_eq!(cache.fast_tier_size(), 1_000_000);
        cache.set_fast_tier_size(CacheTierSize::Bytes(500_000)).expect("resize should succeed");
        assert_eq!(cache.fast_tier_size(), 500_000);

        assert_eq!(cache.large_fast_tier_size(), 1_000_000);
        cache.set_large_fast_tier_size(CacheTierSize::Bytes(500_000)).expect("resize should succeed");
        assert_eq!(cache.large_fast_tier_size(), 500_000);

        assert_eq!(cache.size_threshold(), 1_000_000);
        cache.set_size_threshold(CacheTierSize::Bytes(4_096)).expect("threshold change should succeed");
        assert_eq!(cache.size_threshold(), 4_096);

        cache.del(&1u32).expect("del should succeed");
        assert!(!cache.has(&1u32));
        assert_eq!(cache.tier_of(&1u32), None);
    }

    /// The size-split design needs three sizing scalars, so the generic
    /// hybrid constructor must refuse it rather than quietly building one
    /// from a single `CacheTierSize` (and a default second segment it was
    /// never told about). This pins that rejection.
    #[test]
    fn the_generic_hybrid_constructor_rejects_the_size_split_design() {
        assert!(matches!(
            PaperCache::<u32, TieredBuffer>::new(
                1_000_000, CacheTierSize::Bytes(1_000_000), PaperPolicy::LruSizedCompactHybrid,
            ),
            Err(CacheError::InvalidPolicy),
        ));
    }

    #[test]
    fn invalid_fast_tier_size_is_rejected() {
        assert!(matches!(
            PaperCache::<u32, TieredBuffer>::new_sized_compact(
                1000, CacheTierSize::Bytes(2000), CacheTierSize::Bytes(500), CacheTierSize::Bytes(100),
            ),
            Err(CacheError::InvalidFastTierSize),
        ));

        assert!(matches!(
            PaperCache::<u32, TieredBuffer>::new_sized_compact(
                1000, CacheTierSize::Bytes(0), CacheTierSize::Bytes(500), CacheTierSize::Bytes(100),
            ),
            Err(CacheError::InvalidFastTierSize),
        ));

        assert!(matches!(
            PaperCache::<u32, TieredBuffer>::new_sized_compact(
                1000, CacheTierSize::Bytes(500), CacheTierSize::Bytes(2000), CacheTierSize::Bytes(100),
            ),
            Err(CacheError::InvalidFastTierSize),
        ));

        let cache = PaperCache::<u32, TieredBuffer>::new_sized_compact(
            1000, CacheTierSize::Bytes(500), CacheTierSize::Bytes(500), CacheTierSize::Bytes(100),
        ).expect("cache should construct");

        assert!(matches!(
            cache.set_fast_tier_size(CacheTierSize::Bytes(2000)),
            Err(CacheError::InvalidFastTierSize),
        ));

        assert!(matches!(
            cache.set_large_fast_tier_size(CacheTierSize::Bytes(2000)),
            Err(CacheError::InvalidFastTierSize),
        ));
    }

    #[test]
    fn ttl_is_preserved_across_a_set() {
        let cache = PaperCache::<u32, TieredBuffer>::new_sized_compact(
            1_000_000,
            CacheTierSize::Bytes(1_000_000),
            CacheTierSize::Bytes(1_000_000),
            CacheTierSize::Bytes(1_000_000),
        ).expect("cache should construct");

        cache.set(1u32, b"value", Some(60)).expect("set should succeed");
        assert!(cache.ttl(&1u32, Some(120)).is_ok());
        assert_eq!(cache.get(&1u32).unwrap(), b"value");
    }

    #[test]
    fn overwrite_of_a_still_fast_key_stays_fast_and_keeps_working() {
        let cache = PaperCache::<u32, TieredBuffer>::new_sized_compact(
            1_000_000,
            CacheTierSize::Bytes(1_000_000),
            CacheTierSize::Bytes(1_000_000),
            CacheTierSize::Bytes(1_000_000),
        ).expect("cache should construct");

        cache.set(1u32, b"hello", None).expect("set should succeed");
        assert_eq!(cache.tier_of(&1u32), Some(Tier::Fast));

        cache.set(1u32, b"hello world", None).expect("overwrite should succeed");
        assert_eq!(cache.tier_of(&1u32), Some(Tier::Fast));
        assert_eq!(cache.get(&1u32).unwrap(), b"hello world");
    }
}

#[cfg(test)]
mod s_three_fifo_budget_tests {
	use super::*;

	/// The non-tiered design sizes main at `(1 - ratio) * max_size`, so an
	/// extreme ratio starves it. This is the predicate the non-hybrid
	/// constructor and `resize` gate on; the livelock it prevents is an
	/// eviction loop that can never bring the cache under budget.
	#[test]
	fn a_main_budget_that_truncates_to_zero_is_detected() {
		// (1 - 1.0) * 1_000 == 0 -- the endpoint.
		assert!(s_three_fifo_starves_main(PaperPolicy::SThreeFifoCompact(1.0), 1_000));

		// (1 - 0.9995) * 1_000 == 0.5, truncated to 0 -- inside the open
		// range, and reachable only because `max_size` is small.
		assert!(s_three_fifo_starves_main(PaperPolicy::SThreeFifoCompact(0.9995), 1_000));

		// The same ratio is fine once main gets a byte: 500 here.
		assert!(!s_three_fifo_starves_main(PaperPolicy::SThreeFifoCompact(0.9995), 1_000_000));
	}

	/// A zero-length ONE-ACCESS queue is legal and must not be caught here:
	/// it is what `ratio == 0.0` asks for, and it degrades cleanly because
	/// main then holds the entire budget.
	#[test]
	fn a_zero_length_one_access_queue_is_not_flagged() {
		assert!(!s_three_fifo_starves_main(PaperPolicy::SThreeFifoCompact(0.0), 1_000));
		assert!(!s_three_fifo_starves_main(PaperPolicy::SThreeFifoCompact(0.0005), 1_000));
	}

	/// Only the s3-fifo design derives a budget from `1 - ratio`. 2Q sizes
	/// its FIFO queue at `k_in * max_size` and bounds its main queue by the
	/// cache's overall `max_size`, so `k_in == 1.0` starves nothing there and
	/// must not be rejected.
	#[test]
	fn other_policies_are_never_flagged() {
		assert!(!s_three_fifo_starves_main(PaperPolicy::TwoQCompact(1.0, 0.0), 1_000));
		assert!(!s_three_fifo_starves_main(PaperPolicy::LruCompact, 1_000));
		assert!(!s_three_fifo_starves_main(PaperPolicy::LfuCompact, 1_000));
	}
}

/// eb: per-client batching of the policy worker's GET events (`PAPER_EVENT_BATCH=<n>`, n >= 2; off otherwise).
///
/// Each thread keeps its next n gets for one cache in a thread-local buffer and sends them as one
/// `WorkerEvent::GetBatch`: one claim on the worker channel's tail per n gets instead of one per get. The buffer is
/// sent when it is full, before any other event this thread broadcasts to the same cache (`PaperCache::broadcast`),
/// when the thread uses another cache, and when the thread exits (its `Drop`). It holds a `Weak` to the cache's
/// fan-out, so a dropped cache's buffered gets are dropped, not kept alive.
pub(crate) mod event_batch {
	use std::{
		cell::RefCell,
		sync::{
			Arc,
			OnceLock,
			Weak,
			atomic::{AtomicU64, Ordering::Relaxed},
		},
	};

	use super::{HashedKey, Tier, WorkerEvent, WorkerFanout};

	static BATCHES: AtomicU64 = AtomicU64::new(0);
	static GETS: AtomicU64 = AtomicU64::new(0);
	static FLUSH_FULL: AtomicU64 = AtomicU64::new(0);
	static FLUSH_EVENT: AtomicU64 = AtomicU64::new(0);
	static FLUSH_SWITCH: AtomicU64 = AtomicU64::new(0);
	static FLUSH_EXIT: AtomicU64 = AtomicU64::new(0);
	static DROPPED: AtomicU64 = AtomicU64::new(0);

	/// The batch size, `PAPER_EVENT_BATCH` (`None`: off -- unset, not a number, or under 2).
	pub fn size() -> Option<usize> {
		static N: OnceLock<Option<usize>> = OnceLock::new();

		*N.get_or_init(|| parse(std::env::var("PAPER_EVENT_BATCH").ok().as_deref()))
	}

	pub fn parse(value: Option<&str>) -> Option<usize> {
		match value.map(str::trim).map(str::parse::<usize>) {
			Some(Ok(n)) if n >= 2 => Some(n),
			_ => None,
		}
	}

	struct Batch {
		owner: Weak<WorkerFanout>,
		gets:  Vec<(HashedKey, Option<Tier>)>,
	}

	impl Batch {
		fn flush(&mut self, why: &AtomicU64) {
			// nfp: PAPER_EVENTS_CXL=1 -- the batch sent (and any copy made of it) comes from the slow pool.
			crate::numa_alloc::with_slow_route(|| self.flush_inner(why))
		}

		fn flush_inner(&mut self, why: &AtomicU64) {
			if self.gets.is_empty() {
				return;
			}

			// pfe: a batch sent before it is full goes out as an exact-size copy and this thread keeps its n-slot
			// buffer, so a queued batch holds only its own gets; a full batch goes out as it is.
			let gets = if self.gets.len() == self.gets.capacity() {
				std::mem::take(&mut self.gets)
			} else {
				let exact = self.gets.as_slice().to_vec();
				self.gets.clear();
				exact
			};
			let n = gets.len() as u64;

			match self.owner.upgrade() {
				Some(fanout) => {
					// A dead worker is the cache's teardown; nothing to tell the caller from here.
					let _ = fanout.send(WorkerEvent::GetBatch(gets));
					BATCHES.fetch_add(1, Relaxed);
					GETS.fetch_add(n, Relaxed);
					why.fetch_add(1, Relaxed);
				},

				None => {
					DROPPED.fetch_add(n, Relaxed);
				},
			}
		}
	}

	impl Drop for Batch {
		fn drop(&mut self) {
			self.flush(&FLUSH_EXIT);
		}
	}

	thread_local! {
		static BATCH: RefCell<Batch> = RefCell::new(Batch { owner: Weak::new(), gets: Vec::new() });
	}

	/// Buffers one get for `fanout`'s cache. `false`: this thread's buffer is gone (the thread is exiting) or busy --
	/// the caller sends the get on its own.
	pub fn push(fanout: &Arc<WorkerFanout>, key: HashedKey, served: Option<Tier>, n: usize) -> bool {
		BATCH
			.try_with(|cell| {
				let Ok(mut batch) = cell.try_borrow_mut() else {
					return false;
				};

				if Weak::as_ptr(&batch.owner) != Arc::as_ptr(fanout) {
					batch.flush(&FLUSH_SWITCH);
					batch.owner = Arc::downgrade(fanout);
				}

				if batch.gets.capacity() < n {
					if batch.gets.is_empty() {
						// ebr: a buffer the worker handed back (`recycle`), else a new one (nfp: from the slow pool
						// under PAPER_EVENTS_CXL=1)
						batch.gets = crate::numa_alloc::with_slow_route(|| fresh(n));
					} else {
						let more = n - batch.gets.len();
						// nfp: PAPER_EVENTS_CXL=1 -- the batch buffer comes from the slow pool.
						crate::numa_alloc::with_slow_route(|| batch.gets.reserve_exact(more));
					}
				}

				batch.gets.push((key, served));

				if batch.gets.len() >= n {
					batch.flush(&FLUSH_FULL);
				}

				true
			})
			.unwrap_or(false)
	}

	/// Sends this thread's buffered gets for `fanout`'s cache, if any: before any other event of this thread.
	pub fn flush_own(fanout: &Arc<WorkerFanout>) {
		let _ = BATCH.try_with(|cell| {
			if let Ok(mut batch) = cell.try_borrow_mut() {
				if Weak::as_ptr(&batch.owner) == Arc::as_ptr(fanout) {
					batch.flush(&FLUSH_EVENT);
				}
			}
		});
	}

	/// Sends this thread's buffered gets, whichever cache they are for (tests).
	#[cfg(test)]
	pub fn flush_this_thread() {
		let _ = BATCH.try_with(|cell| cell.borrow_mut().flush(&FLUSH_EVENT));
	}

	static REUSED: AtomicU64 = AtomicU64::new(0);
	static ALLOCATED: AtomicU64 = AtomicU64::new(0);

	/// How many emptied buffers the pool keeps: 8 clients x a few batches in flight, with room to spare (1 KB each).
	const POOL_BUFFERS: usize = 1024;

	type Gets = Vec<(HashedKey, Option<Tier>)>;

	/// ebr: emptied batch buffers handed back by the policy worker for the clients' next batches, so a batch costs
	/// neither an allocation on the client nor a cross-thread free on the worker. Bounded both ways: a full pool drops
	/// (frees) the buffer, an empty one makes the client allocate.
	pub(crate) struct Pool {
		tx: crossbeam_channel::Sender<Gets>,
		rx: crossbeam_channel::Receiver<Gets>,
	}

	impl Pool {
		pub(crate) fn new(buffers: usize) -> Self {
			let (tx, rx) = crossbeam_channel::bounded(buffers);
			Pool { tx, rx }
		}

		/// A buffer with room for `n` gets, and whether it was a handed-back one.
		pub(crate) fn take(&self, n: usize) -> (Gets, bool) {
			match self.rx.try_recv() {
				Ok(gets) if gets.capacity() >= n => (gets, true),
				_ => (Vec::with_capacity(n), false),
			}
		}

		pub(crate) fn give(&self, mut gets: Gets) {
			gets.clear();
			let _ = self.tx.try_send(gets);
		}
	}

	fn pool() -> &'static Pool {
		static POOL: OnceLock<Pool> = OnceLock::new();

		POOL.get_or_init(|| Pool::new(POOL_BUFFERS))
	}

	fn fresh(n: usize) -> Gets {
		let (gets, reused) = pool().take(n);

		match reused {
			true => REUSED.fetch_add(1, Relaxed),
			false => ALLOCATED.fetch_add(1, Relaxed),
		};

		gets
	}

	/// The policy worker's half: a handled batch's buffer goes back to the pool.
	pub fn recycle(gets: Gets) {
		pool().give(gets);
	}

	pub fn dump() {
		if let Some(n) = size() {
			eprintln!(
				"EVENTBATCH on n={n} partial=exact batches={} gets={} flush_full={} flush_before_event={} flush_switch={} flush_exit={} dropped={} reused={} allocated={}",
				BATCHES.load(Relaxed),
				GETS.load(Relaxed),
				FLUSH_FULL.load(Relaxed),
				FLUSH_EVENT.load(Relaxed),
				FLUSH_SWITCH.load(Relaxed),
				FLUSH_EXIT.load(Relaxed),
				DROPPED.load(Relaxed),
				REUSED.load(Relaxed),
				ALLOCATED.load(Relaxed),
			);
		}
	}

	#[cfg(test)]
	mod tests {
		use super::*;
		use crate::worker::{Events, WorkerReceiver};

		fn sink() -> (Arc<WorkerFanout>, WorkerReceiver) {
			let (tx, rx) = crossbeam_channel::unbounded();
			let fanout = WorkerFanout::for_test(Box::new([(tx, Events::GET | Events::SET)]));

			(Arc::new(fanout), rx)
		}

		/// What reached the worker: each event as its gets' keys (a `Get` as one), a `Set` as `None`.
		fn received(rx: &WorkerReceiver) -> Vec<Option<Vec<HashedKey>>> {
			rx.try_iter()
				.map(|event| match event {
					WorkerEvent::GetBatch(gets) => Some(gets.iter().map(|&(k, _)| k).collect()),
					WorkerEvent::Get(k, _) => Some(vec![k]),
					_ => None,
				})
				.collect()
		}

		#[test]
		fn ebr_a_handed_back_buffer_is_reused_empty() {
			let pool = Pool::new(4);
			let mut gets: Gets = Vec::with_capacity(64);
			gets.push((1, None));
			let at = gets.as_ptr();

			pool.give(gets);
			let (again, reused) = pool.take(64);
			assert!(reused);
			assert_eq!(again.as_ptr(), at, "the same allocation");
			assert!(again.is_empty());

			let (_, reused) = pool.take(64);
			assert!(!reused, "an empty pool allocates");
		}

		#[test]
		fn ebr_a_full_pool_drops_and_a_small_buffer_is_not_reused() {
			let pool = Pool::new(1);
			pool.give(Vec::with_capacity(64));
			pool.give(Vec::with_capacity(64));

			let (_, first) = pool.take(64);
			let (_, second) = pool.take(64);
			assert!(first && !second, "the pool kept one");

			pool.give(Vec::with_capacity(8));
			let (gets, reused) = pool.take(64);
			assert!(!reused && gets.capacity() >= 64);
		}

		#[test]
		fn eb_parse_is_off_unless_two_or_more() {
			assert_eq!(parse(None), None);
			assert_eq!(parse(Some("")), None);
			assert_eq!(parse(Some("1")), None);
			assert_eq!(parse(Some("x")), None);
			assert_eq!(parse(Some(" 64 ")), Some(64));
		}

		#[test]
		fn pfe_a_batch_sent_early_holds_only_its_gets() {
			let (fanout, rx) = sink();

			for k in 1..=3 {
				assert!(push(&fanout, k, Some(Tier::Fast), 64));
			}

			flush_own(&fanout);

			for k in 4..=67 {
				assert!(push(&fanout, k, Some(Tier::Fast), 64));
			}

			let got: Vec<WorkerEvent> = rx.try_iter().collect();

			assert_eq!(got.len(), 2);

			match &got[0] {
				WorkerEvent::GetBatch(gets) => {
					assert_eq!(gets.iter().map(|&(k, _)| k).collect::<Vec<_>>(), vec![1, 2, 3]);
					assert_eq!(gets.capacity(), 3);
				},
				_ => panic!("the early flush was not a batch"),
			}

			match &got[1] {
				WorkerEvent::GetBatch(gets) => {
					assert_eq!(gets.iter().map(|&(k, _)| k).collect::<Vec<_>>(), (4..=67).collect::<Vec<_>>());
				},
				_ => panic!("the full buffer was not a batch"),
			}
		}

		#[test]
		fn eb_a_full_buffer_goes_out_as_one_batch_in_order() {
			let (fanout, rx) = sink();

			for k in 1..=9 {
				assert!(push(&fanout, k, Some(Tier::Fast), 4));
			}

			assert_eq!(received(&rx), vec![Some(vec![1, 2, 3, 4]), Some(vec![5, 6, 7, 8])]);
			flush_own(&fanout);
			assert_eq!(received(&rx), vec![Some(vec![9])]);
		}

		#[test]
		fn eb_another_event_goes_after_the_gets_before_it() {
			let (fanout, rx) = sink();

			push(&fanout, 7, Some(Tier::Fast), 64);
			push(&fanout, 8, Some(Tier::Slow), 64);
			// what `PaperCache::broadcast` does before every other event; an unbatched send stands in for that event
			flush_own(&fanout);
			fanout.send(WorkerEvent::Get(9, None)).expect("a send");

			assert_eq!(received(&rx), vec![Some(vec![7, 8]), Some(vec![9])]);
		}

		#[test]
		fn eb_switching_caches_sends_the_old_cache_its_gets() {
			let (a, rx_a) = sink();
			let (b, rx_b) = sink();

			push(&a, 1, None, 64);
			push(&a, 2, None, 64);
			push(&b, 3, None, 64);

			assert_eq!(received(&rx_a), vec![Some(vec![1, 2])]);
			assert!(received(&rx_b).is_empty());
			flush_own(&a);
			assert!(received(&rx_a).is_empty(), "b's gets are not a's");
			flush_own(&b);
			assert_eq!(received(&rx_b), vec![Some(vec![3])]);
		}

		#[test]
		fn eb_a_thread_that_exits_sends_its_last_gets() {
			let (fanout, rx) = sink();
			let f = fanout.clone();

			std::thread::spawn(move || {
				push(&f, 11, None, 64);
				push(&f, 12, None, 64);
			})
			.join()
			.unwrap();

			assert_eq!(received(&rx), vec![Some(vec![11, 12])]);
		}

		#[test]
		fn eb_a_dropped_cache_gets_nothing_and_nothing_hangs() {
			let (fanout, rx) = sink();
			let before = DROPPED.load(Relaxed);

			std::thread::spawn(move || {
				push(&fanout, 21, None, 64);
				drop(fanout);
				// the buffer's owner is gone: its gets are dropped at exit
			})
			.join()
			.unwrap();

			assert!(received(&rx).is_empty());
			assert!(DROPPED.load(Relaxed) >= before + 1);
		}

		/// Through a real cache: batched gets still reach the worker, and a thread's set after its gets is seen after
		/// them (the cache keeps working; no hang at teardown either way).
		#[test]
		fn eb_a_cache_runs_with_or_without_batching() {
			use crate::{CacheTierSize, PaperCache, PaperPolicy, TieredBuffer};

			let cache = PaperCache::<u64, TieredBuffer>::new(64 << 20, CacheTierSize::Bytes(16 << 20), PaperPolicy::LruCompactHybrid)
				.expect("a cache");

			for i in 0..1000u64 {
				cache.set(i, &[1u8; 100], None).expect("a set");
			}

			for round in 0..3 {
				for i in 0..1000u64 {
					assert!(cache.get(&i).is_ok(), "round {round} key {i}");
				}
			}

			flush_this_thread();
			drop(cache);
		}
	}
}
