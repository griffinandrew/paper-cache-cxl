/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! The single stats snapshot every hybrid design reports through, plus
//! `PaperCache::hybrid_stats()` / `AtomicStatus::hybrid_stats()` to read it.
//!
//! There is one accessor, not one per design. Every design reports through
//! the single struct below; the per-design `<Design>HybridStats` aliases that
//! each design's own module used to re-export are gone.
//!
//! That matters for a consumer that does not care which design it is talking
//! to. Before the runtime-policy unification, reporting
//! demotions/promotions/evictions meant a `#[cfg]` cascade naming every
//! accessor and every struct type, repeated at each call site and needing a
//! new arm per design added. Now the cascade lives once, in
//! `AtomicStatus::hybrid_stats` (`status.rs`), next to the fields it reads.
//!
//! The fields below are 3 monotonic tier-movement counters, 5 two-tier gauges
//! (fast/slow bytes and objects, and the metadata reservation), 8 size-split
//! gauges that only `LruSizedCompactHybrid` ever populates -- they read zero
//! under every other design -- and, since the fast-tier backpressure plan's
//! S2, 8 readings of the PHYSICAL fast tier and its budget: PHYS_FAST and its
//! peak, `effective_fast_capacity`, the over-budget integral, hits by serving
//! tier, and the live tiered-cache and flat-fast-cache counts. Four of those
//! are PROCESS-GLOBAL (`phys_fast_bytes`, `phys_fast_bytes_max`,
//! `live_tiered_caches`, `live_flat_fast_caches`); see each field. Since S3,
//! 4 more totals -- the corrective migrations the policy
//! worker's reconcile queued, by reason (`reconcile_set_*`,
//! `reconcile_get_to_fast`) -- a fifth, the slow-served hits whose heal a
//! busy in-flight bucket skipped (`reconcile_get_heal_skipped`), and 2
//! counters of this cache's own: the correctives that LANDED
//! (`reconcile_applied_*`), which are not promotions or demotions. Since S5a,
//! 3 readings of the cache's MEASURED DRAM metadata: M
//! (`dram_metadata_bytes`), its structures on the slow node beside it, and
//! `F - M` -- beside the modelled `fast_metadata_bytes` and
//! `effective_fast_capacity`, which they do not replace.
//!
//! Since S8 the migration statistics -- the fields the `MIGSTATS` stderr lines
//! print, and the reconcile counters above -- are PER CACHE, not process-global:
//! each cache starts at zero and reports only its own work (they used to be
//! statics, so a second cache in a process reported its predecessors' totals
//! too). They are cumulative since the cache was built and a `wipe()` does not
//! reset them (`reconcile_applied_*` aside, which a wipe resets with the
//! promotions and demotions). Only the four readings named above stay
//! process-wide, being about the process's memory.

/// Feature-neutral snapshot of the active hybrid cache's tier-movement
/// counters and live tier gauges.
///
/// The three counters are monotonic totals since the cache was created (or
/// since the last `wipe()`); the four gauges are point-in-time readings of
/// the active policy stack's own bookkeeping, republished by
/// `PolicyWorker::refresh_tier_gauges` once per event-loop pass and so up to
/// one polling interval stale.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HybridStats {
	/// Total slow→fast tier migrations (objects physically moved into DRAM)
	/// the policy stack DECIDED. A corrective -- a move to where the stack
	/// already placed the key -- is not one: see `reconcile_applied_to_fast`.
	pub promotions: u64,

	/// Total fast→slow tier migrations (objects physically moved into PMEM)
	/// the policy stack DECIDED, as far as the design counts them (the
	/// LFU-style design counts its settle's demotions when it decides them,
	/// not its admission-to-slow moves). A corrective is not one: see
	/// `reconcile_applied_to_slow`.
	pub demotions: u64,

	/// Total terminal evictions — objects removed from the cache entirely,
	/// as opposed to moved between tiers.
	pub evictions: u64,

	/// Capacity passes (S8): the eviction passes the cache-wide threshold
	/// ARMED -- `used_size` passed the arming level (`EVICTION_HIGH_WATERMARK`,
	/// 0.98 of `max_size`) -- and the objects and accounted bytes (base size
	/// plus the per-object overhead, what `used_size` charged for them) they
	/// evicted, this cache's own, since it was built or last wiped, like
	/// `evictions`. Under the default one threshold a full cache arms a pass
	/// per set and each evicts about what the set added, so `capacity_passes`
	/// is nearly the number of sets that found the cache full and
	/// `capacity_pass_evictions / capacity_passes` the objects a pass took (a
	/// burst between two passes, or a band, makes it larger). A pass that armed
	/// and found nothing to evict counts as a pass. Evictions of a stack's own
	/// internal budget (`needs_capacity_eviction`), of `MakeRoom` and of a
	/// delete or a reaped TTL are not capacity passes; `evictions` counts every
	/// eviction the policy worker made, these included.
	pub capacity_passes: u64,
	pub capacity_pass_evictions: u64,
	pub capacity_pass_bytes: u64,

	/// Bytes currently accounted to the fast (DRAM) tier.
	pub fast_bytes_used: u64,

	/// Bytes currently accounted to the slow (PMEM) tier.
	pub slow_bytes_used: u64,

	/// DRAM reserved for shared per-object metadata -- the object hashtable,
	/// eviction stacks and `Arc` headers -- across *both* tiers, since that
	/// metadata is DRAM-resident whichever tier an object's value is in.
	///
	/// `fast_bytes_used` counts object bytes only. The fast tier's real DRAM
	/// footprint is the two added together, and it is this term that decides
	/// how many objects fit: at 196 B/object a 4 GiB tier saturates on
	/// metadata alone at ~21.9 M objects, whatever their size.
	pub fast_metadata_bytes: u64,

	/// Objects currently in the fast (DRAM) tier.
	pub fast_objects: u64,

	/// Objects currently in the slow (PMEM) tier.
	pub slow_objects: u64,

	/// Four-segment (small/large x fast/slow) gauges. Populated only by the
	/// size-split `lru_sized` design; zero for every other policy.
	pub small_fast_bytes_used: u64,
	pub large_fast_bytes_used: u64,
	pub small_slow_bytes_used: u64,
	pub large_slow_bytes_used: u64,
	pub small_fast_objects: u64,
	pub large_fast_objects: u64,
	pub small_slow_objects: u64,
	pub large_slow_objects: u64,

	/// PHYS_FAST (`paper_cache::phys`): bytes PHYSICALLY allocated in the fast
	/// tier's value pool right now, in the stacks' own per-object unit --
	/// where `fast_bytes_used` is the stacks' INTENT. Includes unsettled sets,
	/// pending demotions, in-flight migration copies, superseded copies and
	/// readers' snapshots. PROCESS-GLOBAL: every fast value in the process, a
	/// flat fast cache's included, so it describes this cache only while
	/// `live_tiered_caches == 1` and `live_flat_fast_caches == 0`.
	pub phys_fast_bytes: u64,

	/// Peak of `phys_fast_bytes` seen at a shard fold or a policy-worker pass:
	/// a lower bound on the true peak up to one sample's torn read -- a burst
	/// between two samples is missed, and a sample, not being a snapshot, can
	/// over-state by the bytes charged and refunded while it reads (see
	/// `phys`'s `Counter::max`). Process-global, and never reset outside tests
	/// (`phys::reset_fast_bytes_max`).
	pub phys_fast_bytes_max: u64,

	/// eff (S5): the fast tier's budget for value bytes, `F - M_model`,
	/// saturating -- THE figure every decision reads (the stacks' settles, the
	/// structural check, the metadata cap), as the policy worker last
	/// published it. `M_model` is `dram_metadata_bytes_model`: the measured M
	/// by default, the stack's per-object reservation under
	/// `MetadataModel::PerObject`. It was S2's reporting-only `F - L *
	/// omega`, which `AtomicStatus::per_object_effective_fast_capacity` keeps.
	pub effective_fast_capacity: u64,

	/// The integral over time of `max(0, phys_fast_bytes + L * omega - F)`,
	/// in whole byte-seconds, accumulated by this cache's policy worker once
	/// per pass since the cache was built (a `wipe()` does not reset it). A
	/// right Riemann sum over the worker's poll intervals: it over-states an
	/// excursion's head and can drop its tail, each by up to one interval (1
	/// ms while sets are recent, 1 s otherwise) -- see
	/// `phys::over_budget_increment`. Its integrand is not `phys_fast_bytes -
	/// effective_fast_capacity` once `L * omega > F`, where the latter
	/// saturates at 0.
	pub over_budget_byte_seconds: u64,

	/// Hits served from the fast / the slow tier: the tier of the value a
	/// `get`/`get_into` hit copied. Together they are the status' hit count,
	/// and `wipe()` resets them with it.
	pub fast_hits: u64,
	pub slow_hits: u64,

	/// Tiered caches alive in this process (`phys::live_tiered_caches`).
	pub live_tiered_caches: u64,

	/// Flat caches whose values are fast (`PaperCache<K, BufferDRAM>`) alive
	/// in this process (`phys::live_flat_fast_caches`). Their values are in
	/// `phys_fast_bytes` too.
	pub live_flat_fast_caches: u64,
	/// M (S5a): the bytes this cache's own DRAM metadata structures hold, in
	/// jemalloc's usable-size unit -- the object map's (its tables, arrays and
	/// `Arc`), the policy stack's (slab chunks and their table, index, free
	/// list, bucket maps, ghost, and its box) and one value header per live
	/// object -- counted from the structures, where `fast_metadata_bytes` is
	/// the modelled reservation (`L * omega`, plus the ghost reservation of
	/// the seven designs that make one). The policy worker's publication
	/// (`AtomicStatus::dram_metadata_bytes`), up to one pass behind the map.
	/// This cache's own; reporting only.
	pub dram_metadata_bytes: u64,
	/// This cache's structures on the SLOW node, which M leaves out: the
	/// eviction stacks under `eviction_stacks_pmem`. 0 in every other build.
	pub slow_metadata_bytes: u64,
	/// `F - M`, saturating: `effective_fast_capacity` with the measured
	/// metadata in place of the modelled. Reporting only.
	pub effective_fast_capacity_measured: u64,

	/// Corrective migrations the policy worker's reconcile QUEUED: a `set`
	/// whose value was built in the slow tier for a key the stack places
	/// fast, the reverse, and a hit served from the slow tier on a key the
	/// stack places fast (the heal). Intents: one that finds the bytes
	/// already moved is declined by its consumer. THIS cache's totals since it
	/// was built (S8; they were process-global), the MIGSTATS line's
	/// `reconcile_*` fields.
	pub reconcile_set_to_fast: u64,
	pub reconcile_set_to_slow: u64,
	pub reconcile_get_to_fast: u64,

	/// Correctives the NEW-KEY RULE alone queued: a key (re-)admitted as new
	/// while a migration of its bucket was in flight, or had landed after its
	/// value was published, whose value was built where the stack places it
	/// -- queued only to land LAST, behind any stale entry for the key. An
	/// intent, this cache's own like the three above; the MIGSTATS line's
	/// `reconcile_set_new_key`. Under a BACKLOG the rule fires for most fresh
	/// sets: with D entries in flight a bucket is busy with probability about
	/// 1 - e^(-D/16384) (63% at D = 16k, 95% at 50k), so this then counts
	/// mostly correctives that decline -- each handed to the consumers, and
	/// in the `PENDING_*` gauges, like any entry.
	pub reconcile_set_new_key: u64,

	/// Hits served from the slow tier whose HEAL was skipped because
	/// something of the key's in-flight bucket was busy: the worker read no
	/// placement and queued nothing. An UPPER BOUND on the heals skipped -- a
	/// hit on a key placed slow, or on a key whose own promotion is what is
	/// in flight, needed none. This cache's own like the four above; the
	/// MIGSTATS reconcile line's `reconcile_get_heal_skipped`, its last field
	/// but `t_ms`. Under the backlog above it is most slow-served hits, and
	/// heals are effectively off until the backlog drains.
	pub reconcile_get_heal_skipped: u64,

	/// Reconcile-origin migrations -- the worker's correctives, in every
	/// store -- that LANDED, i.e. moved a value's
	/// bytes, by destination. THIS cache's totals since its creation or its
	/// last `wipe()`, like `promotions` and `demotions`, and never counted in
	/// them: a corrective moves bytes to where the stack ALREADY placed the
	/// key and displaces nothing, so it is not a promotion or a demotion in
	/// the paper's sense. So every completed move into DRAM is `promotions +
	/// reconcile_applied_to_fast`, and every completed move out of it is
	/// `demotions + reconcile_applied_to_slow` -- except under the LFU-style
	/// design, whose `demotions` count its settle's decisions rather than
	/// completed moves (see `demotions`). One that found the bytes already
	/// moved (declined), the key gone, or its value replaced mid-copy
	/// (superseded) is not counted. The MIGSTATS line's
	/// `reconcile_applied_*` are the same counts without the wipe's reset.
	pub reconcile_applied_to_fast: u64,
	pub reconcile_applied_to_slow: u64,

	/// S5: the metadata model the policy worker last published under
	/// (`GateConfig::metadata_model`, forced to `PerObject` by
	/// `PAPER_DISABLE_SHARED_OVERHEAD=1`).
	pub metadata_model: crate::gate::MetadataModel,

	/// `M_model`, the metadata figure eff takes off F: the measured M
	/// (`dram_metadata_bytes`) under `Measured`, the stack's reservation
	/// (`fast_metadata_bytes`) under `PerObject`.
	pub dram_metadata_bytes_model: u64,

	/// The key ceiling `K_max` a NEW key is checked against near it
	/// (`gate::key_ceiling`); `u64::MAX` when there is none (omega 0).
	pub metadata_key_ceiling: u64,

	/// eff is 0: metadata fills the fast tier, every value is structural and
	/// nothing tiers.
	pub metadata_bound: bool,

	/// New keys refused with `CacheError::MetadataOverflow` under `Error`, or
	/// under `EvictToFit` with `stall_window` 0.
	pub metadata_overflows: u64,

	/// `EvictToFit`: room requests sent to the policy worker, the victims it
	/// evicted for them, and the waits that ended in `MetadataOverflow`
	/// (nothing to evict, or no progress within the window).
	pub make_room_requests: u64,
	pub make_room_evictions: u64,
	pub make_room_failures: u64,

	/// Sets whose value was larger than an empty fast tier, built slow and
	/// placed slow (`Placement::Structural`).
	pub structural_slow_sets: u64,

	/// Keys a stack placed slow by its OWN structural check against a set the
	/// client placed normally -- eff moved between the two (expected near 0).
	pub structural_placements: u64,

	/// Times a set woke the policy worker from its long idle poll (the
	/// set-path kick).
	pub idle_kicks: u64,

	/// Publications at which the measured M left 2x of `L * omega` either way
	/// (`L > 10,000`), counted on entering that state: the model's sanity
	/// check. A counter only.
	pub metadata_model_divergence: u64,

	/// S5, commit B2 -- the byte gate. Its state: `Enabled`, or why it is not
	/// running (`GateState`: `Off`, `NotSole`, `Ungated` or `Bands`).
	pub gate_state: crate::gate::GateState,

	/// Fast sets that reached the gate's slow path while it was disabled for a
	/// reason other than `Off` (sets on the one-load fast path are not
	/// counted).
	pub gate_disabled_sets: u64,

	/// Fast sets that took the exact path: `NEAR` or `CLOSED` set, or a value
	/// over the fast path's bound.
	pub gate_slow_paths: u64,

	/// Sets that waited in the bytes lane, their total and longest wait, and a
	/// histogram of the waits: bucket `i` counts waits of `2^i` microseconds
	/// and more (under 2 us in bucket 0, the last bucket open-ended).
	pub gate_waits: u64,
	pub gate_wait_ns_total: u64,
	pub gate_wait_ns_max: u64,
	pub gate_wait_hist: [u64; crate::gate::WAIT_BUCKETS],

	/// Times the no-progress watchdog found the gate stalled (nothing freed
	/// for `stall_window` once the worker had caught up, or a hung worker),
	/// and the sets that
	/// returned `FastTierStalled` (`OnStall::Error`).
	pub gate_stalls: u64,
	pub gate_stall_errors: u64,

	/// `OnStall::Divert`: sets built slow, and their bytes.
	pub divert_sets: u64,
	pub divert_bytes: u64,

	/// `OnStall::AdmitOver`: sets admitted fast over the budget, and their
	/// bytes.
	pub admit_over_sets: u64,
	pub admit_over_bytes: u64,

	/// Values larger than `B - S` admitted on a settled tier.
	pub oversize_admits: u64,

	/// Times a set found P at or above the near level and kicked the policy
	/// worker (at most one per worker pass).
	pub near_kicks: u64,

	/// The most sets seen waiting in the bytes lane at once.
	pub max_waiters: u64,

	/// `PAPER_WORKER_SHED_EVENTS` (default: while the worker's backlog is at
	/// least 1M events, until under 250K; `0` is off): hits served from the
	/// fast tier that sent the policy worker no `Get` because its backlog was
	/// deep, the spells of it, and the time spent in them.
	pub shed_gets: u64,
	pub shed_spells: u64,
	pub shed_active_ns: u64,

	/// Gauges: sets waiting in the bytes lane now, and the bytes admitted sets
	/// hold reserved until their values are built.
	pub waiters: u64,
	pub reserved_bytes: u64,

	/// The gate's levels as last published: the settle target S, the near
	/// level N and the close level B (`P + M_model <= F + slack` is `P <= B`);
	/// 0 while the gate is not enabled.
	pub band_s: u64,
	pub band_n: u64,
	pub band_b: u64,

	/// The promotion gate (`GateConfig::promotion_gate`). `promo_level`: the
	/// level `P + v` may reach for a consumer to copy a promotion (`u64::MAX`
	/// unless the gate is `On` and enabled). `promo_gated`, `promo_gated_bytes`:
	/// promotions a consumer declined (no copy made) and the bytes they would
	/// have charged; `promo_retried`: declined promotions the worker queued
	/// again (a corrective, landing as `reconcile_applied_to_fast`);
	/// `promo_dropped`: abandoned by the worker (the key's placement is no
	/// longer fast, or it is gone) or at the cap (`promo_dropped_overflow`, a
	/// part of the first); `promo_retry_pending(_max)`: the worker's retry set
	/// now and at its peak. All 0 while the gate is `Off`.
	pub promo_level: u64,
	pub promo_gated: u64,
	pub promo_gated_bytes: u64,
	pub promo_retried: u64,
	pub promo_dropped: u64,
	pub promo_dropped_overflow: u64,
	pub promo_retry_pending: u64,
	pub promo_retry_pending_max: u64,

	/// What the migration consumers observed of P against the close level B
	/// when they built a copy (`Observe` or `On`): the largest `P - B`, the
	/// integral of `max(0, P - B)` in byte-seconds (right Riemann at the
	/// samples, a gap capped at 50 ms), and the samples taken.
	pub phys_over_b_max: u64,
	pub phys_over_b_byte_seconds: u64,
	pub phys_obs: u64,

	/// S8, the migration statistics of THIS cache -- what the `MIGSTATS` lines
	/// print, which were process-global statics until S8. Cumulative since the
	/// cache was built; a `wipe()` does not reset them (entries may still be in
	/// flight).
	///
	/// The migration queue: the deepest it has fallen behind (`enqueued -
	/// processed`), and the largest single batch handed to the consumers.
	pub queue_depth_max: u64,
	pub burst_max: u64,

	/// Entries handed to the consumers and not yet finished, by destination
	/// (`pending_demote`: bytes the stack counts as slow that are still in DRAM;
	/// `pending_promote`: the reverse), gauges, and their peaks; and the peak of
	/// `pending_demote - pending_promote` sampled at one instant, the net
	/// mis-placement. Zero under `MIGRATION_QUEUE_THREADS=0`.
	pub pending_demote: u64,
	pub pending_promote: u64,
	pub pending_demote_max: u64,
	pub pending_promote_max: u64,
	pub pending_net_max: u64,

	/// How the queue's entries ended: `mig_applied` moved a value; `mig_gone`
	/// found the object evicted meanwhile, `mig_declined` found it already in
	/// the requested tier, `mig_superseded` lost a race with a `set`, and moved
	/// nothing. Every entry is exactly one of the four, which is what `flush`
	/// counts.
	pub mig_applied: u64,
	pub mig_gone: u64,
	pub mig_declined: u64,
	pub mig_superseded: u64,

	/// Migration drains handed on (`mig_calls`) and eviction passes ended
	/// (`evict_calls`); the objects the stacks' drains asked to demote
	/// (`demo_tot`) and to promote (`promo_tot`) -- intents, not completions:
	/// `demotions`/`promotions` count completions -- and the objects eviction
	/// passes removed (`evict_tot`); and `coalesced_tot`, the entries dropped
	/// because a later entry of the same drain sent the key the other way. A
	/// drain's entries are `demo_tot + promo_tot + coalesced_tot +
	/// reconcile_queued_to_fast + reconcile_queued_to_slow`.
	pub mig_calls: u64,
	pub evict_calls: u64,
	pub demo_tot: u64,
	pub promo_tot: u64,
	pub evict_tot: u64,
	pub coalesced_tot: u64,

	/// The batch sizes behind those totals, as log2 histograms: bucket 0 counts
	/// batches of 0 objects, 1 of 1, 2 of 2-3, 3 of 4-7 ... 15 of 16,384 and
	/// more (drains of demotions, of promotions, and eviction passes).
	pub demo_hist: [u64; crate::worker::MIGSTATS_BUCKETS],
	pub promo_hist: [u64; crate::worker::MIGSTATS_BUCKETS],
	pub evict_hist: [u64; crate::worker::MIGSTATS_BUCKETS],

	/// Reconcile-origin entries (the correctives) handed on to the consumers,
	/// by destination: intents, kept out of `demo_tot`/`promo_tot`, and
	/// (`reconcile_applied_*`) counted separately when they land.
	pub reconcile_queued_to_fast: u64,
	pub reconcile_queued_to_slow: u64,

	/// Times the eviction loop fell back to evicting an arbitrary object
	/// because the policy stack named none (a stack behind its map; DashMap
	/// store only). That path removes the object from the map without telling
	/// the stack. The DIVERGE line's `fallback`.
	pub erase_fallbacks: u64,

	/// Whether this build counts its stats-only counters (the `stats`
	/// feature, `crate::STATS_ENABLED`). Without it the counters, peaks and
	/// histograms above read 0 -- not counted, not "none happened": the hit
	/// split (`fast_hits`, `slow_hits`), the tier-movement and capacity-pass
	/// counters, the reconcile's, the migration queue's (`queue_depth_max`,
	/// `burst_max`, `pending_*`, `mig_*`, `demo_*`/`promo_*`/`evict_*`,
	/// `coalesced_tot`, `erase_fallbacks`) and the gate's event counters
	/// (`metadata_overflows` .. `phys_obs`). The gauges (tier bytes and objects,
	/// P and its peak, eff, M, the gate's state, levels, waiters and
	/// reservations, the over-budget integral) are published either way.
	pub stats_enabled: bool,
}

impl HybridStats {
	/// Total objects tracked across both tiers.
	pub fn total_objects(&self) -> u64 {
		self.fast_objects + self.slow_objects
	}

	/// Total bytes accounted across both tiers.
	pub fn total_bytes_used(&self) -> u64 {
		self.fast_bytes_used + self.slow_bytes_used
	}
}
