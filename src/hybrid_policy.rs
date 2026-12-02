/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! Where each hybrid design's admission rule lives.
//!
//! All 24 `TieredBuffer`-based designs share the two
//! `impl<K, S> PaperCache<K, TieredBuffer, S>` blocks in `lib.rs`, gated only
//! on `hybrid_cache_common`. The one thing that still genuinely differs
//! between them on the `set()` path is which tier a value is built in, so
//! that is all this module holds: [`admission_tier`], a runtime `match` over
//! the cache's [`PaperPolicy`] with one arm per design.
//!
//! Dispatch is *runtime*, not compile-time. Every hybrid build compiles all 24
//! designs; the policy is chosen when the cache is constructed and stored in
//! `AtomicStatus`, so two caches in one process can run different designs.
//! An earlier revision dispatched through a `HybridPolicy` trait with one
//! marker type per feature, selected by an `ActiveHybridPolicy` alias and
//! kept unambiguous by `compile_error!` guards; all of that is gone.

use crate::{HashedKey, ObjectMapRef, Tier};
use crate::status::AtomicStatus;
use crate::policy::PaperPolicy;
use crate::tiered_buffer::TieredBuffer;

/// The object map type every hybrid-cache design uses. Resolves to whatever
/// `ObjectMapRef<K, TieredBuffer>` resolves to crate-wide -- a plain
/// `DashMap`, or the merged store under `merged_object_store` --
/// rather than always hardcoding `DashMap`. `admission_tier` implementations
/// go through the `ObjectStore` abstraction (see `crate::object_store`) so
/// they work unchanged against either.
pub type HybridObjectMap<K> = ObjectMapRef<K, TieredBuffer>;

/// Which tier a `set()` builds the value's bytes in, for the given hybrid
/// policy.
///
/// Runtime replacement for the per-design `HybridPolicy` marker types this
/// crate used to dispatch through at compile time: one match, with each arm
/// carrying its design's admission rule
/// verbatim. Non-hybrid policies never reach `set()` on a hybrid cache
/// (construction rejects them), so the catch-all admits fast, which is also
/// every design's default for a brand-new key except the ghost variants.
pub fn admission_tier<K>(
	policy: PaperPolicy,
	hashed_key: HashedKey,
	status: &AtomicStatus,
	objects: &HybridObjectMap<K>,
) -> Tier {
	use crate::object_store::ObjectStore;

	// Shared bindings the arms below use; harmless where unused.
	let _ = (&hashed_key, &status, &objects);

	match policy {
		// CLOCK shares FIFO's contract exactly: a re-set does not move the key,
		// so a key already demoted stays slow and its bytes must be rebuilt in
		// PMEM, while a brand-new key is inserted at the head -- inside the
		// fast prefix -- and is built in DRAM.
		PaperPolicy::FifoCompactHybrid | PaperPolicy::ClockCompactHybrid | PaperPolicy::LruLfuCompactHybrid(..) => {
			let existing_tier = objects.get_ref(&hashed_key)
				.map(|object| if object.value().is_fast() { crate::Tier::Fast } else { crate::Tier::Slow });
			match existing_tier {
				Some(crate::Tier::Slow) => crate::Tier::Slow,
				Some(crate::Tier::Fast) | None => crate::Tier::Fast,
			}
		},
		// LfuCompactHybrid admits to fast until the tier fills, then latches
		// shut. Stating that here is load-bearing: when this arm was missing,
		// it did not fail to compile -- it fell through to the catch-all
		// below and every brand-new key was built in DRAM regardless of the
		// latch, while the stack recorded it as slow and emitted no migration
		// (the latched path deliberately emits none, because it trusts this
		// function to have placed the bytes already). The fast tier then
		// physically held objects the stack believed were in PMEM, and 63% of
		// promotions were declined as "already in the requested tier".
		//
		// The latch is the stack's, as the worker PUBLISHED it: right after
		// the event that moved it (`PolicyWorker::publish_admission_latch`),
		// for the DashMap LFU stack and the merged store's LFU order alike. A
		// burst of new keys can still outrun it -- the keys set before the
		// worker reached the `Set` that latched are built fast -- and the
		// `Set` event carries the tier built here, so the policy worker's
		// reconcile queues the correction (S3). The same holds for every arm
		// that reads an existing key's PHYSICAL tier: a migration of the key
		// can land between that read and the insert.
		//
		// `LfuGlobalCompactHybrid` shares the contract exactly: its stack has
		// the same latch and mirrors it the same way, and evicting from DRAM
		// never reopens it -- a fast victim frees room only a refill
		// PROMOTION may take, never a brand-new key.
		PaperPolicy::LfuCompactHybrid | PaperPolicy::LfuGlobalCompactHybrid => {
			match objects.get_ref(&hashed_key) {
				Some(object) => match object.value().is_fast() {
					true => crate::Tier::Fast,
					false => crate::Tier::Slow,
				},
				None if status.hybrid_admission_latched() => crate::Tier::Slow,
				None => crate::Tier::Fast,
			}
		},
		// SCRATCH (bp-promoload, pu2): exact LRU with promotion on the second hit (`crate::lru_ai`): a new key is built
		// slow, at the inactive list's head (fast under PAPER_LRU_AI_NEW=active); an existing key in the tier it is in
		// -- an overwrite is a hit, and the stack decides whether it promotes.
		PaperPolicy::LruCompactHybrid if crate::lru_ai::on() => match objects.get_ref(&hashed_key) {
			Some(object) => match object.value().is_fast() {
				true => crate::Tier::Fast,
				false => crate::Tier::Slow,
			},
			None if crate::lru_ai::new_inactive() => crate::Tier::Slow,
			None => crate::Tier::Fast,
		},
		PaperPolicy::LruCompactHybrid | PaperPolicy::LruSizedCompactHybrid | PaperPolicy::TwoQFastAdmissionReprieveCompactHybrid(..) | PaperPolicy::TwoQFullFastAdmissionCompactHybrid(..) | PaperPolicy::WTinyLfuCompactHybrid(..) | PaperPolicy::WTinyLfuAdaptiveCompactHybrid(..) => {
			// Unconditionally Fast, and correct for every case: a brand-new
			// key lands in `a1_in`, which is structurally Fast; a re-set of an
			// `a1_out` key falls through to `promote_from_a1_out`, which makes
			// it Fast; a re-set of an `am`-slow key falls through to `touch_am`,
			// which does the same. Deliberately NOT the `Some(_) => Fast,
			// None => Slow` arm the plain 2Q designs use -- that would defeat
			// fast admission.
			crate::Tier::Fast
		},
		PaperPolicy::S3FifoGhostCompactHybrid(..) | PaperPolicy::S3FifoGhostLazyDemotionCompactHybrid(..) | PaperPolicy::S3FifoCompactHybrid(..) | PaperPolicy::S3FifoFaithfulCompactHybrid(..) | PaperPolicy::S3FifoFaithfulReprieveCompactHybrid(..) => {
			match objects.get_ref(&hashed_key) {
				Some(object) => match object.value().is_fast() {
					true => crate::Tier::Fast,
					false => crate::Tier::Slow,
				},
				None => crate::Tier::Slow,
			}
		},
		PaperPolicy::S3FifoGhostLazyDemotionFastAdmissionCompactHybrid(..) | PaperPolicy::S3FifoGhostLazyDemotionFastAdmissionMidpointCompactHybrid(..) | PaperPolicy::S3FifoFaithfulFastAdmissionCompactHybrid(..) | PaperPolicy::S3FifoFaithfulFastAdmissionReprieveCompactHybrid(..) => {
			match objects.get_ref(&hashed_key) {
				Some(object) => match object.value().is_fast() {
					true => crate::Tier::Fast,
					false => crate::Tier::Slow,
				},
				None => crate::Tier::Fast,
			}
		},
		PaperPolicy::S3FifoLazyDemotionFastAdmissionMidpointReprieveCompactHybrid(..) | PaperPolicy::S3FifoLazyDemotionFastAdmissionReprieveCompactHybrid(..) | PaperPolicy::S3FifoLazyDemotionFastAdmissionSplitSlowReprieveCompactHybrid(..) => {
			match objects.get_ref(&hashed_key) {
				Some(object) if object.value().is_slow() => crate::Tier::Slow,
				_ => crate::Tier::Fast,
			}
		},
		PaperPolicy::S3FifoLazyDemotionReprieveCompactHybrid(..) => {
			match objects.get_ref(&hashed_key) {
				Some(object) if object.value().is_slow() => crate::Tier::Slow,
				Some(_) => crate::Tier::Fast,
				None => crate::Tier::Slow,
			}
		},
		PaperPolicy::TwoQGhostCompactHybrid(..) | PaperPolicy::TwoQCompactHybrid(..) => {
			match objects.get_ref(&hashed_key) {
				Some(_) => crate::Tier::Fast,
				None => crate::Tier::Slow,
			}
		},
		// Exhaustive on purpose -- NO catch-all. Every arm above is a
		// deliberate admission contract, and a policy that reaches this
		// function without one gets whatever the fallback happened to be,
		// silently. That is exactly how `LfuCompactHybrid` spent a full
		// evaluation admitting into the wrong tier. Adding a policy is now a
		// compile error until its admission tier is stated.
		// All-DRAM policies never reach here (no tiers), but the match must
		// still name them.
		PaperPolicy::LruCompact
		| PaperPolicy::LfuCompact
		| PaperPolicy::FifoCompact
		| PaperPolicy::ClockCompact
		| PaperPolicy::SieveCompact
		| PaperPolicy::MruCompact
		| PaperPolicy::TwoQCompact(..)
		| PaperPolicy::Arc
		| PaperPolicy::SThreeFifoCompact(..) => crate::Tier::Fast,
	}
}
