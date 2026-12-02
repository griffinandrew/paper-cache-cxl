/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, pu2): EXACT LRU WITH PROMOTION ON THE SECOND HIT (user 2026-12-02: "an inactive active
//! list ... how typical hot and cold lru lists are implemented"). Off unless `PAPER_LRU_AI=1`; with it off nothing
//! changes. Only `lru-compact-hybrid` in moving mode: with the worker-fixed or the sampled mode it stays off and says so.
//!
//! The design is Linux's active/inactive page lists (`folio_mark_accessed`: an inactive page's first access sets its
//! referenced bit, the next one activates it; the active list's tail is deactivated to the inactive list's head),
//! mapped onto the exact LRU hybrid stack's ONE queue: its fast prefix -- up to the cursor, its oldest fast key -- is the
//! ACTIVE list, in DRAM; its slow suffix is the INACTIVE list, on CXL.
//!
//! ```text
//!   a new key (a Set of an untracked key)   the INACTIVE list's head, right behind the cursor, built slow
//!                                           (PAPER_LRU_AI_NEW=active: the queue's front, fast, as plain LRU)
//!   a hit on an active (fast) key           to the front: plain LRU
//!   a hit on an inactive key, unmarked      MARK it: the node's `freq` != 0, the reference bit the CLOCK and
//!                                           S3-FIFO stacks keep there (no byte more per key); nothing moves
//!   a hit on an inactive key, marked        to the front: promoted to DRAM; the move clears the mark
//!   the active list over its budget         its tail (the cursor) is demoted, in place: the inactive list's head;
//!                                           it carries no mark (a mark is set only on a slow key, and promotion
//!                                           clears it)
//!   eviction                                the queue's tail: the oldest inactive key (unchanged)
//! ```
//!
//! An overwrite (a Set of a tracked key) is a hit, as in plain LRU. A structural key (larger than an empty fast tier)
//! is touched as in plain LRU; it never promotes. The cache builds a value in the tier this rule gives it
//! (`hybrid_policy::admission_tier`): a new key slow, an existing key in the tier it is in -- so the stack and the
//! bytes agree and no correction is queued.
//!
//! Why Linux's lists and not 2Q's probation queue or memcached's HOT/WARM/COLD: the hybrid stack already is one
//! recency order with the tier boundary as a cursor, and Linux's two lists are that order cut at the boundary; the
//! mark is the reference bit the payload already has. 2Q would add a lane with its own size rule, memcached a third
//! segment. As in Linux a marked inactive key stays where it is, so the inactive list is in entry order (demotions
//! and new keys at its head); that order matters only to eviction, which takes its tail.
//!
//! Counters: the policy worker's thread alone (relaxed atomics), per hit or Set event; `LRUAI_STATS` at shutdown.

use std::sync::{
	OnceLock,
	atomic::{AtomicU64, Ordering::Relaxed},
};

use crate::PaperPolicy;

/// The settings when the mode is on.
#[derive(Clone, Copy, Debug)]
pub struct Config {
	/// A new key goes to the inactive list's head (true, the default) or the active list's front.
	pub new_inactive: bool,
}

/// The settings, read once: `PAPER_LRU_AI=1`, `PAPER_LRU_AI_NEW=inactive|active`.
pub fn config() -> Option<&'static Config> {
	static CONFIG: OnceLock<Option<Config>> = OnceLock::new();

	CONFIG
		.get_or_init(|| {
			if !std::env::var("PAPER_LRU_AI").is_ok_and(|v| v.trim() == "1") {
				return None;
			}

			#[cfg(feature = "hybrid_cache_common")]
			if crate::worker_fixed::on() {
				eprintln!("LRUAI WARNING: PAPER_LRU_AI=1 is ignored with PAPER_WORKER_FIXED=1: nothing moves in that mode");
				return None;
			}

			#[cfg(feature = "tiered_object_map")]
			if crate::sampled::on() {
				eprintln!("LRUAI WARNING: PAPER_LRU_AI=1 is ignored with PAPER_SAMPLED=1: the sampled mode has no stack");
				return None;
			}

			let new_inactive = match std::env::var("PAPER_LRU_AI_NEW").ok().as_deref().map(str::trim) {
				None | Some("") | Some("inactive") => true,
				Some("active") => false,
				Some(v) => panic!("LRUAI: PAPER_LRU_AI_NEW={v}: inactive or active"),
			};

			Some(Config { new_inactive })
		})
		.as_ref()
}

/// Whether the mode is on. One load after the first call.
#[inline]
pub fn on() -> bool {
	config().is_some()
}

/// Whether a new key goes to the inactive list (the mode on, and not `PAPER_LRU_AI_NEW=active`).
#[inline]
pub fn new_inactive() -> bool {
	config().is_some_and(|c| c.new_inactive)
}

#[derive(Clone, Copy)]
pub(crate) enum Stat {
	/// Hits on an unmarked inactive key: marked, nothing moved.
	Marked,
	/// Hits on a marked inactive key: promoted to the active front (the rule's only promotion).
	Promoted,
	/// Hits on an active key: to the front.
	ActiveHits,
	/// Hits on a structural key: touched as in plain LRU.
	Structural,
	/// New keys at the inactive head, and at the active front.
	NewInactive,
	NewActive,
}

const NSTATS: usize = 6;

static COUNTS: [AtomicU64; NSTATS] = [const { AtomicU64::new(0) }; NSTATS];

#[inline]
pub(crate) fn count(stat: Stat) {
	COUNTS[stat as usize].fetch_add(1, Relaxed);
}

fn total(stat: Stat) -> u64 {
	COUNTS[stat as usize].load(Relaxed)
}

/// The startup line (the policy worker's construction), when on.
pub(crate) fn announce(policy: PaperPolicy) {
	let Some(cfg) = config() else { return };

	eprintln!(
		"LRUAI on: exact LRU with promotion on the second hit (Linux active/inactive lists over the hybrid stack's one queue): active = the fast prefix (DRAM), inactive = the slow suffix (CXL); a new key -> {}; an inactive key's first hit sets its mark (the node's reference bit) and moves nothing, its next hit promotes it to the active front; the active tail demotes to the inactive head unmarked; eviction takes the inactive tail; policy={policy} new={}",
		match cfg.new_inactive {
			true => "the inactive head, built slow",
			false => "the active front, built fast (PAPER_LRU_AI_NEW=active)",
		},
		match cfg.new_inactive {
			true => "inactive",
			false => "active",
		},
	);

	if !matches!(policy, PaperPolicy::LruCompactHybrid) {
		eprintln!("LRUAI WARNING: policy {policy} is not lru-compact-hybrid: PAPER_LRU_AI changes nothing");
	}
}

/// `LRUAI_STATS`, at the policy worker's shutdown, when on.
pub(crate) fn dump() {
	let Some(cfg) = config() else { return };

	eprintln!(
		"LRUAI_STATS new={} marked={} promoted={} active_hits={} structural={} new_inactive={} new_active={}",
		match cfg.new_inactive {
			true => "inactive",
			false => "active",
		},
		total(Stat::Marked),
		total(Stat::Promoted),
		total(Stat::ActiveHits),
		total(Stat::Structural),
		total(Stat::NewInactive),
		total(Stat::NewActive),
	);
}
