/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, mr): sampled tiering's room-making OFF the set path (`crate::sampled`), on the map and
//! the status alone so that a promotion consumer (generic) and the background thread can run it:
//!
//! * THE PROMOTER MAKES ROOM (`PAPER_SAMPLED_PROMOTER_ROOM=1`): before a promotion's copy, while the copy would put
//!   the fast tier's value bytes over `fast_frac x eff`, the consumer demotes the fast tier's sampled oldest
//!   itself -- so promotions alone (a GET-only phase) cannot take the fast tier past its target.
//! * THE BACKGROUND THREAD (`sampled-bg`; `PAPER_SAMPLED_BG_FAST_LOW` / `PAPER_SAMPLED_BG_TOTAL_LOW`, 0 = off):
//!   demotes while the fast tier is over `bg_fast_low x eff` and evicts while the cache is over
//!   `bg_total_low x max_size`, 64 victims a pass at most, sleeping `PAPER_SAMPLED_BG_SLEEP_US` (50) after a pass
//!   with nothing to do (`PAPER_SAMPLED_BG_THREADS` of them, 1) -- so a set rarely finds work left at the
//!   higher marks (`fast_frac`, `high`).
//!
//! The victim pick is `PaperCache::sampled_pick`'s, here without the cache handle.

use crate::{
	EraseKey, HashedKey, ObjectMapRef, OverheadManagerRef, StatusRef, Tier, erase_sized,
	sampled::{self, Config, Stat},
};
use typesize::TypeSize;

/// The victim of `tier` and the rows its sample read, as `PaperCache::sampled_pick`: without a pool, the sample's
/// best-ranked; with one, the pool's, once a fresh read agrees.
pub(crate) fn pick<K, V>(objects: &ObjectMapRef<K, V>, tier: Tier, n: usize, now: u32) -> Option<(HashedKey, u32, usize)> {
	let cap = sampled::config().map_or(0, |c| c.pool);

	if cap == 0 {
		return objects.sample_oldest(tier, n, sampled::rand(), now);
	}

	sampled::with_pool(tier == Tier::Slow, |pool| {
		let read = objects.sample_each(tier, n, sampled::rand(), |key, stamp| pool.offer(cap, now, key, stamp));

		for _ in 0..=cap {
			let Some((key, stamp)) = pool.take_oldest(now) else { break };

			sampled::count(Stat::PoolPeeks, 1);

			match objects.sampled_peek(key) {
				Some((t, s)) if t == tier && s == stamp => return Some((key, sampled::rank(now, stamp), read)),
				Some((t, s)) if t == tier => {
					sampled::count(Stat::PoolTouched, 1);
					pool.offer(cap, now, key, s);
				},
				_ => sampled::count(Stat::PoolStale, 1),
			}
		}

		objects.sample_oldest(tier, n, sampled::rand(), now).map(|(key, rank, more)| (key, rank, read + more))
	})
}

/// The fast tier's value-byte mark at `frac` of its effective capacity (the whole capacity before one is measured).
pub(crate) fn fast_mark(status: &StatusRef, frac: f64) -> i64 {
	let eff = match status.effective_fast_capacity() as u64 {
		0 => status.whole_fast_tier_capacity() as u64,
		eff => eff,
	};

	(eff as f64 * frac) as i64
}

/// Demotes the fast tier's sampled oldest, as `PaperCache::sampled_demote_one`. `false` when the sample found nothing.
pub(crate) fn demote_one<K: Clone, V>(objects: &ObjectMapRef<K, V>, status: &StatusRef, n: usize) -> bool {
	let Some((key, rank, read)) = pick(objects, Tier::Fast, n, sampled::now()) else {
		sampled::count(Stat::DemoteEmpty, 1);
		return false;
	};

	sampled::count(Stat::DemoteSamples, read as u64);

	if crate::worker::apply_migration_with(objects, key, Tier::Slow, status.migstats(), None) {
		status.record_hybrid_demotion();
		sampled::count(Stat::Demoted, 1);
		sampled::note_demoted(sampled::since_from_rank(rank));
	} else {
		sampled::count(Stat::DemoteNoop, 1);
	}

	true
}

/// Evicts the slow tier's sampled oldest (the fast tier's when no slow row is found), as
/// `PaperCache::sampled_evict_one`. `false` when the samples found nothing.
pub(crate) fn evict_one<K: 'static + Eq + TypeSize, V>(
	objects: &ObjectMapRef<K, V>,
	status: &StatusRef,
	overhead_manager: &OverheadManagerRef,
	n: usize,
) -> bool {
	// st: static placement (`PAPER_SAMPLED_STATIC=1`): the oldest of both tables' samples, whatever its tier.
	if sampled::fixed() {
		let Some((key, _rank, tier, read)) = objects.sample_oldest_any(n, sampled::rand(), sampled::now()) else {
			sampled::count(Stat::EvictEmpty, 1);
			return false;
		};

		sampled::count(Stat::EvictSamples, read as u64);
		sampled::count(if tier == Tier::Fast { Stat::StaticEvictFast } else { Stat::StaticEvictSlow }, 1);

		match erase_sized(objects, status, overhead_manager, Some(EraseKey::Hashed(key))) {
			Ok(_) => {
				status.record_hybrid_eviction();
				sampled::count(Stat::Evicted, 1);
			},
			Err(_) => sampled::count(Stat::EvictNoop, 1),
		}

		return true;
	}

	let now = sampled::now();
	let victim = match pick(objects, Tier::Slow, n, now) {
		Some(victim) => Some(victim),
		None => {
			sampled::count(Stat::EvictFromFast, 1);
			pick(objects, Tier::Fast, n, now)
		},
	};

	let Some((key, _rank, read)) = victim else {
		sampled::count(Stat::EvictEmpty, 1);
		return false;
	};

	sampled::count(Stat::EvictSamples, read as u64);

	match erase_sized(objects, status, overhead_manager, Some(EraseKey::Hashed(key))) {
		Ok(_) => {
			status.record_hybrid_eviction();
			sampled::count(Stat::Evicted, 1);
		},
		Err(_) => sampled::count(Stat::EvictNoop, 1),
	}

	true
}

/// The promoter's room (`PAPER_SAMPLED_PROMOTER_ROOM=1`), asked by a promotion consumer before it copies `key` into
/// the fast tier: while the copy would put the fast tier over `fast_frac x eff`, demote; at most `max_per_set`.
pub(crate) fn make_room_for_promotion<K: Clone, V>(objects: &ObjectMapRef<K, V>, status: &StatusRef, key: HashedKey) {
	let Some(cfg) = sampled::config() else { return };

	if !cfg.promoter_room {
		return;
	}

	// Read and let go (the guard holds the shard's read lock; a demotion may want its write lock).
	let found = objects.get_ref(&key).map(|object| (object.value().tier(), i64::from(object.value().len())));
	let Some((Tier::Slow, value)) = found else { return };
	let target = fast_mark(status, cfg.fast_frac);

	if crate::phys::fast_bytes_approx() + value <= target {
		return;
	}

	sampled::count(Stat::PromoterRoomCalls, 1);

	for _ in 0..cfg.max_per_set {
		if crate::phys::fast_bytes_signed() + value <= target || !demote_one(objects, status, cfg.n) {
			break;
		}

		sampled::count(Stat::PromoterDemoted, 1);
	}
}

/// One pass of the background thread: evictions down to `bg_total_low`, then demotions down to `bg_fast_low`, 64
/// victims each at most. Answers the victims.
pub(crate) fn bg_pass<K: 'static + Eq + TypeSize + Clone, V>(
	objects: &ObjectMapRef<K, V>,
	status: &StatusRef,
	overhead_manager: &OverheadManagerRef,
	cfg: &Config,
) -> usize {
	let mut did = 0;

	if cfg.bg_total_low > 0.0 {
		let policy = status.policy();
		let low = (status.max_size() as f64 * cfg.bg_total_low) as u64;
		let mut k = 0;

		while k < 64 && status.used_size(&policy) as u64 > low && evict_one(objects, status, overhead_manager, cfg.n) {
			k += 1;
		}

		sampled::count(Stat::BgEvicted, k as u64);
		did += k;
	}

	if cfg.bg_fast_low > 0.0 && !cfg.fixed {
		let low = fast_mark(status, cfg.bg_fast_low);
		let mut k = 0;

		while k < 64 && crate::phys::fast_bytes_signed() > low && demote_one(objects, status, cfg.n) {
			k += 1;
		}

		sampled::count(Stat::BgDemoted, k as u64);
		did += k;
	}

	did
}
