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

/// dn: a demotion's DRAM victim: under density demotion (`crate::dens`) the sampled row with the lowest density, once
/// its first table exists (before: the oldest), every row read joining its census; else `pick`'s oldest.
fn pick_fast<K: Clone, V>(objects: &ObjectMapRef<K, V>, n: usize, now: u32) -> Option<(HashedKey, u32, usize)> {
	if crate::dens::on() {
		let ready = crate::dens::ready();
		let got = if ready {
			objects.sample_min_by(Tier::Fast, n, sampled::rand(), now, crate::dens::note_resident, crate::dens::score)
		} else {
			objects.sample_min_by(Tier::Fast, n, sampled::rand(), now, crate::dens::note_resident, |_, age, _| -(age as f32))
		};

		if let Some((key, age, read, oldest, sc)) = got {
			if ready {
				crate::dens::note_pick(!oldest, sc);
			} else {
				crate::dens::note_fallback();
			}

			return Some((key, age, read));
		}
	}

	pick(objects, Tier::Fast, n, now)
}

/// Demotes the fast tier's sampled oldest, as `PaperCache::sampled_demote_one`. `false` when the sample found nothing.
pub(crate) fn demote_one<K: Clone, V>(objects: &ObjectMapRef<K, V>, status: &StatusRef, n: usize) -> bool {
	// q3: the hot pool's own CLOCK (`s3_hot_victim`).
	#[cfg(feature = "get_stages")]
	let t_pick = crate::set_stages::pick_begin();
	let picked = if sampled::s3() { s3_hot_victim(objects, n) } else { pick_fast(objects, n, sampled::now()) };
	#[cfg(feature = "get_stages")]
	crate::set_stages::pick_end(t_pick, picked.as_ref().map_or(0, |p| p.2));
	let Some((key, rank, read)) = picked else {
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

/// ldg2: `demote_one` of a victim already picked (`make_room_for_promotion`'s victim comparison): the same move,
/// counts and fast-tier life. `false` when the move budget is spent (`crate::mig_bw`).
pub(crate) fn demote_picked<K: Clone, V>(
	objects: &ObjectMapRef<K, V>,
	status: &StatusRef,
	(key, rank, read): (HashedKey, u32, usize),
) -> bool {
	if !crate::mig_bw::has_budget() {
		return false;
	}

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

/// ldg4: `demote_one`, answering the victim's value bytes (0 when its move was a no-op); `None` when the sample found
/// nothing or the move budget is spent (`PAPER_LEDGER_ROOM=own`, `make_room_for_promotion`).
pub(crate) fn demote_one_sized<K: Clone, V>(objects: &ObjectMapRef<K, V>, status: &StatusRef, n: usize) -> Option<i64> {
	if !crate::mig_bw::has_budget() {
		return None;
	}

	#[cfg(feature = "get_stages")]
	let t_pick = crate::set_stages::pick_begin();
	let picked = if sampled::s3() { s3_hot_victim(objects, n) } else { pick_fast(objects, n, sampled::now()) };
	#[cfg(feature = "get_stages")]
	crate::set_stages::pick_end(t_pick, picked.as_ref().map_or(0, |p| p.2));
	let Some(victim) = picked else {
		sampled::count(Stat::DemoteEmpty, 1);
		return None;
	};

	demote_picked_sized(objects, status, victim)
}

/// ldg4: `demote_picked`, answering the victim's value bytes (0 when its move was a no-op); `None` when the move
/// budget is spent.
pub(crate) fn demote_picked_sized<K: Clone, V>(
	objects: &ObjectMapRef<K, V>,
	status: &StatusRef,
	(key, rank, read): (HashedKey, u32, usize),
) -> Option<i64> {
	if !crate::mig_bw::has_budget() {
		return None;
	}

	sampled::count(Stat::DemoteSamples, read as u64);

	// Read and let go: the guard holds the shard's read lock, which the move's write lock would wait on.
	let len = objects.get_ref(&key).map_or(0, |object| i64::from(object.value().len()));

	if crate::worker::apply_migration_with(objects, key, Tier::Slow, status.migstats(), None) {
		status.record_hybrid_demotion();
		sampled::count(Stat::Demoted, 1);
		sampled::note_demoted(sampled::since_from_rank(rank));
		Some(len)
	} else {
		sampled::count(Stat::DemoteNoop, 1);
		Some(0)
	}
}

/// Evicts the slow tier's sampled oldest (the fast tier's when no slow row is found), as
/// `PaperCache::sampled_evict_one`. `false` when the samples found nothing.
pub(crate) fn evict_one<K: 'static + Eq + TypeSize, V>(
	objects: &ObjectMapRef<K, V>,
	status: &StatusRef,
	overhead_manager: &OverheadManagerRef,
	n: usize,
) -> bool {
	// q3: three-queue S3-FIFO's own rules.
	if sampled::s3() {
		return s3_evict_one(objects, status, overhead_manager, n);
	}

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
/// ldg2: answers whether the promotion goes -- false only when the ledger's victim comparison refuses it
/// (`crate::ledger_victim`): then nothing was demoted for it.
/// ldg4: with `PAPER_LEDGER_ROOM=own`, it also stops once its victims' value bytes cover the promoted value's.
pub(crate) fn make_room_for_promotion<K: Clone, V>(objects: &ObjectMapRef<K, V>, status: &StatusRef, key: HashedKey) -> bool {
	// st: the whole room loop, timed one call in a few (`crate::set_stages`).
	#[cfg(feature = "get_stages")]
	let t0 = crate::set_stages::room_begin();
	let made = make_room_for_promotion_untimed(objects, status, key);

	#[cfg(feature = "get_stages")]
	crate::set_stages::room_end(t0);
	made
}

fn make_room_for_promotion_untimed<K: Clone, V>(objects: &ObjectMapRef<K, V>, status: &StatusRef, key: HashedKey) -> bool {
	let Some(cfg) = sampled::config() else { return true };

	// bw2: no budget left for the promotion itself (`crate::mig_bw`): make no room for it. `true`: the promotion goes
	// on as before the ledger merge, and `mig_bw::admit` refuses its copy.
	if !crate::mig_bw::has_budget() {
		return true;
	}

	if !cfg.promoter_room {
		return true;
	}

	// Read and let go (the guard holds the shard's read lock; a demotion may want its write lock).
	let found = objects.get_ref(&key).map(|object| (object.value().tier(), i64::from(object.value().len())));

	// ldg: the promoted object's length, for the promotion ledger's class, and the fast tier's capacity, for its
	// warm band (`crate::ledger`).
	if let Some((_, len)) = found {
		crate::ledger::note_promotion_len(len as u32);
	}

	if crate::ledger::warm() {
		crate::ledger::note_fast_capacity(fast_mark(status, 1.0) as u64);
	}

	let Some((Tier::Slow, value)) = found else { return true };
	let target = fast_mark(status, cfg.fast_frac);

	if crate::phys::fast_bytes_approx() + value <= target {
		return true;
	}

	sampled::count(Stat::PromoterRoomCalls, 1);

	// ldg2: the ledger's victim comparison (`crate::ledger_victim`, PAPER_LEDGER_VICTIM=1): with room to make, the
	// victim this room would demote first -- the oldest of a fast-tier sample, picked (and timed) here, and demoted
	// below if the candidate goes. A candidate not expected back sooner than it is refused: nothing is demoted.
	let mut first = None;

	if crate::ledger_victim::on() && crate::phys::fast_bytes_signed() + value > target {
		let mut picked = None;

		crate::ledger::time_room(|| {
			picked = pick(objects, Tier::Fast, cfg.demote_n, sampled::now());
			true
		});

		if !crate::ledger_victim::admits(key, picked.map(|(_, rank, _)| sampled::since_from_rank(rank))) {
			return false;
		}

		first = picked;
	}

	// ldg4: with `PAPER_LEDGER_ROOM=own`, the loop also stops once its victims' bytes cover the promoted value's
	// (`crate::ledger::room_done`): what the fixed placement's new sets push over the target stays theirs.
	let own = crate::ledger::room_own();
	let mut freed = 0i64;
	let mut demoted = 0u64;

	for _ in 0..cfg.max_per_set {
		// ldg: a demotion for this room is timed into the promotion's cost (`crate::ledger::time_room`; off: the call).
		// ldg2: the first is the victim the comparison picked, when it did.
		if crate::ledger::room_done(crate::phys::fast_bytes_signed(), value, target, own, freed) {
			break;
		}

		let went = if own {
			let mut got = None;
			let went = crate::ledger::time_room(|| {
				got = match first.take() {
					Some(victim) => demote_picked_sized(objects, status, victim),
					None => demote_one_sized(objects, status, cfg.demote_n),
				};
				got.is_some()
			});

			freed += got.unwrap_or(0);
			went
		} else {
			crate::ledger::time_room(|| match first.take() {
				Some(victim) => demote_picked(objects, status, victim),
				None => demote_one(objects, status, cfg.demote_n),
			})
		};

		if !went {
			break;
		}

		demoted += 1;
		sampled::count(Stat::PromoterDemoted, 1);
	}

	if own {
		crate::ledger::note_room(demoted, freed, value);
	}

	true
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

	// lcb: under fixed placement too when the band asks for it (`crate::band::bg_demote`, PAPER_BAND_BG_DEMOTE=1).
	if cfg.bg_fast_low > 0.0 && (!cfg.fixed || crate::band::bg_demote()) {
		let low = fast_mark(status, cfg.bg_fast_low);
		let mut k = 0;

		while k < 64 && crate::phys::fast_bytes_signed() > low && demote_one(objects, status, cfg.demote_n) {
			k += 1;
		}

		sampled::count(Stat::BgDemoted, k as u64);

		if cfg.fixed {
			crate::band::note_bg_demoted(k as u64);
		}
		did += k;
	}

	did
}

/// q3: one eviction under three-queue S3-FIFO (`crate::sampled`, `PAPER_SAMPLED_POLICY=s3`): small's oldest while
/// small holds more than its share (moved to main -- a bit -- when it was hit, else evicted into the ghost), else
/// main's sampled oldest (re-queued with one hit spent while it has hits, else evicted). After 64 small entries or
/// `PAPER_S3_TRIES` main samples without a victim, the oldest of both tables' samples goes, whatever its queue
/// (`s3_fallback`). `false` when nothing at all was found.
pub(crate) fn s3_evict_one<K: 'static + Eq + TypeSize, V>(
	objects: &ObjectMapRef<K, V>,
	status: &StatusRef,
	overhead_manager: &OverheadManagerRef,
	n: usize,
) -> bool {
	let Some(cfg) = sampled::config() else { return false };
	let now = sampled::now();
	let small_cap = (status.max_size() as f64 * cfg.s3_small) as i64;
	let evict = |key: HashedKey, stat: Stat| match erase_sized(objects, status, overhead_manager, Some(EraseKey::Hashed(key))) {
		Ok(_) => {
			status.record_hybrid_eviction();
			sampled::count(Stat::Evicted, 1);
			sampled::count(stat, 1);
			true
		},
		Err(_) => {
			sampled::count(Stat::EvictNoop, 1);
			false
		},
	};

	if sampled::s3_small_bytes() > small_cap {
		for _ in 0..64 {
			let Some((key, time)) = sampled::s3_pop_small() else { break };
			// 0: gone, or no longer this entry's item; 1: moved to main; 2: to evict. The map's read guard is
			// dropped before an erase takes the write lock.
			let what = objects.get_ref(&key).map_or(0u8, |object| {
				let stamp = object.value().stamp();

				if sampled::s3_is_main(stamp) || stamp & sampled::S3_TIME != time {
					return 0;
				}

				if sampled::s3_freq(stamp) >= cfg.s3_move {
					object.value().set_stamp(sampled::s3_requeue(stamp, true, sampled::s3_freq(stamp), now));
					return 1;
				}

				2
			});

			match what {
				0 => sampled::count(Stat::S3SmallStale, 1),
				1 => sampled::count(Stat::S3SmallToMain, 1),
				_ => {
					if evict(key, Stat::S3SmallEvicted) {
						sampled::s3_ghost_put(key, status.live_num_objects());
					}

					return true;
				},
			}
		}
	}

	for _ in 0..cfg.s3_tries {
		let Some((key, rank, read)) = objects.sample_oldest(Tier::Slow, n, sampled::rand(), now) else { break };

		sampled::count(Stat::EvictSamples, read as u64);

		if rank == 0 {
			sampled::count(Stat::S3MainEmpty, 1);
			continue;
		}

		let spared = objects.get_ref(&key).is_some_and(|object| {
			let stamp = object.value().stamp();
			let freq = sampled::s3_freq(stamp);

			freq > 0 && {
				object.value().set_stamp(sampled::s3_requeue(stamp, true, freq - 1, now));
				true
			}
		});

		if spared {
			sampled::count(Stat::S3MainReinserted, 1);
			continue;
		}

		evict(key, Stat::S3MainEvicted);
		return true;
	}

	let Some((key, _rank, _tier, read)) = objects.sample_oldest_any(n, sampled::rand(), now) else {
		sampled::count(Stat::EvictEmpty, 1);
		return false;
	};

	sampled::count(Stat::EvictSamples, read as u64);
	evict(key, Stat::S3Fallback);
	true
}

/// q3: the hot pool's victim, for a promotion's room: the fast tier's sampled oldest (by queue time); one with hits
/// left is spared -- one spent, time now: CLOCK -- and the next sample tried, 16 at most, then the last one goes.
fn s3_hot_victim<K, V>(objects: &ObjectMapRef<K, V>, n: usize) -> Option<(HashedKey, u32, usize)> {
	let now = sampled::now();
	let mut read = 0;
	let mut last = None;

	for _ in 0..16 {
		let Some((key, rank, got)) = objects.sample_oldest(Tier::Fast, n, sampled::rand(), now) else { break };

		read += got;

		let spared = objects.get_ref(&key).is_some_and(|object| {
			let stamp = object.value().stamp();
			let freq = sampled::s3_freq(stamp);

			freq > 0 && {
				object.value().set_stamp(sampled::s3_requeue(stamp, true, freq - 1, now));
				true
			}
		});

		if !spared {
			return Some((key, rank, read));
		}

		sampled::count(Stat::S3HotSpared, 1);
		last = Some((key, rank));
	}

	last.map(|(key, rank)| (key, rank, read))
}
