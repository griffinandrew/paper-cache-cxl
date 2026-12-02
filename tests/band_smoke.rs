/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, lcb): the promotions-only band (`crate::band`) ON, end to end, with background demotion,
//! on sampled fixed placement with promotions. A binary of its own: the modes read their settings from the
//! environment once per process, so this file sets them before its one cache exists.
//!
//! Run with:
//!   cargo test --release --features lru_compact_hybrid_cache,tiered_object_map,thin_header,fused_thin,stats \
//!     --test band_smoke

#![cfg(all(feature = "lru_compact_hybrid_cache", feature = "tiered_object_map", feature = "fused_thin"))]

use paper_cache::{CacheTierSize, PaperCache, PaperPolicy, TieredBuffer};
use std::time::{Duration, Instant};

#[test]
fn band_keeps_sets_under_their_line_and_background_threads_demote() {
	for (k, v) in [
		("PAPER_SAMPLED", "1"),
		("PAPER_SAMPLED_STATIC", "1"),
		("PAPER_SAMPLED_STATIC_PROMOTE", "1"),
		("PAPER_SAMPLED_PROMOTER_ROOM", "1"),
		("PAPER_SAMPLED_BG_FAST_LOW", "0.7"),
		("PAPER_SAMPLED_BG_THREADS", "1"),
		("PAPER_EVICT_NO_FALLBACK", "1"),
		("PAPER_BAND_SET_FRAC", "0.5"),
		("PAPER_BAND_BG_DEMOTE", "1"),
	] {
		// SAFETY: the first thing this binary's only test does, before any thread of the cache exists.
		unsafe { std::env::set_var(k, v) };
	}

	let b = paper_cache::band::config().expect("the band should take on fixed placement with promotions");

	assert_eq!(b.set_frac, Some(0.5));
	assert!(b.bg_demote);

	let cache = PaperCache::<u32, TieredBuffer>::new(32 << 20, CacheTierSize::Bytes(1 << 20), PaperPolicy::LruCompactHybrid)
		.expect("cache should construct");
	let value = vec![7u8; 1000];
	const KEYS: u32 = 6000;

	for k in 0..KEYS {
		cache.set(k, &value, None).expect("set should succeed");
	}

	// SETs alone stop at the set line: DRAM holds about half of eff, and SETs that would have fit under the promotion
	// line went to CXL because of the band.
	let eff = cache.effective_fast_capacity() as i64;
	let fast = paper_cache::phys::fast_bytes_signed();
	let t = paper_cache::band::totals();

	assert!(eff > 0, "eff measured");
	// (eff can move a little as the worker republishes it: a tenth of slack over the line.)
	assert!(fast <= (eff as f64 * 0.6) as i64 + 4 * 1000, "SETs stop at the set line: fast {fast} of eff {eff}");
	assert!(t.sets_slow > 0 && t.sets_slow_by_band > 0, "SETs sent slow by the band: {t:?}");
	assert_eq!(t.bg_demoted, 0, "nothing over bg_fast_low yet, nothing demoted: {t:?}");

	// Reads: every slow hit promotes (no gate), promotions take DRAM over the set line and past bg_fast_low, and the
	// background thread demotes it back down.
	let deadline = Instant::now() + Duration::from_secs(30);

	while paper_cache::band::totals().bg_demoted == 0 && Instant::now() < deadline {
		for k in 0..KEYS {
			assert_eq!(cache.get(&k).expect("no key is evicted here"), value);
		}

		std::thread::sleep(Duration::from_millis(2));
	}

	let t = paper_cache::band::totals();
	let fast = paper_cache::phys::fast_bytes_signed();

	assert!(t.bg_demoted > 0 && t.bg_passes > 0, "the background thread demoted under fixed placement: {t:?}");
	// The promotion line is not exact at this size: a promotion's room check reads the folded DRAM total first, which
	// can trail the exact one by up to 2 MiB (twice this whole tier), so promotions may run a few objects past 0.85.
	// At the benchmarks' 1-5 GiB tiers that is under 0.2%. Here: promotions stay inside the tier.
	assert!(fast <= eff + 4 * 1000, "promotions stay inside the DRAM tier: fast {fast} of eff {eff}");

	// New SETs after the promotions still go to CXL: DRAM sits over the set line.
	let before = paper_cache::band::totals().sets_slow;

	for k in KEYS..KEYS + 200 {
		cache.set(k, &value, None).expect("set should succeed");
	}

	let t = paper_cache::band::totals();

	assert!(t.sets_slow >= before + 190, "SETs over the set line go to CXL: {t:?}");
	println!("BAND smoke: eff {eff} fast {fast} {t:?}");
}
