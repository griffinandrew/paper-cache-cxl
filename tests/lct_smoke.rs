/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! SCRATCH (bp-promoload, lct): time-based tiering's gate (`PAPER_LCT=1`, `crate::lct`) ON, end to end, on sampled
//! fixed placement with promotions. A binary of its own: the modes read their settings from the environment once per
//! process, so this file sets them before its one cache exists. `PAPER_LCT_CLOCK` (bytes or wall) comes from the
//! environment the test runs in, so the build script runs it once per clock.
//!
//! Run with:
//!   cargo test --release --features lru_compact_hybrid_cache,tiered_object_map,thin_header,fused_thin,stats \
//!     --test lct_smoke

#![cfg(all(feature = "lru_compact_hybrid_cache", feature = "tiered_object_map", feature = "fused_thin"))]

use paper_cache::{CacheTierSize, PaperCache, PaperPolicy, TieredBuffer};
use std::time::{Duration, Instant};

#[test]
fn lct_gate_decides_every_slow_hit_end_to_end() {
	for (k, v) in [
		("PAPER_SAMPLED", "1"),
		("PAPER_SAMPLED_STATIC", "1"),
		("PAPER_SAMPLED_STATIC_PROMOTE", "1"),
		("PAPER_SAMPLED_PROMOTER_ROOM", "1"),
		("PAPER_EVICT_NO_FALLBACK", "1"),
		("PAPER_LCT", "1"),
	] {
		// SAFETY: the first thing this binary's only test does, before any thread of the cache exists.
		unsafe { std::env::set_var(k, v) };
	}

	assert!(paper_cache::lct::on(), "PAPER_LCT=1 on fixed placement with promotions should take");

	let cache = PaperCache::<u32, TieredBuffer>::new(32 << 20, CacheTierSize::Bytes(1 << 20), PaperPolicy::LruCompactHybrid)
		.expect("cache should construct");
	let value = vec![7u8; 1000];
	const KEYS: u32 = 6000;

	for k in 0..KEYS {
		cache.set(k, &value, None).expect("set should succeed");
	}

	// Rule 4: the first keys fill DRAM to its target, the rest go to CXL; the clock moved by the DRAM ones.
	let t = paper_cache::lct::totals();

	assert!(t.sets_dram > 0 && t.sets_cxl > 0, "SETs to both tiers: {t:?}");
	assert!(t.sets_dram + t.sets_cxl >= u64::from(KEYS), "every SET counted: {t:?}");
	assert!(t.inserted >= t.sets_dram * 1000, "the clock counts the DRAM SETs' bytes: {t:?}");

	// Rule 3: slow hits are decided, the first ones without a turnover; their promotions' room demotions measure it.
	let deadline = Instant::now() + Duration::from_secs(30);

	while paper_cache::lct::turnover() == 0 && Instant::now() < deadline {
		std::thread::sleep(Duration::from_millis(5));

		for k in 0..KEYS {
			let _ = cache.get(&k);
		}
	}

	assert!(paper_cache::lct::turnover() > 0, "room demotions measured DRAM turnover: {:?}", paper_cache::lct::totals());

	// Gated reads: every slow hit decided exactly once, by the gap against the measured turnover.
	for _ in 0..3 {
		std::thread::sleep(Duration::from_millis(5));

		for k in 0..KEYS {
			assert_eq!(cache.get(&k).expect("no key is evicted here"), value);
		}
	}

	let t = paper_cache::lct::totals();
	let decided = t.allowed + t.allowed_unmeasured + t.declined + t.declined_beyond_ring;

	assert!(t.cxl_hits > 0, "slow hits seen: {t:?}");
	assert_eq!(decided, t.cxl_hits, "every slow hit decided once: {t:?}");
	assert!(t.allowed_unmeasured > 0, "the first slow hits promote before any turnover: {t:?}");
	assert!(t.allowed + t.declined > 0, "slow hits gated once the turnover is measured: {t:?}");
	assert_eq!(t.declined_beyond_ring, 0, "no access is older than the ring here: {t:?}");
	println!("LCT smoke: {t:?}");
}
