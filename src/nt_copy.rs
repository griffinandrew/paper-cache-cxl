//! SCRATCH (bp-promoload, ntc): non-temporal (streaming-store) copies of a value's bytes INTO THE SLOW TIER.
//!
//! Ported from the `nt` prototype (cache_nt 5100ad2, `DEMOTE_NT`, demotions only) onto the `fused_thin` /
//! `thin_header` layout, where an item is one allocation on its tier: the 8-byte count word, the item's header, the
//! key, then the value's bytes (`value_thin.rs`).
//!
//! An ordinary store to a CXL line first reads the line for ownership (an RFO: a CXL read of a line that is about to
//! be overwritten whole) and then leaves it in the shared LLC as data nobody is about to read. A streaming store
//! (`vmovntdq`) write-combines straight to memory: no RFO, no cache fill.
//!
//! Two hooks, each behind its own switch, default off; the knobs are read ONCE (first use) into a static:
//!
//! * `PAPER_NT_DEMOTE=1` -- a migration's copy into the slow tier: `TieredValue::migrated_to(Tier::Slow)`, the copy
//!   every demotion builds (`apply_migration_with`).
//! * `PAPER_NT_SET=1` -- a value built directly on the slow tier at SET time: `PendingSet::write` (what
//!   `PaperCache::set` / `set_borrowed` and a permit's `write` copy the client's bytes with), and
//!   `TieredValue::new_in` / `new_in_bytes` with `Tier::Slow` (`Object::new_in`, the non-hybrid shapes).
//! * `PAPER_NT_MIN` -- only values of at least this many bytes stream (default 1024).
//!
//! * lcn: `PAPER_NT_PROMOTE=1` -- a migration's copy into the FAST tier, a promotion (`migrated_to(Tier::Fast)`), with
//!   its own floor `PAPER_NT_PROMOTE_MIN` (bytes, default 8192: in the tiersweep a streamed copy into DRAM wins from
//!   8 KiB up, and a read soon after a streamed write is slower below that). Line `NTCOPY promote on: ...`.
//!
//! Fast-tier builds never come here. The first read of the knobs prints
//! `NTCOPY on: demote=.. set=.. min=.. avx2=..` when either switch is on.
//!
//! Only x86_64 with AVX2 streams: on another target, or a CPU without AVX2 (`is_x86_feature_detected!`), a
//! switched-on copy takes ordinary stores and is counted as a fallback (`noavx2`).
//!
//! THE COPY ([`copy_nt`]): the destination is split at 64-byte line boundaries. The partial head and tail lines --
//! which share their lines with the item's count word, header and key, or with the next allocation -- get ordinary
//! stores; every whole line in between gets two 32-byte streaming stores. So no line mixes the two kinds, and no
//! streaming store touches a byte outside the value. A copy with fewer than two whole destination lines is all
//! ordinary stores (counted `small`).
//!
//! ORDERING: streaming stores are weakly ordered -- x86-TSO does not order them before later stores, as it does
//! ordinary ones. [`copy_nt`] ends with an `sfence` after its last streaming store, so every byte of the value is
//! globally visible before any later store of this thread: before a set's `assume_init` writes the item's header,
//! before the stamp's compare-exchange on the count word, and before the map insert (a set) or the migration's
//! `swap_value` under the shard write lock (a demotion) publishes the item. A reader reaches an item only through the
//! map, so it can never see a partial value. The header, key and count are written with ordinary stores, as before.
//!
//! STATS: the `NTCOPY` line the policy worker prints at shutdown (beside `TOTALGATE_STATS`), with, per hook, the
//! copies and bytes that streamed (`nt`), that took ordinary stores because the value -- or the piece of it written --
//! was too small (`small`), and that took ordinary stores for want of AVX2 (`noavx2`). Counted only while the hook's
//! switch is on, in per-thread-striped counters (no shared line on the set path).

use std::sync::{
	OnceLock,
	atomic::{AtomicU64, AtomicUsize, Ordering},
};

use crate::Tier;

/// Which copy into the slow tier this is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Hook {
	/// A migration's copy into the slow tier (`PAPER_NT_DEMOTE`).
	Demote = 0,

	/// A value built on the slow tier at SET time (`PAPER_NT_SET`).
	Set = 1,

	/// lcn: a migration's copy into the fast tier, a promotion (`PAPER_NT_PROMOTE`).
	Promote = 2,
}

impl Hook {
	/// A SET's build on `tier`: the `Set` hook for the slow tier, none for the fast one.
	#[inline]
	pub(crate) fn set_on(tier: Tier) -> Option<Hook> {
		matches!(tier, Tier::Slow).then_some(Hook::Set)
	}

	/// A migration's copy into `tier`: the `Demote` hook for the slow tier, none for a promotion.
	#[inline]
	pub(crate) fn migration_to(tier: Tier) -> Option<Hook> {
		if matches!(tier, Tier::Slow) {
			return Some(Hook::Demote);
		}

		// lcn: a promotion streams only when its own switch is on (`PAPER_NT_PROMOTE`); off, no hook at all.
		(matches!(tier, Tier::Fast) && promote_knobs().on).then_some(Hook::Promote)
	}
}

/// How a switched-on copy went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Path {
	/// Streamed: the whole lines with streaming stores, the partial head and tail lines with ordinary ones.
	Nt = 0,

	/// Ordinary stores: the value was under `PAPER_NT_MIN`, or the piece written had fewer than two whole lines.
	Small = 1,

	/// Ordinary stores: no AVX2 (or not x86_64).
	NoAvx2 = 2,
}

/// The knobs, as read from the environment once.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Knobs {
	/// `PAPER_NT_DEMOTE=1`.
	pub demote: bool,

	/// `PAPER_NT_SET=1`.
	pub set: bool,

	/// `PAPER_NT_MIN`, bytes (default 1024).
	pub min: usize,

	/// AVX2 detected at run time (x86_64 only).
	pub avx2: bool,
}

impl Knobs {
	#[inline]
	fn on(&self, hook: Hook) -> bool {
		match hook {
			Hook::Demote => self.demote,
			Hook::Set => self.set,
			Hook::Promote => promote_knobs().on,
		}
	}
}

static KNOBS: OnceLock<Knobs> = OnceLock::new();

/// lcn: the promotion hook's knobs, read once (apart from `Knobs`, whose literal the tests build).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PromoteKnobs {
	/// `PAPER_NT_PROMOTE=1`.
	pub on: bool,

	/// `PAPER_NT_PROMOTE_MIN`, bytes (default 8192).
	pub min: usize,
}

static PROMOTE: OnceLock<PromoteKnobs> = OnceLock::new();

/// lcn: the promotion hook's knobs in force (read on first use; `NTCOPY promote on: ...` when switched on).
#[inline]
pub(crate) fn promote_knobs() -> PromoteKnobs {
	#[cfg(test)]
	if let Some(forced) = test_override::promote() {
		return forced;
	}

	*PROMOTE.get_or_init(|| {
		let p = PromoteKnobs {
			on: env_flag("PAPER_NT_PROMOTE"),
			min: std::env::var("PAPER_NT_PROMOTE_MIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8192),
		};

		if p.on {
			eprintln!("NTCOPY promote on: min={} avx2={}", p.min, avx2_available() as u8);
		}

		p
	})
}

fn env_flag(name: &str) -> bool {
	matches!(std::env::var(name).as_deref().map(str::trim), Ok("1" | "on" | "true" | "yes"))
}

/// Whether this CPU has AVX2 (always false off x86_64).
pub(crate) fn avx2_available() -> bool {
	#[cfg(target_arch = "x86_64")]
	{
		std::is_x86_feature_detected!("avx2")
	}

	#[cfg(not(target_arch = "x86_64"))]
	{
		false
	}
}

fn read_knobs() -> Knobs {
	let k = Knobs {
		demote: env_flag("PAPER_NT_DEMOTE"),
		set: env_flag("PAPER_NT_SET"),
		min: std::env::var("PAPER_NT_MIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024),
		avx2: avx2_available(),
	};

	if k.demote || k.set {
		eprintln!(
			"NTCOPY on: demote={} set={} min={} avx2={}{}",
			k.demote as u8,
			k.set as u8,
			k.min,
			k.avx2 as u8,
			if k.avx2 { "" } else { " (no AVX2: every switched-on copy falls back to ordinary stores)" },
		);
	}

	k
}

/// The knobs in force (read on first use).
#[inline]
pub(crate) fn knobs() -> Knobs {
	#[cfg(test)]
	if let Some(forced) = test_override::get() {
		return forced;
	}

	*KNOBS.get_or_init(read_knobs)
}

// ---------------------------------------------------------------------------
// counters: per hook x path, copies and bytes, striped over threads
// ---------------------------------------------------------------------------

const STRIPES: usize = 64;

/// 3 hooks x 3 paths x (copies, bytes).
const FIELDS: usize = 3 * 3 * 2;

#[repr(align(128))]
struct Stripe([AtomicU64; FIELDS]);

static COUNTS: [Stripe; STRIPES] = [const { Stripe([const { AtomicU64::new(0) }; FIELDS]) }; STRIPES];

static NEXT_STRIPE: AtomicUsize = AtomicUsize::new(0);

thread_local! {
	static STRIPE: usize = NEXT_STRIPE.fetch_add(1, Ordering::Relaxed) % STRIPES;
}

#[inline]
fn field(hook: Hook, path: Path) -> usize {
	(hook as usize * 3 + path as usize) * 2
}

fn count(hook: Hook, path: Path, bytes: usize) {
	let stripe = &COUNTS[STRIPE.try_with(|s| *s).unwrap_or(0)].0;
	let i = field(hook, path);

	stripe[i].fetch_add(1, Ordering::Relaxed);
	stripe[i + 1].fetch_add(bytes as u64, Ordering::Relaxed);

	#[cfg(test)]
	test_override::count(hook, path);
}

/// Process-wide (copies, bytes) for `hook` taking `path`.
pub(crate) fn totals(hook: Hook, path: Path) -> (u64, u64) {
	let i = field(hook, path);

	COUNTS.iter().fold((0, 0), |(copies, bytes), s| {
		(copies + s.0[i].load(Ordering::Relaxed), bytes + s.0[i + 1].load(Ordering::Relaxed))
	})
}

/// `NTCOPY demote=.. set=.. min=.. avx2=.. demote_nt=.. demote_nt_bytes=.. demote_small=.. demote_small_bytes=..
/// demote_noavx2=.. demote_noavx2_bytes=.. set_nt=.. set_nt_bytes=.. set_small=.. set_small_bytes=.. set_noavx2=..
/// set_noavx2_bytes=..` (process-wide).
pub(crate) fn line() -> String {
	let k = knobs();
	let mut out = format!("NTCOPY demote={} set={} min={} avx2={}", k.demote as u8, k.set as u8, k.min, k.avx2 as u8);

	for (hook, h) in [(Hook::Demote, "demote"), (Hook::Set, "set"), (Hook::Promote, "promote")] {
		for (path, p) in [(Path::Nt, "nt"), (Path::Small, "small"), (Path::NoAvx2, "noavx2")] {
			let (copies, bytes) = totals(hook, path);

			out.push_str(&format!(" {h}_{p}={copies} {h}_{p}_bytes={bytes}"));
		}
	}

	// lcn: the promotion hook's switch and floor, LAST: the line's head stays `NTCOPY demote=.. set=.. min=.. avx2=..`.
	let pk = promote_knobs();

	out.push_str(&format!(" promote={} promote_min={}", pk.on as u8, pk.min));

	out
}

/// The `NTCOPY` line, to stderr (the policy worker's shutdown).
pub(crate) fn dump() {
	eprintln!("{}", line());
}

// ---------------------------------------------------------------------------
// the copies
// ---------------------------------------------------------------------------

/// Copies `len` bytes of a value from `src` to `dst`: through the streaming path when `hook` names a hook whose
/// switch is on, with ordinary stores otherwise (then exactly `copy_nonoverlapping`). `value_len` is the whole
/// value's length, the one `PAPER_NT_MIN` is compared with: `len` itself, unless the value is written in pieces
/// (`PendingSet::write`).
///
/// # Safety
///
/// As `std::ptr::copy_nonoverlapping(src, dst, len)`.
#[inline]
pub(crate) unsafe fn copy_value(hook: Option<Hook>, src: *const u8, dst: *mut u8, len: usize, value_len: usize) {
	if let Some(hook) = hook {
		let k = knobs();

		if k.on(hook) {
			// SAFETY: forwarded.
			unsafe { copy_switched(hook, k, src, dst, len, value_len) };
			return;
		}
	}

	// SAFETY: forwarded.
	unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
}

/// A copy whose hook is switched on: streamed when the value is large enough and the CPU has AVX2, ordinary stores
/// otherwise; counted by the path it took.
///
/// # Safety
///
/// As `std::ptr::copy_nonoverlapping(src, dst, len)`.
#[inline(never)]
unsafe fn copy_switched(hook: Hook, k: Knobs, src: *const u8, dst: *mut u8, len: usize, value_len: usize) {
	// lcn: a promotion's own floor.
	let min = if hook == Hook::Promote { promote_knobs().min } else { k.min };
	let path = 'copy: {
		#[cfg(target_arch = "x86_64")]
		if value_len >= min && k.avx2 {
			// SAFETY: forwarded; `k.avx2` says this CPU has AVX2.
			break 'copy match unsafe { copy_nt(src, dst, len) } {
				true => Path::Nt,
				false => Path::Small,
			};
		}

		// SAFETY: forwarded.
		unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };

		match value_len < min {
			true => Path::Small,
			false => Path::NoAvx2,
		}
	};

	count(hook, path, len);
}

/// The streaming copy: ordinary stores for the partial head and tail lines of the destination, two 32-byte streaming
/// stores for every whole 64-byte line in between, then an `sfence`. Returns whether it streamed: a copy with fewer
/// than two whole destination lines takes ordinary stores only, and needs no fence.
///
/// # Safety
///
/// As `std::ptr::copy_nonoverlapping(src, dst, len)`, and the CPU has AVX2.
#[cfg(target_arch = "x86_64")]
pub(crate) unsafe fn copy_nt(src: *const u8, dst: *mut u8, len: usize) -> bool {
	const LINE: usize = 64;

	// The bytes before the destination's first line boundary.
	let head = dst.addr().wrapping_neg() & (LINE - 1);

	if len < head + 2 * LINE {
		// SAFETY: forwarded.
		unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
		return false;
	}

	let lines = (len - head) / LINE;
	let body = lines * LINE;
	let tail = len - head - body;

	// SAFETY: the three ranges partition [0, len) of both buffers, which do not overlap; `dst + head` is on a line
	// boundary, and the caller vouches for AVX2.
	unsafe {
		std::ptr::copy_nonoverlapping(src, dst, head);
		stream_lines_avx2(src.add(head), dst.add(head), lines);
		std::ptr::copy_nonoverlapping(src.add(head + body), dst.add(head + body), tail);

		// After the last streaming store, before ANY later store: every byte of the copy is globally visible before
		// the item's header is written (a set's `assume_init`), before its stamp, and before the map insert or the
		// migration's swap that publishes it.
		std::arch::x86_64::_mm_sfence();
	}

	true
}

/// `lines` whole 64-byte lines from `src` to `dst`, with streaming stores.
///
/// # Safety
///
/// `dst` 64-byte aligned; `lines * 64` bytes readable at `src` and writable at `dst`, not overlapping; the CPU has
/// AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn stream_lines_avx2(src: *const u8, dst: *mut u8, lines: usize) {
	use std::arch::x86_64::{__m256i, _mm256_loadu_si256, _mm256_stream_si256};

	debug_assert_eq!(dst.addr() % 64, 0);

	for i in 0..lines {
		let off = i * 64;

		// SAFETY: by the contract, both 32-byte halves of line `i` are in range of both buffers, and `dst + off` is
		// 64-aligned, so 32-aligned, as `_mm256_stream_si256` requires.
		unsafe {
			let a = _mm256_loadu_si256(src.add(off).cast::<__m256i>());
			let b = _mm256_loadu_si256(src.add(off + 32).cast::<__m256i>());

			_mm256_stream_si256(dst.add(off).cast::<__m256i>(), a);
			_mm256_stream_si256(dst.add(off + 32).cast::<__m256i>(), b);
		}
	}
}

#[cfg(test)]
pub(crate) mod test_override {
	use std::cell::Cell;

	use super::{Hook, Knobs, Path, PromoteKnobs};

	thread_local! {
		static FORCED: Cell<Option<Knobs>> = const { Cell::new(None) };

		/// lcn: the promotion hook's knobs, forced on THIS thread.
		static FORCED_PROMOTE: Cell<Option<PromoteKnobs>> = const { Cell::new(None) };

		/// This thread's switched-on copies per (hook, path): exact while tests run in parallel.
		static MINE: [Cell<u64>; 9] = const {
			[Cell::new(0), Cell::new(0), Cell::new(0), Cell::new(0), Cell::new(0), Cell::new(0), Cell::new(0), Cell::new(0), Cell::new(0)]
		};
	}

	pub(crate) fn get() -> Option<Knobs> {
		FORCED.with(Cell::get)
	}

	/// Forces the knobs on THIS thread until the guard drops.
	pub(crate) fn force(k: Knobs) -> Guard {
		FORCED.with(|f| f.set(Some(k)));
		Guard
	}

	pub(crate) struct Guard;

	pub(crate) fn promote() -> Option<PromoteKnobs> {
		FORCED_PROMOTE.with(Cell::get)
	}

	/// lcn: forces the promotion hook's knobs on THIS thread until the guard drops.
	pub(crate) fn force_promote(p: PromoteKnobs) -> PromoteGuard {
		FORCED_PROMOTE.with(|f| f.set(Some(p)));
		PromoteGuard
	}

	pub(crate) struct PromoteGuard;

	impl Drop for PromoteGuard {
		fn drop(&mut self) {
			FORCED_PROMOTE.with(|f| f.set(None));
		}
	}

	impl Drop for Guard {
		fn drop(&mut self) {
			FORCED.with(|f| f.set(None));
		}
	}

	pub(super) fn count(hook: Hook, path: Path) {
		MINE.with(|m| {
			let c = &m[hook as usize * 3 + path as usize];

			c.set(c.get() + 1);
		});
	}

	/// This thread's switched-on copies so far that `hook` made by `path`.
	pub(crate) fn mine(hook: Hook, path: Path) -> u64 {
		MINE.with(|m| m[hook as usize * 3 + path as usize].get())
	}

	/// This thread's switched-on copies so far, per hook (`[demote, set]`), whatever the path.
	pub(crate) fn mine_by_hook() -> [u64; 2] {
		[Hook::Demote, Hook::Set].map(|h| [Path::Nt, Path::Small, Path::NoAvx2].map(|p| mine(h, p)).iter().sum::<u64>())
	}
}

#[cfg(test)]
mod tests {
	use super::test_override::{force, mine, mine_by_hook};
	use super::*;

	fn pattern(n: usize, seed: u64) -> Vec<u8> {
		let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;

		(0..n)
			.map(|_| {
				x ^= x << 13;
				x ^= x >> 7;
				x ^= x << 17;
				x as u8
			})
			.collect()
	}

	/// The path a switched-on copy of a large value takes on this machine.
	fn streamed() -> Path {
		match avx2_available() {
			true => Path::Nt,
			false => Path::NoAvx2,
		}
	}

	const CANARY: u8 = 0xA5;

	/// Copies `len` bytes from `src[src_off..]` through `copy_nt` to a destination `dst_off` bytes past a 64-byte
	/// boundary in `dst`, with 64 canary bytes either side, and checks the copy, both canaries, and that it streamed
	/// exactly when the destination has two whole lines in it.
	#[cfg(target_arch = "x86_64")]
	fn check(src: &[u8], dst: &mut [u8], len: usize, src_off: usize, dst_off: usize) {
		let base = (64 - dst.as_ptr().addr() % 64) % 64 + 64;
		let start = base + dst_off;
		let (lo, hi) = (base - 64, start + len + 64);
		let from = &src[src_off..src_off + len];

		dst[lo..hi].fill(CANARY);

		// SAFETY: `from` and `dst[start..start + len]` are in bounds and distinct; the caller checked AVX2.
		let streamed = unsafe { copy_nt(from.as_ptr(), dst.as_mut_ptr().add(start), len) };

		assert!(&dst[start..start + len] == from, "bytes differ: len {len} src_off {src_off} dst_off {dst_off}");
		assert!(dst[lo..start].iter().all(|&b| b == CANARY), "head canary: len {len} src_off {src_off} dst_off {dst_off}");
		assert!(dst[start + len..hi].iter().all(|&b| b == CANARY), "tail canary: len {len} src_off {src_off} dst_off {dst_off}");

		let head = (64 - dst_off) % 64;

		assert_eq!(streamed, len >= head + 128, "streamed? len {len} dst_off {dst_off}");
	}

	/// The streaming copy itself: every length 0..=4100 at every destination offset within a line (the source offset
	/// varying with both), and every source offset for lengths either side of each boundary -- the bytes match,
	/// nothing either side of the destination is touched, and it streams exactly when there are two whole lines.
	#[cfg(target_arch = "x86_64")]
	/// lcn: a promotion's copy takes the Promote hook only with its switch on, streams from its own floor, and copies
	/// every byte (and no other) whichever path it takes.
	#[test]
	fn ntc_promote_streams_only_with_its_switch() {
		use super::test_override::force_promote;

		let _k = force(Knobs { demote: true, set: false, min: 1024, avx2: avx2_available() });

		{
			let _p = force_promote(PromoteKnobs { on: false, min: 64 });

			assert_eq!(Hook::migration_to(Tier::Fast), None, "switch off: a promotion has no hook");
			assert_eq!(Hook::migration_to(Tier::Slow), Some(Hook::Demote));
		}

		let _p = force_promote(PromoteKnobs { on: true, min: 4096 });

		assert_eq!(Hook::migration_to(Tier::Fast), Some(Hook::Promote));
		assert_eq!(Hook::migration_to(Tier::Slow), Some(Hook::Demote), "demotions keep their own hook");

		for (len, off) in [(100usize, 0usize), (4095, 3), (4096, 0), (4096, 7), (20_000, 13), (65_536, 1)] {
			let src = pattern(len, len as u64);
			let mut dst = vec![0u8; len + 192];
			let (nt, small, noavx2) = (mine(Hook::Promote, Path::Nt), mine(Hook::Promote, Path::Small), mine(Hook::Promote, Path::NoAvx2));

			// SAFETY: `len` bytes readable at `src`, writable at `dst + off` (`off + len <= dst.len()`); no overlap.
			unsafe { copy_value(Some(Hook::Promote), src.as_ptr(), dst.as_mut_ptr().add(off), len, len) };

			assert_eq!(&dst[off..off + len], &src[..], "len {len} off {off}: every byte copied");
			assert!(dst[..off].iter().chain(&dst[off + len..]).all(|&b| b == 0), "len {len} off {off}: nothing else touched");

			let got = (mine(Hook::Promote, Path::Nt) - nt, mine(Hook::Promote, Path::Small) - small, mine(Hook::Promote, Path::NoAvx2) - noavx2);

			match (len < 4096, avx2_available()) {
				(true, _) => assert_eq!(got, (0, 1, 0), "len {len}: under the promotion floor"),
				(false, true) => assert_eq!(got, (1, 0, 0), "len {len}: streamed"),
				(false, false) => assert_eq!(got, (0, 0, 1), "len {len}: no AVX2"),
			}
		}

		assert!(line().ends_with(" promote=1 promote_min=4096"), "{}", line());
	}

	#[test]
	fn ntc_stream_copy_every_length_and_alignment() {
		if !avx2_available() {
			eprintln!("no AVX2: the streaming copy is never taken here; skipped");
			return;
		}

		let src = pattern(4100 + 128, 1);
		let mut dst = vec![CANARY; 4100 + 512];

		for len in 0..=4100usize {
			for dst_off in 0..64 {
				check(&src, &mut dst, len, (len * 7 + dst_off * 13) % 64, dst_off);
			}
		}

		for len in [0, 1, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 4095, 4096, 4097] {
			for src_off in 0..64 {
				for dst_off in [0, 1, 7, 8, 16, 31, 32, 33, 56, 63] {
					check(&src, &mut dst, len, src_off, dst_off);
				}
			}
		}
	}

	/// Large values, as the slow tier's are, at a spread of alignments.
	#[cfg(target_arch = "x86_64")]
	#[test]
	fn ntc_stream_copy_large_values() {
		if !avx2_available() {
			eprintln!("no AVX2: the streaming copy is never taken here; skipped");
			return;
		}

		for len in [8 * 1024 + 5, 11 * 1024 + 3, 16 * 1024, 65_536 + 3, 70_000, 1 << 20, (1 << 20) + 63, 4 << 20] {
			let src = pattern(len + 64, len as u64);
			let mut dst = vec![CANARY; len + 512];

			for (src_off, dst_off) in [(0, 0), (3, 0), (0, 1), (5, 8), (17, 24), (32, 40), (63, 63), (8, 56)] {
				check(&src, &mut dst, len, src_off, dst_off);
			}
		}
	}

	/// `copy_value`: no hook (a fast-tier copy) and a hook whose switch is off copy plainly and count nothing; a
	/// switched-on hook streams a value of at least `min` bytes and falls back (counted `small`) under it, or for a
	/// piece with fewer than two whole lines, or (`noavx2`) without AVX2; the bytes match on every path; and the
	/// `NTCOPY` line reports the knobs and both hooks.
	#[test]
	fn ntc_copy_value_switches_threshold_and_counts() {
		let avx2 = avx2_available();
		let src = pattern(8192, 9);
		let mut dst = vec![0u8; 8192];

		let mut run = |hook: Option<Hook>, len: usize, value_len: usize| {
			dst.fill(0);

			// SAFETY: both buffers hold 8192 bytes, and are distinct.
			unsafe { copy_value(hook, src.as_ptr(), dst.as_mut_ptr(), len, value_len) };

			assert!(dst[..len] == src[..len], "bytes differ: {hook:?} len {len} value_len {value_len}");
			assert!(dst[len..].iter().all(|&b| b == 0), "wrote past the end: {hook:?} len {len}");
		};

		// Both off: nothing counted.
		{
			let _g = force(Knobs { demote: false, set: false, min: 1024, avx2 });
			let before = mine_by_hook();

			run(Some(Hook::Demote), 4096, 4096);
			run(Some(Hook::Set), 4096, 4096);
			run(None, 4096, 4096);

			assert_eq!(mine_by_hook(), before, "a switched-off hook is not counted");
		}

		// DEMOTE on, SET off.
		{
			let _g = force(Knobs { demote: true, set: false, min: 1024, avx2 });

			let n0 = mine(Hook::Demote, streamed());
			run(Some(Hook::Demote), 4096, 4096);
			assert_eq!(mine(Hook::Demote, streamed()), n0 + 1, "a 4096-byte demotion takes {:?}", streamed());

			let s0 = mine(Hook::Demote, Path::Small);
			run(Some(Hook::Demote), 1023, 1023);
			assert_eq!(mine(Hook::Demote, Path::Small), s0 + 1, "a value under min is small");

			if avx2 {
				let s0 = mine(Hook::Demote, Path::Small);
				run(Some(Hook::Demote), 100, 4096);
				assert_eq!(mine(Hook::Demote, Path::Small), s0 + 1, "a piece with under two whole lines is small");
			}

			let before = mine_by_hook();
			run(Some(Hook::Set), 4096, 4096);
			run(None, 4096, 4096);
			assert_eq!(mine_by_hook(), before, "SET is off, and no hook is no hook");
		}

		// SET on, DEMOTE off, min 0: everything with two whole lines streams.
		{
			let _g = force(Knobs { demote: false, set: true, min: 0, avx2 });

			let n0 = mine(Hook::Set, streamed());
			run(Some(Hook::Set), 300, 300);
			run(Some(Hook::Set), 8192, 8192);
			assert_eq!(mine(Hook::Set, streamed()), n0 + 2);

			let before = mine_by_hook();
			run(Some(Hook::Demote), 4096, 4096);
			assert_eq!(mine_by_hook(), before, "DEMOTE is off");
		}

		// No AVX2 (forced): ordinary stores, counted `noavx2`.
		{
			let _g = force(Knobs { demote: true, set: true, min: 1024, avx2: false });

			let n0 = (mine(Hook::Demote, Path::NoAvx2), mine(Hook::Set, Path::NoAvx2));
			run(Some(Hook::Demote), 5000, 5000);
			run(Some(Hook::Set), 5000, 5000);
			assert_eq!((mine(Hook::Demote, Path::NoAvx2), mine(Hook::Set, Path::NoAvx2)), (n0.0 + 1, n0.1 + 1));
		}

		// The process-wide totals include this thread's copies.
		let (copies, bytes) = totals(Hook::Demote, streamed());
		assert!(copies >= 1 && bytes >= 4096, "totals: {copies} copies, {bytes} bytes");

		let _g = force(Knobs { demote: true, set: false, min: 777, avx2: false });
		let l = line();

		assert!(l.starts_with("NTCOPY demote=1 set=0 min=777 avx2=0 demote_nt="), "{l}");

		for field in ["demote_small=", "demote_noavx2_bytes=", "set_nt=", "set_nt_bytes=", "set_small_bytes=", "set_noavx2="] {
			assert!(l.contains(&format!(" {field}")), "{field} missing: {l}");
		}
	}

	/// The hooks in the value layer, both switches on and min 0: a value built on the slow tier (`new_in`,
	/// `new_in_bytes`) takes the SET hook, a demotion (`migrated_to(Slow)`) the DEMOTE hook, each streaming whenever
	/// the value has two whole lines; fast builds and promotions take neither; and every one reads back exactly,
	/// with its key, for a key held as a `K` (`u64`) and one held as bytes (`String`).
	#[cfg(feature = "thin_header")]
	#[test]
	fn ntc_slow_builds_and_demotions_stream_and_read_back() {
		use crate::value::TieredValue;

		let _lock = crate::global_counter_lock();
		let _g = force(Knobs { demote: true, set: true, min: 0, avx2: avx2_available() });

		for len in [0usize, 1, 63, 64, 127, 128, 129, 191, 192, 200, 1000, 1023, 1024, 1025, 4097, 11 * 1024 + 5, 70_000] {
			let bytes = pattern(len, len as u64 + 1);
			let streams = len >= 63 + 128;

			// A key held as a `K`.
			let before = mine_by_hook();
			let fast = TieredValue::new_in(7u64, &bytes, Tier::Fast, None);
			assert_eq!(mine_by_hook(), before, "a fast build takes no hook, len {len}");

			let n0 = mine(Hook::Set, streamed());
			let slow = TieredValue::new_in(7u64, &bytes, Tier::Slow, None);
			assert_eq!(slow.tier(), Tier::Slow);
			assert!(slow.bytes() == &bytes[..], "slow build, len {len}");
			assert_eq!(*slow.key(), 7);
			assert_eq!(mine_by_hook()[1], before[1] + 1, "a slow build takes the SET hook, len {len}");
			if streams {
				assert_eq!(mine(Hook::Set, streamed()), n0 + 1, "a slow build of {len} bytes streams");
			}

			let n0 = mine(Hook::Demote, streamed());
			let demoted = fast.migrated_to(Tier::Slow);
			assert_eq!(demoted.tier(), Tier::Slow);
			assert!(demoted.bytes() == &bytes[..], "demoted, len {len}");
			assert_eq!(*demoted.key(), 7);
			assert_eq!(mine_by_hook()[0], before[0] + 1, "a demotion takes the DEMOTE hook, len {len}");
			if streams {
				assert_eq!(mine(Hook::Demote, streamed()), n0 + 1, "a demotion of {len} bytes streams");
			}

			let before = mine_by_hook();
			let back = demoted.migrated_to(Tier::Fast);
			assert_eq!(back.tier(), Tier::Fast);
			assert!(back.bytes() == &bytes[..], "promoted back, len {len}");
			assert_eq!(mine_by_hook(), before, "a promotion takes no hook, len {len}");

			// A key held as bytes, owned and borrowed.
			let key = format!("ntc-key-{len}-{}", "k".repeat(len % 23));
			let before = mine_by_hook();

			let slow = TieredValue::<String>::new_in(key.clone(), &bytes, Tier::Slow, None);
			assert!(slow.bytes() == &bytes[..], "slow String-key build, len {len}");
			assert_eq!(slow.key_owned(), key);

			let borrowed = TieredValue::<String>::new_in_bytes(key.as_bytes(), &bytes, Tier::Slow, None);
			assert!(borrowed.bytes() == &bytes[..], "slow borrowed-key build, len {len}");
			assert_eq!(borrowed.key_owned(), key);
			assert_eq!(mine_by_hook()[1], before[1] + 2, "both slow builds take the SET hook, len {len}");

			let fast = TieredValue::<String>::new_in(key.clone(), &bytes, Tier::Fast, None);
			let demoted = fast.migrated_to(Tier::Slow);
			assert!(demoted.bytes() == &bytes[..], "demoted String-key, len {len}");
			assert_eq!(demoted.key_owned(), key);
			assert_eq!(mine_by_hook()[0], before[0] + 1, "the demotion takes the DEMOTE hook, len {len}");
		}
	}

	/// End to end: a value too large for the (empty) fast tier is built on the slow tier (structural placement), by
	/// `set` and by a permit written in two pieces; with `PAPER_NT_SET` forced on, each write streams on this thread,
	/// and a get reads every byte back.
	#[cfg(all(feature = "thin_header", feature = "lru_compact_hybrid_cache"))]
	#[test]
	fn ntc_slow_set_through_the_cache_streams_and_reads_back() {
		use std::time::{Duration, Instant};

		use crate::{CacheTierSize, PaperCache, PaperPolicy, TieredBuffer};

		let _serialised = crate::worker::migration_test_lock::lock();

		let cache = PaperCache::<u64, TieredBuffer>::new(256 << 20, CacheTierSize::Bytes(64 << 20), PaperPolicy::LruCompactHybrid)
			.expect("a tiered cache");

		let len = (72 << 20) + 37;
		let bytes = pattern(len, 77);
		let _g = force(Knobs { demote: false, set: true, min: 1024, avx2: avx2_available() });

		let n0 = mine(Hook::Set, streamed());
		cache.set(1, &bytes, None).expect("a set");
		assert_eq!(mine(Hook::Set, streamed()), n0 + 1, "set() of a value larger than the fast tier streams");
		assert!(cache.get(&1).expect("a get") == bytes, "set(): the bytes read back differ");

		let permit = cache.reserve_set(2, len, None, Instant::now() + Duration::from_secs(30)).expect("a permit");
		assert_eq!(permit.tier(), Tier::Slow, "a value larger than the fast tier is built slow");

		let mut pending = permit.fill();
		let cut = 3 * 4096 + 5;

		pending.write(&bytes[..cut]);
		pending.write(&bytes[cut..]);
		pending.commit().expect("a commit");

		assert_eq!(mine(Hook::Set, streamed()), n0 + 3, "each piece of the permit's write streams");
		assert!(cache.get(&2).expect("a get") == bytes, "permit: the bytes read back differ");
	}
}
