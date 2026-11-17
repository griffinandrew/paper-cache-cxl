/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! The bucket layout of the split map (`SPLIT_BUCKETS=1`): ONE table per
//! shard across both tiers, instead of a DRAM table and a CXL table.
//!
//! # Shape
//!
//! A power-of-two array of buckets, indexed by the hash's low bits (as
//! hashbrown indexes). Each bucket is
//!
//!   * a HEAD, one 64-byte DRAM line: a one-byte tag for EVERY entry of the
//!     bucket (the hash's bits 32-39, 0 = empty), a bitmask of the tail
//!     positions that hold fast objects, an F14-style overflow count, and
//!     [`HEAD_SLOTS`] slots;
//!   * a TAIL of [`TAIL_SLOTS`] slots, in the slow pool (CXL), contiguous per
//!     bucket.
//!
//! A slot is the full 64-bit hash and the 8-byte item handle (16 bytes, so a
//! slot never straddles a line). The full hash, not a partial one: the policy
//! worker and the move threads look entries up by `HashedKey` alone, and a
//! 32-bit partial (plus the bucket bits) left 1-4 indistinguishable key pairs
//! among 8M real keys of cluster19 and Meta 202401 (`bk_sim`), each of which
//! would conflate two keys. A resize re-places entries from their stored hash
//! and the handle's tier bit, reading no item.
//!
//! The position IS the location: positions `0..HEAD_SLOTS` are in the head,
//! the rest in the tail. Fast objects' slots go in the head, slow objects' in
//! the tail; a full part spills into the other part of the same bucket (a fast
//! object in a tail costs its hits one CXL line; a slow object in a head is
//! free), and a full bucket spills to the next one (linear, counted).
//!
//! # Lookup
//!
//! Read the home head; a tag on a head slot -> compare the hash in the same
//! line; a tag on a tail slot -> read exactly that slot (one CXL line); no
//! match and an overflow count of 0 -> a miss with NO CXL access. Otherwise
//! the next bucket. Folly F14's overflow count (incremented on every bucket an
//! insert passes because it is full, decremented along the same path at the
//! removal) is exact, so a miss stops at the first bucket whose count is 0.
//!
//! # Invariants
//!
//!   * every entry sits in the first bucket from its home with room when it
//!     was placed, and every bucket between holds a count for it;
//!   * a fast object's slot is in a tail only while its bucket's head holds
//!     three fast objects (the bitmask names those tail positions): a head slot
//!     that frees, or a head slot taken by a slow object, is given to a fast
//!     tail entry at once;
//!   * a migration moves the slot between the head and the tail of the SAME
//!     bucket (never another bucket), so it changes no count.
//!
//! # Sizing
//!
//! The table doubles when its fast objects pass [`HEAD_LOAD`] of the head
//! slots or its slow objects [`TAIL_LOAD`] of the tail slots (or an insert
//! finds no room in [`MAX_PROBE`] buckets), and shrinks when both fall below
//! 3/8 of those, as the split map's tables do. Geometry from `bk_sim` (real key
//! hashes, churned): 3+8 slots at those loads keep misses at ~1.0-1.15 head
//! reads and ~0.02 CXL lines, and 1-4% of fast objects' slots in tails.
//!
//! # Two choices (`SPLIT_BUCKETS=2`)
//!
//! [`BucketTable::with_two_choice`]: every key has TWO candidate buckets (its
//! home, and [`alt`] from other hash bits). An insert, or a migration that
//! needs a head or a tail slot its bucket lacks, takes the candidate with more
//! room in the part it needs; a lookup prefetches the second head, then reads
//! both (two DRAM lines, overlapped: one round). No overflow counts, no walks:
//! an insert that finds both candidates full grows the table. `bk_sim`: fast
//! objects with a tail slot drop from 3-6% (walking) to 0.1-0.6%, promotions
//! that cannot get a head slot from 4-7% to 0.1-0.7%, and nothing overflows
//! up to 1.1x the growth loads.
//!
//! # Chunked tails (`SPLIT_BUCKET_CHUNKS=1`, with two choices)
//!
//! [`BucketTable::with_chunks`]: the tails are not one array of 8-slot tails
//! but 4-slot CXL CHUNKS (64 bytes, one line) from a per-table pool, a chunk
//! taken when a bucket first needs that half of its tail and given back when it
//! empties. The head keeps two 16-bit chunk ids where a walking table keeps its
//! overflow count (a two-choice table has none), so a tail hit is still one CXL
//! line, found from the head alone. A one-array tail is mostly empty (cluster19:
//! 596 MiB of tails for about 165 MiB of slow slots); chunks are sized to need.
//! Slow entries prefer a slot in a chunk the bucket already has, and between
//! the two candidates the one with such a slot, so chunks fill before new ones
//! are taken. The pool grows by 64 KiB segments (1,024 chunks) and never moves
//! a chunk; a resize builds a new pool and frees the old one once every entry
//! has a place.
//!
//! # DRAM-only tables (`SPLIT_BUCKETS_DRAM_PCT`)
//!
//! [`BucketTable::set_dram_only`]: the same heads and no tails at all, every
//! entry in a head whatever its tier (always walking, up to
//! [`MAX_PROBE_DRAM`] buckets), grown at [`DRAM_LOAD`] of the head slots: an
//! untiered index, one line per lookup (two for an entry spilled past its
//! home), 34-68 bytes an entry between growths.
//! A table switches layout at run time by a rebuild (a resize into the other
//! layout, under the shard's write lock), so a map can hold some shards
//! DRAM-only and the rest tiered: the dial from untiered to fully tiered.
//!
//! Prior art: MemC3 (4-slot tagged buckets), Folly F14 (7-bit tags, overflow
//! counts), Valkey 8 (64-byte buckets with hash bytes beside the pointers),
//! Dash (fingerprints to spare slow memory, stash buckets), CCEH and Level
//! hashing (bucket-granular persistent-memory tables), HMEH (DRAM directory
//! over persistent-memory buckets). Here the DRAM part is the head of every
//! bucket, and which slots it holds follows the objects' tiers.

use core::{marker::PhantomData, mem::MaybeUninit, ptr::NonNull};

use allocator_api2::alloc::{Allocator, Layout};

/// Slots in a bucket's DRAM head.
pub const HEAD_SLOTS: usize = 3;
/// Slots in a bucket's CXL tail.
pub const TAIL_SLOTS: usize = 8;
/// Entries a bucket holds.
pub const SLOTS: usize = HEAD_SLOTS + TAIL_SLOTS;
const TAG_BYTES: usize = 11;

const _: () = assert!(SLOTS <= TAG_BYTES && TAIL_SLOTS <= 8 && TAIL_SLOTS == 2 * CHUNK_SLOTS);

/// Slots in one CXL chunk of a chunked tail: one 64-byte line.
pub const CHUNK_SLOTS: usize = 4;
/// Chunks per pool segment (64 KiB), and segments per pool: chunk ids are
/// 16-bit, 0 meaning none, so a table holds at most 65,535 chunks.
const SEG_CHUNKS: usize = 1024;
const MAX_SEGS: usize = 64;

/// How a chunked two-choice table weighs a slow entry's two candidate
/// buckets (`SPLIT_BUCKET_CHUNK_PACK`). "Held room" is a free tail slot in a
/// chunk the bucket already holds (no new chunk taken).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChunkPack {
	/// Held room wins over any number of free tail slots (674213f): packs
	/// buckets full, so both candidates are full more often and the table
	/// doubles.
	Held,
	/// More free tail slots win; held room only breaks ties.
	#[default]
	Room,
	/// Held room wins while it leaves the bucket at least two free tail
	/// slots; otherwise more free tail slots win.
	Room2,
}

/// The growth diagnostics' clock: set by the first table (the map's shards
/// are made together, with the cache).
static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

fn since_start_ms() -> u64 {
	START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// Fast objects per head slot, at most, before the table doubles.
pub const HEAD_LOAD: (usize, usize) = (1, 2);
/// Slow objects per tail slot, at most, before the table doubles.
pub const TAIL_LOAD: (usize, usize) = (5, 8);
/// Entries per head slot, at most, in a DRAM-only table before it doubles.
pub const DRAM_LOAD: (usize, usize) = (5, 8);
/// Buckets an insert walks in a DRAM-only table (which always walks: two
/// choices of three-slot heads fill both too often at its load).
pub const MAX_PROBE_DRAM: usize = 8;
/// Buckets an insert walks (its home and three more) before the table
/// doubles instead: runs of full buckets cannot build up, so a lookup's walk
/// stays short too (a resize re-places entries however far it must).
pub const MAX_PROBE: usize = 4;
/// A table this small is never shrunk.
const FLOOR_BUCKETS: usize = 8;

const HEAD_MASK: u32 = (1 << HEAD_SLOTS) - 1;
const ALL_MASK: u32 = (1 << SLOTS) - 1;
const TAIL_MASK: u32 = ALL_MASK & !HEAD_MASK;

/// What the table needs of an item: its tier, from the handle alone.
pub trait Placed {
	fn is_fast(&self) -> bool;
}

#[repr(C)]
pub struct Slot<T> {
	hash: u64,
	item: MaybeUninit<T>,
}

#[repr(C, align(64))]
pub struct Head<T> {
	tags: [u8; TAG_BYTES],
	/// Bit `i`: tail position `HEAD_SLOTS + i` holds a fast object.
	fast_tail: u8,
	/// A walking table's `aux[0]`: entries whose home is this bucket or
	/// before it and that sit past it (the overflow count). A chunked table's
	/// `aux[i]`: the id of the chunk holding tail positions `HEAD_SLOTS + 4i`
	/// to `HEAD_SLOTS + 4i + 3` (0: none).
	aux: [u16; 2],
	slots: [Slot<T>; HEAD_SLOTS],
}

/// One chunk of a chunked tail: four slots, one CXL line.
#[repr(C, align(64))]
pub struct Chunk<T> {
	slots: [Slot<T>; CHUNK_SLOTS],
}

/// A chunked table's tail chunks: segments of the slow pool, ids handed out
/// in order and recycled from a free list (DRAM, two bytes per freed chunk;
/// not counted). A chunk never moves while it is held.
struct Pool<T> {
	segs: [Option<NonNull<Chunk<T>>>; MAX_SEGS],
	/// The next id never handed out (ids start at 1).
	next: u32,
	free: Vec<u16>,
	/// Chunks held.
	live: u32,
}

impl<T> Pool<T> {
	const fn new() -> Self {
		Pool { segs: [None; MAX_SEGS], next: 1, free: Vec::new(), live: 0 }
	}

	fn seg_layout() -> Layout {
		Layout::array::<Chunk<T>>(SEG_CHUNKS).expect("segment layout")
	}

	/// The chunk with a held id.
	#[inline]
	fn chunk(&self, id: u16) -> *mut Chunk<T> {
		let id = id as usize;
		debug_assert!(id != 0 && self.segs[id / SEG_CHUNKS].is_some());
		// SAFETY: a held id's segment is allocated and the offset in it.
		unsafe { self.segs[id / SEG_CHUNKS].unwrap_unchecked().as_ptr().add(id % SEG_CHUNKS) }
	}

	fn alloc<A: Allocator>(&mut self, at: &A) -> u16 {
		self.live += 1;

		if let Some(id) = self.free.pop() {
			return id;
		}

		let id = self.next as usize;
		assert!(id < SEG_CHUNKS * MAX_SEGS, "chunk pool full: one table holds 65,535 tail chunks");

		if self.segs[id / SEG_CHUNKS].is_none() {
			let layout = Self::seg_layout();
			let block = at.allocate(layout).unwrap_or_else(|_| std::alloc::handle_alloc_error(layout));
			self.segs[id / SEG_CHUNKS] = Some(block.cast());
		}

		self.next += 1;
		id as u16
	}

	fn release(&mut self, id: u16) {
		self.live -= 1;
		self.free.push(id);
	}

	fn segments(&self) -> usize {
		self.segs.iter().filter(|seg| seg.is_some()).count()
	}

	/// Forgets every chunk, keeping the segments (a clear).
	fn reset(&mut self) {
		self.next = 1;
		self.free.clear();
		self.live = 0;
	}

	/// Frees every segment; nothing in them is dropped.
	///
	/// # Safety
	/// `at` is the allocator the segments came from.
	unsafe fn free_all<A: Allocator>(&mut self, at: &A) {
		for seg in self.segs.iter_mut() {
			if let Some(block) = seg.take() {
				// SAFETY: allocated by `alloc` with this layout from `at`.
				unsafe { at.deallocate(block.cast(), Self::seg_layout()) };
			}
		}

		self.reset();
	}
}

#[repr(C)]
pub struct Tail<T> {
	slots: [Slot<T>; TAIL_SLOTS],
}

/// Where an entry is: its bucket and its position (`< HEAD_SLOTS`: the head).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loc {
	pub bucket: usize,
	pub pos: usize,
}

impl Loc {
	#[inline]
	pub fn in_head(self) -> bool {
		self.pos < HEAD_SLOTS
	}
}

/// What one read-path lookup touched beyond its home head.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Probe {
	/// Tail slots read (CXL lines).
	pub tail_reads: u32,
	/// Of those, tag matches whose hash was another key's.
	pub tail_false: u32,
	/// Heads read after the home one.
	pub extra_heads: u32,
}

/// The tag of `hash`: its bits 32-39, never 0 (empty). Clear of the bucket
/// bits (low) and the shard bits (49-56 with 256 shards).
#[inline]
pub fn tag(hash: u64) -> u8 {
	match (hash >> 32) as u8 {
		0 => 1,
		tag => tag,
	}
}

/// The home bucket of `hash` in a table of `mask + 1` buckets: the hash's
/// bits mixed first (a xorshift and a multiply, splitmix64's first round), so
/// keys that share a shard (bits 49-56) and whatever structure their low bits
/// have (the map tests' `i * golden | 1` keys cluster on a few low-bit values
/// per shard) still spread over the buckets.
#[inline]
pub fn home(hash: u64, mask: usize) -> usize {
	let x = (hash ^ (hash >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
	(x >> 32) as usize & mask
}

/// The second candidate bucket of `hash` (two-choice tables): other bits,
/// another multiplier (splitmix64's second); never the home.
#[inline]
pub fn alt(hash: u64, mask: usize) -> usize {
	let y = (hash ^ (hash >> 31)).wrapping_mul(0x94D0_49BB_1331_11EB);
	let bucket = (y >> 32) as usize & mask;
	let first = home(hash, mask);

	if bucket == first { first ^ 1 } else { bucket }
}

/// Bit `i` set where the head's `tags[i] == tag`, for the bucket's `SLOTS`
/// positions: one 16-byte compare of the head's control.
#[inline]
fn match_tags<T>(head: &Head<T>, tag: u8) -> u32 {
	#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
	{
		use core::arch::x86_64::{__m128i, _mm_cmpeq_epi8, _mm_load_si128, _mm_movemask_epi8, _mm_set1_epi8};
		// SAFETY: a head is 64-byte aligned and its first 16 bytes are its
		// control (tags, pad, bits, count), all initialized; SSE2 is enabled.
		let bits = unsafe {
			let control = _mm_load_si128((head as *const Head<T>).cast::<__m128i>());
			_mm_movemask_epi8(_mm_cmpeq_epi8(control, _mm_set1_epi8(tag as i8))) as u32
		};
		bits & ALL_MASK
	}

	#[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
	{
		let mut bits = 0;
		for (i, t) in head.tags[..SLOTS].iter().enumerate() {
			bits |= u32::from(*t == tag) << i;
		}
		bits
	}
}

/// One shard's bucket table. Heads come from `AH` (DRAM), tails from `AT`
/// (the slow pool); both allocators count their bytes.
pub struct BucketTable<T, AH: Allocator, AT: Allocator> {
	heads: NonNull<Head<T>>,
	tails: NonNull<Tail<T>>,
	/// 0 (nothing allocated) or a power of two.
	buckets: usize,
	/// Entries by their item's tier.
	fast: usize,
	slow: usize,
	/// Entries whose slot is in a tail.
	in_tail: usize,
	/// Two candidate buckets per key instead of walking ([`alt`]).
	two: bool,
	/// The layout new arrays get: heads only (every entry in a head), or
	/// heads and tails. `has_tails`: whether the CURRENT arrays have tails.
	dram_only: bool,
	has_tails: bool,
	/// Tails from the chunk pool (two-choice tables only); `has_chunks`:
	/// whether the CURRENT arrays use it (not a DRAM-only table).
	chunked: bool,
	has_chunks: bool,
	pack: ChunkPack,
	pool: Pool<T>,
	/// Resizes so far, and the time they held the table (the shard's write
	/// lock): in all and the longest one, nanoseconds (diagnostics).
	pub resizes: u64,
	pub resize_ns_total: u64,
	pub resize_ns_max: u64,
	/// Inserts that found no room in reach and doubled the table, and resize
	/// attempts that found no room and doubled again (diagnostics).
	pub place_failures: u64,
	pub resize_retries: u64,
	/// What made the table grow (diagnostics): its first allocation, fast
	/// objects past the head load, slow objects past the tail load (both may
	/// count for one growth), entries past a DRAM-only table's load, none of
	/// these; shrinks. The last growth's and shrink's time, ms since the first
	/// table was made. Peak fast and slow counts, and when the fast peak last
	/// passed a multiple of 1,024.
	pub grow_first: u64,
	pub grow_head: u64,
	pub grow_tail: u64,
	pub grow_dram: u64,
	pub grow_other: u64,
	pub shrinks: u64,
	pub last_grow_ms: u64,
	pub last_shrink_ms: u64,
	pub fast_peak: usize,
	pub slow_peak: usize,
	pub fast_peak_ms: u64,
	ah: AH,
	at: AT,
	_own: PhantomData<T>,
}

// SAFETY: the table owns its items as a `Box<[T]>` would.
unsafe impl<T: Send, AH: Allocator + Send, AT: Allocator + Send> Send for BucketTable<T, AH, AT> {}
// SAFETY: `&self` only reads.
unsafe impl<T: Sync, AH: Allocator + Sync, AT: Allocator + Sync> Sync for BucketTable<T, AH, AT> {}

impl<T: Placed, AH: Allocator, AT: Allocator> BucketTable<T, AH, AT> {
	pub fn new_in(ah: AH, at: AT) -> Self {
		const { assert!(core::mem::size_of::<Head<T>>() == 64, "a head is one cache line: 16-byte slots") };
		let _ = START.get_or_init(std::time::Instant::now);

		BucketTable {
			heads: NonNull::dangling(),
			tails: NonNull::dangling(),
			buckets: 0,
			fast: 0,
			slow: 0,
			in_tail: 0,
			two: false,
			dram_only: false,
			has_tails: false,
			chunked: false,
			has_chunks: false,
			pack: ChunkPack::Room,
			pool: Pool::new(),
			resizes: 0,
			resize_ns_total: 0,
			resize_ns_max: 0,
			place_failures: 0,
			resize_retries: 0,
			grow_first: 0,
			grow_head: 0,
			grow_tail: 0,
			grow_dram: 0,
			grow_other: 0,
			shrinks: 0,
			last_grow_ms: 0,
			last_shrink_ms: 0,
			fast_peak: 0,
			slow_peak: 0,
			fast_peak_ms: 0,
			ah,
			at,
			_own: PhantomData,
		}
	}

	/// Two candidate buckets per key (`SPLIT_BUCKETS=2`) instead of walking.
	pub fn with_two_choice(mut self, two: bool) -> Self {
		assert!(self.buckets == 0, "chosen before the first insert");
		self.two = two;
		self
	}

	#[inline]
	pub fn two_choice(&self) -> bool {
		self.two
	}

	/// Whether placement walks (F14 counts) rather than taking one of two
	/// candidates: walking tables, and every DRAM-only one.
	#[inline]
	fn walking(&self) -> bool {
		!self.two || self.dram_only
	}

	/// Tails from the chunk pool (`SPLIT_BUCKET_CHUNKS=1`): two-choice
	/// tables only, chosen before the first insert.
	pub fn with_chunks(mut self, on: bool) -> Self {
		assert!(self.buckets == 0, "chosen before the first insert");
		assert!(!on || self.two, "chunked tails need two choices (the head's overflow count holds the chunk ids)");
		self.chunked = on;
		self
	}

	/// How a chunked table weighs a slow entry's candidates ([`ChunkPack`]).
	pub fn with_chunk_pack(mut self, pack: ChunkPack) -> Self {
		self.pack = pack;
		self
	}

	#[inline]
	pub fn chunked(&self) -> bool {
		self.chunked
	}

	/// Entries by their item's tier: (fast, slow).
	pub fn tier_counts(&self) -> (usize, usize) {
		(self.fast, self.slow)
	}

	/// More buckets than the loads need: doubled by a failed placement, or
	/// not yet sparse enough to shrink.
	pub fn oversized(&self) -> bool {
		self.buckets > 0 && self.buckets > self.needed(self.fast, self.slow)
	}

	/// Chunks held, and the pool's segments with their layout (for the
	/// accounting: the segments are on the tails' allocator).
	pub fn chunk_census(&self) -> (u64, u64, Layout) {
		(u64::from(self.pool.live), self.pool.segments() as u64, Pool::<T>::seg_layout())
	}

	/// Heads only, from the first insert (see [`Self::set_dram_only`]).
	pub fn with_dram_only(mut self, on: bool) -> Self {
		assert!(self.buckets == 0, "chosen before the first insert");
		self.dram_only = on;
		self
	}

	#[inline]
	pub fn dram_only(&self) -> bool {
		self.dram_only
	}

	/// Switches the layout: heads only (`on`: an untiered table, every entry
	/// in DRAM) or heads and tails. A rebuild of every entry into new arrays,
	/// under the caller's exclusive access. Whether the layout changed.
	pub fn set_dram_only(&mut self, on: bool) -> bool {
		if self.dram_only == on {
			return false;
		}

		self.dram_only = on;

		if self.buckets > 0 {
			self.resize(self.needed(self.fast, self.slow));
		}

		true
	}

	#[inline]
	pub fn len(&self) -> usize {
		self.fast + self.slow
	}

	#[inline]
	pub fn is_empty(&self) -> bool {
		self.len() == 0
	}

	#[inline]
	pub fn buckets(&self) -> usize {
		self.buckets
	}

	/// Entries by where their slot is: `(head, tail)`.
	#[inline]
	pub fn location_lens(&self) -> (usize, usize) {
		(self.len() - self.in_tail, self.in_tail)
	}

	/// Entries by their item's tier: `(fast, slow)`.
	#[inline]
	pub fn tier_lens(&self) -> (usize, usize) {
		(self.fast, self.slow)
	}

	pub fn allocator_head(&self) -> &AH {
		&self.ah
	}

	pub fn allocator_tail(&self) -> &AT {
		&self.at
	}

	#[inline]
	fn mask(&self) -> usize {
		self.buckets - 1
	}

	#[inline]
	fn head_ptr(&self, bucket: usize) -> *mut Head<T> {
		debug_assert!(bucket < self.buckets);
		// SAFETY: in bounds of the head array.
		unsafe { self.heads.as_ptr().add(bucket) }
	}

	#[inline]
	fn head(&self, bucket: usize) -> &Head<T> {
		// SAFETY: an allocated, initialized-control head.
		unsafe { &*self.head_ptr(bucket) }
	}

	#[inline]
	fn head_mut(&mut self, bucket: usize) -> &mut Head<T> {
		// SAFETY: as `head`, and `&mut self` is exclusive.
		unsafe { &mut *self.head_ptr(bucket) }
	}

	#[inline]
	fn slot_ptr(&self, loc: Loc) -> *mut Slot<T> {
		debug_assert!(loc.bucket < self.buckets && loc.pos < SLOTS);
		// SAFETY: in bounds of the head or the tail array; only addresses.
		unsafe {
			if loc.pos < HEAD_SLOTS {
				(&raw mut (*self.head_ptr(loc.bucket)).slots).cast::<Slot<T>>().add(loc.pos)
			} else if self.has_chunks {
				let i = loc.pos - HEAD_SLOTS;
				let id = (*self.head_ptr(loc.bucket)).aux[i / CHUNK_SLOTS];
				(&raw mut (*self.pool.chunk(id)).slots).cast::<Slot<T>>().add(i % CHUNK_SLOTS)
			} else {
				(&raw mut (*self.tails.as_ptr().add(loc.bucket)).slots).cast::<Slot<T>>().add(loc.pos - HEAD_SLOTS)
			}
		}
	}

	/// The item at an occupied `loc`.
	#[inline]
	pub fn get(&self, loc: Loc) -> &T {
		// SAFETY: `loc` is occupied (its tag is set), so its item is initialized.
		unsafe { (*self.slot_ptr(loc)).item.assume_init_ref() }
	}

	#[inline]
	pub fn get_mut(&mut self, loc: Loc) -> &mut T {
		// SAFETY: as `get`; `&mut self` is exclusive.
		unsafe { (*self.slot_ptr(loc)).item.assume_init_mut() }
	}

	/// A pointer to the item at an occupied `loc`, valid until the table
	/// next changes.
	#[inline]
	pub fn item_ptr(&mut self, loc: Loc) -> NonNull<T> {
		NonNull::from(self.get_mut(loc))
	}

	#[inline]
	pub fn hash_at(&self, loc: Loc) -> u64 {
		// SAFETY: an occupied slot's hash is written.
		unsafe { (*self.slot_ptr(loc)).hash }
	}

	#[inline]
	fn occupied(&self, bucket: usize) -> u32 {
		!match_tags(self.head(bucket), 0) & ALL_MASK
	}

	/// Where `hash` is. `MARK`: the read path's own lookup, which stamps the
	/// GET timer (head read -> `FAST_PROBE`, everything after -> `SLOW_PROBE`)
	/// and reports what it touched.
	#[inline]
	pub fn probe<const MARK: bool>(&self, hash: u64) -> (Option<Loc>, Probe) {
		let mut probe = Probe::default();

		if self.buckets == 0 {
			#[cfg(feature = "get_stages")]
			if MARK {
				crate::get_stages::mark(crate::get_stages::FAST_PROBE);
			}
			return (None, probe);
		}

		if !self.walking() {
			return self.probe_two::<MARK>(hash);
		}

		let mask = self.mask();
		let tag = tag(hash);
		let mut bucket = home(hash, mask);
		let mut first = true;

		loop {
			let head = self.head(bucket);
			let matches = match_tags(head, tag);
			let mut bits = matches & HEAD_MASK;

			while bits != 0 {
				let pos = bits.trailing_zeros() as usize;
				bits &= bits - 1;

				if head.slots[pos].hash == hash {
					#[cfg(feature = "get_stages")]
					if MARK {
						crate::get_stages::mark(if first { crate::get_stages::FAST_PROBE } else { crate::get_stages::SLOW_PROBE });
					}
					return (Some(Loc { bucket, pos }), probe);
				}
			}

			#[cfg(feature = "get_stages")]
			if MARK && first {
				crate::get_stages::mark(crate::get_stages::FAST_PROBE);
			}
			first = false;

			let mut bits = matches & TAIL_MASK;

			while bits != 0 {
				let pos = bits.trailing_zeros() as usize;
				bits &= bits - 1;
				let loc = Loc { bucket, pos };

				probe.tail_reads += 1;

				if self.hash_at(loc) == hash {
					#[cfg(feature = "get_stages")]
					if MARK {
						crate::get_stages::mark(crate::get_stages::SLOW_PROBE);
					}
					return (Some(loc), probe);
				}

				probe.tail_false += 1;
			}

			if head.aux[0] == 0 || probe.extra_heads as usize >= mask {
				#[cfg(feature = "get_stages")]
				if MARK && (probe.tail_reads > 0 || probe.extra_heads > 0) {
					crate::get_stages::mark(crate::get_stages::SLOW_PROBE);
				}
				return (None, probe);
			}

			bucket = (bucket + 1) & mask;
			probe.extra_heads += 1;
		}
	}

	/// The two-choice lookup: the second head prefetched, then both heads'
	/// slots (the `FAST_PROBE` step), then the tail slots their tags name
	/// (`SLOW_PROBE`).
	#[inline]
	fn probe_two<const MARK: bool>(&self, hash: u64) -> (Option<Loc>, Probe) {
		let mut probe = Probe::default();
		let mask = self.mask();
		let tag = tag(hash);
		let buckets = [home(hash, mask), alt(hash, mask)];

		crate::read_path::prefetch_lines(self.head_ptr(buckets[1]) as usize, 1);

		let heads = [self.head(buckets[0]), self.head(buckets[1])];
		let matches = [match_tags(heads[0], tag), match_tags(heads[1], tag)];

		for i in 0..2 {
			if i == 1 {
				probe.extra_heads = 1;
			}

			let mut bits = matches[i] & HEAD_MASK;

			while bits != 0 {
				let pos = bits.trailing_zeros() as usize;
				bits &= bits - 1;

				if heads[i].slots[pos].hash == hash {
					#[cfg(feature = "get_stages")]
					if MARK {
						crate::get_stages::mark(crate::get_stages::FAST_PROBE);
					}
					return (Some(Loc { bucket: buckets[i], pos }), probe);
				}
			}
		}

		#[cfg(feature = "get_stages")]
		if MARK {
			crate::get_stages::mark(crate::get_stages::FAST_PROBE);
		}

		for i in 0..2 {
			let mut bits = matches[i] & TAIL_MASK;

			while bits != 0 {
				let pos = bits.trailing_zeros() as usize;
				bits &= bits - 1;
				let loc = Loc { bucket: buckets[i], pos };

				probe.tail_reads += 1;

				if self.hash_at(loc) == hash {
					#[cfg(feature = "get_stages")]
					if MARK {
						crate::get_stages::mark(crate::get_stages::SLOW_PROBE);
					}
					return (Some(loc), probe);
				}

				probe.tail_false += 1;
			}
		}

		#[cfg(feature = "get_stages")]
		if MARK && probe.tail_reads > 0 {
			crate::get_stages::mark(crate::get_stages::SLOW_PROBE);
		}

		(None, probe)
	}

	#[inline]
	pub fn find(&self, hash: u64) -> Option<Loc> {
		self.probe::<false>(hash).0
	}

	/// Inserts an entry the table does not hold.
	pub fn insert_new(&mut self, hash: u64, item: T) -> Loc {
		let fast = item.is_fast();

		self.grow_for(usize::from(fast), usize::from(!fast));

		let mut item = item;

		let loc = loop {
			// A table already four times what its loads need is not short of
			// buckets but of spread (keys sharing homes): place however far.
			let limit = match (self.walking() && self.needed(self.fast, self.slow) * 4 <= self.buckets, self.dram_only) {
				(true, _) => self.buckets,
				(false, true) => MAX_PROBE_DRAM,
				(false, false) => MAX_PROBE,
			};

			match self.try_place(hash, item, limit) {
				Ok(loc) => break loc,
				Err(back) => {
					item = back;
					self.place_failures += 1;
					self.last_grow_ms = since_start_ms();
					self.resize(self.buckets * 2);
				},
			}
		};

		if fast {
			self.fast += 1;
		} else {
			self.slow += 1;
		}

		self.note_counts();
		loc
	}

	/// Raises the peak counts (diagnostics).
	#[inline]
	fn note_counts(&mut self) {
		if self.fast > self.fast_peak {
			self.fast_peak = self.fast;

			if self.fast % 1024 == 0 {
				self.fast_peak_ms = since_start_ms();
			}
		}

		if self.slow > self.slow_peak {
			self.slow_peak = self.slow;
		}
	}

	/// Counts what makes the table grow to hold `fast` and `slow` objects
	/// (diagnostics).
	#[cold]
	fn note_grow(&mut self, fast: usize, slow: usize) {
		self.last_grow_ms = since_start_ms();

		if self.buckets == 0 {
			self.grow_first += 1;
			return;
		}

		if self.dram_only {
			self.grow_dram += 1;
			return;
		}

		let by_head = (fast * HEAD_LOAD.1).div_ceil(HEAD_SLOTS * HEAD_LOAD.0).max(1).next_power_of_two();
		let by_tail = (slow * TAIL_LOAD.1).div_ceil(TAIL_SLOTS * TAIL_LOAD.0).max(1).next_power_of_two();
		let (head, tail) = (by_head > self.buckets, by_tail > self.buckets);

		self.grow_head += u64::from(head);
		self.grow_tail += u64::from(tail);
		self.grow_other += u64::from(!head && !tail);
	}

	/// Grows the table if it would pass its loads with `fast` more fast and
	/// `slow` more slow objects.
	fn grow_for(&mut self, fast: usize, slow: usize) {
		let need = self.needed(self.fast + fast, self.slow + slow);

		if need > self.buckets {
			self.note_grow(self.fast + fast, self.slow + slow);
			self.resize(need.max(self.buckets * 2));
		}
	}

	/// The fewest buckets (a power of two, at least the floor) that keep
	/// `fast` and `slow` objects within the loads.
	fn needed(&self, fast: usize, slow: usize) -> usize {
		if self.dram_only {
			return ((fast + slow) * DRAM_LOAD.1).div_ceil(HEAD_SLOTS * DRAM_LOAD.0).max(1).next_power_of_two().max(FLOOR_BUCKETS);
		}

		let by_head = (fast * HEAD_LOAD.1).div_ceil(HEAD_SLOTS * HEAD_LOAD.0);
		let by_tail = (slow * TAIL_LOAD.1).div_ceil(TAIL_SLOTS * TAIL_LOAD.0);

		by_head.max(by_tail).max(1).next_power_of_two().max(FLOOR_BUCKETS)
	}

	/// The tail positions of `bucket` whose chunk is held (all of them in an
	/// unchunked table).
	#[inline]
	fn held_tail(&self, bucket: usize) -> u32 {
		if !self.has_chunks {
			return TAIL_MASK;
		}

		let aux = self.head(bucket).aux;
		let half = (1u32 << CHUNK_SLOTS) - 1;

		(if aux[0] != 0 { half << HEAD_SLOTS } else { 0 }) | (if aux[1] != 0 { half << (HEAD_SLOTS + CHUNK_SLOTS) } else { 0 })
	}

	/// A free tail position of `bucket` (`tail_free` not empty), in a chunk it
	/// already holds if it can be.
	#[inline]
	fn pick_tail(&self, bucket: usize, tail_free: u32) -> usize {
		debug_assert!(tail_free != 0);
		let held = tail_free & self.held_tail(bucket);

		if held != 0 { held.trailing_zeros() as usize } else { tail_free.trailing_zeros() as usize }
	}

	/// Before a write into tail position `pos`: its chunk, taken if missing.
	#[inline]
	fn ensure_chunk(&mut self, bucket: usize, pos: usize) {
		if !self.has_chunks || pos < HEAD_SLOTS {
			return;
		}

		let i = (pos - HEAD_SLOTS) / CHUNK_SLOTS;

		if self.head(bucket).aux[i] == 0 {
			let id = self.pool.alloc(&self.at);
			self.head_mut(bucket).aux[i] = id;
		}
	}

	/// After tail position `pos` emptied: its chunk given back if it holds
	/// nothing more.
	#[inline]
	fn release_chunk(&mut self, bucket: usize, pos: usize) {
		if !self.has_chunks || pos < HEAD_SLOTS {
			return;
		}

		let i = (pos - HEAD_SLOTS) / CHUNK_SLOTS;
		let half = ((1u32 << CHUNK_SLOTS) - 1) << (HEAD_SLOTS + i * CHUNK_SLOTS);

		if self.occupied(bucket) & half == 0 {
			let id = core::mem::replace(&mut self.head_mut(bucket).aux[i], 0);

			if id != 0 {
				self.pool.release(id);
			}
		}
	}

	/// Writes `(hash, item)` into the free position `pos` of `bucket`.
	#[inline]
	fn write(&mut self, loc: Loc, hash: u64, item: T, fast: bool) {
		self.ensure_chunk(loc.bucket, loc.pos);

		// SAFETY: a free slot of an allocated bucket.
		unsafe { self.slot_ptr(loc).write(Slot { hash, item: MaybeUninit::new(item) }) };

		let head = self.head_mut(loc.bucket);
		head.tags[loc.pos] = tag(hash);

		if !loc.in_head() {
			if fast {
				head.fast_tail |= 1 << (loc.pos - HEAD_SLOTS);
			}
			self.in_tail += 1;
		}
	}

	/// Moves the entry at occupied `from` to free `to` in the same bucket.
	#[inline]
	fn shift(&mut self, from: Loc, to: Loc) {
		debug_assert_eq!(from.bucket, to.bucket);

		self.ensure_chunk(to.bucket, to.pos);

		// SAFETY: `from` occupied, `to` free, distinct slots.
		unsafe { core::ptr::copy_nonoverlapping(self.slot_ptr(from), self.slot_ptr(to), 1) };

		let fast = self.get(to).is_fast();
		let head = self.head_mut(from.bucket);
		head.tags[to.pos] = head.tags[from.pos];
		head.tags[from.pos] = 0;

		if !from.in_head() {
			head.fast_tail &= !(1 << (from.pos - HEAD_SLOTS));
		}

		if !to.in_head() && fast {
			head.fast_tail |= 1 << (to.pos - HEAD_SLOTS);
		}

		match (from.in_head(), to.in_head()) {
			(true, false) => self.in_tail += 1,
			(false, true) => self.in_tail -= 1,
			_ => {},
		}

		self.release_chunk(from.bucket, from.pos);
	}

	/// Swaps the entries at occupied head `head_loc` and tail `tail_loc` of
	/// one bucket; the tail's fast bit follows its new entry.
	#[inline]
	fn swap_parts(&mut self, head_loc: Loc, tail_loc: Loc) {
		debug_assert!(head_loc.in_head() && !tail_loc.in_head() && head_loc.bucket == tail_loc.bucket);

		// SAFETY: two distinct occupied slots.
		unsafe { core::ptr::swap_nonoverlapping(self.slot_ptr(head_loc), self.slot_ptr(tail_loc), 1) };

		let fast = self.get(tail_loc).is_fast();
		let head = self.head_mut(head_loc.bucket);
		head.tags.swap(head_loc.pos, tail_loc.pos);

		let bit = 1 << (tail_loc.pos - HEAD_SLOTS);
		if fast {
			head.fast_tail |= bit;
		} else {
			head.fast_tail &= !bit;
		}
	}

	/// A head position of `bucket` holding a slow object.
	#[inline]
	fn slow_in_head(&self, bucket: usize, occupied: u32) -> Option<usize> {
		let mut bits = occupied & HEAD_MASK;

		while bits != 0 {
			let pos = bits.trailing_zeros() as usize;
			bits &= bits - 1;

			if !self.get(Loc { bucket, pos }).is_fast() {
				return Some(pos);
			}
		}

		None
	}

	/// `bucket`'s room for a `fast` (or slow) object, compared as a tuple:
	/// slots in the part it needs (for a fast one, a free head slot or a slow
	/// head entry a free tail slot can take), then free slots in all; for a
	/// chunked table's slow entry, held room weighed by [`ChunkPack`].
	#[inline]
	fn room(&self, bucket: usize, fast: bool) -> (u32, u32, u32, u32) {
		let occupied = self.occupied(bucket);
		let free = !occupied & ALL_MASK;
		let (head_free, tail_free) = ((free & HEAD_MASK).count_ones(), (free & TAIL_MASK).count_ones());

		if self.dram_only {
			return (0, head_free, 0, head_free);
		}

		let needed = if fast { head_free + u32::from(head_free == 0 && tail_free > 0 && self.slow_in_head(bucket, occupied).is_some()) } else { tail_free };
		let total = head_free + tail_free;

		if fast || !self.has_chunks {
			return (0, needed, 0, total);
		}

		let held = u32::from(free & self.held_tail(bucket) & TAIL_MASK != 0);

		match self.pack {
			ChunkPack::Held => (held, needed, 0, total),
			ChunkPack::Room => (0, needed, held, total),
			ChunkPack::Room2 => (held & u32::from(tail_free >= 3), needed, held, total),
		}
	}

	/// A position in the part a `fast` (or slow) object needs, in `bucket`
	/// (a slow head entry moved down to free one for a fast object), if any.
	#[inline]
	fn choose_needed(&mut self, bucket: usize, fast: bool) -> Option<usize> {
		let occupied = self.occupied(bucket);
		let free = !occupied & ALL_MASK;
		let (head_free, tail_free) = (free & HEAD_MASK, free & TAIL_MASK);

		if self.dram_only {
			return (head_free != 0).then(|| head_free.trailing_zeros() as usize);
		}

		if !fast {
			return (tail_free != 0).then(|| self.pick_tail(bucket, tail_free));
		}

		if head_free != 0 {
			return Some(head_free.trailing_zeros() as usize);
		}

		if tail_free != 0 {
			if let Some(pos) = self.slow_in_head(bucket, occupied) {
				let to = self.pick_tail(bucket, tail_free);
				self.shift(Loc { bucket, pos }, Loc { bucket, pos: to });
				return Some(pos);
			}
		}

		None
	}

	/// Moves the entry at occupied `from` to free `to` in ANOTHER bucket (a
	/// two-choice migration); a head slot it frees goes to a fast tail entry.
	fn relocate(&mut self, from: Loc, to: Loc) {
		debug_assert!(from.bucket != to.bucket);

		self.ensure_chunk(to.bucket, to.pos);

		// SAFETY: `from` occupied, `to` free, distinct slots.
		unsafe { core::ptr::copy_nonoverlapping(self.slot_ptr(from), self.slot_ptr(to), 1) };

		let fast = self.get(to).is_fast();
		let tag = self.head(from.bucket).tags[from.pos];

		let source = self.head_mut(from.bucket);
		source.tags[from.pos] = 0;
		if !from.in_head() {
			source.fast_tail &= !(1 << (from.pos - HEAD_SLOTS));
			self.in_tail -= 1;
		}

		let target = self.head_mut(to.bucket);
		target.tags[to.pos] = tag;
		if !to.in_head() {
			if fast {
				target.fast_tail |= 1 << (to.pos - HEAD_SLOTS);
			}
			self.in_tail += 1;
		}

		if from.in_head() {
			self.pull_up(from.bucket, from.pos);
		} else {
			self.release_chunk(from.bucket, from.pos);
		}
	}

	/// The other candidate of the entry at `loc` (two-choice tables).
	#[inline]
	fn other(&self, loc: Loc) -> usize {
		let hash = self.hash_at(loc);
		let mask = self.mask();
		let first = home(hash, mask);

		if loc.bucket == first { alt(hash, mask) } else { first }
	}

	/// A free position for a `fast` (or slow) object in `bucket`, making one
	/// in the head for a fast object by moving a slow one to a free tail
	/// position.
	#[inline]
	fn choose(&mut self, bucket: usize, fast: bool) -> Option<usize> {
		let occupied = self.occupied(bucket);
		let free = !occupied & ALL_MASK;
		let (head_free, tail_free) = (free & HEAD_MASK, free & TAIL_MASK);

		if self.dram_only {
			return (head_free != 0).then(|| head_free.trailing_zeros() as usize);
		}

		if fast {
			if head_free != 0 {
				return Some(head_free.trailing_zeros() as usize);
			}

			if tail_free != 0 {
				let to = self.pick_tail(bucket, tail_free);

				if let Some(pos) = self.slow_in_head(bucket, occupied) {
					self.shift(Loc { bucket, pos }, Loc { bucket, pos: to });
					return Some(pos);
				}

				return Some(to);
			}
		} else {
			if tail_free != 0 {
				return Some(self.pick_tail(bucket, tail_free));
			}

			if head_free != 0 {
				return Some(head_free.trailing_zeros() as usize);
			}
		}

		None
	}

	/// Places `(hash, item)` in the first bucket from its home with room,
	/// counting the full buckets it passes; `Err` (counts undone) after
	/// `limit` buckets.
	fn try_place(&mut self, hash: u64, item: T, limit: usize) -> Result<Loc, T> {
		if self.buckets == 0 {
			return Err(item);
		}

		let fast = item.is_fast();
		let mask = self.mask();

		if !self.walking() {
			let (first, second) = (home(hash, mask), alt(hash, mask));
			let order = if self.room(second, fast) > self.room(first, fast) { [second, first] } else { [first, second] };
			let _ = limit;

			for bucket in order {
				if let Some(pos) = self.choose(bucket, fast) {
					let loc = Loc { bucket, pos };
					self.write(loc, hash, item, fast);
					return Ok(loc);
				}
			}

			return Err(item);
		}

		let home = home(hash, mask);
		let limit = limit.min(self.buckets);

		for step in 0..limit {
			let bucket = (home + step) & mask;

			if let Some(pos) = self.choose(bucket, fast) {
				let loc = Loc { bucket, pos };
				self.write(loc, hash, item, fast);
				return Ok(loc);
			}

			let head = self.head_mut(bucket);
			head.aux[0] = head.aux[0].checked_add(1).expect("overflow count");
		}

		for step in 0..limit {
			let bucket = (home + step) & mask;
			self.head_mut(bucket).aux[0] -= 1;
		}

		Err(item)
	}

	/// Takes the entry at occupied `loc` out: its tag, its tail bit, the
	/// counts on its path from home, and a fast tail entry moved into a head
	/// slot it frees.
	fn take_at(&mut self, loc: Loc) -> T {
		let hash = self.hash_at(loc);
		// SAFETY: occupied; the tag is cleared below, so it is read once.
		let item = unsafe { (*self.slot_ptr(loc)).item.assume_init_read() };
		let fast = item.is_fast();
		let mask = self.mask();

		let head = self.head_mut(loc.bucket);
		head.tags[loc.pos] = 0;

		if !loc.in_head() {
			head.fast_tail &= !(1 << (loc.pos - HEAD_SLOTS));
			self.in_tail -= 1;
			self.release_chunk(loc.bucket, loc.pos);
		}

		if self.walking() {
			let home = home(hash, mask);
			let steps = loc.bucket.wrapping_sub(home) & mask;

			for step in 0..steps {
				self.head_mut((home + step) & mask).aux[0] -= 1;
			}
		}

		if fast {
			self.fast -= 1;
		} else {
			self.slow -= 1;
		}

		if loc.in_head() {
			self.pull_up(loc.bucket, loc.pos);
		}

		item
	}

	/// Head position `pos` of `bucket` is free: a fast object in the tail
	/// takes it.
	#[inline]
	fn pull_up(&mut self, bucket: usize, pos: usize) {
		let fast_tail = self.head(bucket).fast_tail;

		if fast_tail != 0 {
			let from = HEAD_SLOTS + fast_tail.trailing_zeros() as usize;
			self.shift(Loc { bucket, pos: from }, Loc { bucket, pos });
		}
	}

	/// Removes `hash`'s entry; shrinks a sparse table.
	pub fn remove(&mut self, hash: u64) -> Option<T> {
		let loc = self.find(hash)?;
		Some(self.remove_at(loc))
	}

	/// Removes the entry at occupied `loc`; shrinks a sparse table.
	pub fn remove_at(&mut self, loc: Loc) -> T {
		let item = self.take_at(loc);
		self.shrink_if_sparse();
		item
	}

	/// The item at `loc` may have changed tier from `was_fast` (an overwrite,
	/// a migration's swap, a mutable handle): its counts follow, and its slot
	/// moves between the head and the tail of its bucket where the rules say.
	/// Whether the slot changed part.
	pub fn retier(&mut self, loc: Loc, was_fast: bool) -> bool {
		let fast = self.get(loc).is_fast();

		if self.dram_only {
			// Every slot is a head slot: only the counts follow.
			match (was_fast, fast) {
				(false, true) => {
					self.slow -= 1;
					self.fast += 1;
				},
				(true, false) => {
					self.fast -= 1;
					self.slow += 1;
				},
				_ => {},
			}

			self.note_counts();
			return false;
		}

		match (was_fast, fast) {
			(false, true) => {
				self.slow -= 1;
				self.fast += 1;
			},
			(true, false) => {
				self.fast -= 1;
				self.slow += 1;
			},
			_ => {},
		}

		self.note_counts();

		let bucket = loc.bucket;
		let bit = |pos: usize| 1u8 << (pos - HEAD_SLOTS);
		let moved = if fast && !loc.in_head() {
			let occupied = self.occupied(bucket);
			let head_free = !occupied & HEAD_MASK;

			if head_free != 0 {
				self.shift(loc, Loc { bucket, pos: head_free.trailing_zeros() as usize });
				true
			} else if let Some(pos) = self.slow_in_head(bucket, occupied) {
				self.swap_parts(Loc { bucket, pos }, loc);
				true
			} else if let Some(to) = self.two.then(|| self.other(loc)).and_then(|other| self.choose_needed(other, true).map(|pos| Loc { bucket: other, pos })) {
				self.relocate(loc, to);
				true
			} else {
				self.head_mut(bucket).fast_tail |= bit(loc.pos);
				false
			}
		} else if !fast && loc.in_head() {
			let fast_tail = self.head(bucket).fast_tail;

			if fast_tail != 0 {
				// A fast object waits in the tail: it takes this head slot.
				let tail = Loc { bucket, pos: HEAD_SLOTS + fast_tail.trailing_zeros() as usize };
				self.swap_parts(loc, tail);
				true
			} else {
				let tail_free = !self.occupied(bucket) & TAIL_MASK;

				if tail_free != 0 {
					self.shift(loc, Loc { bucket, pos: self.pick_tail(bucket, tail_free) });
					true
				} else if let Some(to) = self.two.then(|| self.other(loc)).and_then(|other| self.choose_needed(other, false).map(|pos| Loc { bucket: other, pos })) {
					self.relocate(loc, to);
					true
				} else {
					false
				}
			}
		} else {
			if !loc.in_head() && !fast {
				self.head_mut(bucket).fast_tail &= !bit(loc.pos);
			}
			false
		};

		if was_fast != fast {
			self.grow_for(0, 0);
		}

		moved
	}

	/// Re-places every entry in a table of `buckets` buckets: copied into the
	/// new arrays, the old ones freed only once every entry has a place (a
	/// two-choice table whose entry finds both candidates full starts over at
	/// twice the size; a walking one always has a place).
	fn resize(&mut self, buckets: usize) {
		debug_assert!(buckets.is_power_of_two() && buckets * SLOTS > self.len());

		let started = std::time::Instant::now();
		let (old_heads, old_tails, old_buckets, old_in_tail, old_has_tails) = (self.heads, self.tails, self.buckets, self.in_tail, self.has_tails);
		let old_has_chunks = self.has_chunks;
		let mut old_pool = core::mem::replace(&mut self.pool, Pool::new());
		let with_chunks = self.chunked && !self.dram_only;
		let with_tails = !self.dram_only && !with_chunks;
		let mut buckets = buckets;

		'attempt: loop {
			let (heads, tails) = Self::allocate(&self.ah, &self.at, buckets, with_tails);

			self.heads = heads;
			self.tails = tails;
			self.buckets = buckets;
			self.has_tails = with_tails;
			self.has_chunks = with_chunks;
			self.in_tail = 0;

			for bucket in 0..old_buckets {
				// SAFETY: the old arrays stay allocated and keep owning every item
				// until the copy is complete; an item read here is either placed
				// (a bitwise copy) or forgotten.
				let head = unsafe { &*old_heads.as_ptr().add(bucket) };
				let mut bits = !match_tags(head, 0) & ALL_MASK;

				while bits != 0 {
					let pos = bits.trailing_zeros() as usize;
					bits &= bits - 1;

					let slot = unsafe {
						if pos < HEAD_SLOTS {
							core::ptr::read(&head.slots[pos])
						} else if old_has_chunks {
							let i = pos - HEAD_SLOTS;
							core::ptr::read(&(*old_pool.chunk(head.aux[i / CHUNK_SLOTS])).slots[i % CHUNK_SLOTS])
						} else {
							core::ptr::read(&(*old_tails.as_ptr().add(bucket)).slots[pos - HEAD_SLOTS])
						}
					};
					// SAFETY: an occupied slot's item.
					let item = unsafe { slot.item.assume_init() };

					if let Err(item) = self.try_place(slot.hash, item, buckets) {
						core::mem::forget(item);
						// SAFETY: the new arrays hold only copies; nothing is dropped.
						unsafe {
							Self::free(&self.ah, &self.at, heads, tails, buckets, with_tails);
							self.pool.free_all(&self.at);
						}
						self.resize_retries += 1;
						buckets *= 2;
						continue 'attempt;
					}
				}
			}

			break;
		}

		self.resizes += 1;

		if old_buckets > 0 {
			// SAFETY: the arrays `allocate` made for `old_buckets`; their items
			// now live in the new arrays.
			unsafe { Self::free(&self.ah, &self.at, old_heads, old_tails, old_buckets, old_has_tails) };
		}

		// SAFETY: the old pool's segments, from this allocator; their items
		// now live in the new table.
		unsafe { old_pool.free_all(&self.at) };

		let _ = old_in_tail;
		let ns = started.elapsed().as_nanos() as u64;
		self.resize_ns_total += ns;
		self.resize_ns_max = self.resize_ns_max.max(ns);
	}

	fn layouts(buckets: usize) -> (Layout, Layout) {
		let heads = Layout::array::<Head<T>>(buckets).expect("head array layout");
		let tails = Layout::array::<Tail<T>>(buckets).and_then(|l| l.align_to(64)).expect("tail array layout");

		(heads, tails)
	}

	/// The usable bytes of the two arrays at `buckets`, as the allocators
	/// count them: `(heads, tails)`.
	pub fn array_layouts(&self) -> Option<(Layout, Option<Layout>)> {
		(self.buckets > 0).then(|| {
			let (heads, tails) = Self::layouts(self.buckets);
			(heads, self.has_tails.then_some(tails))
		})
	}

	fn allocate(ah: &AH, at: &AT, buckets: usize, with_tails: bool) -> (NonNull<Head<T>>, NonNull<Tail<T>>) {
		let (hl, tl) = Self::layouts(buckets);
		let heads = ah.allocate(hl).unwrap_or_else(|_| std::alloc::handle_alloc_error(hl)).cast::<Head<T>>();
		let tails = match with_tails {
			true => at.allocate(tl).unwrap_or_else(|_| std::alloc::handle_alloc_error(tl)).cast::<Tail<T>>(),
			false => NonNull::dangling(),
		};

		// Every head's control (and slots) zeroed: no tags, no counts.
		// SAFETY: a fresh block of `hl.size()` bytes.
		unsafe { core::ptr::write_bytes(heads.as_ptr().cast::<u8>(), 0, hl.size()) };

		(heads, tails)
	}

	/// # Safety
	/// The arrays `allocate` returned for `buckets`, their items moved out or
	/// dropped.
	unsafe fn free(ah: &AH, at: &AT, heads: NonNull<Head<T>>, tails: NonNull<Tail<T>>, buckets: usize, with_tails: bool) {
		let (hl, tl) = Self::layouts(buckets);

		// SAFETY: as the caller promises.
		unsafe {
			ah.deallocate(heads.cast(), hl);
			if with_tails {
				at.deallocate(tails.cast(), tl);
			}
		}
	}

	/// Shrinks the table when both parts fill under 3/8 of their loads, to
	/// at most 3/4 of them; frees it when it is empty.
	fn shrink_if_sparse(&mut self) {
		if self.buckets == 0 {
			return;
		}

		if self.is_empty() {
			// SAFETY: no items; the arrays are this table's.
			unsafe {
				Self::free(&self.ah, &self.at, self.heads, self.tails, self.buckets, self.has_tails);
				self.pool.free_all(&self.at);
			}
			self.has_tails = false;
			self.has_chunks = false;
			self.heads = NonNull::dangling();
			self.tails = NonNull::dangling();
			self.buckets = 0;
			self.in_tail = 0;
			return;
		}

		if self.buckets <= FLOOR_BUCKETS {
			return;
		}

		let head_cap = self.buckets * HEAD_SLOTS * HEAD_LOAD.0 / HEAD_LOAD.1;
		let tail_cap = self.buckets * TAIL_SLOTS * TAIL_LOAD.0 / TAIL_LOAD.1;
		let dram_cap = self.buckets * HEAD_SLOTS * DRAM_LOAD.0 / DRAM_LOAD.1;
		let sparse = if self.dram_only { self.len() * 8 < dram_cap * 3 } else { self.fast * 8 < head_cap * 3 && self.slow * 8 < tail_cap * 3 };

		if sparse {
			let target = self.needed(self.fast * 4 / 3 + 1, self.slow * 4 / 3 + 1);

			if target < self.buckets {
				self.shrinks += 1;
				self.last_shrink_ms = since_start_ms();
				self.resize(target);
			}
		}
	}

	/// `f(hash, item, in_head)` for every entry.
	pub fn for_each(&self, mut f: impl FnMut(u64, &T, bool)) {
		for bucket in 0..self.buckets {
			let mut bits = self.occupied(bucket);

			while bits != 0 {
				let pos = bits.trailing_zeros() as usize;
				bits &= bits - 1;
				let loc = Loc { bucket, pos };

				f(self.hash_at(loc), self.get(loc), loc.in_head());
			}
		}
	}

	/// The first entry's hash, buckets in order (the eviction fallback's
	/// victim).
	pub fn first_hash(&self) -> Option<u64> {
		(0..self.buckets).find_map(|bucket| {
			let bits = self.occupied(bucket);
			(bits != 0).then(|| self.hash_at(Loc { bucket, pos: bits.trailing_zeros() as usize }))
		})
	}

	/// Drops every entry (`f` first sees each), keeping the allocation.
	pub fn clear_with(&mut self, mut f: impl FnMut(&T)) {
		for bucket in 0..self.buckets {
			let mut bits = self.occupied(bucket);

			while bits != 0 {
				let pos = bits.trailing_zeros() as usize;
				bits &= bits - 1;

				// SAFETY: occupied; the control is zeroed below.
				unsafe {
					let slot = self.slot_ptr(Loc { bucket, pos });
					f((*slot).item.assume_init_ref());
					(*slot).item.assume_init_drop();
				}
			}

			let head = self.head_mut(bucket);
			head.tags = [0; TAG_BYTES];
			head.fast_tail = 0;
			head.aux = [0; 2];
		}

		self.fast = 0;
		self.slow = 0;
		self.in_tail = 0;
		self.pool.reset();
	}

	/// Where `hash`'s home head and tail are, for a prefetch.
	pub fn home_lines(&self, hash: u64) -> Option<(usize, usize)> {
		if self.buckets == 0 {
			return None;
		}

		let bucket = home(hash, self.mask());

		let tail = if self.has_tails { (unsafe { self.tails.as_ptr().add(bucket) }) as usize } else { 0 };

		Some((self.head_ptr(bucket) as usize, tail))
	}

	/// Checks every invariant against a recount; what is wrong, if anything.
	pub fn check(&self) -> Result<BucketCensus, String> {
		let mut census = BucketCensus { buckets: self.buckets as u64, ..BucketCensus::default() };

		if self.buckets == 0 {
			return if self.len() == 0 { Ok(census) } else { Err(format!("{} entries, no buckets", self.len())) };
		}

		let mask = self.mask();
		let mut overflow = vec![0u32; self.buckets];
		let mut chunk_ids = std::collections::HashSet::new();
		let (mut fast, mut slow, mut in_tail) = (0, 0, 0);

		for bucket in 0..self.buckets {
			let head = self.head(bucket);
			let occupied = self.occupied(bucket);
			let mut fast_tail = 0u8;
			let mut fast_in_head = 0;

			if self.has_chunks {
				for i in 0..2 {
					let half = ((1u32 << CHUNK_SLOTS) - 1) << (HEAD_SLOTS + i * CHUNK_SLOTS);
					let id = head.aux[i];

					match (occupied & half != 0, id != 0) {
						(true, false) => return Err(format!("bucket {bucket}: tail entries in half {i} without a chunk")),
						(false, true) => return Err(format!("bucket {bucket}: an empty chunk {id} kept in half {i}")),
						_ => {},
					}

					if id != 0 {
						if !chunk_ids.insert(id) {
							return Err(format!("bucket {bucket}: chunk {id} held twice"));
						}
						census.chunks += 1;
					}
				}
			}

			if !self.has_tails && !self.has_chunks && occupied & TAIL_MASK != 0 {
				return Err(format!("bucket {bucket}: a tail entry in a table without tails"));
			}

			if head.tags[SLOTS..].iter().any(|t| *t != 0) {
				return Err(format!("bucket {bucket}: a tag past the slots"));
			}

			let mut bits = occupied;

			while bits != 0 {
				let pos = bits.trailing_zeros() as usize;
				bits &= bits - 1;
				let loc = Loc { bucket, pos };
				let hash = self.hash_at(loc);
				let is_fast = self.get(loc).is_fast();

				if head.tags[pos] != tag(hash) {
					return Err(format!("{loc:?}: tag {} for hash {hash:#x}", head.tags[pos]));
				}

				let home = home(hash, mask);

				if !self.walking() {
					if bucket != home && bucket != alt(hash, mask) {
						return Err(format!("{loc:?}: hash {hash:#x} in neither candidate"));
					}

					census.spilled += u64::from(bucket != home);
					census.max_steps = census.max_steps.max(u64::from(bucket != home));
				} else {
					let steps = bucket.wrapping_sub(home) & mask;

					for step in 0..steps {
						overflow[(home + step) & mask] += 1;
					}

					census.spilled += u64::from(steps > 0);
					census.max_steps = census.max_steps.max(steps as u64);
				}

				if is_fast {
					fast += 1;
				} else {
					slow += 1;
				}

				if loc.in_head() {
					fast_in_head += u32::from(is_fast);
					census.slow_in_head += u64::from(!is_fast);
				} else {
					in_tail += 1;
					if is_fast {
						fast_tail |= 1 << (pos - HEAD_SLOTS);
						census.fast_in_tail += 1;
					}
				}
			}

			if fast_tail != head.fast_tail {
				return Err(format!("bucket {bucket}: fast-tail bits {:#x}, recounted {fast_tail:#x}", head.fast_tail));
			}

			if fast_tail != 0 && fast_in_head as usize != HEAD_SLOTS {
				return Err(format!("bucket {bucket}: a fast object in the tail with {fast_in_head} fast in the head"));
			}

			if !self.has_chunks {
				census.overflowed += u64::from(head.aux[0] > 0);
			}
		}

		if self.has_chunks && census.chunks != u64::from(self.pool.live) {
			return Err(format!("{} chunks held in heads, pool says {}", census.chunks, self.pool.live));
		}

		for (bucket, want) in overflow.iter().enumerate().filter(|_| !self.has_chunks) {
			if u32::from(self.head(bucket).aux[0]) != *want {
				return Err(format!("bucket {bucket}: overflow {}, recounted {want}", self.head(bucket).aux[0]));
			}
		}

		if (fast, slow, in_tail) != (self.fast, self.slow, self.in_tail) {
			return Err(format!("counts (fast, slow, in tail) {:?}, recounted {:?}", (self.fast, self.slow, self.in_tail), (fast, slow, in_tail)));
		}

		Ok(census)
	}
}

/// What [`BucketTable::check`] counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BucketCensus {
	pub buckets: u64,
	/// Entries not in their home bucket.
	pub spilled: u64,
	/// The farthest an entry sits from its home, in buckets.
	pub max_steps: u64,
	/// Buckets with an overflow count.
	pub overflowed: u64,
	pub fast_in_tail: u64,
	pub slow_in_head: u64,
	/// Chunked tails: chunks held.
	pub chunks: u64,
}

impl<T, AH: Allocator, AT: Allocator> Drop for BucketTable<T, AH, AT> {
	fn drop(&mut self) {
		if self.buckets == 0 {
			// SAFETY: the pool's segments, from `at` (an emptied table keeps none).
			unsafe { self.pool.free_all(&self.at) };
			return;
		}

		for bucket in 0..self.buckets {
			// SAFETY: allocated heads; occupied slots hold items, dropped once.
			unsafe {
				let head = &mut *self.heads.as_ptr().add(bucket);
				let mut bits = !match_tags(head, 0) & ALL_MASK;

				while bits != 0 {
					let pos = bits.trailing_zeros() as usize;
					bits &= bits - 1;

					if pos < HEAD_SLOTS {
						head.slots[pos].item.assume_init_drop();
					} else if self.has_chunks {
						let i = pos - HEAD_SLOTS;
						(*self.pool.chunk(head.aux[i / CHUNK_SLOTS])).slots[i % CHUNK_SLOTS].item.assume_init_drop();
					} else {
						(*self.tails.as_ptr().add(bucket)).slots[pos - HEAD_SLOTS].item.assume_init_drop();
					}
				}
			}
		}

		let heads = Layout::array::<Head<T>>(self.buckets).expect("head array layout");
		let tails = Layout::array::<Tail<T>>(self.buckets).and_then(|l| l.align_to(64)).expect("tail array layout");

		// SAFETY: this table's arrays, items dropped.
		unsafe {
			self.ah.deallocate(self.heads.cast(), heads);
			if self.has_tails {
				self.at.deallocate(self.tails.cast(), tails);
			}

			self.pool.free_all(&self.at);
		}
	}
}

#[cfg(test)]
mod tests;
