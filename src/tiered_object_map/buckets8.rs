//! A two-choice bucket table of 8-byte handles that stores no hash
//! (`SplitConfig::bucket_slots`, `SPLIT_BUCKET_SLOTS=6` or `5`): one table
//! across both tiers, like [`super::buckets`] in two-choice mode with chunked
//! tails, but with 8-byte slots.
//!
//! A bucket is a 64-byte DRAM head -- a header of tags and the tail's chunk
//! id, then the head's slots -- and, taken when its first tail entry comes and
//! given back when its last goes, a 64-byte CXL tail chunk of 8 slots from a
//! pool of 64 KiB segments. Two shapes ([`Shape`]):
//!
//! - six head slots: a 16-byte header of 14 8-bit tags (6 head, 8 tail) and the
//!   chunk id;
//! - five head slots: a 24-byte header of 5 8-bit head tags, 8 16-bit tail tags
//!   and the chunk id. A false tail match costs a CXL chunk read and a CXL item
//!   read; with 8-bit tags about 4.7% of misses take one at these loads, with
//!   16-bit ones 0.02% (simulated).
//!
//! A key has two candidate buckets (fastrange of two mixed 32-bit hashes over
//! any bucket count); a fast entry goes to the one with more free head slots,
//! a slow one to the one with more free tail slots; a lookup reads both heads
//! (DRAM) before either tail (CXL), so a fast hit reads no CXL and a miss reads
//! CXL only on a tail tag match. Nothing stores the hash: a tag match is
//! confirmed by hashing the candidate's key again (the caller's `hash`), and a
//! resize rehashes every entry.
//!
//! Loads: the table grows by 5/4 (to a bucket count, not a power of two) when
//! fast entries would pass 3/4 of the head slots or slow ones 3/4 of the tail
//! slots, or when an entry finds both candidates full; it shrinks to 3/5 full
//! when both fall under 1/3.

use core::{marker::PhantomData, mem::MaybeUninit, ptr::NonNull};

use allocator_api2::alloc::{Allocator, Layout};

use super::{buckets::Placed, f14::F14Item};

/// Slots in a tail chunk (one 64-byte line).
pub const TAIL_SLOTS: usize = 8;
/// Loads (numerator, denominator) a table grows past, and shrinks under, and
/// shrinks to.
const GROW_AT: (usize, usize) = (3, 4);
const SHRINK_UNDER: (usize, usize) = (1, 3);
const SHRINK_TO: (usize, usize) = (3, 5);
/// A table this small (buckets) is never shrunk.
const SHRINK_FLOOR: usize = 16;
const MIN_BUCKETS: usize = 4;
/// Entries a resize's rehash runs ahead of (their items' key lines
/// prefetched).
const RESIZE_AHEAD: usize = 16;
/// Chunks per pool segment (64 KiB) and segments per pool: 16-bit chunk ids,
/// 0 meaning none.
const SEG_CHUNKS: usize = 1024;
const MAX_SEGS: usize = 64;
/// Where a header's tail tags start.
const TAIL_TAGS_AT: usize = 6;

/// A head's shape: its slots, and whether its tail tags are 16-bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
	pub head: usize,
	pub wide_tail_tags: bool,
}

impl Shape {
	pub const SIX: Shape = Shape { head: 6, wide_tail_tags: false };
	pub const FIVE: Shape = Shape { head: 5, wide_tail_tags: true };

	/// Where the head's slots start (after the header).
	#[inline]
	const fn slots_at(self) -> usize {
		64 - 8 * self.head
	}

	/// Where the tail's chunk id is.
	#[inline]
	const fn chunk_id_at(self) -> usize {
		if self.wide_tail_tags { TAIL_TAGS_AT + 2 * TAIL_SLOTS } else { TAIL_TAGS_AT + TAIL_SLOTS }
	}

	#[inline]
	const fn head_mask(self) -> u32 {
		(1 << self.head) - 1
	}
}

const _: () = {
	assert!(Shape::SIX.chunk_id_at() + 2 <= Shape::SIX.slots_at());
	assert!(Shape::FIVE.chunk_id_at() + 2 <= Shape::FIVE.slots_at());
};

#[repr(C, align(64))]
struct Line([u8; 64]);

#[repr(C, align(64))]
struct Chunk<T> {
	slots: [MaybeUninit<T>; TAIL_SLOTS],
}

/// An entry's place: its bucket, and a head slot (`pos < head`) or a tail
/// one (`pos - head`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loc {
	pub bucket: usize,
	pub pos: usize,
	head: usize,
}

impl Loc {
	#[inline]
	pub fn in_head(self) -> bool {
		self.pos < self.head
	}
}

/// One lookup's cost: tag matches that were another key, in heads (a DRAM
/// slot and item read) and tails (a CXL chunk and item read), and tails read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Probe {
	pub false_head: u32,
	pub false_tail: u32,
	pub tails: u32,
}

/// What [`BucketTable8::check`] counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Census {
	pub buckets: u64,
	pub chunks: u64,
	pub fast_in_tail: u64,
	pub slow_in_head: u64,
}

#[inline]
fn mix(hash: u64) -> u64 {
	let x = (hash ^ (hash >> 31)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
	x ^ (x >> 29)
}

#[inline]
fn range(bits: u64, n: usize) -> usize {
	((bits >> 32) * n as u64 >> 32) as usize
}

/// The key's two buckets (distinct when there are two).
#[inline]
fn candidates(m: u64, n: usize) -> (usize, usize) {
	let first = range(m, n);
	let mut second = range(mix(m ^ 0xA076_1D64_78BD_642F), n);

	if second == first {
		second = if first + 1 == n { 0 } else { first + 1 };
	}

	(first, second)
}

#[inline]
fn tag8(m: u64) -> u8 {
	let tag = (m >> 24) as u8;
	tag | u8::from(tag == 0)
}

#[inline]
fn tag16(m: u64) -> u16 {
	let tag = (m >> 16) as u16;
	tag | u16::from(tag == 0)
}

#[inline]
fn prefetch(p: *const u8) {
	#[cfg(target_arch = "x86_64")]
	// SAFETY: a prefetch never faults.
	unsafe {
		core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(p.cast());
	}

	#[cfg(not(target_arch = "x86_64"))]
	let _ = p;
}

/// The bytes of the 16 at `p` equal to `byte`, one bit each.
///
/// # Safety
/// 16 readable bytes at `p`.
#[inline]
unsafe fn match8(p: *const u8, byte: u8) -> u32 {
	#[cfg(target_arch = "x86_64")]
	// SAFETY: SSE2 is baseline on x86_64; the caller's bytes.
	unsafe {
		use core::arch::x86_64::{__m128i, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8};
		_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128(p.cast::<__m128i>()), _mm_set1_epi8(byte as i8))) as u32
	}

	#[cfg(not(target_arch = "x86_64"))]
	// SAFETY: the caller's bytes.
	unsafe {
		(0..16).fold(0, |bits, i| bits | (u32::from(*p.add(i) == byte) << i))
	}
}

/// The 8 16-bit words at `p` equal to `word`, one bit each.
///
/// # Safety
/// 16 readable bytes at `p`.
#[inline]
unsafe fn match16(p: *const u8, word: u16) -> u32 {
	#[cfg(target_arch = "x86_64")]
	// SAFETY: SSE2 is baseline on x86_64; the caller's bytes.
	unsafe {
		use core::arch::x86_64::{__m128i, _mm_cmpeq_epi16, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi16};
		let pairs = _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_loadu_si128(p.cast::<__m128i>()), _mm_set1_epi16(word as i16))) as u32;
		let mut x = pairs & 0x5555;
		x = (x | (x >> 1)) & 0x3333;
		x = (x | (x >> 2)) & 0x0F0F;
		(x | (x >> 4)) & 0x00FF
	}

	#[cfg(not(target_arch = "x86_64"))]
	// SAFETY: the caller's bytes.
	unsafe {
		(0..8).fold(0, |bits, i| bits | (u32::from(p.cast::<u16>().add(i).read_unaligned() == word) << i))
	}
}

/// The tail chunks: segments of the tails' allocator, ids handed out in order
/// and recycled. A chunk never moves while it is held.
struct Pool<T> {
	segs: [Option<NonNull<Chunk<T>>>; MAX_SEGS],
	next: u32,
	free: Vec<u16>,
	live: u32,
}

impl<T> Pool<T> {
	const fn new() -> Self {
		Pool { segs: [None; MAX_SEGS], next: 1, free: Vec::new(), live: 0 }
	}

	fn seg_layout() -> Layout {
		Layout::array::<Chunk<T>>(SEG_CHUNKS).expect("segment layout")
	}

	#[inline]
	fn chunk(&self, id: u16) -> *mut Chunk<T> {
		let id = id as usize;
		debug_assert!(id != 0 && self.segs[id / SEG_CHUNKS].is_some());
		// SAFETY: a held id's segment is allocated, the offset in it.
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

		*self = Pool::new();
	}
}

/// The table: heads on `AH` (DRAM), tail chunks on `AT` (the slow pool).
pub struct BucketTable8<T, AH: Allocator, AT: Allocator> {
	heads: NonNull<Line>,
	/// 0 (nothing allocated) or at least [`MIN_BUCKETS`].
	n: usize,
	shape: Shape,
	/// Entries by their item's tier.
	fast: usize,
	slow: usize,
	pool: Pool<T>,
	ah: AH,
	at: AT,
	/// Growths, shrinks, inserts that found both candidates full, and the
	/// time resizes held the table (in all, the longest: ns).
	pub grows: u64,
	pub shrinks: u64,
	pub place_failures: u64,
	pub resize_ns_total: u64,
	pub resize_ns_max: u64,
	pub fast_peak: usize,
	pub slow_peak: usize,
	_own: PhantomData<T>,
}

// SAFETY: the table owns its items as a `Box<[T]>` would.
unsafe impl<T: Send, AH: Allocator + Send, AT: Allocator + Send> Send for BucketTable8<T, AH, AT> {}
// SAFETY: `&self` only reads.
unsafe impl<T: Sync, AH: Allocator + Sync, AT: Allocator + Sync> Sync for BucketTable8<T, AH, AT> {}

impl<T: Placed + F14Item, AH: Allocator, AT: Allocator> BucketTable8<T, AH, AT> {
	pub fn new_in(shape: Shape, ah: AH, at: AT) -> Self {
		const { assert!(core::mem::size_of::<T>() == 8, "a slot is an 8-byte handle") };
		assert!(shape == Shape::SIX || shape == Shape::FIVE, "a head is six slots with 8-bit tags or five with 16-bit tail tags");

		BucketTable8 {
			heads: NonNull::dangling(),
			n: 0,
			shape,
			fast: 0,
			slow: 0,
			pool: Pool::new(),
			ah,
			at,
			grows: 0,
			shrinks: 0,
			place_failures: 0,
			resize_ns_total: 0,
			resize_ns_max: 0,
			fast_peak: 0,
			slow_peak: 0,
			_own: PhantomData,
		}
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
		self.n
	}

	#[inline]
	pub fn shape(&self) -> Shape {
		self.shape
	}

	/// Entries by tier: (fast, slow).
	pub fn tier_counts(&self) -> (usize, usize) {
		(self.fast, self.slow)
	}

	fn head_layout(n: usize) -> Layout {
		Layout::array::<Line>(n).expect("head array layout")
	}

	/// The heads' layout, if allocated.
	pub fn head_array_layout(&self) -> Option<Layout> {
		(self.n != 0).then(|| Self::head_layout(self.n))
	}

	/// Chunks held, and the pool's segments with their layout.
	pub fn chunk_census(&self) -> (u64, u64, Layout) {
		(u64::from(self.pool.live), self.pool.segments() as u64, Pool::<T>::seg_layout())
	}

	#[inline]
	fn line(&self, bucket: usize) -> *mut u8 {
		debug_assert!(bucket < self.n);
		// SAFETY: in the array.
		unsafe { self.heads.as_ptr().add(bucket).cast() }
	}

	#[inline]
	fn chunk_id(&self, bucket: usize) -> u16 {
		// SAFETY: the header's chunk id, 2-aligned in the head.
		unsafe { self.line(bucket).add(self.shape.chunk_id_at()).cast::<u16>().read() }
	}

	#[inline]
	fn set_chunk_id(&mut self, bucket: usize, id: u16) {
		// SAFETY: as above.
		unsafe { self.line(bucket).add(self.shape.chunk_id_at()).cast::<u16>().write(id) };
	}

	/// The head slots whose tag is `tag` (0: the free ones), one bit each.
	#[inline]
	fn head_bits(&self, bucket: usize, tag: u8) -> u32 {
		// SAFETY: a 64-byte head.
		unsafe { match8(self.line(bucket), tag) & self.shape.head_mask() }
	}

	/// The tail slots whose tag is `tag` (0: the free ones), one bit each.
	#[inline]
	fn tail_bits(&self, bucket: usize, m_tag8: u8, m_tag16: u16) -> u32 {
		// SAFETY: a 64-byte head; the tail tags are 8 or 16 bytes from byte 6.
		unsafe {
			if self.shape.wide_tail_tags {
				match16(self.line(bucket).add(TAIL_TAGS_AT), m_tag16)
			} else {
				(match8(self.line(bucket), m_tag8) >> TAIL_TAGS_AT) & 0xFF
			}
		}
	}

	#[inline]
	fn head_free(&self, bucket: usize) -> u32 {
		self.head_bits(bucket, 0)
	}

	#[inline]
	fn tail_free(&self, bucket: usize) -> u32 {
		self.tail_bits(bucket, 0, 0)
	}

	/// Writes the tag of the entry at `loc` (0: free).
	#[inline]
	fn set_tag(&mut self, loc: Loc, m: u64, free: bool) {
		let line = self.line(loc.bucket);

		// SAFETY: a tag byte or word of this head.
		unsafe {
			if loc.in_head() {
				*line.add(loc.pos) = if free { 0 } else { tag8(m) };
			} else if self.shape.wide_tail_tags {
				line.add(TAIL_TAGS_AT + 2 * (loc.pos - self.shape.head)).cast::<u16>().write(if free { 0 } else { tag16(m) });
			} else {
				*line.add(TAIL_TAGS_AT + loc.pos - self.shape.head) = if free { 0 } else { tag8(m) };
			}
		}
	}

	#[inline]
	fn slot_ptr(&self, loc: Loc) -> *mut MaybeUninit<T> {
		if loc.in_head() {
			// SAFETY: a head slot of this head.
			unsafe { self.line(loc.bucket).add(self.shape.slots_at() + 8 * loc.pos).cast() }
		} else {
			let id = self.chunk_id(loc.bucket);
			// SAFETY: an occupied or about-to-be-written tail slot's chunk is held.
			unsafe { (&raw mut (*self.pool.chunk(id)).slots[loc.pos - self.shape.head]).cast() }
		}
	}

	#[inline]
	pub fn get(&self, loc: Loc) -> &T {
		// SAFETY: an occupied slot.
		unsafe { (*self.slot_ptr(loc)).assume_init_ref() }
	}

	#[inline]
	pub fn get_mut(&mut self, loc: Loc) -> &mut T {
		// SAFETY: as above; `&mut self`.
		unsafe { (*self.slot_ptr(loc)).assume_init_mut() }
	}

	#[inline]
	pub fn item_ptr(&self, loc: Loc) -> NonNull<T> {
		// SAFETY: a slot pointer is never null.
		unsafe { NonNull::new_unchecked(self.slot_ptr(loc).cast()) }
	}

	#[inline]
	fn loc(&self, bucket: usize, pos: usize) -> Loc {
		Loc { bucket, pos, head: self.shape.head }
	}

	/// Where `key`'s entry is, with the lookup's cost: both heads first, then
	/// the tails. `MARK`: the GET stage marks (heads, then tails).
	#[inline]
	pub fn probe<const MARK: bool>(&self, key: u64, hash: &dyn Fn(&T) -> u64) -> (Option<Loc>, Probe) {
		let mut probe = Probe::default();

		if self.n == 0 {
			return (None, probe);
		}

		let m = mix(key);
		let (first, second) = candidates(m, self.n);
		prefetch(self.line(second));
		let (t8, t16) = (tag8(m), tag16(m));

		for bucket in [first, second] {
			let mut bits = self.head_bits(bucket, t8);

			while bits != 0 {
				let pos = bits.trailing_zeros() as usize;
				bits &= bits - 1;
				let loc = self.loc(bucket, pos);

				if hash(self.get(loc)) == key {
					#[cfg(feature = "get_stages")]
					if MARK {
						crate::get_stages::mark(crate::get_stages::FAST_PROBE);
					}

					return (Some(loc), probe);
				}

				probe.false_head += 1;
			}
		}

		#[cfg(feature = "get_stages")]
		if MARK {
			crate::get_stages::mark(crate::get_stages::FAST_PROBE);
		}

		for bucket in [first, second] {
			let mut bits = self.tail_bits(bucket, t8, t16);

			if bits != 0 {
				probe.tails += 1;
			}

			while bits != 0 {
				let pos = self.shape.head + bits.trailing_zeros() as usize;
				bits &= bits - 1;
				let loc = self.loc(bucket, pos);

				if hash(self.get(loc)) == key {
					#[cfg(feature = "get_stages")]
					if MARK {
						crate::get_stages::mark(crate::get_stages::SLOW_PROBE);
					}

					return (Some(loc), probe);
				}

				probe.false_tail += 1;
			}
		}

		#[cfg(feature = "get_stages")]
		if MARK {
			crate::get_stages::mark(crate::get_stages::SLOW_PROBE);
		}

		(None, probe)
	}

	#[inline]
	pub fn find(&self, key: u64, hash: &dyn Fn(&T) -> u64) -> Option<Loc> {
		self.probe::<false>(key, hash).0
	}

	/// A free slot for an entry of `fast`'s tier among its candidates: a fast
	/// one's head with more free slots, else a tail; a slow one's tail with
	/// more free slots, else a head.
	fn choose(&self, m: u64, fast: bool) -> Option<Loc> {
		let (first, second) = candidates(m, self.n);
		let room = |bucket: usize| (self.head_free(bucket).count_ones(), self.tail_free(bucket).count_ones());
		let ((h1, t1), (h2, t2)) = (room(first), room(second));
		let head = |bucket: usize| self.loc(bucket, self.head_free(bucket).trailing_zeros() as usize);
		let tail = |bucket: usize| self.loc(bucket, self.shape.head + self.tail_free(bucket).trailing_zeros() as usize);

		if fast {
			if h1 > 0 || h2 > 0 {
				return Some(if h2 > h1 || (h2 == h1 && t2 > t1) { head(second) } else { head(first) });
			}
			if t1 > 0 || t2 > 0 {
				return Some(if t2 > t1 { tail(second) } else { tail(first) });
			}
		} else {
			if t1 > 0 || t2 > 0 {
				return Some(if t2 > t1 { tail(second) } else { tail(first) });
			}
			if h1 > 0 || h2 > 0 {
				return Some(if h2 > h1 { head(second) } else { head(first) });
			}
		}

		None
	}

	/// Writes `item` (its hash mixed: `m`) into free `loc`, taking the tail's
	/// chunk if it has none.
	#[inline]
	fn write(&mut self, loc: Loc, m: u64, item: T) {
		if !loc.in_head() && self.chunk_id(loc.bucket) == 0 {
			let id = self.pool.alloc(&self.at);
			self.set_chunk_id(loc.bucket, id);
		}

		// SAFETY: a free slot of this table.
		unsafe { (*self.slot_ptr(loc)).write(item) };
		self.set_tag(loc, m, false);
	}

	/// Takes the item out of occupied `loc`, giving its tail's chunk back if
	/// that empties it.
	#[inline]
	fn take(&mut self, loc: Loc) -> T {
		// SAFETY: occupied; its tag is cleared, so it is read once.
		let item = unsafe { (*self.slot_ptr(loc)).assume_init_read() };
		self.set_tag(loc, 0, true);

		if !loc.in_head() && self.tail_free(loc.bucket) == 0xFF {
			let id = self.chunk_id(loc.bucket);
			self.set_chunk_id(loc.bucket, 0);
			self.pool.release(id);
		}

		item
	}

	/// The fewest buckets holding `fast` and `slow` entries at `fill` of the
	/// head and tail slots.
	fn needed(&self, fast: usize, slow: usize, fill: (usize, usize)) -> usize {
		let by_head = (fast * fill.1).div_ceil(self.shape.head * fill.0);
		let by_tail = (slow * fill.1).div_ceil(TAIL_SLOTS * fill.0);
		by_head.max(by_tail).max(MIN_BUCKETS)
	}

	fn over(&self, fast: usize, slow: usize) -> bool {
		fast * GROW_AT.1 > self.n * self.shape.head * GROW_AT.0 || slow * GROW_AT.1 > self.n * TAIL_SLOTS * GROW_AT.0
	}

	/// Inserts `item`, whose key's hash is `key` and which the table does
	/// not hold.
	pub fn insert_new(&mut self, key: u64, item: T, hash: &dyn Fn(&T) -> u64) -> Loc {
		debug_assert!(self.find(key, hash).is_none(), "insert of a key the table holds");
		let fast = item.is_fast();
		let (f, s) = (self.fast + usize::from(fast), self.slow + usize::from(!fast));

		if self.n == 0 || self.over(f, s) {
			self.grows += 1;
			let target = (self.n * 5).div_ceil(4).max(self.needed(f, s, SHRINK_TO));
			self.resize(target, hash);
		}

		let m = mix(key);
		let loc = loop {
			match self.choose(m, fast) {
				Some(loc) => break loc,
				None => {
					self.place_failures += 1;
					self.grows += 1;
					self.resize((self.n * 5).div_ceil(4), hash);
				},
			}
		};

		self.write(loc, m, item);

		if fast {
			self.fast += 1;
		} else {
			self.slow += 1;
		}
		self.fast_peak = self.fast_peak.max(self.fast);
		self.slow_peak = self.slow_peak.max(self.slow);

		loc
	}

	/// After the item at `loc` changed tier from `was_fast`: a fast one moves
	/// to a free head slot (its bucket's, else its other candidate's), a slow
	/// one to a free tail slot; it stays where it is if there is none.
	/// Whether it moved.
	pub fn retier(&mut self, loc: Loc, was_fast: bool, hash: &dyn Fn(&T) -> u64) -> bool {
		let fast = self.get(loc).is_fast();

		match (was_fast, fast) {
			(false, true) => {
				self.slow -= 1;
				self.fast += 1;
			},
			(true, false) => {
				self.fast -= 1;
				self.slow += 1;
			},
			_ => return false,
		}

		self.fast_peak = self.fast_peak.max(self.fast);
		self.slow_peak = self.slow_peak.max(self.slow);

		if fast == loc.in_head() {
			return false;
		}

		let key = hash(self.get(loc));
		let m = mix(key);
		let (first, second) = candidates(m, self.n);
		let target = [loc.bucket, if loc.bucket == first { second } else { first }].into_iter().find_map(|bucket| {
			let free = if fast { self.head_free(bucket) } else { self.tail_free(bucket) };
			(free != 0).then(|| self.loc(bucket, free.trailing_zeros() as usize + if fast { 0 } else { self.shape.head }))
		});

		let Some(to) = target else { return false };
		let item = self.take(loc);
		self.write(to, m, item);

		// A demotion freed a head slot: a fast entry waiting in its bucket's
		// tail takes it (the tail's line is the one just written, or near).
		if !fast {
			self.pull_up(loc.bucket);
		}

		true
	}

	/// The 8-bit head tag of the entry in tail place `loc`: its tail tag's
	/// (the wide one's high byte; both are of the same hash bits).
	#[inline]
	fn tail_tag8(&self, loc: Loc) -> u8 {
		let line = self.line(loc.bucket);
		let j = loc.pos - self.shape.head;

		// SAFETY: a tail tag of this head.
		unsafe {
			if self.shape.wide_tail_tags {
				let tag = (line.add(TAIL_TAGS_AT + 2 * j).cast::<u16>().read() >> 8) as u8;
				tag | u8::from(tag == 0)
			} else {
				*line.add(TAIL_TAGS_AT + j)
			}
		}
	}

	/// `bucket` has a free head slot: the first fast entry of its tail moves
	/// into it.
	fn pull_up(&mut self, bucket: usize) {
		let free = self.head_free(bucket);
		let tail = 0xFF & !self.tail_free(bucket);

		if free == 0 || tail == 0 {
			return;
		}

		for j in 0..TAIL_SLOTS {
			if tail & (1 << j) == 0 {
				continue;
			}

			let from = self.loc(bucket, self.shape.head + j);

			if self.get(from).is_fast() {
				let tag = self.tail_tag8(from);
				let item = self.take(from);
				let to = self.loc(bucket, free.trailing_zeros() as usize);

				// SAFETY: a free head slot and its tag byte.
				unsafe {
					(*self.slot_ptr(to)).write(item);
					*self.line(bucket).add(to.pos) = tag;
				}

				return;
			}
		}
	}

	/// Removes the entry at occupied `loc`; shrinks a sparse table.
	pub fn remove_at(&mut self, loc: Loc, hash: &dyn Fn(&T) -> u64) -> T {
		let item = self.take(loc);

		if item.is_fast() {
			self.fast -= 1;
		} else {
			self.slow -= 1;
		}

		if self.n > SHRINK_FLOOR
			&& self.fast * SHRINK_UNDER.1 < self.n * self.shape.head * SHRINK_UNDER.0
			&& self.slow * SHRINK_UNDER.1 < self.n * TAIL_SLOTS * SHRINK_UNDER.0
		{
			let target = self.needed(self.fast, self.slow, SHRINK_TO);

			if target < self.n {
				self.shrinks += 1;
				self.resize(target, hash);
			}
		}

		item
	}

	/// Every occupied place of bucket `bucket`.
	fn occupied(&self, bucket: usize) -> impl Iterator<Item = Loc> + '_ {
		let head = self.shape.head_mask() & !self.head_free(bucket);
		let tail = 0xFF & !self.tail_free(bucket);
		let bits = u64::from(head) | (u64::from(tail) << self.shape.head);

		(0..self.shape.head + TAIL_SLOTS).filter(move |pos| bits & (1 << pos) != 0).map(move |pos| self.loc(bucket, pos))
	}

	/// Re-places every entry in `n` buckets, rehashing each from its item (the
	/// item reads [`RESIZE_AHEAD`] apart); more buckets if one does not fit.
	fn resize(&mut self, n: usize, hash: &dyn Fn(&T) -> u64) {
		let started = std::time::Instant::now();
		let mut items: Vec<T> = Vec::with_capacity(self.len());

		for bucket in 0..self.n {
			let places: Vec<Loc> = self.occupied(bucket).collect();

			for loc in places {
				// SAFETY: occupied; the old arrays are freed below, unread.
				items.push(unsafe { (*self.slot_ptr(loc)).assume_init_read() });
			}
		}

		if self.n != 0 {
			// SAFETY: allocated by `resize` with this layout and from `at`; their items moved out.
			unsafe {
				self.ah.deallocate(self.heads.cast(), Self::head_layout(self.n));
				self.pool.free_all(&self.at);
			}
		}

		let count = items.len();
		let hashes: Vec<u64> = {
			let mut hashes = Vec::with_capacity(count);

			for item in items.iter().take(RESIZE_AHEAD) {
				item.prefetch_key();
			}

			for j in 0..count {
				if j + RESIZE_AHEAD < count {
					items[j + RESIZE_AHEAD].prefetch_key();
				}
				hashes.push(mix(hash(&items[j])));
			}

			hashes
		};

		let mut n = n.max(MIN_BUCKETS);

		'attempt: loop {
			let layout = Self::head_layout(n);
			self.heads = self.ah.allocate_zeroed(layout).unwrap_or_else(|_| std::alloc::handle_alloc_error(layout)).cast();
			self.n = n;

			for j in 0..count {
				match self.choose(hashes[j], items[j].is_fast()) {
					Some(loc) => {
						// SAFETY: a free slot; the item is copied, its original
						// forgotten if this attempt completes.
						let item = unsafe { core::ptr::read(&items[j]) };
						self.write(loc, hashes[j], item);
					},
					None => {
						// Forget the copies placed so far: the vector still owns them.
						for bucket in 0..self.n {
							let places: Vec<Loc> = self.occupied(bucket).collect();

							for loc in places {
								// SAFETY: a copy placed above.
								core::mem::forget(unsafe { (*self.slot_ptr(loc)).assume_init_read() });
							}
						}

						// SAFETY: allocated above, holding copies only.
						unsafe {
							self.ah.deallocate(self.heads.cast(), Self::head_layout(self.n));
							self.pool.free_all(&self.at);
						}

						self.place_failures += 1;
						n = (n * 5).div_ceil(4);
						continue 'attempt;
					},
				}
			}

			break;
		}

		// Every item now lives in the new arrays.
		// SAFETY: each was copied out exactly once above.
		unsafe { items.set_len(0) };

		let ns = started.elapsed().as_nanos() as u64;
		self.resize_ns_total += ns;
		self.resize_ns_max = self.resize_ns_max.max(ns);
	}

	/// Every entry, and whether it is in a head.
	pub fn for_each(&self, mut f: impl FnMut(&T, bool)) {
		for bucket in 0..self.n {
			for loc in self.occupied(bucket) {
				f(self.get(loc), loc.in_head());
			}
		}
	}

	/// Some entry, if any.
	pub fn first(&self) -> Option<&T> {
		(0..self.n).find_map(|bucket| self.occupied(bucket).next().map(|loc| self.get(loc)))
	}

	/// Entries by place: (heads, tails).
	pub fn location_lens(&self) -> (usize, usize) {
		let mut lens = (0, 0);

		for bucket in 0..self.n {
			lens.0 += (self.shape.head_mask() & !self.head_free(bucket)).count_ones() as usize;
			lens.1 += (0xFF & !self.tail_free(bucket)).count_ones() as usize;
		}

		lens
	}

	/// Drops every entry after `f` sees it; frees the tail chunks, keeps the heads.
	pub fn clear_with(&mut self, mut f: impl FnMut(&T)) {
		for bucket in 0..self.n {
			let places: Vec<Loc> = self.occupied(bucket).collect();

			for loc in places {
				f(self.get(loc));
				drop(self.take(loc));
			}
		}

		self.fast = 0;
		self.slow = 0;
	}

	/// Checks every invariant: counts, tags (each its entry's), chunk ids and
	/// the pool, and that every entry is found by its key.
	pub fn check(&self, hash: &dyn Fn(&T) -> u64) -> Result<Census, String> {
		let mut census = Census { buckets: self.n as u64, ..Census::default() };

		if self.n == 0 {
			return if self.len() == 0 { Ok(census) } else { Err(format!("{} entries, no buckets", self.len())) };
		}

		let (mut fast, mut slow) = (0, 0);
		let mut ids = std::collections::HashSet::new();

		for bucket in 0..self.n {
			let id = self.chunk_id(bucket);
			let tail = 0xFF & !self.tail_free(bucket);

			if (id != 0) != (tail != 0) {
				return Err(format!("bucket {bucket}: chunk {id} for tail bits {tail:#x}"));
			}

			if id != 0 {
				census.chunks += 1;

				if !ids.insert(id) {
					return Err(format!("bucket {bucket}: chunk {id} held twice"));
				}
			}

			for loc in self.occupied(bucket) {
				let item = self.get(loc);
				let key = hash(item);
				let m = mix(key);
				let (first, second) = candidates(m, self.n);

				if bucket != first && bucket != second {
					return Err(format!("bucket {bucket}: an entry of buckets {first} and {second}"));
				}

				let line = self.line(bucket);
				// SAFETY: the tag of `loc` in this head.
				let tag_ok = unsafe {
					if loc.in_head() {
						*line.add(loc.pos) == tag8(m)
					} else if self.shape.wide_tail_tags {
						line.add(TAIL_TAGS_AT + 2 * (loc.pos - self.shape.head)).cast::<u16>().read() == tag16(m)
					} else {
						*line.add(TAIL_TAGS_AT + loc.pos - self.shape.head) == tag8(m)
					}
				};

				if !tag_ok {
					return Err(format!("bucket {bucket} pos {}: tag is not its entry's", loc.pos));
				}

				if self.find(key, hash) != Some(loc) {
					return Err(format!("bucket {bucket} pos {}: not found by its key", loc.pos));
				}

				match (item.is_fast(), loc.in_head()) {
					(true, true) => fast += 1,
					(true, false) => {
						fast += 1;
						census.fast_in_tail += 1;
					},
					(false, true) => {
						slow += 1;
						census.slow_in_head += 1;
					},
					(false, false) => slow += 1,
				}
			}
		}

		if (fast, slow) != (self.fast, self.slow) {
			return Err(format!("counts (fast, slow) {:?}, recounted {:?}", (self.fast, self.slow), (fast, slow)));
		}

		if census.chunks != u64::from(self.pool.live) {
			return Err(format!("{} chunks held in heads, pool says {}", census.chunks, self.pool.live));
		}

		Ok(census)
	}
}

impl<T, AH: Allocator, AT: Allocator> Drop for BucketTable8<T, AH, AT> {
	fn drop(&mut self) {
		if self.n == 0 {
			return;
		}

		let shape = self.shape;

		for bucket in 0..self.n {
			// SAFETY: a head of the array.
			let line = unsafe { self.heads.as_ptr().add(bucket).cast::<u8>() };
			// SAFETY: as in `head_bits` / `tail_bits`.
			let head = shape.head_mask() & !unsafe { match8(line, 0) };
			let tail = 0xFF
				& !unsafe { if shape.wide_tail_tags { match16(line.add(TAIL_TAGS_AT), 0) } else { (match8(line, 0) >> TAIL_TAGS_AT) & 0xFF } };

			for pos in 0..shape.head {
				if head & (1 << pos) != 0 {
					// SAFETY: an occupied head slot, dropped once.
					unsafe { (*line.add(shape.slots_at() + 8 * pos).cast::<MaybeUninit<T>>()).assume_init_drop() };
				}
			}

			if tail != 0 {
				// SAFETY: the chunk id; a held chunk.
				let id = unsafe { line.add(shape.chunk_id_at()).cast::<u16>().read() };
				let chunk = self.pool.chunk(id);

				for pos in 0..TAIL_SLOTS {
					if tail & (1 << pos) != 0 {
						// SAFETY: an occupied tail slot, dropped once.
						unsafe { (*chunk).slots[pos].assume_init_drop() };
					}
				}
			}
		}

		// SAFETY: allocated by `resize` with this layout and from `at`.
		unsafe {
			self.ah.deallocate(self.heads.cast(), Layout::array::<Line>(self.n).expect("head array layout"));
			self.pool.free_all(&self.at);
		}
	}
}

#[cfg(test)]
mod tests;
