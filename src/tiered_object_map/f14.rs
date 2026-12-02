//! An F14-style chunked hash table of 8-byte handles that stores no hash
//! (`SplitConfig::f14`, `SPLIT_F14=1`): the split map's two tables, a row
//! following its object as with the hashbrown tables it replaces.
//!
//! A chunk is two cache lines: a 32-byte header of twelve 16-bit tags (0 =
//! empty) and an overflow count, then twelve 8-byte slots. A key's home chunk
//! is `fastrange` of 32 mixed hash bits over the chunk count, which is kept
//! prime so that a probe step from the hash (double hashing, as in F14)
//! reaches every chunk. An insert that finds its home full goes on by that
//! step and counts itself in each full chunk's overflow count; a lookup stops
//! at the first chunk whose count is 0. Removals take their counts back, so
//! the counts are exact.
//!
//! Nothing stores the hash: a tag match is confirmed by hashing the
//! candidate's key again (the caller's `hash`), and a resize rehashes every
//! entry from its item, prefetching [`RESIZE_AHEAD`] items ahead.
//!
//! Loads: a table grows when it would pass [`MAX_FILL`] of [`SLOTS`] entries
//! a chunk (10/12), by [`GROWTH`] (5/4, to about 2/3 full); below
//! [`SHRINK_BELOW`] a chunk (1/3) it shrinks to [`SHRINK_TO`] a chunk (2/3).
//! 16-bit tags make a false match (an item read, a CXL read in the slow table)
//! about 1 in 5,000 lookups at full load, where 8-bit ones would be 1 in 15.
//!
//! A mirrored table ([`F14Table::with_mirror`], `SPLIT_F14_DRAM_TAGS=1` for
//! the slow one) keeps an exact copy of every chunk's header (tags and
//! overflow count) in an array of its own, on the mirror's allocator (DRAM):
//! lookups read the copy, so a miss reads no CXL and a hit reads the CXL slot
//! and item only. Both copies are written together.

use core::{marker::PhantomData, mem::MaybeUninit, ptr::NonNull};

use allocator_api2::alloc::{Allocator, Global, Layout};

/// Slots a chunk holds.
pub const SLOTS: usize = 12;
/// Entries a chunk holds on average, at most, before the table grows.
pub const MAX_FILL: usize = 10;
/// A growth's factor.
pub const GROWTH: (usize, usize) = (5, 4);
/// Under this many entries a chunk on average the table shrinks, to
/// [`SHRINK_TO`] a chunk.
pub const SHRINK_BELOW: usize = 4;
pub const SHRINK_TO: usize = 8;
/// A table this small (chunks) is never shrunk.
const SHRINK_FLOOR: usize = 8;
const MIN_CHUNKS: usize = 2;
/// Entries a resize's rehash runs ahead of (their items' key lines
/// prefetched), so the item reads overlap.
pub const RESIZE_AHEAD: usize = 16;

const FULL: u32 = (1 << SLOTS) - 1;

/// What the table asks of an entry besides its hash: a prefetch of what the
/// rehash will read.
pub trait F14Item {
	#[inline]
	fn prefetch_key(&self) {}
}

/// A chunk's header: its tags (0 = free) and its overflow count: entries
/// whose insert passed this chunk full (F14's outbound overflow count).
#[repr(C, align(32))]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Header {
	tags: [u16; SLOTS],
	overflow: u32,
	_pad: u32,
}

const EMPTY: Header = Header { tags: [0; SLOTS], overflow: 0, _pad: 0 };

#[repr(C, align(64))]
struct Chunk<T> {
	header: Header,
	slots: [MaybeUninit<T>; SLOTS],
}

/// One lookup's cost: chunks read and tag matches that were another key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Probe {
	pub chunks: u32,
	pub false_tags: u32,
}

#[inline]
fn mix(hash: u64) -> u64 {
	let x = (hash ^ (hash >> 31)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
	x ^ (x >> 29)
}

#[inline]
fn tag_of(m: u64) -> u16 {
	let tag = m as u16;
	tag | u16::from(tag == 0)
}

#[inline]
fn home_of(m: u64, n: usize) -> usize {
	(((m >> 32) * n as u64) >> 32) as usize
}

/// The probe step: 1 to `n - 1`, so with `n` prime it reaches every chunk.
#[inline]
fn step_of(m: u64, n: usize) -> usize {
	1 + ((m >> 16) & 0xFFFF) as usize % (n - 1)
}

#[inline]
fn next(i: usize, step: usize, n: usize) -> usize {
	let i = i + step;
	if i >= n { i - n } else { i }
}

fn is_prime(n: usize) -> bool {
	if n < 4 {
		return n >= 2;
	}

	if n % 2 == 0 {
		return false;
	}

	let mut d = 3;

	while d * d <= n {
		if n % d == 0 {
			return false;
		}
		d += 2;
	}

	true
}

/// rf14: a chunk's bytes (two cache lines).
pub const CHUNK_BYTES: usize = 128;

/// rf14: `key`'s home chunk in a table of `n` chunks: its address is the array's plus `home * CHUNK_BYTES`.
#[inline]
pub fn home_chunk(key: u64, n: usize) -> usize {
	home_of(mix(key), n)
}

/// rf14: the largest prime at most `n` (0 below 2).
pub fn prev_prime(mut n: usize) -> usize {
	while n >= 2 {
		if is_prime(n) {
			return n;
		}

		n -= 1;
	}

	0
}

/// The smallest prime at least `n` (and at least [`MIN_CHUNKS`]).
pub fn next_prime(n: usize) -> usize {
	let mut n = n.max(MIN_CHUNKS);

	while !is_prime(n) {
		n += 1;
	}

	n
}

/// The slots of the header at `header` whose tag is `tag` (0: the free
/// ones), one bit each.
///
/// # Safety
/// `header` points to a header.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn tag_bits(header: *const Header, tag: u16) -> u32 {
	use core::arch::x86_64::{__m128i, _mm_cmpeq_epi16, _mm_load_si128, _mm_movemask_epi8, _mm_set1_epi16};

	// SAFETY: SSE2 is baseline on x86_64; a header is 32 bytes, 32-aligned.
	unsafe {
		let header = header.cast::<__m128i>();
		let needle = _mm_set1_epi16(tag as i16);
		let low = _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_load_si128(header), needle)) as u32;
		let high = _mm_movemask_epi8(_mm_cmpeq_epi16(_mm_load_si128(header.add(1)), needle)) as u32;

		// Two mask bits a tag; tags 8-11 are the high half's first four, the
		// rest is the overflow count.
		even_bits((low | (high << 16)) & 0x0055_5555)
	}
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
unsafe fn tag_bits(header: *const Header, tag: u16) -> u32 {
	// SAFETY: the caller's.
	let tags = unsafe { &(*header).tags };
	tags.iter().enumerate().fold(0, |bits, (i, &t)| bits | (u32::from(t == tag) << i))
}

/// Bits 0, 2, 4, ... of `x` packed into bits 0, 1, 2, ...
#[inline]
fn even_bits(x: u32) -> u32 {
	let mut x = x & 0x5555_5555;
	x = (x | (x >> 1)) & 0x3333_3333;
	x = (x | (x >> 2)) & 0x0F0F_0F0F;
	x = (x | (x >> 4)) & 0x00FF_00FF;
	(x | (x >> 8)) & 0x0000_FFFF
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

/// The table. `hash` arguments hash an entry's key as the caller's keys are
/// hashed; an entry is found by `key` when its hash is `key`.
pub struct F14Table<T, A: Allocator, M: Allocator = Global> {
	chunks: NonNull<Chunk<T>>,
	/// The headers' copy, if mirrored (`mirror_alloc`): `n` of them.
	mirror: NonNull<Header>,
	mirror_alloc: Option<M>,
	/// Chunks: 0 (nothing allocated) or a prime.
	n: usize,
	len: usize,
	alloc: A,
	/// Resizes (growths and shrinks), and the time they held the table: in
	/// all and the longest, nanoseconds (diagnostics).
	pub grows: u64,
	pub shrinks: u64,
	pub resize_ns_total: u64,
	pub resize_ns_max: u64,
	pub peak_len: usize,
	/// rf14: a fixed-size table (`fixed_in`): never grown or shrunk.
	fixed: bool,
	_own: PhantomData<T>,
}

// SAFETY: the table owns its items as a `Box<[T]>` would.
unsafe impl<T: Send, A: Allocator + Send, M: Allocator + Send> Send for F14Table<T, A, M> {}
// SAFETY: `&self` only reads.
unsafe impl<T: Sync, A: Allocator + Sync, M: Allocator + Sync> Sync for F14Table<T, A, M> {}

impl<T: F14Item, A: Allocator, M: Allocator> F14Table<T, A, M> {
	pub fn new_in(alloc: A) -> Self {
		const {
			assert!(core::mem::size_of::<T>() == 8, "a slot is an 8-byte handle");
			assert!(core::mem::size_of::<Chunk<T>>() == 128, "a chunk is two cache lines");
		};

		F14Table {
			chunks: NonNull::dangling(),
			mirror: NonNull::dangling(),
			mirror_alloc: None,
			n: 0,
			len: 0,
			alloc,
			grows: 0,
			shrinks: 0,
			resize_ns_total: 0,
			resize_ns_max: 0,
			peak_len: 0,
			fixed: false,
			_own: PhantomData,
		}
	}

	/// Keeps a copy of the chunk headers on `mirror` (chosen before the first
	/// insert): lookups read it instead of the chunks' own.
	pub fn with_mirror(mut self, mirror: M) -> Self {
		assert!(self.n == 0, "chosen before the first insert");
		self.mirror_alloc = Some(mirror);
		self
	}

	#[inline]
	pub fn mirrored(&self) -> bool {
		self.mirror_alloc.is_some()
	}

	fn mirror_layout(n: usize) -> Layout {
		Layout::array::<Header>(n).expect("header copy layout")
	}

	/// The header copy's layout, if one is allocated.
	pub fn mirror_array_layout(&self) -> Option<Layout> {
		(self.n != 0 && self.mirrored()).then(|| Self::mirror_layout(self.n))
	}

	#[inline]
	pub fn len(&self) -> usize {
		self.len
	}

	#[inline]
	pub fn is_empty(&self) -> bool {
		self.len == 0
	}

	/// rf14: a FIXED table of `n` chunks (a prime), allocated now and never grown or shrunk: its caller keeps it
	/// under [`MAX_FILL`] entries a chunk.
	pub fn fixed_in(n: usize, alloc: A) -> Self {
		assert!(is_prime(n), "a fixed table's chunk count is a prime");

		let mut table = Self::new_in(alloc);
		table.resize(n, &|_: &T| 0);
		table.fixed = true;

		table
	}

	/// rf14: whether the table is fixed-size (`fixed_in`).
	pub fn is_fixed(&self) -> bool {
		self.fixed
	}

	/// rf14: the chunk array's address (0 when none): fixed for a fixed table's life.
	pub fn base(&self) -> usize {
		if self.n == 0 { 0 } else { self.chunks.as_ptr() as usize }
	}

	#[inline]
	pub fn chunk_count(&self) -> usize {
		self.n
	}

	pub fn allocator(&self) -> &A {
		&self.alloc
	}

	fn layout(n: usize) -> Layout {
		Layout::array::<Chunk<T>>(n).expect("chunk array layout")
	}

	/// The chunk array's layout, if one is allocated.
	pub fn array_layout(&self) -> Option<Layout> {
		(self.n != 0).then(|| Self::layout(self.n))
	}

	#[inline]
	fn chunk_ptr(&self, i: usize) -> *mut Chunk<T> {
		debug_assert!(i < self.n);
		// SAFETY: in the array.
		unsafe { self.chunks.as_ptr().add(i) }
	}

	/// The header lookups read: the copy's if mirrored, else the chunk's.
	#[inline]
	fn head(&self, i: usize) -> *mut Header {
		debug_assert!(i < self.n);

		if self.mirror_alloc.is_some() {
			// SAFETY: in the copy.
			unsafe { self.mirror.as_ptr().add(i) }
		} else {
			// SAFETY: in the array.
			unsafe { &raw mut (*self.chunk_ptr(i)).header }
		}
	}

	/// Sets slot `s` of chunk `i`'s tag, in both headers.
	#[inline]
	fn set_tag(&mut self, i: usize, s: usize, tag: u16) {
		// SAFETY: chunk `i` of the array (and of the copy).
		unsafe {
			(*self.chunk_ptr(i)).header.tags[s] = tag;

			if self.mirror_alloc.is_some() {
				(*self.mirror.as_ptr().add(i)).tags[s] = tag;
			}
		}
	}

	/// Adds `delta` to chunk `i`'s overflow count, in both headers.
	#[inline]
	fn add_overflow(&mut self, i: usize, delta: i32) {
		// SAFETY: chunk `i` of the array (and of the copy).
		unsafe {
			let count = &mut (*self.chunk_ptr(i)).header.overflow;
			*count = count.wrapping_add_signed(delta);

			if self.mirror_alloc.is_some() {
				let count = &mut (*self.mirror.as_ptr().add(i)).overflow;
				*count = count.wrapping_add_signed(delta);
			}
		}
	}

	/// Starts loading the header `key`'s lookup reads first, if it is a
	/// mirrored one (a DRAM line; a chunk's own would be a CXL read the
	/// lookup may not need).
	#[inline]
	pub fn prefetch_home(&self, key: u64) {
		if self.n != 0 && self.mirror_alloc.is_some() {
			prefetch(self.head(home_of(mix(key), self.n)).cast());
		}
	}

	/// Where `key`'s entry is (chunk, slot), and what finding out cost.
	#[inline]
	fn locate(&self, key: u64, hash: &dyn Fn(&T) -> u64) -> (Option<(usize, usize)>, Probe) {
		let mut probe = Probe::default();

		if self.n == 0 {
			return (None, probe);
		}

		let m = mix(key);
		let tag = tag_of(m);
		let mut i = home_of(m, self.n);
		let mut step = 0;

		// A hit's slot is on the chunk's second line two times in three (a
		// mirrored table reads the slot only on a match).
		if self.mirror_alloc.is_none() {
			prefetch(self.chunk_ptr(i).cast::<u8>().wrapping_add(64));
		}

		for _ in 0..self.n {
			probe.chunks += 1;

			let chunk = self.chunk_ptr(i);
			let head = self.head(i);
			// SAFETY: a header of the table.
			let mut bits = unsafe { tag_bits(head, tag) };

			while bits != 0 {
				let s = bits.trailing_zeros() as usize;
				bits &= bits - 1;

				// SAFETY: a nonzero tag marks an occupied slot.
				let item = unsafe { (*chunk).slots[s].assume_init_ref() };

				if hash(item) == key {
					return (Some((i, s)), probe);
				}

				probe.false_tags += 1;
			}

			// SAFETY: as above.
			if unsafe { (*head).overflow } == 0 {
				break;
			}

			if step == 0 {
				step = step_of(m, self.n);
			}
			i = next(i, step, self.n);
		}

		(None, probe)
	}

	/// `key`'s entry, and the lookup's cost.
	#[inline]
	pub fn find(&self, key: u64, hash: &dyn Fn(&T) -> u64) -> (Option<&T>, Probe) {
		let (at, probe) = self.locate(key, hash);
		// SAFETY: an occupied slot.
		(at.map(|(i, s)| unsafe { (*self.chunk_ptr(i)).slots[s].assume_init_ref() }), probe)
	}

	#[inline]
	pub fn find_mut(&mut self, key: u64, hash: &dyn Fn(&T) -> u64) -> Option<&mut T> {
		let (at, _) = self.locate(key, hash);
		// SAFETY: an occupied slot; `&mut self` makes this the only borrow.
		at.map(|(i, s)| unsafe { (*self.chunk_ptr(i)).slots[s].assume_init_mut() })
	}

	/// Inserts `item`, whose key's hash is `key` and which the table does
	/// not hold.
	pub fn insert(&mut self, key: u64, item: T, hash: &dyn Fn(&T) -> u64) {
		debug_assert!(self.locate(key, hash).0.is_none(), "insert of a key the table holds");

		// rf14: a fixed table is never grown; its caller keeps it under MAX_FILL a chunk.
		debug_assert!(!self.fixed || self.len < self.n * MAX_FILL, "a fixed table filled past MAX_FILL a chunk");

		if !self.fixed && (self.n == 0 || self.len + 1 > self.n * MAX_FILL) {
			let target = (self.n * GROWTH.0).div_ceil(GROWTH.1).max((self.len + 1).div_ceil(SHRINK_TO));
			self.grows += 1;
			self.resize(next_prime(target), hash);
		}

		self.place(mix(key), item);
		self.len += 1;
		self.peak_len = self.peak_len.max(self.len);
	}

	/// Puts `item` (its hash mixed: `m`) in the first chunk with a free slot
	/// on its probe path, counting the full ones it passes. The table is under
	/// [`SLOTS`] a chunk, so with a prime chunk count one has a free slot.
	#[inline]
	fn place(&mut self, m: u64, item: T) {
		let tag = tag_of(m);
		let mut i = home_of(m, self.n);
		let mut step = 0;

		loop {
			let chunk = self.chunk_ptr(i);
			// SAFETY: a header of the table.
			let free = unsafe { tag_bits(self.head(i), 0) };

			if free != 0 {
				let s = free.trailing_zeros() as usize;

				// SAFETY: a free slot of this table's array.
				unsafe { (*chunk).slots[s].write(item) };
				self.set_tag(i, s, tag);

				return;
			}

			self.add_overflow(i, 1);

			if step == 0 {
				step = step_of(m, self.n);
			}
			i = next(i, step, self.n);
		}
	}

	/// Removes `key`'s entry; shrinks a sparse table.
	pub fn remove(&mut self, key: u64, hash: &dyn Fn(&T) -> u64) -> Option<T> {
		let (at, _) = self.locate(key, hash);
		let (i, s) = at?;

		// The full chunks its insert passed: each meets its chunk once in `n`
		// steps, so the walk from home ends at `i`.
		let m = mix(key);
		let mut j = home_of(m, self.n);
		let mut step = 0;

		while j != i {
			// Counted by this entry's insert.
			self.add_overflow(j, -1);

			if step == 0 {
				step = step_of(m, self.n);
			}
			j = next(j, step, self.n);
		}

		// SAFETY: occupied; the tag is cleared, so it is read once.
		let item = unsafe { (*self.chunk_ptr(i)).slots[s].assume_init_read() };
		self.set_tag(i, s, 0);
		self.len -= 1;

		// rf14: nor shrunk.
		if !self.fixed && self.n > SHRINK_FLOOR && self.len < self.n * SHRINK_BELOW {
			let target = next_prime(self.len.div_ceil(SHRINK_TO));

			if target < self.n {
				self.shrinks += 1;
				self.resize(target, hash);
			}
		}

		Some(item)
	}

	/// Re-places every entry in `n` chunks (a prime), rehashing each from its
	/// item with the item reads [`RESIZE_AHEAD`] apart.
	fn resize(&mut self, n: usize, hash: &dyn Fn(&T) -> u64) {
		debug_assert!(is_prime(n) && self.len < n * SLOTS);

		let started = std::time::Instant::now();
		let (old, old_n, old_mirror) = (self.chunks, self.n, self.mirror);
		let mut items: Vec<T> = Vec::with_capacity(self.len);

		for i in 0..old_n {
			// SAFETY: a chunk of the old array.
			let chunk = unsafe { old.as_ptr().add(i) };
			let mut bits = FULL & !unsafe { tag_bits(&raw const (*chunk).header, 0) };

			while bits != 0 {
				let s = bits.trailing_zeros() as usize;
				bits &= bits - 1;
				// SAFETY: occupied; the old array is freed below, unread.
				items.push(unsafe { (*chunk).slots[s].assume_init_read() });
			}
		}

		if old_n != 0 {
			// SAFETY: allocated by `resize` with these layouts; its items moved out.
			unsafe {
				self.alloc.deallocate(old.cast(), Self::layout(old_n));

				if let Some(mirror) = &self.mirror_alloc {
					mirror.deallocate(old_mirror.cast(), Self::mirror_layout(old_n));
				}
			}
		}

		let layout = Self::layout(n);
		let block = self.alloc.allocate_zeroed(layout).unwrap_or_else(|_| std::alloc::handle_alloc_error(layout));
		self.chunks = block.cast();

		if let Some(mirror) = &self.mirror_alloc {
			let layout = Self::mirror_layout(n);
			self.mirror = mirror.allocate_zeroed(layout).unwrap_or_else(|_| std::alloc::handle_alloc_error(layout)).cast();
		}

		self.n = n;

		for item in items.iter().take(RESIZE_AHEAD) {
			item.prefetch_key();
		}

		let count = items.len();
		let base = items.as_ptr();
		// SAFETY: each item is read out once below; the vector frees only its buffer.
		unsafe { items.set_len(0) };

		for j in 0..count {
			if j + RESIZE_AHEAD < count {
				// SAFETY: below `count`, not yet read out.
				unsafe { (*base.add(j + RESIZE_AHEAD)).prefetch_key() };
			}

			// SAFETY: below `count`, read out once.
			let item = unsafe { core::ptr::read(base.add(j)) };
			let m = mix(hash(&item));
			self.place(m, item);
		}

		drop(items);

		let ns = started.elapsed().as_nanos() as u64;
		self.resize_ns_total += ns;
		self.resize_ns_max = self.resize_ns_max.max(ns);
	}

	/// SCRATCH (bp-promoload, fx): a sample for sampled LRU/LFU (`crate::sampled`): up to `n` entries, handed
	/// to `f`, from chunk `start % chunks` on, at most `max_chunks` chunks; answers the entries handed over.
	/// Occupancy is read from the header copy when mirrored (DRAM), else from each chunk's own header.
	pub fn sample<'a>(&'a self, start: usize, n: usize, max_chunks: usize, mut f: impl FnMut(&'a T)) -> usize {
		if self.n == 0 || self.len == 0 {
			return 0;
		}

		let mut got = 0;
		let mut i = start % self.n;

		for _ in 0..self.n.min(max_chunks.max(1)) {
			// SAFETY: a header of the table.
			let mut bits = FULL & !unsafe { tag_bits(self.head(i), 0) };

			while bits != 0 && got < n {
				let s = bits.trailing_zeros() as usize;

				bits &= bits - 1;
				// SAFETY: occupied.
				f(unsafe { (*self.chunk_ptr(i)).slots[s].assume_init_ref() });
				got += 1;
			}

			if got >= n {
				break;
			}

			i += 1;

			if i == self.n {
				i = 0;
			}
		}

		got
	}

	/// Every entry.
	pub fn for_each(&self, mut f: impl FnMut(&T)) {
		for i in 0..self.n {
			let chunk = self.chunk_ptr(i);
			// SAFETY: a chunk of the array.
			let mut bits = FULL & !unsafe { tag_bits(&raw const (*chunk).header, 0) };

			while bits != 0 {
				let s = bits.trailing_zeros() as usize;
				bits &= bits - 1;
				// SAFETY: occupied.
				f(unsafe { (*chunk).slots[s].assume_init_ref() });
			}
		}
	}

	/// Some entry, if any.
	pub fn first(&self) -> Option<&T> {
		for i in 0..self.n {
			let chunk = self.chunk_ptr(i);
			// SAFETY: a chunk of the array.
			let bits = FULL & !unsafe { tag_bits(&raw const (*chunk).header, 0) };

			if bits != 0 {
				// SAFETY: occupied.
				return Some(unsafe { (*chunk).slots[bits.trailing_zeros() as usize].assume_init_ref() });
			}
		}

		None
	}

	/// Drops every entry after `f` sees it; keeps the allocation.
	pub fn clear_with(&mut self, mut f: impl FnMut(&T)) {
		for i in 0..self.n {
			let chunk = self.chunk_ptr(i);
			// SAFETY: a chunk of the array.
			let mut bits = FULL & !unsafe { tag_bits(&raw const (*chunk).header, 0) };

			while bits != 0 {
				let s = bits.trailing_zeros() as usize;
				bits &= bits - 1;

				// SAFETY: occupied; its tag is zeroed below, so it is dropped once.
				unsafe {
					f((*chunk).slots[s].assume_init_ref());
					(*chunk).slots[s].assume_init_drop();
				}
			}

			// SAFETY: as above (and the copy's header `i`).
			unsafe {
				(*chunk).header = EMPTY;

				if self.mirror_alloc.is_some() {
					*self.mirror.as_ptr().add(i) = EMPTY;
				}
			}
		}

		self.len = 0;
	}

	/// Checks every invariant: the count, the tags (each the entry's), the
	/// overflow counts (recounted from each entry's path) and that every entry
	/// is found by its key.
	pub fn check(&self, hash: &dyn Fn(&T) -> u64) -> Result<(), String> {
		if self.n == 0 {
			return if self.len == 0 { Ok(()) } else { Err(format!("{} entries, no chunks", self.len)) };
		}

		if !is_prime(self.n) {
			return Err(format!("{} chunks: not a prime", self.n));
		}

		let mut overflow = vec![0u32; self.n];
		let mut len = 0;

		for i in 0..self.n {
			let chunk = self.chunk_ptr(i);
			// SAFETY: a chunk of the array.
			let mut bits = FULL & !unsafe { tag_bits(&raw const (*chunk).header, 0) };

			while bits != 0 {
				let s = bits.trailing_zeros() as usize;
				bits &= bits - 1;
				len += 1;

				// SAFETY: occupied.
				let key = hash(unsafe { (*chunk).slots[s].assume_init_ref() });
				let m = mix(key);

				// SAFETY: as above.
				if unsafe { (*chunk).header.tags[s] } != tag_of(m) {
					return Err(format!("chunk {i} slot {s}: tag is not its entry's"));
				}

				let (mut j, mut steps) = (home_of(m, self.n), 0);
				let step = step_of(m, self.n);

				while j != i {
					overflow[j] += 1;
					j = next(j, step, self.n);
					steps += 1;

					if steps > self.n {
						return Err(format!("chunk {i} slot {s}: not on its probe path"));
					}
				}

				if self.locate(key, hash).0 != Some((i, s)) {
					return Err(format!("chunk {i} slot {s}: not found by its key"));
				}
			}
		}

		if len != self.len {
			return Err(format!("{} entries counted, {len} found", self.len));
		}

		for (i, &want) in overflow.iter().enumerate() {
			// SAFETY: a chunk of the array.
			let have = unsafe { (*self.chunk_ptr(i)).header.overflow };

			if have != want {
				return Err(format!("chunk {i}: overflow count {have}, recounted {want}"));
			}

			// SAFETY: as above, and the copy's header `i`.
			if self.mirror_alloc.is_some() && unsafe { *self.mirror.as_ptr().add(i) != (*self.chunk_ptr(i)).header } {
				return Err(format!("chunk {i}: the header copy differs"));
			}
		}

		Ok(())
	}
}

impl<T, A: Allocator, M: Allocator> Drop for F14Table<T, A, M> {
	fn drop(&mut self) {
		if self.n == 0 {
			return;
		}

		for i in 0..self.n {
			// SAFETY: a chunk of the array.
			let chunk = unsafe { self.chunks.as_ptr().add(i) };
			let mut bits = FULL & !unsafe { tag_bits(&raw const (*chunk).header, 0) };

			while bits != 0 {
				let s = bits.trailing_zeros() as usize;
				bits &= bits - 1;
				// SAFETY: occupied, dropped once.
				unsafe { (*chunk).slots[s].assume_init_drop() };
			}
		}

		// SAFETY: allocated by `resize` with these layouts.
		unsafe {
			self.alloc.deallocate(self.chunks.cast(), Layout::array::<Chunk<T>>(self.n).expect("chunk array layout"));

			if let Some(mirror) = &self.mirror_alloc {
				mirror.deallocate(self.mirror.cast(), Layout::array::<Header>(self.n).expect("header copy layout"));
			}
		}
	}
}

#[cfg(test)]
mod tests;
