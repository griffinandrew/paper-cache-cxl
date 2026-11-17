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

use core::{marker::PhantomData, mem::MaybeUninit, ptr::NonNull};

use allocator_api2::alloc::{Allocator, Layout};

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

#[repr(C, align(64))]
struct Chunk<T> {
	tags: [u16; SLOTS],
	/// Entries whose insert passed this chunk full (F14's outbound overflow
	/// count).
	overflow: u32,
	_pad: u32,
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

/// The smallest prime at least `n` (and at least [`MIN_CHUNKS`]).
pub fn next_prime(n: usize) -> usize {
	let mut n = n.max(MIN_CHUNKS);

	while !is_prime(n) {
		n += 1;
	}

	n
}

/// The slots of the chunk at `chunk` whose tag is `tag` (0: the free ones),
/// one bit each.
///
/// # Safety
/// `chunk` points to a chunk (its 32-byte header is read).
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn tag_bits<T>(chunk: *const Chunk<T>, tag: u16) -> u32 {
	use core::arch::x86_64::{__m128i, _mm_cmpeq_epi16, _mm_load_si128, _mm_movemask_epi8, _mm_set1_epi16};

	// SAFETY: SSE2 is baseline on x86_64; the header is 32 bytes at the
	// chunk's 64-byte-aligned start.
	unsafe {
		let header = chunk.cast::<__m128i>();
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
unsafe fn tag_bits<T>(chunk: *const Chunk<T>, tag: u16) -> u32 {
	// SAFETY: the caller's.
	let tags = unsafe { &(*chunk).tags };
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
pub struct F14Table<T, A: Allocator> {
	chunks: NonNull<Chunk<T>>,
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
	_own: PhantomData<T>,
}

// SAFETY: the table owns its items as a `Box<[T]>` would.
unsafe impl<T: Send, A: Allocator + Send> Send for F14Table<T, A> {}
// SAFETY: `&self` only reads.
unsafe impl<T: Sync, A: Allocator + Sync> Sync for F14Table<T, A> {}

impl<T: F14Item, A: Allocator> F14Table<T, A> {
	pub fn new_in(alloc: A) -> Self {
		const {
			assert!(core::mem::size_of::<T>() == 8, "a slot is an 8-byte handle");
			assert!(core::mem::size_of::<Chunk<T>>() == 128, "a chunk is two cache lines");
		};

		F14Table { chunks: NonNull::dangling(), n: 0, len: 0, alloc, grows: 0, shrinks: 0, resize_ns_total: 0, resize_ns_max: 0, peak_len: 0, _own: PhantomData }
	}

	#[inline]
	pub fn len(&self) -> usize {
		self.len
	}

	#[inline]
	pub fn is_empty(&self) -> bool {
		self.len == 0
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

		// A hit's slot is on the second line two times in three.
		prefetch(self.chunk_ptr(i).cast::<u8>().wrapping_add(64));

		for _ in 0..self.n {
			probe.chunks += 1;

			let chunk = self.chunk_ptr(i);
			// SAFETY: a chunk of the array.
			let mut bits = unsafe { tag_bits(chunk, tag) };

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
			if unsafe { (*chunk).overflow } == 0 {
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

		if self.n == 0 || self.len + 1 > self.n * MAX_FILL {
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
			// SAFETY: a chunk of the array.
			let free = unsafe { tag_bits(chunk, 0) };

			if free != 0 {
				let s = free.trailing_zeros() as usize;

				// SAFETY: a free slot of this table's array.
				unsafe {
					(*chunk).tags[s] = tag;
					(*chunk).slots[s].write(item);
				}

				return;
			}

			// SAFETY: as above.
			unsafe { (*chunk).overflow += 1 };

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
			// SAFETY: a chunk of the array, counted by this entry's insert.
			unsafe { (*self.chunk_ptr(j)).overflow -= 1 };

			if step == 0 {
				step = step_of(m, self.n);
			}
			j = next(j, step, self.n);
		}

		let chunk = self.chunk_ptr(i);
		// SAFETY: occupied; the tag is cleared, so it is read once.
		let item = unsafe {
			(*chunk).tags[s] = 0;
			(*chunk).slots[s].assume_init_read()
		};
		self.len -= 1;

		if self.n > SHRINK_FLOOR && self.len < self.n * SHRINK_BELOW {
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
		let (old, old_n) = (self.chunks, self.n);
		let mut items: Vec<T> = Vec::with_capacity(self.len);

		for i in 0..old_n {
			// SAFETY: a chunk of the old array.
			let chunk = unsafe { old.as_ptr().add(i) };
			let mut bits = FULL & !unsafe { tag_bits(chunk, 0) };

			while bits != 0 {
				let s = bits.trailing_zeros() as usize;
				bits &= bits - 1;
				// SAFETY: occupied; the old array is freed below, unread.
				items.push(unsafe { (*chunk).slots[s].assume_init_read() });
			}
		}

		if old_n != 0 {
			// SAFETY: allocated by `resize` with this layout; its items moved out.
			unsafe { self.alloc.deallocate(old.cast(), Self::layout(old_n)) };
		}

		let layout = Self::layout(n);
		let block = self.alloc.allocate_zeroed(layout).unwrap_or_else(|_| std::alloc::handle_alloc_error(layout));
		self.chunks = block.cast();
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

	/// Every entry.
	pub fn for_each(&self, mut f: impl FnMut(&T)) {
		for i in 0..self.n {
			let chunk = self.chunk_ptr(i);
			// SAFETY: a chunk of the array.
			let mut bits = FULL & !unsafe { tag_bits(chunk, 0) };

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
			let bits = FULL & !unsafe { tag_bits(chunk, 0) };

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
			let mut bits = FULL & !unsafe { tag_bits(chunk, 0) };

			while bits != 0 {
				let s = bits.trailing_zeros() as usize;
				bits &= bits - 1;

				// SAFETY: occupied; its tag is zeroed below, so it is dropped once.
				unsafe {
					f((*chunk).slots[s].assume_init_ref());
					(*chunk).slots[s].assume_init_drop();
				}
			}

			// SAFETY: as above.
			unsafe {
				(*chunk).tags = [0; SLOTS];
				(*chunk).overflow = 0;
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
			let mut bits = FULL & !unsafe { tag_bits(chunk, 0) };

			while bits != 0 {
				let s = bits.trailing_zeros() as usize;
				bits &= bits - 1;
				len += 1;

				// SAFETY: occupied.
				let key = hash(unsafe { (*chunk).slots[s].assume_init_ref() });
				let m = mix(key);

				// SAFETY: as above.
				if unsafe { (*chunk).tags[s] } != tag_of(m) {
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
			let have = unsafe { (*self.chunk_ptr(i)).overflow };

			if have != want {
				return Err(format!("chunk {i}: overflow count {have}, recounted {want}"));
			}
		}

		Ok(())
	}
}

impl<T, A: Allocator> Drop for F14Table<T, A> {
	fn drop(&mut self) {
		if self.n == 0 {
			return;
		}

		for i in 0..self.n {
			// SAFETY: a chunk of the array.
			let chunk = unsafe { self.chunks.as_ptr().add(i) };
			let mut bits = FULL & !unsafe { tag_bits(chunk, 0) };

			while bits != 0 {
				let s = bits.trailing_zeros() as usize;
				bits &= bits - 1;
				// SAFETY: occupied, dropped once.
				unsafe { (*chunk).slots[s].assume_init_drop() };
			}
		}

		// SAFETY: allocated by `resize` with this layout.
		unsafe { self.alloc.deallocate(self.chunks.cast(), Layout::array::<Chunk<T>>(self.n).expect("chunk array layout")) };
	}
}

#[cfg(test)]
mod tests;
