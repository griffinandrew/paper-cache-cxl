//! The F14 table against a `std` map: random inserts, overwrites, removals
//! and lookups through growths and shrinks, every invariant rechecked as it
//! goes; and the identity check that a false tag match is.

use std::{
	collections::HashMap,
	sync::{
		Arc,
		atomic::{AtomicI64, Ordering},
	},
};

use allocator_api2::alloc::Global;

use super::*;

/// A test item: an 8-byte handle to its key, a value and a live-item counter
/// (a leak or a double drop shows in it).
struct Item(Box<Inner>);

struct Inner {
	key: u64,
	value: u64,
	live: Arc<AtomicI64>,
}

impl Item {
	fn new(key: u64, value: u64, live: &Arc<AtomicI64>) -> Self {
		live.fetch_add(1, Ordering::Relaxed);
		Item(Box::new(Inner { key, value, live: live.clone() }))
	}
}

impl Drop for Inner {
	fn drop(&mut self) {
		self.live.fetch_sub(1, Ordering::Relaxed);
	}
}

impl F14Item for Item {}

/// The keys are their own hashes.
fn key_of(item: &Item) -> u64 {
	item.0.key
}

type Table = F14Table<Item, Global>;

struct Rng(u64);

impl Rng {
	fn next(&mut self) -> u64 {
		self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
		let mut z = self.0;
		z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
		z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
		z ^ (z >> 31)
	}

	fn below(&mut self, n: u64) -> u64 {
		self.next() % n
	}
}

#[test]
fn the_table_matches_a_map() {
	for seed in 1..=6u64 {
		let live = Arc::new(AtomicI64::new(0));
		let mut rng = Rng(seed);
		// Even seeds keep a copy of the headers (rechecked by `check`).
		let mut table = if seed % 2 == 0 { Table::new_in(Global).with_mirror(Global) } else { Table::new_in(Global) };
		let mut model: HashMap<u64, u64> = HashMap::new();
		let keyspace = [500usize, 5_000, 40_000][seed as usize % 3];
		let keys: Vec<u64> = (0..keyspace).map(|_| rng.next()).collect();

		for op in 0..120_000 {
			let key = keys[rng.below(keys.len() as u64) as usize];

			match rng.below(10) {
				// insert or overwrite
				0..=4 => {
					let value = rng.next();

					match table.find_mut(key, &key_of) {
						Some(item) => {
							assert!(model.contains_key(&key));
							*item = Item::new(key, value, &live);
						},
						None => {
							assert!(!model.contains_key(&key));
							table.insert(key, Item::new(key, value, &live), &key_of);
						},
					}

					model.insert(key, value);
				},
				5..=7 => {
					let got = table.remove(key, &key_of).map(|item| item.0.value);
					assert_eq!(got, model.remove(&key), "remove {key:#x}");
				},
				_ => {
					let (got, probe) = table.find(key, &key_of);
					assert_eq!(got.map(|item| item.0.value), model.get(&key).copied(), "find {key:#x}");
					assert!(probe.chunks >= 1 || table.chunk_count() == 0);
				},
			}

			assert_eq!(table.len(), model.len());

			if op % 4_096 == 0 {
				table.check(&key_of).unwrap();
			}
		}

		table.check(&key_of).unwrap();
		assert!(table.grows > 0, "seed {seed}: never grew");

		let mut seen = 0;
		table.for_each(|item| {
			assert_eq!(model[&item.0.key], item.0.value);
			seen += 1;
		});
		assert_eq!(seen, model.len());

		// Emptying it shrinks it, entry by entry.
		let mut left: Vec<u64> = model.keys().copied().collect();
		left.sort_unstable();

		for (i, key) in left.iter().enumerate() {
			assert_eq!(table.remove(*key, &key_of).map(|item| item.0.value), model.remove(key));

			if i % 1_000 == 0 {
				table.check(&key_of).unwrap();
			}
		}

		assert!(table.is_empty());
		assert!(keyspace < 5_000 || table.shrinks > 0, "seed {seed}: never shrank");
		table.check(&key_of).unwrap();

		drop(table);
		assert_eq!(live.load(Ordering::Relaxed), 0, "seed {seed}: items leaked or dropped twice");
	}
}

/// Two keys with one tag and one home chunk: looking one up while only the
/// other is in is a false match (counted, and the item is rejected by its
/// hash); with both in, each finds itself.
#[test]
fn a_false_tag_match_is_counted_and_rejected() {
	let live = Arc::new(AtomicI64::new(0));
	let mut rng = Rng(3);
	let mut by_place: HashMap<(u16, usize), u64> = HashMap::new();

	let (a, b) = loop {
		let key = rng.next();
		let m = mix(key);
		let place = (tag_of(m), home_of(m, 2));

		match by_place.get(&place) {
			Some(&other) if other != key => break (other, key),
			_ => {
				by_place.insert(place, key);
			},
		}
	};

	let mut table = Table::new_in(Global);
	table.insert(a, Item::new(a, 1, &live), &key_of);
	assert_eq!(table.chunk_count(), 2);

	let (found, probe) = table.find(b, &key_of);
	assert!(found.is_none());
	assert_eq!(probe.false_tags, 1);
	assert_eq!(table.find(a, &key_of).1.false_tags, 0);

	table.insert(b, Item::new(b, 2, &live), &key_of);
	assert_eq!(table.find(a, &key_of).0.map(|item| item.0.value), Some(1));
	assert_eq!(table.find(b, &key_of).0.map(|item| item.0.value), Some(2));
	table.check(&key_of).unwrap();

	assert_eq!(table.remove(a, &key_of).map(|item| item.0.value), Some(1));
	assert_eq!(table.find(b, &key_of).0.map(|item| item.0.value), Some(2));
	assert!(table.find(a, &key_of).0.is_none());

	drop(table);
	assert_eq!(live.load(Ordering::Relaxed), 0);
}

/// A full table's chunks: up to 10 entries a chunk before it grows, by 5/4,
/// to a prime count; a lookup reads about one chunk.
#[test]
fn the_table_fills_to_ten_a_chunk_and_grows_by_a_quarter() {
	let live = Arc::new(AtomicI64::new(0));
	let mut rng = Rng(9);
	let mut table = Table::new_in(Global);
	let keys: Vec<u64> = (0..100_000).map(|_| rng.next()).collect();
	let mut last = 0;

	for key in &keys {
		table.insert(*key, Item::new(*key, 0, &live), &key_of);

		let n = table.chunk_count();
		assert!(table.len() <= n * MAX_FILL);

		if n != last {
			assert!(is_prime(n));
			assert!(last == 0 || n * GROWTH.1 >= last * GROWTH.0, "{last} -> {n} chunks");
			last = n;
		}
	}

	table.check(&key_of).unwrap();

	let chunks: u32 = keys.iter().map(|key| table.find(*key, &key_of).1.chunks).sum();
	let mean = f64::from(chunks) / keys.len() as f64;
	assert!(mean < 1.2, "{mean} chunks a hit");

	drop(table);
	assert_eq!(live.load(Ordering::Relaxed), 0);
}

#[test]
fn even_bits_packs_the_mask_pairs() {
	assert_eq!(even_bits(0b01_00_01_01), 0b1011);
	assert_eq!(even_bits(0x0055_5555), FULL);
	assert_eq!(next_prime(1), 2);
	assert_eq!(next_prime(24), 29);
}
