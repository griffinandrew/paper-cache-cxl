//! The 8-byte-slot bucket table against a `std` map: random inserts,
//! overwrites, removals, lookups and tier flips (`retier`) through growths
//! and shrinks, both shapes, every invariant rechecked as it goes.

use std::{
	collections::HashMap,
	sync::{
		Arc,
		atomic::{AtomicI64, Ordering},
	},
};

use allocator_api2::alloc::Global;

use super::*;

struct Item(Box<Inner>);

struct Inner {
	key: u64,
	fast: bool,
	value: u64,
	live: Arc<AtomicI64>,
}

impl Item {
	fn new(key: u64, fast: bool, value: u64, live: &Arc<AtomicI64>) -> Self {
		live.fetch_add(1, Ordering::Relaxed);
		Item(Box::new(Inner { key, fast, value, live: live.clone() }))
	}
}

impl Drop for Inner {
	fn drop(&mut self) {
		self.live.fetch_sub(1, Ordering::Relaxed);
	}
}

impl Placed for Item {
	fn is_fast(&self) -> bool {
		self.0.fast
	}
}

impl F14Item for Item {}

fn key_of(item: &Item) -> u64 {
	item.0.key
}

type Table = BucketTable8<Item, Global, Global>;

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
	for shape in [Shape::SIX, Shape::FIVE] {
		for seed in 1..=4u64 {
			let live = Arc::new(AtomicI64::new(0));
			let mut rng = Rng(seed);
			let mut table = Table::new_in(shape, Global, Global);
			let mut model: HashMap<u64, (bool, u64)> = HashMap::new();
			let keyspace = [300usize, 4_000, 30_000][seed as usize % 3];
			let keys: Vec<u64> = (0..keyspace).map(|_| rng.next()).collect();

			for op in 0..100_000 {
				let key = keys[rng.below(keys.len() as u64) as usize];
				let fast = rng.below(3) == 0;

				match rng.below(12) {
					// insert or overwrite
					0..=4 => {
						let value = rng.next();

						match table.find(key, &key_of) {
							Some(loc) => {
								let was = table.get(loc).is_fast();
								*table.get_mut(loc) = Item::new(key, fast, value, &live);
								table.retier(loc, was, &key_of);
							},
							None => {
								table.insert_new(key, Item::new(key, fast, value, &live), &key_of);
							},
						}

						model.insert(key, (fast, value));
					},
					// a tier flip in place (a migration)
					5..=6 => {
						if let Some(loc) = table.find(key, &key_of) {
							let was = table.get(loc).is_fast();
							table.get_mut(loc).0.fast = !was;
							table.retier(loc, was, &key_of);
							model.get_mut(&key).unwrap().0 = !was;
						}
					},
					7..=9 => {
						let got = table.find(key, &key_of).map(|loc| table.remove_at(loc, &key_of)).map(|item| (item.0.fast, item.0.value));
						assert_eq!(got, model.remove(&key), "{shape:?} remove {key:#x}");
					},
					_ => {
						let (got, _) = table.probe::<false>(key, &key_of);
						assert_eq!(got.map(|loc| (table.get(loc).0.fast, table.get(loc).0.value)), model.get(&key).copied(), "{shape:?} find {key:#x}");
					},
				}

				assert_eq!(table.len(), model.len());

				if op % 4_096 == 0 {
					table.check(&key_of).unwrap();
				}
			}

			let census = table.check(&key_of).unwrap();
			let fast = model.values().filter(|(fast, _)| *fast).count();
			assert_eq!(table.tier_counts(), (fast, model.len() - fast));
			assert!(table.grows > 0);
			assert!(census.fast_in_tail * 50 <= fast as u64 + 100, "{shape:?}: {} of {fast} fast entries in tails", census.fast_in_tail);

			let mut seen = 0;
			table.for_each(|item, _| {
				assert_eq!(model[&item.0.key], (item.0.fast, item.0.value));
				seen += 1;
			});
			assert_eq!(seen, model.len());

			let mut left: Vec<u64> = model.keys().copied().collect();
			left.sort_unstable();

			for (i, key) in left.iter().enumerate() {
				let loc = table.find(*key, &key_of).unwrap();
				assert_eq!(table.remove_at(loc, &key_of).0.value, model.remove(key).unwrap().1);

				if i % 1_000 == 0 {
					table.check(&key_of).unwrap();
				}
			}

			assert!(table.is_empty());
			assert!(keyspace < 4_000 || table.shrinks > 0, "{shape:?} seed {seed}: never shrank");
			assert_eq!(table.chunk_census().0, 0, "every tail chunk given back");

			table.insert_new(1, Item::new(1, false, 1, &live), &key_of);
			table.clear_with(|_| {});
			assert!(table.is_empty());
			drop(table);
			assert_eq!(live.load(Ordering::Relaxed), 0, "{shape:?} seed {seed}: items leaked or dropped twice");
		}
	}
}

/// Fast entries take heads and slow ones tails; a lookup of a fast entry
/// reads no tail, and two keys with one 8-bit tag in shared buckets make a
/// false tail match (six-slot shape), which the rehash rejects.
#[test]
fn fast_entries_take_heads_and_false_tail_tags_are_rejected() {
	let live = Arc::new(AtomicI64::new(0));
	let mut table = Table::new_in(Shape::SIX, Global, Global);
	table.insert_new(7, Item::new(7, true, 0, &live), &key_of);
	let n = table.buckets();

	let mut rng = Rng(5);
	let mut seen: HashMap<(u8, usize, usize), u64> = HashMap::new();
	let (a, b) = loop {
		let key = rng.next();
		let m = mix(key);
		let place = (tag8(m), candidates(m, n).0, candidates(m, n).1);

		match seen.get(&place) {
			Some(&other) if other != key => break (other, key),
			_ => {
				seen.insert(place, key);
			},
		}
	};

	let loc = table.insert_new(a, Item::new(a, false, 1, &live), &key_of);
	assert!(!loc.in_head(), "a slow entry takes a tail slot");
	assert_eq!(table.buckets(), n);

	let (found, probe) = table.probe::<false>(b, &key_of);
	assert!(found.is_none());
	assert_eq!((probe.false_tail, probe.tails), (1, 1));

	let (found, probe) = table.probe::<false>(7, &key_of);
	assert!(found.is_some_and(|loc| loc.in_head()));
	assert_eq!(probe.tails, 0, "a fast hit reads no tail");

	table.check(&key_of).unwrap();
	drop(table);
	assert_eq!(live.load(Ordering::Relaxed), 0);
}
