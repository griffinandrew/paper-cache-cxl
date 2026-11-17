//! The bucket table against a `std` map: random inserts, overwrites,
//! removals, lookups, migrations (tier flips through `retier`), clears and the
//! resizes they force, with every invariant rechecked as it goes.

use std::{
	collections::HashMap,
	sync::{
		Arc,
		atomic::{AtomicI64, Ordering},
	},
};

use allocator_api2::alloc::Global;

use super::*;

/// A test item: an 8-byte handle (as the map's `Object`) to its key, its
/// tier, a value and a live-item counter (a leak or a double drop shows in it).
struct Item(Box<Inner>);

struct Inner {
	key: u64,
	fast: bool,
	value: u64,
	live: Arc<AtomicI64>,
}

impl Item {
	fn new(key: u64, fast: bool, value: u64, live: &Arc<AtomicI64>) -> Item {
		live.fetch_add(1, Ordering::Relaxed);
		Item(Box::new(Inner { key, fast, value, live: live.clone() }))
	}
}

impl std::ops::Deref for Item {
	type Target = Inner;

	fn deref(&self) -> &Inner {
		&self.0
	}
}

impl std::ops::DerefMut for Item {
	fn deref_mut(&mut self) -> &mut Inner {
		&mut self.0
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

type Table = BucketTable<Item, Global, Global>;

struct Rng(u64);

impl Rng {
	fn next(&mut self) -> u64 {
		self.0 ^= self.0 << 13;
		self.0 ^= self.0 >> 7;
		self.0 ^= self.0 << 17;
		self.0
	}

	fn below(&mut self, n: u64) -> u64 {
		self.next() % n
	}
}

/// A key whose home is one of `homes` buckets (of tables up to 2^16 buckets):
/// buckets fill, spill and chain; tags still differ. Found by rejection.
fn crowded_key(rng: &mut Rng, homes: u64) -> u64 {
	loop {
		let key = rng.next();
		if (home(key, 0xFFFF) as u64) < homes {
			return key;
		}
	}
}

fn check(table: &Table, model: &HashMap<u64, (bool, u64)>, live: &AtomicI64) -> BucketCensus {
	let census = table.check().unwrap_or_else(|e| panic!("invariant: {e}"));
	let fast = model.values().filter(|(fast, _)| *fast).count();

	assert_eq!(table.len(), model.len());
	assert_eq!(table.tier_lens(), (fast, model.len() - fast));
	assert_eq!(live.load(Ordering::Relaxed), model.len() as i64, "items alive vs entries");

	let mut seen = 0;
	table.for_each(|hash, item, _| {
		seen += 1;
		assert_eq!(item.key, hash);
		assert_eq!(model.get(&hash).map(|(f, v)| (*f, *v)), Some((item.fast, item.value)));
	});
	assert_eq!(seen, model.len());

	census
}

/// Layouts for `run`: tiered (heads and tails), DRAM-only (heads only), or
/// switched between the two at random as it goes.
#[derive(Clone, Copy, PartialEq)]
enum Layouts {
	Tiered,
	DramOnly,
	Switching,
}

fn run(seed: u64, ops: usize, homes: u64, keyspace: usize, two: bool, layouts: Layouts) -> BucketCensus {
	run_with(seed, ops, homes, keyspace, two, false, layouts)
}

fn run_with(seed: u64, ops: usize, homes: u64, keyspace: usize, two: bool, chunked: bool, layouts: Layouts) -> BucketCensus {
	run_packed(seed, ops, homes, keyspace, two, chunked, layouts, ChunkPack::default())
}

#[allow(clippy::too_many_arguments)]
fn run_packed(seed: u64, ops: usize, homes: u64, keyspace: usize, two: bool, chunked: bool, layouts: Layouts, pack: ChunkPack) -> BucketCensus {
	let live = Arc::new(AtomicI64::new(0));
	let mut rng = Rng(seed);
	let mut table = Table::new_in(Global, Global).with_two_choice(two).with_chunks(chunked).with_chunk_pack(pack).with_dram_only(layouts == Layouts::DramOnly);
	let mut model: HashMap<u64, (bool, u64)> = HashMap::new();
	let keys: Vec<u64> = (0..keyspace).map(|_| if homes == 0 { rng.next() } else { crowded_key(&mut rng, homes) }).collect();
	let mut census = BucketCensus::default();
	let mut spilled_ever = 0;

	for op in 0..ops {
		let key = keys[rng.below(keys.len() as u64) as usize];
		let fast = rng.below(3) == 0;

		match rng.below(10) {
			// insert or overwrite
			0..=3 => {
				let value = rng.next();
				match table.find(key) {
					Some(loc) => {
						let was = table.get(loc).fast;
						let old = std::mem::replace(table.get_mut(loc), Item::new(key, fast, value, &live));
						assert_eq!((old.fast, old.value), model[&key]);
						table.retier(loc, was);
					},
					None => {
						assert!(!model.contains_key(&key));
						table.insert_new(key, Item::new(key, fast, value, &live));
					},
				}
				model.insert(key, (fast, value));
			},
			// remove
			4 | 5 => {
				let got = table.remove(key).map(|item| (item.fast, item.value));
				assert_eq!(got, model.remove(&key));
			},
			// migrate: the tier flips in place (a swap_value / mutable handle)
			6 | 7 => {
				if let Some(loc) = table.find(key) {
					let was = table.get(loc).fast;
					table.get_mut(loc).fast = !was;
					table.retier(loc, was);
					model.get_mut(&key).unwrap().0 = !was;
				} else {
					assert!(!model.contains_key(&key));
				}
			},
			// lookup, hit or miss
			8 => {
				let (loc, probe) = table.probe::<true>(key);
				assert_eq!(loc.map(|loc| (table.get(loc).fast, table.get(loc).value)), model.get(&key).copied());
				if let Some(loc) = loc {
					assert_eq!(table.hash_at(loc), key);
					assert_eq!(probe.tail_reads > probe.tail_false, !loc.in_head());
				}
				// an absent key that no tag matches reads no tail
				let absent = rng.next() | 1;
				if !model.contains_key(&absent) {
					assert!(table.find(absent).is_none());
				}
			},
			// rarely: clear, or empty the table by removals (it frees); switch
			// the layout
			_ => {
				if layouts == Layouts::Switching && rng.below(20) == 0 {
					let on = !table.dram_only();
					assert!(table.set_dram_only(on));
					if on {
						assert_eq!(table.location_lens().1, 0, "a DRAM-only table has no tail entries");
					}
				} else if rng.below(200) == 0 {
					let mut seen = 0;
					table.clear_with(|_| seen += 1);
					assert_eq!(seen, model.len());
					model.clear();
				} else if rng.below(400) == 0 {
					for key in model.keys().copied().collect::<Vec<_>>() {
						assert!(table.remove(key).is_some());
					}
					model.clear();
					assert_eq!(table.buckets(), 0, "an emptied table frees its arrays");
				}
			},
		}

		if op % 97 == 0 || op + 1 == ops {
			census = check(&table, &model, &live);
			if table.dram_only() {
				assert_eq!((census.fast_in_tail, table.location_lens().1), (0, 0));
				assert!(table.array_layouts().is_none_or(|(_, tails)| tails.is_none()));
			}
			spilled_ever = spilled_ever.max(census.spilled);
		}
	}

	drop(table);
	assert_eq!(live.load(Ordering::Relaxed), 0, "every item dropped once");

	BucketCensus { spilled: spilled_ever, ..census }
}

#[test]
fn the_bucket_table_matches_a_map_with_random_hashes() {
	for seed in 1..=4 {
		for two in [false, true] {
			for layouts in [Layouts::Tiered, Layouts::DramOnly, Layouts::Switching] {
				run(0x9E37_79B9_7F4A_7C15 ^ seed, 60_000, 0, 6_000, two, layouts);
			}
		}
	}
}

#[test]
fn the_bucket_table_matches_a_map_when_homes_collide() {
	// 40 homes for 2,000 keys: buckets fill, spill and chain, and the table
	// grows on long probes.
	for two in [false, true] {
		let mut spilled = 0;
		for seed in 1..=4 {
			for layouts in [Layouts::Tiered, Layouts::DramOnly, Layouts::Switching] {
				spilled = spilled.max(run(0xD1B5_4A32_D192_ED03 ^ seed, 40_000, 40, 2_000, two, layouts).spilled);
			}
		}
		assert!(spilled > 0, "the collision test must spill (two choices: {two})");
	}
}

#[test]
fn fast_objects_take_head_slots_and_slow_ones_tail_slots() {
	let live = Arc::new(AtomicI64::new(0));
	let mut table = Table::new_in(Global, Global);

	// One home (bucket 0 of an 8-bucket table) and tag i, until it spills.
	let key = |i: u64| (1..).map(|n: u64| (i << 32) | (n << 40)).find(|k| home(*k, 7) == 0).unwrap();

	for i in 1..=3 {
		let loc = table.insert_new(key(i), Item::new(key(i), true, i, &live));
		assert!(loc.in_head());
	}

	for i in 4..=6 {
		let loc = table.insert_new(key(i), Item::new(key(i), false, i, &live));
		assert!(!loc.in_head());
		assert_eq!(loc.bucket, table.find(key(1)).unwrap().bucket);
	}

	// A fourth fast object: the head is full of fast ones -> the tail, bit set.
	let loc = table.insert_new(key(7), Item::new(key(7), true, 7, &live));
	assert!(!loc.in_head());
	assert_eq!(table.check().unwrap().fast_in_tail, 1);

	// Demote a head entry: the fast tail entry takes its head slot.
	let loc1 = table.find(key(1)).unwrap();
	table.get_mut(loc1).fast = false;
	assert!(table.retier(loc1, true));
	assert!(table.find(key(7)).unwrap().in_head());
	assert!(!table.find(key(1)).unwrap().in_head());
	assert_eq!(table.check().unwrap().fast_in_tail, 0);

	// Promote a tail entry with a head full of fast ones: it waits in the tail.
	let loc4 = table.find(key(4)).unwrap();
	table.get_mut(loc4).fast = true;
	assert!(!table.retier(loc4, false));
	assert_eq!(table.check().unwrap().fast_in_tail, 1);

	// Remove a head entry: the waiting fast entry moves up.
	assert!(table.remove(key(2)).is_some());
	assert!(table.find(key(4)).unwrap().in_head());
	assert_eq!(table.check().unwrap().fast_in_tail, 0);

	// A miss on a bucket with no overflow reads no tail.
	let absent = (1..).map(|n: u64| (0xAB << 32) | (n << 40)).find(|k| home(*k, 7) == 0).unwrap();
	let (found, probe) = table.probe::<false>(absent);
	assert!(found.is_none());
	assert_eq!((probe.tail_reads, probe.extra_heads), (0, 0));

	drop(table);
	assert_eq!(live.load(Ordering::Relaxed), 0);
}

#[test]
fn a_full_bucket_spills_counted_and_the_counts_come_back_at_removal() {
	let live = Arc::new(AtomicI64::new(0));
	let mut table = Table::new_in(Global, Global);
	// Twelve keys with one home in an 8-bucket table (12 slow objects stay
	// under the tail load of 8 x 8 x 5/8 = 40): the twelfth spills.
	let key = |i: u64| (1..).map(|n: u64| (i << 32) | (n << 40)).find(|k| home(*k, 7) == 0).unwrap();

	for i in 1..=SLOTS as u64 + 1 {
		table.insert_new(key(i), Item::new(key(i), false, i, &live));
	}

	assert_eq!(table.buckets(), 8);
	let census = table.check().unwrap();
	assert_eq!((census.spilled, census.overflowed), (1, 1));

	for i in 1..=SLOTS as u64 + 1 {
		assert!(table.find(key(i)).is_some());
	}

	assert!(table.remove(key(SLOTS as u64 + 1)).is_some());
	assert_eq!(table.check().unwrap().overflowed, 0);

	drop(table);
	assert_eq!(live.load(Ordering::Relaxed), 0);
}

/// The map tests' keys (`i * golden | 1`) sharded as the map shards them:
/// fast objects keep head slots unless their bucket's head is full of fast
/// ones, so few sit in tails.
#[test]
fn map_test_keys_keep_fast_objects_in_heads() {
	let live = Arc::new(AtomicI64::new(0));
	let shards = 128usize;
	let mut tables: Vec<Table> = (0..shards).map(|_| Table::new_in(Global, Global)).collect();

	for i in 0..1_000u64 {
		let k = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
		let shard = ((k << 7) >> (64 - shards.trailing_zeros())) as usize;
		tables[shard].insert_new(k, Item::new(k, i % 3 != 0, i, &live));
	}

	let (mut head, mut tail, mut fast_in_tail) = (0, 0, 0);
	for table in &tables {
		let census = table.check().unwrap();
		let (h, t) = table.location_lens();
		head += h;
		tail += t;
		fast_in_tail += census.fast_in_tail;
	}

	println!("BUCKETKEYS head={head} tail={tail} fast_in_tail={fast_in_tail}");
	assert!(fast_in_tail < 40, "head {head} tail {tail} fast in tail {fast_in_tail}");
}

/// Two choices: fast objects whose two candidates are buckets 0 and 1 fill
/// both heads before any takes a tail slot (each goes where the head has more
/// room); and a slow entry in bucket 0's tail whose other candidate (bucket 2)
/// has head room moves there when it is promoted, bucket 0's head being full
/// of fast objects.
#[test]
fn two_choices_keep_fast_objects_in_heads() {
	let live = Arc::new(AtomicI64::new(0));
	let mut table = Table::new_in(Global, Global).with_two_choice(true);
	// Tag i, home 0, other candidate `other`, in an 8-bucket table.
	let key = |i: u64, other: usize| (1..).map(|n: u64| (i << 32) | (n << 40)).find(|k| home(*k, 7) == 0 && alt(*k, 7) == other).unwrap();

	// A slow object (home 0, other candidate 2) first: equal room, so home.
	let slow = key(100, 2);
	let loc = table.insert_new(slow, Item::new(slow, false, 100, &live));
	assert_eq!((loc.bucket, loc.in_head()), (0, false));

	for i in 1..=2 * HEAD_SLOTS as u64 {
		let k = key(i, 1);
		assert!(table.insert_new(k, Item::new(k, true, i, &live)).in_head(), "fast object {i}");
	}

	assert_eq!(table.buckets(), 8);
	let census = table.check().unwrap();
	assert_eq!((census.fast_in_tail, census.spilled), (0, HEAD_SLOTS as u64), "both heads full of fast objects, half of them away from home");

	// Promoted: bucket 0's head holds only fast objects, bucket 2's is empty.
	let loc = table.find(slow).unwrap();
	assert_eq!((loc.bucket, loc.in_head()), (0, false));
	table.get_mut(loc).fast = true;
	assert!(table.retier(loc, false));
	let moved = table.find(slow).unwrap();
	assert_eq!((moved.bucket, moved.in_head()), (2, true));
	assert_eq!(table.check().unwrap().fast_in_tail, 0);

	// A seventh fast object with candidates 0 and 1: both heads are full of
	// fast ones, so it takes a tail slot (bit set, still found).
	let k = key(7, 1);
	assert!(!table.insert_new(k, Item::new(k, true, 7, &live)).in_head());
	assert_eq!(table.check().unwrap().fast_in_tail, 1);
	assert!(table.find(k).is_some());

	drop(table);
	assert_eq!(live.load(Ordering::Relaxed), 0);
}

/// A DRAM-only table keeps every entry in a head and allocates no tails; a
/// switch to the tiered layout files slow entries in tails, and back.
#[test]
fn a_dram_only_table_has_no_tails_and_switches_layout_by_a_rebuild() {
	for two in [false, true] {
		let live = Arc::new(AtomicI64::new(0));
		let mut table = Table::new_in(Global, Global).with_two_choice(two).with_dram_only(true);
		let mut rng = Rng(0x2545_F491_4F6C_DD1D);
		let keys: Vec<u64> = (0..5_000).map(|_| rng.next()).collect();

		for (i, k) in keys.iter().enumerate() {
			table.insert_new(*k, Item::new(*k, i % 3 == 0, i as u64, &live));
		}

		assert_eq!(table.location_lens(), (5_000, 0));
		let (_, tails) = table.array_layouts().unwrap();
		assert!(tails.is_none(), "no tail array");
		let dram_buckets = table.buckets();
		// 5,000 entries at 5/8 of three slots: 2,667 buckets -> 4,096.
		assert_eq!(dram_buckets, 4_096);

		assert!(table.set_dram_only(false));
		table.check().unwrap();
		let (heads, tails) = table.location_lens();
		assert!(tails > 3_000 && heads > 1_000, "slow entries move to tails: {heads} / {tails}");
		assert!(table.array_layouts().unwrap().1.is_some());

		assert!(table.set_dram_only(true));
		table.check().unwrap();
		assert_eq!(table.location_lens(), (5_000, 0));
		assert_eq!(table.buckets(), dram_buckets);
		for k in &keys {
			assert!(table.find(*k).unwrap().in_head());
		}

		drop(table);
		assert_eq!(live.load(Ordering::Relaxed), 0);
	}
}

/// Chunked tails against the map, as the plain tables: random hashes and
/// colliding homes, in every layout (a DRAM-only table holds no chunks).
#[test]
fn the_chunked_table_matches_a_map() {
	for seed in 1..=4 {
		for layouts in [Layouts::Tiered, Layouts::DramOnly, Layouts::Switching] {
			for pack in [ChunkPack::Held, ChunkPack::Room, ChunkPack::Room2] {
				run_packed(0x9E37_79B9_7F4A_7C15 ^ seed, 60_000, 0, 6_000, true, true, layouts, pack);
				run_packed(0xD1B5_4A32_D192_ED03 ^ seed, 40_000, 40, 2_000, true, true, layouts, pack);
			}
		}
	}
}

/// A chunked tail takes a chunk when its bucket first needs that half and
/// gives it back when the half empties; slow entries fill a held chunk before
/// a new one is taken, in either candidate.
#[test]
fn chunks_are_taken_on_need_filled_first_and_given_back() {
	let live = Arc::new(AtomicI64::new(0));
	let mut table = Table::new_in(Global, Global).with_two_choice(true).with_chunks(true).with_chunk_pack(ChunkPack::Held);
	// Tag i, home 0, other candidate 1, in an 8-bucket table.
	let key = |i: u64| (1..).map(|n: u64| (i << 32) | (n << 40)).find(|k| home(*k, 7) == 0 && alt(*k, 7) == 1).unwrap();
	let chunks = |table: &Table| table.check().unwrap().chunks;

	assert_eq!(table.chunk_census().0, 0);

	// Four slow objects: one chunk, in bucket 0 (a tie goes home; then the
	// held chunk's room wins).
	for i in 1..=4 {
		let loc = table.insert_new(key(i), Item::new(key(i), false, i, &live));
		assert_eq!((loc.bucket, loc.in_head()), (0, false), "slow {i}");
	}
	assert_eq!((chunks(&table), table.chunk_census().0), (1, 1));

	// The fifth: bucket 0's held chunk is full, so bucket 1 (more free tail
	// slots) takes it in a chunk of its own; the sixth to the eighth fill that.
	for i in 5..=8 {
		let loc = table.insert_new(key(i), Item::new(key(i), false, i, &live));
		assert_eq!(loc.bucket, 1, "slow {i}");
	}
	assert_eq!(chunks(&table), 2);

	// The ninth: neither has room in a held chunk; a tie goes home, to bucket
	// 0's second chunk.
	let loc = table.insert_new(key(9), Item::new(key(9), false, 9, &live));
	assert_eq!((loc.bucket, loc.pos >= HEAD_SLOTS + CHUNK_SLOTS), (0, true));
	assert_eq!(chunks(&table), 3);

	// One segment holds them all: the CXL bytes are the segment's, not a
	// tail array's.
	let (_, segments, segment) = table.chunk_census();
	assert_eq!((segments, segment.size()), (1, SEG_CHUNKS * 64));
	assert!(table.array_layouts().unwrap().1.is_none(), "no tail array");

	// Bucket 0's first half empties: its chunk goes back.
	for i in 1..=4 {
		assert!(table.remove(key(i)).is_some());
	}
	assert_eq!((chunks(&table), table.chunk_census().0), (2, 2));

	for i in 5..=9 {
		assert!(table.find(key(i)).is_some());
	}

	drop(table);
	assert_eq!(live.load(Ordering::Relaxed), 0);
}

/// Which candidate slow entries take under each [`ChunkPack`], for keys with
/// home 0 and other candidate 1: `Held` fills a held chunk before anything
/// else; `Room` alternates (the roomier bucket wins, ties go home); `Room2`
/// fills a held chunk until it would leave fewer than two free tail slots.
#[test]
fn slow_entries_pick_their_bucket_by_the_pack_rule() {
	let key = |i: u64| (1..).map(|n: u64| (i << 32) | (n << 40)).find(|k| home(*k, 7) == 0 && alt(*k, 7) == 1).unwrap();
	let cases: [(ChunkPack, &[usize], u64); 3] = [
		(ChunkPack::Held, &[0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0], 3),
		(ChunkPack::Room, &[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0], 4),
		(ChunkPack::Room2, &[0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1], 4),
	];

	for (pack, want, chunks) in cases {
		let live = Arc::new(AtomicI64::new(0));
		let mut table = Table::new_in(Global, Global).with_two_choice(true).with_chunks(true).with_chunk_pack(pack);
		let got: Vec<usize> = (1..=want.len() as u64).map(|i| table.insert_new(key(i), Item::new(key(i), false, i, &live)).bucket).collect();

		assert_eq!(got, want, "{pack:?}");
		assert_eq!(table.check().unwrap().chunks, chunks, "{pack:?}");
		assert_eq!(table.place_failures, 0);

		for i in 1..=want.len() as u64 {
			assert!(table.find(key(i)).is_some(), "{pack:?} key {i}");
		}

		drop(table);
		assert_eq!(live.load(Ordering::Relaxed), 0);
	}
}

/// The growth diagnostics: a table that fills with fast objects grows by its
/// head load, one filled with slow objects by its tail load, and the peaks
/// stay after removals.
#[test]
fn growths_count_their_trigger_and_peaks_stay() {
	let live = Arc::new(AtomicI64::new(0));
	let mut rng = Rng(7);

	for fast in [true, false] {
		let mut table = Table::new_in(Global, Global).with_two_choice(true).with_chunks(true);
		let keys: Vec<u64> = (0..5_000).map(|_| rng.next()).collect();

		for (i, key) in keys.iter().enumerate() {
			table.insert_new(*key, Item::new(*key, fast, i as u64, &live));
		}

		assert_eq!(table.grow_first, 1);
		assert_eq!(table.grow_other, 0);
		assert_eq!(table.place_failures, 0);
		if fast {
			assert!(table.grow_head > 0 && table.grow_tail == 0, "head {} tail {}", table.grow_head, table.grow_tail);
			assert_eq!(table.fast_peak, 5_000);
		} else {
			assert!(table.grow_tail > 0 && table.grow_head == 0, "head {} tail {}", table.grow_head, table.grow_tail);
			assert_eq!(table.slow_peak, 5_000);
		}
		assert_eq!(table.resizes, table.grow_first + table.grow_head + table.grow_tail + table.shrinks);

		for key in &keys[..4_000] {
			assert!(table.remove(*key).is_some());
		}
		assert!(table.shrinks > 0);
		assert_eq!(if fast { table.fast_peak } else { table.slow_peak }, 5_000);
		assert_eq!(table.tier_counts(), if fast { (1_000, 0) } else { (0, 1_000) });

		drop(table);
		assert_eq!(live.load(Ordering::Relaxed), 0);
	}
}
