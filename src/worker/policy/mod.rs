/*
 * Copyright (c) Kia Shakiba
 *
 * This source code is licensed under the GNU AGPLv3 license found in the
 * LICENSE file in the root directory of this source tree.
 */

//! The policy worker: the stacks' decisions, the migration queue that applies
//! them, and the RECONCILE that compares where a client built or served a
//! value with where the stack places its key (`Observed`).
//!
//! CORRECTIONS ARE OFF BY DEFAULT (`MIG_CORRECTIONS`, read once per process;
//! `corrections_env`). The reconcile's plain rule -- a `Set`'s built tier
//! against the placement -- runs on every `Set` whatever the knob says; the
//! new-key rule's fences and the heal, which existed to repair what a STALE
//! queued move does to a key deleted or evicted and set again (races
//! (i)-(iii) and (b)), run only with `MIG_CORRECTIONS=1`, except that the heal
//! is kept under `OnStall::Divert` and `PromotionGate::On`, where bytes lag
//! a fast placement by design. With them off a stale move leaves a value in
//! the other tier until the key's next `Set`, eviction or delete (a read-only
//! hot key: until it is evicted). Accepted because measured: every one of
//! 41.5M correctives on Meta kvcache_202401 was declined, the exact (tagged)
//! guard caught 0 stale moves and cost +207 ns of SET mean. A one-in-64
//! sample of slow-served hits (`lagging_probe`) and the per-pass P minus the
//! stack's fast bytes (`fast_div`) watch for it on the `MIGSTATS
//! mig_corrections=` line. The whole argument, the run names and the races:
//! `Observed`, "Corrections off".


/// Persistent migration queue: a standing pool that drains physical tier
/// copies continuously, decoupled from batch boundaries.
///
/// Fanning a single *batch* out across a pool (the removed `parallel_migration`
/// module) was measured not to help this workload: 99.4% of demotion volume
/// arrives as single-object batches (37M calls of exactly 1 object against 9
/// calls of >=16K), so there is nothing to fan out and the threshold check is
/// pure overhead. The work is genuinely fine-grained, not genuinely serial --
/// profiling attributes ~52% of the saturated `PolicyWorker` thread to the
/// copies (~37% `__memmove_avx_unaligned_erms` plus ~15% surrounding closure).
///
/// This module captures that work regardless of how it arrives: the worker
/// pushes `(key, tier)` pairs onto an unbounded channel and returns
/// immediately, and N consumer threads perform the allocate-copy-swap. The
/// queue entries are 16 bytes, so even a deep backlog costs little next to
/// the values themselves.
///
/// Correctness is unchanged from the inline path, which already did the copy
/// with no map guard held: consumers re-acquire the shard only to swap the
/// pointer, and the `Arc::ptr_eq` guard still rejects a migration whose value
/// was replaced while the copy was in flight. Two consumers racing the same
/// key is the same situation -- one swap wins, the other's `ptr_eq` fails and
/// it drops its copy.
///
/// Demotion/promotion counters live on the consumers, not on the worker.
/// Counting at enqueue time counted *intents*: every entry bumped a counter
/// and then still had three ways to move nothing at all -- the object was
/// gone, `migrate` declined, or the `Arc::ptr_eq` guard rejected a copy taken
/// from a superseded value. One measured run reported 17,946,549 demotions
/// against the 3,894,278 `migstats` saw drained, a 4.6x overstatement. The
/// consumer is the only thread that knows whether `Object::set_data` ran, so
/// the consumer is the thread that counts.
///
/// That costs less, not more: each consumer accumulates completions in plain
/// local `u64`s and flushes them with a single `fetch_add` whenever its
/// channel momentarily drains (plus once when the loop exits), so a burst of
/// N migrations pays one atomic instead of N. Dropping the worker's per-entry
/// increment on top of that makes the whole change a net *removal* of atomic
/// operations.
///
/// On by default: `MIGRATION_QUEUE_THREADS` sets the consumer count, and 0
/// disables the queue entirely, in which case migrations apply inline on the
/// worker exactly as before.
///
/// A consumer whose channel goes empty spins for up to `MIG_SPIN_US` (50 us
/// by default, `DEFAULT_SPIN_US`; at most `MAX_SPIN_US`, 10,000; 0 = park at
/// once, as before) before it parks in the blocking `recv` (`receive`). A consumer that parks after
/// every item makes every hand-off a futex wake on the policy worker's
/// `send`, which is the worker's time and so every waiting set's; one that is
/// still spinning when the next item arrives costs the `send` nothing.
#[cfg(feature = "hybrid_cache_common")]
pub mod migration_queue {
	use std::collections::VecDeque;
	use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
	use std::sync::{Arc, OnceLock};
	use std::thread::JoinHandle;
	use std::time::{Duration, Instant};

	use crossbeam_channel::{Receiver, Sender, TryRecvError, unbounded};

	use crate::object_store::ObjectStore;
	use crate::{HashedKey, ObjectMapRef, StatusRef};
	use crate::worker::policy::migstats::{MqSlot, MQ_SLOTS, Stats as MigStats};
	use crate::worker::policy::policy_stack::{MigrationEntry, TaggedMigration, Tier};
	#[cfg(feature = "stats")]
	use crate::worker::policy::policy_stack::MigrationOrigin;

	/// The consumers' lookahead (`PAPER_MIG_PREFETCH=D`, 0 to 256; unset or 0
	/// is OFF, every consumer exactly as before). Each consumer holds up to D
	/// received migrations ahead of the one it applies, in order: as one
	/// comes in it prefetches where the key's rows are in both tables
	/// (`TieredObjectMap::prefetch_rows`), and when it is D/2 from its turn,
	/// the value's lines (`prefetch_value`) -- so a migration's chain of
	/// misses (row, item, the other table's bucket) has started before its
	/// turn. Order is untouched: a consumer still applies its own channel's
	/// items FIFO, and parks only with nothing held. Read once.
	pub fn prefetch_distance() -> usize {
		static D: OnceLock<usize> = OnceLock::new();

		*D.get_or_init(|| {
			let d = std::env::var("PAPER_MIG_PREFETCH").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0).min(256);

			if d > 0 {
				eprintln!("MIGPREFETCH distance={d}");
			}

			d
		})
	}

	/// One consumer's lookahead window (`prefetch_distance`).
	pub(crate) struct Lookahead {
		distance: usize,
		/// Received, not yet applied, oldest first; with whether the value's
		/// prefetch has been issued.
		ring: VecDeque<(TaggedMigration, bool)>,
	}

	impl Lookahead {
		pub(crate) fn new(distance: usize) -> Self {
			Lookahead { distance, ring: VecDeque::with_capacity(distance) }
		}

		/// The next migration to apply, in channel order: `receive` itself
		/// when the lookahead is off; else the oldest held one, after topping
		/// the window up with whatever is already queued (never waiting for
		/// more) and prefetching ahead -- and `receive` only when nothing is
		/// held. `None` once the channel is closed and nothing is held.
		pub(crate) fn next<K, V>(
			&mut self,
			receiver: &Receiver<TaggedMigration>,
			spin: Duration,
			counts: &mut RecvCounts,
			slot: &MqSlot,
			objects: &ObjectMapRef<K, V>,
		) -> Option<TaggedMigration> {
			if self.distance == 0 {
				return receive(receiver, spin, counts, slot);
			}

			while self.ring.len() < self.distance {
				match receiver.try_recv() {
					Ok(item) => {
						prefetch_rows(objects, item.0);
						self.ring.push_back((item, false));
					},
					Err(_) => break,
				}
			}

			let item = match self.ring.pop_front() {
				Some((item, _)) => item,
				None => return receive(receiver, spin, counts, slot),
			};

			let at = (self.distance / 2).min(self.ring.len().saturating_sub(1));

			if let Some((ahead, issued)) = self.ring.get_mut(at) {
				if !*issued {
					prefetch_value(objects, ahead.0);
					*issued = true;
				}
			}

			Some(item)
		}

		/// Migrations held, not yet applied.
		pub(crate) fn held(&self) -> usize {
			self.ring.len()
		}
	}

	#[cfg(feature = "tiered_object_map")]
	#[inline]
	fn prefetch_rows<K, V>(objects: &ObjectMapRef<K, V>, key: HashedKey) {
		objects.prefetch_rows(key);
	}

	#[cfg(feature = "tiered_object_map")]
	#[inline]
	fn prefetch_value<K, V>(objects: &ObjectMapRef<K, V>, key: HashedKey) {
		objects.prefetch_value(key);
	}

	// Other object maps: the window keeps its order and prefetches nothing.
	#[cfg(not(feature = "tiered_object_map"))]
	#[inline]
	fn prefetch_rows<K, V>(_objects: &ObjectMapRef<K, V>, _key: HashedKey) {}

	#[cfg(not(feature = "tiered_object_map"))]
	#[inline]
	fn prefetch_value<K, V>(_objects: &ObjectMapRef<K, V>, _key: HashedKey) {}

	/// Default consumer count.
	///
	/// Measured on the benchmark traces (cluster12, 15 GB cache / 5 GB fast
	/// tier): 1 and 2 consumers both hold `used_size` exactly at the
	/// configured cap where the inline path overshot it 2.6x, at the best
	/// observed SET latency (~1.6us). 3 and above also hold the cap but cost
	/// latency, and shift which objects the cache retains -- at 4 consumers
	/// the same byte budget holds 21% more (smaller) objects, moving the miss
	/// ratio by ~6 points. 2 is chosen over 1 for a little headroom on a
	/// busier host while staying below that shift.
	pub const DEFAULT_THREADS: usize = 2;

	/// Consumer count. `MIGRATION_QUEUE_THREADS=0` disables the queue
	/// entirely and leaves every migration inline on the worker, which is the
	/// behaviour that predates this module.
	pub fn threads() -> usize {
		static THREADS: OnceLock<usize> = OnceLock::new();

		*THREADS.get_or_init(|| {
			std::env::var("MIGRATION_QUEUE_THREADS")
				.ok()
				.and_then(|value| value.parse::<usize>().ok())
				.unwrap_or(DEFAULT_THREADS)
		})
	}

	/// Default spin-before-park window, in microseconds (`MIG_SPIN_US`; see
	/// `receive`).
	///
	/// Measured with one prototype binary at 50 against 0 (cluster53, 8
	/// clients, the batched benchmark, tiered LRU; single runs on a heavily
	/// loaded shared host; run dirs `wake_*`): at 8 consumers, the consumers'
	/// blocking receives (`mq_blocks`) fell from 8.26M to 1.46M, the policy
	/// worker's time handing migrations off from 43.1 to 25.6 s, the byte
	/// gate's SET wait time from 54.4 to 13.4 s and SET p99 from 177 to 21 us.
	/// At 2 consumers the hand-off fell from 1.76 to 1.64 us per call (-7%)
	/// and nothing else moved beyond run-to-run noise.
	///
	/// The cost is CPU: a consumer whose channel goes empty burns up to the
	/// window before it parks, so one fed more often than once a window never
	/// parks at all. In the 8-consumer run the migration threads used 366
	/// CPU-seconds against 233 without the spin; with the 0.85 drain target
	/// that ships with it, migration CPU rose 33% at one client and 45% at 8
	/// consumers against the build before both (`drain_target`'s doc).
	pub const DEFAULT_SPIN_US: u64 = 50;

	/// The largest window `MIG_SPIN_US` may ask for, in microseconds: 10 ms,
	/// 200 times the default. A window of N us is up to N us of one CPU per
	/// consumer after every burst, so a larger value is clamped to this, with
	/// one note on stderr, rather than taken as given.
	pub const MAX_SPIN_US: u64 = 10_000;

	/// The spin-before-park window, in microseconds: `MIG_SPIN_US`, read once.
	/// `0` turns the spin off, and an empty channel then goes straight to the
	/// blocking `recv`, which is the behaviour before the spin. A value above
	/// `MAX_SPIN_US` (one too large for a `u64` included) is clamped to it, and
	/// one that is not a whole number of microseconds is ignored and the
	/// default applies, each with one note on stderr.
	pub fn spin_us() -> u64 {
		static SPIN_US: OnceLock<u64> = OnceLock::new();

		*SPIN_US.get_or_init(|| {
			let (spin, note) = spin_us_from(std::env::var("MIG_SPIN_US").ok().as_deref());

			if let Some(note) = note {
				eprintln!("paper-cache: {note}");
			}

			spin
		})
	}

	/// `spin_us` over the variable's value (`None`: unset), and the note for a
	/// value it clamped or ignored: the decision alone, so it can be tested
	/// without touching the process's environment.
	pub(crate) fn spin_us_from(value: Option<&str>) -> (u64, Option<String>) {
		let Some(value) = value else {
			return (DEFAULT_SPIN_US, None);
		};

		let clamped = || {
			(MAX_SPIN_US, Some(format!("MIG_SPIN_US={value:?} clamped to {MAX_SPIN_US} us, the most it may ask for")))
		};

		match value.parse::<u64>() {
			Ok(spin) if spin > MAX_SPIN_US => clamped(),
			Ok(spin) => (spin, None),
			// Too large for a `u64` -- and a whole number all the same, not one
			// whose overflow `parse` met before a stray character.
			Err(reason)
				if *reason.kind() == std::num::IntErrorKind::PosOverflow
					&& value.strip_prefix('+').unwrap_or(value).bytes().all(|byte| byte.is_ascii_digit()) =>
			{
				clamped()
			},
			Err(reason) => (
				DEFAULT_SPIN_US,
				Some(format!("MIG_SPIN_US={value:?} ignored: {reason}; the default {DEFAULT_SPIN_US} us applies")),
			),
		}
	}

	/// Spin iterations between `yield_now`s: the rest are `spin_loop` hints.
	const SPIN_YIELD_EVERY: u32 = 64;

	/// One consumer's receive-side counters, kept in plain locals and
	/// published (`publish`) into its `MqSlot` only on the idle path -- just
	/// before a spin starts, just before a blocking `recv`, and when the loop
	/// exits -- never between two ready items.
	#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
	pub(crate) struct RecvCounts {
		/// Items taken during a spin: the channel was empty when the consumer
		/// came back for its next item, and a `send` landed inside the window.
		/// Each is a hand-off that found the consumer awake.
		pub(crate) spin_hits: u64,
		/// Blocking `recv`s entered on an empty channel -- after an expired
		/// spin, or at once with no spin. Each is a consumer that registers as
		/// a waiter and (unless crossbeam's own short backoff inside `recv`
		/// catches an item first) parks, so the next `send` pays a wake-up.
		pub(crate) blocks: u64,
		/// Time spent spinning, hits and misses both.
		pub(crate) spin_ns: u64,
		/// Time spent inside the blocking `recv`s.
		pub(crate) block_ns: u64,
	}

	impl RecvCounts {
		/// Adds what was counted since the last publish to `slot` and starts
		/// over. Deltas, not totals, so consumers sharing a slot (more than
		/// `MQ_SLOTS` of them) still sum correctly.
		///
		/// `blocks` goes LAST, and `Release`: a reader that waits for a block
		/// to appear (`Acquire`) then sees the spin and block times published
		/// with it, never a block without them.
		///
		/// Stats-only (`stats`): without it nothing is published -- the counts
		/// are only ever read by the `MIGSTATS mq_*` line.
		pub(crate) fn publish(&mut self, _slot: &MqSlot) {
			stat! {
				for (counter, value) in [
					(&_slot.spin_hits, self.spin_hits),
					(&_slot.spin_ns, self.spin_ns),
					(&_slot.block_ns, self.block_ns),
				] {
					if value != 0 {
						counter.fetch_add(value, Ordering::Relaxed);
					}
				}

				if self.blocks != 0 {
					_slot.blocks.fetch_add(self.blocks, Ordering::Release);
				}
			}

			*self = RecvCounts::default();
		}
	}

	/// The consumer loop's receive, with spin-before-park.
	///
	/// `None` exactly when a plain `receiver.recv()` returns `Err`: the
	/// channel is disconnected AND empty (a disconnected channel still hands
	/// out its backlog first, `try_recv` and `recv` alike).
	///
	///   1. READY: `try_recv`. Under load the channel is usually non-empty and
	///      this is the whole cost -- the same attempt `recv` makes first.
	///   2. SPIN (`spin` > 0): poll `try_recv` until an item, a disconnect, or
	///      `spin` has elapsed, with `spin_loop` between polls and `yield_now`
	///      every `SPIN_YIELD_EVERY`. The consumer is not registered as a
	///      waiter meanwhile, so a `send` finds no one to wake: crossbeam's
	///      `send` then takes no waker lock and makes no `unpark` (no futex).
	///   3. BLOCK: crossbeam's blocking `recv`, as before.
	///
	/// With `spin` zero, step 2 is skipped: an empty channel goes straight to
	/// the blocking `recv`, which is the old behaviour (one extra `try_recv`
	/// on the empty path, which `recv` would have made itself).
	pub(crate) fn receive<T>(
		receiver: &Receiver<T>,
		spin: Duration,
		counts: &mut RecvCounts,
		slot: &MqSlot,
	) -> Option<T> {
		match receiver.try_recv() {
			Ok(item) => return Some(item),
			Err(TryRecvError::Disconnected) => return None,
			Err(TryRecvError::Empty) => {},
		}

		if !spin.is_zero() {
			// Idle from here: the last burst's counts go out now, while
			// nothing is waiting on this thread.
			counts.publish(slot);

			let start = Instant::now();
			let mut polls: u32 = 0;

			loop {
				polls = polls.wrapping_add(1);

				if polls % SPIN_YIELD_EVERY == 0 {
					std::thread::yield_now();
				} else {
					std::hint::spin_loop();
				}

				match receiver.try_recv() {
					Ok(item) => {
						stat! {
							counts.spin_hits += 1;
							counts.spin_ns += start.elapsed().as_nanos() as u64;
						}

						return Some(item);
					},
					Err(TryRecvError::Disconnected) => {
						stat!(counts.spin_ns += start.elapsed().as_nanos() as u64;);

						return None;
					},
					Err(TryRecvError::Empty) => {},
				}

				let spun = start.elapsed();

				if spun >= spin {
					stat!(counts.spin_ns += spun.as_nanos() as u64;);
					break;
				}
			}
		}

		// Published BEFORE blocking, so a parked consumer's block is already
		// in its slot (and in the next dump).
		counts.blocks += 1;
		counts.publish(slot);

		#[cfg(feature = "stats")]
		let start = Instant::now();

		let item = receiver.recv().ok();

		stat!(counts.block_ns += start.elapsed().as_nanos() as u64;);

		item
	}

	/// Migration-queue entries handed to the consumers and not yet finished,
	/// by destination tier, summed over EVERY cache in the process. Process-
	/// wide on purpose: `crate::phys::pending_migrations`, a public quiescence
	/// check the identity tests poll, reads them and has no cache to ask. Each
	/// cache's own gauges, and their peaks, are in its `migstats::Stats`
	/// (`pending_demote`, `pending_promote`, ...), which is what `HybridStats`
	/// and the MIGSTATS lines report.
	pub static PENDING_DEMOTE: AtomicU64 = AtomicU64::new(0);
	pub static PENDING_PROMOTE: AtomicU64 = AtomicU64::new(0);

	/// `(PENDING_DEMOTE, PENDING_PROMOTE)`: entries handed to the consumers
	/// and not finished yet, over every cache in the process. Read by
	/// `crate::phys::pending_migrations`.
	pub fn pending() -> (u64, u64) {
		(PENDING_DEMOTE.load(Ordering::Acquire), PENDING_PROMOTE.load(Ordering::Acquire))
	}

	/// Migrations IN FLIGHT, and migrations LANDED, per key bucket: what the
	/// policy worker knows of what a queued migration may yet do, or has just
	/// done, to a key's value -- with no identity on the queue's entries. It
	/// is what the reconcile's two rules read (`Observed` in this file): the
	/// new-key rule (a key re-admitted while a migration of its bucket was in
	/// flight, or landed after its value was published, gets a corrective that
	/// lands last) and the heal rule (a slow-served hit is healed only while
	/// nothing of its bucket is in flight).
	///
	/// `IN_FLIGHT_BUCKETS` words, indexed by the key's low bits: `HashedKey` is already a
	/// hash. Each word packs two 32-bit counts:
	///
	///   * low half, PENDING: entries for keys of this bucket handed to the
	///     consumers (`MigrationQueue::push`, one per entry, after
	///     `split_tier_migrations`) and not finished. A consumer finishes an
	///     entry once `apply_migration` has returned, however it ended --
	///     applied, declined, gone or superseded -- so an entry being copied
	///     still counts. Zero whenever the queue is idle -- unless a consumer
	///     thread has died: the entries still in its channel are never
	///     finished, so their buckets stay busy for the life of the cache.
	///     That is the same class as the queue's `processed` count, which
	///     then never catches up with `enqueued`, so a `flush` would not
	///     return;
	///   * high half, LANDED: entries of this bucket that MOVED a value
	///     (`apply_migration` returned `true`), on a consumer or inline
	///     (`MIGRATION_QUEUE_THREADS=0`, which never has anything pending but
	///     lands migrations all the same). Wraps at 2^32 and is only ever
	///     compared for equality.
	///
	/// Cost: two atomic read-modify-writes per queued entry -- the hand-off's
	/// increment and the finish, one RMW however the entry ended (landed:
	/// `+2^32 - 1`, one more landed and one fewer pending, the pending half
	/// never borrowing because its increment happened-before, as the channel
	/// orders it; not landed: `-1`) -- and one per inline landing. Readers pay
	/// one load. 128 KiB per tiered cache, built on first use.
	///
	/// Two keys in one bucket make it look busier than either key is: a false
	/// positive, costing one corrective that declines or one heal deferred to
	/// a later hit -- never a missed fence.
	///
	/// Under a BACKLOG that is the common case, not a collision. With D
	/// entries of distinct keys in flight, a given bucket is busy with
	/// probability about 1 - e^(-D/16384): 63% at D = 16k, 95% at 50k. The
	/// new-key rule's fence then fires for most fresh sets -- each a
	/// corrective that usually declines, and that is handed to the consumers
	/// and counted in `PENDING_*` like any entry -- and the heal is
	/// effectively off until the backlog drains: most slow-served hits find
	/// their bucket busy (`migstats::Stats::reconcile_get_heal_skipped` counts
	/// them).
	pub struct InFlight {
		words: Box<[AtomicU64]>,
	}

	/// Buckets in `InFlight`: 2^14 words, 128 KiB.
	pub const IN_FLIGHT_BUCKETS: usize = 1 << 14;

	const PENDING: u64 = 1;
	const LANDED: u64 = 1 << 32;

	impl InFlight {
		pub fn new() -> Self {
			InFlight {
				words: (0..IN_FLIGHT_BUCKETS).map(|_| AtomicU64::new(0)).collect(),
			}
		}

		#[inline]
		fn word(&self, key: HashedKey) -> &AtomicU64 {
			&self.words[key as usize & (IN_FLIGHT_BUCKETS - 1)]
		}

		/// One entry for `key` handed to the consumers. Charged before the
		/// send, as `record_pending` is, so no finish can precede it; the
		/// channel orders the two.
		#[inline]
		pub(crate) fn handed(&self, key: HashedKey) {
			self.word(key).fetch_add(PENDING, Ordering::Relaxed);
		}

		/// A refused send: the hand-off undone.
		#[inline]
		fn refund(&self, key: HashedKey) {
			self.word(key).fetch_sub(PENDING, Ordering::Release);
		}

		/// A consumer is done with one entry for `key`; `landed`: it moved the
		/// value. `Release`: a reader that sees this sees the swap.
		#[inline]
		pub(crate) fn finished(&self, key: HashedKey, landed: bool) {
			match landed {
				true => self.word(key).fetch_add(LANDED - PENDING, Ordering::Release),
				false => self.word(key).fetch_sub(PENDING, Ordering::Release),
			};
		}

		/// A migration of `key` landed inline, on the worker
		/// (`MIGRATION_QUEUE_THREADS=0`): nothing was pending.
		#[inline]
		pub(crate) fn landed_inline(&self, key: HashedKey) {
			self.word(key).fetch_add(LANDED, Ordering::Release);
		}

		/// The client's MARK: the landed count of `key`'s bucket, read BEFORE
		/// the client publishes a value, and carried by the value's `Set`.
		#[inline]
		pub fn mark(&self, key: HashedKey) -> u32 {
			(self.word(key).load(Ordering::Acquire) >> 32) as u32
		}

		/// Entries of `key`'s bucket in flight now.
		#[inline]
		pub fn pending(&self, key: HashedKey) -> u32 {
			self.word(key).load(Ordering::Acquire) as u32
		}

		/// Whether a migration of `key`'s bucket is in flight now, or has
		/// landed since `mark` was read.
		#[inline]
		pub fn moved_since(&self, key: HashedKey, mark: u32) -> bool {
			let word = self.word(key).load(Ordering::Acquire);

			word as u32 != 0 || (word >> 32) as u32 != mark
		}

		/// Every bucket's pending count, summed: 0 once every entry handed to
		/// the consumers has finished, which is what a flush or a quiescent
		/// cache must show -- unless a consumer thread has died with entries
		/// still in its channel, which are never finished (see the struct's
		/// doc). A diagnostic (one load per bucket).
		pub fn total_pending(&self) -> u64 {
			self.words.iter().map(|word| word.load(Ordering::Acquire) as u32 as u64).sum()
		}
	}

	impl Default for InFlight {
		fn default() -> Self {
			Self::new()
		}
	}

	/// Finishes one entry in `InFlight` however the consumer loop body exits
	/// -- `PendingOnDrop`'s reasoning -- with `landed` set once
	/// `apply_migration` has returned `true`. Declared after the other two
	/// guards, so dropped before them: by the time `processed` counts the
	/// entry (and a `flush` returns), its bucket shows it finished.
	struct Finish<'a> {
		in_flight: &'a InFlight,
		key: HashedKey,
		landed: bool,
	}

	impl Drop for Finish<'_> {
		fn drop(&mut self) {
			self.in_flight.finished(self.key, self.landed);
		}
	}

	/// Decrements the pending counter for `tier` however the consumer loop body
	/// exits -- the cache's own and the process-wide sum. Same reasoning as
	/// `CountOnDrop`: an entry leaves the queue whether or not
	/// `apply_migration` moved anything, and a leaked increment here would make
	/// the backlog look permanent.
	struct PendingOnDrop<'a>(&'a MigStats, Tier);

	impl Drop for PendingOnDrop<'_> {
		fn drop(&mut self) {
			let (_counter, global) = match self.1 {
				Tier::Fast => (&self.0.pending_promote, &PENDING_PROMOTE),
				Tier::Slow => (&self.0.pending_demote, &PENDING_DEMOTE),
			};

			// The cache's own gauge is stats-only (`HybridStats`, MEMTS); the
			// process-wide sum is `phys::pending_migrations`, a quiescence check.
			stat!(_counter.fetch_sub(1, Ordering::Release););
			global.fetch_sub(1, Ordering::Release);
		}
	}

	/// Records one enqueued migration against its tier and updates that tier's
	/// high-water mark, in the cache's own statistics and in the process-wide
	/// sum.
	///
	/// Only the process-wide sum is functional (`phys::pending_migrations`);
	/// the cache's own gauge and the three peaks are stats-only (`stats`).
	fn record_pending(_stats: &MigStats, tier: Tier) {
		let global = match tier {
			Tier::Fast => &PENDING_PROMOTE,
			Tier::Slow => &PENDING_DEMOTE,
		};

		global.fetch_add(1, Ordering::Release);

		stat! {
			let stats = _stats;
			let (counter, peak) = match tier {
				Tier::Fast => (&stats.pending_promote, &stats.pending_promote_max),
				Tier::Slow => (&stats.pending_demote, &stats.pending_demote_max),
			};

			peak.fetch_max(counter.fetch_add(1, Ordering::Release) + 1, Ordering::Relaxed);

			// Both counters read at one point, so the difference is a real
			// instantaneous net rather than a difference of two unrelated peaks.
			let net = stats.pending_demote
				.load(Ordering::Acquire)
				.saturating_sub(stats.pending_promote.load(Ordering::Acquire));

			stats.pending_net_max.fetch_max(net, Ordering::Relaxed);
		}
	}

	struct CountOnDrop<'a>(&'a Arc<AtomicU64>);

	impl Drop for CountOnDrop<'_> {
		fn drop(&mut self) {
			self.0.fetch_add(1, Ordering::Release);
		}
	}

	/// Test-only rendezvous at the one point a concurrent `ttl()` can still be
	/// lost: after `migrated_to` has read the expiry and built the copy, before
	/// the write guard is taken for the swap. Keyed, because `apply_migration`
	/// runs from every migration test in the process and an unkeyed hook would
	/// park whichever migration reached it first.
	#[cfg(test)]
	pub(crate) mod after_copy {
		use std::sync::Mutex;

		use crossbeam_channel::{Receiver, Sender, unbounded};

		use crate::HashedKey;

		static PARK: Mutex<Option<(HashedKey, Sender<()>, Receiver<()>)>> = Mutex::new(None);

		/// Arms the rendezvous for `key`: returns (entered, release).
		pub(crate) fn arm(key: HashedKey) -> (Receiver<()>, Sender<()>) {
			let (entered_tx, entered_rx) = unbounded();
			let (release_tx, release_rx) = unbounded();

			*PARK.lock().unwrap() = Some((key, entered_tx, release_rx));

			(entered_rx, release_tx)
		}

		pub(crate) fn arrive(key: HashedKey) {
			let armed = {
				let mut park = PARK.lock().unwrap();

				match park.as_ref() {
					Some((armed_key, _, _)) if *armed_key == key => park.take(),
					_ => None,
				}
			};

			if let Some((_, entered, release)) = armed {
				let _ = entered.send(());
				let _ = release.recv();
			}
		}
	}

	/// Performs one physical tier migration: snapshot, rebuild, swap.
	///
	/// Returns `true` if and only if `Object::set_data` actually ran -- the one
	/// point at which a migration has moved anything. The three ways it returns
	/// `false` (the object is gone, `migrate` declined because the value is
	/// already in the requested tier, or the value was replaced while the copy
	/// was in flight) are all legitimate no-ops that displaced nothing, so none
	/// of them may be counted as a promotion or a demotion.
	///
	/// Shared by the consumer threads and by `apply_tier_migrations`'
	/// synchronous path (`MIGRATION_QUEUE_THREADS=0`) so the two cannot drift
	/// apart on either the swap or what counts as a completion. The
	/// disposition is counted in `stats`, the cache's own (`mig_applied`,
	/// `mig_gone`, `mig_declined`, `mig_superseded`).
	#[cfg(test)]
	pub(crate) fn apply_migration<K: Clone, V>(
		objects: &ObjectMapRef<K, V>,
		key: HashedKey,
		tier: Tier,
		stats: &MigStats,
	) -> bool {
		apply_migration_with(objects, key, tier, stats, None)
	}

	/// lk: `PAPER_MIG_DROP_AFTER_UNLOCK=1`: a migration drops the map's reference to the replaced value after the
	/// shard write lock is released (a count decrement: under `fused_thin` an atomic on the old item's line, a CXL
	/// atomic on a promotion). Read once; prints `MIGDROP after_unlock|under_lock`.
	fn drop_after_unlock() -> bool {
		static D: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

		*D.get_or_init(|| {
			let on = std::env::var("PAPER_MIG_DROP_AFTER_UNLOCK").is_ok_and(|v| v.trim() == "1");

			eprintln!("MIGDROP {}", if on { "after_unlock" } else { "under_lock" });
			on
		})
	}

	/// [`apply_migration`] with the cache's gate, which the consumers and the
	/// inline path pass: the PROMOTION GATE (`PromotionGate`). A promotion
	/// whose copy would take `P + v` past the promotion level is declined
	/// BEFORE the copy is built -- counted and kept for the worker's retry
	/// (`Gate::promotion_admit`) -- and returns `false` like any no-op, so the
	/// key's `InFlight` entry finishes as not landed. With the gate `Off` this
	/// is one relaxed load per promotion and one per copy; with `None`, nothing.
	pub(crate) fn apply_migration_with<K: Clone, V>(
		objects: &ObjectMapRef<K, V>,
		key: HashedKey,
		tier: Tier,
		stats: &MigStats,
		gate: Option<&crate::gate::Gate>,
	) -> bool {
		#[cfg(feature = "mig_stages")]
		crate::mig_stages::begin();

		// The snapshot is a STRONG REFERENCE, and it is what makes every step
		// below sound. It replaces the epoch pin this function used to take,
		// and it is strictly simpler because the proof is the handle itself
		// rather than a discipline the caller has to maintain:
		//
		//   * the source bytes stay readable with NO shard guard held, which
		//     is what stops a multi-KB (possibly CXL) copy from serialising
		//     against readers. Whoever replaces this object meanwhile
		//     decrements a count that is not yet zero, and frees nothing.
		//   * the identity check is immune to ABA for the same reason. The old
		//     header cannot be freed while this handle is live, so its address
		//     cannot be recycled into a different value, and `ptr_eq` is
		//     therefore EXACT rather than merely probable. Comparing bytes
		//     would not be: a `set` that wrote identical content is a
		//     different value and must be rejected.
		let Some(old_value) = objects.get_ref(&key).map(|object| object.snapshot()) else {
			stat!(stats.mig_gone.fetch_add(1, Ordering::Relaxed););
			#[cfg(feature = "mig_stages")]
			crate::mig_stages::finish(crate::mig_stages::NOT_APPLIED);
			return false;
		};

		#[cfg(feature = "mig_stages")]
		crate::mig_stages::mark(crate::mig_stages::RFIND);

		// Declined: already in the requested tier, nothing to move.
		//
		// This used to be a caller-supplied `migrate` closure, boxed into the
		// worker and cloned into the migration queue, because building the
		// replacement needed the shape-specific `TieredBuffer::new_fast` /
		// `new_slow`. It does not any more: a value knows its own tier and can
		// copy itself into another one, carrying its key and its current
		// expiry, so the whole plumbing collapses to these four lines.
		if old_value.tier() == tier {
			stat!(stats.mig_declined.fetch_add(1, Ordering::Relaxed););
			#[cfg(feature = "mig_stages")]
			crate::mig_stages::finish(crate::mig_stages::NOT_APPLIED);
			return false;
		}

		// bw: the migration bandwidth budget (`crate::mig_bw`, `PAPER_MIG_BW_MBPS`): a copy over it is not built.
		// bw2: only a promotion can be refused; a demotion always goes, and charges the budget.
		if tier != Tier::Fast {
			crate::mig_bw::charge(old_value.len() as u64);
		} else if !crate::mig_bw::admit(old_value.len() as u64) {
			#[cfg(feature = "mig_stages")]
			crate::mig_stages::finish(crate::mig_stages::NOT_APPLIED);
			return false;
		}

		// The promotion gate: a copy that would take P past the promotion level
		// is not built. Asked after the decline above (a value already fast
		// charges nothing) and before the copy (nothing to free, no CXL read).
		if let Some(gate) = gate {
			if tier == Tier::Fast && !gate.promotion_admit(key, old_value.fast_charge()) {
				#[cfg(feature = "mig_stages")]
				crate::mig_stages::finish(crate::mig_stages::NOT_APPLIED);
				return false;
			}
		}

		let new_value = old_value.migrated_to(tier);

		// sl: the copy keeps the access stamp (`crate::sampled`; a promotion's hit stamped it just before).
		if crate::sampled::on() {
			new_value.set_stamp(crate::sampled::landed_stamp(old_value.stamp(), tier == Tier::Fast));
		}

		// P against B, as this copy leaves it (a promotion's charge is in P).
		if let Some(gate) = gate {
			gate.observe_phys();
		}

		// The expiry the copy carried, read here -- outside the guard -- so
		// the swap below only has to compare. `new_value` is private to this
		// thread, so this cannot change before the swap.
		let copied_expiry = new_value.expiry();

		#[cfg(feature = "mig_stages")]
		crate::mig_stages::mark(crate::mig_stages::COPY);

		#[cfg(test)]
		after_copy::arrive(key);

		// Check-and-act under one shard write lock: any writer must take the
		// same lock, so nothing can replace the value between the comparison
		// and the swap. Through the store's `SwapValue` (`crate::removal`): the
		// DashMap and the merged store swap in place; the per-tier map
		// (`tiered_object_map`) also moves the row to the new tier's table under
		// the same lock.
		let mut new_value = Some(new_value);
		// lk: the replaced value's handle, when it is dropped after the guard (`drop_after_unlock`).
		let mut superseded_out = None;

		let swapped = crate::removal::SwapValue::swap_value(&**objects, &key, &old_value, |object| {
			let new_value = new_value.take().expect("the swap runs once");
			{
				// Carry the LIVE expiry across, here, under the guard.
				// `migrated_to` read it before the copy with no guard held, so
				// a `ttl()` that landed during the copy is on the old value
				// only, and publishing the copy as built would undo it: a TTL
				// extended mid-copy expires early, a cleared one comes back,
				// a shortened one outlives its deadline. `ttl()` stores under
				// this same write guard, so nothing can change the expiry
				// between this read and the swap, and `new_value` is not yet
				// published, so the store is private to this thread. (Review
				// finding values-1 / correctness-lib-4.)
				//
				// Stored only when it differs from what the copy carried.
				// Under `thin_header` the expiry is in the item, and the new
				// item is on the TARGET tier, so an unconditional store would
				// be a CXL write under the shard write lock on every
				// demotion; only a `ttl()` that raced the copy needs one. The
				// read of the old expiry is still a CXL read on a promotion
				// there, and that one cannot move: it is the check.
				let live_expiry = old_value.expiry();

				if live_expiry != copied_expiry {
					new_value.set_expiry(live_expiry);
				}

				let superseded = object.set_data(new_value);

				#[cfg(feature = "mig_stages")]
				crate::mig_stages::mark(crate::mig_stages::SWAP);

				// Unpublished under the write guard. Dropping the handle is
				// the whole retirement: if a reader lifted this value out a
				// moment ago it still holds a reference and the free waits
				// for it, and if not the count reaches zero here and the
				// value goes back to its allocator immediately -- the DRAM
				// header's allocation, and the bytes' (the item's, under
				// `thin_header`). No deferral, and nothing for a later epoch
				// advance to run.
				// lk: with `PAPER_MIG_DROP_AFTER_UNLOCK=1` the decrement waits until the guard is gone (below).
				if drop_after_unlock() {
					superseded_out = Some(superseded);
				} else {
					drop(superseded);
				}

				#[cfg(feature = "mig_stages")]
				crate::mig_stages::mark(crate::mig_stages::FREE);

			}
		});

		#[cfg(feature = "mig_stages")]
		crate::mig_stages::mark(crate::mig_stages::UNLOCK);

		// lk: the map's reference to the replaced value, dropped with no shard guard held.
		drop(superseded_out);

		if let crate::removal::Swap::Swapped(()) = swapped {
			stat!(stats.mig_applied.fetch_add(1, Ordering::Relaxed););
			#[cfg(feature = "mig_stages")]
			crate::mig_stages::finish(if tier == Tier::Fast { crate::mig_stages::PROMOTE } else { crate::mig_stages::DEMOTE });
			return true;
		}

		// Superseded, or the object vanished between the two lookups. The copy
		// was NEVER PUBLISHED -- no other thread has ever seen it -- so
		// dropping it here is its only decrement and frees it outright.
		drop(new_value);

		stat!(stats.mig_superseded.fetch_add(1, Ordering::Relaxed););
		#[cfg(feature = "mig_stages")]
		crate::mig_stages::finish(crate::mig_stages::NOT_APPLIED);

		#[cfg(not(feature = "stats"))]
		let _ = stats;

		false
	}

	pub struct MigrationQueue {
		/// One channel per consumer, indexed by `key % senders.len()`.
		///
		/// A single shared channel with N consumers would let two migrations
		/// for the *same* key be applied out of order: a demote and a
		/// following promote can be picked up concurrently by different
		/// consumers, and whichever wins the shard lock last is the one whose
		/// `Arc::ptr_eq` fails and gets discarded. Each swap is individually
		/// correct -- the value is never corrupted, since `ptr_eq` still
		/// rejects any copy taken from a superseded value -- but the survivor
		/// can be the *older* decision, leaving the object physically in a
		/// tier the policy stack no longer believes it is in. That does not
		/// self-heal: the stack already records the newer tier, so it has no
		/// reason to re-emit a migration for that key.
		///
		/// Routing by key removes the hazard by construction. Every migration
		/// for a given key lands in exactly one channel, and a channel is
		/// drained FIFO by exactly one consumer, so per-key emission order is
		/// preserved end to end. Different keys still proceed in parallel,
		/// which is where the throughput comes from.
		///
		/// Emptied by `Drop` before joining: dropping the senders is what
		/// makes each consumer's `receive` return `None` and its loop exit.
		senders: Vec<Sender<TaggedMigration>>,
		handles: Vec<JoinHandle<()>>,

		/// The cache's per-bucket in-flight and landed counts (`InFlight`):
		/// charged by `push`, finished by the consumers.
		in_flight: Arc<InFlight>,

		/// The cache's status, for its migration statistics
		/// (`AtomicStatus::migstats`): `push` counts the backlog in them.
		status: StatusRef,

		/// Items handed to the pool, and items the pool has finished with.
		/// `flush` waits for the second to catch up to the first. Both count
		/// *dispositions*, not successful swaps: a migration whose object was
		/// evicted or superseded is finished as far as the queue is concerned,
		/// so it must be counted or `flush` would never return.
		enqueued: AtomicU64,
		processed: Arc<AtomicU64>,

		/// Whether a *completed* `Tier::Slow` migration is a demotion for the
		/// policy currently running, i.e. `PolicyStack::
		/// inline_demotion_accounting`. Mirrored here because the consumers have
		/// no access to the stack, and the answer is a property of the policy
		/// rather than of the move: the LFU-style design lands new objects fast
		/// unconditionally and corrects them to slow, which needs the same
		/// physical `set_data` but displaces nothing, so it is not a demotion in
		/// the paper's sense (that design reports its real demotions through
		/// `PolicyStack::drain_demotions` instead).
		///
		/// Written once per `apply_tier_migrations` pass by the worker and read
		/// once per completed slow move by a consumer, both `Relaxed`: a single
		/// hot, uncontended cache line, and the channel send/recv the value
		/// travels alongside already orders the two.
		demotion_accounting: Arc<AtomicBool>,
	}

	impl MigrationQueue {
		/// Returns `None` when `threads == 0`, i.e. the queue is disabled.
		pub fn spawn<K, V>(
			objects: ObjectMapRef<K, V>,
			threads: usize,
			status: StatusRef,
		) -> Option<Self>
		where
			K: 'static + Eq + Clone + Send + Sync,
			V: 'static + Send + Sync,
		{
			if threads == 0 {
				return None;
			}

			let processed = Arc::new(AtomicU64::new(0));
			let in_flight = status.migration_in_flight().clone();
			let queue_status = status.clone();

			// Seeded with the `PolicyStack` trait default; the first
			// `apply_tier_migrations` pass overwrites it before it can push
			// anything, so this value is never actually read.
			let demotion_accounting = Arc::new(AtomicBool::new(true));

			let mut senders = Vec::with_capacity(threads);
			let mut handles = Vec::with_capacity(threads);

			for index in 0..threads {
				// Per-consumer channel rather than one shared queue -- see the
				// ordering note on `senders`.
				let (sender, receiver) = unbounded::<TaggedMigration>();

				let objects = objects.clone();
				let processed = processed.clone();
				let in_flight = in_flight.clone();
				let status = status.clone();
				let demotion_accounting = demotion_accounting.clone();

				let handle = std::thread::Builder::new()
					.name(format!("mig-{index}"))
					.spawn(move || {
						// Same binding as the policy worker: these threads do the
						// allocate-copy-swap for every migration, so their own
						// placement matters more than anything else here.
						#[cfg(feature = "numa_jemalloc")]
						crate::numa_alloc::bind_worker_thread_if_configured();

						// Completions are tallied here rather than at enqueue
						// time on the worker: `apply_migration` returns `true`
						// only when `Object::set_data` actually ran, so a
						// migration whose object vanished, whose `migrate`
						// declined, or whose `Arc::ptr_eq` guard rejected a
						// superseded copy contributes nothing.
						//
						// Plain non-atomic locals, flushed once per burst. The
						// loop already pays one atomic per item for
						// `CountOnDrop`; a second per-item `fetch_add` would
						// double that, which is exactly what this avoids.
						//
						// Stats-only (`stats`): the tallies, their flush, and the
						// `demotion_accounting` load that classifies a slow move.
						#[cfg(feature = "stats")]
						let mut completed_promotions: u64 = 0;
						#[cfg(feature = "stats")]
						let mut completed_demotions: u64 = 0;

						// Completed CORRECTIVES (`MigrationOrigin::Reconcile`),
						// by destination: counted apart, never as promotions
						// or demotions -- a corrective moves bytes to where
						// the stack already placed the key and displaces
						// nothing.
						#[cfg(feature = "stats")]
						let mut reconciled_to_fast: u64 = 0;
						#[cfg(feature = "stats")]
						let mut reconciled_to_slow: u64 = 0;

						#[cfg(not(feature = "stats"))]
						let _ = &demotion_accounting;

						// Spin-before-park (`receive`), and this consumer's own
						// pair of cache lines for its receive counters;
						// consumers past `MQ_SLOTS` share one, which
						// `RecvCounts::publish`'s deltas tolerate.
						let spin = Duration::from_micros(spin_us());
						let slot = &status.migstats().mq[index % MQ_SLOTS];
						let mut recv_counts = RecvCounts::default();
						let mut ahead = Lookahead::new(prefetch_distance());

						// The completion flush below stays inside the
						// iteration, on an empty channel, BEFORE `_done` counts
						// the item -- so before this consumer spins in the next
						// `receive`, not after. After the spin it would (1)
						// break `flush()`'s contract: `processed` would be
						// released before the counters, so a `flush()` caller
						// could read stale promotions and demotions; (2) hold
						// completions back by up to the window, or for as long
						// as spins keep hitting; and (3) save nothing, since it
						// is one flush per drained burst either way.
						while let Some((key, tier, origin)) = ahead.next(&receiver, spin, &mut recv_counts, slot, &objects) {
							// Test builds: a gate test's paused or paced consumers.
							#[cfg(test)]
							crate::gate::test_hooks::consumer_wait();

							// Counted on every path out of this iteration.
							let _done = CountOnDrop(&processed);
							let _pending = PendingOnDrop(status.migstats(), tier);
							let mut finish = Finish { in_flight: &in_flight, key, landed: false };

							// ict: the inclusive copy tier's copier (`crate::ict`): a copy into DRAM, never a move.
							#[cfg(feature = "tiered_object_map")]
							if tier == Tier::Fast && crate::ict::on() {
								finish.landed = crate::ict::fill(&objects, &status, key);
								continue;
							}

							// ldg: the promotion ledger (`crate::ledger`) charges this promotion's room and its copy to its class.
							let ledgered = tier == Tier::Fast && crate::ledger::on();

							if ledgered {
								crate::ledger::promotion_begin();
							}

							// mr: sampled tiering's promoter makes the fast tier's room first (`crate::sampled_room`).
							// ldg2: `false` when the ledger's victim comparison refused it (`crate::ledger_victim`): then the
							// promotion is not moved and is charged nothing.
							#[cfg(feature = "tiered_object_map")]
							let go = !(tier == Tier::Fast && crate::sampled::on())
								|| crate::sampled_room::make_room_for_promotion(&objects, &status, key);
							#[cfg(not(feature = "tiered_object_map"))]
							let go = true;

							// puf: promote until full (`crate::puf`): its promotions copy only with room, the latch open.
							let puf = crate::puf::consumer_admit(&objects, &status, key, tier);
							let ledger_t0 = if ledgered { crate::ledger::clock() } else { 0 };
							let applied = go && puf.go() && apply_migration_with(&objects, key, tier, status.migstats(), Some(status.gate()));

							puf.done(applied);

							if ledgered && go {
								crate::ledger::promotion_end(ledger_t0, applied);
							}

							if applied {
								finish.landed = true;

								// S5 B2: a landed demotion freed fast bytes (the old
								// copy went when `apply_migration` returned, unless a
								// reader holds it): a set waiting for them is woken
								// now. One load when none waits.
								if tier == Tier::Slow {
									status.gate().note_demotion();
								}

								#[cfg(not(feature = "stats"))]
								let _ = origin;

								#[cfg(feature = "stats")]
								match (origin, tier) {
									(MigrationOrigin::Stack, Tier::Fast) => completed_promotions += 1,

									// Not every completed slow move is a demotion
									// -- see `demotion_accounting`'s doc on the
									// struct. A `Relaxed` load off a line this
									// thread already owns.
									(MigrationOrigin::Stack, Tier::Slow) => {
										if demotion_accounting.load(Ordering::Relaxed) {
											completed_demotions += 1;
										}
									},

									(MigrationOrigin::Reconcile, Tier::Fast) => reconciled_to_fast += 1,
									(MigrationOrigin::Reconcile, Tier::Slow) => reconciled_to_slow += 1,
								}
							}

							// Flush when the burst momentarily drains.
							// `is_empty` is only consulted when there is
							// something to flush, so a burst that completes
							// nothing adds no work at all.
							//
							// Placed before `_done` drops, so the `Release`
							// increment of `processed` publishes these counters
							// too: a `flush()` that has observed `processed`
							// (`Acquire`) is guaranteed to see them.
							#[cfg(feature = "stats")]
							if (completed_promotions | completed_demotions | reconciled_to_fast | reconciled_to_slow) != 0
								&& ahead.held() == 0
								&& receiver.is_empty()
							{
								status.record_hybrid_promotions(completed_promotions);
								status.record_hybrid_demotions(completed_demotions);
								status.record_reconcile_applied(reconciled_to_fast, reconciled_to_slow);

								completed_promotions = 0;
								completed_demotions = 0;
								reconciled_to_fast = 0;
								reconciled_to_slow = 0;

								// And push this thread's epoch bag out, for the same
								// reason the policy worker flushes once per event-loop
								// pass: a completed migration retires the value it
								// displaced, and this thread then blocks in `recv()`
								// holding up to a bag's worth of it (62 objects) until
								// its next burst. Bounded, so it was never a leak -- but
								// at 8 KiB values that is half a megabyte of garbage
								// sitting in an idle thread, which is what `flush` is for.
								//
								// The condition is already exactly right: nothing
								// completed means nothing was retired, and a declined
								// migration frees its copy outright rather than deferring.
							}
						}

						// Channel closed: publish whatever the last burst left.
						#[cfg(feature = "stats")]
						{
							status.record_hybrid_promotions(completed_promotions);
							status.record_hybrid_demotions(completed_demotions);
							status.record_reconcile_applied(reconciled_to_fast, reconciled_to_slow);
						}

						recv_counts.publish(slot);
					});

				match handle {
					Ok(handle) => {
						handles.push(handle);
						senders.push(sender);
					},
					// Partial spawn is still usable: `push` shards over
					// however many consumers actually started, so ordering
					// still holds -- just with less parallelism.
					Err(_) => break,
				}
			}

			if handles.is_empty() {
				return None;
			}

			Some(MigrationQueue {
				senders,
				handles,
				in_flight,
				status: queue_status,
				enqueued: AtomicU64::new(0),
				processed,
				demotion_accounting,
			})
		}

		/// Hands one migration to the consumer that owns this key, tagged with
		/// its origin (an untagged `(key, tier)` is a stack entry), and counts
		/// it in flight in the key's bucket (`InFlight`).
		///
		/// `HashedKey` is already a hash, so the low bits are well distributed
		/// and a modulo is an adequate shard selector. A send failure means
		/// that consumer is gone, which only happens during shutdown; the
		/// stack state is already correct either way, so the copy is dropped.
		pub fn push(&self, item: impl MigrationEntry) {
			let item = item.tagged();

			let Some(first) = self.senders.first() else {
				return;
			};

			// Charge the pending counter BEFORE publishing, not after.
			//
			// `send` is the publication point: the instant it returns, a
			// consumer parked in `recv` owns the item and can run its entire
			// iteration -- including `PendingOnDrop`'s `fetch_sub` -- before
			// this thread reaches the next statement. Charging afterwards let
			// that decrement run before its own increment, which took the
			// counter from 0 to `u64::MAX` and made the `+ 1` inside
			// `record_pending` panic on the checked add in a debug build (and
			// wrap silently in release). The panic killed the policy worker,
			// and a dead policy worker is what strands the TTL worker's
			// `Shutdown` and hangs `PaperCache::drop` in `join` -- the two
			// defects are one chain, not two independent ones.
			//
			// The counters were never mismatched: one increment site, one
			// decrement site, exactly one of each per accepted item. Only the
			// order was wrong. A refused send therefore has to refund the
			// charge, which `PendingOnDrop`'s own `Drop` already knows how to
			// do -- constructing and dropping one is the decrement.
			record_pending(self.status.migstats(), item.1);
			self.in_flight.handed(item.0);

			// Single consumer: one FIFO channel already preserves global
			// order, so there is nothing to shard and the modulo is skipped.
			// Sharding only does work when there is more than one consumer to
			// distribute across.
			if self.senders.len() == 1 {
				match first.send(item).is_ok() {
					true => self
						.record_depth(self.enqueued.fetch_add(1, Ordering::Release) + 1),
					false => self.refuse(item),
				}

				return;
			}

			let shard = (item.0 % self.senders.len() as HashedKey) as usize;

			match self.senders[shard].send(item).is_ok() {
				true => self
					.record_depth(self.enqueued.fetch_add(1, Ordering::Release) + 1),
				false => self.refuse(item),
			}
		}

		/// A refused send: both charges `push` made, refunded.
		fn refuse(&self, item: TaggedMigration) {
			drop(PendingOnDrop(self.status.migstats(), item.1));
			self.in_flight.refund(item.0);
		}

		/// Updates the cache's high-water mark from an enqueue count.
		///
		/// Stats-only (`stats`): the enqueue count is the caller's either way.
		#[inline]
		fn record_depth(&self, _enqueued: u64) {
			stat! {
				let depth = _enqueued.saturating_sub(self.processed.load(Ordering::Acquire));

				self.status.migstats().queue_depth_max.fetch_max(depth, Ordering::Relaxed);
			}
		}

		/// Tells the consumers whether a completed `Tier::Slow` move counts as a
		/// demotion for the policy stack that is about to hand them work -- see
		/// `demotion_accounting`'s doc on the struct.
		///
		/// One `Relaxed` store per `apply_tier_migrations` pass, not per
		/// migration. The value is constant for the life of a hybrid cache (its
		/// policy is fixed when it is built), so this is a cheap way
		/// to keep the consumers policy-agnostic rather than a hot write.
		pub fn set_demotion_accounting(&self, enabled: bool) {
			self.demotion_accounting.store(enabled, Ordering::Relaxed);
		}

		/// Blocks until every migration handed to the pool so far has been
		/// applied or discarded.
		///
		/// With the queue enabled `apply_tier_migrations` returns as soon as
		/// the batch is handed off, so the policy stack's tier tags are
		/// up to date before the bytes have physically moved. Callers that
		/// need the two to agree -- tests asserting on buffer contents, or a
		/// caller about to measure tier residency -- call this first.
		pub fn flush(&self) {
			let target = self.enqueued.load(Ordering::Acquire);

			while self.processed.load(Ordering::Acquire) < target {
				std::thread::yield_now();
			}
		}
	}

	impl Drop for MigrationQueue {
		fn drop(&mut self) {
			// Close the channel first so consumers finish the backlog and
			// then exit, rather than being detached mid-copy.
			self.senders.clear();

			for handle in self.handles.drain(..) {
				let _ = handle.join();
			}
		}
	}

	#[cfg(test)]
	mod tests {
		use super::*;
		use crossbeam_channel::bounded;

		/// A rendezvous channel parks the producer inside `push` at exactly the
		/// send, which makes the charge-then-publish ordering observable with no
		/// race at all: while the producer is parked, the item is not yet visible
		/// to any consumer, so the pending counter must already show it.
		///
		/// Against a `push` that charges AFTER the send this fails on the first
		/// assertion, and it fails deterministically rather than flakily.
		/// NEEDS THE PROCESS TO ITSELF, and is `#[ignore]`d for it. Run with
		/// `--ignored --exact --test-threads=1`.
		///
		/// It read the process-global `PENDING_DEMOTE` as a delta, but the
		/// threads that move it are other tests' migration CONSUMERS, not
		/// their test bodies -- so a shared lock between tests did not
		/// serialise anything that matters. Observed failing four runs in ten
		/// with `left: 1, right: 2`: a consumer elsewhere decremented between
		/// the baseline read and the check. It reads the queue's own cache's
		/// `pending_demote` now (S8), which no other test's consumer touches;
		/// the assertion is exact on purpose, because a `>=` form would pass
		/// against the unfixed `push` whenever the counter happened to be
		/// non-zero, which is the entire discrimination this test exists for.
		#[test]
		#[ignore]
		fn push_charges_pending_before_the_item_can_reach_a_consumer() {
			let (sender, receiver) = bounded::<TaggedMigration>(0);
			let in_flight = Arc::new(InFlight::new());

			let status = Arc::new(
				crate::status::AtomicStatus::new(
					1_000_000,
					&[crate::PaperPolicy::LruCompactHybrid],
					crate::PaperPolicy::LruCompactHybrid,
				)
				.unwrap(),
			);

			let queue = MigrationQueue {
				senders: vec![sender],
				handles: Vec::new(),
				in_flight: in_flight.clone(),
				status: status.clone(),
				enqueued: AtomicU64::new(0),
				processed: Arc::new(AtomicU64::new(0)),
				demotion_accounting: Arc::new(AtomicBool::new(true)),
			};

			// The cache's own gauge: measured as a delta all the same.
			let before = status.migstats().pending_demote.load(Ordering::Acquire);

			let parked = Arc::new(AtomicBool::new(false));
			let signal = parked.clone();

			let producer = std::thread::spawn(move || {
				signal.store(true, Ordering::Release);
				queue.push((7, Tier::Slow))
			});

			// The producer signals immediately before `push`, and the rendezvous
			// nothing has received from is the only place `push` can block, so
			// once the flag is up it is parked at the send within a few hundred
			// nanoseconds. The sleep is many orders of magnitude more than that.
			while !parked.load(Ordering::Acquire) {
				std::thread::yield_now();
			}

			std::thread::sleep(std::time::Duration::from_millis(250));

			let charged = status.migstats().pending_demote.load(Ordering::Acquire);

			// Checked BEFORE the decrement below, so an unfixed `push` is reported
			// as the ordering bug it is rather than as a mystery panic on the
			// producer thread -- and so a failing run does not leave the global
			// counter wrapped underneath every other test in this binary.
			assert_eq!(
				charged,
				before + 1,
				"`push` published the item before charging it: a consumer that \
				 dequeues inside that window decrements a counter which was never \
				 incremented, wrapping it to u64::MAX and panicking the next enqueue",
			);

			// Now take the item and pay the charge back exactly as the consumer
			// loop does. This is the unmatched-decrement sequence itself: against
			// the unfixed `push` it wraps the counter and the producer's own
			// `record_pending` panics on the checked add, so the join below fails
			// too. Against the fixed one the pair is balanced and the counter is
			// left exactly as this test found it.
			let (key, tier, _origin) = receiver
				.recv()
				.expect("the producer must still be parked in `send`");

			drop(PendingOnDrop(status.migstats(), tier));
			in_flight.finished(key, false);
			assert_eq!(in_flight.total_pending(), 0, "the bucket's charge was paid back too");

			producer.join().expect("`push` must not panic");

			assert_eq!(key, 7);
			assert_eq!(tier, Tier::Slow);
			assert_eq!(status.migstats().pending_demote.load(Ordering::Acquire), before);
		}

		/// `MIG_SPIN_US`: unset is the default, a whole number of microseconds
		/// up to `MAX_SPIN_US` is taken as given (0 included: no spin), a larger
		/// one -- too large for a `u64` included -- is clamped to the cap with a
		/// note, and anything else is ignored with a note and the default applies.
		#[test]
		fn mig_spin_us_takes_whole_microseconds_up_to_a_cap_and_notes_what_it_clamps_or_ignores() {
			assert_eq!(spin_us_from(None), (DEFAULT_SPIN_US, None));
			assert_eq!(spin_us_from(Some("0")), (0, None));
			assert_eq!(spin_us_from(Some("200")), (200, None));
			assert_eq!(spin_us_from(Some("10000")), (MAX_SPIN_US, None), "the cap itself is taken as given");

			for value in ["10001", "1000000", "18446744073709551615", "18446744073709551616", "99999999999999999999999"] {
				let (spin, note) = spin_us_from(Some(value));

				assert_eq!(spin, MAX_SPIN_US, "{value:?}");
				assert_eq!(
					note.as_deref(),
					Some(format!("MIG_SPIN_US={value:?} clamped to {MAX_SPIN_US} us, the most it may ask for").as_str()),
					"{value:?}",
				);
			}

			for value in ["", "-5", "1.5", "50us", " 50", "-18446744073709551616", "99999999999999999999999us"] {
				let (spin, note) = spin_us_from(Some(value));

				assert_eq!(spin, DEFAULT_SPIN_US, "{value:?}");
				assert!(
					note.as_deref().is_some_and(|note| note.starts_with(&format!("MIG_SPIN_US={value:?} ignored: "))),
					"{value:?}: {note:?}",
				);
			}
		}

		/// `receive`'s three phases, driven directly so both spin settings run
		/// in one process whatever `MIG_SPIN_US` says. A spin window far longer
		/// than any wait here: a hit cannot turn into a block because the box
		/// is loaded.
		const LONG_SPIN: Duration = Duration::from_secs(30);

		/// Waits until `counter` reaches `at_least`. The receiver publishes
		/// right before it spins and right before it blocks, so a slot counter
		/// is a deterministic "it is spinning / in `recv` now" signal.
		fn await_counter(counter: &AtomicU64, at_least: u64) {
			let deadline = Instant::now() + Duration::from_secs(10);

			while counter.load(Ordering::Acquire) < at_least {
				assert!(Instant::now() < deadline, "the receiver never reached the expected phase");
				std::thread::yield_now();
			}
		}

		#[test]
		fn ready_items_take_no_idle_path_and_a_backlog_outlives_the_disconnect() {
			for spin in [Duration::ZERO, LONG_SPIN] {
				let (sender, receiver) = unbounded::<u32>();
				let slot = MqSlot::default();
				let mut counts = RecvCounts::default();

				sender.send(1).unwrap();
				sender.send(2).unwrap();

				assert_eq!(receive(&receiver, spin, &mut counts, &slot), Some(1));

				// Disconnected with one item left: it is still handed out, as
				// `recv` would, and only then does the loop end -- at once,
				// without spinning or blocking.
				drop(sender);

				assert_eq!(receive(&receiver, spin, &mut counts, &slot), Some(2));
				assert_eq!(receive(&receiver, spin, &mut counts, &slot), None);
				assert_eq!(counts, RecvCounts::default(), "{spin:?}: no idle path was taken");
			}
		}

		#[test]
		#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
		fn a_send_inside_the_spin_window_is_a_spin_hit_not_a_block() {
			let (sender, receiver) = unbounded::<u32>();
			let slot = Arc::new(MqSlot::default());

			// A marker the spin-start publish carries out: once the producer
			// sees it, the receiver is past its ready `try_recv` and spinning.
			let mut counts = RecvCounts { block_ns: 1, ..RecvCounts::default() };

			let producer = {
				let slot = slot.clone();

				std::thread::spawn(move || {
					await_counter(&slot.block_ns, 1);
					sender.send(7).unwrap();
					sender
				})
			};

			assert_eq!(receive(&receiver, LONG_SPIN, &mut counts, &slot), Some(7));
			assert_eq!((counts.spin_hits, counts.blocks, counts.block_ns), (1, 0, 0));
			assert!(counts.spin_ns > 0);

			// Not published until the next idle path, which a disconnect during
			// the spin is: it ends the loop without blocking.
			assert_eq!(slot.spin_hits.load(Ordering::Relaxed), 0);

			let sender = producer.join().unwrap();
			let dropper = {
				let slot = slot.clone();

				std::thread::spawn(move || {
					await_counter(&slot.spin_hits, 1);
					drop(sender);
				})
			};

			assert_eq!(receive(&receiver, LONG_SPIN, &mut counts, &slot), None);
			dropper.join().unwrap();

			assert_eq!(slot.spin_hits.load(Ordering::Relaxed), 1, "published when the second spin began");
			assert_eq!(slot.blocks.load(Ordering::Relaxed), 0, "a disconnect mid-spin never blocks");
			assert_eq!((counts.spin_hits, counts.blocks), (0, 0));
		}

		#[test]
		#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
		fn an_expired_spin_or_no_spin_falls_back_to_the_blocking_recv() {
			for spin in [Duration::ZERO, Duration::from_millis(1)] {
				let (sender, receiver) = unbounded::<u32>();
				let slot = Arc::new(MqSlot::default());
				let mut counts = RecvCounts::default();

				// Sends only once the receiver has published its block, so the
				// item can only arrive through the blocking `recv`.
				let producer = {
					let slot = slot.clone();

					std::thread::spawn(move || {
						await_counter(&slot.blocks, 1);
						sender.send(9).unwrap();
						sender
					})
				};

				assert_eq!(receive(&receiver, spin, &mut counts, &slot), Some(9));

				let sender = producer.join().unwrap();

				assert_eq!(slot.blocks.load(Ordering::Relaxed), 1, "{spin:?}");
				assert_eq!(slot.spin_hits.load(Ordering::Relaxed), 0, "{spin:?}");
				assert_eq!(counts.blocks, 0, "{spin:?}: published before blocking");
				assert!(counts.block_ns > 0, "{spin:?}: the block's time is local until the next publish");

				match spin.is_zero() {
					true => assert_eq!(slot.spin_ns.load(Ordering::Relaxed), 0, "no spin at all"),
					false => assert!(slot.spin_ns.load(Ordering::Relaxed) >= 1_000_000, "the whole window was spun"),
				}

				// The shutdown path: a blocked receiver sees the disconnect.
				let dropper = {
					let slot = slot.clone();

					std::thread::spawn(move || {
						await_counter(&slot.blocks, 2);
						drop(sender);
					})
				};

				assert_eq!(receive(&receiver, spin, &mut counts, &slot), None);
				dropper.join().unwrap();

				counts.publish(&slot);
				assert_eq!(slot.blocks.load(Ordering::Relaxed), 2, "{spin:?}");
				assert!(slot.block_ns.load(Ordering::Relaxed) > 0, "{spin:?}");
			}
		}
	}

}

/// The migration and eviction statistics of ONE cache: batch-size histograms
/// for tier migrations and evictions (to decide whether parallelising the
/// migration copies is worthwhile on a given trace), the migration queue's
/// depth, backlog and dispositions, and the reconcile's counters. Buckets are
/// log2: [0]=0, [1]=1, [2]=2-3, [3]=4-7 ... [15]=16384+. Dumped to stderr
/// periodically, and once at shutdown, as `MIGSTATS` lines of this cache's
/// own; exported through `HybridStats`.
///
/// PER CACHE (S8): the block is built with the cache's `AtomicStatus`, which
/// its policy worker, its migration consumers and its clients all hold, so it
/// starts at zero with each cache and reports only that cache's own work -- a
/// second cache in one process no longer reports its predecessors' totals too
/// (until S8 these were process-global statics: "each policy run should reset
/// all cache state"). Its counters are cumulative since the cache was built; a
/// `wipe()` does not reset them (entries may still be in flight, which the
/// gauges describe). What stays process-wide is what is: the clock origin of
/// `t_ms` below (`mark_origin`), the physical fast-tier byte counter P and the
/// allocators' state.
pub mod migstats {
	// Without `stats` the dump, its pacing and the helpers only it calls are
	// never reached (`dump` prints one `stats=off` line).
	#![cfg_attr(not(feature = "stats"), allow(dead_code))]

	use std::sync::atomic::{AtomicU64, Ordering};
	use std::sync::OnceLock;
	use std::time::Instant;

	/// Buckets of the batch-size histograms.
	pub(crate) const NB: usize = 16;

	/// Consumer slots in `Stats::mq`: consumer `i` uses slot `i % MQ_SLOTS`.
	/// 32, the largest array `Default` is derived for, and well past the
	/// consumer counts measured (2 by default, 8 at most).
	#[cfg(feature = "hybrid_cache_common")]
	pub const MQ_SLOTS: usize = 32;

	/// One migration consumer's receive counters (`migration_queue::
	/// RecvCounts`, published there), on a pair of cache lines of its own so
	/// no two consumers ever write one line.
	#[cfg(feature = "hybrid_cache_common")]
	#[derive(Default)]
	#[repr(align(128))]
	pub struct MqSlot {
		/// Items received during a spin-before-park: hand-offs that found the
		/// consumer awake.
		pub spin_hits: AtomicU64,
		/// Blocking `recv`s entered on an empty channel (possible parks).
		/// Published last, `Release`, by `RecvCounts::publish`.
		pub blocks: AtomicU64,
		/// Nanoseconds spent spinning, and inside the blocking `recv`s.
		pub spin_ns: AtomicU64,
		pub block_ns: AtomicU64,
	}

	/// One cache's migration and eviction statistics. See the module doc.
	#[derive(Default)]
	pub struct Stats {
		/// Batch-size histograms, by log2 bucket: the demotions and the
		/// promotions each drain handed on (after `split_tier_migrations`, the
		/// stacks' decisions only -- correctives are counted below), and the
		/// objects each eviction pass removed.
		pub demo: [AtomicU64; NB],
		pub promo: [AtomicU64; NB],
		pub evict: [AtomicU64; NB],
		pub demo_tot: AtomicU64,
		pub promo_tot: AtomicU64,
		pub evict_tot: AtomicU64,

		/// Drained migration entries `split_tier_migrations` dropped because a
		/// later entry in the SAME drain named the same key for the OTHER tier
		/// -- the intents that never reach `demo`/`promo` above. So a drain's
		/// entries are `demo_tot + promo_tot + coalesced_tot` plus the
		/// correctives kept, `reconcile_queued_to_slow +
		/// reconcile_queued_to_fast` (below), and a promote-then-demote pair
		/// for one key shows up here as 1 rather than as a promote copy undone
		/// by a demote copy. A same-tier duplicate is not dropped: it is counted
		/// in `demo`/`promo` (or, a corrective, in `reconcile_queued_*`) like
		/// any other entry, and declines.
		pub coalesced_tot: AtomicU64,

		/// Corrective migrations the policy worker's reconcile QUEUED (S3; see
		/// `Observed`): a `set` whose value was built in the slow tier for a key
		/// the stack places fast (`reconcile_set_to_fast`) or the reverse
		/// (`reconcile_set_to_slow`), and a hit served from the slow tier on a
		/// key the stack places fast -- the heal (`reconcile_get_to_fast`). Each
		/// is one queue entry pushed behind whatever the stack queued for the
		/// key; one that finds the bytes already moved is declined by its
		/// consumer, so these count intents, as `demo`/`promo` do. Printed on a
		/// MIGSTATS line of their own and exported by `HybridStats`.
		#[cfg(feature = "hybrid_cache_common")]
		pub reconcile_set_to_fast: AtomicU64,
		#[cfg(feature = "hybrid_cache_common")]
		pub reconcile_set_to_slow: AtomicU64,
		#[cfg(feature = "hybrid_cache_common")]
		pub reconcile_get_to_fast: AtomicU64,

		/// Correctives the NEW-KEY RULE alone queued (`PolicyWorker::
		/// handle_set`): a key (re-)admitted as new while a migration of its
		/// bucket was in flight, or had landed since the value was published,
		/// and whose value was built where the stack places it -- queued only
		/// so that it lands LAST, behind whatever stale entry of the key may
		/// still be queued. A corrective the built tier asked for anyway is
		/// `reconcile_set_to_*`. Intents.
		#[cfg(feature = "hybrid_cache_common")]
		pub reconcile_set_new_key: AtomicU64,

		/// Hits served from the slow tier whose HEAL the worker skipped because
		/// something of the key's in-flight bucket was busy (`Observed`'s heal
		/// rule): no `placement_of` probe and no corrective. An UPPER BOUND on
		/// the heals skipped, not a count of them -- the placement is not read
		/// for these hits (not reading it is the point), so a hit on a key
		/// placed slow, or on a key whose own promotion is what is in flight, is
		/// counted although it needed no heal. Under a backlog it is most
		/// slow-served hits: with D entries in flight a bucket is busy with
		/// probability about 1 - e^(-D/16384) (`migration_queue::InFlight`), and
		/// heals are then effectively off until the backlog drains. Not a
		/// corrective, so in no `reconcile_queued_*` sum.
		#[cfg(feature = "hybrid_cache_common")]
		pub reconcile_get_heal_skipped: AtomicU64,

		/// With the heal off (corrections off, `Observed`): the slow-served
		/// hits sampled, one in `LAGGING_PROBE_EVERY` (`lagging_probe_samples`),
		/// and of those the ones the heal WOULD have promoted -- placed fast,
		/// nothing of the bucket in flight, nothing in the drain promoting the
		/// key -- whose bytes are still slow when the worker looks
		/// (`lagging_probe`): values left lagging by a stale move, or by a
		/// design breaking the `placement_of` contract. Never queued.
		#[cfg(feature = "hybrid_cache_common")]
		pub lagging_probe_samples: AtomicU64,
		#[cfg(feature = "hybrid_cache_common")]
		pub lagging_probe: AtomicU64,

		/// The stack-versus-physical fast-tier divergence: P (the process's
		/// physical fast-tier bytes, `crate::phys::observe`) minus the stack's
		/// `fast_bytes_used`, sampled by the policy worker every pass
		/// (`instrument_pass`): the last sample, and the lowest and highest
		/// (both start at 0). Pending demotions and stranded values push it up,
		/// pending promotions and lagging values pull it down; 0 at a quiescent,
		/// clean, one-cache process. Written by the worker only.
		#[cfg(feature = "hybrid_cache_common")]
		pub fast_div: std::sync::atomic::AtomicI64,
		#[cfg(feature = "hybrid_cache_common")]
		pub fast_div_min: std::sync::atomic::AtomicI64,
		#[cfg(feature = "hybrid_cache_common")]
		pub fast_div_max: std::sync::atomic::AtomicI64,

		/// Reconcile-origin entries (`MigrationOrigin::Reconcile`: the worker's
		/// correctives, in every store) handed on after `split_tier_migrations`,
		/// by destination -- their own intent counters, kept OUT of
		/// `demo`/`promo`, which count the stacks' policy decisions. A drain's
		/// entries are `demo_tot + promo_tot + reconcile_queued_to_slow +
		/// reconcile_queued_to_fast + coalesced_tot`.
		#[cfg(feature = "hybrid_cache_common")]
		pub reconcile_queued_to_fast: AtomicU64,
		#[cfg(feature = "hybrid_cache_common")]
		pub reconcile_queued_to_slow: AtomicU64,

		/// Reconcile-origin entries that LANDED -- moved a value's bytes -- on a
		/// consumer or inline, by destination. Never promotions or demotions: a
		/// corrective moves bytes to where the stack already placed the key, and
		/// displaces nothing. Since the cache was built: a `wipe()` does not
		/// reset these, which is the difference from `HybridStats::
		/// reconcile_applied_*` (the status's own pair, reset with the request
		/// counters).
		#[cfg(feature = "hybrid_cache_common")]
		pub reconcile_applied_to_fast: AtomicU64,
		#[cfg(feature = "hybrid_cache_common")]
		pub reconcile_applied_to_slow: AtomicU64,

		/// High-water mark of `enqueued - processed`, i.e. the deepest the pool
		/// has ever fallen behind. Purely observational (unlike the per-queue
		/// counters that drive `flush`), so a run can report whether the queue
		/// ever actually backed up.
		#[cfg(feature = "hybrid_cache_common")]
		pub queue_depth_max: AtomicU64,

		/// Largest single batch ever handed to the consumers, in entries.
		///
		/// `queue_depth_max` alone cannot separate the two ways a queue gets
		/// deep: one big slug, or sustained overproduction. When the consumers
		/// keep up, `queue_depth_max` is set by the largest BURST and this is the
		/// number that explains it; when they do not, `queue_depth_max` runs far
		/// past any burst and the queue is throughput-bound instead. Mean batch
		/// size cannot tell them apart -- it was identical (2.8) across two
		/// designs whose `queue_depth_max` differed 3.4x.
		#[cfg(feature = "hybrid_cache_common")]
		pub burst_max: AtomicU64,

		/// Migrations enqueued but not yet applied, split by destination tier.
		///
		/// These are the PHYSICAL mis-placement: a pending `Tier::Slow` entry is
		/// an object the policy stack already counts as slow and has already
		/// removed from `fast_used`, whose bytes are still in DRAM. A pending
		/// `Tier::Fast` is the reverse.
		///
		/// The stack cannot account any other way -- `settle_fast_tier` reads
		/// `fast_used` to decide whether to keep demoting, so completion-time
		/// accounting would make it drain the entire fast tier in one pass, never
		/// seeing its own decisions register. So `fast_used` is INTENT by
		/// necessity, and these two counters are the gap between intent and
		/// placement.
		///
		/// That gap is not only a reporting error. It biases latency: an object
		/// the stack believes is in Optane but which is physically still in DRAM
		/// is SERVED FROM DRAM, so a tiered run reports more fast-tier-speed hits
		/// than its own tier assignment implies, and the bias grows with the
		/// backlog.
		///
		/// Gauges of THIS cache's queue; the process-wide sums, which
		/// `crate::phys::pending_migrations` reads, are `migration_queue::
		/// PENDING_DEMOTE` and `PENDING_PROMOTE`.
		#[cfg(feature = "hybrid_cache_common")]
		pub pending_demote: AtomicU64,
		#[cfg(feature = "hybrid_cache_common")]
		pub pending_promote: AtomicU64,
		#[cfg(feature = "hybrid_cache_common")]
		pub pending_demote_max: AtomicU64,
		#[cfg(feature = "hybrid_cache_common")]
		pub pending_promote_max: AtomicU64,

		/// Peak of `pending_demote - pending_promote`, sampled together.
		///
		/// The DRAM overrun is the NET mis-placement -- pending demotions are
		/// bytes still in DRAM, pending promotions are bytes still in Optane, and
		/// they cancel. Subtracting the two separate high-water marks is wrong:
		/// they need not peak at the same instant, so their difference is neither
		/// the peak of the difference nor the difference at any single moment.
		/// This samples both counters at one point and takes the maximum of the
		/// result.
		#[cfg(feature = "hybrid_cache_common")]
		pub pending_net_max: AtomicU64,

		/// The three ways `apply_migration` moves nothing, counted separately,
		/// and the one way it does.
		///
		/// The first three together measure how much of the queue is WASTED work
		/// -- entries the consumers pay a dequeue, a lock and a lookup for, and
		/// which copy no bytes. `mig_gone` is an object evicted while its
		/// migration sat in the queue; `mig_declined` is one already in the tier
		/// the entry asks for, which happens when an earlier entry for the same
		/// key already moved it; `mig_superseded` is a value replaced by a `set`
		/// mid-copy.
		///
		/// `mig_declined` counts less than it used to. `split_tier_migrations`
		/// already drops, inside one drain, every entry that a later entry for
		/// the other tier supersedes, so a key reversed within a drain no longer
		/// reaches the queue as a pair. What reaches it now is chiefly redundancy
		/// ACROSS drains (an entry for a key that an entry from an earlier drain
		/// already moved), same-tier duplicates within a drain (kept on purpose:
		/// the second declines), and the overwrite-restore no-op -- a `(k, Fast)`
		/// that finds the value a `set` built in DRAM. `mig_gone`, and the
		/// cross-drain part of `mig_declined`, are what a key-keyed pending map
		/// spanning drains would still drop before dispatch.
		#[cfg(feature = "hybrid_cache_common")]
		pub mig_gone: AtomicU64,
		#[cfg(feature = "hybrid_cache_common")]
		pub mig_declined: AtomicU64,
		#[cfg(feature = "hybrid_cache_common")]
		pub mig_superseded: AtomicU64,
		#[cfg(feature = "hybrid_cache_common")]
		pub mig_applied: AtomicU64,

		/// The migration consumers' receive counters, one slot per consumer
		/// (spin-before-park, `migration_queue::receive`); summed on the
		/// `MIGSTATS mq_*` line.
		#[cfg(feature = "hybrid_cache_common")]
		pub mq: [MqSlot; MQ_SLOTS],

		/// Times the eviction loop fell back to evicting a random object because
		/// the policy stack had no candidate (`Removal::fallback_victim`): that
		/// path drops the object from the map WITHOUT removing it from the stack.
		/// INSTRUMENTATION, this cache's own; `crate::ERASE_FALLBACK` is the
		/// process-wide total.
		pub erase_fallbacks: AtomicU64,

		/// `apply_migration_batches` calls (`mig_calls` on the MIGSTATS line)
		/// and eviction passes that ended (`evict_calls`); they pace the
		/// periodic dump.
		pub calls: AtomicU64,
		pub ecalls: AtomicU64,

		/// The worker loop's DIVERGE sampler: passes seen, so one in 4096 is
		/// sampled.
		pub diverge_tick: AtomicU64,

		/// Paces the periodic dump: the instant of the first call that checked
		/// the clock, and the millisecond (since it) of the last dump.
		start: OnceLock<Instant>,
		last_dump_ms: AtomicU64,
	}

	/// The origin of every instrumentation line's `t_ms` -- MIGSTATS here,
	/// DIVERGE and MEMTS in the worker loop -- so the three series share one
	/// clock. Set by the first `PolicyWorker` built in the process
	/// (`mark_origin`), i.e. when the first cache is constructed: in the
	/// one-cache process the server and the benchmark run, `t_ms` is the time
	/// since that cache started. PROCESS-WIDE, deliberately: a clock, not a
	/// count, and the lines of several caches in one process are ordered by it.
	static ORIGIN: OnceLock<Instant> = OnceLock::new();

	pub fn mark_origin() {
		ORIGIN.get_or_init(Instant::now);
	}

	/// Milliseconds since `ORIGIN`.
	pub fn t_ms() -> u64 {
		ORIGIN.get_or_init(Instant::now).elapsed().as_millis() as u64
	}

	fn bucket(n: usize) -> usize {
		if n == 0 { return 0; }
		let b = (usize::BITS - n.leading_zeros()) as usize;
		if b >= NB { NB - 1 } else { b }
	}

	/// Stats-only (`stats`), like every counter of this block but the
	/// gauges named in `PendingOnDrop`.
	#[inline]
	pub fn rec(_h: &[AtomicU64; NB], _tot: &AtomicU64, _n: usize) {
		stat! {
			_h[bucket(_n)].fetch_add(1, Ordering::Relaxed);
			_tot.fetch_add(_n as u64, Ordering::Relaxed);
		}
	}

	/// A histogram read out.
	#[cfg(feature = "hybrid_cache_common")]
	pub(crate) fn read(h: &[AtomicU64; NB]) -> [u64; NB] {
		std::array::from_fn(|i| h[i].load(Ordering::Relaxed))
	}

	/// Wall-clock interval between periodic dumps.
	const DUMP_INTERVAL_MS: u64 = 10_000;

	/// Reading the clock on every call would cost more than the
	/// instrumentation measures -- a full cluster12 lfu run makes ~445M
	/// `tick` calls -- so the clock is consulted once per this many calls.
	/// Cheap enough to stay in the hot path, frequent enough that a variant
	/// making relatively few migration calls still dumps regularly.
	const CLOCK_CHECK_MASK: u64 = 0xFFF;

	impl Stats {
		/// `(reconcile_set_to_fast, reconcile_set_to_slow, reconcile_get_to_fast,
		/// reconcile_set_new_key, reconcile_get_heal_skipped)`.
		#[cfg(feature = "hybrid_cache_common")]
		pub fn reconciled(&self) -> (u64, u64, u64, u64, u64) {
			(
				self.reconcile_set_to_fast.load(Ordering::Relaxed),
				self.reconcile_set_to_slow.load(Ordering::Relaxed),
				self.reconcile_get_to_fast.load(Ordering::Relaxed),
				self.reconcile_set_new_key.load(Ordering::Relaxed),
				self.reconcile_get_heal_skipped.load(Ordering::Relaxed),
			)
		}

		/// Counts reconcile-origin entries handed on after the split.
		#[cfg(feature = "hybrid_cache_common")]
		pub(crate) fn reconcile_queued(&self, _to_fast: usize, _to_slow: usize) {
			stat! {
				if _to_fast != 0 {
					self.reconcile_queued_to_fast.fetch_add(_to_fast as u64, Ordering::Relaxed);
				}

				if _to_slow != 0 {
					self.reconcile_queued_to_slow.fetch_add(_to_slow as u64, Ordering::Relaxed);
				}
			}
		}

		/// Counts reconcile-origin entries that landed.
		#[cfg(feature = "hybrid_cache_common")]
		pub(crate) fn reconcile_applied(&self, _to_fast: u64, _to_slow: u64) {
			stat! {
				if _to_fast != 0 {
					self.reconcile_applied_to_fast.fetch_add(_to_fast, Ordering::Relaxed);
				}

				if _to_slow != 0 {
					self.reconcile_applied_to_slow.fetch_add(_to_slow, Ordering::Relaxed);
				}
			}
		}

		/// `(pending_demote, pending_promote)`: entries of THIS cache handed to
		/// the consumers and not finished yet. The MEMTS line's `pending_net`.
		#[cfg(feature = "hybrid_cache_common")]
		pub(crate) fn pending(&self) -> (u64, u64) {
			(self.pending_demote.load(Ordering::Acquire), self.pending_promote.load(Ordering::Acquire))
		}

		/// `MIGSTATS mq_spin_us=.. mq_spin_hits=.. mq_blocks=.. mq_spin_ns=..
		/// mq_block_ns=.. t_ms=..`: the window in force (`MIG_SPIN_US`) and
		/// every consumer slot summed. `mq_blocks` is the blocking `recv`s
		/// entered on an empty channel, each a possible park and so a futex
		/// wake for the next `send`; `mq_spin_hits` the items the spin caught
		/// instead. A consumer publishes only when it goes idle, so a dump
		/// taken mid-burst lags by that burst.
		#[cfg(feature = "hybrid_cache_common")]
		pub(crate) fn mq_line(&self, t_ms: u64) -> String {
			let sum = |field: fn(&MqSlot) -> &AtomicU64| -> u64 {
				self.mq.iter().map(|slot| field(slot).load(Ordering::Relaxed)).sum()
			};

			format!(
				"MIGSTATS mq_spin_us={} mq_spin_hits={} mq_blocks={} mq_spin_ns={} mq_block_ns={} t_ms={t_ms}",
				crate::worker::policy::migration_queue::spin_us(),
				sum(|slot| &slot.spin_hits),
				sum(|slot| &slot.blocks),
				sum(|slot| &slot.spin_ns),
				sum(|slot| &slot.block_ns),
			)
		}

		#[cfg(feature = "stats")]
		fn maybe_dump(&self, counter_value: u64) {
			if counter_value & CLOCK_CHECK_MASK != 0 {
				return;
			}

			let start = self.start.get_or_init(Instant::now);
			let now_ms = start.elapsed().as_millis() as u64;
			let last = self.last_dump_ms.load(Ordering::Relaxed);

			if now_ms.saturating_sub(last) < DUMP_INTERVAL_MS {
				return;
			}

			// Whichever thread wins the swap does the dump; the others skip it
			// rather than interleaving four `eprintln!`s into the same stderr.
			if self.last_dump_ms
				.compare_exchange(last, now_ms, Ordering::Relaxed, Ordering::Relaxed)
				.is_ok()
			{
				self.dump();
			}
		}

		/// Emits the final totals.
		///
		/// The periodic path above is for progress, not totals: it was
		/// previously keyed on `CALLS % 5_000_000`, which meant a variant making
		/// fewer than 5M migration calls dumped exactly once -- at call #0,
		/// before any work had happened -- and its "totals" were a snapshot of
		/// an empty run. That produced a reported `queue_depth_max=0` and
		/// `demo_tot=94,519` for a 530M-record lru run, both meaningless. Called
		/// on worker shutdown so every run ends with real numbers regardless of
		/// its call volume.
		pub fn dump_final(&self) {
			self.dump();
		}

		/// One migration drain handed on (`mig_calls`); paces the periodic dump.
		/// Stats-only (`stats`), the dump with it.
		#[cfg(feature = "hybrid_cache_common")]
		#[inline]
		pub fn tick(&self) {
			stat!(self.maybe_dump(self.calls.fetch_add(1, Ordering::Relaxed)););
		}

		/// One eviction pass ended (`evict_calls`), after every event of every
		/// cache; paces the periodic dump. Stats-only (`stats`).
		#[inline]
		pub fn etick(&self) {
			stat!(self.maybe_dump(self.ecalls.fetch_add(1, Ordering::Relaxed)););
		}

		/// This cache's `MIGSTATS` lines, to stderr. The format is what it
		/// was when the counters were process-global; there is no cache
		/// identifier, so the lines of several caches in one process are told
		/// apart by their order and `t_ms` alone.
		///
		/// Without `stats` nothing was counted, so the one line
		/// `MIGSTATS stats=off t_ms=..` says so instead of printing zeros.
		pub fn dump(&self) {
			#[cfg(not(feature = "stats"))]
			{
				eprintln!("MIGSTATS stats=off t_ms={}", t_ms());
				return;
			}

			#[cfg(feature = "stats")]
			for line in self.lines(t_ms()) {
				eprintln!("{line}");
			}
		}

		/// The lines `dump` prints, stamped `t_ms`.
		pub(crate) fn lines(&self, t_ms: u64) -> Vec<String> {
			let f = |h: &[AtomicU64; NB]| (0..NB)
				.map(|i| h[i].load(Ordering::Relaxed).to_string())
				.collect::<Vec<_>>().join(",");

			let mut lines = Vec::new();

			// One timestamp for the whole block, appended as the LAST field of
			// every line -- the same rule `coalesced_tot` follows below, so every
			// existing field keeps its place for a `key=value` reader.

			#[cfg(feature = "hybrid_cache_common")]
			lines.push(format!(
				"MIGSTATS queue_depth_max={} burst_max={} pending_demote_max={} pending_promote_max={} t_ms={t_ms}",
				self.queue_depth_max.load(Ordering::Relaxed),
				self.burst_max.load(Ordering::Relaxed),
				self.pending_demote_max.load(Ordering::Relaxed),
				self.pending_promote_max.load(Ordering::Relaxed),
			));

			#[cfg(feature = "hybrid_cache_common")]
			lines.push(format!(
				"MIGSTATS pending_net_max={} t_ms={t_ms}",
				self.pending_net_max.load(Ordering::Relaxed),
			));

			#[cfg(feature = "hybrid_cache_common")]
			lines.push(format!(
				"MIGSTATS applied={} gone={} declined={} superseded={} t_ms={t_ms}",
				self.mig_applied.load(Ordering::Relaxed),
				self.mig_gone.load(Ordering::Relaxed),
				self.mig_declined.load(Ordering::Relaxed),
				self.mig_superseded.load(Ordering::Relaxed),
			));

			// `coalesced_tot` goes LAST but for `t_ms`: scripts read this line as
			// `key=value` pairs, and appending keeps every existing field where it
			// was.
			lines.push(format!("MIGSTATS mig_calls={} evict_calls={} demo_tot={} promo_tot={} evict_tot={} coalesced_tot={} t_ms={t_ms}",
				self.calls.load(Ordering::Relaxed), self.ecalls.load(Ordering::Relaxed),
				self.demo_tot.load(Ordering::Relaxed), self.promo_tot.load(Ordering::Relaxed),
				self.evict_tot.load(Ordering::Relaxed), self.coalesced_tot.load(Ordering::Relaxed)));
			lines.push(format!("MIGSTATS demo={} t_ms={t_ms}", f(&self.demo)));
			lines.push(format!("MIGSTATS promo={} t_ms={t_ms}", f(&self.promo)));
			lines.push(format!("MIGSTATS evict={} t_ms={t_ms}", f(&self.evict)));

			// The reconcile (S3): a line of its own, after the lines above, so
			// each keeps its fields and its place; `t_ms` last, as on every line. The
			// correctives the worker queued, by reason; every reconcile-origin
			// entry handed on after the split, which `demo`/`promo` above no
			// longer count; those
			// that landed, which are not promotions or demotions; and, appended
			// after them so each keeps its place, the slow-served hits whose heal
			// a busy bucket skipped.
			#[cfg(feature = "hybrid_cache_common")]
			{
				let (set_to_fast, set_to_slow, get_to_fast, set_new_key, get_heal_skipped) = self.reconciled();

				lines.push(format!(
					"MIGSTATS reconcile_set_to_fast={set_to_fast} reconcile_set_to_slow={set_to_slow} \
					 reconcile_get_to_fast={get_to_fast} reconcile_set_new_key={set_new_key} \
					 reconcile_queued_to_fast={} reconcile_queued_to_slow={} \
					 reconcile_applied_to_fast={} reconcile_applied_to_slow={} \
					 reconcile_get_heal_skipped={get_heal_skipped} t_ms={t_ms}",
					self.reconcile_queued_to_fast.load(Ordering::Relaxed),
					self.reconcile_queued_to_slow.load(Ordering::Relaxed),
					self.reconcile_applied_to_fast.load(Ordering::Relaxed),
					self.reconcile_applied_to_slow.load(Ordering::Relaxed),
				));
			}

			// The consumers' spin-before-park (`mq_line`): a line of its own,
			// LAST, so every line above keeps its fields and its place.
			#[cfg(feature = "hybrid_cache_common")]
			lines.push(self.mq_line(t_ms));

			// The corrections (`Observed`, "Corrections off"): the process's
			// `MIG_CORRECTIONS`, the lagging probe, and the stack-versus-physical
			// fast-tier divergence. LAST, so every line above keeps its place.
			#[cfg(feature = "hybrid_cache_common")]
			lines.push(self.corrections_line(t_ms));

			lines
		}

		/// `MIGSTATS mig_corrections=.. lagging_probe_samples=.. lagging_probe=..
		/// fast_div=.. fast_div_min=.. fast_div_max=.. t_ms=..`.
		#[cfg(feature = "hybrid_cache_common")]
		pub(crate) fn corrections_line(&self, t_ms: u64) -> String {
			format!(
				"MIGSTATS mig_corrections={} lagging_probe_samples={} lagging_probe={} fast_div={} fast_div_min={} fast_div_max={} t_ms={t_ms}",
				crate::worker::policy::corrections_env() as u8,
				self.lagging_probe_samples.load(Ordering::Relaxed),
				self.lagging_probe.load(Ordering::Relaxed),
				self.fast_div.load(Ordering::Relaxed),
				self.fast_div_min.load(Ordering::Relaxed),
				self.fast_div_max.load(Ordering::Relaxed),
			)
		}

		/// The policy worker's per-pass sample of P minus the stack's fast
		/// bytes (`fast_div`). Only the worker writes these, so plain stores.
		#[cfg(feature = "hybrid_cache_common")]
		/// Stats-only (`stats`): the caller skips it, and the stack call, without
		/// it.
		pub(crate) fn sample_fast_div(&self, div: i64) {
			use std::sync::atomic::Ordering::Relaxed;

			self.fast_div.store(div, Relaxed);

			if div < self.fast_div_min.load(Relaxed) {
				self.fast_div_min.store(div, Relaxed);
			}

			if div > self.fast_div_max.load(Relaxed) {
				self.fast_div_max.store(div, Relaxed);
			}
		}
	}

	/// The dump keeps the format the process-global counters printed in
	/// (parsers of the `key=value` lines and their order): every field where it
	/// was, `t_ms` last.
	#[cfg(all(test, feature = "hybrid_cache_common"))]
	mod tests {
		use super::*;

		#[test]
		fn the_dump_keeps_the_format_it_had_when_the_counters_were_process_global() {
			let stats = Stats::default();
			let set = |counter: &AtomicU64, value: u64| counter.store(value, Ordering::Relaxed);

			set(&stats.queue_depth_max, 11);
			set(&stats.burst_max, 12);
			set(&stats.pending_demote_max, 13);
			set(&stats.pending_promote_max, 14);
			set(&stats.pending_net_max, 15);
			set(&stats.mig_applied, 16);
			set(&stats.mig_gone, 17);
			set(&stats.mig_declined, 18);
			set(&stats.mig_superseded, 19);
			set(&stats.calls, 20);
			set(&stats.ecalls, 21);
			set(&stats.demo_tot, 22);
			set(&stats.promo_tot, 23);
			set(&stats.evict_tot, 24);
			set(&stats.coalesced_tot, 25);
			set(&stats.demo[0], 1);
			set(&stats.demo[15], 2);
			set(&stats.promo[3], 4);
			set(&stats.evict[1], 5);
			set(&stats.reconcile_set_to_fast, 31);
			set(&stats.reconcile_set_to_slow, 32);
			set(&stats.reconcile_get_to_fast, 33);
			set(&stats.reconcile_set_new_key, 34);
			set(&stats.reconcile_queued_to_fast, 35);
			set(&stats.reconcile_queued_to_slow, 36);
			set(&stats.reconcile_applied_to_fast, 37);
			set(&stats.reconcile_applied_to_slow, 38);
			set(&stats.reconcile_get_heal_skipped, 39);
			set(&stats.mq[0].spin_hits, 41);
			set(&stats.mq[0].blocks, 42);
			set(&stats.mq[0].spin_ns, 43);
			set(&stats.mq[0].block_ns, 44);
			set(&stats.lagging_probe_samples, 45);
			set(&stats.lagging_probe, 46);
			stats.sample_fast_div(-47);
			stats.sample_fast_div(48);
			stats.sample_fast_div(-7);

			// The consumers' receive line, appended after the rest: the window
			// is this process's `MIG_SPIN_US`.
			let mq = format!(
				"MIGSTATS mq_spin_us={} mq_spin_hits=41 mq_blocks=42 mq_spin_ns=43 mq_block_ns=44 t_ms=123",
				crate::worker::policy::migration_queue::spin_us(),
			);

			// The corrections line, LAST: this process's `MIG_CORRECTIONS`.
			let corrections = format!(
				"MIGSTATS mig_corrections={} lagging_probe_samples=45 lagging_probe=46 fast_div=-7 fast_div_min=-47 fast_div_max=48 t_ms=123",
				crate::worker::policy::corrections_env() as u8,
			);

			assert_eq!(
				stats.lines(123),
				[
					"MIGSTATS queue_depth_max=11 burst_max=12 pending_demote_max=13 pending_promote_max=14 t_ms=123",
					"MIGSTATS pending_net_max=15 t_ms=123",
					"MIGSTATS applied=16 gone=17 declined=18 superseded=19 t_ms=123",
					"MIGSTATS mig_calls=20 evict_calls=21 demo_tot=22 promo_tot=23 evict_tot=24 coalesced_tot=25 t_ms=123",
					"MIGSTATS demo=1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2 t_ms=123",
					"MIGSTATS promo=0,0,0,4,0,0,0,0,0,0,0,0,0,0,0,0 t_ms=123",
					"MIGSTATS evict=0,5,0,0,0,0,0,0,0,0,0,0,0,0,0,0 t_ms=123",
					"MIGSTATS reconcile_set_to_fast=31 reconcile_set_to_slow=32 reconcile_get_to_fast=33 \
					 reconcile_set_new_key=34 reconcile_queued_to_fast=35 reconcile_queued_to_slow=36 \
					 reconcile_applied_to_fast=37 reconcile_applied_to_slow=38 reconcile_get_heal_skipped=39 t_ms=123",
					mq.as_str(),
					corrections.as_str(),
				],
			);
		}

		#[test]
		fn mig_corrections_is_a_whole_number_and_off_by_default() {
			use crate::worker::policy::corrections_from;

			assert_eq!(corrections_from(None), (false, None), "unset: off");
			assert_eq!(corrections_from(Some("0")), (false, None));
			assert_eq!(corrections_from(Some("1")), (true, None));
			assert_eq!(corrections_from(Some(" 2 ")), (true, None));

			let (on, note) = corrections_from(Some("yes"));
			assert!(!on && note.is_some_and(|note| note.contains("MIG_CORRECTIONS")), "not a number: off, with a note");

			if std::env::var_os("MIG_CORRECTIONS").is_none() {
				assert!(!crate::worker::policy::corrections_env(), "this process: unset, so off");
			}
		}

		/// The `mq_*` line sums every consumer slot: the first, the second and
		/// the last.
		#[test]
		fn the_mq_line_sums_every_consumer_slot() {
			let stats = Stats::default();

			for (i, slot) in [0, 1, MQ_SLOTS - 1].into_iter().map(|i| (i as u64, &stats.mq[i])) {
				slot.spin_hits.store(1 + i, Ordering::Relaxed);
				slot.blocks.store(10 + i, Ordering::Relaxed);
				slot.spin_ns.store(100 + i, Ordering::Relaxed);
				slot.block_ns.store(1000 + i, Ordering::Relaxed);
			}

			let n = (MQ_SLOTS - 1) as u64;

			assert_eq!(
				stats.mq_line(7),
				format!(
					"MIGSTATS mq_spin_us={} mq_spin_hits={} mq_blocks={} mq_spin_ns={} mq_block_ns={} t_ms=7",
					crate::worker::policy::migration_queue::spin_us(),
					3 + 1 + n,
					30 + 1 + n,
					300 + 1 + n,
					3000 + 1 + n,
				),
			);
		}
	}
}

/// Capacity-eviction watermarks, for `apply_evictions`' `over_max_size` loop:
/// the cache-wide level a cache's `used_size` is held at, as a fraction of
/// its `max_size`.
///
/// THE DEFAULT (E1, the user's decision of 2026-09-29) IS ONE THRESHOLD AT
/// 0.98: a pass arms once `used_size` passes 98% of `max_size` and drains to
/// the same 98%, one object at a time -- so a full cache steady-states just
/// under its budget, evicting only what each set added, and never rests at the
/// cap itself. It is the fast tier's shape (`policy_stack::drain_target`: one
/// continuous threshold, armed and drained at the same number) and for the
/// same reason there is no high/low band by default: a band arms high, then
/// drains low in one go, and that is a burst of evictions per pass (see
/// `drain_target` for what the same gap cost the fast tier). The 2% is the
/// cache's own headroom under `max_size`: the client charges a set's bytes
/// before the worker evicts for them, so a burst of sets between two passes
/// lands in the margin rather than past the cap.
///
/// It applies per cache and to every eviction path, because there is only one:
/// `apply_evictions` runs after every event of every cache -- tiered and flat,
/// over the DashMap store and over the merged store alike (the merged store
/// evicts through the same `evict_one`/`erase` pairing, see
/// `MergedStackHandle`) -- and reads the mark against `max_size()` on every
/// call, so a runtime `resize` moves it with the cap. `MakeRoom` is not a
/// capacity eviction: it frees KEYS under the metadata key ceiling, and
/// `Set` never evicts on the client. Tiered and flat caches are therefore held
/// at one operating point (98% of `max_size`), so a tiered-versus-flat
/// comparison is not skewed by where each rests. It is independent of the
/// byte gate: the gate bounds the FAST TIER's bytes (`drain_target` of
/// `eff`, closed at `B`), this bounds the WHOLE cache's `used_size`.
///
/// A set is therefore refused (`ExceedingValueSize`) when its ACCOUNTED size --
/// the base size plus the per-object overhead, which is what `used_size` and
/// this loop charge for it -- exceeds the arming level
/// (`AtomicStatus::exceeds_eviction_threshold`, read from the same
/// `Watermarks` the loop reads, against the current `max_size()`, so an
/// override and a `resize` move it alike). A value over the level cannot be
/// held: `used_size` would pass the level at once and the pass that follows
/// would evict everything else and then the value itself, so it is refused
/// where it is offered instead. (Until then a set was refused only above
/// `max_size` on its base size, so a value between the level and the cap was
/// accepted and lost: a window the per-object overhead wide before E1, 2% of
/// `max_size` after it.) With the arming level at the cap
/// (`EVICTION_HIGH_WATERMARK=1.0`) the refusal is the old one exactly, the
/// base size against `max_size`. Only the arming level matters to it: with an
/// opted-in band (a low mark below the level), a value between the two is
/// kept until a pass arms and then drains it with the rest.
///
/// Until E1 the defaults were 1.0/1.0 and this doc said they MUST STAY there,
/// because every published sweep (`results/policy_sweep_110_cells.md` and the
/// others beside it) was measured against a cache that settles exactly at the
/// cap. That reason is superseded by the user's decision: a default that
/// evicts 2% earlier changes every measured hit ratio a little, and the
/// published results were measured at the OLD default -- S10 rebaselines
/// them. To reproduce one, set `EVICTION_HIGH_WATERMARK=1.0`.
///
/// Environment (read once per process):
///   * `EVICTION_HIGH_WATERMARK`: the arming level, a fraction of `max_size`
///     in `(0.0, 1.0]`; anything else is ignored. Default 0.98. `1.0` is the
///     pre-E1 `while used_size > max_size`, object for object.
///   * `EVICTION_LOW_WATERMARK`: the level an armed pass drains to, same
///     range, clamped to at most the arming level. Default: the arming level
///     itself, whatever it is -- so `EVICTION_HIGH_WATERMARK=1.0` alone gives
///     back the old behaviour, and only setting this BELOW the arming level
///     makes a band (with its bursts).
///
/// Deliberately its own pair, and not shared with the hybrid stacks'
/// fast-tier settle: that one is `drain_target` (0.85 of the effective
/// fast-tier budget, `FAST_TIER_DRAIN_TARGET`), and it says nothing about how
/// full the cache as a whole may be.
pub mod eviction_watermarks {
	use std::sync::OnceLock;

	use crate::CacheSize;

	/// The arming level: one threshold for the whole cache, 98% of `max_size`.
	pub const DEFAULT_HIGH: f64 = 0.98;

	static HIGH: OnceLock<f64> = OnceLock::new();
	static LOW: OnceLock<f64> = OnceLock::new();

	/// A fraction of `max_size` from the environment: unset, unparsable or
	/// outside `(0.0, 1.0]` is `None`.
	fn read(var: &str) -> Option<f64> {
		std::env::var(var)
			.ok()
			.and_then(|v| v.parse::<f64>().ok())
			.filter(|v| *v > 0.0 && *v <= 1.0)
	}

	/// The pair the environment asks for: an unset arming level is the
	/// default, and an unset drain level is the arming level -- one threshold
	/// -- before the clamp to it.
	///
	/// A drain level that defaulted to 0.98 instead would turn
	/// `EVICTION_HIGH_WATERMARK=1.0` alone into a 1.0 -> 0.98 band. Following
	/// the arming level is what every override did before E1 as well (the old
	/// default of 1.0 was clamped down to whatever the arming level was), so
	/// an existing single-variable setting keeps its meaning.
	pub(crate) fn resolve(high: Option<f64>, low: Option<f64>) -> (f64, f64) {
		let high = high.unwrap_or(DEFAULT_HIGH);

		(high, clamped_low(high, low.unwrap_or(high)))
	}

	/// Fraction of `max_size` above which a capacity-eviction pass arms.
	/// `1.0` arms at the cap, as before E1.
	pub fn high() -> f64 {
		*HIGH.get_or_init(|| resolve(read("EVICTION_HIGH_WATERMARK"), read("EVICTION_LOW_WATERMARK")).0)
	}

	/// Fraction of `max_size` an armed pass drains down to. Clamped to at
	/// most `high()` -- see `clamped_low`.
	pub fn low() -> f64 {
		*LOW.get_or_init(|| resolve(read("EVICTION_HIGH_WATERMARK"), read("EVICTION_LOW_WATERMARK")).1)
	}

	/// Clamps the drain target to the trigger point so a misconfigured pair
	/// cannot invert. Inverted, a pass would arm at the high mark and
	/// immediately find itself already under its own drain target: it would
	/// evict nothing at all and the cache would sit permanently above
	/// `high * max_size` with no way back down.
	///
	/// Factored out of `low()` rather than written inline the way the
	/// fast-tier pair does it because `OnceLock` memoises the env read for the
	/// life of the process, which leaves the clamp itself unreachable from a
	/// test that does not want to configure every other test in the binary.
	pub(crate) fn clamped_low(high: f64, low: f64) -> f64 {
		if low > high { high } else { low }
	}

	/// Turns a watermark into a byte threshold on `max_size`.
	///
	/// `>= 1.0` returns `max_size` untouched instead of round-tripping it
	/// through `f64`, and that short-circuit is the whole
	/// `EVICTION_HIGH_WATERMARK=1.0` guarantee: an override back to the cap
	/// must perform *the same comparison* the loop performed before E1, not
	/// one that agrees with it up to a rounding step. `u64 -> f64` is lossy
	/// above 2^53 bytes, and the `as` truncation could otherwise land a
	/// threshold a byte under the cap. Below 1.0 the threshold is the floor
	/// of `max_size * watermark` (0.98 of a 1 000-byte cache is 980, of a
	/// 40-byte one 39).
	pub(crate) fn scaled(max_size: CacheSize, watermark: f64) -> CacheSize {
		if watermark >= 1.0 {
			return max_size;
		}

		(max_size as f64 * watermark) as CacheSize
	}

	/// A `(high, low)` pair, snapshotted per `PolicyWorker`.
	///
	/// Snapshotted rather than read from the statics at each call so a test
	/// can drive a non-default pair: `OnceLock` memoises the first env read
	/// for the whole test binary, so a test that set the vars itself would
	/// silently configure -- or be configured by -- every other test in the
	/// process, depending on which one ran first.
	#[derive(Clone, Copy, Debug, PartialEq)]
	pub struct Watermarks {
		high: f64,
		low: f64,
	}

	impl Watermarks {
		/// Builds a pair with `low` clamped to at most `high`.
		pub fn new(high: f64, low: f64) -> Self {
			Watermarks {
				high,
				low: clamped_low(high, low),
			}
		}

		/// The process-wide pair, from the environment or the 0.98 default.
		/// Goes through `new` so the configured path and the test path cannot
		/// drift apart on the clamp (`low()` has already applied it, and the
		/// clamp is idempotent).
		pub fn from_env() -> Self {
			Watermarks::new(high(), low())
		}

		/// `(trigger, drain target)` in bytes. At the default both are
		/// `floor(0.98 * max_size)`.
		pub fn bytes(&self, max_size: CacheSize) -> (CacheSize, CacheSize) {
			(scaled(max_size, self.high), scaled(max_size, self.low))
		}

		/// Whether the arming level is the cap itself (`>= 1.0`): the
		/// pre-E1 loop, and the pre-E1 size check (see
		/// `AtomicStatus::exceeds_eviction_threshold`).
		pub fn at_cap(&self) -> bool {
			self.high >= 1.0
		}
	}
}

mod policy_stack;

// SCRATCH (bp-promoload, wpp): the policy worker's prefetch pipeline (`PAPER_WORKER_PREFETCH`).
mod prefetch_pipeline;

use std::{
	thread,
	time::{Instant, Duration},
};

use typesize::TypeSize;
use crossbeam_channel::{Sender, Receiver};

// Gated exactly as the `object_store` module itself is (see `lib.rs`) rather
// than on the hybrid features that were its original users, because
// `handle_expire` needs it on any build that has it available. A build that
// selects no storage feature at all (e.g. bare `eviction_stacks_pmem`) has no
// `object_store` module to import; `PolicyWorker::object_exists` carries a
// second body for that case.
#[cfg(any(feature = "all_dram", feature = "key_value_pmem"))]
use crate::object_store::ObjectStore;

use crate::{
	CacheSize,
	HashedKey,
	ObjectMapRef,
	StatusRef,
	OverheadManagerRef,
	EraseKey,
	erase_sized,
	error::CacheError,
	object::ObjectSize,
	worker::{
		Worker,
		WorkerEvent,
		WorkerReceiver,
		policy::policy_stack::PolicyStack,
	},
};

// The split stacks' constructor: a merged build's stack is the object map itself.
#[cfg(not(feature = "merged_object_store"))]
use crate::worker::policy::policy_stack::init_policy_stack;

// What the test modules below take through `use super::*`.
#[cfg(all(test, feature = "hybrid_cache_common"))]
use crate::erase;

// The per-object overhead `used_size` charges, for a capacity pass's bytes.
#[cfg(feature = "hybrid_cache_common")]
use crate::object::overhead::get_policy_overhead;

// The policy, for the tiered paths (the byte gate's state, the size-split
// shares) and the tests.
#[cfg(feature = "hybrid_cache_common")]
use crate::policy::PaperPolicy;

// What the tiered test modules below take through `use super::*`.
#[cfg(all(test, feature = "hybrid_cache_common"))]
use std::sync::Arc;
#[cfg(all(test, feature = "hybrid_cache_common"))]
use crossbeam_channel::unbounded;
#[cfg(all(test, feature = "hybrid_cache_common"))]
use crate::worker::register_worker;

// Re-exported (fully `pub`, not `pub(crate)`) so sibling modules (e.g.
// `worker::manager`) can name `Tier` without reaching into the private
// `policy_stack` submodule directly, *and* so it can flow all the way out
// to `PaperCache::tier_of`'s public return type via `worker::Tier` /
// `crate::Tier` (see `worker/mod.rs` and `lib.rs`).
pub use policy_stack::Tier;

// What a `Set` did to the object map (`PolicyStack::insert_set`), for the
// merged store's `worker_set`; and the CLOCK hand's shared budget.
pub use policy_stack::SetEvent;

// Where a set's value was built, and why (S5): the `Set`'s placement byte.
pub use policy_stack::Placement;

// The settle target's ratio, for the byte gate's levels (S5, `gate::bands`).
#[cfg(feature = "hybrid_cache_common")]
pub(crate) use policy_stack::drain_target;
#[cfg(feature = "merged_object_store")]
pub(crate) use policy_stack::clock_hand_budget;

// The tagged drain entry: who queued a migration travels with it to the
// consumer that counts it (see `MigrationOrigin`).
#[cfg(any(feature = "hybrid_cache_common", feature = "merged_object_store"))]
pub use policy_stack::{MigrationEntry, MigrationOrigin, TaggedMigration};

/// What a client observed of a key's bytes, carried to the policy worker by
/// its event: the tier a `set` BUILT the new value in (`WorkerEvent::Set`), or
/// that a hit was SERVED from the slow tier (`WorkerEvent::Get`). Once the
/// stack has handled the event, `PolicyWorker::drain_reconciled` compares it
/// with where the stack places the key (`PolicyStack::placement_of`) and
/// queues a corrective migration -- tagged `MigrationOrigin::Reconcile` --
/// where they disagree and nothing the stack queued for the event already
/// moves the bytes there: the RECONCILE (backpressure plan S3, P3/U12).
///
/// Why the worker, and why every set. The client picks a value's tier before
/// the worker sees the set, in `hybrid_policy::admission_tier`, which reads
/// either a MIRROR the worker publishes once per pass (the LFU admission
/// latch) or the key's current PHYSICAL tier (FIFO, CLOCK, LRU-LFU and the
/// S3-FIFO designs keep an existing key where it is), and both can be stale by
/// the time the value is in the map:
///
///   * the LFU stale latch: a burst of new keys outruns the mirror, so keys
///     the latched stack admits slow -- emitting nothing, because it trusts
///     the build -- are built in DRAM (S2's burst: 147 values physically
///     fast, the stack counting 111 of them slow, nothing pending; measured
///     earlier on the split path, 7,999 of 8,000 objects in DRAM while the
///     stack reported 5,966 slow and a compliant `fast_bytes_used`);
///   * race (a): a migration of the key lands, or loses its swap, between
///     `admission_tier`'s read and the insert, so the new value is built in
///     the tier the stack has just moved the key out of -- and the merged
///     store's overwrite branch queued nothing for it.
///
/// The stack says where the bytes should be; the event says where they were
/// built. Comparing the two on the worker fixes both stores the same way and
/// fixes the latch without recording the built tier in the stack. In both
/// stores the worker is where a new key is placed (the merged store's client
/// only publishes it -- `MergedStore::insert`), so no earlier point knows the
/// placement, and the reconcile's corrective, in the `Set`'s own drain, is the
/// only one.
///
/// Why a corrective is safe to queue whenever the two disagree. It goes behind
/// whatever is already queued for the key, on the key's one FIFO consumer
/// (`MigrationQueue`), and at the END of this event's drain, so
/// `split_tier_migrations` keeps it over an earlier entry of the drain for
/// the other tier: the last intent wins, and it is the newest there is (the
/// placement is read after the drain; anything decided later is queued
/// later, and wins in its turn). One that finds the bytes already there -- an
/// earlier entry moved them, or it duplicates a promotion still pending -- is
/// DECLINED by `apply_migration`: a dequeue and a lookup, no copy. One that
/// finds the value replaced mid-copy is SUPERSEDED, and the replacement's own
/// `Set` is reconciled in its turn.
///
/// # The tracked invariant
///
/// Queued migrations carry no identity: an entry acts on whatever value holds
/// its key when it is dequeued. What makes that sound is this invariant: FOR
/// A KEY THE STACK PLACES, THE LAST ENTRY QUEUED FOR IT THAT IS STILL IN
/// FLIGHT NAMES ITS PLACEMENT. Every design pushes a tier change of a key it
/// tracks in the call that makes it (the `placement_of` contract, checked at
/// quiescence by T9's audit and, between quiescent points, by T9's zero
/// reconcile deltas over its one-at-a-time phases); every corrective names
/// the placement read after the drain; and every (re-)admission either
/// pushes its own entry or -- whenever anything of its bucket may be stale --
/// gets the new-key corrective below. So a value published under a tracked
/// key ends at the placement once the key's in-flight entries have landed,
/// whatever they found, and an OVERWRITE needs only the plain rule (its
/// built tier against the placement). The overwrite-restore argument --
/// `touch_slot`'s and `TieredStack::to_front`'s `(k, Fast)`
/// queued behind a stale demotion of the old value -- is this invariant for
/// the case where the stack pushes the re-placement itself, and still holds.
///
/// The placement changes no push accompanies are all UN-TRACKINGS: `del`
/// (`handle_del`), an eviction (`evict_one`), a TTL reap (`handle_expire`,
/// then `handle_del`) and a wipe (`clear`). Each leaves the key's in-flight
/// entries acting on whatever value holds the key next -- the new-key case.
/// A resize changes placements only through evictions and the settle, which
/// pushes (`resize_fast_tier`), and a flat stack has no tiers.
///
/// # The new-key rule (review M1)
///
/// A key (re-)admitted as NEW has its placement decided without a push
/// whenever the stack admits it where the client built it -- 2Q's and
/// S3-FIFO's slow admission queues, the latched LFU, any design's fast
/// admission of a value built fast. Then no entry queued after a stale one
/// says where the fresh value belongs, and the stale one moves it for good:
///
///   (i)   2Q: `k` placed fast, its bytes still slow. A hit is served slow,
///         then `del(k)` and `set(k, v2)`, built slow. The worker takes the
///         hit first and heals `(k, Fast)`, which lands on v2; `Set(v2)` admits
///         `k` to the slow FIFO, where v2 was built, and queues nothing: v2 is
///         stranded in DRAM, charged slow, and no hit ever looks at it (a
///         fast-served hit is not looked up);
///   (ii)  LFU: v1 built slow under a stale mirror and admitted fast, so the
///         reconcile queues `(k, Fast)`; `k` is evicted; v2 is set built slow
///         and admitted slow (latched); the corrective lands on v2: stranded;
///   (iii) a stale STACK `(k, Fast)` still queued when `k` is deleted or
///         evicted and re-set into a slow admission queue: the same.
///
/// The rule: when the worker handles a `Set` for a key the stack did not
/// place before it (`PolicyWorker::handle_set` says how that is told), and a
/// migration of the key's bucket is IN FLIGHT when the event is handled or
/// has LANDED since the client published the value (`InFlight::moved_since`,
/// against the mark the client read before publishing), `(k, placement)` is
/// appended to this event's drain EVEN IF the value was built there -- unless
/// the drain's own last entry for the key already names it. The worker takes
/// events in channel order and hands each event's drain to the queue before
/// the next, so this entry is queued after every entry computed from an
/// earlier event and after every stale stack entry; the key's FIFO consumer
/// applies it last, and the split keeps it (the drain's last for the key).
/// The fresh value ends where the stack placed it: (i) to (iii) are all this.
///
/// Why "in flight OR landed since the mark", not the in-flight count alone:
/// an entry can land on v2 AFTER the client published it and BEFORE the
/// worker reaches its `Set`. In (i) the heal is pushed while the worker
/// handles the hit, ahead of the `Set` in the channel, and it may well have
/// finished by the time the `Set` is handled; then nothing is in flight, and
/// only the landed count shows that a value of the bucket moved after v2 was
/// published. The client reads its mark BEFORE it publishes, and an entry
/// that lands on v2 dequeued v2 after the publish, so its landing is ordered
/// after the mark: it is either still in flight when the worker looks, or in
/// the landed half. With neither, no entry of the bucket has touched v2 and
/// none can -- nothing of the key is queued -- so v2 is where it was built,
/// and the plain rule suffices. The inline path (`MIGRATION_QUEUE_THREADS=0`)
/// has nothing in flight but the same window -- the heal of (i) applied
/// inline, while the worker handles the hit, onto an already-published v2 --
/// so its landings are counted too.
///
/// A quiet bucket with an unmoved mark needs nothing: no stale entry of the
/// key exists. A collision -- another key of the bucket in flight or landed
/// -- costs one corrective that declines. In aggregate that is not small
/// under a BACKLOG: with D entries in flight a bucket is busy with
/// probability about 1 - e^(-D/16384) (63% at D = 16k, 95% at 50k;
/// `InFlight`), so the fence then fires for most fresh sets -- each a
/// corrective that usually declines, counted in `PENDING_*` like any entry
/// (and in `reconcile_set_new_key` when only the rule asked for it).
///
/// # The heal (review M2)
///
/// A hit served from the slow tier on a key the stack places FAST is a value
/// in CXL the stack counts fast: a promotion still pending, or a value moved
/// behind the stack's back. It is healed -- `(k, Fast)` appended -- only when
/// NOTHING OF ITS BUCKET IS IN FLIGHT. If something is, that decides: by the
/// tracked invariant the key's last in-flight entry names its placement, so
/// a promotion is already on its way; if the bucket is busy only with
/// another key, a later slow hit heals it once the bucket is quiet. A heal is
/// itself in flight until it finishes, so at most one heal per bucket is in
/// flight at a time, and the heals no longer scale with hit rate x consumer
/// lag (review: T7's burst queued 39 `get -> fast` on 147 keys, mostly
/// declined duplicates, each lengthening the queue that made the next hit
/// slow). A fast-served hit is not looked up at all.
///
/// The backlog that fences most fresh sets (above) turns the heal
/// effectively OFF until it drains: most slow-served hits then find their
/// bucket busy. Each is counted in `reconcile_get_heal_skipped` -- every
/// slow-served hit skipped for a busy bucket, so an upper bound on the heals
/// skipped: the placement is not read for them, and a hit on a key placed
/// slow, or on a key whose own promotion is what is in flight, needed none.
///
/// # Cost
///
/// Two atomic RMWs per queued entry (`InFlight`: the hand-off and the
/// finish) and one per inline landing. One load per `Set` on the client (the
/// mark, before the insert) and one on the worker (`moved_since`), plus a
/// `placement_of` probe before the stack's insert only for a `Set` whose map
/// insert replaced a value while its bucket moved. One load per slow-served
/// hit (and, when its bucket is busy, no `placement_of` -- one relaxed
/// increment of the skipped-heal count instead). Nothing per fast-served hit
/// or miss.
///
/// # Corrections off: the default (`MIG_CORRECTIONS`)
///
/// The new-key rule and the heal above are the CORRECTIONS, and they are OFF
/// unless `MIG_CORRECTIONS=1` (`corrections_env`, read once per process; a
/// cache takes it at construction, `AtomicStatus::corrections`). Off:
///
///   * no new-key fence: the client does not read its mark (the `Set`
///     carries 0), the worker does not probe `moved_since` nor, for a
///     replacing `Set`, `placement_of` -- `fence` is always `false`, and
///     `reconcile_set_new_key` stays 0;
///   * no heal, except where bytes can lag a fast placement WITHOUT a stale
///     move, which keeps it whatever the knob says (`PolicyWorker::
///     heals_needed`, read once per worker pass): the byte gate's
///     `OnStall::Divert` (a diverted key is promoted by its first
///     slow-served hit, by design -- `Observed::Diverted`) and
///     `PromotionGate::On` (`PromotionRetry` drops declined promotions past
///     its cap, leaving such keys placed fast with their bytes slow and
///     nothing queued);
///   * the PLAIN RULE stays, on every `Set`: its built tier (or the drain's
///     last entry for it) against the placement. It is what corrects a value
///     BUILT in the wrong tier -- the LFU stale latch, race (a) -- and it
///     costs one `placement_of` per `Set`.
///
/// What races (i)-(iii) do then. A stale queued move -- a heal pushed for a
/// hit on the old value (i: only where the heal is kept), a plain-rule
/// corrective (ii) or a stack entry (iii) for a
/// key since deleted or evicted -- lands on the fresh value, and the fresh
/// `Set`, admitted without a push, queues nothing: the value is left in the
/// other tier -- STRANDED in DRAM, charged slow (i, ii, iii), or LAGGING in
/// CXL, charged fast (race (b), a stale demotion of a key re-admitted fast).
/// It stays there until the key's next `Set` (the plain rule reconciles the
/// new value's built tier; the stale value itself is replaced and freed),
/// until the key is evicted or deleted, or until the stack's own next move of
/// the key (a demotion or promotion of a lagging or stranded key declines --
/// the bytes are already there -- and the placement then agrees). A key that
/// is only ever READ keeps a stranded or lagging value until it is evicted.
///
/// Why that is accepted: it was measured not to happen, and the machinery
/// that guards against it was measured to cost. Meta kvcache_202401, tiered
/// LRU, 8 clients, batched (b64), one binary (da1a276) with only the old
/// switch differing (run dirs `meta_202401_lru_tiered`, the move ledger, and
/// `meta_202401_lru_tiered_untagged`, these corrections, under
/// `~/paper-cache-run/bp-promoload` on the cxl host): the reconcile queued
/// 41.5M correctives, 9.0M of them heals, and EVERY ONE was declined (applied
/// == promotions + demotions; real moves 219.2M in both runs); the ledger,
/// which made the new-key rule exact, skipped 0 stale moves in every run that
/// day, and cost +207 ns of SET mean (1,732 against 1,525 ns; GET 1,234
/// against 1,246). So a stale move is rare, and when one happens it is
/// self-correcting on the key's next `Set` or eviction.
///
/// What still watches for it, at the cost of one in `LAGGING_PROBE_EVERY`
/// slow-served hits: such a hit with the heal off is SAMPLED
/// (`Observed::Probe`) and judged as the heal would judge it -- placed fast,
/// nothing of its bucket in flight, nothing in the drain promoting it -- and,
/// unlike the heal, against its bytes as they are NOW (still slow: a
/// promotion that landed after the client read the value is no lag; the
/// heal queued one for each such hit, and each declined), and counted in
/// `lagging_probe` (out of `lagging_probe_samples`), never queued. With the worker's per-pass P minus the stack's `fast_bytes_used`
/// (`fast_div`, its minimum and maximum: lagging and pending promotions pull
/// it down, stranded values and pending demotions push it up), both are on
/// the `MIGSTATS mig_corrections=` line. `MIG_CORRECTIONS=1` restores the
/// fences and the heals exactly as described above.
#[cfg(feature = "hybrid_cache_common")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Observed {
	/// A `set` built the key's new value in `built`. `fence`: the new-key rule
	/// applies -- the stack did not place the key before this event, and a
	/// migration of its bucket was in flight or landed after the value was
	/// published.
	Built { key: HashedKey, built: Tier, fence: bool },
	/// A hit on the key was served from the slow tier. `quiet`: nothing of the
	/// key's bucket was in flight -- the heal rule.
	ServedSlow { key: HashedKey, quiet: bool },
	/// With the heal off (corrections off and `heals_needed` false), one
	/// slow-served hit in `LAGGING_PROBE_EVERY`: judged as `ServedSlow` would
	/// be, and counted in `lagging_probe` when that would heal -- never queued.
	Probe { key: HashedKey, quiet: bool },
	/// A `set` the byte gate DIVERTED (S5 B2, `OnStall::Divert`): its value was
	/// built slow because the fast tier was stalled, and the key is placed by
	/// its policy. Reconciled as a slow build, except never toward fast: a
	/// diverted key placed fast LAGS -- in CXL, charged to the fast budget --
	/// until the heal promotes it on its first slow-served hit, so an untouched
	/// one costs no copy; and a promotion the stack queued for it while
	/// handling this `Set` is dropped from the drain (`drain_reconciled`).
	Diverted { key: HashedKey, fence: bool },
}

#[cfg(feature = "hybrid_cache_common")]
impl Observed {
	fn key(self) -> HashedKey {
		match self {
			Observed::Built { key, .. }
			| Observed::ServedSlow { key, .. }
			| Observed::Probe { key, .. }
			| Observed::Diverted { key, .. } => key,
		}
	}
}

/// One slow-served hit in this many is sampled for `lagging_probe` while the
/// heal is off (`Observed::Probe`).
#[cfg(feature = "hybrid_cache_common")]
pub(crate) const LAGGING_PROBE_EVERY: u64 = 64;

/// `MIG_CORRECTIONS`, read once per process: whether the reconcile's
/// CORRECTIONS -- the new-key rule's fences and the heal (`Observed`) -- are
/// on. Default OFF; see `Observed`, "Corrections off". Each cache copies it
/// at construction (`AtomicStatus::corrections`), so a test can pin one
/// cache's mode without touching the process.
#[cfg(feature = "hybrid_cache_common")]
pub(crate) fn corrections_env() -> bool {
	static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

	*ON.get_or_init(|| {
		let value = std::env::var("MIG_CORRECTIONS").ok();
		let (on, note) = corrections_from(value.as_deref());

		if let Some(note) = note {
			eprintln!("paper-cache: {note}");
		}

		on
	})
}

/// `corrections_env` over the variable's value (`None`: unset), and the note
/// for a value it ignored: a whole number, 0 = off, anything else = on;
/// unset, or not a whole number, off.
#[cfg(feature = "hybrid_cache_common")]
pub(crate) fn corrections_from(value: Option<&str>) -> (bool, Option<String>) {
	let Some(value) = value else {
		return (false, None);
	};

	match value.trim().parse::<u64>() {
		Ok(n) => (n != 0, None),
		Err(reason) => (false, Some(format!("MIG_CORRECTIONS={value:?} ignored: {reason}; corrections stay off"))),
	}
}

/// Why a corrective was queued, which is the counter it is counted in.
#[cfg(feature = "hybrid_cache_common")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reason {
	/// Where the set leaves the bytes -- the drain's last entry for the key,
	/// else the built tier -- is not the placement: `reconcile_set_to_*`.
	Built,
	/// The new-key rule alone: built where placed, queued to land last:
	/// `reconcile_set_new_key`.
	NewKey,
	/// The heal: `reconcile_get_to_fast`.
	Heal,
}

#[cfg(feature = "hybrid_cache_common")]
impl Reason {
	/// Counts one corrective queued for this reason, toward `tier`, in the
	/// cache's own statistics.
	/// Stats-only (`stats`).
	#[inline]
	fn count(self, _stats: &migstats::Stats, _tier: Tier) {
		stat! {
			use std::sync::atomic::Ordering::Relaxed;

			let counter = match (self, _tier) {
				(Reason::Built, Tier::Fast) => &_stats.reconcile_set_to_fast,
				(Reason::Built, Tier::Slow) => &_stats.reconcile_set_to_slow,
				(Reason::NewKey, _) => &_stats.reconcile_set_new_key,
				(Reason::Heal, _) => &_stats.reconcile_get_to_fast,
			};

			counter.fetch_add(1, Relaxed);
		}
	}
}

/// The corrective migration for one observation, if it needs one: `drain` is
/// what the stack queued while handling the event, `placement` where it
/// places the key after it (`None`: it does not track the key, and nothing is
/// corrected).
///
/// This event leaves the bytes where the stack's LAST entry for the key in
/// `drain` sends them, or, if it queued none, where the client built them.
/// A `Built` observation is corrected toward the placement whenever that
/// differs, and -- the new-key rule, when `fence` is set -- also when it does
/// not, unless the drain's last entry for the key names the placement (that
/// entry is last already). A `ServedSlow` one is healed only when `quiet`,
/// the placement is FAST and nothing in the drain promotes the key already
/// -- the heal never demotes.
#[cfg(feature = "hybrid_cache_common")]
fn corrective<E: MigrationEntry>(
	drain: &[E],
	observed: Observed,
	placement: Option<Tier>,
) -> Option<(HashedKey, Tier, Reason)> {
	let placement = placement?;
	let key = observed.key();

	let queued = drain.iter().rev().find(|entry| entry.key() == key).map(|entry| entry.tier());

	match observed {
		Observed::Built { built, fence, .. } => {
			if queued.unwrap_or(built) != placement {
				Some((key, placement, Reason::Built))
			} else if fence && queued.is_none() {
				Some((key, placement, Reason::NewKey))
			} else {
				None
			}
		},

		Observed::ServedSlow { quiet, .. } | Observed::Probe { quiet, .. } => {
			(quiet && placement == Tier::Fast && queued.unwrap_or(Tier::Slow) == Tier::Slow)
				.then_some((key, Tier::Fast, Reason::Heal))
		},

		// Built slow on purpose (S5 B2): never corrected toward fast here -- the
		// heal does that on the key's first slow-served hit -- and toward slow
		// exactly as any slow build.
		Observed::Diverted { fence, .. } => match placement {
			Tier::Fast => None,
			Tier::Slow => corrective(drain, Observed::Built { key, built: Tier::Slow, fence }, Some(placement)),
		},
	}
}

/// The policy worker's retry of the promotions the consumers declined (the
/// promotion gate, `PromotionGate::On`).
///
/// A decline copies nothing, so the value stays in the slow tier while the
/// stack places its key fast -- a state the reconcile already has (a promotion
/// in flight, a diverted key) and moves toward the PLACEMENT, never away from
/// it. So the retry asks only the placement: each call, at most `BATCH` of the
/// oldest declined keys are looked at and
///
///   * dropped when the drain already carries an entry for the key (a newer
///     decision of the stack, which supersedes) or the stack no longer places
///     it fast (demoted, evicted, deleted: the move it needed is gone);
///   * kept when the room P leaves under the promotion level is smaller than
///     the copy;
///   * queued again as a corrective `(key, Fast, Reconcile)` otherwise, through
///     `push` like any entry -- charged in the key's `InFlight` bucket, FIFO
///     behind everything queued for the key, so it can never land on a newer
///     value out of turn -- and the room reduced by its bytes, so one call
///     cannot queue more than fits.
///
/// A key that is declined again comes back through the gate's list. A key hit
/// while it waits is also healed by the existing heal rule.
#[cfg(feature = "hybrid_cache_common")]
struct PromotionRetry {
	pending: std::collections::VecDeque<(HashedKey, u32)>,

	/// A lower bound on the smallest copy in `pending` (`u32::MAX` while it is
	/// empty): while the room under the level is below it nothing is looked
	/// at, so a call that cannot queue anything costs one read of P. Lowered
	/// by every key kept; exact again whenever a call looks at the whole set.
	min_v: u32,

	/// The last call queued something, or declines are arriving: the worker
	/// polls SHORT while it is set.
	hot: bool,

	/// A call looks at the declined keys at most this often, and when it last
	/// did. `drain_reconciled` runs after EVERY event -- a hit is an event --
	/// and a read of P sums sixteen cache lines the consumers are writing, so
	/// an unthrottled retry slowed the worker enough for its channel to back up
	/// (measured: 16x the migration backlog, 2.8 GB of queued events).
	interval: Duration,
	last: Option<Instant>,
}

#[cfg(feature = "hybrid_cache_common")]
impl Default for PromotionRetry {
	fn default() -> Self {
		PromotionRetry { pending: Default::default(), min_v: u32::MAX, hot: false, interval: Self::INTERVAL, last: None }
	}
}

#[cfg(feature = "hybrid_cache_common")]
impl PromotionRetry {
	/// Declined keys looked at per call.
	const BATCH: usize = 64;

	/// The default `interval`.
	const INTERVAL: Duration = Duration::from_micros(500);

	fn run(&mut self, gate: &crate::gate::Gate, stack: &dyn PolicyStack, migrations: &mut Vec<TaggedMigration>) {
		// Nothing waiting, or looked at a moment ago: one load and out.
		if self.pending.is_empty() && !gate.has_declined() {
			self.hot = false;
			return;
		}

		let now = Instant::now();

		if self.last.is_some_and(|last| now.saturating_duration_since(last) < self.interval) {
			return;
		}

		self.last = Some(now);

		let mut dropped = 0u64;

		for entry in gate.take_declined() {
			match self.pending.len() < crate::gate::PROMO_DECLINED_CAP {
				true => {
					self.min_v = self.min_v.min(entry.1);
					self.pending.push_back(entry);
				},

				false => dropped += 1,
			}
		}

		let mut retried = 0u64;

		if !self.pending.is_empty() {
			let p = crate::phys::fast_bytes_signed().max(0) as u64;
			let mut room = gate.promo_level().saturating_sub(p);

			if room >= self.min_v as u64 {
				let looked = self.pending.len().min(Self::BATCH);
				let whole = looked == self.pending.len();
				let mut smallest = u32::MAX;

				for _ in 0..looked {
					let Some((key, v)) = self.pending.pop_front() else { break };

					if migrations.iter().any(|entry| entry.key() == key) || stack.placement_of(key) != Some(Tier::Fast) {
						dropped += 1;
						continue;
					}

					if v as u64 > room {
						smallest = smallest.min(v);
						self.pending.push_back((key, v));
						continue;
					}

					room -= v as u64;
					migrations.push((key, Tier::Fast, MigrationOrigin::Reconcile));
					retried += 1;
				}

				match whole {
					true => self.min_v = smallest,
					false => self.min_v = self.min_v.min(smallest),
				}
			}
		}

		if self.pending.is_empty() {
			self.min_v = u32::MAX;
		}

		self.hot = retried > 0 || gate.has_declined();

		gate.note_retry(retried, dropped, self.pending.len() as u64);
	}
}

const SET_RECENCY_DURATION: Duration = Duration::from_secs(5);
const SHORT_POLLING_DURATION: Duration = Duration::from_millis(1);
const LONG_POLLING_DURATION: Duration = Duration::from_secs(1);

/// The policy worker's two defences against falling behind its channel, for a
/// TIERED cache's worker only (a flat cache's is unchanged), every policy
/// alike. Their variables are read once per process.
///
/// DEFAULTS (no variable set):
///
///   * shedding is BACKLOG-TRIGGERED: on once the worker's backlog reaches
///     `DEFAULT_SHED_EVENTS` = 1,000,000 events, off again when it falls under
///     a quarter of that (250,000); while on, one fast-served get in
///     `DEFAULT_SHED_SAMPLE` = 8 per client thread is still sent. A worker
///     that keeps up never sheds -- its policy sees every access -- and only
///     an overloaded one, whose events would otherwise queue for seconds,
///     trades fast-hit recency updates for keeping its backlog bounded.
///     (Measured backlogs with shedding off: Twitter cluster50 at most 284
///     events, cluster53 at most 0.26-0.82M, the Meta kvcache_202401 replay
///     up to 6.45M with 16% of its samples at or over 1M.)
///   * the pass bound is off.
///
/// `PAPER_WORKER_SHED_EVENTS`: `0`, `off`, `false` or `no` turns shedding
/// fully off (every get sends its `Get`, the behaviour before these knobs);
/// `n` sheds while the backlog is at least `n` (until under `n / 4`); unset,
/// empty or not a whole number is the default. `PAPER_WORKER_SHED_OFF_EVENTS`:
/// `m` turns shedding off once the backlog falls under `m` instead of
/// `n / 4` (at most `n`; unset, empty, 0 or not a whole number: `n / 4`), so
/// the on and off thresholds can be set apart. `PAPER_WORKER_SHED_SAMPLE`:
/// `k` sends one fast-served get in `k` while shedding (`1`: every one, `0`:
/// none); unset, empty or not a whole number is the default, 8.
///
/// Why: every read sends the worker a `Get` and every write a `Set`, over an
/// unbounded channel, and one thread handles them all. When the clients send
/// faster than it handles them -- the Meta kvcache_202401 replay at ~2M
/// gets/s with 8 clients, on a layout with more usable fast room (more fast
/// hits, faster clients) -- its backlog grows to 5-8M events, and:
///
///   * the backlog's unbooked set bytes hold P above the settle target S (P -
///     S = the bytes of the sets the worker has not seen), up to the byte
///     gate's close level B;
///   * a pass takes the whole backlog -- a 0.1-0.3 s copy out of the channel,
///     then 2.5-4 s of events -- and its `apply_evictions` then evicts what
///     the clients inserted meanwhile in one loop (240-450K victims, 0.3-0.7
///     s). Neither the copy nor the loop handles an event, so nothing is
///     settled and no demotion decided while the fast-path sets keep charging
///     P: every set waits at the gate until the next pass reaches its events
///     (`gate_wait_ns_max` 0.3-0.7 s; the queued events are also DRAM no
///     budget counts, ~60 B each).
///
/// `PAPER_WORKER_SHED_EVENTS=<n>` removes the cause: while the backlog is at
/// least `n` events (until it falls under `n / 4`) a hit served from the FAST
/// tier sends no `Get` -- a recency update of a key already fast, the bulk of
/// the traffic (~90% of the events at these hit ratios) -- so the worker
/// catches up and the backlog stays near `n`. Slow-served hits (promotions),
/// misses, sets and deletes are always sent (`PaperCache::send_get` is the
/// only place a `Get` is skipped). The policy sees fewer recency updates --
/// and an access-counting policy (LFU, 2Q, S3-FIFO, CLOCK) fewer accesses --
/// while the worker is behind (LRU on the Meta replay: the same miss ratio to
/// 5 digits); none of them relies on every fast hit for its bookkeeping (a
/// fast hit is `record_access` and nothing else), only for its decisions,
/// which are already late by the backlog. With `PAPER_WORKER_SHED_SAMPLE=<k>`
/// one fast-served get in k per client thread is still sent while shedding,
/// so the policy keeps a sample of the hits (default 8; under an artificially
/// slowed worker 1-in-8 removed the SET gate waits as well as shedding all).
/// `HybridStats::shed_gets` / `shed_spells` / `shed_active_ns` count it.
///
/// `PAPER_WORKER_PASS_EVENTS=<n>` (off unless set) bounds the symptom instead:
/// a pass takes at most `n` events, so the copy, the evictions, the
/// publication and the resettle all keep their cadence however deep the
/// backlog, and no set waits for more than a pass of `n` events. It does not
/// make the worker faster: a worker still behind holds P at B, and the sets
/// then wait often and briefly instead of rarely and long (measured: max 0.5 s
/// -> 14 ms, p99.9 35 us -> 1.1 ms at n = 16384). A pass that hit the bound
/// does not park, and is not a WHOLE pass for the byte gate's watchdog
/// (`Gate::end_pass`): it did not take the channel as it stood, so a worker
/// behind its channel still never counts as caught up (`gate::STALL_PASSES`).
#[cfg_attr(not(feature = "hybrid_cache_common"), allow(dead_code))]
pub(crate) mod worker_load {
	use std::sync::OnceLock;

	/// `PAPER_WORKER_SHED_EVENTS` unset: shed fast-served gets while the
	/// worker's backlog is at least 1,000,000 events (off again under 250,000).
	pub const DEFAULT_SHED_EVENTS: usize = 1_000_000;

	/// `PAPER_WORKER_SHED_SAMPLE` unset: while shedding, one fast-served get in
	/// 8 per client thread is still sent.
	pub const DEFAULT_SHED_SAMPLE: usize = 8;

	/// A threshold variable's value (`None`: unset): `usize::MAX` -- off --
	/// when unset, empty, 0 or not a whole number. (`PAPER_WORKER_PASS_EVENTS`;
	/// the shedding threshold is `shed_setting`.)
	pub fn parse(value: Option<&str>) -> usize {
		match value.map(str::trim).map(str::parse::<usize>) {
			Some(Ok(events)) if events > 0 => events,
			_ => usize::MAX,
		}
	}

	/// The most events one pass takes (`PAPER_WORKER_PASS_EVENTS`).
	pub fn pass_events() -> usize {
		static EVENTS: OnceLock<usize> = OnceLock::new();

		*EVENTS.get_or_init(|| parse(std::env::var("PAPER_WORKER_PASS_EVENTS").ok().as_deref()))
	}

	/// The backlog at which fast-served gets are shed
	/// (`PAPER_WORKER_SHED_EVENTS`, `shed_setting`; `usize::MAX` is off).
	/// Every policy alike.
	pub fn shed_events() -> usize {
		static EVENTS: OnceLock<usize> = OnceLock::new();

		*EVENTS.get_or_init(|| shed_setting(std::env::var("PAPER_WORKER_SHED_EVENTS").ok().as_deref()))
	}

	/// `shed_events` for a value of the variable (`None`: unset):
	/// `DEFAULT_SHED_EVENTS` (1,000,000) when unset, empty or not a whole
	/// number; `usize::MAX` -- OFF -- for `0`, `off`, `false` or `no`; else
	/// the value.
	pub fn shed_setting(value: Option<&str>) -> usize {
		let Some(value) = value.map(str::trim) else {
			return DEFAULT_SHED_EVENTS;
		};

		if ["0", "off", "false", "no"].iter().any(|off| value.eq_ignore_ascii_case(off)) {
			return usize::MAX;
		}

		match value.parse::<usize>() {
			Ok(events) if events > 0 => events,
			_ => DEFAULT_SHED_EVENTS,
		}
	}

	/// While shedding, one fast-served get in this many is still sent
	/// (`PAPER_WORKER_SHED_SAMPLE`, `sample`); `usize::MAX` -- none.
	pub fn shed_sample() -> usize {
		static SAMPLE: OnceLock<usize> = OnceLock::new();

		*SAMPLE.get_or_init(|| sample(std::env::var("PAPER_WORKER_SHED_SAMPLE").ok().as_deref()))
	}

	/// `shed_sample` for a value of the variable: `DEFAULT_SHED_SAMPLE` (8)
	/// when unset, empty or not a whole number; `usize::MAX` -- none sent,
	/// every fast-served get shed -- for `0`; else the value (`1`: every one
	/// sent).
	pub fn sample(value: Option<&str>) -> usize {
		match value.map(str::trim).map(str::parse::<usize>) {
			Some(Ok(0)) => usize::MAX,
			Some(Ok(k)) => k,
			_ => DEFAULT_SHED_SAMPLE,
		}
	}

	/// The backlog under which shedding, once on, turns off
	/// (`PAPER_WORKER_SHED_OFF_EVENTS`, `off_setting`), for `shed_events`.
	pub fn shed_off_events() -> usize {
		static EVENTS: OnceLock<usize> = OnceLock::new();

		*EVENTS.get_or_init(|| off_setting(shed_events(), std::env::var("PAPER_WORKER_SHED_OFF_EVENTS").ok().as_deref()))
	}

	/// The off threshold for the on threshold `on_at` and a value of
	/// `PAPER_WORKER_SHED_OFF_EVENTS` (`None`: unset): a quarter of `on_at` --
	/// 250,000 for the default 1,000,000 -- when unset, empty, 0 or not a
	/// whole number; else the value, at most `on_at` (equal: no hysteresis).
	pub fn off_setting(on_at: usize, value: Option<&str>) -> usize {
		match value.map(str::trim).map(str::parse::<usize>) {
			Some(Ok(events)) if events > 0 => events.min(on_at),
			_ => on_at / 4,
		}
	}

	/// Whether shedding should be `on` after a pass that found `backlog`
	/// events: off, it turns on at `on_at`; on, it stays on until the backlog
	/// falls under `off_under`.
	pub fn shed(on: bool, backlog: usize, on_at: usize, off_under: usize) -> bool {
		match on {
			false => backlog >= on_at,
			true => backlog >= off_under,
		}
	}

	#[cfg(test)]
	mod tests {
		use super::*;

		#[test]
		fn the_pass_bound_parses_and_defaults_off() {
			assert_eq!(parse(None), usize::MAX);
			assert_eq!(parse(Some("")), usize::MAX);
			assert_eq!(parse(Some(" ")), usize::MAX);
			assert_eq!(parse(Some("x")), usize::MAX);
			assert_eq!(parse(Some("-3")), usize::MAX);
			assert_eq!(parse(Some("0")), usize::MAX, "0 is off");
			assert_eq!(parse(Some("1")), 1);
			assert_eq!(parse(Some(" 65536 ")), 65_536);
		}

		#[test]
		fn shedding_turns_on_at_the_threshold_and_off_under_a_quarter() {
			let off = off_setting(1_000, None);

			assert_eq!(off, 250);
			assert!(!shed(false, 999, 1_000, off));
			assert!(shed(false, 1_000, 1_000, off));
			assert!(shed(true, 1_000, 1_000, off));
			assert!(shed(true, 250, 1_000, off));
			assert!(!shed(true, 249, 1_000, off));
			assert!(!shed(false, 0, usize::MAX, off_setting(usize::MAX, None)), "off never turns on");
		}

		/// `PAPER_WORKER_SHED_OFF_EVENTS` sets the off threshold on its own:
		/// a quarter of the on threshold when unset, empty, 0 or not a whole
		/// number; never above the on threshold.
		#[test]
		fn the_off_threshold_defaults_to_a_quarter_and_is_set_apart() {
			assert_eq!(off_setting(1_000_000, None), 250_000);
			assert_eq!(off_setting(1_000_000, Some("")), 250_000);
			assert_eq!(off_setting(1_000_000, Some("x")), 250_000);
			assert_eq!(off_setting(1_000_000, Some("0")), 250_000);
			assert_eq!(off_setting(2_000_000, None), 500_000);
			assert_eq!(off_setting(1_000_000, Some(" 900000 ")), 900_000);
			assert_eq!(off_setting(250_000, Some("60000")), 60_000);
			assert_eq!(off_setting(1_000, Some("5000")), 1_000, "capped at the on threshold");

			// A narrow hysteresis: on at 1M, off under 900K.
			assert!(!shed(false, 950_000, 1_000_000, 900_000));
			assert!(shed(false, 1_000_000, 1_000_000, 900_000));
			assert!(shed(true, 900_000, 1_000_000, 900_000));
			assert!(!shed(true, 899_999, 1_000_000, 900_000));
		}

		#[test]
		fn the_shed_threshold_defaults_to_1m_and_0_is_off() {
			assert_eq!(shed_setting(None), 1_000_000, "unset: backlog-triggered at 1M");
			assert_eq!(shed_setting(Some("")), DEFAULT_SHED_EVENTS);
			assert_eq!(shed_setting(Some(" ")), DEFAULT_SHED_EVENTS);
			assert_eq!(shed_setting(Some("x")), DEFAULT_SHED_EVENTS);
			assert_eq!(shed_setting(Some("-3")), DEFAULT_SHED_EVENTS);
			assert_eq!(shed_setting(Some("0")), usize::MAX, "0 is off");
			assert_eq!(shed_setting(Some(" 0 ")), usize::MAX);
			assert_eq!(shed_setting(Some("off")), usize::MAX);
			assert_eq!(shed_setting(Some("OFF")), usize::MAX);
			assert_eq!(shed_setting(Some("false")), usize::MAX);
			assert_eq!(shed_setting(Some("no")), usize::MAX);
			assert_eq!(shed_setting(Some("1")), 1);
			assert_eq!(shed_setting(Some(" 1000 ")), 1_000);
			assert_eq!(shed_setting(Some("250000")), 250_000);
		}

		/// The default turns on at a 1M backlog and off under 250K: a worker
		/// that keeps up -- any backlog under 1M -- never sheds.
		#[test]
		fn the_default_threshold_sheds_only_a_backlog_of_1m() {
			let (on_at, off) = (shed_setting(None), off_setting(shed_setting(None), None));

			assert_eq!((on_at, off), (1_000_000, 250_000));
			assert!(!shed(false, 0, on_at, off));
			assert!(!shed(false, 999_999, on_at, off));
			assert!(shed(false, 1_000_000, on_at, off));
			assert!(shed(true, 250_000, on_at, off));
			assert!(!shed(true, 249_999, on_at, off));
		}

		#[test]
		fn the_shed_sample_defaults_to_8_and_0_sends_none() {
			assert_eq!(sample(None), 8);
			assert_eq!(sample(Some("")), 8);
			assert_eq!(sample(Some("x")), 8);
			assert_eq!(sample(Some("-1")), 8);
			assert_eq!(sample(Some("0")), usize::MAX, "0: none sent");
			assert_eq!(sample(Some("1")), 1, "1: every one sent");
			assert_eq!(sample(Some("2")), 2);
			assert_eq!(sample(Some(" 32 ")), 32);
		}
	}
}

pub struct PolicyWorker<K, V> {
	listener: Receiver<WorkerEvent>,

	objects: ObjectMapRef<K, V>,
	status: StatusRef,
	overhead_manager: OverheadManagerRef,

	policy_stack: Box<dyn PolicyStack>,

	/// Capacity-eviction watermarks for `apply_evictions`, snapshotted at
	/// construction from the status (`AtomicStatus::eviction_watermarks`, which
	/// the client's size check reads too; see `eviction_watermarks::
	/// Watermarks`). `0.98`/`0.98`
	/// -- one threshold, 98% of `max_size` -- unless
	/// `EVICTION_HIGH_WATERMARK`/`EVICTION_LOW_WATERMARK` say otherwise
	/// (`1.0` is the pre-E1 drain-to-exactly-`max_size` loop).
	eviction_watermarks: eviction_watermarks::Watermarks,

	last_set_time: Option<Instant>,

	/// Reallocates a value into the target tier's representation (e.g.
	/// `TieredBuffer::new_fast`/`new_slow`). Used by the hybrid designs
	/// (`lru_compact_hybrid_cache`, `lfu_compact_hybrid_cache`, ...) to
	/// physically move an object's bytes when their stack reports a tier
	/// migration; `None` for every other policy/value type. Promotion,
	/// demotion and eviction counters and gauges are recorded directly on the
	/// shared `status` (see `apply_tier_migrations`), not a separate field.

	/// Whether this worker physically migrates object bytes between tiers.
	///
	/// Was `tier_migration_fn: Option<Arc<dyn Fn(..) -> Option<TieredValue>>>` --
	/// a boxed per-shape constructor for the destination buffer, cloned into
	/// the migration queue so both paths built values the same way. A value can
	/// now copy itself into another tier (`TieredValue::migrated_to`), so all
	/// that survives of it is the question it also answered: is this a hybrid
	/// build, or a policy with no tiers to move anything between?
	#[cfg(feature = "hybrid_cache_common")]
	tier_migration: bool,

	/// Standing pool draining physical tier copies off the worker thread.
	/// `None` unless `MIGRATION_QUEUE_THREADS` is non-zero -- see
	/// [`migration_queue`].
	#[cfg(feature = "hybrid_cache_common")]
	migration_queue: Option<migration_queue::MigrationQueue>,

	/// The per-pass PHYS instrumentation's state: the over-budget integral and
	/// the MEMTS rate limit. See `instrument_pass`.
	#[cfg(feature = "hybrid_cache_common")]
	phys_pass: crate::phys::PassInstrument,

	/// The declined promotions this worker retries (`PromotionRetry`).
	#[cfg(feature = "hybrid_cache_common")]
	promo_retry: PromotionRetry,

	/// S5a: what this worker keeps to publish M, the bytes the cache's own
	/// DRAM metadata structures hold -- the map's per-shard reading, one
	/// header's size, the stack's part as last published. See
	/// `publish_metadata`.
	#[cfg(feature = "hybrid_cache_common")]
	metadata: WorkerMetadata,

	/// S5: what this worker keeps to publish the gate's figures -- the
	/// high-water object count, the M last pushed into the stack, the model
	/// and the metadata cap last published, and the events handled. See
	/// `publish_gate`.
	#[cfg(feature = "hybrid_cache_common")]
	gate_pass: GatePass,

	/// What the event just handled observed of a key's bytes -- a `Set`'s
	/// built tier, a slow-served hit -- for the next `apply_tier_migrations`
	/// to reconcile (see `Observed`). The run loop drains after every event,
	/// so it holds at most one entry there; kept as a `Vec` so a test that
	/// handles several events before one drain loses none. Its capacity is
	/// reused: steady state allocates nothing.
	#[cfg(feature = "hybrid_cache_common")]
	observed: Vec<Observed>,

	/// Whether a slow-served hit is considered for the heal although the
	/// cache's corrections are off (`heals_needed`: `OnStall::Divert` or
	/// `PromotionGate::On`), as of the start of this worker pass -- read once
	/// per pass rather than per hit, since it takes the gate configuration's
	/// read lock, which the clients' sets take too.
	#[cfg(feature = "hybrid_cache_common")]
	heals_kept: bool,

	/// Slow-served hits not considered for the heal, for the one-in-
	/// `LAGGING_PROBE_EVERY` sample (`Observed::Probe`). The worker's own.
	#[cfg(feature = "hybrid_cache_common")]
	probe_tick: u64,

	/// SCRATCH (bp-promoload, wf): fixed placement + policy-worker eviction (`crate::worker_fixed`): nothing moves
	/// -- no consumers, the stack's fast budget unlimited, every drain dropped -- and the eviction pass takes only the
	/// stack's victims. `PAPER_WORKER_FIXED=1` at construction (a test sets it on a worker it drives).
	#[cfg(feature = "hybrid_cache_common")]
	fixed: bool,

	/// What the mode did, for `WORKER_FIXED_STATS` at shutdown.
	#[cfg(feature = "hybrid_cache_common")]
	fixed_stats: crate::worker_fixed::Stats,

	/// SCRATCH (bp-promoload, wpp): the prefetch pipeline's settings
	/// (`prefetch_pipeline`): `PAPER_WORKER_PREFETCH` and
	/// `PAPER_WORKER_PREFETCH_LINKS` at construction (a test sets them on a
	/// worker it drives). Distance 0: off, the loop as it was.
	prefetch: prefetch_pipeline::Settings,
	/// rtp phase 2: the stack-driven row movers (`crate::row_mover`), when the map runs `SPLIT_ROW_POLICY=stack` in
	/// the worker-fixed mode; `None` otherwise.
	#[cfg(feature = "hybrid_cache_common")]
	row_mover: Option<crate::row_mover::RowMover>,

	/// Test builds flush the migration consumers after every batch, so a test
	/// sees a migration land when the call that queued it returns. A test
	/// that parks a consumer and keeps driving the worker turns this off.
	#[cfg(all(test, feature = "hybrid_cache_common"))]
	test_flush: bool,

	/// Test builds: when `Some`, every key `apply_evictions` evicts, in order
	/// -- T14 compares victims across stores.
	#[cfg(test)]
	evicted: Option<Vec<HashedKey>>,

	/// Test builds, merged store: how many eviction passes stopped over a
	/// REALLY empty store with `used_size` still over the cache's size -- the
	/// error `apply_evictions` logs (`log` has no logger in this crate's own
	/// binaries, so a test reads this instead).
	#[cfg(all(test, feature = "merged_object_store"))]
	nothing_left_to_evict: u32,

	/// Test builds: when `Some`, every drain `apply_tier_migrations` applies,
	/// reconcile included, in order -- T14 compares them across stores.
	#[cfg(all(test, feature = "hybrid_cache_common"))]
	drained: Option<Vec<TaggedMigration>>,
}

/// What the policy worker keeps to publish M (S5a; `publish_metadata`).
#[cfg(feature = "hybrid_cache_common")]
struct WorkerMetadata {
	/// The object map's worker-side reading (`crate::meta::MapState`): the
	/// DashMap's per-shard table sizes and headroom, nothing for the merged
	/// store, which counts itself.
	map: crate::meta::MapState,

	/// One DRAM value header's usable bytes, for this cache's key type and
	/// the build's layout (`value::dram_header_bytes`).
	header_bytes: u64,

	/// The stack's structures as last published (`PolicyStack::
	/// structure_bytes`, its box not included): an event that changes them
	/// republishes at once. Loads only, so it is compared after every event.
	structures: crate::meta::NodeBytes,

	/// When the whole map was last re-read.
	full_refresh: Instant,
}

/// What the policy worker keeps to publish the gate's figures (S5;
/// `publish_gate`).
#[cfg(feature = "hybrid_cache_common")]
#[derive(Default)]
struct GatePass {
	/// `L_hw`: the most objects the cache has held -- the key ceiling's reuse
	/// floor (`gate::key_ceiling`). Never lowered, not even by a wipe (the
	/// tables keep their capacity; the merged slab's chunks come back to at
	/// most what they were at `L_hw`), except: reset to the live count when
	/// the model changes, or when the metadata cap `F - floor` DECREASES (a
	/// refill re-creates per-object bytes the smaller cap may not hold).
	l_hw: u64,

	/// The M last pushed into the stack (`PolicyStack::set_dram_metadata`);
	/// `None` under the per-object model.
	pushed: Option<CacheSize>,

	/// The model and the metadata cap of the last publication.
	model: Option<crate::gate::MetadataModel>,
	c_meta: CacheSize,

	/// Events handled, for the gate's progress figure.
	events: u64,

	/// The measured M is outside 2x of `L * omega` (`metadata_model_divergence`
	/// counts the entries into it).
	diverged: bool,
}

/// How often `publish_metadata` re-reads the whole map regardless of its
/// write counts: the bound on how long a table growth the worker cannot count
/// (a `del` of an absent key) stays out of M. Every 256 DashMap shards'
/// `try_read` at most ten times a second.
#[cfg(feature = "hybrid_cache_common")]
const METADATA_FULL_REFRESH: Duration = Duration::from_millis(100);

#[cfg(feature = "hybrid_cache_common")]
impl WorkerMetadata {
	fn new<K>() -> Self {
		WorkerMetadata {
			map: Default::default(),
			header_bytes: crate::value::dram_header_bytes::<K>(),
			structures: crate::meta::NodeBytes::default(),
			full_refresh: Instant::now(),
		}
	}
}

/// What one step of `PolicyWorker::evict_victim` did.
enum Victim {
	/// A victim of the stack's order, removed from the map, with its base
	/// size -- the figure `erase` took off the status.
	Evicted(ObjectSize),

	/// The stack named a key the map no longer holds (it is gone from the
	/// stack now); nothing was removed.
	Missed,

	/// Nothing to evict: the stack named none (and no fallback was asked for,
	/// or the merged store has nothing linked).
	Exhausted,
}

impl<K, V> Worker for PolicyWorker<K, V>
where
	Self: 'static + Send,
	K: Eq + Clone + TypeSize + Send + Sync,
	V: Send + Sync,
{
	fn run(&mut self) -> Result<(), CacheError> {
		// Published before the first pass, so a kick can find this thread
		// from the moment it could be parked -- see
		// `AtomicStatus::kick_policy_worker`. Overwrites, rather than keeping
		// the first, so a status ever handed to a second worker would wake
		// the live one and not a thread that has exited.
		self.status.set_policy_worker_thread(thread::current());

		// S5: when this function ends -- by returning or by unwinding -- a set
		// waiting on this worker (the metadata lane) sees it and returns
		// `CacheError::Internal` rather than waiting out its window.
		#[cfg(feature = "hybrid_cache_common")]
		let _gone = crate::gate::WorkerGoneGuard::new(&self.status);

		// Drained into and reused across iterations rather than re-collected
		// into a fresh `Vec` each pass. The collect is needed at all only
		// because `try_iter()` borrows `self.listener` while the loop body
		// needs `&mut self`; keeping one buffer alive means a steady-state
		// poll allocates nothing, instead of allocating (and, under bursty
		// load, repeatedly growing) a new one every millisecond.
		let mut events = Vec::<WorkerEvent>::new();

		// wpp: the prefetch pipeline (`prefetch_pipeline`; `None`: off), and
		// its startup line.
		self.prefetch.announce();

		let mut prefetch = prefetch_pipeline::Pipeline::new(self.prefetch);

		loop {
			// Test builds: a gate test holding the workers.
			#[cfg(all(test, feature = "hybrid_cache_common"))]
			crate::gate::test_hooks::worker_hold();

			events.clear();

			// A tiered cache's pass takes at most `worker_load::pass_events()`
			// of them (all, unless the variable is set); a flat cache's, all.
			#[cfg(feature = "hybrid_cache_common")]
			let bound = match self.tier_migration {
				true => worker_load::pass_events(),
				false => usize::MAX,
			};
			#[cfg(not(feature = "hybrid_cache_common"))]
			let bound = usize::MAX;

			// rf: with PAPER_READ_RING_FIRST=1, Caffeine's order -- every written slot of the read rings first (at most
			// stripes x slots, outside the pass bound), then up to `bound` channel events. The pass is backlogged only
			// when the CHANNEL filled the bound.
			#[cfg(feature = "hybrid_cache_common")]
			let ring_first = match self.status.read_rings() {
				Some(rings) if rings.first() => {
					rings.drain_into(&mut events, usize::MAX);
					events.len()
				}
				_ => 0,
			};
			#[cfg(not(feature = "hybrid_cache_common"))]
			let ring_first = 0usize;

			events.extend(self.listener.try_iter().take(bound));

			// rg: the read rings' hits, after the channel's events (sets first), in whatever room the pass bound left.
			#[cfg(feature = "hybrid_cache_common")]
			if let Some(rings) = self.status.read_rings() {
				if !rings.first() {
					let room = bound.saturating_sub(events.len());

					rings.drain_into(&mut events, room);
				}
			}

			let backlogged = events.len() - ring_first >= bound;

			// Fast-served gets shed while the backlog is deep: by default
			// from 1M events until it falls under 250K, every policy
			// (`worker_load`); `PAPER_WORKER_SHED_EVENTS=0` is off.
			#[cfg(feature = "hybrid_cache_common")]
			// wf: never in fixed placement + worker eviction (`crate::worker_fixed`): a shed hit breaks the order.
			if self.tier_migration && !self.fixed && worker_load::shed_events() != usize::MAX {
				let gate = self.status.gate();
				let backlog = events.len() + self.listener.len();
				let on = worker_load::shed(
					gate.shedding(),
					backlog,
					worker_load::shed_events(),
					worker_load::shed_off_events(),
				);

				gate.set_shedding(on);
			}

			// Whether this pass's slow-served hits may heal with the
			// corrections off: the gate's configuration, once per pass.
			#[cfg(feature = "hybrid_cache_common")]
			if self.tier_migration && !events.is_empty() {
				self.refresh_heals_kept();
			}

			let mut has_current_set = false;

			// wpp: the first units' buckets, which the steps below reach only
			// from their own distance.
			if let Some(pipeline) = prefetch.as_mut() {
				let stack = &*self.policy_stack;

				pipeline.begin(&events, |key| stack.prefetch_ahead(Some(key), None, None));
			}

			let mut pending = events.drain(..);

			while let Some(event) = pending.next() {
				// wpp: hints for the units ahead (`prefetch_pipeline`): here for an
				// event of one unit; a batch's, before each of its gets.
				if let Some(pipeline) = prefetch.as_mut() {
					pipeline.enter();

					if !matches!(event, WorkerEvent::GetBatch(_)) {
						let (bucket, node, links) = pipeline.step(&[], pending.as_slice());

						self.policy_stack.prefetch_ahead(bucket, node, links);
					}
				}

				// Test builds: a gate test slowing the worker down.
				#[cfg(all(test, feature = "hybrid_cache_common"))]
				crate::gate::test_hooks::event_delay();

				match event {
					WorkerEvent::Get(key, served) => self.handle_get(key, served),
					// eb: one client thread's gets in its order (`crate::event_batch`).
					WorkerEvent::GetBatch(gets) => {
						for &(key, served) in gets.iter() {
							// wpp: hints for the units ahead, inside this batch and past it.
							if let Some(pipeline) = prefetch.as_mut() {
								let (bucket, node, links) = pipeline.step(&gets, pending.as_slice());

								self.policy_stack.prefetch_ahead(bucket, node, links);
							}

							self.handle_get(key, served);
						}

						// ebr: the buffer goes back to the clients
						crate::event_batch::recycle(gets);
					},

					WorkerEvent::Set(key, size, resident, _, previous, built, mark, placement) => {
						self.handle_set(key, size, resident, built, previous.map(|(size, _)| size), mark, placement);
						has_current_set = true;
					},

					WorkerEvent::Del(key, _) => self.handle_del(key),
					WorkerEvent::Expire(key) => self.handle_expire(key),

					WorkerEvent::Wipe(ack) => self.handle_wipe(ack.as_ref()),
					WorkerEvent::Resize(max_size) => self.handle_resize(max_size),
					WorkerEvent::ResizeFastTier(size) => self.handle_resize_fast_tier(size),
					WorkerEvent::ResizeLargeFastTier(size) => self.handle_resize_large_fast_tier(size),
					WorkerEvent::ResizeSizeThreshold(size) => self.handle_resize_size_threshold(size),

					WorkerEvent::Shutdown => {
						// Real totals, whatever this run's call volume was.
						self.status.migstats().dump_final();
						crate::total_gate::dump();
						crate::event_batch::dump();

						#[cfg(feature = "hybrid_cache_common")]
						crate::puf::dump(self.status.whole_fast_tier_capacity() as u64, self.status.effective_fast_capacity() as u64);

						crate::lru_ai::dump();
						#[cfg(feature = "tiered_object_map")]
						crate::ict::dump(&self.objects, &self.status);
						// ntc: the streaming-store copies into the slow tier (`crate::nt_copy`), per hook.
						crate::nt_copy::dump();

						if crate::sampled::on() {
							crate::sampled::dump();
crate::mig_bw::dump();
							// ldg: the promotion ledger (`crate::ledger`; nothing unless PAPER_LEDGER=1 took).
							crate::ledger::dump();
							// lct: time-based tiering's summary (`crate::lct`; nothing unless PAPER_LCT or PAPER_LCT_STATS took).
							crate::lct::dump();
							// lcb: the band's summary (`crate::band`; nothing unless a band took).
							crate::band::dump();
						}

						// epr: periodic re-placement's totals (mode on only).
						crate::epoch::dump();

						#[cfg(feature = "hybrid_cache_common")]
						if self.fixed {
							eprintln!("{}", self.fixed_stats.line(self.policy_stack.len(), self.status.live_num_objects()));
						}

						// rtp phase 2: the row movers drained, and how far behind they got.
						#[cfg(feature = "hybrid_cache_common")]
						if let Some(mover) = self.row_mover.take() {
							eprintln!("{}", mover.finish());
						}

						#[cfg(feature = "hybrid_cache_common")]
						if let Some(rings) = self.status.read_rings() {
							rings.dump();
						}

						return Ok(());
					},

					#[cfg(feature = "hybrid_cache_common")]
					WorkerEvent::Audit(reply) => {
						// A requester that stopped waiting is no loss.
						let _ = reply.send(self.placement_audit());
					},

					#[cfg(feature = "hybrid_cache_common")]
					WorkerEvent::MakeRoom(request) => self.handle_make_room(request),

					_ => {},
				}

				// Applied per-event rather than once after the whole batch
				// drains: a `set()` writes its `TieredBuffer` to DRAM
				// synchronously at the API layer, before this worker even
				// sees the event, so the only latency this loop controls is
				// how soon a demotion decision made *during* this batch gets
				// physically executed (moving bytes to PMEM). Migrating
				// per-event shrinks that window from "however long the rest
				// of this batch takes to process" down to one event, at the
				// cost of potentially more, smaller `apply_tier_migrations`
				// calls under heavy concurrent load — cheap to call when
				// there's nothing to migrate (an early-return on an empty
				// drain), so this isn't a meaningful throughput cost.
				//
				// Tested reverting this to once-per-batch while investigating
				// why real DRAM usage doesn't track fast_tier_size (see
				// CLAUDE.md): made no measurable difference (200K-object
				// scale: batched 4030.4/4039.1 MB vs. per-event's original
				// 3959.0/3983.3 MB — within normal run-to-run noise). The
				// allocator-level retention behavior responsible for that gap
				// is independent of this loop's migration granularity.
				//
				// STAYS PER-EVENT, for the latency reason above. It used to
				// have a second one: `apply_migration_batches` PARTITIONS its
				// batch into demotions and promotions and applies all of the
				// first before any of the second, and per-key emission order
				// did not survive that -- a key promoted and then demoted in
				// one drain arrived demote-then-promote and ended up
				// physically in DRAM while the policy stack recorded it as
				// slow, which does not self-heal (`MigrationQueue`'s doc: the
				// stack already believes the newer tier, so it never
				// re-emits). Draining per event never actually closed that
				// hole: ONE event could emit both entries for one key (the
				// merged store's touch queued its promotion before the settle
				// that could demote the key again, until its settle moved to
				// this thread), and the drain after `apply_evictions` below
				// collects a whole eviction loop's decisions.
				// `split_tier_migrations` now closes it for a drain of any
				// width: the partition drops every entry that a later entry
				// for the other tier supersedes, so no key reaches both
				// halves.
				//
				// The reason it was expensive is gone regardless: the merged
				// store's drain used to take a WRITE lock on all 32 shards
				// whenever anything anywhere was pending. Its migrations are
				// now one log the stack owns, and a drain is a `mem::take`.
				#[cfg(feature = "hybrid_cache_common")]
				self.apply_tier_migrations();

				// S5a: an event that changed the stack's structures republishes
				// M now rather than at the end of a pass that may be long.
				#[cfg(feature = "hybrid_cache_common")]
				self.publish_metadata_if_the_stack_changed();

				// S5: a set waiting on this worker (the metadata lane) sees it
				// working through the events ahead of its request.
				#[cfg(feature = "hybrid_cache_common")]
				{
					self.gate_pass.events += 1;

					if self.gate_pass.events % 64 == 0 {
						self.status.gate().set_worker_progress(self.gate_pass.events);
					}
				}
			}

			self.apply_evictions()?;

			// INSTRUMENTATION: the invariant the failing run violated. Sampled on
			// the same cadence as MIGSTATS so the two can be correlated.
			stat! {
				use std::sync::atomic::Ordering;
				let stats = self.status.migstats();
				if stats.diverge_tick.fetch_add(1, Ordering::Relaxed) % 4_096 == 0 {
					let stack_len = self.policy_stack.len();
					let map_len = self.status.live_num_objects() as usize;
					let s = &self.policy_stack;
					let (fo, so, fb, sb) = (
						s.fast_object_count(), s.slow_object_count(),
						s.fast_bytes_used(), s.slow_bytes_used(),
					);
					eprintln!(
						"DIVERGE map={map_len} stack={stack_len} delta={} fallback={} fast_obj={fo} slow_obj={so} fast_b={fb} slow_b={sb} t_ms={}",
						map_len as i64 - stack_len as i64,
						stats.erase_fallbacks.load(Ordering::Relaxed),
						migstats::t_ms(),
					);
				}
			}

			// `apply_evictions` runs every outer-loop iteration regardless
			// of whether `events` was non-empty (unlike the per-event call
			// above, gated on there being an event to process at all) --
			// this matters because `S3FifoCompactHybridStack::evict_one` can
			// push a real (key, Tier::Fast) migration as a side effect of its
			// eviction sweep (`give_second_chance`, the CLOCK-style "reused
			// second chance" mechanic: a key found with its reference bit
			// set gets promoted instead of evicted). Every other hybrid
			// stack's `evict_one` only ever pops-and-removes for a real
			// eviction -- it never touches `self.migrations` -- so this call
			// was previously safe to omit here; it's a correctness
			// requirement now that at least one stack's eviction sweep can
			// produce a promotion. Cheap early-return when there's nothing
			// to migrate, same as the per-event call above.
			#[cfg(feature = "hybrid_cache_common")]
			self.apply_tier_migrations();

			// Once per pass, after every migration and eviction this pass
			// could produce has already been applied -- so what gets published
			// here is exactly as current as a per-event refresh would have
			// left it, without putting those stores on the per-read path. See
			// `refresh_tier_gauges`.
			#[cfg(feature = "hybrid_cache_common")]
			self.refresh_tier_gauges();

			// S5a: M, after this pass's sets, migrations and evictions, and
			// before the MEMTS line that prints it.
			#[cfg(feature = "hybrid_cache_common")]
			self.publish_metadata(false);

			// S5: eff, the key ceiling and the stack's M from it -- and every
			// stack's settles re-run against them (`publish_gate`).
			#[cfg(feature = "hybrid_cache_common")]
			{
				self.publish_gate();
				self.status.gate().set_worker_progress(self.gate_pass.events);

				// A WHOLE pass ended -- this batch's events, the evictions, the
				// publication and its resettle -- what the byte gate's watchdog
				// counts (`gate::STALL_PASSES`); no other publication is one. A
				// pass that hit `worker_load::pass_events` took only part of
				// the channel, and is not one.
				if !backlogged {
					self.status.gate().end_pass();
				}
			}

			// Once per pass: push this thread's retired values into the global
			// garbage queue and try to advance the epoch.
			//
			// This worker is where most values die -- every eviction and every
			// superseded migration retires one -- and a deferral sits in the
			// LOCAL bag of the thread that made it until that thread pins
			// enough more times to fill the bag. Between two bursts of
			// evictions this thread sleeps in `delay_event_loop`, so without
			// this the cache's real footprint would stay a whole burst above
			// what it reports, for as long as the lull lasts. Cheap when there
			// is nothing to flush.

			let now = Instant::now();

			// After the gauges, so the MEMTS line and the integral see this
			// pass's migrations and evictions. See `instrument_pass`.
			#[cfg(feature = "hybrid_cache_common")]
			self.instrument_pass(now);

			// The pass is complete: what a test waits on to see that a kick
			// reached this thread.
			#[cfg(test)]
			self.status.record_policy_worker_pass();

			// lx: a pass whose eviction call stopped at `PAPER_EVICT_CALL_MAX` has evictions left: no sleep.
			self.delay_event_loop(now, has_current_set, backlogged || crate::total_gate::last_call_capped());
		}
	}
}

impl<K, V> PolicyWorker<K, V>
where
	// `Send + Sync`: the worker holds the object map on its own thread (and a
	// tiered cache's migration consumers share it); they hold for every real
	// instantiation. `Clone` is required because a tier migration now rebuilds the
	// value header around the key it copies from the old one -- see
	// `TieredValue::migrated_to`.
	K: 'static + Eq + Clone + TypeSize + Send + Sync,
	V: 'static + Send + Sync,
{
	pub fn new(
		listener: WorkerReceiver,
		objects: ObjectMapRef<K, V>,
		status: StatusRef,
		overhead_manager: OverheadManagerRef,
	) -> Result<Self, CacheError> {
		// The first worker built in the process fixes the `t_ms` origin.
		migstats::mark_origin();

		let max_cache_size = status.max_size();

		let policy = status.policy();
		#[cfg(not(feature = "merged_object_store"))]
		let policy_stack = init_policy_stack(policy, max_cache_size);

		// The merged store is both the object map and the eviction stack, so
		// the stack is built over the SAME `Arc` rather than allocated
		// alongside it. `init_policy_stack` is bypassed entirely: there is no
		// second structure for it to construct.
		// Fallible, and the `?` is the whole of the ripple: a merged build asked
		// for a policy whose order the store does not implement now fails to
		// CONSTRUCT rather than quietly running a different order. Both
		// enclosing constructors already returned `Result<Self, CacheError>`,
		// and every caller above them -- `WorkerFanout::new`,
		// `PaperCache::new` / `new_sized_compact` -- already propagates, so the
		// error surfaces where the cache is built and never at first use.
		#[cfg(feature = "merged_object_store")]
		let policy_stack: Box<dyn PolicyStack> = Box::new(
			policy_stack::merged_stack::MergedStackHandle::new(
				objects.clone(),
				policy,
				max_cache_size,
			)?,
		);

		// The status's snapshot: the one the client's size check reads.
		let eviction_watermarks = status.eviction_watermarks();

		let worker = PolicyWorker {
			listener,

			objects,
			status,
			overhead_manager,

			policy_stack,
			eviction_watermarks,

			last_set_time: None,

			prefetch: prefetch_pipeline::Settings::from_env(),

			#[cfg(feature = "hybrid_cache_common")]
			#[cfg(feature = "hybrid_cache_common")]
			tier_migration: false,

			#[cfg(feature = "hybrid_cache_common")]
			fixed: false,

			#[cfg(feature = "hybrid_cache_common")]
			fixed_stats: Default::default(),

			#[cfg(feature = "hybrid_cache_common")]
			row_mover: None,

			#[cfg(feature = "hybrid_cache_common")]
			migration_queue: None,

			#[cfg(feature = "hybrid_cache_common")]
			phys_pass: crate::phys::PassInstrument::new(Instant::now()),

			#[cfg(feature = "hybrid_cache_common")]
			promo_retry: PromotionRetry::default(),

			#[cfg(feature = "hybrid_cache_common")]
			metadata: WorkerMetadata::new::<K>(),

			#[cfg(feature = "hybrid_cache_common")]
			gate_pass: GatePass::default(),

			#[cfg(feature = "hybrid_cache_common")]
			observed: Vec::new(),

			#[cfg(feature = "hybrid_cache_common")]
			heals_kept: false,

			#[cfg(feature = "hybrid_cache_common")]
			probe_tick: 0,

			#[cfg(all(test, feature = "hybrid_cache_common"))]
			test_flush: true,

			#[cfg(test)]
			evicted: None,

			#[cfg(all(test, feature = "merged_object_store"))]
			nothing_left_to_evict: 0,

			#[cfg(all(test, feature = "hybrid_cache_common"))]
			drained: None,
		};

		Ok(worker)
	}

	/// Constructs a `PolicyWorker` that physically migrates object bytes
	/// between tiers whenever `PaperPolicy::LruCompactHybrid`'s
	/// `LruCompactHybridStack`, `PaperPolicy::LfuCompactHybrid`'s
	/// `LfuCompactHybridStack`, `PaperPolicy::TwoQCompactHybrid`'s
	/// `TwoQCompactHybridStack`, `PaperPolicy::FifoCompactHybrid`'s
	/// `FifoCompactHybridStack` -- or any other hybrid design's stack --
	/// reports a promotion or demotion (see `apply_tier_migrations`).
	///
	/// `migrate` reallocates a value into the representation for the given
	/// `Tier` (e.g. `TieredBuffer::new_fast`/`new_slow`). Promotion/demotion/
	/// eviction counters and the current tier gauges are recorded directly
	/// on `status` (see `apply_tier_migrations`), which is why this
	/// constructor needs no separate stats parameter.
	#[cfg(feature = "hybrid_cache_common")]
	pub fn new_with_tier_migration(
		listener: WorkerReceiver,
		objects: ObjectMapRef<K, V>,
		status: StatusRef,
		overhead_manager: OverheadManagerRef,
	) -> Result<Self, CacheError> {
		// The first worker built in the process fixes the `t_ms` origin.
		migstats::mark_origin();

		let max_cache_size = status.max_size();

		let policy = status.policy();
		#[cfg(not(feature = "merged_object_store"))]
		let policy_stack = init_policy_stack(policy, max_cache_size);

		// The merged store is both the object map and the eviction stack, so
		// the stack is built over the SAME `Arc` rather than allocated
		// alongside it. `init_policy_stack` is bypassed entirely: there is no
		// second structure for it to construct.
		// Fallible, and the `?` is the whole of the ripple: a merged build asked
		// for a policy whose order the store does not implement now fails to
		// CONSTRUCT rather than quietly running a different order. Both
		// enclosing constructors already returned `Result<Self, CacheError>`,
		// and every caller above them -- `WorkerFanout::new`,
		// `PaperCache::new` / `new_sized_compact` -- already propagates, so the
		// error surfaces where the cache is built and never at first use.
		#[cfg(feature = "merged_object_store")]
		let policy_stack: Box<dyn PolicyStack> = Box::new(
			policy_stack::merged_stack::MergedStackHandle::new(
				objects.clone(),
				policy,
				max_cache_size,
			)?,
		);

		// wf: fixed placement + worker eviction (`crate::worker_fixed`): nothing moves, so no consumers.
		let fixed = crate::worker_fixed::on();

		#[cfg(feature = "hybrid_cache_common")]
		let migration_queue = match fixed {
			true => None,
			false => migration_queue::MigrationQueue::spawn(
				objects.clone(),
				migration_queue::threads(),
				status.clone(),
			),
		};

		// rtp phase 2: the stack-driven rows' movers (`crate::row_mover`), in the mode only.
		let row_mover = if fixed { Self::row_mover_for(&objects, policy) } else { None };

		// The status's snapshot: the one the client's size check reads.
		let eviction_watermarks = status.eviction_watermarks();

		let worker = PolicyWorker {
			listener,

			objects,
			status,
			overhead_manager,

			policy_stack,
			eviction_watermarks,

			last_set_time: None,

			prefetch: prefetch_pipeline::Settings::from_env(),

			tier_migration: true,

			fixed,

			fixed_stats: Default::default(),

			row_mover,

			#[cfg(feature = "hybrid_cache_common")]
			migration_queue,

			#[cfg(feature = "hybrid_cache_common")]
			phys_pass: crate::phys::PassInstrument::new(Instant::now()),

			#[cfg(feature = "hybrid_cache_common")]
			promo_retry: PromotionRetry::default(),

			#[cfg(feature = "hybrid_cache_common")]
			metadata: WorkerMetadata::new::<K>(),

			#[cfg(feature = "hybrid_cache_common")]
			gate_pass: GatePass::default(),

			#[cfg(feature = "hybrid_cache_common")]
			observed: Vec::new(),

			#[cfg(feature = "hybrid_cache_common")]
			heals_kept: false,

			#[cfg(feature = "hybrid_cache_common")]
			probe_tick: 0,

			#[cfg(all(test, feature = "hybrid_cache_common"))]
			test_flush: true,

			#[cfg(test)]
			evicted: None,

			#[cfg(all(test, feature = "merged_object_store"))]
			nothing_left_to_evict: 0,

			#[cfg(all(test, feature = "hybrid_cache_common"))]
			drained: None,
		};

		// M from the start: an empty map's tables and arrays, an empty stack,
		// no headers -- before the first `Set` can move it. And the gate's
		// figures from it (S5), before the constructor returns the cache.
		let mut worker = worker;

		// wf: the stack's fast budget unlimited from the start (`handle_resize_fast_tier` keeps it so), and the line.
		if fixed {
			let budget = worker.fixed_fast_budget();
			worker.policy_stack.resize_fast_tier(budget);

			// rtp phase 2: the stack's budget is rows alone: no metadata reservation out of it.
			if worker.row_mover.is_some() {
				worker.policy_stack.set_dram_metadata(Some(0));
			}

			let max_size = worker.status.max_size();
			let (trigger, drain) = worker.eviction_watermarks.bytes(max_size);

			crate::worker_fixed::announce(
				policy,
				&format!("{:?} trigger={trigger} drain_to={drain} max_size={max_size}", worker.eviction_watermarks),
				worker.status.read_rings().is_some(),
			);

			crate::puf::announce(worker.status.whole_fast_tier_capacity() as u64);

			#[cfg(feature = "tiered_object_map")]
			crate::ict::announce(worker.status.whole_fast_tier_capacity() as u64);
			if let Some(mover) = &worker.row_mover {
				eprintln!(
					"ROWSTACK on: policy={policy} rows={} row_unit={} stack_fast_capacity={budget} drain_target={} movers={} queue={} sample_every={} table={} (the stack's fast part is the rows kept in DRAM, objects static; its moves go to the row movers)",
					mover.rows(),
					crate::row_mover::ROW_UNIT,
					policy_stack::drain_target::ratio(),
					mover.movers(),
					crate::row_mover::QUEUE,
					crate::row_mover::SAMPLE_EVERY,
					mover.note,
				);
			}
		}

		// pu2: the active/inactive LRU's line (`crate::lru_ai`), when on.
		crate::lru_ai::announce(worker.status.policy());
		worker.publish_metadata(true);
		worker.publish_gate();

		#[cfg(feature = "hybrid_cache_common")]
		worker.refresh_heals_kept();

		Ok(worker)
	}

	/// `served` is the tier a hit's value was served from, `None` on a miss.
	fn handle_get(&mut self, key: HashedKey, served: Option<Tier>) {
		// rtp phase 2: one GET hit in `SAMPLE_EVERY`: where the stack wants its row (before it hears this hit)
		// against the table the row is in.
		#[cfg(feature = "hybrid_cache_common")]
		if served.is_some() {
			if let Some(mover) = &self.row_mover {
				if mover.sample_due() {
					mover.sample(key, self.policy_stack.placement_of(key));
				}
			}
		}

		self.policy_stack.record_access(key, served.is_some());

		// An LFU slow hit settles, and a settle can latch.
		#[cfg(feature = "hybrid_cache_common")]
		self.publish_admission_latch();

		// The heal (see `Observed`): only a hit served from the SLOW tier is
		// checked against the stack's placement, and only while nothing of its
		// bucket is in flight -- one load. A fast-served hit and a miss cost
		// this one comparison and nothing else.
		#[cfg(feature = "hybrid_cache_common")]
		if self.tier_migration && !self.fixed && served == Some(Tier::Slow) {
			// Corrections off (`Observed`, "Corrections off") and no reason to
			// keep the heal: nothing is healed, and one such hit in
			// `LAGGING_PROBE_EVERY` is looked at for the record only.
			if !self.heals_kept && !self.status.corrections() {
				let tick = self.probe_tick;
				self.probe_tick = tick.wrapping_add(1);

				if tick % LAGGING_PROBE_EVERY == 0 {
					let quiet = self.status.migration_in_flight().pending(key) == 0;

					self.observed.push(Observed::Probe { key, quiet });
				}

				return;
			}

			let quiet = self.status.migration_in_flight().pending(key) == 0;

			self.observed.push(Observed::ServedSlow { key, quiet });
		}
	}

	/// Whether a slow-served hit is considered for the heal although the
	/// corrections are off: only where bytes can lag a FAST placement without
	/// a stale move (`Observed`, "Corrections off") -- the byte gate's
	/// `OnStall::Divert` (a diverted key is promoted by its first slow-served
	/// hit, by design) and `PromotionGate::On` (the retry of declined
	/// promotions drops keys past its cap). A relaxed load and the gate
	/// configuration's read lock.
	#[cfg(feature = "hybrid_cache_common")]
	fn heals_needed(&self) -> bool {
		let gate = self.status.gate();

		gate.promotion_gate() == crate::gate::PromotionGate::On
			|| gate.config().on_stall == crate::gate::OnStall::Divert
	}

	/// `heals_kept` from the gate's configuration now: once per worker pass
	/// that has events, at construction, and by a test that changes the
	/// configuration under a worker it drives itself.
	#[cfg(feature = "hybrid_cache_common")]
	pub(crate) fn refresh_heals_kept(&mut self) {
		self.heals_kept = self.heals_needed();
	}

	/// `dram_resident` is the part of `size` that never migrates; the policy
	/// stack needs it to keep `fast_used` / `slow_used` to migrating bytes.
	///
	/// `previous` is the base size of the value the map insert replaced
	/// (`None`: it replaced nothing). It tells the stack what the insert did
	/// (`SetEvent`: `Fresh`, or `Replaced` and whether the size changed) --
	/// which only the merged store needs, its index being the map the client
	/// already wrote (`MergedStore::worker_set`) -- and it is the new-key
	/// rule's `fresh`.
	///
	/// `built` is the tier the value's bytes were allocated in, which the
	/// next `apply_tier_migrations` reconciles against the stack's placement
	/// (see `Observed`) -- on every set, since the client's choice can be
	/// stale whatever the design.
	///
	/// `fresh` and `mark` (the landed count of the key's migration bucket the
	/// client read before publishing) are the new-key rule's inputs: the rule
	/// applies when the stack did not place the key BEFORE this event and the
	/// bucket moved since the mark (`Observed`). So it is decided here, before
	/// the stack handles the set. "Did not place" is `fresh`, or -- for a map
	/// insert that replaced a value -- the stack's own `placement_of` being
	/// `None`: a `del` on one thread racing a `set` on another can reach the
	/// worker between two sets of the key and untrack it while a value is
	/// live, and the second set then admits the key without a push although
	/// it replaced a value. That probe is taken only when the bucket moved. It
	/// is exact for both stores: the merged store's `placement_of` is `None`
	/// until the worker links a value, as a DashMap stack's is until it
	/// inserts the key. A `fresh` set the stack still tracks (a re-set that
	/// reached the worker before the `Del` or reap it follows, or -- merged --
	/// one an earlier `Set` of the key linked on its behalf) is treated as
	/// new: one declined corrective at most.
	///
	/// The LFU latch this handling may have moved is published at once
	/// (`publish_admission_latch`).
	///
	/// `placement` is where the client placed the value (S5): `Structural`
	/// when it was larger than an empty fast tier and built slow for that;
	/// the stack places such a key slow (`PolicyStack::insert_placed`). A
	/// `Normal` set the stack's own check made structural -- eff moved between
	/// the client's decision and this -- is counted.
	fn handle_set(
		&mut self,
		key: HashedKey,
		size: ObjectSize,
		dram_resident: ObjectSize,
		built: Tier,
		previous: Option<ObjectSize>,
		mark: u32,
		placement: Placement,
	) {
		// The value this `Set` published is gone: an eviction pass (or a
		// MakeRoom) took it between the client's map insert and this event, or a
		// delete or reap on another thread did. The client inserts before it
		// broadcasts, so an absent key means removed since, and any later event
		// for it is behind this one. Admitting it would track an object the map
		// no longer holds, which nothing would ever remove (T9's 2Q full
		// fast-admission "never quiesced": stack 44 against map 43). The merged
		// store needs no check: it never evicts a value the worker has not
		// linked.
		#[cfg(not(feature = "merged_object_store"))]
		if !self.object_exists(key) {
			// S5a: the client's insert may still have grown the map's table.
			#[cfg(feature = "hybrid_cache_common")]
			if self.tier_migration {
				crate::meta::map_write(&self.objects, &mut self.metadata.map, key);
			}

			return;
		}

		let fresh = previous.is_none();

		// Corrections off (the default): no fence, and neither probe.
		#[cfg(feature = "hybrid_cache_common")]
		let fence = self.tier_migration
			&& self.status.corrections()
			&& self.status.migration_in_flight().moved_since(key, mark)
			&& (fresh
				|| self.policy_stack.placement_of(key).is_none());

		let event = match previous {
			None => SetEvent::Fresh,
			Some(previous) => SetEvent::Replaced { resized: previous != size },
		};

		// wf: fixed placement (`crate::worker_fixed`): the stack is told nothing of where the bytes are -- it books every
		// key fast, its budget unlimited, so a structural key is not re-placed (and so promoted) by its first hit --
		// and the set is counted by where it was built.
		#[cfg(feature = "hybrid_cache_common")]
		let placement = match self.fixed {
			true => {
				self.fixed_stats.set(built, placement == Placement::Structural);
				Placement::Normal
			},
			false => placement,
		};

		// rtp phase 2: stack-driven rows (`crate::row_mover`): every key costs the stack one row, whatever its size.
		#[cfg(feature = "hybrid_cache_common")]
		let (size, dram_resident) = if self.row_mover.is_some() { (crate::row_mover::ROW_UNIT, 0) } else { (size, dram_resident) };

		// rtp phase 2: LFU's shut admission latch files a new key slow and pushes nothing (the client is meant to
		// have built it slow, the reconcile fixing the rest); the map filed its row in DRAM, so its move is queued here.
		#[cfg(feature = "hybrid_cache_common")]
		let latched = self.row_mover.is_some() && fresh && self.policy_stack.admission_latched();

		let applied = self.policy_stack.insert_placed(key, size, dram_resident, event, placement);

		#[cfg(feature = "hybrid_cache_common")]
		if latched && self.policy_stack.placement_of(key) == Some(Tier::Slow) {
			if let Some(mover) = &self.row_mover {
				mover.submit_unpushed(key, Tier::Slow);
			}
		}

		#[cfg(feature = "hybrid_cache_common")]
		if applied == Placement::Structural && placement != Placement::Structural {
			self.status.gate().count_structural_placement();
		}

		#[cfg(not(feature = "hybrid_cache_common"))]
		let _ = applied;

		#[cfg(feature = "hybrid_cache_common")]
		self.publish_admission_latch();

		#[cfg(feature = "hybrid_cache_common")]
		if self.tier_migration {
			self.observed.push(match placement {
				Placement::Diverted => Observed::Diverted { key, fence },
				_ => Observed::Built { key, built, fence },
			});

			// S5a: this set's insert may have grown the map's table (any
			// insert can, at the load limit -- see `crate::meta::ShardState`).
			crate::meta::map_write(&self.objects, &mut self.metadata.map, key);
		}

		#[cfg(not(feature = "hybrid_cache_common"))]
		let _ = (built, fresh, mark);
	}

	fn handle_del(&mut self, key: HashedKey) {
		self.policy_stack.remove(key);

		// S5a: the delete looked the key up with `entry`, which reserves a
		// slot in its DashMap shard first (`crate::meta::ShardState`).
		#[cfg(feature = "hybrid_cache_common")]
		if self.tier_migration {
			crate::meta::map_write(&self.objects, &mut self.metadata.map, key);
		}
	}

	/// Drops a key the `TtlWorker` has already reaped out of the object map.
	///
	/// Same stack bookkeeping as `handle_del` -- the object is gone either
	/// way, and the policy stack should not go on ranking it or counting its
	/// bytes -- behind one guard `handle_del` does not need.
	///
	/// The guard exists because a reap is not synchronous with this worker.
	/// `TtlWorker` erases the object and then sends `Expire`; nothing stops a
	/// `set()` on that same key from landing in between, in which case the map
	/// entry this event refers to has already been replaced by a live one.
	/// Removing the key from the stack then would desync in the opposite
	/// direction -- an object present in the map but absent from the stack,
	/// which is strictly worse than the staleness being fixed here, since such
	/// an object can never be chosen for eviction and its bytes go
	/// unaccounted for in the hybrid stacks' tier gauges for as long as it
	/// lives.
	///
	/// Re-reading the map here rather than at send time is what makes this
	/// safe: both the re-set's `WorkerEvent::Set` and this event land in the
	/// same single-consumer channel, so whichever order they arrive in, the
	/// map lookup performed *at the moment this event is handled* agrees with
	/// the stack state this worker is about to produce.
	///
	/// The merged store's handle is the exception (`remove_is_retire`): its
	/// `remove` retires a DEAD slot of the key -- the one the reap left on the
	/// list -- and never the live one, so it is called whatever the map holds.
	/// Guarded, it would leave that DEAD slot behind whenever the key was set
	/// again before this event.
	fn handle_expire(&mut self, key: HashedKey) {
		let live = self.object_exists(key);

		// Live: re-set between the reap and this notification, or live all
		// along and left in place by the reap (`EraseKey::Expired`). Either
		// way the entry belongs to that live object.
		if !live || self.policy_stack.remove_is_retire() {
			self.policy_stack.remove(key);
		}

		// S5a: the reap looked the key up with `entry`, as a delete does.
		#[cfg(feature = "hybrid_cache_common")]
		if self.tier_migration {
			crate::meta::map_write(&self.objects, &mut self.metadata.map, key);
		}
	}

	/// Whether the object map still holds `key`.
	///
	/// Two bodies because the `object_store` module -- and so the
	/// `ObjectStore` trait that supplies `get_ref` -- is itself gated on a
	/// storage feature being selected (`lib.rs`). A build that selects none
	/// (bare `eviction_stacks_pmem`, say) still resolves `ObjectMapRef` to the
	/// default `DashMap` shape, which answers this directly.
	#[cfg(any(feature = "all_dram", feature = "key_value_pmem"))]
	fn object_exists(&self, key: HashedKey) -> bool {
		self.objects.get_ref(&key).is_some()
	}

	#[cfg(not(any(feature = "all_dram", feature = "key_value_pmem")))]
	fn object_exists(&self, key: HashedKey) -> bool {
		self.objects.contains_key(&key)
	}

	fn handle_resize(&mut self, size: CacheSize) {
		self.policy_stack.resize(size);
	}

	/// Runtime-adjusts the fast-tier byte budget. Honoured by every hybrid
	/// design's stack; a no-op for every non-hybrid one. May itself trigger
	/// demotions, drained by `apply_tier_migrations` on the next pass through
	/// the event loop.
	/// wf: the stack's fast budget in the worker-fixed mode: unlimited; or (rtp phase 2, stack-driven rows) the
	/// budget's rows at `ROW_UNIT` each, over the drain target, so the settle holds the fast part at those rows.
	#[cfg(feature = "hybrid_cache_common")]
	fn fixed_fast_budget(&self) -> CacheSize {
		match &self.row_mover {
			Some(mover) => ((mover.rows() * crate::row_mover::ROW_UNIT as u64) as f64 / policy_stack::drain_target::ratio()).ceil() as CacheSize,
			None => crate::worker_fixed::UNLIMITED,
		}
	}

	/// rtp phase 2: the row movers, when the map runs the stack-driven row policy and `policy` is a stack this can
	/// use (LRU, LFU); else `None` (a `ROWSTACK refused` line when the map asked for them).
	#[cfg(all(feature = "hybrid_cache_common", feature = "tiered_object_map"))]
	fn row_mover_for(objects: &ObjectMapRef<K, V>, policy: PaperPolicy) -> Option<crate::row_mover::RowMover> {
		let rows = objects.row_stack_rows()?;

		if !matches!(policy, PaperPolicy::LruCompactHybrid | PaperPolicy::LfuCompactHybrid | PaperPolicy::LfuGlobalCompactHybrid) {
			eprintln!("ROWSTACK refused: policy={policy}: the stack-driven rows need lru-compact-hybrid or lfu(-global)-compact-hybrid; every row stays in DRAM");
			return None;
		}

		let (apply, probe) = (objects.clone(), objects.clone());

		let mut mover = crate::row_mover::RowMover::spawn(
			rows,
			crate::row_mover::movers(),
			std::sync::Arc::new(move |key: HashedKey, tier: Tier| apply.move_row(key, tier)),
			std::sync::Arc::new(move |key: HashedKey| probe.table_of(&key)),
		);

		// rsa: which DRAM row table, for the ROWSTACK line.
		mover.note = objects.row_table_note();

		Some(mover)
	}

	/// rtp phase 2: no row movers without the per-tier map.
	#[cfg(all(feature = "hybrid_cache_common", not(feature = "tiered_object_map")))]
	fn row_mover_for(objects: &ObjectMapRef<K, V>, policy: PaperPolicy) -> Option<crate::row_mover::RowMover> {
		let _ = (objects, policy);
		None
	}

	fn handle_resize_fast_tier(&mut self, size: CacheSize) {
		// wf: fixed placement + worker eviction (`crate::worker_fixed`): the stack's fast budget is unlimited, so it
		// books every key fast, never settles and queues no move; its order is all it is used for.
		#[cfg(feature = "hybrid_cache_common")]
		let size = if self.fixed { self.fixed_fast_budget() } else { size };

		self.policy_stack.resize_fast_tier(size);

		// A grow unlatches LFU admission; a shrink's settle can latch it.
		#[cfg(feature = "hybrid_cache_common")]
		self.publish_admission_latch();
	}

	/// Runtime-adjusts the LARGE fast segment's byte budget
	/// (`lru_sized_compact_hybrid_cache` specifically). No-op for every other
	/// policy stack. May itself trigger demotions, drained by
	/// `apply_tier_migrations` on the next pass through the event loop.
	fn handle_resize_large_fast_tier(&mut self, size: CacheSize) {
		self.policy_stack.resize_large_fast_tier(size);
	}

	/// Runtime-adjusts the small/large size-classification threshold
	/// (`lru_sized_compact_hybrid_cache`). No-op for every other policy stack.
	fn handle_resize_size_threshold(&mut self, size: CacheSize) {
		self.policy_stack.resize_size_threshold(size);
	}

	/// Empties the cache, on this thread, and then answers `ack` -- which
	/// `PaperCache::wipe` waits on. The object map and, at once, the status
	/// (`AtomicStatus::clear`: what the map's clear removed is SUBTRACTED
	/// from the object count and the base size, so a client's insert racing
	/// the clear stays counted exactly -- removed and taken off, or live and
	/// kept -- and every counter reset, the LFU latch mirror among them);
	/// then the stack and, on a tiered cache, the tier gauges
	/// and the latch, republished from the empty stack: so when `wipe`
	/// returns, `hybrid_stats` already reads an empty cache, and a `Set` this
	/// worker handled before the `Wipe` cannot have left a live key its stack
	/// no longer tracks (the map is cleared with it). Under the merged store
	/// the map IS the stack, and its worker-owned state -- the link count, the
	/// latch, the DEAD slots -- has one writer.
	///
	/// What can still diverge is a value published before this clear whose
	/// `Set` is behind the `Wipe` in the channel: cleared with the map here,
	/// its `Set` then finds nothing in the merged store; a DashMap stack
	/// inserts it anyway, a ghost entry evicted later as `KeyNotFound`.
	fn handle_wipe(&mut self, ack: Option<&Sender<()>>) {
		let overhead_manager = &self.overhead_manager;

		// The heap bytes behind the keys are summed here: the stores are not bound to `K: 'static`.
		let key_bytes = std::cell::Cell::new(0u64);
		let cleared = self.objects.clear_counted(|object| {
			key_bytes.set(key_bytes.get() + object.key_heap_bytes());
			overhead_manager.base_size(object)
		});
		let cleared = crate::status::Cleared { key_bytes: key_bytes.get(), ..cleared };

		self.status.clear(cleared);

		self.policy_stack.clear();

		#[cfg(feature = "hybrid_cache_common")]
		{
			self.observed.clear();
			self.refresh_tier_gauges();

			// S5a: every table kept its capacity (DashMap, the
			// merged buckets), the merged slab freed its chunks, the headers
			// went with their values. Re-read all of it.
			self.publish_metadata(true);

			// S5: and the gate's figures from it: L = 0 opens the key ceiling.
			self.publish_gate();

			// B2: every waiter re-checks against the emptied tier now, not at
			// its next poll.
			self.status.gate().wake_waiters();
		}

		// A client that stopped waiting is no loss.
		if let Some(ack) = ack {
			let _ = ack.send(());
		}
	}

	/// Applies every tier migration the policy stack has accumulated.
	///
	/// One body for all hybrid designs; the two per-design accounting
	/// differences live on the stack itself. `inline_demotion_accounting`
	/// is `false` only for the LFU-style design, whose `Tier::Slow` entries
	/// are not always genuine demotions -- its true count arrives through
	/// `drain_demotions` (zero for every other stack). The FIFO design
	/// never emits `Tier::Fast`, so its promotion counter stays 0 through
	/// the same per-entry path rather than by special case.
	///
	/// The drain carries the reconcile's correctives for whatever the event
	/// just handled observed (`drain_reconciled`).
	#[cfg(feature = "hybrid_cache_common")]
	fn apply_tier_migrations(&mut self) {
		// wf: fixed placement + worker eviction (`crate::worker_fixed`): nothing moves. The stack's drain (empty: its
		// budget is unlimited) and what the events observed -- the reconcile's and the heal's input -- are dropped
		// unread: no placement probe, no corrective, no retry of declined promotions.
		if self.fixed {
			let drained = self.policy_stack.drain_tagged_migrations();

			// rtp phase 2: stack-driven rows: the stack's moves are the rows' (`crate::row_mover`).
			match &self.row_mover {
				Some(mover) => drained.iter().for_each(|m| mover.submit(m.0, m.1)),
				None => self.fixed_stats.dropped(drained.len() as u64),
			}
			self.observed.clear();

			let _ = self.policy_stack.drain_demotions();

			return;
		}

		let (inline_demotion_accounting, migrations) = self.drain_reconciled();

		#[cfg(test)]
		if let Some(drained) = &mut self.drained {
			drained.extend_from_slice(&migrations);
		}

		// Handed over whole: `apply_migration_batches` does the split itself
		// (`split_tier_migrations`), and taking the drain unsplit is what
		// makes that the only way in.
		if !migrations.is_empty() {
			self.apply_migration_batches(migrations, inline_demotion_accounting);
		}

		let drained_demotions = self.policy_stack.drain_demotions();

		if drained_demotions > 0 {
			self.status.record_hybrid_demotions(drained_demotions);
		}
	}

	/// The stack's drain, tagged (`drain_tagged_migrations`), with the
	/// reconcile's correctives for this event's observations APPENDED and
	/// tagged `MigrationOrigin::Reconcile` (see `Observed` for the whole
	/// argument), and whether completed slow moves count as demotions for
	/// this stack.
	///
	/// The drain is taken FIRST and the placement read after it, so the
	/// placement is at least as new as every intent the drain carries: read
	/// the other way round a corrective could be computed from a placement
	/// OLDER than an entry it is then appended behind, and win. (Every stack
	/// now decides only on this thread, so nothing can push between the two;
	/// the order costs nothing and keeps the argument local.) A corrective is
	/// appended exactly when this event leaves the bytes somewhere other than
	/// the placement: the stack's own last entry for the key in this drain if
	/// it queued one, else where the client observed them (`corrective`). So a
	/// stack that already queued the move -- LRU's re-promotion on a re-set,
	/// LFU's admission to slow before it latches -- is not sent a duplicate.
	/// The new-key rule appends one even when the bytes were built at the
	/// placement, unless the drain's last entry for the key names it.
	///
	/// Cost, per `Set`: one `placement_of` -- a probe of the stack's index;
	/// on the merged store a shard READ lock and a probe -- plus a reverse scan
	/// of this event's drain, which is empty in the common case and never
	/// longer than the work the stack just did. The same per hit served from
	/// the slow tier; nothing per fast-served hit or miss (`handle_get`). It
	/// is a second lookup rather than a tier the set's handling hands back:
	/// `insert_resident` returns nothing, and no stack holds its final
	/// placement at its end in one place -- the settle after an insert can
	/// move the key itself -- so handing it back would mean a new return
	/// value through every stack, the flat ones included, to save one probe.
	#[cfg(feature = "hybrid_cache_common")]
	fn drain_reconciled(&mut self) -> (bool, Vec<TaggedMigration>) {
		let stack = &mut self.policy_stack;

		let mut migrations = stack.drain_tagged_migrations();

		// A diverted set's value stays in CXL until its first slow-served hit
		// (S5 B2): a promotion the stack queued for the key while handling its
		// `Set` -- an overwrite's re-promotion, say -- is dropped, as no
		// corrective toward fast is queued for it. What the stack places is
		// unchanged: the key lags, and the audit counts it.
		for observed in &self.observed {
			if let Observed::Diverted { key, .. } = *observed {
				migrations.retain(|&(k, tier, origin)| !(k == key && tier == Tier::Fast && origin == MigrationOrigin::Stack));
			}
		}

		for observed in self.observed.drain(..) {
			// A slow hit whose bucket is busy is not healed, wherever it is
			// placed: no probe. Counted as a skipped heal -- an upper bound,
			// the placement not being read.
			if let Observed::ServedSlow { quiet: false, .. } = observed {
				stat!(self.status.migstats().reconcile_get_heal_skipped.fetch_add(1, std::sync::atomic::Ordering::Relaxed););
				continue;
			}

			// A sampled hit with the heal off: counted when the heal would have
			// promoted it AND the value's bytes are still slow now (a promotion
			// that landed between the client's read and this event is not a
			// lag -- the heal would have queued it, and it would have
			// declined); never queued. A busy bucket says nothing.
			//
			// Stats-only (`stats`): without it the sample is dropped unprobed.
			if let Observed::Probe { quiet: _quiet, .. } = observed {
				stat! {
					use std::sync::atomic::Ordering::Relaxed;

					let stats = self.status.migstats();
					stats.lagging_probe_samples.fetch_add(1, Relaxed);

					let key = observed.key();

					if _quiet
						&& corrective(&migrations, observed, stack.placement_of(key)).is_some()
						&& self.objects.get_ref(&key).is_some_and(|object| object.snapshot().tier() == Tier::Slow)
					{
						stats.lagging_probe.fetch_add(1, Relaxed);
					}
				}

				continue;
			}

			let placement = stack.placement_of(observed.key());

			if let Some((key, tier, reason)) = corrective(&migrations, observed, placement) {
				reason.count(self.status.migstats(), tier);
				migrations.push((key, tier, MigrationOrigin::Reconcile));
			}
		}

		// The promotion gate's retry (see `PromotionRetry`): after the
		// correctives, so a key they already name is not queued twice.
		let gate = self.status.gate();

		if gate.promotion_gate() == crate::gate::PromotionGate::On {
			self.promo_retry.run(gate, &**stack, &mut migrations);
		}

		(stack.inline_demotion_accounting(), migrations)
	}

	/// DIAGNOSTIC -- `WorkerEvent::Audit`, i.e. `PaperCache::placement_audit`:
	/// every live value's bytes against where the stack places its key.
	///
	/// Lands everything already decided first: the stack's pending drain goes
	/// out, reconcile included, and the consumers are flushed. A value that is
	/// merely waiting on a queued migration is therefore not reported, and
	/// what is reported is misplacement nothing in flight will fix. Then one
	/// walk of the object map with one `placement_of` per value
	/// (`for_each_value`: under each shard's read lock, except the merged
	/// store, which buffers a shard and classifies after releasing it --
	/// `placement_of` there takes that lock). The worker handles nothing else
	/// meanwhile: no event, no eviction, and the flush waits out the
	/// consumers' whole backlog. It runs where the `Audit` event falls in its
	/// batch, BEFORE the eviction pass that ends the batch, so a cache over
	/// its size is walked with the values that pass will evict; and a
	/// client's `Set` still behind it in the channel is untracked -- exact
	/// only at client quiescence.
	#[cfg(feature = "hybrid_cache_common")]
	fn placement_audit(&mut self) -> crate::phys::PlacementAudit {
		self.apply_tier_migrations();

		if let Some(queue) = &self.migration_queue {
			queue.flush();
		}

		let mut audit = crate::phys::PlacementAudit::default();
		let stack = &*self.policy_stack;

		self.objects.for_each_value(|key, tier, charge| {
			audit.record(tier, stack.placement_of(key), charge as u64);
		});

		audit
	}

	/// Applies one pass's worth of drained migrations and records the ones
	/// that physically completed.
	///
	/// A migration is counted if and only if `Object::set_data` ran. The
	/// counters used to fire once per entry handed to `apply_physical`, which
	/// with the standing queue on (the default) meant they counted *enqueued
	/// intents*: the entry had not moved a byte yet, and had three remaining
	/// ways never to (see `migration_queue::apply_migration`). Measured
	/// overstatement on one benchmark run was 4.6x. So the queued path leaves
	/// the counting to the consumer that performs the swap, and the
	/// synchronous path counts the completions itself.
	///
	/// Split out of [`Self::apply_tier_migrations`] so this accounting can be
	/// unit-tested against hand-built batches, instead of having to coax a
	/// real policy stack into emitting each of the four outcomes.
	///
	/// Takes one drain UNSPLIT and splits it itself, with
	/// [`split_tier_migrations`]. It used to take the two halves already
	/// partitioned, which left the ordering hazard with every caller: a key
	/// promoted then demoted in one drain was applied demote-first -- the
	/// demote declined against a value that was still slow, the promote then
	/// copied it into DRAM -- and the stack went on counting it slow with
	/// nothing left to move it back. The split drops every entry that a later
	/// entry for the other tier supersedes, so no key is in both halves and
	/// the order between them cannot matter to any key; demotions still go
	/// first so DRAM is freed before it is claimed. Every caller, the tests
	/// included, goes through it, because there is no other way in.
	///
	/// Each entry keeps its origin (`MigrationOrigin`) through the split and
	/// the queue. A reconcile-origin entry -- a corrective -- is not counted
	/// in `demo`/`promo` but in `reconcile_queued_to_*`, and its completion
	/// not as a promotion or a demotion but in `reconcile_applied_*`. Every
	/// landing, inline or on a consumer, is counted in the key's `InFlight`
	/// bucket, for the new-key rule.
	#[cfg(feature = "hybrid_cache_common")]
	fn apply_migration_batches<E: MigrationEntry>(
		&self,
		migrations: Vec<E>,
		inline_demotion_accounting: bool,
	) {
		use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

		if !self.tier_migration {
			return;
		}

		// wf: fixed placement + worker eviction (`crate::worker_fixed`): nothing moves, whoever asks.
		if self.fixed {
			// rtp phase 2: stack-driven rows: the moves are the rows' (`crate::row_mover`).
			match &self.row_mover {
				Some(mover) => migrations.iter().for_each(|m| mover.submit(m.key(), m.tier())),
				None => self.fixed_stats.dropped(migrations.len() as u64),
			}

			return;
		}

		let (demotions, promotions, _coalesced) = split_tier_migrations(migrations);
		let stats = self.status.migstats();

		// Stats-only (`stats`): the drain's shape, and the periodic dump.
		stat! {
			if _coalesced > 0 {
				stats.coalesced_tot.fetch_add(_coalesced as u64, Relaxed);
			}

			stats.burst_max.fetch_max((demotions.len() + promotions.len()) as u64, Relaxed);

			// The stacks' decisions and the correctives, counted apart.
			let is_corrective = |entry: &&E| entry.origin() == MigrationOrigin::Reconcile;
			let corrective_demotions = demotions.iter().filter(is_corrective).count();
			let corrective_promotions = promotions.iter().filter(is_corrective).count();

			migstats::rec(&stats.demo, &stats.demo_tot, demotions.len() - corrective_demotions);
			migstats::rec(&stats.promo, &stats.promo_tot, promotions.len() - corrective_promotions);
			stats.reconcile_queued(corrective_promotions, corrective_demotions);
			stats.tick();
		}

		let objects = &self.objects;
		let status = &self.status;
		let migration_queue = self.migration_queue.as_ref();

		// The consumers cannot see the policy stack, so mirror the one bit of
		// it they need before handing them anything to count.
		if let Some(queue) = migration_queue {
			queue.set_demotion_accounting(inline_demotion_accounting);
		}

		// Correctives that landed inline, by destination (fast, slow): counted
		// apart from the stack's completions, which the two filters below count.
		let inline_correctives = [AtomicU64::new(0), AtomicU64::new(0)];

		// Build the destination buffer with NO object-map guard held -- see
		// the pre-unification history for the full latency reasoning;
		// `Object::data()` is an `Arc` refcount bump and keeps the source
		// bytes alive unlocked.
		let apply_physical = |entry: E| -> bool {
			if let Some(queue) = migration_queue {
				queue.push(entry);

				// Handed off, not applied: nothing has moved yet, and the
				// consumer that eventually moves it does the counting.
				return false;
			}

			let (key, tier, origin) = entry.tagged();

			if !migration_queue::apply_migration_with(objects, key, tier, stats, Some(status.gate())) {
				return false;
			}

			// Inline, nothing was pending, but the landing is the new-key
			// rule's business all the same (`Observed`).
			status.migration_in_flight().landed_inline(key);

			match origin {
				MigrationOrigin::Stack => true,

				MigrationOrigin::Reconcile => {
					inline_correctives[(tier == Tier::Slow) as usize].fetch_add(1, Relaxed);
					false
				},
			}
		};

		let completed_demotions = demotions.into_iter().filter(|&entry| apply_physical(entry)).count() as u64;

		let completed_promotions = promotions.into_iter().filter(|&entry| apply_physical(entry)).count() as u64;

		// At most one atomic per direction per pass (and none at all when the
		// count is zero, which with the queue on is every pass), where the old
		// code paid one per entry regardless of outcome.
		//
		// Stats-only (`stats`): the record calls are no-ops without it.
		if inline_demotion_accounting {
			status.record_hybrid_demotions(completed_demotions);
		}

		status.record_hybrid_promotions(completed_promotions);

		let [to_fast, to_slow] = inline_correctives.map(AtomicU64::into_inner);

		if (to_fast | to_slow) != 0 {
			status.record_reconcile_applied(to_fast, to_slow);
		}

		// Tests assert on tier residency and on the counters right after
		// triggering a migration; the standing consumer pool applies
		// asynchronously, so drain it before returning -- unless the test
		// parks a consumer and drives on (`test_flush`).
		#[cfg(test)]
		if let (Some(queue), true) = (migration_queue, self.test_flush && !crate::gate::test_hooks::flush_off()) {
			queue.flush();
		}
	}

	/// Publishes the stack's LFU admission latch into `status`, where
	/// `hybrid_policy::admission_tier` reads it to decide which tier a client
	/// builds a NEW key in -- right after every stack call that can move it
	/// (`handle_set`, `handle_get`, `handle_resize_fast_tier`, `handle_wipe`,
	/// and once a pass through `refresh_tier_gauges`), so it trails the stack
	/// by the event backlog alone, not by a pass. This worker is its only
	/// writer. A key a client built before the worker reached the `Set` that
	/// latched was built fast and is placed slow: the reconcile of its own
	/// `Set` queues the corrective, as for any stale build.
	///
	/// One load of the cell, and a store only when it differs -- compared
	/// with the cell itself, not a copy kept here, so a status cleared
	/// behind the worker's back is republished.
	#[cfg(feature = "hybrid_cache_common")]
	fn publish_admission_latch(&self) {
		let stack = &self.policy_stack;
		let latched = stack.admission_latched();

		if self.status.hybrid_admission_latched() != latched {
			self.status.set_hybrid_admission_latched(latched);
		}
	}

	/// Mirrors the stack's tier gauges (and the LFU admission latch) onto
	/// the shared status.
	///
	/// Refreshed unconditionally, not gated on "a migration just happened":
	/// gating let the gauges go permanently stale after insert bursts that
	/// ended without one further demotion. The four-segment gauges are read
	/// through trait methods that default to zero, so only the size-split
	/// design ever populates them; likewise `admission_latched` is `false`
	/// for every stack but the LFU-style one.
	#[cfg(feature = "hybrid_cache_common")]
	fn refresh_tier_gauges(&mut self) {
		self.publish_admission_latch();

		let stack = &self.policy_stack;

		// wf: fixed placement (`crate::worker_fixed`): the stack books every key fast (its budget unlimited), so its
		// tier gauges are published as 0, as the sampled mode's empty stack leaves them; its reservation as always.
		if self.fixed {
			self.status.set_hybrid_gauges(0, 0, 0, 0, stack.dram_reserved_bytes());
		} else {
			self.status.set_hybrid_gauges(
				stack.fast_bytes_used(),
				stack.slow_bytes_used(),
				stack.fast_object_count() as u64,
				stack.slow_object_count() as u64,
				stack.dram_reserved_bytes(),
			);
		}

		self.status.set_hybrid_sized_gauges(
			stack.small_fast_bytes_used(),
			stack.large_fast_bytes_used(),
			stack.small_slow_bytes_used(),
			stack.large_slow_bytes_used(),
			stack.small_fast_object_count() as u64,
			stack.large_fast_object_count() as u64,
			stack.small_slow_object_count() as u64,
			stack.large_slow_object_count() as u64,
		);
	}

	/// The physical fast tier, once per pass, on a TIERED cache's worker (a
	/// flat cache has no fast tier to measure): samples P into its peak, adds
	/// this interval's `max(0, P + L * omega - F) * dt` to the over-budget
	/// integral and publishes it, and -- with `PAPER_MEMTS` set -- prints a
	/// MEMTS line at most every 250 ms. Reporting only: nothing here feeds a
	/// decision (the gate that will is S5).
	///
	/// Per pass that is 17 loads for P (one `Acquire`, 16 relaxed), one
	/// `fetch_max`, a few status loads and a multiply; the MEMTS line (a
	/// `/proc/self/status` read and one `eprintln!`) only when enabled and
	/// due.
	#[cfg(feature = "hybrid_cache_common")]
	fn instrument_pass(&mut self, now: Instant) {
		if !self.tier_migration {
			return;
		}

		let phys = crate::phys::observe();

		// The stack-versus-physical fast-tier divergence, for the MIGSTATS
		// corrections line: one stack call and a few worker-owned stores.
		stat!(self.status.migstats().sample_fast_div(phys - self.policy_stack.fast_bytes_used() as i64););

		// S5: the integrand is `P + M_model - F`, M_model being the metadata
		// figure eff takes off F (the measured M, or the per-object model's) --
		// passed as one "object" of `M_model` bytes.
		let over_budget_byte_seconds = self.phys_pass.pass(
			now,
			phys,
			1,
			self.status.gate().m_model(),
			self.status.whole_fast_tier_capacity(),
		);

		self.status.set_hybrid_over_budget_byte_seconds(over_budget_byte_seconds);

		if !self.phys_pass.memts_due(now) {
			return;
		}

		let stats = self.status.hybrid_stats();
		let (pending_demote, pending_promote) = self.status.migstats().pending();
		let gate = self.status.gate();
		let bands = gate.bands();

		let sample = crate::phys::MemtsSample {
			t_ms: migstats::t_ms(),
			wall_ms: crate::phys::wall_ms(),
			phys,
			eff: self.status.effective_fast_capacity(),
			fast_used: stats.fast_bytes_used,
			fast_metadata_bytes: stats.fast_metadata_bytes,
			over_budget_byte_seconds,
			pending_net: pending_demote as i64 - pending_promote as i64,
			backlog: self.listener.len(),
			live_tiered_caches: crate::phys::live_tiered_caches(),
			vmrss_kb: crate::phys::vmrss_kb(),
			live_flat_fast_caches: crate::phys::live_flat_fast_caches(),
			meta: self.status.dram_metadata_bytes(),
			s: bands.s,
			n: bands.n,
			b: bands.b,
			waiters: gate.bytes_lane.len() as u64,
			reserved: gate.reserved(),
		};

		eprintln!("{}", crate::phys::format_memts(&sample));
	}

	/// S5a: publishes M, the bytes the cache's own DRAM metadata structures
	/// hold (`crate::meta`), into the status, on a TIERED cache's worker (a
	/// flat cache has no fast tier to budget):
	///
	///   * the map: `crate::meta::map_bytes` -- the merged store's own count,
	///     or the DashMap shards re-read where
	///     the writes counted since their last read (`Set`, `Del` and `Expire`
	///     events, the worker's own evictions) could have made them
	///     reallocate, every one when `all`;
	///   * the stack: its `structure_bytes`, and the box it lives in;
	///   * the headers: live objects times one header's usable size;
	///   * the keys: the heap bytes behind the live objects' keys, as the
	///     status counts them (`AtomicStatus::key_heap_bytes`).
	///
	/// Called at construction and after a wipe with `all`, at the end of every
	/// pass, and after any event that changed the stack's structures. The live
	/// count is the status', which a client's insert moves at once; the map's
	/// part trails it by up to a pass, as a DashMap shard's growth is seen at
	/// the end of the pass that handled the `Set` that grew it.
	///
	/// And every `METADATA_FULL_REFRESH` the whole map is re-read whatever the
	/// counts say, for the writes the worker cannot count: a `del` of an
	/// absent key, whose `entry` lookup reserves in its shard and sends no
	/// event (`crate::meta::ShardState`), and the eviction fallback that
	/// erases an arbitrary map entry when the stack names no victim.
	#[cfg(feature = "hybrid_cache_common")]
	fn publish_metadata(&mut self, all: bool) {
		if !self.tier_migration {
			return;
		}

		let now = Instant::now();
		let all = all || now.saturating_duration_since(self.metadata.full_refresh) >= METADATA_FULL_REFRESH;

		if all {
			self.metadata.full_refresh = now;
		}

		let map = crate::meta::map_bytes(&self.objects, &mut self.metadata.map, all);
		let structures = self.stack_structures();

		// The box the stack lives in: DRAM, whatever node its structures are on.
		let boxed = crate::meta::box_bytes_of_val(&*self.policy_stack);
		let headers = self.status.live_num_objects().saturating_mul(self.metadata.header_bytes);

		self.metadata.structures = structures;

		self.status.set_dram_metadata(crate::meta::DramMetadata {
			map: map.dram,
			stack: structures.dram + boxed,
			headers,
			keys: self.status.key_heap_bytes(),
			slow: map.slow + structures.slow,
		});
	}

	/// S5: the gate's publication, once per pass (and at construction, after a
	/// wipe and around a `MakeRoom`), on a TIERED cache's worker:
	///
	///   1. `M_model`: the measured M (`AtomicStatus::dram_metadata_bytes`,
	///      just published) or, per-object, the stack's own reservation
	///      (`dram_reserved_bytes`: `len x omega`, plus a ghost's DRAM);
	///   2. under the measured model the stack is given the same M
	///      (`set_dram_metadata`), so its settles reserve what eff takes off;
	///   3. eff = `F - M_model` (the size-split design's two class figures
	///      beside it, split as its stack splits them), `L_hw`, and the key
	///      ceiling (`gate::key_ceiling`), published with the `META_NEAR` flag
	///      (`Gate::publish`);
	///   4. the model's sanity check: M against `L * omega`;
	///   5. `resettle`: every settle of the stack against the budget just
	///      published, and what it queues applied at once -- so after every
	///      pass each design rests at or under its drain target, whatever its
	///      new-key path does (the LFU latch, the slow admission queues).
	///
	/// B2, the byte gate: its state (`byte_gate_state`) and, while it is
	/// enabled, its levels (`gate::bands`) go out with eff; after the resettle
	/// the gate's pass (`Gate::worker_pass`): the fold hook installed or
	/// cleared, waiters released when the gate turns off, a stall ended once
	/// anything was freed, the head notified. The watchdog's whole-pass count
	/// is `Gate::end_pass`, which the run loop calls after this; a MakeRoom's,
	/// a wipe's or the constructor's publication is not a pass.
	#[cfg(feature = "hybrid_cache_common")]
	fn publish_gate(&mut self) {
		use crate::gate::{self, GateState, MetadataModel};

		if !self.tier_migration {
			return;
		}

		#[cfg(test)]
		if self.status.gate().test_panic_on_pass.load(std::sync::atomic::Ordering::Relaxed) {
			panic!("test: the policy worker dies at a gate pass");
		}

		// The live counts are read after the epoch, so a registration after
		// this reading moves the epoch past what the gate records.
		let epoch = crate::phys::gate_epoch();
		let state = self.byte_gate_state();

		let gate = self.status.gate();
		let config = gate.config();
		let model = gate.model();
		let floor = config.metadata_floor;
		let status = &self.status;
		let pass = &mut self.gate_pass;

		// rtp phase 2: stack-driven rows keep the stack's reservation at 0 (`fixed_fast_budget`).
		let row_stack = self.row_mover.is_some();
		let stack = &mut self.policy_stack;

		let fast_before = (stack.fast_bytes_used(), stack.fast_object_count());
		let l_pub = status.live_num_objects();

		if pass.model != Some(model) {
			if model == MetadataModel::PerObject && !row_stack && pass.pushed.take().is_some() {
				stack.set_dram_metadata(None);
			}

			pass.model = Some(model);
			pass.l_hw = l_pub;
		}

		let m_model = match model {
			MetadataModel::Measured => status.dram_metadata_bytes(),
			MetadataModel::PerObject => stack.dram_reserved_bytes(),
		};

		// Test builds: M held where a gate test put it (a table step).
		#[cfg(test)]
		let m_model = gate::test_hooks::m_override().unwrap_or(m_model) + gate::test_hooks::m_offset();

		if model == MetadataModel::Measured && !row_stack && pass.pushed != Some(m_model) {
			stack.set_dram_metadata(Some(m_model));
			pass.pushed = Some(m_model);
		}

		let whole = status.whole_fast_tier_capacity();
		let eff = whole.saturating_sub(m_model);

		// pux: an explicit cap on eff, when set (`PAPER_EFF_CAP_BYTES`, `worker_fixed::eff_cap`).
		#[cfg(feature = "hybrid_cache_common")]
		let eff = match crate::worker_fixed::eff_cap() {
			Some(cap) => eff.min(cap),
			None => eff,
		};

		let (eff_small, eff_large) = match status.policy() {
			PaperPolicy::LruSizedCompactHybrid => {
				let small = status.fast_tier_capacity();
				let large = status.hybrid_large_fast_capacity();
				let (small_share, large_share) = gate::size_split_shares(m_model, small, large);

				(small.saturating_sub(small_share), large.saturating_sub(large_share))
			},

			_ => (eff, eff),
		};

		let c_meta = whole.saturating_sub(floor);

		if c_meta < pass.c_meta {
			pass.l_hw = l_pub;
		}

		pass.c_meta = c_meta;
		pass.l_hw = pass.l_hw.max(l_pub);

		let omega = status.hybrid_shared_overhead();
		let k_max = gate::key_ceiling(model, omega, c_meta, m_model, stack.len() as u64, l_pub, pass.l_hw);

		// S9: the near band is widened by the setters a server has registered
		// (`PaperCache::register_setter`) -- none, no change.
		let bands = (state == GateState::Enabled).then(|| gate.bands_for(eff, &config));

		gate.publish(
			gate::Published { model, m_model, eff, eff_small, eff_large, k_max, bands },
			|| status.live_num_objects(),
			crate::phys::fast_bytes_approx,
		);

		// The model's sanity check: the measured M against `L * omega`,
		// counted when it leaves 2x either way at a population where the
		// per-object figure means something.
		let per_object = l_pub.saturating_mul(omega);
		let measured = status.dram_metadata_bytes();
		let diverged = l_pub > 10_000
			&& omega > 0
			&& (measured > per_object.saturating_mul(2) || measured.saturating_mul(2) < per_object);

		if diverged && !pass.diverged {
			gate.count_divergence();
		}

		pass.diverged = diverged;

		stack.resettle();

		let fast_after = (stack.fast_bytes_used(), stack.fast_object_count());

		self.apply_tier_migrations();

		if fast_after != fast_before {
			self.refresh_tier_gauges();
		}

		// B2: after the resettle queued its demotions.
		self.status.gate().worker_pass(state, epoch);
	}

	/// The byte gate's state for this cache now (S5 B2, design 3.9.8): `Off`
	/// by its configuration; `Bands` when the settle target could not be below
	/// the near level; `Ungated` for the designs whose settles do not bound
	/// their DRAM -- the faithful S3-FIFO fast-admission pair, whose small
	/// queue is not clamped to the tier (Q7); `NotSole` while the cache
	/// is not P's only user; `Enabled` otherwise.
	#[cfg(feature = "hybrid_cache_common")]
	fn byte_gate_state(&self) -> crate::gate::GateState {
		use crate::gate::{GateMode, GateState};

		let config = self.status.gate().config();

		if config.mode == GateMode::Off {
			return GateState::Off;
		}

		if !config.bands_hold() {
			return GateState::Bands;
		}

		if matches!(
			self.status.policy(),
			PaperPolicy::S3FifoFaithfulFastAdmissionCompactHybrid(..)
				| PaperPolicy::S3FifoFaithfulFastAdmissionReprieveCompactHybrid(..)
		) {
			return GateState::Ungated;
		}

		match crate::phys::sole_fast_user() {
			true => GateState::Enabled,
			false => GateState::NotSole,
		}
	}

	/// S5, `MetadataOverflow::EvictToFit`: the metadata lane's head asked for
	/// room. With the figures republished first (the events ahead of the
	/// request are handled), evicts the policy's own victims -- the stack's
	/// `evict_one` and `erase`, the eviction pass's victim step, so both
	/// stores take the same victims -- until the object count is under the
	/// key ceiling for every new key waiting, at most `MAKE_ROOM_BATCH` at a
	/// time; applies what the evictions queued, republishes, and answers
	/// through the gate. No victim at all (an empty stack): it answers 0, and
	/// the waiting set fails with `MetadataOverflow` at once.
	///
	/// Why this is "the inserting set pays for it": the set that needs room
	/// does not return until its victims are gone -- the eviction is inside its
	/// latency, as Redis's `performEvictions` runs inside the command that
	/// needs memory. Only the thread differs: this one, which owns the stack
	/// and is the one place a victim is chosen the same way in both stores.
	#[cfg(feature = "hybrid_cache_common")]
	fn handle_make_room(&mut self, request: u64) {
		#[cfg(test)]
		if self.status.gate().test_panic_on_make_room.load(std::sync::atomic::Ordering::Relaxed) {
			panic!("test: the policy worker dies at a MakeRoom");
		}

		self.publish_metadata(false);
		self.publish_gate();

		let waiting = self.status.gate().meta_lane.len().max(1) as u64;
		let deficit = self.status
			.live_num_objects()
			.saturating_add(waiting)
			.saturating_sub(self.status.gate().k_max())
			.min(crate::gate::MAKE_ROOM_BATCH);

		let mut evicted = 0;
		let mut tries = self.policy_stack.len() as u64 + deficit;

		while evicted < deficit && tries > 0 {
			tries -= 1;

			match self.evict_victim(false) {
				Ok(Victim::Evicted(_)) => evicted += 1,
				Ok(Victim::Missed) => {},
				Ok(Victim::Exhausted) | Err(_) => break,
			}
		}

		self.apply_tier_migrations();
		self.publish_metadata(false);
		self.publish_gate();
		self.refresh_tier_gauges();

		self.status.gate().answer_make_room(request, evicted);
	}

	/// The stack's own structures by node (`PolicyStack::structure_bytes`;
	/// every tiered design meters itself).
	#[cfg(feature = "hybrid_cache_common")]
	fn stack_structures(&self) -> crate::meta::NodeBytes {
		self.policy_stack.structure_bytes().unwrap_or_default()
	}

	/// S5a: republishes M when the event just handled changed the stack's
	/// structures -- a slab chunk, an index doubling, a free list's buffer, a
	/// bucket map's node. A virtual call and a handful of loads when it did
	/// not.
	#[cfg(feature = "hybrid_cache_common")]
	fn publish_metadata_if_the_stack_changed(&mut self) {
		if self.tier_migration && self.stack_structures() != self.metadata.structures {
			self.publish_metadata(false);
		}
	}

	/// One victim of the stack's own order, removed from the map: `evict_one`
	/// and `erase` -- the eviction pass's victim step, and `MakeRoom`'s (S5),
	/// so both take victims the same way in both stores. `fallback`: when the
	/// stack names no victim, let `erase` evict an arbitrary map entry (a
	/// DashMap stack behind its map -- the eviction pass's last resort);
	/// `MakeRoom` does not.
	fn evict_victim(&mut self, fallback: bool) -> Result<Victim, CacheError> {
		let maybe_key = self.policy_stack
			.evict_one()
			.map(|key| EraseKey::Hashed(key));

		// S5a: `erase` looks the victim up with `entry`, which reserves a
		// slot in its DashMap shard first (`crate::meta::ShardState`).
		#[cfg(feature = "hybrid_cache_common")]
		if self.tier_migration {
			if let Some(EraseKey::Hashed(victim)) = &maybe_key {
				crate::meta::map_write(&self.objects, &mut self.metadata.map, *victim);
			}
		}

		if maybe_key.is_none() && !fallback {
			return Ok(Victim::Exhausted);
		}

		// A split design can legitimately have an empty stack over a
		// non-empty map -- that divergence is what `erase`'s `None`
		// fallback exists to clean up, by evicting an arbitrary map entry.
		// The merged store has no such fallback: `None` means nothing
		// LINKED is left, while `used_size` still counts what clients have
		// published and this worker has not linked yet -- values whose
		// `Set` arrives after this pass, which never evicts an unlinked
		// value (`take_evict`). The pass stops, silently; the next links
		// them and evicts. Without this the loop `continue`s on unchanged
		// state forever. A store with NOTHING in it -- no unlinked value
		// either -- and `used_size` still over the size is an accounting
		// bug, not a backlog: the pass stops and says so, as it did before
		// unlinked values existed.
		#[cfg(feature = "merged_object_store")]
		if maybe_key.is_none() {
			if self.objects.len() == 0 {
				log::error!("Nothing left to evict with used_size still over max");

				#[cfg(test)]
				{
					self.nothing_left_to_evict += 1;
				}
			}

			return Ok(Victim::Exhausted);
		}

		let erase_result = erase_sized(
			&self.objects,
			&self.status,
			&self.overhead_manager,
			maybe_key,
		);

		let Ok((_key, _evicted_obj, base_size)) = erase_result else {
			// wf: a victim the map no longer held (`crate::worker_fixed`'s count).
			#[cfg(feature = "hybrid_cache_common")]
			if self.fixed {
				self.fixed_stats.missed();
			}

			return Ok(Victim::Missed);
		};

		// wf: the victim's tier (`crate::worker_fixed`'s count), from its DRAM header.
		#[cfg(feature = "hybrid_cache_common")]
		if self.fixed {
			self.fixed_stats.evicted(_evicted_obj.value().tier());
		}

		#[cfg(test)]
		if let Some(evicted) = &mut self.evicted {
			evicted.push(_key);
		}

		#[cfg(feature = "hybrid_cache_common")]
		if self.status.policy().is_hybrid() {
			self.status.record_hybrid_eviction();
		}

		Ok(Victim::Evicted(base_size))
	}

	/// wf: whether this worker runs fixed placement + worker eviction (`crate::worker_fixed`); never without tiers.
	fn fixed_mode(&self) -> bool {
		#[cfg(feature = "hybrid_cache_common")]
		return self.fixed;

		#[cfg(not(feature = "hybrid_cache_common"))]
		return false;
	}

	fn apply_evictions(&mut self) -> Result<(), CacheError> {
		// The cache's one policy, for `used_size`'s per-object overhead.
		let policy = self.status.policy();
		let max_cache_size = self.status.max_size();

		// `trigger_size` arms a capacity pass; `drain_target` is how far that
		// pass then goes. Both are 98% of `max_cache_size` by default (E1):
		// one threshold, so a full cache evicts one object at a time as sets
		// arrive and rests just under its budget. Read on every call, so a
		// `resize` moves them with the cap.
		let (trigger_size, drain_target) = self.eviction_watermarks.bytes(max_cache_size);

		let mut _evicted_this_call: usize = 0;

		// Hysteresis latch. Without it the pass would re-check its own trigger
		// every iteration and stop the moment usage fell a byte back under the
		// high mark -- which is not a batch at all, it is the old
		// evict-exactly-one behaviour wearing a threshold, and it would
		// oscillate across the high mark once per set. (With the default
		// single threshold the two levels are equal and the latch changes
		// nothing; it matters only for a configured low mark.)
		//
		// Armed by the capacity condition alone, never by
		// `needs_capacity_eviction`: a stack draining its own internal
		// sub-budget (`TwoQCompactHybridStack`'s `k_in`-derived fifo budget)
		// must not drag the whole cache down to the low mark as a side
		// effect.
		let mut draining = false;

		// SCRATCH (bp-promoload, lx): `PAPER_EVICT_CALL_MAX` (`crate::total_gate`): at most this many victims per
		// call, missed ones included; 0 is no cap.
		let cap = crate::total_gate::evict_call_max();

		// nf: no random fallback with `PAPER_EVICT_NO_FALLBACK=1`; wf: nor ever in fixed placement + worker eviction
		// (`crate::worker_fixed`), whose victims are the stack's order alone.
		let no_fallback = crate::total_gate::no_fallback() || self.fixed_mode();
		let (mut iters, mut capped) = (0usize, false);

		// The capacity pass's own statistics (S8): what it evicted while armed.
		#[cfg(feature = "hybrid_cache_common")]
		let (mut capacity_objects, mut capacity_bytes) = (0u64, 0u64);

		loop {
			let used_size = self.status.used_size(&policy);

			// lx: the peak in TOTALGATE_STATS.
			if iters == 0 {
				crate::total_gate::note_used(used_size as u64, max_cache_size as u64);
			}

			let over_max_size = match draining {
				false => used_size > trigger_size,
				true => used_size > drain_target,
			};

			draining |= over_max_size;

			// `len() > 0` guards against ever looping forever on a stack
			// whose `needs_capacity_eviction` stays true despite having
			// nothing left to evict (which would indicate an accounting
			// bug in the stack, not a real pending eviction).
			let needs_capacity_eviction = self.policy_stack.len() > 0 && self.policy_stack.needs_capacity_eviction();

			if !over_max_size && !needs_capacity_eviction {
				let stats = self.status.migstats();

				migstats::rec(&stats.evict, &stats.evict_tot, _evicted_this_call);
				stats.etick();
				break;
			}

			// The cap: stop here, counted as a call like any other; the pass is then backlogged (no sleep).
			if cap > 0 && iters >= cap {
				let stats = self.status.migstats();

				migstats::rec(&stats.evict, &stats.evict_tot, _evicted_this_call);
				stats.etick();
				capped = true;
				break;
			}

			iters += 1;

			// nf: `PAPER_EVICT_NO_FALLBACK=1` (`crate::total_gate`) -- no random erase when the stack names no victim.
			match self.evict_victim(!no_fallback)? {
				Victim::Evicted(_base_size) => {
					#[cfg(feature = "hybrid_cache_common")]
					if draining {
						capacity_objects += 1;
						capacity_bytes += _base_size as u64 + get_policy_overhead(&policy) as u64;
					}
				},

				Victim::Missed => continue,
				Victim::Exhausted => {
					if no_fallback {
						crate::total_gate::note_exhausted();
					}

					break;
				},
			}

			_evicted_this_call += 1;
		}

		crate::total_gate::note_call(capped);

		// An armed pass, and what it took (S8): `draining` is set by the
		// capacity condition alone, never by a stack's own budget.
		#[cfg(feature = "hybrid_cache_common")]
		if draining {
			self.status.record_capacity_pass(capacity_objects, capacity_bytes);
		}

		Ok(())
	}

	/// Parks this thread between polls.
	///
	/// The wait is unconditional, including when the poll just processed a
	/// full batch and more work is already queued. That looks like it should
	/// be wrong -- the backlog visibly grows -- but it is load-bearing, and
	/// measured: this thread shares its cores with the request path, and
	/// `try_iter()` drains everything that accumulated during the sleep, so
	/// sleeping costs staleness (bounded by the polling interval) but not
	/// throughput. Skipping the sleep while work remains turns this loop into
	/// a spin that competes with the clients it exists to serve. On an 8-core
	/// box with 8 client threads and a 20k x 4 KiB working set, that cost
	/// 4.20M -> 3.17M gets/sec; `thread::yield_now()` in place of the sleep
	/// measured the same as the spin (3.15M), because with every client
	/// thread runnable a yield returns almost immediately.
	///
	/// A PARK, not a sleep: `thread::park_timeout` with nobody unparking
	/// returns at the same timeout `thread::sleep` did, so the measured
	/// behaviour above is unchanged, but the thread can now be woken early by
	/// `AtomicStatus::kick_policy_worker`. Nothing in production kicks yet.
	/// The two ways a park can return early both cost one extra pass and
	/// nothing else: a spurious wakeup, and a stale unpark token -- a kick
	/// that landed while this thread was mid-pass is kept by the thread and
	/// consumed by the next park, which returns at once. Neither can lose
	/// work: the pass it causes drains whatever is queued, exactly as a timed
	/// wakeup would.
	///
	/// How long it waits is `polling_delay`'s decision, which counts the sets
	/// THIS pass handled. It used to consult only the sets before it, so the
	/// first pass to see a burst after SET_RECENCY_DURATION of quiet chose the
	/// long poll again, and whatever the burst sent after that pass -- its
	/// later sets, their demotions, their settles -- waited up to another
	/// second. The wait BEFORE that first pass is not this function's to
	/// shorten: a worker parked on the long poll when a burst begins sleeps
	/// it out unless it is kicked (see `AtomicStatus::kick_policy_worker`).
	///
	/// The long poll is IDLE (S5): before it this thread sets the gate's idle
	/// bit, fences, and parks only if its channel is still empty -- the
	/// worker's half of the Dekker pair with `PaperCache::kick_idle_worker`,
	/// whose set wrote the channel, fenced, and reads the bit. So a set either
	/// finds the bit and wakes this thread, or this thread finds the set and
	/// does not park: the first set after an idle spell is taken at once, in
	/// both stores. Nor does it park long while a set waits in either of the
	/// gate's lanes: it polls SHORT then (S5 B2).
	fn delay_event_loop(&mut self, now: Instant, has_current_set: bool, backlogged: bool) {
		// A pass that hit `worker_load::pass_events`: the next one's events
		// are waiting.
		if backlogged {
			if has_current_set {
				self.last_set_time = Some(now);
			}

			return;
		}

		let delay = polling_delay(now, self.last_set_time, has_current_set);

		// S5 B2: SHORT while a set waits in either lane -- every pass resettles
		// and notifies the head (design 3.9.10(3)).
		#[cfg(feature = "hybrid_cache_common")]
		let delay = match self.status.gate().waiting() || self.promo_retry.hot {
			true => SHORT_POLLING_DURATION,
			false => delay,
		};

		if has_current_set {
			self.last_set_time = Some(now);
		}

		#[cfg(feature = "hybrid_cache_common")]
		if delay == LONG_POLLING_DURATION {
			use std::sync::atomic::{fence, Ordering};

			let gate = self.status.gate();

			gate.worker_idle.store(true, Ordering::Relaxed);

			#[cfg(test)]
			gate.test_idle_spells.fetch_add(1, Ordering::Relaxed);

			fence(Ordering::SeqCst);

			if self.listener.is_empty() && !gate.waiting() {
				#[cfg(all(feature = "gate_ts", feature = "hybrid_cache_common"))]
				let parked_at = std::time::Instant::now();
				thread::park_timeout(delay);
				#[cfg(all(feature = "gate_ts", feature = "hybrid_cache_common"))]
				crate::status::note_worker_park(parked_at.elapsed());
			}

			gate.worker_idle.store(false, Ordering::Relaxed);

			return;
		}

		#[cfg(all(feature = "gate_ts", feature = "hybrid_cache_common"))]
		let parked_at = std::time::Instant::now();
		thread::park_timeout(delay);
		#[cfg(all(feature = "gate_ts", feature = "hybrid_cache_common"))]
		crate::status::note_worker_park(parked_at.elapsed());
	}
}

/// How long the policy worker waits before its next pass.
///
/// SHORT while sets are arriving -- this pass handled one, or the last one
/// was within SET_RECENCY_DURATION -- and LONG only once they have stopped.
/// `has_current_set` is the half that was missing: the recency test alone
/// reads `last_set_time` from BEFORE this pass, so the pass that first saw a
/// burst after 5 s of quiet (or the cache's very first sets) parked on the
/// 1 s poll again, and the rest of the burst waited another second. It
/// cannot shorten the wait before that pass, which a worker already parked on
/// the long poll sleeps out -- see `AtomicStatus::kick_policy_worker`.
///
/// Pure, and taking the clock as an argument, so the decision can be tested
/// without a running worker or a real 5 s wait.
fn polling_delay(now: Instant, last_set_time: Option<Instant>, has_current_set: bool) -> Duration {
	let has_recent_set = last_set_time
		.is_some_and(|last_set_time| now - last_set_time <= SET_RECENCY_DURATION);

	match has_recent_set || has_current_set {
		true => SHORT_POLLING_DURATION,
		false => LONG_POLLING_DURATION,
	}
}

/// Splits one drain into the demotions and the promotions
/// `apply_migration_batches` applies -- every demotion, then every
/// promotion -- dropping each entry whose key has a LATER entry for the OTHER
/// tier in the same drain. Returns `(demotions, promotions, dropped)`.
///
/// Each half keeps drain order. The contract, pinned exhaustively by
/// `migration_split_tests` over every drain of up to five entries on two
/// keys:
///
///   * no key is in both halves: every entry kept for a key is in the tier
///     of that key's last entry;
///   * so applying the demotions and then the promotions leaves every key in
///     the tier of its LAST entry in drain order -- where applying the whole
///     drain in order leaves it -- in at most one copy per key;
///   * `dropped` counts only the entries a later entry for the other tier
///     superseded. Same-tier duplicates are kept: the partition cannot
///     reorder them against each other, and the second one declines.
///
/// # Why the partition needs it
///
/// `apply_migration` carries no identity: it acts on whatever object holds
/// the key when it runs, and declines when that object is already in the
/// requested tier. So a key's entries applied in order leave its value in
/// the last entry's tier -- and applied demotions-first they need not.
/// `[(k, Fast), (k, Slow)]` on a slow value -- promoted, then demoted again,
/// net intent Slow -- went out Slow-then-Fast: the demote declined against a
/// value still in CXL, the promote copied it into DRAM, and the stack counted
/// it slow from then on with nothing left to move it. The mirror,
/// `[(k, Slow), (k, Fast)]` on a fast value, ended in the right tier but
/// through a round trip to CXL and back. Only a key with entries in both
/// halves can be reordered by the partition, and of such a key's entries
/// this keeps only those after its last entry for the other tier.
///
/// The overwrite case is the same rule. A stack queues `(k, Slow)` for an OLD
/// object; a `set` replaces it with a new one built in DRAM; the stack's
/// re-promotion queues `(k, Fast)` so that the stale demotion, landing on the
/// new object, is undone (`TieredStack::to_front`, the merged
/// store's `touch_slot`). When both are in one drain the Slow is dropped and
/// the Fast declines against the DRAM-built value -- exactly the intended end
/// state, with neither copy. When they are in different drains the migration
/// queue's per-key FIFO still applies them in order, as before.
///
/// # What it does to the accounting
///
/// Completions are counted where `Object::set_data` runs, so dropping an
/// entry that would have declined changes no counter, and dropping a pair
/// that would have been undone removes its promotion and its demotion
/// together -- copies that ended where they started. The exception is the
/// LFU-style design (`inline_demotion_accounting() == false`): it never
/// counts a completed slow move, and its demotions are tallied by
/// `drain_demotions` when its settle DECIDES them, so a demotion dropped
/// here because a later promotion in the same drain supersedes it stays
/// counted although nothing moved. Dropped entries are counted in
/// `migstats::Stats::coalesced_tot`; `demo`/`promo`, `burst_max` and the
/// `pending_*` gauges see only what is kept.
///
/// # Cost
///
/// A one-sided drain -- all demotions or all promotions, which includes
/// every drain of 0 or 1 entries, the common case (`migration_queue`'s doc
/// measured 99.4% of demotion volume arriving one object at a time) -- has
/// nothing the partition could reorder. It costs one read of each entry's
/// tier and is returned whole as the non-empty half: nothing is allocated,
/// hashed or copied, less than the plain partition this replaced. A mixed
/// drain pays for the two halves, ONE map sized to the SMALLER half (16
/// bytes a bucket: the key and two `u32` positions), an insert and a lookup
/// per entry of the smaller half, and one lookup per entry of the larger
/// half. `HashedKey` is already a hash, so the map's hasher is the crate's
/// pass-through `NoHasher`. Mixed bursts can still be large: the faithful
/// S3-FIFO's main-queue sweep pushes a promotion per requeued slow key and
/// its settle a demotion for each, so its bursts size the map to up to half
/// the drain.
///
/// # Tags
///
/// Generic over the entry, so a tagged entry (`TaggedMigration`) keeps its
/// origin: entries are kept or dropped whole, never rebuilt. So of a stack
/// entry and a corrective for one key in one drain, the one kept is the LAST
/// -- the reconcile appends its correctives at the end of the drain, and
/// appends one only toward the other tier than the key's last entry (or with
/// none for the key) -- and it keeps its own tag.
#[cfg(feature = "hybrid_cache_common")]
fn split_tier_migrations<E: MigrationEntry>(migrations: Vec<E>) -> (Vec<E>, Vec<E>, usize) {
	let slow = migrations.iter().filter(|entry| entry.tier() == Tier::Slow).count();
	let fast = migrations.len() - slow;

	// One-sided: nothing to reorder, so nothing to drop.
	if fast == 0 {
		return (migrations, Vec::new(), 0);
	}

	if slow == 0 {
		return (Vec::new(), migrations, 0);
	}

	// Positions are `u32` to keep a bucket at 16 bytes. The largest drains
	// recorded are millions of entries (HYBRID_CACHES.md); four billion would
	// be a 64 GiB `Vec`.
	assert!(
		u32::try_from(migrations.len()).is_ok(),
		"a drain of {} entries overflows a u32 position",
		migrations.len(),
	);

	let smaller = if slow <= fast { Tier::Slow } else { Tier::Fast };

	// Per key of the smaller half: its last position there, and the end of
	// its entries in the larger half -- one past the last of them, 0 while it
	// has none there.
	let mut last: std::collections::HashMap<HashedKey, (u32, u32), crate::NoHasher> =
		std::collections::HashMap::with_capacity_and_hasher(slow.min(fast), Default::default());

	for (i, entry) in migrations.iter().enumerate() {
		if entry.tier() == smaller {
			last.entry(entry.key()).or_insert((0, 0)).0 = i as u32;
		}
	}

	let mut demotions = Vec::with_capacity(slow);
	let mut promotions = Vec::with_capacity(fast);

	let (smaller_half, larger_half) = match smaller {
		Tier::Slow => (&mut demotions, &mut promotions),
		Tier::Fast => (&mut promotions, &mut demotions),
	};

	// The larger half, one lookup per entry, which records where the key's
	// entries here end AND decides this one: dropped if the key has a later
	// entry in the smaller half.
	for (i, entry) in migrations.iter().enumerate() {
		if entry.tier() == smaller {
			continue;
		}

		let i = i as u32;

		let superseded = match last.get_mut(&entry.key()) {
			Some((smaller_last, larger_end)) => {
				*larger_end = i + 1;
				*smaller_last > i
			},
			None => false,
		};

		if !superseded {
			larger_half.push(*entry);
		}
	}

	// The smaller half, now that every key's end in the larger half is known:
	// kept if all of the key's entries there come before this one.
	for (i, entry) in migrations.iter().enumerate() {
		if entry.tier() != smaller {
			continue;
		}

		if last[&entry.key()].1 <= i as u32 {
			smaller_half.push(*entry);
		}
	}

	let dropped = migrations.len() - demotions.len() - promotions.len();

	(demotions, promotions, dropped)
}

unsafe impl<K, V> Send for PolicyWorker<K, V>
where
	K: TypeSize,
{}

/// Serialises every test in this file that performs a tier migration.
///
/// It was taken for the migration statistics: the `MIG_*` dispositions and the
/// other MIGSTATS counters were process-global `AtomicU64`s and the test
/// runner is parallel by default, so a sibling test applying one migration
/// between a snapshot and its successor moved the count under the reader and
/// an exact-delta assertion failed by one, and a module that only *perturbed*
/// them was exactly as damaging as one that read them. Since S8 those counters
/// are per cache (`migstats::Stats`, on each cache's status), so nothing that
/// counts can be moved by another test any more and the tests that read them
/// read their own cache's. The lock stays as it was, on every test that
/// migrates: it also keeps those tests from running beside one another under
/// load -- they park consumers, wait on timeouts and share the process's
/// physical fast-tier count (P) -- and which of them could run without it is
/// the reader's to establish, test by test, not something the counters'
/// move settles.
///
/// Two tests outside these modules drive migrations and hold it too, for the
/// same reason: `lru_fifo_clock_hybrid_stacks`' stale-demotion test, and
/// `phys::tests::a_hit_is_counted_by_the_tier_it_was_served_from`, whose real
/// FIFO cache demotes through its own queue (it reaches the lock through the
/// `crate::worker::migration_test_lock` re-export, and holds it until the
/// cache has dropped and joined its consumers). Without it that test's ten
/// demotions landed inside `flush_returns_only_after_every_disposition`'s
/// window once in twelve lib runs: `applied: 11` against the expected 1.
/// Otherwise nothing in the crate's unit tests drives a migration:
/// `apply_migration` is reached only from a `MigrationQueue` consumer or from
/// `apply_migration_batches`, and the hybrid caches `lib.rs` builds in its own
/// tests are all configured with a fast tier as large as the whole cache, so
/// they never demote. The next test that does needs the lock as well.
///
/// Poisoning is stepped over on purpose: a panicking test is already a
/// failure, and letting it cascade into every other test's error message only
/// hides which one broke.
#[cfg(all(test, feature = "hybrid_cache_common"))]
pub(crate) mod migration_test_lock {
	use std::sync::{Mutex, MutexGuard};

	pub(crate) fn lock() -> MutexGuard<'static, ()> {
		static LOCK: Mutex<()> = Mutex::new(());

		LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
	}
}

/// What a migration is now observable BY.
///
/// These tests used to hand the queue a `marker_migrate` closure that stamped
/// the destination buffer's last byte, so "which copy won" could be read back
/// out of the bytes, and a `DECLINE_SENTINEL` first byte to make that closure
/// return `None`. There is no such hook any more: the copy is
/// [`crate::TieredValue::migrated_to`], which a value performs on itself, and
/// it is a faithful copy with nowhere to stamp a marker.
///
/// Nothing is lost, and two things are gained:
///
///   * the destination TIER (`value.tier()`) is a migration's entire
///     observable effect, and it is the property the marker byte was standing
///     in for in the first place;
///   * HEADER IDENTITY ([`crate::TieredValue::ptr_eq`]) is strictly sharper
///     than the marker was. A marker could only say "some copy tagged for this
///     tier is here"; `ptr_eq` says exactly *which allocation* is installed, so
///     "an applied migration installs a new header" and "a declined one leaves
///     the original in place" become assertions rather than inferences. It is
///     exact rather than merely likely, too: a test holding a handle to the
///     header it snapshotted keeps that allocation alive, so its address cannot
///     be recycled underneath the comparison.
///   * the declined path needs no sentinel at all -- asking for the tier a
///     value is already in is precisely what production declines.
///
/// The value bytes are still asserted on every path, because a migration that
/// moved the tier but corrupted the payload would otherwise pass.
#[cfg(all(test, feature = "hybrid_cache_common"))]
mod migration_queue_tests {
	use super::*;

	use std::sync::atomic::Ordering;

	use super::migration_queue::MigrationQueue;
	use super::migration_test_lock;
	use crate::TieredValue;
	use crate::object::Object;
	use crate::object_store::ObjectStore;
	use crate::status::AtomicStatus;

	/// The cache SHAPE under test. Never `Box<[u8]>`: that is a
	/// feature-dependent alias, and since v5 `V` is a zero-sized marker
	/// rather than the value type -- every value is a `TieredValue`.
	type TestBuffer = crate::TieredBuffer;

	const BUFFER_LEN: usize = 8;

	/// The four ways `apply_migration` can finish, read together so a test can
	/// assert the whole disposition of a batch rather than one arm of it.
	#[derive(Clone, Copy, Debug, PartialEq, Eq)]
	struct Dispositions {
		applied: u64,
		gone: u64,
		declined: u64,
		superseded: u64,
	}

	/// The dispositions `status`'s cache has recorded: its own, per cache (S8),
	/// so no other test's migrations can move them.
	fn dispositions(status: &AtomicStatus) -> Dispositions {
		let stats = status.migstats();

		Dispositions {
			applied: stats.mig_applied.load(Ordering::Relaxed),
			gone: stats.mig_gone.load(Ordering::Relaxed),
			declined: stats.mig_declined.load(Ordering::Relaxed),
			superseded: stats.mig_superseded.load(Ordering::Relaxed),
		}
	}

	/// The dispositions `status`'s cache has recorded since `before`.
	fn since(status: &AtomicStatus, before: Dispositions) -> Dispositions {
		let now = dispositions(status);

		Dispositions {
			applied: now.applied - before.applied,
			gone: now.gone - before.gone,
			declined: now.declined - before.declined,
			superseded: now.superseded - before.superseded,
		}
	}

	fn make_status() -> crate::StatusRef {
		Arc::new(
			AtomicStatus::new(
				1_000_000,
				&[PaperPolicy::LruCompactHybrid],
				PaperPolicy::LruCompactHybrid,
			)
			.unwrap(),
		)
	}

	fn make_objects() -> ObjectMapRef<u32, TestBuffer> {
		crate::new_hybrid_object_map()
	}

	/// Admits `key` into `tier` with every byte set to `fill`.
	///
	/// The fill is per-key in the multi-key cases, so a migration that copied
	/// the wrong object's bytes into the right object's slot is caught rather
	/// than passing as "the tier is correct".
	fn insert(
		objects: &ObjectMapRef<u32, TestBuffer>,
		key: HashedKey,
		tier: Tier,
		fill: u8,
	) {
		let object = Object::new_in(key as u32, &vec![fill; BUFFER_LEN], tier, None);
		objects.insert(key, object);
	}

	fn tier_of(objects: &ObjectMapRef<u32, TestBuffer>, key: HashedKey) -> Tier {
		objects.get_ref(&key).unwrap().value().tier()
	}

	fn bytes_of(objects: &ObjectMapRef<u32, TestBuffer>, key: HashedKey) -> Vec<u8> {
		objects.get_ref(&key).unwrap().bytes().to_vec()
	}

	/// A handle onto whatever header is installed for `key` right now.
	///
	/// Owning it is the point: it keeps that allocation alive, so a later
	/// `ptr_eq` against it cannot be fooled by a recycled address.
	fn header_of(objects: &ObjectMapRef<u32, TestBuffer>, key: HashedKey) -> TieredValue<u32> {
		objects.get_ref(&key).unwrap().snapshot()
	}

	/// Per-key ordering, which is the entire reason the queue shards by key
	/// rather than sharing one channel across its consumers.
	///
	/// Both halves are sharp because the second entry of each pair only has an
	/// effect in one of the two possible orders: a demote-then-promote pair
	/// applied backwards leaves the value Slow (the promote is declined
	/// against a still-Fast value, then the demote moves it), and a
	/// promote-then-demote pair applied backwards leaves it Fast. So the final
	/// tier alone distinguishes the orders, and the disposition counts say
	/// which entry did the work.
	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn per_key_demote_then_promote_applies_in_order() {
		let _serialised = migration_test_lock::lock();

		let objects = make_objects();
		let key: HashedKey = 1;
		insert(&objects, key, Tier::Fast, 0xA1);

		let admitted = header_of(&objects, key);

		// Two consumers, so the per-key channel sharding is actually in play
		// (a single consumer preserves global order trivially).
		let status = make_status();
		let queue = MigrationQueue::spawn(objects.clone(), 2, status.clone()).unwrap();

		// Demote then promote: the promote is the newer decision, so the value
		// must physically end Fast. Both land in the same shard's FIFO
		// channel, which is exactly the ordering the sharding exists to
		// guarantee.
		let before = dispositions(&status);

		queue.push((key, Tier::Slow));
		queue.push((key, Tier::Fast));
		queue.flush();

		assert_eq!(tier_of(&objects, key), Tier::Fast);
		assert_eq!(
			since(&status, before),
			Dispositions { applied: 2, gone: 0, declined: 0, superseded: 0 },
			"both entries moved the value; neither was declined, which is what \
			 the reverse order would have produced",
		);

		// Two real copies happened, so neither header can be the admitted one.
		let after_promote = header_of(&objects, key);
		assert!(
			!TieredValue::ptr_eq(&after_promote, &admitted),
			"an applied migration installs a NEW header -- it does not edit the \
			 one that was there",
		);

		// A migration is a faithful copy: the tier moved, the payload did not.
		assert_eq!(bytes_of(&objects, key), vec![0xA1; BUFFER_LEN]);

		// Mirror: promote then demote must end Slow, and this time the first
		// entry is the declined one.
		let before = dispositions(&status);

		queue.push((key, Tier::Fast));
		queue.push((key, Tier::Slow));
		queue.flush();

		assert_eq!(tier_of(&objects, key), Tier::Slow);
		assert_eq!(
			since(&status, before),
			Dispositions { applied: 1, gone: 0, declined: 1, superseded: 0 },
			"the promote is a no-op against an already-Fast value and the demote \
			 does the work; the reverse order would have applied both",
		);
		assert_eq!(bytes_of(&objects, key), vec![0xA1; BUFFER_LEN]);
	}

	/// `flush` counts *dispositions*, not successful swaps. All three ways a
	/// migration can finish without moving a byte must still be counted, or
	/// `flush` would never return.
	///
	/// The declined case is where the identity check earns its keep: a
	/// declined entry must leave the ORIGINAL header in place, not an
	/// identical-looking copy of it.
	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn flush_returns_only_after_every_disposition() {
		let _serialised = migration_test_lock::lock();

		let objects = make_objects();

		insert(&objects, 1, Tier::Fast, 0x11);
		insert(&objects, 2, Tier::Fast, 0x22);
		// Key 3 is deliberately never inserted.

		let untouched = header_of(&objects, 2);

		let status = make_status();
		let before = dispositions(&status);
		let in_flight = status.migration_in_flight().clone();
		let marks = [1, 2, 3].map(|key| in_flight.mark(key));

		let queue = Arc::new(MigrationQueue::spawn(objects.clone(), 2, status.clone()).unwrap());

		queue.push((1, Tier::Slow)); // applied
		queue.push((3, Tier::Fast)); // object absent from the map: skipped, still counted
		queue.push((2, Tier::Fast)); // already Fast: declined, still counted

		// Run `flush` on its own thread so a completion count missed on the
		// skipped or declined path shows up as a clean assertion failure
		// rather than a test process spinning forever. The timeout is a
		// failure detector only: on a correct queue the send arrives as soon
		// as the three dispositions are counted, with no timing dependence.
		let (done_tx, done_rx) = unbounded::<()>();

		let flusher = {
			let queue = queue.clone();

			thread::spawn(move || {
				queue.flush();
				let _ = done_tx.send(());
			})
		};

		assert!(
			done_rx.recv_timeout(Duration::from_secs(10)).is_ok(),
			"flush() never returned: a skipped or declined migration was not counted",
		);
		flusher.join().unwrap();

		assert_eq!(
			since(&status, before),
			Dispositions { applied: 1, gone: 1, declined: 1, superseded: 0 },
			"one of each: the migration that moved a value, the one whose object \
			 had gone, and the one already in the tier it was asked for",
		);

		// Every entry finished in its bucket, however it ended; only the one
		// that moved a value LANDED (the new-key rule's other half).
		assert_eq!(in_flight.total_pending(), 0, "applied, gone and declined all finish");
		assert_eq!(
			[1, 2, 3].map(|key| in_flight.mark(key)),
			[marks[0].wrapping_add(1), marks[1], marks[2]],
			"only the applied migration landed",
		);

		// The applied migration landed, payload intact...
		assert_eq!(tier_of(&objects, 1), Tier::Slow);
		assert_eq!(bytes_of(&objects, 1), vec![0x11; BUFFER_LEN]);

		// ...and the declined object was not merely left with equal bytes, it
		// was left with the SAME header. A decline that had gone on to build a
		// copy and swap it in would be invisible to a bytes comparison and is
		// caught here.
		assert!(
			TieredValue::ptr_eq(&header_of(&objects, 2), &untouched),
			"a declined migration must not install anything",
		);
		assert_eq!(tier_of(&objects, 2), Tier::Fast);
		assert_eq!(bytes_of(&objects, 2), vec![0x22; BUFFER_LEN]);
	}

	/// A real consumer under whatever `MIG_SPIN_US` the process has (the
	/// suites run it at the default and at 0): an idle consumer ends up in its
	/// blocking `recv` with the block in its slot, a migration handed to it
	/// then lands and is counted exactly as before, and it goes back to
	/// blocking once the channel drains. Nothing is sent while it spins, so
	/// there are no spin hits.
	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn a_consumer_spins_then_blocks_and_still_lands_what_it_is_handed() {
		let _serialised = migration_test_lock::lock();

		let objects = make_objects();
		insert(&objects, 1, Tier::Fast, 0x31);

		let status = make_status();
		let before = dispositions(&status);
		let queue = MigrationQueue::spawn(objects.clone(), 1, status.clone()).unwrap();
		let slot = &status.migstats().mq[0];

		// `blocks` is published last and `Release` (`RecvCounts::publish`),
		// so once a block shows here the times published with it do too.
		let await_blocks = |blocks: u64| {
			let deadline = Instant::now() + Duration::from_secs(10);

			while slot.blocks.load(Ordering::Acquire) < blocks {
				assert!(Instant::now() < deadline, "the consumer never blocked: {blocks}");
				thread::yield_now();
			}
		};

		await_blocks(1);

		queue.push((1, Tier::Slow));
		queue.flush();

		assert_eq!(tier_of(&objects, 1), Tier::Slow);
		assert_eq!(bytes_of(&objects, 1), vec![0x31; BUFFER_LEN]);
		assert_eq!(since(&status, before), Dispositions { applied: 1, gone: 0, declined: 0, superseded: 0 });

		await_blocks(2);

		assert_eq!(slot.spin_hits.load(Ordering::Relaxed), 0);
		assert!(slot.block_ns.load(Ordering::Relaxed) > 0, "the first block's time went out with the second");

		match super::migration_queue::spin_us() {
			0 => assert_eq!(slot.spin_ns.load(Ordering::Relaxed), 0),
			us => assert!(slot.spin_ns.load(Ordering::Relaxed) >= 2 * us * 1_000, "two whole windows spun"),
		}

		let line = status.migstats().mq_line(0);
		assert!(line.contains(" mq_spin_hits=0 mq_blocks=2 "), "{line}");

		// Shutdown: the blocked consumer sees the disconnect and exits.
		drop(queue);

		assert_eq!(slot.blocks.load(Ordering::Relaxed), 2);
		assert_eq!(status.migstats().pending(), (0, 0));
	}

	/// A key whose `Clone` parks the thread cloning it -- see
	/// [`a_superseded_migration_is_dropped_by_the_identity_guard`].
	struct ParkingKey(u32);

	/// Identity is the id alone; the parking is a side channel, not part of
	/// what makes two keys equal.
	impl PartialEq for ParkingKey {
		fn eq(&self, other: &Self) -> bool {
			self.0 == other.0
		}
	}

	impl Eq for ParkingKey {}

	impl Clone for ParkingKey {
		fn clone(&self) -> Self {
			park::arrive();
			ParkingKey(self.0)
		}
	}

	/// A one-shot rendezvous the next `ParkingKey::clone` walks into.
	mod park {
		use std::sync::Mutex;

		use crossbeam_channel::{Receiver, Sender, unbounded};

		static PARK: Mutex<Option<(Sender<()>, Receiver<()>)>> = Mutex::new(None);

		/// Arms the next clone to park. Returns the "it arrived" receiver and
		/// the "carry on" sender.
		pub(super) fn arm() -> (Receiver<()>, Sender<()>) {
			let (entered_tx, entered_rx) = unbounded();
			let (release_tx, release_rx) = unbounded();

			*PARK.lock().unwrap() = Some((entered_tx, release_rx));

			(entered_rx, release_tx)
		}

		/// Parks if armed, disarming as it goes so only the FIRST clone stops.
		/// The lock is held only long enough to take the rendezvous out, never
		/// across the wait.
		pub(super) fn arrive() {
			let armed = PARK.lock().unwrap().take();

			if let Some((entered, release)) = armed {
				let _ = entered.send(());
				let _ = release.recv();
			}
		}
	}

	/// Review finding values-1: a `ttl()` that lands after the copy has read
	/// the expiry, but before the swap, must survive the swap. Parks the
	/// migration at exactly that point. The `ParkingKey` hook cannot reach it:
	/// `migrated_to` clones the key BEFORE it reads the expiry, so a `ttl()`
	/// made during that park is picked up by the copy anyway.
	#[test]
	fn a_ttl_set_while_a_migration_copies_survives_the_swap() {
		let _serialised = migration_test_lock::lock();

		const KEY: HashedKey = 0xA11C_E5ED;

		let objects: ObjectMapRef<u32, TestBuffer> = crate::new_hybrid_object_map();
		objects.insert(KEY, Object::new_in(KEY as u32, &[0x11u8; BUFFER_LEN], Tier::Fast, None));

		let (entered, release) = super::migration_queue::after_copy::arm(KEY);
		let migrating = objects.clone();
		let migration = std::thread::spawn(move || {
			super::migration_queue::apply_migration(&migrating, KEY, Tier::Slow, &migstats::Stats::default())
		});

		entered
			.recv_timeout(Duration::from_secs(10))
			.expect("the migration never reached the post-copy park point");

		// What `PaperCache::ttl` does: under the write guard, set a TTL on the
		// live object. The copy already read "no TTL".
		objects.get_mut_ref(&KEY).unwrap().expires(Some(3_600));

		release.send(()).unwrap();
		assert!(migration.join().unwrap(), "the migration should have been applied");

		let live = objects.get_ref(&KEY).unwrap();

		assert_eq!(live.value().tier(), Tier::Slow, "the migration moved the value");
		assert!(live.expiry().is_some(), "the TTL set during the copy was lost by the swap");
	}

	/// A migration computed from a value that was replaced mid-copy must be
	/// discarded -- the concurrent `set` wins, not the older copy.
	///
	/// This is the most valuable case in this module, so it is worth being
	/// precise about what changed underneath it and what did not.
	///
	/// The SHAPE is unchanged: park a consumer between its snapshot and its
	/// swap, replace the value from the test thread while it is parked, then
	/// let it finish and check which value survived.
	///
	/// The MECHANISM had to change, because the parking used to hang off the
	/// `migrate` closure the queue was handed, and there is no such closure any
	/// more. It now hangs off `K::clone`: [`crate::TieredValue::migrated_to`]
	/// rebuilds the header around a clone of the key, and it does so after the
	/// snapshot and before the swap, which is exactly the window. If that ever
	/// stops being true the rendezvous below times out with a message saying
	/// so, rather than hanging.
	///
	/// The GUARANTEE is stronger than it was. The snapshot is now a strong
	/// reference rather than an epoch pin, so the header the consumer
	/// snapshotted cannot be freed while it is parked and its address cannot be
	/// recycled into a different value -- `ptr_eq` is therefore exact rather
	/// than merely improbable to fool. The old test had to be careful to
	/// `defer_free` the displaced value for precisely that reason; here
	/// dropping the displaced handle is the whole retirement, and it frees
	/// nothing while the parked consumer still holds a reference.
	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn a_superseded_migration_is_dropped_by_the_identity_guard() {
		let _serialised = migration_test_lock::lock();

		const KEY: HashedKey = 1;
		const ID: u32 = 1;

		let objects: ObjectMapRef<ParkingKey, TestBuffer> = crate::new_hybrid_object_map();

		objects.insert(
			KEY,
			Object::new_in(ParkingKey(ID), &[0x11u8; BUFFER_LEN], Tier::Fast, None),
		);

		let snapshotted = objects.get_ref(&KEY).unwrap().snapshot();
		let status = make_status();
		let before = dispositions(&status);

		let (entered, release) = park::arm();

		// One consumer, so exactly one thread can be parked and the entry
		// cannot be picked up by a second.
		let in_flight = status.migration_in_flight().clone();
		let mark = in_flight.mark(KEY);
		let queue = MigrationQueue::spawn(objects.clone(), 1, status.clone()).unwrap();

		queue.push((KEY, Tier::Slow));

		entered.recv_timeout(Duration::from_secs(10)).expect(
			"the migration never reached the parked key clone: if \
			 TieredValue::migrated_to no longer clones the key between the \
			 snapshot and the swap, this test needs a new parking point -- the \
			 window it is testing still exists either way",
		);

		assert_eq!(in_flight.pending(KEY), 1, "an entry being copied is in flight");

		// The consumer holds its snapshot and is building the copy, with no
		// map guard held. Replacing the value here is exactly the interleaving
		// of a concurrent `set()` racing an in-flight migration.
		let replacement = TieredValue::new_fast(ParkingKey(ID), &[0x99u8; BUFFER_LEN], None);
		let installed = replacement.clone();

		{
			let displaced = objects.get_mut_ref(&KEY).unwrap().set_data(replacement);

			// Exactly what `set()` does with the value it displaces. Dropping
			// the handle is the complete retirement now -- the parked consumer
			// still holds a strong reference, so nothing is freed and the
			// address it is about to be compared against cannot be recycled.
			drop(displaced);
		}

		release.send(()).unwrap();
		queue.flush();

		let current = header_of_parking(&objects, KEY);

		assert!(
			TieredValue::ptr_eq(&current, &installed),
			"the concurrent set's value must survive; the migration was computed \
			 from a superseded snapshot",
		);
		assert!(
			!TieredValue::ptr_eq(&current, &snapshotted),
			"and the value the consumer snapshotted is gone from the map",
		);
		assert_eq!(current.bytes(), &[0x99u8; BUFFER_LEN][..]);
		assert_eq!(
			current.tier(),
			Tier::Fast,
			"the Slow copy must never have been published",
		);

		assert_eq!(
			since(&status, before),
			Dispositions { applied: 0, gone: 0, declined: 0, superseded: 1 },
			"the guard rejected it, which is a superseded disposition and not an \
			 applied one",
		);

		assert_eq!(in_flight.total_pending(), 0, "a superseded entry finishes too");
		assert_eq!(in_flight.mark(KEY), mark, "and did not land");
	}

	/// `header_of` for the parking-key map. Same one-liner, different `K`.
	fn header_of_parking(
		objects: &ObjectMapRef<ParkingKey, TestBuffer>,
		key: HashedKey,
	) -> TieredValue<ParkingKey> {
		objects.get_ref(&key).unwrap().snapshot()
	}

	/// Every entry reaches its own key's consumer and moves that key's own
	/// bytes.
	///
	/// Each key is admitted into one tier and asked for the other, so all 32
	/// entries are genuine moves rather than declines. The admitted tier flips
	/// every *two* keys while the shard is the key's parity, so each of the two
	/// consumers sees both directions. Each key's fill byte is its own, so a
	/// migration that copied the wrong object's bytes fails here rather than
	/// passing on the tier alone.
	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn migrations_for_different_keys_all_complete_across_shards() {
		let _serialised = migration_test_lock::lock();

		let objects = make_objects();

		let keys: Vec<HashedKey> = (0..32).collect();

		let admitted_tier = |key: HashedKey| {
			if (key / 2) % 2 == 0 { Tier::Fast } else { Tier::Slow }
		};

		let requested_tier = |key: HashedKey| match admitted_tier(key) {
			Tier::Fast => Tier::Slow,
			Tier::Slow => Tier::Fast,
		};

		let fill = |key: HashedKey| (key as u8).wrapping_add(1);

		for &key in &keys {
			insert(&objects, key, admitted_tier(key), fill(key));
		}

		let admitted: Vec<TieredValue<u32>> =
			keys.iter().map(|&key| header_of(&objects, key)).collect();

		let status = make_status();
		let before = dispositions(&status);

		let queue = MigrationQueue::spawn(objects.clone(), 2, status.clone()).unwrap();

		for &key in &keys {
			queue.push((key, requested_tier(key)));
		}

		queue.flush();

		assert_eq!(
			since(&status, before),
			Dispositions { applied: 32, gone: 0, declined: 0, superseded: 0 },
			"every entry was a real move",
		);

		for (index, &key) in keys.iter().enumerate() {
			assert_eq!(tier_of(&objects, key), requested_tier(key), "key {key}");
			assert_eq!(bytes_of(&objects, key), vec![fill(key); BUFFER_LEN], "key {key}");
			assert!(
				!TieredValue::ptr_eq(&header_of(&objects, key), &admitted[index]),
				"key {key}: a completed migration installs a new header",
			);
		}
	}
}

/// Completion accounting for tier migrations.
///
/// Exercised against hand-built batches rather than through a policy stack:
/// the property under test -- a promotion or demotion is counted if and only
/// if `Object::set_data` actually ran -- belongs to the application path, and
/// coaxing a real stack into emitting each of the four possible outcomes
/// (completed, object gone, already in the requested tier, guard rejected)
/// would be far more fragile than handing them over directly.
///
/// Every test runs both ways round: `queued = true` keeps the standing
/// consumer pool (the default configuration, and where the enqueued-intent
/// overcount came from), `queued = false` drops it so migrations apply
/// synchronously exactly as `MIGRATION_QUEUE_THREADS=0` would.
///
/// Gated on `hybrid_cache_common` rather than on one design's feature so the
/// cases run under whichever hybrid design is compiled in. The worker's own
/// policy stack is deliberately a plain `Lru` one: it is never consulted
/// here, and it is the one policy `init_policy_stack` builds under every
/// feature combination.
///
/// These used to build the worker with a `migrate` closure that stamped the
/// destination buffer, and set `decline = true` to make that closure return
/// `None` for everything. Neither exists: the copy is
/// `TieredValue::migrated_to` and the declined case is reached by asking for
/// the tier the value is already in, which is what production declines on. So
/// the "did the swap really happen" assertion is now the object's TIER, and
/// -- for the declined case, where the tier does not change by definition --
/// its header identity.
/// The merged store's twin of `lru_fifo_clock_hybrid_stacks::overwrite_tests`: the
/// re-promotion the worker queues after an overwrite's settle
/// (`MergedStore::worker_set`) is load-bearing even though `set` already built
/// the value in DRAM.
///
/// Lives here rather than in `merged_store.rs` because `apply_migration` is
/// private to this module tree.
#[cfg(all(test, feature = "merged_object_store", feature = "hybrid_cache_common"))]
mod merged_overwrite_tests {
	use std::sync::Arc;

	use super::{SetEvent, Tier, migration_queue::apply_migration};
	use crate::{
		HashedKey,
		merged_store::{MergedOrder, MergedStore, MigrationLog},
		object::Object,
	};

	const K: HashedKey = 0x51;
	const A: HashedKey = 0x52;

	fn fresh(key: HashedKey) -> Object<u64, crate::TieredBuffer> {
		Object::new_in(key, &[0xA5; 256], Tier::Fast, None)
	}

	/// K is demoted as the LRU tail; that demotion is still queued when an
	/// overwrite replaces K with a value built in DRAM, so it lands on the NEW
	/// value. The re-promotion the worker queues behind it, after the settle
	/// of the overwrite's `Set`, must restore it.
	#[test]
	fn an_overwrite_is_repromoted_after_a_stale_demotion() {
		// Migrating tests run under one lock (see `migration_test_lock`).
		let _serialised = super::migration_test_lock::lock();

		let objects: crate::ObjectMapRef<u64, crate::TieredBuffer> = Arc::new(MergedStore::new());
		objects.set_order(MergedOrder::Lru);

		// The policy worker's log: each client insert below is followed by the
		// worker's handling of its `Set`.
		let mut log = MigrationLog::default();

		// Measure one object's tier charge untiered, then size the fast tier
		// to hold exactly one: the second admission demotes the first.
		objects.insert(K, fresh(K));
		objects.worker_set(K, 256, SetEvent::Fresh, &mut log);
		let one = objects.fast_bytes_used();
		objects.configure_tiering(2 * one - 1, 0, 1_000_000, 1_000_000);
		objects.insert(A, fresh(A));
		objects.worker_set(A, 256, SetEvent::Fresh, &mut log);

		assert_eq!(objects.tier_of(K), Some(Tier::Slow), "K should be the demoted LRU tail");

		let mut queue = log.take_untagged();
		assert_eq!(queue, vec![(K, Tier::Slow)], "the demotion is decided, not yet applied");

		// The overwrite: an LRU `set` builds the new value in DRAM, then
		// inserts; then the worker takes its `Set`.
		objects.insert(K, fresh(K));
		objects.worker_set(K, 256, SetEvent::Replaced { resized: false }, &mut log);
		queue.extend(log.take_untagged());

		// The key's consumer applies its entries in emission order.
		let stats = crate::worker::MigStats::default();

		for (key, tier) in queue {
			apply_migration(&objects, key, tier, &stats);
		}

		let physical = objects.get_ref(&K).map(|object| object.value().tier());

		assert_eq!(objects.tier_of(K), Some(Tier::Fast), "an overwrite makes K the most recent key");
		assert_eq!(
			physical,
			Some(Tier::Fast),
			"K's new value was left in the slow tier while the store counts it fast",
		);
	}
}

/// The merged store's slow tier holds exactly the bytes it charges to the slow
/// tier, once the worker has applied what it drained.
///
/// Driven through the worker the way its event loop drives it -- `handle_get`
/// for a hit, then `apply_tier_migrations` -- with the store's own `touch` and
/// settle producing the drain, rather than a scripted one. The stranding
/// `split_tier_migrations` removed lived between the two: the store's
/// migration list was right, and the worker applied it backwards. With a fast
/// budget that cannot hold a hit key, the hit's promotion and the settle's
/// demotion of the same key went out demote-first, and the bytes stayed in
/// DRAM while `slow_used` counted them -- 6,877 objects, 793,088 B, the whole
/// slow-tier drift on the cluster99 golden trace (4 MiB fast tier).
///
/// Each case runs with the consumer queue (the default) and without it
/// (`MIGRATION_QUEUE_THREADS=0`); both apply the split drain.
#[cfg(all(test, feature = "merged_object_store", feature = "hybrid_cache_common"))]
mod merged_placement_tests {
	use std::sync::Arc;

	use super::{PolicyWorker, Tier, migration_test_lock};
	use crate::{
		CacheSize, HashedKey, ObjectMapRef, PaperPolicy, TieredBuffer,
		merged_store::MergedStore,
		object::{Object, overhead::resident_object_bytes},
	};

	type Objects = ObjectMapRef<u64, TieredBuffer>;

	/// Spreads keys across shards, which select on the HIGH bits.
	fn mix(i: u64) -> HashedKey {
		i.wrapping_mul(0x9E37_79B9_7F4A_7C15)
	}

	/// A worker whose stack is the merged store's own, as a merged build
	/// constructs it, with the fast budget then set to `fast_capacity` and no
	/// metadata reservation, so the budget is in value bytes alone.
	fn make_worker(queued: bool, fast_capacity: CacheSize) -> (PolicyWorker<u64, TieredBuffer>, Objects) {
		let objects: Objects = Arc::new(MergedStore::new());

		// The per-object model this module was written against (S5).
		let (worker, _status, _overhead_manager) = super::test_support::tiered_worker(
			objects.clone(),
			1 << 30,
			PaperPolicy::LruCompactHybrid,
			true,
			queued,
		);

		objects.configure_tiering(fast_capacity, 0, 1_000_000, 1_000_000);

		(worker, objects)
	}

	/// What `PaperCache::set` does under LRU -- build the bytes in DRAM and
	/// insert -- and then the worker's handling of its `Set`, which admits the
	/// key fast and settles.
	fn set(worker: &mut PolicyWorker<u64, TieredBuffer>, objects: &Objects, key: HashedKey, len: usize) {
		let object = Object::new_in(key, &vec![key as u8; len], Tier::Fast, None);
		let base_size = worker.overhead_manager.base_size(&object);
		let resident = worker.overhead_manager.dram_resident_size(&object);

		let previous = objects
			.insert(key, object)
			.map(|old| worker.overhead_manager.base_size(&old));

		worker.handle_set(key, base_size, resident, Tier::Fast, previous, 0, crate::worker::Placement::Normal);
	}

	/// Every key's bytes are in the tier the store charges it to, and each
	/// tier's byte total is exactly what those objects cost -- the per-object
	/// form of "modelled == measured".
	fn assert_placement_matches_the_model(objects: &Objects, keys: &[HashedKey]) {
		let mut fast: CacheSize = 0;
		let mut slow: CacheSize = 0;

		for &key in keys {
			let logical = objects.tier_of(key).expect("live key");

			let (physical, bytes) = objects
				.get_ref(&key)
				.map(|object| {
					let bytes = resident_object_bytes::<u64>(object.data_size()) as CacheSize;
					(object.value().tier(), bytes)
				})
				.expect("live key");

			assert_eq!(
				physical,
				logical,
				"key {key:#x}: the store charges it to {logical:?} but its bytes are {physical:?}",
			);

			match physical {
				Tier::Fast => fast += bytes,
				Tier::Slow => slow += bytes,
			}
		}

		assert_eq!(objects.slow_bytes_used(), slow, "slow_used is not the slow tier's bytes");
		assert_eq!(objects.fast_bytes_used(), fast, "fast_used is not the fast tier's bytes");
	}

	/// The minimal case: a budget that holds nothing, one key, one hit.
	#[test]
	fn a_promotion_undone_by_its_own_settle_leaves_the_bytes_slow() {
		for queued in [true, false] {
			let _serialised = migration_test_lock::lock();

			let (mut worker, objects) = make_worker(queued, 0);
			let key = mix(1);

			set(&mut worker, &objects, key, 100);
			worker.apply_tier_migrations();
			assert_placement_matches_the_model(&objects, &[key]);

			let served = objects.get_ref(&key).map(|object| object.value().tier());
			worker.handle_get(key, served);
			worker.apply_tier_migrations();

			assert_eq!(objects.tier_of(key), Some(Tier::Slow), "queued = {queued}");
			assert_placement_matches_the_model(&objects, &[key]);
		}
	}

	/// Many keys, repeated hits, and a budget that holds a few objects, so
	/// some promotions stand and some are undone at once -- applied per event,
	/// and every eight events, since a batch can span events.
	#[test]
	fn slow_bytes_are_where_the_store_counts_them_under_churn() {
		const KEYS: u64 = 256;
		const LEN: usize = 200;

		for queued in [true, false] {
			for events_per_drain in [1, 8] {
				let _serialised = migration_test_lock::lock();

				let budget = 6 * resident_object_bytes::<u64>(LEN as u32) as CacheSize;
				let (mut worker, objects) = make_worker(queued, budget);
				let keys: Vec<HashedKey> = (1..=KEYS).map(mix).collect();

				let mut events = 0;
				let mut event = |worker: &mut PolicyWorker<u64, TieredBuffer>| {
					events += 1;

					if events % events_per_drain == 0 {
						worker.apply_tier_migrations();
					}
				};

				for (n, &key) in keys.iter().enumerate() {
					set(&mut worker, &objects, key, LEN);
					event(&mut worker);

					// Re-hit a spread of older keys, most of them slow by now.
					for back in [1, 7, 31] {
						if n >= back {
							let key = keys[n - back];
							let served = objects.get_ref(&key).map(|object| object.value().tier());
							worker.handle_get(key, served);
							event(&mut worker);
						}
					}
				}

				worker.apply_tier_migrations();

				assert!(objects.slow_bytes_used() > 0, "the budget must have demoted");
				assert!(objects.fast_bytes_used() > 0, "and must still hold something");
				assert_placement_matches_the_model(&objects, &keys);
			}
		}
	}
}

#[cfg(all(test, feature = "hybrid_cache_common"))]
mod migration_accounting_tests {
	use super::*;

	use super::migration_test_lock;
	use crate::TieredValue;
	use crate::object::Object;

	/// The cache SHAPE under test. Never `Box<[u8]>`: that is a
	/// feature-dependent alias, and since v5 `V` is a zero-sized marker
	/// rather than the value type -- every value is a `TieredValue`.
	type TestBuffer = crate::TieredBuffer;

	const BUFFER_LEN: usize = 8;

	fn make_worker(queued: bool) -> (
		PolicyWorker<u32, TestBuffer>,
		ObjectMapRef<u32, TestBuffer>,
		StatusRef,
	) {
		let objects: ObjectMapRef<u32, TestBuffer> = crate::new_hybrid_object_map();

		let (worker, status, _overhead_manager) = super::test_support::tiered_worker(
			objects.clone(),
			1_000,
			PaperPolicy::LruCompact,
			false,
			queued,
		);

		(worker, objects, status)
	}

	fn insert(objects: &ObjectMapRef<u32, TestBuffer>, key: HashedKey, tier: Tier) {
		objects.insert(
			key,
			Object::new_in(key as u32, &vec![0u8; BUFFER_LEN], tier, None),
		);
	}

	fn tier_of(objects: &ObjectMapRef<u32, TestBuffer>, key: HashedKey) -> Tier {
		objects.get_ref(&key).unwrap().value().tier()
	}

	fn header_of(objects: &ObjectMapRef<u32, TestBuffer>, key: HashedKey) -> TieredValue<u32> {
		objects.get_ref(&key).unwrap().snapshot()
	}

	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn completed_migrations_are_counted_once_in_the_right_direction() {
		for queued in [true, false] {
			let _serialised = migration_test_lock::lock();

			let (worker, objects, status) = make_worker(queued);

			// Admitted into the tier each is about to be moved OUT of, so
			// neither entry can be declined.
			insert(&objects, 1, Tier::Fast);
			insert(&objects, 2, Tier::Slow);

			worker.apply_migration_batches(
				vec![(1, Tier::Slow), (2, Tier::Fast)],
				true,
			);

			let stats = status.hybrid_stats();

			assert_eq!(stats.demotions, 1, "queued = {queued}");
			assert_eq!(stats.promotions, 1, "queued = {queued}");

			// Both swaps really happened, so both counters describe a physical
			// copy rather than an intent to make one.
			assert_eq!(tier_of(&objects, 1), Tier::Slow, "queued = {queued}");
			assert_eq!(tier_of(&objects, 2), Tier::Fast, "queued = {queued}");
		}
	}

	#[test]
	fn migration_whose_object_was_removed_is_not_counted() {
		for queued in [true, false] {
			let _serialised = migration_test_lock::lock();

			let (worker, objects, status) = make_worker(queued);

			insert(&objects, 1, Tier::Fast);
			insert(&objects, 2, Tier::Slow);

			// Removed between the stack emitting the migration and the copy
			// being applied -- the `objects.get_ref` miss.
			objects.clear_counted(|_| 0);

			worker.apply_migration_batches(
				vec![(1, Tier::Slow), (2, Tier::Fast)],
				true,
			);

			let stats = status.hybrid_stats();

			assert_eq!(stats.demotions, 0, "queued = {queued}");
			assert_eq!(stats.promotions, 0, "queued = {queued}");
		}
	}

	/// A migration into the tier the value is already in moves nothing, and so
	/// counts as nothing.
	///
	/// This is the case the old `decline` flag stood in for, reached now the
	/// way production reaches it. The tier cannot change by definition here, so
	/// the assertion that nothing happened has to be header identity: a
	/// "decline" that had gone on to build a copy and swap it in would leave
	/// the tier and the bytes looking exactly right.
	#[test]
	fn a_migration_into_the_tier_the_value_is_already_in_is_not_counted() {
		for queued in [true, false] {
			let _serialised = migration_test_lock::lock();

			let (worker, objects, status) = make_worker(queued);

			insert(&objects, 1, Tier::Slow);
			insert(&objects, 2, Tier::Fast);

			let untouched_demotion = header_of(&objects, 1);
			let untouched_promotion = header_of(&objects, 2);

			worker.apply_migration_batches(
				vec![(1, Tier::Slow), (2, Tier::Fast)],
				true,
			);

			let stats = status.hybrid_stats();

			assert_eq!(stats.demotions, 0, "queued = {queued}");
			assert_eq!(stats.promotions, 0, "queued = {queued}");

			// Nothing was installed for either key.
			assert!(
				TieredValue::ptr_eq(&header_of(&objects, 1), &untouched_demotion),
				"queued = {queued}",
			);
			assert!(
				TieredValue::ptr_eq(&header_of(&objects, 2), &untouched_promotion),
				"queued = {queued}",
			);

			assert_eq!(tier_of(&objects, 1), Tier::Slow, "queued = {queued}");
			assert_eq!(tier_of(&objects, 2), Tier::Fast, "queued = {queued}");
		}
	}

	/// The LFU-style design's `inline_demotion_accounting() == false`: its
	/// `Tier::Slow` entries include admission corrections, which need the same
	/// physical `set_data` but displace nothing. A completed slow move must
	/// therefore leave the demotion counter alone, and the real count must
	/// still arrive through `drain_demotions` without being double-counted.
	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn slow_moves_are_not_demotions_when_inline_accounting_is_off() {
		for queued in [true, false] {
			let _serialised = migration_test_lock::lock();

			let (worker, objects, status) = make_worker(queued);

			insert(&objects, 1, Tier::Fast);
			insert(&objects, 2, Tier::Slow);

			worker.apply_migration_batches(
				vec![(1, Tier::Slow), (2, Tier::Fast)],
				false,
			);

			let stats = status.hybrid_stats();

			// The slow move physically happened...
			assert_eq!(tier_of(&objects, 1), Tier::Slow, "queued = {queued}");

			// ...and still was not counted as a demotion.
			assert_eq!(stats.demotions, 0, "queued = {queued}");

			// Promotions carry no such ambiguity.
			assert_eq!(stats.promotions, 1, "queued = {queued}");

			// `drain_demotions` is that design's only source of demotions;
			// `apply_tier_migrations` forwards it verbatim through this same
			// counter, and the completed slow move above has not inflated it.
			status.record_hybrid_demotions(3);

			assert_eq!(status.hybrid_stats().demotions, 3, "queued = {queued}");
		}
	}

	/// Runs one scripted drain through `apply_tier_migrations` and reports
	/// the copies it made: the worker's cache's `mig_applied` delta.
	fn apply_scripted(
		worker: &mut PolicyWorker<u32, TestBuffer>,
		migrations: Vec<(HashedKey, Tier)>,
	) -> u64 {
		use std::sync::atomic::Ordering;

		let before = worker.status.migstats().mig_applied.load(Ordering::Relaxed);

		worker.policy_stack = Box::new(super::test_support::FakeStack::scripted(migrations));
		worker.apply_tier_migrations();

		worker.status.migstats().mig_applied.load(Ordering::Relaxed) - before
	}

	/// A slow value whose key is promoted and then demoted again in ONE drain
	/// -- net intent Slow -- ends slow, and nothing is copied.
	///
	/// Without the split dropping the superseded promotion, the
	/// demotions-first partition applied the pair backwards: the demote
	/// declined against a value still slow, the promote copied it into DRAM,
	/// and the stack counted it slow from then on. Run on both paths, one test
	/// each, because the synchronous path (`MIGRATION_QUEUE_THREADS=0`) shares
	/// the partition with the queued one.
	fn promotion_undone_in_one_drain(queued: bool) {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects, status) = make_worker(queued);

		insert(&objects, 1, Tier::Slow);
		let admitted = header_of(&objects, 1);

		let copies = apply_scripted(&mut worker, vec![(1, Tier::Fast), (1, Tier::Slow)]);

		assert_eq!(
			tier_of(&objects, 1),
			Tier::Slow,
			"queued = {queued}: the value was left in DRAM while the stack's last word \
			 on it was Slow -- stranded",
		);
		assert_eq!(copies, 0, "queued = {queued}: a promotion copy was made and undone");
		assert!(
			TieredValue::ptr_eq(&header_of(&objects, 1), &admitted),
			"queued = {queued}: a copy was installed",
		);

		let stats = status.hybrid_stats();

		assert_eq!(stats.promotions, 0, "queued = {queued}");
		assert_eq!(stats.demotions, 0, "queued = {queued}");

		// The cache's own count (S8): exactly the one superseded promotion.
		assert_eq!(
			status.migstats().coalesced_tot.load(std::sync::atomic::Ordering::Relaxed),
			1,
			"queued = {queued}: the dropped entry was not counted",
		);
	}

	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn a_promotion_undone_in_one_drain_leaves_the_value_slow_and_uncopied_through_the_queue() {
		promotion_undone_in_one_drain(true);
	}

	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn a_promotion_undone_in_one_drain_leaves_the_value_slow_and_uncopied_when_applied_inline() {
		promotion_undone_in_one_drain(false);
	}

	/// The mirror: a fast value demoted and then promoted again in one drain
	/// ends fast, with no demote copy and no promote copy back. Without the
	/// split dropping the superseded demotion the placement came out right --
	/// demote first was the right order here -- but through a round trip to
	/// CXL and back.
	fn demotion_undone_in_one_drain(queued: bool) {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects, status) = make_worker(queued);

		insert(&objects, 1, Tier::Fast);
		let admitted = header_of(&objects, 1);

		let copies = apply_scripted(&mut worker, vec![(1, Tier::Slow), (1, Tier::Fast)]);

		assert_eq!(tier_of(&objects, 1), Tier::Fast, "queued = {queued}");
		assert_eq!(copies, 0, "queued = {queued}: a round trip through CXL was made");
		assert!(
			TieredValue::ptr_eq(&header_of(&objects, 1), &admitted),
			"queued = {queued}: a copy was installed",
		);

		let stats = status.hybrid_stats();

		assert_eq!(stats.promotions, 0, "queued = {queued}");
		assert_eq!(stats.demotions, 0, "queued = {queued}");
	}

	#[test]
	fn a_demotion_undone_in_one_drain_leaves_the_value_fast_and_uncopied_through_the_queue() {
		demotion_undone_in_one_drain(true);
	}

	#[test]
	fn a_demotion_undone_in_one_drain_leaves_the_value_fast_and_uncopied_when_applied_inline() {
		demotion_undone_in_one_drain(false);
	}
}

/// `split_tier_migrations` on hand-built drains: each half in drain order, no
/// key in both, and every key ending in the tier of its last entry.
#[cfg(all(test, feature = "hybrid_cache_common"))]
mod migration_split_tests {
	use super::*;

	type Drain = Vec<(HashedKey, Tier)>;

	#[test]
	fn a_promotion_then_a_demotion_of_one_key_leaves_only_the_demotion() {
		assert_eq!(
			split_tier_migrations(vec![(7, Tier::Fast), (7, Tier::Slow)]),
			(vec![(7, Tier::Slow)], vec![], 1),
		);
	}

	#[test]
	fn a_demotion_then_a_promotion_of_one_key_leaves_only_the_promotion() {
		assert_eq!(
			split_tier_migrations(vec![(7, Tier::Slow), (7, Tier::Fast)]),
			(vec![], vec![(7, Tier::Fast)], 1),
		);
	}

	#[test]
	fn distinct_keys_keep_drain_order_within_each_half() {
		assert_eq!(
			split_tier_migrations(vec![(1, Tier::Slow), (2, Tier::Fast), (3, Tier::Slow), (4, Tier::Fast)]),
			(vec![(1, Tier::Slow), (3, Tier::Slow)], vec![(2, Tier::Fast), (4, Tier::Fast)], 0),
		);
	}

	#[test]
	fn an_empty_or_single_entry_drain_is_untouched() {
		assert_eq!(split_tier_migrations(Vec::<(HashedKey, Tier)>::new()), (vec![], vec![], 0));
		assert_eq!(split_tier_migrations(vec![(9, Tier::Slow)]), (vec![(9, Tier::Slow)], vec![], 0));
		assert_eq!(split_tier_migrations(vec![(9, Tier::Fast)]), (vec![], vec![(9, Tier::Fast)], 0));
	}

	/// All demotions or all promotions, repeated keys included: returned
	/// whole as the one half -- the same allocation, so nothing was copied,
	/// let alone hashed -- with nothing dropped.
	#[test]
	fn a_one_sided_drain_is_returned_whole_with_nothing_dropped() {
		for tier in [Tier::Slow, Tier::Fast] {
			let drain: Drain = vec![(1, tier), (2, tier), (1, tier), (3, tier)];
			let expected = drain.clone();
			let allocation = drain.as_ptr();

			let (demotions, promotions, dropped) = split_tier_migrations(drain);

			let (whole, other) = match tier {
				Tier::Slow => (demotions, promotions),
				Tier::Fast => (promotions, demotions),
			};

			assert_eq!(whole, expected, "{tier:?}");
			assert!(std::ptr::eq(whole.as_ptr(), allocation), "{tier:?}: the drain was copied");
			assert!(other.is_empty(), "{tier:?}");
			assert_eq!(dropped, 0, "{tier:?}");
		}
	}

	/// A key repeated in ONE tier of a mixed drain keeps every entry: the
	/// partition cannot reorder them against each other, and the second
	/// declines.
	#[test]
	fn same_tier_duplicates_in_a_mixed_drain_are_kept() {
		assert_eq!(
			split_tier_migrations(vec![(1, Tier::Fast), (2, Tier::Slow), (1, Tier::Fast)]),
			(vec![(2, Tier::Slow)], vec![(1, Tier::Fast), (1, Tier::Fast)], 0),
		);
	}

	/// Interleaved keys, two of them reversed within the drain: only the
	/// entries no later entry for the other tier supersedes are kept, in
	/// drain order. Once with the demotions the smaller half and once with
	/// the promotions, since the map is keyed on whichever is smaller.
	#[test]
	fn interleaved_reversals_keep_only_what_nothing_later_supersedes() {
		// Demotions the smaller half, 3 of 7.
		assert_eq!(
			split_tier_migrations(vec![
				(1, Tier::Fast),
				(2, Tier::Slow),
				(1, Tier::Slow),
				(3, Tier::Fast),
				(2, Tier::Fast),
				(1, Tier::Fast),
				(4, Tier::Slow),
			]),
			(vec![(4, Tier::Slow)], vec![(3, Tier::Fast), (2, Tier::Fast), (1, Tier::Fast)], 3),
		);

		// Promotions the smaller half, 2 of 7.
		assert_eq!(
			split_tier_migrations(vec![
				(1, Tier::Slow),
				(2, Tier::Slow),
				(1, Tier::Fast),
				(3, Tier::Slow),
				(2, Tier::Fast),
				(1, Tier::Slow),
				(4, Tier::Slow),
			]),
			(vec![(3, Tier::Slow), (1, Tier::Slow), (4, Tier::Slow)], vec![(2, Tier::Fast)], 3),
		);
	}

	/// `apply_migration`'s rule on a two-key placement (keys 1 and 2) -- an
	/// entry moves its key to the entry's tier, or declines if the key is
	/// there already -- returning the final placement and each key's copies.
	fn apply<'a>(
		mut placement: [Tier; 2],
		entries: impl IntoIterator<Item = &'a (HashedKey, Tier)>,
	) -> ([Tier; 2], [u32; 2]) {
		let mut copies = [0; 2];

		for &(key, tier) in entries {
			let k = (key - 1) as usize;

			if placement[k] != tier {
				placement[k] = tier;
				copies[k] += 1;
			}
		}

		(placement, copies)
	}

	/// The contract on one drain, checked from its definition rather than
	/// against a second copy of the walk.
	fn check(drain: &Drain) {
		let (demotions, promotions, dropped) = split_tier_migrations(drain.clone());

		assert!(demotions.iter().all(|&(_, tier)| tier == Tier::Slow), "{drain:?}: {demotions:?}");
		assert!(promotions.iter().all(|&(_, tier)| tier == Tier::Fast), "{drain:?}: {promotions:?}");

		for &(key, _) in &demotions {
			assert!(
				!promotions.iter().any(|&(k, _)| k == key),
				"{drain:?}: key {key} is in both halves: {demotions:?} / {promotions:?}",
			);
		}

		// Kept if and only if no later entry for the key names the other
		// tier; each half in drain order, same-tier duplicates included.
		let kept: Drain = drain
			.iter()
			.enumerate()
			.filter(|&(i, &(key, tier))| !drain[i + 1..].iter().any(|&(k, t)| k == key && t != tier))
			.map(|(_, &entry)| entry)
			.collect();

		let kept_in = |tier: Tier| -> Drain {
			kept.iter().copied().filter(|&(_, t)| t == tier).collect()
		};

		assert_eq!(demotions, kept_in(Tier::Slow), "{drain:?}: the demotions");
		assert_eq!(promotions, kept_in(Tier::Fast), "{drain:?}: the promotions");
		assert_eq!(dropped, drain.len() - kept.len(), "{drain:?}: the dropped count");

		for start in [
			[Tier::Slow, Tier::Slow],
			[Tier::Slow, Tier::Fast],
			[Tier::Fast, Tier::Slow],
			[Tier::Fast, Tier::Fast],
		] {
			let (in_order, _) = apply(start, drain);
			let (split, copies) = apply(start, demotions.iter().chain(&promotions));

			for (k, key) in [1, 2].into_iter().enumerate() {
				// Where the key's last entry in drain order puts it.
				let last = drain
					.iter()
					.rev()
					.find(|&&(entry_key, _)| entry_key == key)
					.map_or(start[k], |&(_, tier)| tier);

				assert_eq!(in_order[k], last, "{drain:?} from {start:?}: key {key}, applied in order");
				assert_eq!(
					split[k],
					last,
					"{drain:?} from {start:?}: key {key} ended {:?}, its last entry says {last:?}",
					split[k],
				);
				assert!(
					copies[k] <= 1,
					"{drain:?} from {start:?}: key {key} was copied {} times",
					copies[k],
				);
			}
		}
	}

	/// Every drain of up to five entries over two keys and both tiers --
	/// 1 + 4 + 16 + 64 + 256 + 1,024 = 1,365 of them, one-sided and mixed,
	/// with either half the smaller -- against the contract: the halves hold
	/// only their own tier and share no key; an entry is kept if and only if
	/// no later entry for its key names the other tier, in drain order within
	/// its half; `dropped` counts the rest; and from every starting placement
	/// of the two keys, applying the demotions and then the promotions ends
	/// each key where applying the drain in order does -- its last entry's
	/// tier -- copying it at most once.
	#[test]
	fn every_drain_of_up_to_five_entries_on_two_keys_keeps_the_contract() {
		const ENTRIES: [(HashedKey, Tier); 4] = [
			(1, Tier::Slow),
			(1, Tier::Fast),
			(2, Tier::Slow),
			(2, Tier::Fast),
		];

		let mut drains = 0;

		for len in 0..=5u32 {
			for code in 0..4usize.pow(len) {
				let drain: Drain = (0..len)
					.map(|p| ENTRIES[code / 4usize.pow(p) % 4])
					.collect();

				check(&drain);
				drains += 1;
			}
		}

		assert_eq!(drains, 1_365);
	}

	/// The origin tag survives the split: a tagged drain keeps exactly the
	/// entries -- the same positions -- that the untagged one does, each with
	/// its own tag. So of a stack entry and a corrective for one key in one
	/// drain, the LAST is kept with its tag: every drain of up to four
	/// entries on two keys, over both tags.
	#[test]
	fn the_origin_tag_survives_the_split_on_the_entry_kept() {
		use MigrationOrigin::{Reconcile, Stack};

		assert_eq!(
			split_tier_migrations(vec![(7, Tier::Slow, Stack), (8, Tier::Fast, Stack), (7, Tier::Fast, Reconcile)]),
			(vec![], vec![(8, Tier::Fast, Stack), (7, Tier::Fast, Reconcile)], 1),
			"the stack's demotion, then the reconcile's promotion: the corrective is kept, as one",
		);
		assert_eq!(
			split_tier_migrations(vec![(7, Tier::Fast, Reconcile), (7, Tier::Slow, Stack)]),
			(vec![(7, Tier::Slow, Stack)], vec![], 1),
			"a corrective, then a later decision of the stack's: the decision is kept",
		);

		/// An entry that remembers where it was in its drain.
		#[derive(Clone, Copy)]
		struct Probe(HashedKey, Tier, usize);

		impl MigrationEntry for Probe {
			fn key(&self) -> HashedKey {
				self.0
			}

			fn tier(&self) -> Tier {
				self.1
			}

			fn origin(&self) -> MigrationOrigin {
				Stack
			}
		}

		const ENTRIES: [TaggedMigration; 8] = [
			(1, Tier::Slow, Stack),
			(1, Tier::Fast, Stack),
			(2, Tier::Slow, Stack),
			(2, Tier::Fast, Stack),
			(1, Tier::Slow, Reconcile),
			(1, Tier::Fast, Reconcile),
			(2, Tier::Slow, Reconcile),
			(2, Tier::Fast, Reconcile),
		];

		let mut drains = 0;

		for len in 0..=4u32 {
			for code in 0..8usize.pow(len) {
				let drain: Vec<TaggedMigration> =
					(0..len).map(|p| ENTRIES[code / 8usize.pow(p) % 8]).collect();

				let probes = drain.iter().enumerate().map(|(i, e)| Probe(e.0, e.1, i)).collect();
				let (slow, fast, dropped) = split_tier_migrations::<Probe>(probes);
				let at = |half: Vec<Probe>| half.into_iter().map(|p| drain[p.2]).collect::<Vec<_>>();

				assert_eq!(split_tier_migrations(drain.clone()), (at(slow), at(fast), dropped), "{drain:?}");
				drains += 1;
			}
		}

		assert_eq!(drains, 4_681);
	}
}

/// `polling_delay`, the decision `delay_event_loop` parks on, with the clock
/// supplied rather than waited for.
#[cfg(test)]
mod polling_delay_tests {
	use super::*;

	/// The idle trap: the first pass to see a set after a quiet spell longer
	/// than the recency window must poll SHORT. It used to poll LONG, because
	/// the recency test read only the sets before this pass, and the burst
	/// then waited up to a second for its settle.
	#[test]
	fn the_first_pass_to_see_a_set_after_a_long_idle_polls_short() {
		let last_set = Instant::now();
		let now = last_set + 4 * SET_RECENCY_DURATION;

		assert_eq!(polling_delay(now, Some(last_set), true), SHORT_POLLING_DURATION);
	}

	/// The same trap at start-up: a cache's very first sets.
	#[test]
	fn the_first_pass_to_see_any_set_at_all_polls_short() {
		assert_eq!(polling_delay(Instant::now(), None, true), SHORT_POLLING_DURATION);
	}

	/// Inside the window, with or without a set in this pass, up to and
	/// including its edge.
	#[test]
	fn a_pass_inside_the_recency_window_polls_short() {
		let last_set = Instant::now();

		for elapsed in [Duration::ZERO, SET_RECENCY_DURATION / 2, SET_RECENCY_DURATION] {
			for has_current_set in [false, true] {
				assert_eq!(
					polling_delay(last_set + elapsed, Some(last_set), has_current_set),
					SHORT_POLLING_DURATION,
					"{elapsed:?} after the last set, has_current_set = {has_current_set}",
				);
			}
		}
	}

	/// Only an idle worker -- no set in this pass, none within the window --
	/// polls LONG.
	#[test]
	fn an_idle_pass_with_no_current_set_polls_long() {
		let last_set = Instant::now();

		for elapsed in [SET_RECENCY_DURATION + Duration::from_millis(1), 4 * SET_RECENCY_DURATION] {
			assert_eq!(
				polling_delay(last_set + elapsed, Some(last_set), false),
				LONG_POLLING_DURATION,
				"{elapsed:?} after the last set",
			);
		}

		assert_eq!(polling_delay(Instant::now(), None, false), LONG_POLLING_DURATION);
	}
}

/// `AtomicStatus::kick_policy_worker`, and the idle poll it interrupts,
/// against a real worker thread.
///
/// Gated on `hybrid_cache_common` only for the object-map constructor, as
/// `migration_accounting_tests` is; nothing here is hybrid.
#[cfg(all(test, feature = "hybrid_cache_common"))]
mod policy_worker_kick_tests {
	use super::*;

	use crate::{object::overhead::OverheadManager, status::AtomicStatus};

	/// Polls `done` every 100 us until it holds, failing after `deadline`.
	/// The deadline is a hang detector, not the measurement.
	fn wait_for(what: &str, deadline: Duration, done: impl FnMut() -> bool) {
		super::test_support::wait_for_every(Duration::from_micros(100), what, deadline, done);
	}

	type WorkerHandle = thread::JoinHandle<Result<(), CacheError>>;

	/// A real worker, on its own thread, for a cache that has seen nothing.
	fn spawn_worker() -> (Sender<WorkerEvent>, StatusRef, WorkerHandle) {
		let (tx, rx) = unbounded::<WorkerEvent>();

		let objects: ObjectMapRef<u32, crate::TieredBuffer> = crate::new_hybrid_object_map();

		let status: StatusRef = Arc::new(
			AtomicStatus::new(1_000_000, &[PaperPolicy::LruCompact], PaperPolicy::LruCompact).unwrap(),
		);

		let overhead_manager = Arc::new(OverheadManager::new(&status));

		let worker = PolicyWorker::<u32, crate::TieredBuffer>::new(
			rx,
			objects,
			status.clone(),
			overhead_manager,
		).unwrap();

		(tx, status, register_worker(worker))
	}

	/// The premise both tests rest on, checked (see
	/// `test_support::parked_on_the_long_poll`), the first pass polled every 100
	/// us. Returns the pass count to measure from.
	fn parked_on_the_long_poll(status: &StatusRef) -> u64 {
		super::test_support::parked_on_the_long_poll(status, Duration::from_micros(100))
	}

	/// Stops the worker -- kicked, so the shutdown does not wait out a poll
	/// either -- and checks that it exited cleanly.
	fn shut_down(tx: Sender<WorkerEvent>, status: &StatusRef, handle: WorkerHandle) {
		tx.send(WorkerEvent::Shutdown).unwrap();
		status.kick_policy_worker();

		assert!(
			handle.join().expect("the worker thread panicked").is_ok(),
			"the worker returned an error",
		);
	}

	/// A worker parked on the LONG poll -- idle, no set ever seen -- runs a
	/// pass as soon as it is kicked, not when its second is up.
	///
	/// Not timing-fragile in the direction that matters. That the worker is
	/// parked is checked first: it ran no pass for 100 ms after its first. If
	/// this thread is then descheduled and the worker is somehow not parked
	/// when the kick lands, the kick leaves an unpark token and the park
	/// returns at once, which is FASTER. The bound is 200 ms against a 1 s
	/// poll, so what fails it is a worker that slept through the kick, not a
	/// slow scheduler.
	///
	/// The printed `KICK_LATENCY` is an UPPER bound set by this test's own
	/// 100 us poll of the pass counter (a sleep, which overshoots), not a
	/// measurement of the unpark.
	#[test]
	fn a_kick_wakes_a_worker_parked_on_the_long_poll() {
		let (tx, status, handle) = spawn_worker();

		let passes = parked_on_the_long_poll(&status);
		let kicked = Instant::now();

		status.kick_policy_worker();

		wait_for("a pass after the kick", Duration::from_secs(10), || {
			status.policy_worker_passes() > passes
		});

		let latency = kicked.elapsed();

		println!("KICK_LATENCY {latency:?} (an upper bound: the pass counter is polled every 100 us)");

		shut_down(tx, &status, handle);

		assert!(
			latency < Duration::from_millis(200),
			"the kicked worker took {latency:?} to run a pass: it slept through the \
			 kick to the end of its {LONG_POLLING_DURATION:?} poll",
		);
	}

	/// The idle fix's WIRING, which `polling_delay_tests` cannot see: `run`
	/// must hand `delay_event_loop` the sets THIS pass handled, and
	/// `delay_event_loop` must poll on them.
	///
	/// A worker idle on the LONG poll is given a set and kicked. The pass the
	/// kick starts handles the set and must choose the SHORT poll, so the
	/// pass after it follows within milliseconds: two passes, well inside
	/// 200 ms of the kick. Choosing LONG there -- what the worker did before
	/// the decision counted the current pass -- puts the second pass a whole
	/// poll later.
	#[test]
	fn the_pass_that_handles_the_first_set_after_an_idle_spell_polls_short() {
		let (tx, status, handle) = spawn_worker();

		let passes = parked_on_the_long_poll(&status);

		// Queued BEFORE the kick, so the pass the kick starts takes it.
		tx.send(WorkerEvent::Set(1, 64, 0, None, None, Tier::Fast, 0, Placement::Normal)).unwrap();

		let kicked = Instant::now();

		status.kick_policy_worker();

		// Timed separately, so a failure names its cause: the first pass is
		// the kick's (`a_kick_wakes_a_worker_parked_on_the_long_poll`), the
		// second is the poll the set's pass chose.
		wait_for("a pass after the kick", Duration::from_secs(10), || {
			status.policy_worker_passes() > passes
		});

		let first = kicked.elapsed();

		wait_for("a second pass after the kick", Duration::from_secs(10), || {
			status.policy_worker_passes() >= passes + 2
		});

		let second = kicked.elapsed();

		shut_down(tx, &status, handle);

		assert!(
			first < Duration::from_millis(200),
			"the kicked worker took {first:?} to run the pass that handles the set: it \
			 slept through the kick",
		);
		assert!(
			second < Duration::from_millis(200),
			"the pass after the one that handled the set came {second:?} after the kick: \
			 that pass parked on the {LONG_POLLING_DURATION:?} poll",
		);
	}
}


/// The capacity-eviction watermark (`eviction_watermarks`), against the real
/// `apply_evictions` loop.
///
/// Gated on `hybrid_cache_common` for the same reason
/// `migration_accounting_tests` is -- the object-map constructor these build
/// on lives behind it -- but nothing here is hybrid. The stack is a plain
/// `Lru` one: the policy `init_policy_stack` builds under every feature
/// combination, and the one whose `needs_capacity_eviction` is always
/// `false`, so the capacity cases below isolate the `over_max_size`
/// condition. The one case that does need the other condition brings its own
/// stack.
#[cfg(all(test, feature = "hybrid_cache_common"))]
mod capacity_watermark_tests {
	use super::*;

	use super::eviction_watermarks::{DEFAULT_HIGH, Watermarks, clamped_low, resolve};

	use crate::{
		object::Object,
		object::overhead::{OverheadManager, get_policy_overhead},
		status::AtomicStatus,
	};

	/// The cache SHAPE under test. Never `Box<[u8]>`: that is a
	/// feature-dependent alias, and since v5 `V` is a zero-sized marker
	/// rather than the value type -- every value is a `TieredValue`.
	type TestBuffer = crate::TieredBuffer;

	const TEST_POLICY: PaperPolicy = PaperPolicy::LruCompact;
	const VALUE_BYTES: usize = 16;

	/// Cap the status is constructed with, replaced by `make_worker` as soon
	/// as it can measure one object -- see there.
	const PLACEHOLDER_MAX_SIZE: CacheSize = 1_000_000;

	/// What one test object actually costs `used_size`: its `base_size` plus
	/// the per-object policy overhead `used_size` adds on top of every object
	/// it counts. Measured rather than hardcoded, because both terms are
	/// tuned constants elsewhere in the tree and have moved before.
	fn per_object_size(overhead_manager: &OverheadManagerRef) -> CacheSize {
		let probe = Object::<u32, TestBuffer>::new(0u32, &vec![0u8; VALUE_BYTES], None);
		(overhead_manager.base_size(&probe) + get_policy_overhead(&TEST_POLICY)) as CacheSize
	}

	fn used(status: &StatusRef) -> CacheSize {
		status.used_size(&TEST_POLICY)
	}

	/// Builds a worker whose cap is exactly `objects_at_max` objects' worth of
	/// accounted bytes, so every threshold below is an exact object count
	/// instead of a rounded byte figure that could hide an off-by-one
	/// settling point.
	///
	/// The cap can only be sized once an `OverheadManager` exists to measure
	/// an object with, and that needs a status that already carries a cap --
	/// hence the placeholder, then `set_max_size`. Nothing goes stale:
	/// `apply_evictions` reads `max_size()` on entry, and `LruCompactStack` ignores
	/// `resize` altogether.
	fn make_worker(objects_at_max: u64) -> (
		PolicyWorker<u32, TestBuffer>,
		ObjectMapRef<u32, TestBuffer>,
		StatusRef,
		OverheadManagerRef,
	) {
		let (_tx, rx) = unbounded::<WorkerEvent>();

		let objects: ObjectMapRef<u32, TestBuffer> = crate::new_hybrid_object_map();

		let status = Arc::new(
			AtomicStatus::new(PLACEHOLDER_MAX_SIZE, &[TEST_POLICY], TEST_POLICY).unwrap(),
		);

		let overhead_manager = Arc::new(OverheadManager::new(&status));

		status.set_max_size(objects_at_max * per_object_size(&overhead_manager));

		let worker = PolicyWorker::<u32, TestBuffer>::new(
			rx,
			objects.clone(),
			status.clone(),
			overhead_manager.clone(),
		).unwrap();

		(worker, objects, status, overhead_manager)
	}

	/// Mirrors what `PaperCache::set()` does to shared state before calling
	/// `handle_set`, exactly as the other test modules in this file do, so
	/// `status.used_size()` and the policy stack's own bookkeeping agree.
	fn insert(
		objects: &ObjectMapRef<u32, TestBuffer>,
		status: &StatusRef,
		overhead_manager: &OverheadManagerRef,
		worker: &mut PolicyWorker<u32, TestBuffer>,
		key: HashedKey,
	) {
		let object = Object::new(key as u32, &vec![0u8; VALUE_BYTES], None);
		let base_size = overhead_manager.base_size(&object);
		let dram_resident = overhead_manager.dram_resident_size(&object);
		let built = object.value().tier();

		objects.insert(key, object);
		status.update_base_used_size(base_size as i64);
		status.incr_num_objects();
		worker.handle_set(key, base_size, dram_resident, built, None, 0, Placement::Normal);
	}

	fn fill(
		objects: &ObjectMapRef<u32, TestBuffer>,
		status: &StatusRef,
		overhead_manager: &OverheadManagerRef,
		worker: &mut PolicyWorker<u32, TestBuffer>,
		keys: std::ops::RangeInclusive<HashedKey>,
	) {
		for key in keys {
			insert(objects, status, overhead_manager, worker, key);
		}
	}

	/// E1: the default is ONE threshold at 98% of `max_size`, the floor of
	/// the product in bytes, for the arming level and the drain target alike.
	#[test]
	fn the_default_is_one_threshold_at_98_percent_of_max_size() {
		assert_eq!(DEFAULT_HIGH, 0.98);

		let (high, low) = resolve(None, None);
		assert_eq!((high, low), (DEFAULT_HIGH, DEFAULT_HIGH), "one threshold, not a band");

		let defaults = Watermarks::new(high, low);

		for (max_size, threshold) in [(100u64, 98u64), (1_000, 980), (40, 39), (1 << 30, 1_052_266_987)] {
			assert_eq!(defaults.bytes(max_size), (threshold, threshold), "max_size {max_size}");
		}
	}

	/// The override back to the cap is exact: `1.0` is `max_size` itself at
	/// every cache size, not a threshold that agrees with it up to a rounding
	/// step -- including caps past f64's exact-integer range, where a
	/// `u64 -> f64 -> u64` round trip loses the low bits and a threshold a
	/// single byte off `max_size` is a silent change in eviction depth.
	#[test]
	fn a_watermark_of_one_is_exactly_max_size_at_every_cache_size() {
		let at_the_cap = Watermarks::new(1.0, 1.0);

		for max_size in [0u64, 1, 1_000, (1u64 << 53) + 1, u64::MAX] {
			assert_eq!(at_the_cap.bytes(max_size), (max_size, max_size));
		}
	}

	/// What the environment resolves to. An unset drain level follows the
	/// arming level, as it did before E1 (when the default of 1.0 was clamped
	/// down to whatever the arming level was), so `EVICTION_HIGH_WATERMARK`
	/// alone is still a single threshold -- `1.0` is the pre-E1 loop --
	/// and only a drain level BELOW the arming level makes a band.
	#[test]
	fn an_unset_drain_level_follows_the_arming_level() {
		assert_eq!(resolve(None, None), (DEFAULT_HIGH, DEFAULT_HIGH));
		assert_eq!(resolve(Some(1.0), None), (1.0, 1.0));
		assert_eq!(resolve(Some(0.9), None), (0.9, 0.9));

		// A band, when asked for.
		assert_eq!(resolve(Some(0.75), Some(0.5)), (0.75, 0.5));
		assert_eq!(resolve(None, Some(0.5)), (DEFAULT_HIGH, 0.5));

		// A drain level above the arming level is clamped to it.
		assert_eq!(resolve(None, Some(1.0)), (DEFAULT_HIGH, DEFAULT_HIGH));
		assert_eq!(resolve(Some(0.5), Some(0.75)), (0.5, 0.5));
	}

	/// The whole default contract, for a worker whose cap is 200 objects of
	/// `per_object` accounted bytes and whose objects `set_one` adds one at a
	/// time: nothing is evicted while the cache is at or under 98% of
	/// `max_size`; the first object over it -- one the pre-E1 loop would have
	/// kept, it is still inside the cap -- costs exactly one eviction; every
	/// set after that costs exactly one more (continuous, one object at a
	/// time); and a burst of sets between two passes is drained in one pass to
	/// the same 98%, no lower.
	fn assert_default_holds_the_cache_at_98_percent<K>(
		worker: &mut PolicyWorker<K, crate::TieredBuffer>,
		status: &StatusRef,
		objects: &ObjectMapRef<K, crate::TieredBuffer>,
		per_object: CacheSize,
		policy: PaperPolicy,
		mut set_one: impl FnMut(&mut PolicyWorker<K, crate::TieredBuffer>, HashedKey),
	)
	where
		K: 'static + Eq + Clone + typesize::TypeSize + Send + Sync,
	{
		let max_size = status.max_size();
		let threshold = max_size / 100 * 98;

		// The wiring half: a worker built with neither var set carries the
		// defaults. Skipped rather than failed when the run itself exports an
		// override, which is a deliberate configuration and not a regression.
		if std::env::var("EVICTION_HIGH_WATERMARK").is_err()
			&& std::env::var("EVICTION_LOW_WATERMARK").is_err()
		{
			assert_eq!(worker.eviction_watermarks, Watermarks::new(DEFAULT_HIGH, DEFAULT_HIGH));
		}

		// Pinned so the case still tests the default under such a run.
		worker.eviction_watermarks = Watermarks::new(DEFAULT_HIGH, DEFAULT_HIGH);
		worker.evicted = Some(Vec::new());

		assert_eq!(worker.eviction_watermarks.bytes(max_size), (threshold, threshold));

		// The most objects that fit under the threshold; two more fit the cap.
		let fits = threshold / per_object;
		assert_eq!(fits, 196, "{policy}");
		assert_eq!(max_size / per_object, 200, "{policy}");

		for key in 1..=fits {
			set_one(worker, key);
		}

		worker.apply_evictions().unwrap();

		assert_eq!(status.used_size(&policy), fits * per_object, "{policy}: nothing under 98% is evicted");
		assert_eq!(worker.evicted.as_ref().unwrap().len(), 0);

		// S8: the passes the threshold armed, and what they took (objects, and
		// accounted bytes -- what `used_size` charged for them).
		let capacity = |status: &StatusRef| {
			let stats = status.hybrid_stats();

			(stats.capacity_passes, stats.capacity_pass_evictions, stats.capacity_pass_bytes)
		};

		assert_eq!(capacity(status), (0, 0, 0), "{policy}: no pass armed under 98%");

		set_one(worker, fits + 1);
		assert!(status.used_size(&policy) <= max_size, "{policy}: the cache is still inside its cap");
		assert!(status.used_size(&policy) > threshold, "{policy}: and over 98% of it");

		worker.apply_evictions().unwrap();

		assert_eq!(status.used_size(&policy), fits * per_object, "{policy}: back at 98%, not below it");
		assert_eq!(worker.evicted.as_ref().unwrap().len(), 1, "{policy}: one object, not a batch");
		assert_eq!(objects.len() as u64, fits);
		assert_eq!(capacity(status), (1, 1, per_object), "{policy}: the first object over 98% armed one pass");

		for key in fits + 2..=fits + 6 {
			set_one(worker, key);
			worker.apply_evictions().unwrap();
		}

		assert_eq!(worker.evicted.as_ref().unwrap().len(), 6, "{policy}: one eviction per set");
		assert_eq!(status.used_size(&policy), fits * per_object);

		for key in fits + 7..=fits + 16 {
			set_one(worker, key);
		}

		assert!(status.used_size(&policy) > max_size, "{policy}: the burst went past the cap");

		worker.apply_evictions().unwrap();

		assert_eq!(worker.evicted.as_ref().unwrap().len(), 16, "{policy}: exactly the excess");
		assert_eq!(status.used_size(&policy), fits * per_object, "{policy}: the burst drains to 98%, no lower");
		assert_eq!(objects.len() as u64, fits);

		// One pass per set that found the cache over it (the first, five more,
		// and the burst's one), each taking what it should.
		assert_eq!(capacity(status), (7, 16, 16 * per_object), "{policy}: 7 passes took the 16 objects");
	}

	/// E1 on a FLAT stack, in this build's store: a cache holds 98% of
	/// `max_size`, not `max_size`.
	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn a_flat_cache_is_held_at_98_percent_of_max_size() {
		let (mut worker, objects, status, overhead_manager) = make_worker(200);
		let per_object = per_object_size(&overhead_manager);

		let (objs, stat, over) = (objects.clone(), status.clone(), overhead_manager.clone());

		assert_default_holds_the_cache_at_98_percent(
			&mut worker,
			&status,
			&objects,
			per_object,
			TEST_POLICY,
			|worker, key| insert(&objs, &stat, &over, worker, key),
		);
	}

	/// E1 on a TIERED stack (LRU hybrid, a 16 KiB fast tier under a cap of 200
	/// objects), in this build's store: the same contract at the same
	/// operating point as the flat cache.
	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn a_tiered_cache_is_held_at_98_percent_of_max_size() {
		use super::reconcile_tests::{FAST, LEN, fill as fill_tiered};
		use super::test_support::tiered_worker;

		const POLICY: PaperPolicy = PaperPolicy::LruCompactHybrid;

		// A migrating test: it runs under the migrating tests' lock (see
		// `migration_test_lock`).
		let _serialised = migration_test_lock::lock();

		// One object's accounted bytes, measured on a worker of its own.
		let probe_objects: ObjectMapRef<u64, crate::TieredBuffer> = crate::new_hybrid_object_map();
		let (mut probe, probe_status, _) = tiered_worker(probe_objects.clone(), 1 << 30, POLICY, true, false);

		fill_tiered(&mut probe, &probe_objects, 1..=1, LEN);

		let per_object = probe_status.used_size(&POLICY);
		assert!(per_object > LEN as CacheSize);

		let objects: ObjectMapRef<u64, crate::TieredBuffer> = crate::new_hybrid_object_map();
		let (mut worker, status, _) = tiered_worker(objects.clone(), 200 * per_object, POLICY, true, false);

		worker.handle_resize_fast_tier(FAST);
		worker.apply_tier_migrations();

		let objs = objects.clone();

		assert_default_holds_the_cache_at_98_percent(
			&mut worker,
			&status,
			&objects,
			per_object,
			POLICY,
			|worker, key| fill_tiered(worker, &objs, key..=key, LEN),
		);
	}

	/// The default follows a runtime `resize`: the threshold is read against
	/// the cache's CURRENT `max_size` on every pass.
	#[test]
	fn the_default_threshold_moves_with_a_resize() {
		let (mut worker, objects, status, overhead_manager) = make_worker(16);
		let per_object = per_object_size(&overhead_manager);

		worker.eviction_watermarks = Watermarks::new(DEFAULT_HIGH, DEFAULT_HIGH);

		fill(&objects, &status, &overhead_manager, &mut worker, 1..=12);
		worker.apply_evictions().unwrap();
		assert_eq!(objects.len() as u64, 12, "12 objects are under 98% of 16");

		// 0.98 x 8 objects is 7.84: seven fit.
		status.set_max_size(8 * per_object);
		worker.apply_evictions().unwrap();

		assert_eq!(used(&status), 7 * per_object);
		assert_eq!(objects.len() as u64, 7);
	}

	/// The override back to the cap (`EVICTION_HIGH_WATERMARK=1.0`) is the
	/// pre-E1 loop, object for object: settled at exactly `max_size`, not one
	/// object under it. This is what the two 1.0/1.0 default tests asserted
	/// before E1, with the pair now pinned instead of defaulted.
	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn pinned_to_the_cap_the_loop_settles_at_exactly_max_size() {
		let (mut worker, objects, status, overhead_manager) = make_worker(16);
		let per_object = per_object_size(&overhead_manager);
		let max_size = status.max_size();

		worker.eviction_watermarks = Watermarks::new(1.0, 1.0);
		assert_eq!(worker.eviction_watermarks.bytes(max_size), (max_size, max_size));

		fill(&objects, &status, &overhead_manager, &mut worker, 1..=18);
		assert_eq!(used(&status), 18 * per_object);

		worker.apply_evictions().unwrap();

		assert_eq!(used(&status), max_size);
		assert_eq!(used(&status), 16 * per_object);
		assert_eq!(objects.len() as u64, 16);

		// One pass armed past the cap, taking the two objects over it.
		let stats = status.hybrid_stats();

		assert_eq!(
			(stats.capacity_passes, stats.capacity_pass_evictions, stats.capacity_pass_bytes),
			(1, 2, 2 * per_object),
		);
	}

	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn a_triggered_pass_drains_past_max_size_and_does_not_rearm_under_the_high_mark() {
		let (mut worker, objects, status, overhead_manager) = make_worker(16);
		let per_object = per_object_size(&overhead_manager);
		let max_size = status.max_size();

		// 0.75 and 0.5 are exact in binary floating point, so the marks are
		// exactly 12 and 8 objects' worth and no rounding step can hide an
		// off-by-one settling point.
		worker.eviction_watermarks = Watermarks::new(0.75, 0.5);
		assert_eq!(
			worker.eviction_watermarks.bytes(max_size),
			(12 * per_object, 8 * per_object),
		);

		fill(&objects, &status, &overhead_manager, &mut worker, 1..=18);
		assert!(used(&status) > max_size);

		worker.apply_evictions().unwrap();

		// One pass, and it went well past the default's 15 objects (98% of 16)
		// -- a single-threshold loop would have stopped there.
		assert_eq!(used(&status), 8 * per_object);
		assert_eq!(objects.len() as u64, 8);
		assert!(used(&status) < max_size);

		// One capacity pass, which took the ten objects from 18 down to 8.
		let stats = status.hybrid_stats();

		assert_eq!(
			(stats.capacity_passes, stats.capacity_pass_evictions, stats.capacity_pass_bytes),
			(1, 10, 10 * per_object),
		);

		// Back up to 11 objects: above the drain target, below the trigger.
		fill(&objects, &status, &overhead_manager, &mut worker, 19..=21);
		worker.apply_evictions().unwrap();

		// Nothing evicted at all. A pass that re-armed anywhere under the high
		// mark would drain to 8 again on every set, which is the batch-of-one
		// behaviour the watermark exists to get rid of.
		assert_eq!(used(&status), 11 * per_object);
		assert_eq!(objects.len() as u64, 11);
		assert_eq!(status.hybrid_stats().capacity_passes, 1, "and no pass armed for it");
	}

	#[test]
	fn an_inverted_watermark_pair_is_clamped_to_the_high_mark() {
		assert_eq!(clamped_low(0.75, 0.875), 0.75);
		assert_eq!(clamped_low(0.75, 0.5), 0.5);

		let (mut worker, objects, status, overhead_manager) = make_worker(16);
		let per_object = per_object_size(&overhead_manager);
		let max_size = status.max_size();

		// `low > high`. Unclamped, a pass would arm at 12 objects' worth and
		// find itself already under a 14-objects'-worth drain target: it would
		// evict nothing and leave the cache parked above the high mark with no
		// way back down.
		worker.eviction_watermarks = Watermarks::new(0.75, 0.875);
		assert_eq!(
			worker.eviction_watermarks.bytes(max_size),
			(12 * per_object, 12 * per_object),
		);

		fill(&objects, &status, &overhead_manager, &mut worker, 1..=18);

		worker.apply_evictions().unwrap();

		assert_eq!(used(&status), 12 * per_object);
		assert_eq!(objects.len() as u64, 12);
	}

	#[test]
	fn an_internal_capacity_eviction_is_not_extended_to_the_low_watermark() {
		let (mut worker, objects, status, overhead_manager) = make_worker(16);
		let per_object = per_object_size(&overhead_manager);

		// Marks that would drain to 8 objects' worth if the internal condition
		// were ever allowed to arm them.
		worker.eviction_watermarks = Watermarks::new(0.75, 0.5);
		worker.policy_stack = Box::new(super::test_support::FakeStack::over_budget(2));

		fill(&objects, &status, &overhead_manager, &mut worker, 1..=4);

		// The merged store evicts only what its policy worker has linked
		// (`take_evict`), and the stub stands in for that worker's handle:
		// link what the stub was given, as the handle's `insert_set` would.
		#[cfg(feature = "merged_object_store")]
		for key in 1..=4 {
			objects.worker_set(
				key,
				0,
				crate::worker::SetEvent::Fresh,
				&mut crate::merged_store::MigrationLog::default(),
			);
		}

		worker.apply_evictions().unwrap();

		// Four objects is far below even the low mark, so the capacity
		// condition never fires: the stack drains to its own budget and stops
		// there, instead of being pulled all the way down to `low * max_size`
		// by a watermark that has nothing to say about its sub-structure.
		assert_eq!(objects.len() as u64, 2);
		assert_eq!(used(&status), 2 * per_object);

		// S8: and it was not a capacity pass -- the threshold armed nothing.
		let stats = status.hybrid_stats();

		assert_eq!((stats.capacity_passes, stats.capacity_pass_evictions, stats.capacity_pass_bytes), (0, 0, 0));
	}

	/// S8: the capacity-pass counters are reset by a wipe with the other
	/// counters (`clear`), like `evictions`, and start again from zero.
	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn a_wipe_resets_the_capacity_pass_counters() {
		let (mut worker, objects, status, overhead_manager) = make_worker(16);

		worker.eviction_watermarks = Watermarks::new(DEFAULT_HIGH, DEFAULT_HIGH);

		fill(&objects, &status, &overhead_manager, &mut worker, 1..=18);
		worker.apply_evictions().unwrap();

		assert_eq!(status.hybrid_stats().capacity_passes, 1);
		assert!(status.hybrid_stats().capacity_pass_evictions > 0 && status.hybrid_stats().capacity_pass_bytes > 0);

		status.clear(crate::status::Cleared::default());

		let stats = status.hybrid_stats();

		assert_eq!((stats.capacity_passes, stats.capacity_pass_evictions, stats.capacity_pass_bytes), (0, 0, 0));
	}
}

/// PHYS_FAST through the transient states T9's quiescent checks cannot see: a
/// migration parked between building its copy and swapping it in (the
/// `migration_queue::after_copy` rendezvous), and a reader's snapshot of a
/// value that is then overwritten. P counts ALLOCATIONS, so in both it must
/// count every live fast copy -- published or not, installed or superseded
/// -- and drop each one exactly when its last handle does.
///
/// P is PROCESS-GLOBAL, and this binary runs every lib test on parallel
/// threads, many of them building fast values, so an exact assertion on P
/// here would race all of them. Each test therefore re-runs ITSELF, alone,
/// in a child copy of this test binary (`--exact`, with
/// `PAPER_PHYS_TRANSIENT_CHILD=1` telling the child to run the body instead
/// of spawning again), where nothing else builds a value; the parent passes
/// only if the child ran exactly that one test and it passed. The rendezvous
/// is a `cfg(test)` hook inside the lib, which is why these cannot move to a
/// binary of their own the way T9 did.
#[cfg(all(test, feature = "hybrid_cache_common"))]
mod phys_transient_tests {
	use std::time::Duration;

	use super::*;
	use super::migration_queue::{after_copy, apply_migration};
	use crate::object::Object;
	// The merged store answers these calls with inherent methods.
	#[cfg(not(feature = "merged_object_store"))]
	use crate::object_store::ObjectStore;
	use crate::{phys, TieredValue};

	const CHILD: &str = "PAPER_PHYS_TRANSIENT_CHILD";

	type Objects = ObjectMapRef<u32, crate::TieredBuffer>;

	/// Runs `body` in a child process in which `test` is the only test.
	fn alone(test: &str, body: impl FnOnce()) {
		if std::env::var_os(CHILD).is_some_and(|value| value == "1") {
			body();
			return;
		}

		// libtest names a test by its path without the crate.
		let (_, module) = module_path!().split_once("::").expect("a module path");
		let name = format!("{module}::{test}");

		let out = std::process::Command::new(std::env::current_exe().expect("this test binary"))
			.args([name.as_str(), "--exact", "--test-threads=1"])
			.env(CHILD, "1")
			.output()
			.expect("could not re-run this test binary");

		let stdout = String::from_utf8_lossy(&out.stdout);
		let stderr = String::from_utf8_lossy(&out.stderr);

		assert!(
			out.status.success() && stdout.contains("test result: ok. 1 passed;"),
			"{name}, run alone in a child process ({}):\n--- stdout\n{stdout}\n--- stderr\n{stderr}",
			out.status,
		);
	}

	/// P, relative to `p0`.
	fn p(p0: i64) -> i64 {
		phys::fast_bytes_signed() - p0
	}

	fn charge(len: usize) -> i64 {
		phys::value_charge::<u32>(len as u32) as i64
	}

	fn tier_of(objects: &Objects, key: HashedKey) -> Tier {
		objects.get_ref(&key).unwrap().value().tier()
	}

	/// Starts `apply_migration(key -> tier)` on a thread of its own and
	/// returns once it is parked after building its copy, before the swap.
	fn park(
		objects: &Objects,
		key: HashedKey,
		tier: Tier,
	) -> (std::thread::JoinHandle<bool>, crossbeam_channel::Sender<()>) {
		let (entered, release) = after_copy::arm(key);
		let migrating = objects.clone();
		let migration = std::thread::spawn(move || apply_migration(&migrating, key, tier, &migstats::Stats::default()));

		entered
			.recv_timeout(Duration::from_secs(10))
			.expect("the migration never reached the post-copy park point");

		(migration, release)
	}

	/// Three migrations, each parked after its copy is built:
	///
	///   1. a promotion, applied: its DRAM copy is counted before it is
	///      published, while the map still holds the CXL original, and stays
	///      the one counted copy after the swap;
	///   2. a promotion superseded by a set while parked: the parked DRAM copy
	///      and the set's DRAM value are BOTH counted, and the copy is
	///      refunded when the consumer drops it unpublished;
	///   3. a demotion: its DRAM original stays counted until the swap drops
	///      it.
	#[test]
	fn a_parked_migration_keeps_every_live_fast_copy_counted() {
		alone("a_parked_migration_keeps_every_live_fast_copy_counted", || {
			const PROMOTED: HashedKey = 0x0001_F457;
			const SUPERSEDED: HashedKey = 0x0002_F457;
			const DEMOTED: HashedKey = 0x0003_F457;
			// Distinct size classes, so a copy charged at the wrong size or
			// refunded for the wrong value cannot cancel out.
			const LEN: usize = 3_000;
			const SET_LEN: usize = 5_000;
			const DEMOTED_LEN: usize = 9_000;

			let objects: Objects = crate::new_hybrid_object_map();
			let p0 = phys::fast_bytes_signed();

			// 1. A promotion, applied.
			objects.insert(PROMOTED, Object::new_in(PROMOTED as u32, &[0x11; LEN], Tier::Slow, None));
			assert_eq!(p(p0), 0, "a CXL value charges nothing");

			let (migration, release) = park(&objects, PROMOTED, Tier::Fast);
			assert_eq!(tier_of(&objects, PROMOTED), Tier::Slow, "parked before the swap");
			assert_eq!(p(p0), charge(LEN), "P counts the promotion's DRAM copy before it is published");

			release.send(()).unwrap();
			assert!(migration.join().unwrap(), "the promotion was applied");
			assert_eq!(tier_of(&objects, PROMOTED), Tier::Fast);
			assert_eq!(p(p0), charge(LEN), "one DRAM copy, now the installed one; the CXL original's free is not P's");

			let base = p(p0);

			// 2. A promotion superseded by a set while it is parked.
			objects.insert(SUPERSEDED, Object::new_in(SUPERSEDED as u32, &[0x22; LEN], Tier::Slow, None));
			assert_eq!(p(p0), base);

			let (migration, release) = park(&objects, SUPERSEDED, Tier::Fast);
			assert_eq!(p(p0), base + charge(LEN), "the parked copy");

			// What `set` does with a key it overwrites: install the new value
			// under the write guard and drop the displaced handle.
			let fresh = TieredValue::new_fast(SUPERSEDED as u32, &[0x33; SET_LEN], None);
			drop(objects.get_mut_ref(&SUPERSEDED).unwrap().set_data(fresh));
			assert_eq!(
				p(p0),
				base + charge(LEN) + charge(SET_LEN),
				"BOTH DRAM copies are counted: the parked promotion's and the set's",
			);

			release.send(()).unwrap();
			assert!(!migration.join().unwrap(), "the set superseded the promotion");
			assert_eq!(
				p(p0),
				base + charge(SET_LEN),
				"the superseded copy was refunded when the consumer dropped it unpublished",
			);

			let base = p(p0);

			// 3. A demotion.
			objects.insert(DEMOTED, Object::new_in(DEMOTED as u32, &[0x44; DEMOTED_LEN], Tier::Fast, None));
			assert_eq!(p(p0), base + charge(DEMOTED_LEN));

			let (migration, release) = park(&objects, DEMOTED, Tier::Slow);
			assert_eq!(tier_of(&objects, DEMOTED), Tier::Fast, "parked before the swap");
			assert_eq!(
				p(p0),
				base + charge(DEMOTED_LEN),
				"a demotion's DRAM original stays counted while its CXL copy is built",
			);

			release.send(()).unwrap();
			assert!(migration.join().unwrap(), "the demotion was applied");
			assert_eq!(tier_of(&objects, DEMOTED), Tier::Slow);
			assert_eq!(p(p0), base, "the swap dropped the DRAM original");

			drop(objects);
			assert_eq!(p(p0), 0, "every fast allocation was refunded");
		});
	}

	/// What `get` does: lift a strong handle out under the shard guard, then
	/// copy with no guard held. A set that overwrites the key meanwhile
	/// displaces the value, but the snapshot keeps it allocated -- and P
	/// counted -- until the reader lets go.
	#[test]
	fn a_readers_snapshot_keeps_an_overwritten_fast_value_counted() {
		alone("a_readers_snapshot_keeps_an_overwritten_fast_value_counted", || {
			const KEY: HashedKey = 0x0004_F457;
			const OLD_LEN: usize = 3_000;
			const NEW_LEN: usize = 5_000;

			let objects: Objects = crate::new_hybrid_object_map();
			let p0 = phys::fast_bytes_signed();

			objects.insert(KEY, Object::new_in(KEY as u32, &[0x55; OLD_LEN], Tier::Fast, None));
			assert_eq!(p(p0), charge(OLD_LEN));

			let snapshot = objects.get_ref(&KEY).map(|object| object.snapshot()).unwrap();

			let fresh = TieredValue::new_fast(KEY as u32, &[0x66; NEW_LEN], None);
			drop(objects.get_mut_ref(&KEY).unwrap().set_data(fresh));
			assert_eq!(
				p(p0),
				charge(OLD_LEN) + charge(NEW_LEN),
				"the reader's snapshot keeps the overwritten value counted",
			);

			assert_eq!(snapshot.bytes(), &[0x55; OLD_LEN][..], "the reader still copies the old bytes");
			drop(snapshot);
			assert_eq!(p(p0), charge(NEW_LEN), "the snapshot was the last handle: its drop refunded it");

			drop(objects);
			assert_eq!(p(p0), 0);
		});
	}
}


/// The reconcile and the heal (backpressure plan S3; see `Observed`), the
/// new-key rule and the heal rule, the correctives' own counters, and the
/// placement audit, driven through the worker the way its event loop drives
/// it -- `handle_set` / `handle_get`, then the drain -- over the build's own
/// store: the split stacks in the DashMap builds, the merged
/// store in the merged builds, with orders both implement (LRU, FIFO, LFU);
/// 2Q, which only the split store implements, in the split builds.
///
/// `drain_and_apply` hands back the drain it applied, tagged, so a test can
/// require EXACTLY one entry for a key -- not merely a right final placement,
/// which a duplicate would reach too -- and tell a corrective from a stack
/// decision.
///
/// The races are made deterministic with `migration_queue::after_copy`: a
/// migration is parked after its copy is built and before its swap. Either
/// the worker's apply -- which flushes the queue in test builds -- runs on a
/// thread of its own meanwhile, so the test thread can play the client, or
/// the test turns the flush off (`test_flush`) and drives the worker on while
/// a consumer is parked (`park`), which is how a stale entry is kept queued
/// across the events that make it stale. A test that needs a consumer is
/// SKIPPED -- loudly, and only when `MIGRATION_QUEUE_THREADS` is 0 -- where
/// migrations apply inline (`queue_or_skip`).
// Helpers the test modules below share: child processes, one per test or per policy.
#[cfg(all(test, any(feature = "hybrid_cache_common", feature = "merged_object_store")))]
mod test_support;

// Backpressure plan S4: the merged store's policy work on the policy worker,
// and the uniform differential (T14) over both stores.
#[cfg(all(test, feature = "hybrid_cache_common"))]
mod s4_tests;

// Backpressure plan S5, commit B1: the admission path -- the size checks, the
// metadata cap, structural slow placement, every settle on eff, the kick.
#[cfg(all(test, feature = "hybrid_cache_common"))]
mod s5_tests;

// Backpressure plan S5, commit B2: the byte gate, through real tiered caches,
// each test alone in a child process.
#[cfg(all(test, feature = "hybrid_cache_common"))]
mod s5_gate_tests;

// Backpressure plan S8: the migration statistics, per cache.
#[cfg(all(test, feature = "hybrid_cache_common"))]
mod s8_tests;

// Backpressure plan S9 (T16): the library half of the server's SET permit --
// reserve, fill in place, commit; abandoning a set; the deadline; the live-setter
// count. Each test that reads P alone in a child process.
#[cfg(all(test, feature = "hybrid_cache_common"))]
mod s9_tests;

// The promotion gate (`gate::PromotionGate`): the consumers' P check, the
// worker's retry of what they declined. Each test alone in a child process.
#[cfg(all(test, feature = "hybrid_cache_common"))]
mod promogate_tests;

// The borrowed-key API (`crate::key_bytes`): the `*_borrowed` methods, which take
// the key of a byte-string cache as `&[u8]`. Each test that reads P alone in a
// child process. Needs the flat caches (`key_value_pmem` or `all_dram`) as well.
#[cfg(all(test, feature = "hybrid_cache_common", any(feature = "key_value_pmem", feature = "all_dram")))]
mod borrowed_key_tests;

// M counts the heap bytes behind a byte-string key (`meta::DramMetadata::keys`).
#[cfg(all(test, feature = "hybrid_cache_common"))]
mod key_heap_tests;

// S4's follow-ups: a flat cache over the merged store through a real worker,
// reaper and wipe -- in every merged build, the flat-merged one included.
#[cfg(all(test, feature = "merged_object_store"))]
mod flat_merged_tests;

// SCRATCH (bp-promoload, wf): fixed placement + policy-worker eviction (`crate::worker_fixed`).
#[cfg(all(test, feature = "hybrid_cache_common", not(feature = "merged_object_store")))]
mod worker_fixed_tests;

// SCRATCH (bp-promoload, wpp): the prefetch pipeline in the worker's own loop (`run`).
#[cfg(all(test, feature = "hybrid_cache_common", not(feature = "merged_object_store")))]
mod wpp_tests;

#[cfg(all(test, feature = "hybrid_cache_common"))]
mod reconcile_tests {
	use std::time::Duration;

	use super::*;
	use super::migration_queue::after_copy;
	#[cfg(not(feature = "merged_object_store"))]
	use super::test_support::each_alone;
	use crate::hybrid_policy::admission_tier;
	use crate::object::Object;
	// The merged store answers these calls with inherent methods.
	#[cfg(not(feature = "merged_object_store"))]
	use crate::object_store::ObjectStore;
	use crate::phys::{PlacementAudit, value_charge};
	use crate::TieredBuffer;
	use MigrationOrigin::Reconcile;
	use Tier::{Fast, Slow};

	pub(super) type Objects = ObjectMapRef<u64, TieredBuffer>;
	pub(super) type Worker = PolicyWorker<u64, TieredBuffer>;

	/// The fast tier: about fifteen of the tests' values, once the per-object
	/// reservation is off.
	pub(super) const FAST: CacheSize = 16 * 1024;
	pub(super) const LEN: usize = 1_000;

	/// An empty drain, typed.
	const NONE: &[(HashedKey, Tier)] = &[];

	pub(super) fn make_worker(policy: PaperPolicy) -> (Worker, Objects) {
		let objects: Objects = crate::new_hybrid_object_map();

		// The per-object model these tests were written against (S5).
		let (mut worker, _status, _overhead_manager) =
			super::test_support::tiered_worker(objects.clone(), 1 << 30, policy, true, true);

		worker.handle_resize_fast_tier(FAST);
		worker.apply_tier_migrations();

		(worker, objects)
	}

	/// A `Set` event's fields, as the client produced them.
	#[derive(Clone, Copy, Debug)]
	pub(super) struct Published {
		pub(super) base_size: ObjectSize,
		pub(super) resident: ObjectSize,
		pub(super) built: Tier,
		/// The base size of the value the map insert replaced, `None` if it
		/// replaced nothing.
		pub(super) previous: Option<ObjectSize>,
		/// The key's bucket's landed count, read before the insert.
		pub(super) mark: u32,
		/// Where the client placed the value (S5): `Normal` unless a test
		/// says otherwise, or the admission decision (`gate::decide`) did.
		pub(super) placement: Placement,
	}

	impl Published {
		/// The map insert replaced nothing.
		pub(super) fn fresh(&self) -> bool {
			self.previous.is_none()
		}
	}

	/// What `PaperCache::set` does before its broadcast: read the mark, build
	/// in `built`, insert, account.
	pub(super) fn publish(
		status: &StatusRef,
		overhead_manager: &OverheadManagerRef,
		objects: &Objects,
		key: HashedKey,
		len: usize,
		built: Tier,
	) -> Published {
		let object = Object::new_in(key, &vec![key as u8; len], built, None);
		let base_size = overhead_manager.base_size(&object);
		let resident = overhead_manager.dram_resident_size(&object);
		let mark = status.migration_in_flight().mark(key);

		let previous = match objects.insert(key, object) {
			Some(old) => {
				let old_size = overhead_manager.base_size(&old);

				status.update_base_used_size(base_size as i64 - old_size as i64);

				Some(old_size)
			},

			None => {
				status.incr_num_objects();
				status.update_base_used_size(base_size as i64);

				None
			},
		};

		Published { base_size, resident, built, previous, mark, placement: Placement::Normal }
	}

	/// The worker's handling of a published value's `Set`.
	pub(super) fn handle(worker: &mut Worker, key: HashedKey, set: Published) {
		worker.handle_set(key, set.base_size, set.resident, set.built, set.previous, set.mark, set.placement);
	}

	/// What `PaperCache::del` does before its broadcast: the client's erase.
	/// In the merged store a linked value goes DEAD, for the worker's
	/// `handle_del` to retire; in the DashMap stores the map entry goes.
	pub(super) fn publish_del(status: &StatusRef, overhead_manager: &OverheadManagerRef, objects: &Objects, key: HashedKey) {
		erase(objects, status, overhead_manager, Some(EraseKey::Original(&key, key))).expect("the key is live");
	}

	/// A whole set: `publish`, then the worker's handling of its `Set`.
	pub(super) fn set(worker: &mut Worker, objects: &Objects, key: HashedKey, len: usize, built: Tier) {
		let published = publish(&worker.status, &worker.overhead_manager, objects, key, len, built);

		handle(worker, key, published);
	}

	/// A settle that demotes every fast key -- what these tests' admission of
	/// a value twice the fast tier did, until S5 made such a value STRUCTURAL
	/// (built and placed slow, no settle): the fast tier shrunk to one byte.
	/// `restore_fast` puts it back; a grow moves nothing in LRU or FIFO.
	pub(super) fn shrink_fast(worker: &mut Worker) {
		worker.handle_resize_fast_tier(1);
	}

	pub(super) fn restore_fast(worker: &mut Worker) {
		worker.handle_resize_fast_tier(FAST);
	}

	/// The drain the event loop would apply after the event just handled --
	/// the stack's entries and the reconcile's -- applied, and returned.
	pub(super) fn drain_and_apply(worker: &mut Worker) -> Vec<TaggedMigration> {
		let (inline, drain) = worker.drain_reconciled();
		worker.apply_migration_batches(drain.clone(), inline);
		drain
	}

	/// A drain's entries for one key, in order.
	pub(super) fn of(drain: &[TaggedMigration], key: HashedKey) -> Vec<Tier> {
		drain.iter().filter(|(k, _, _)| *k == key).map(|(_, tier, _)| *tier).collect()
	}

	/// A drain's CORRECTIVES for one key (`MigrationOrigin::Reconcile`), in
	/// order.
	pub(super) fn correctives(drain: &[TaggedMigration], key: HashedKey) -> Vec<Tier> {
		drain
			.iter()
			.filter(|(k, _, origin)| *k == key && *origin == Reconcile)
			.map(|(_, tier, _)| *tier)
			.collect()
	}

	/// Where `key`'s bytes are: its value's tag.
	pub(super) fn bytes_tier(objects: &Objects, key: HashedKey) -> Tier {
		objects.get_ref(&key).expect("a live key").value().tier()
	}

	pub(super) fn placement(worker: &Worker, key: HashedKey) -> Option<Tier> {
		worker.policy_stack.placement_of(key)
	}

	fn other(tier: Tier) -> Tier {
		match tier {
			Fast => Slow,
			Slow => Fast,
		}
	}

	/// Moves `key`'s bytes to `tier` behind the stack's back -- what a stale
	/// or a lost migration leaves.
	fn move_bytes(objects: &Objects, key: HashedKey, tier: Tier) {
		let mut object = objects.get_mut_ref(&key).expect("a live key");
		let moved = object.value().migrated_to(tier);

		drop(object.set_data(moved));
	}

	/// New keys set the way a client with an UP-TO-DATE mirror sets them: each
	/// built where `admission_tier` says once the worker has published its
	/// gauges, and each `Set` drained before the next.
	pub(super) fn fill(worker: &mut Worker, objects: &Objects, keys: std::ops::RangeInclusive<HashedKey>, len: usize) {
		for key in keys {
			let built = built_by_the_client(worker, objects, key);

			set(worker, objects, key, len, built);
			drain_and_apply(worker);
		}
	}

	/// The tier `PaperCache::set` would build `key`'s value in now, with the
	/// worker's gauges -- the latch mirror -- up to date.
	pub(super) fn built_by_the_client(worker: &mut Worker, objects: &Objects, key: HashedKey) -> Tier {
		worker.refresh_tier_gauges();

		admission_tier(worker.status.policy(), key, &worker.status, objects)
	}

	/// Whether `worker` has a migration queue. A test that parks a consumer
	/// needs one; without it -- with `MIGRATION_QUEUE_THREADS=0`, and only then
	/// -- the test is SKIPPED, and says so, rather than passing silently.
	pub(super) fn queue_or_skip(worker: &Worker, test: &str) -> bool {
		if worker.migration_queue.is_some() {
			return true;
		}

		let threads = std::env::var("MIGRATION_QUEUE_THREADS").ok();

		assert_eq!(
			threads.as_deref().and_then(|value| value.parse::<usize>().ok()),
			Some(0),
			"{test}: no migration queue, yet MIGRATION_QUEUE_THREADS is {threads:?}",
		);

		eprintln!("SKIPPED {test}: MIGRATION_QUEUE_THREADS=0, migrations apply inline");

		false
	}

	/// The `n`th key after `key` on the same migration consumer (the queue
	/// shards by key modulo its consumer count), in another in-flight bucket.
	fn same_consumer(key: HashedKey, n: HashedKey) -> HashedKey {
		key + n * migration_queue::threads() as HashedKey
	}

	/// Parks the consumer that owns the live key `j`: a raw migration of `j`
	/// to its other tier, stopped by `after_copy` after its copy. Everything
	/// queued for that consumer behind it waits. `unpark` releases it.
	fn park(worker: &Worker, objects: &Objects, j: HashedKey) -> crossbeam_channel::Sender<()> {
		let (entered, release) = after_copy::arm(j);

		worker.migration_queue.as_ref().expect("a queue").push((j, other(bytes_tier(objects, j))));

		entered
			.recv_timeout(Duration::from_secs(10))
			.expect("the parking migration never reached the park point");

		release
	}

	/// Releases `park`'s consumer, moves `j` back to `j_tier` and waits for
	/// every consumer to finish.
	fn unpark(worker: &Worker, j: HashedKey, j_tier: Tier, release: crossbeam_channel::Sender<()>) {
		let queue = worker.migration_queue.as_ref().expect("a queue");

		release.send(()).unwrap();
		queue.push((j, j_tier));
		queue.flush();
	}

	/// Evicts one key through the worker's own eviction pass: the cache's size
	/// set one byte under what it holds, then restored.
	///
	/// With the watermarks pinned to the cap for the pass (E1): at the default
	/// 98% one byte under `used` would put the threshold a whole 2% below it
	/// and the pass would take every key above that, not one.
	pub(super) fn evict_one_key(worker: &mut Worker) {
		let used = worker.status.used_size(&worker.status.policy());
		let marks = worker.eviction_watermarks;

		worker.eviction_watermarks = eviction_watermarks::Watermarks::new(1.0, 1.0);
		worker.status.set_max_size(used - 1);
		worker.apply_evictions().expect("an eviction pass");
		worker.status.set_max_size(1 << 30);
		worker.eviction_watermarks = marks;
		drain_and_apply(worker);
	}

	/// The in-flight buckets balance once the consumers are idle, and nothing
	/// is misplaced.
	pub(super) fn assert_settled(worker: &mut Worker) {
		if let Some(queue) = &worker.migration_queue {
			queue.flush();
		}

		assert_eq!(
			worker.status.migration_in_flight().total_pending(),
			0,
			"every entry handed to the consumers finished, and was counted finished",
		);

		let audit = worker.placement_audit();
		assert!(audit.is_clean(), "{audit:?}");
	}

	/// Pins this worker's cache's corrections ON -- the new-key rule's fences
	/// and the heal, `MIG_CORRECTIONS=1` -- whatever the process says: for the
	/// tests of those two rules. The default is off.
	pub(super) fn corrections_on(worker: &Worker) {
		worker.status.set_corrections(true);
	}

	/// The cache's lagging probe so far: `(lagging_probe_samples,
	/// lagging_probe)`.
	pub(super) fn lagging_probe(worker: &Worker) -> (u64, u64) {
		let stats = worker.status.migstats();
		let l = |counter: &std::sync::atomic::AtomicU64| counter.load(std::sync::atomic::Ordering::Relaxed);

		(l(&stats.lagging_probe_samples), l(&stats.lagging_probe))
	}


	/// Race E (T9's 2Q full fast-admission "never quiesced", stack 44 against
	/// map 43): an eviction pass between a re-set's publish -- its map insert
	/// and its bytes' accounting, both before its broadcast -- and its `Set`
	/// takes the very key being re-set (the stack's next victim, still known by
	/// its OLD value), and its erase removes the NEW value. The late `Set` must
	/// not admit the key: the stack would track an object the map no longer
	/// holds, and nothing would ever remove it. Likewise a `del` on another
	/// thread that erases a set's value and whose `Del` the worker handles first.
	/// Pre-existing (an S4 diagnostic that widened the gap hit it). Red without
	/// the map check in `handle_set` (`setnomapcheck`).
	#[cfg(not(feature = "merged_object_store"))]
	#[test]
	fn a_set_whose_value_was_taken_before_its_event_admits_nothing() {
		// Its worker's consumers apply migrations: a migrating test, under
		// the migrating tests' lock (see `migration_test_lock`).
		let _serialised = migration_test_lock::lock();

		each_alone!("a_set_whose_value_was_taken_before_its_event_admits_nothing", [PaperPolicy::LruCompactHybrid, PaperPolicy::TwoQFullFastAdmissionCompactHybrid(0.25, 0.5)], |policy| {
			let (mut worker, objects) = make_worker(policy);
			fill(&mut worker, &objects, 1..=40, LEN);
			assert_settled(&mut worker);

			// The eviction: key 1 is the stack's next victim (the LRU tail; 2Q's
			// a1_out tail), re-set bigger, then an eviction pass before its Set.
			const K: HashedKey = 1;
			let published = publish(&worker.status, &worker.overhead_manager, &objects, K, 2 * LEN, Fast);
			evict_one_key(&mut worker);
			assert!(objects.get_ref(&K).is_none(), "{policy}: the eviction pass took the re-set key");

			handle(&mut worker, K, published);
			drain_and_apply(&mut worker);
			assert_eq!(placement(&worker, K), None, "{policy}: the late Set admitted a key the map no longer holds");

			// The delete: another thread erases a re-set's value; its Del first.
			const J: HashedKey = 30;
			let published = publish(&worker.status, &worker.overhead_manager, &objects, J, LEN, Fast);
			publish_del(&worker.status, &worker.overhead_manager, &objects, J);
			worker.handle_del(J);
			handle(&mut worker, J, published);
			drain_and_apply(&mut worker);
			assert_eq!(placement(&worker, J), None, "{policy}: a Set behind its value's delete admitted the key");

			assert_eq!(
				worker.policy_stack.len() as u64,
				worker.status.live_num_objects(),
				"{policy}: the stack tracks exactly the map's keys",
			);
			assert_settled(&mut worker);
		});
	}

	#[test]
	fn a_set_is_corrected_toward_its_placement_only_when_nothing_queued_lands_it_there() {
		const K: HashedKey = 7;
		const J: HashedKey = 8;

		let built = |tier| Observed::Built { key: K, built: tier, fence: false };

		// Built where it is placed: nothing.
		assert_eq!(corrective(NONE, built(Fast), Some(Fast)), None);
		assert_eq!(corrective(NONE, built(Slow), Some(Slow)), None);

		// Built elsewhere, nothing queued for the key: one entry, toward the
		// placement -- another key's entries do not count.
		assert_eq!(corrective(NONE, built(Fast), Some(Slow)), Some((K, Slow, Reason::Built)));
		assert_eq!(corrective(&[(J, Fast)], built(Slow), Some(Fast)), Some((K, Fast, Reason::Built)));

		// The stack queued the move itself (LFU's admission to slow before it
		// latches; LRU's re-promotion on a re-set), tagged or not: no second
		// entry.
		assert_eq!(corrective(&[(K, Slow)], built(Fast), Some(Slow)), None);
		assert_eq!(corrective(&[(K, Fast)], built(Fast), Some(Fast)), None);
		assert_eq!(corrective(&[(K, Slow, Reconcile)], built(Fast), Some(Slow)), None);

		// The key's LAST entry is where the event leaves the bytes.
		assert_eq!(corrective(&[(K, Fast), (K, Slow)], built(Fast), Some(Slow)), None);
		assert_eq!(
			corrective(&[(K, Slow), (K, Fast)], built(Slow), Some(Slow)),
			Some((K, Slow, Reason::Built)),
		);

		// A key the stack does not track is not corrected.
		assert_eq!(corrective(NONE, built(Fast), None), None);
	}

	/// The new-key rule's own arm (review M1): a key re-admitted while its
	/// bucket moved gets its placement queued LAST even when its value was
	/// built there -- unless the drain's last entry for it already is that.
	#[test]
	fn the_new_key_rule_queues_the_placement_last_even_when_the_value_was_built_there() {
		const K: HashedKey = 7;

		let fenced = |tier| Observed::Built { key: K, built: tier, fence: true };

		assert_eq!(corrective(NONE, fenced(Slow), Some(Slow)), Some((K, Slow, Reason::NewKey)));
		assert_eq!(corrective(NONE, fenced(Fast), Some(Fast)), Some((K, Fast, Reason::NewKey)));

		// Built elsewhere: the plain rule's corrective, counted as such.
		assert_eq!(corrective(NONE, fenced(Fast), Some(Slow)), Some((K, Slow, Reason::Built)));

		// The drain's own last entry for the key names the placement: it is
		// queued after everything in flight already.
		assert_eq!(corrective(&[(K, Slow)], fenced(Fast), Some(Slow)), None);
		assert_eq!(corrective(&[(K, Fast), (K, Slow)], fenced(Slow), Some(Slow)), None);

		// One naming the other tier is overruled, by the plain rule.
		assert_eq!(corrective(&[(K, Fast)], fenced(Slow), Some(Slow)), Some((K, Slow, Reason::Built)));

		assert_eq!(corrective(NONE, fenced(Fast), None), None, "untracked: nothing");
	}

	#[test]
	fn a_slow_served_hit_is_healed_only_toward_a_fast_placement_and_only_when_its_bucket_is_quiet() {
		const K: HashedKey = 7;

		let hit = Observed::ServedSlow { key: K, quiet: true };

		assert_eq!(corrective(NONE, hit, Some(Fast)), Some((K, Fast, Reason::Heal)), "placed fast: promoted");
		assert_eq!(corrective(NONE, hit, Some(Slow)), None, "placed slow: where it belongs");
		assert_eq!(corrective(&[(K, Fast)], hit, Some(Fast)), None, "the hit's own promotion: no second");
		assert_eq!(
			corrective(&[(K, Slow)], hit, Some(Fast)),
			Some((K, Fast, Reason::Heal)),
			"the placement wins",
		);
		assert_eq!(corrective(NONE, hit, None), None, "untracked: nothing");

		// Something of the key's bucket in flight decides instead (review M2).
		let busy = Observed::ServedSlow { key: K, quiet: false };
		assert_eq!(corrective(NONE, busy, Some(Fast)), None, "in flight: no heal");
	}

	/// The LFU stale latch, in both stores. The stack has latched -- a new key
	/// goes slow -- but the client read the latch open and built the new value
	/// in DRAM. The latched branch queues nothing (it trusts the build), in
	/// the DashMap stack and the merged store's worker alike, and the
	/// reconcile's is the one entry. Red with the reconcile off.
	#[test]
	fn a_new_key_built_fast_after_the_lfu_stack_latched_gets_exactly_one_demotion() {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::LfuCompactHybrid);

		// Twice what the fast tier holds: the stack latches part-way.
		fill(&mut worker, &objects, 1..=32, LEN);
		assert_eq!(placement(&worker, 32), Some(Slow), "latched: a new key is placed slow");
		assert!(worker.placement_audit().is_clean(), "an up-to-date mirror strands nothing");

		const K: HashedKey = 100;
		set(&mut worker, &objects, K, LEN, Fast);
		assert_eq!(placement(&worker, K), Some(Slow));

		let drain = drain_and_apply(&mut worker);

		assert_eq!(of(&drain, K), vec![Slow], "exactly one entry, toward the placement");
		assert_eq!(correctives(&drain, K), vec![Slow], "a corrective, not a stack decision");
		assert_eq!(bytes_tier(&objects, K), Slow, "and the bytes follow it");
		assert_settled(&mut worker);
	}

	/// The other direction, in both stores: FIFO admits a new key to the fast
	/// prefix. Built in the slow tier, it gets exactly one promotion; built in
	/// DRAM, no entry at all.
	#[test]
	fn a_new_key_built_slow_where_the_stack_places_it_fast_gets_exactly_one_promotion() {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::FifoCompactHybrid);

		const K: HashedKey = 1;
		set(&mut worker, &objects, K, LEN, Slow);
		assert_eq!(placement(&worker, K), Some(Fast), "FIFO admits a new key fast");

		let drain = drain_and_apply(&mut worker);
		assert_eq!(of(&drain, K), vec![Fast]);
		assert_eq!(bytes_tier(&objects, K), Fast);

		const J: HashedKey = 2;
		set(&mut worker, &objects, J, LEN, Fast);

		assert_eq!(of(&drain_and_apply(&mut worker), J), vec![], "built where placed: nothing");
		assert_eq!(bytes_tier(&objects, J), Fast);
		assert_settled(&mut worker);
	}

	/// A move queued once is not queued twice, in both stores. The LFU stack
	/// -- the DashMap one, or the merged store's worker -- admits a key that
	/// does not fit the tier to the SLOW tier before it has latched, and
	/// queues `(key, Slow)` for the value the client built in DRAM. The
	/// reconcile finds that entry in the drain -- the drain scan -- and adds
	/// none: red with the scan off in both stores (`nodrainscan`).
	#[test]
	fn a_move_the_stack_queues_itself_is_not_queued_twice() {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::LfuCompactHybrid);

		fill(&mut worker, &objects, 1..=4, LEN);
		assert_eq!(placement(&worker, 4), Some(Fast), "well inside the tier: not latched");

		const K: HashedKey = 100;
		set(&mut worker, &objects, K, 15 * 1024, Fast);
		assert_eq!(placement(&worker, K), Some(Slow), "it does not fit: admitted slow");

		let drain = drain_and_apply(&mut worker);

		assert_eq!(of(&drain, K), vec![Slow], "one entry for the key, not two");
		assert_eq!(bytes_tier(&objects, K), Slow);
		assert_settled(&mut worker);
	}

	/// A latched new key is placed by the WORKER, and corrected in its own
	/// Set's drain, in both stores. It replaces the test that pinned the
	/// merged store's client-side corrective: the client no longer decides a
	/// new key's tier in any store, so there is nothing to queue before the
	/// worker takes the `Set` -- the decision itself waits for the worker.
	/// The LFU stack has latched; the client builds `K` fast (a latch read
	/// before the worker published it). Before the worker takes the `Set`
	/// nothing is queued and the key is not placed; after it, `K` is placed
	/// slow and exactly one `(K, Slow)` corrective is in that event's drain.
	#[test]
	fn a_latched_new_key_is_placed_by_the_worker_in_its_own_sets_drain() {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::LfuCompactHybrid);

		// Twice what the fast tier holds: the stack latches part-way.
		fill(&mut worker, &objects, 1..=32, LEN);
		assert_eq!(placement(&worker, 32), Some(Slow), "latched: a new key is placed slow");

		const K: HashedKey = 100;
		let published = publish(&worker.status, &worker.overhead_manager, &objects, K, LEN, Fast);
		assert!(published.fresh());

		assert_eq!(placement(&worker, K), None, "published, not yet placed");
		assert_eq!(
			worker.policy_stack.drain_tagged_migrations(),
			vec![],
			"nothing is queued before the worker takes the Set",
		);

		handle(&mut worker, K, published);
		assert_eq!(placement(&worker, K), Some(Slow), "placed slow by the worker, latched");

		let drain = drain_and_apply(&mut worker);
		assert_eq!(of(&drain, K), vec![Slow], "exactly one entry, in the Set's own drain");
		assert_eq!(correctives(&drain, K), vec![Slow], "the reconcile's");
		assert_eq!(bytes_tier(&objects, K), Slow);
		assert_settled(&mut worker);
	}

	/// The heal, in both stores: a value whose bytes are in the slow tier while
	/// the stack places it fast -- moved behind the stack's back here -- is
	/// promoted once by a hit served from the slow tier. A hit the client
	/// served fast, and a miss, are not looked at.
	#[test]
	fn a_slow_served_hit_on_a_key_placed_fast_is_promoted_once() {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::LruCompactHybrid);
		corrections_on(&worker);

		const K: HashedKey = 1;
		set(&mut worker, &objects, K, LEN, Fast);
		drain_and_apply(&mut worker);

		move_bytes(&objects, K, Slow);

		let audit = worker.placement_audit();
		assert_eq!(
			(audit.lagging, audit.lagging_bytes, audit.stranded, audit.untracked),
			(1, value_charge::<u64>(LEN as u32), 0, 0),
			"{audit:?}",
		);

		worker.handle_get(K, Some(Fast));
		worker.handle_get(K + 1, None);
		assert!(worker.observed.is_empty(), "a fast-served hit and a miss observe nothing");
		assert_eq!(of(&drain_and_apply(&mut worker), K), vec![]);

		worker.handle_get(K, Some(bytes_tier(&objects, K)));

		let drain = drain_and_apply(&mut worker);
		assert_eq!(of(&drain, K), vec![Fast], "one promotion");
		assert_eq!(correctives(&drain, K), vec![Fast], "the heal's");
		assert_eq!(bytes_tier(&objects, K), Fast);
		assert_settled(&mut worker);
	}

	/// Corrections off (the default), in both stores: a value lagging its fast
	/// placement -- moved behind the stack's back here -- is NOT healed by a
	/// slow-served hit. One such hit in `LAGGING_PROBE_EVERY` is sampled
	/// (`Observed::Probe`) and, judged as the heal would judge it, counted
	/// `lagging_probe`; the rest observe nothing. The key's next `Set` puts a
	/// value where the key is placed.
	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn corrections_off_a_lagging_value_is_probed_not_healed_and_its_next_set_fixes_it() {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::LruCompactHybrid);
		worker.status.set_corrections(false);

		const K: HashedKey = 1;
		set(&mut worker, &objects, K, LEN, Fast);
		drain_and_apply(&mut worker);

		move_bytes(&objects, K, Slow);

		let heals = worker.status.migstats().reconcile_get_to_fast.load(std::sync::atomic::Ordering::Relaxed);
		assert_eq!(lagging_probe(&worker), (0, 0));

		for hit in 0..2 * LAGGING_PROBE_EVERY {
			worker.handle_get(K, Some(Slow));

			let sampled = hit % LAGGING_PROBE_EVERY == 0;
			assert_eq!(worker.observed.len(), sampled as usize, "hit {hit}: one in LAGGING_PROBE_EVERY is sampled");
			assert_eq!(correctives(&drain_and_apply(&mut worker), K), vec![], "hit {hit}: never healed");
		}

		assert_eq!(lagging_probe(&worker), (2, 2), "both samples saw K lagging");
		assert_eq!(
			worker.status.migstats().reconcile_get_to_fast.load(std::sync::atomic::Ordering::Relaxed),
			heals,
			"no heal queued",
		);
		assert_eq!(bytes_tier(&objects, K), Slow, "still lagging");

		let audit = worker.placement_audit();
		assert_eq!((audit.lagging, audit.stranded, audit.untracked), (1, 0, 0), "{audit:?}");

		// The next Set: built fast, as LRU builds, where it is placed.
		set(&mut worker, &objects, K, LEN + 7, Fast);
		drain_and_apply(&mut worker);
		assert_eq!((placement(&worker, K), bytes_tier(&objects, K)), (Some(Fast), Fast), "fixed by the next Set");
		assert_settled(&mut worker);
	}

	/// Corrections off, the byte gate's `OnStall::Divert`: the heal is KEPT
	/// (a diverted key is promoted by its first slow-served hit, by design),
	/// whatever `MIG_CORRECTIONS` says -- a lagging value is promoted once by
	/// a slow-served hit, and nothing is probed. In the split stores, as the
	/// gate's divert tests run.
	#[cfg(not(feature = "merged_object_store"))]
	#[test]
	fn corrections_off_divert_keeps_the_heal() {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::LruCompactHybrid);
		worker.status.set_corrections(false);

		assert!(!worker.heals_kept, "the defaults keep no heal");

		{
			let gate = worker.status.gate();
			gate.set_config(crate::gate::GateConfig { on_stall: crate::gate::OnStall::Divert, ..gate.config() });
		}

		worker.refresh_heals_kept();
		assert!(worker.heals_kept, "Divert keeps the heal");

		const K: HashedKey = 1;
		set(&mut worker, &objects, K, LEN, Fast);
		drain_and_apply(&mut worker);

		move_bytes(&objects, K, Slow);

		worker.handle_get(K, Some(Slow));
		let drain = drain_and_apply(&mut worker);

		assert_eq!(correctives(&drain, K), vec![Fast], "healed");
		assert_eq!(bytes_tier(&objects, K), Fast);
		assert_eq!(lagging_probe(&worker), (0, 0), "nothing probed");
		assert_settled(&mut worker);
	}

	/// A slow-served hit the stack promotes ITSELF is not healed as well, in
	/// both stores: LRU's hit promotes a demoted key, and that entry is the one.
	#[test]
	fn a_slow_served_hit_the_stack_promotes_itself_is_promoted_once() {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::LruCompactHybrid);

		const K: HashedKey = 1;
		fill(&mut worker, &objects, K..=24, LEN);
		assert_eq!((placement(&worker, K), bytes_tier(&objects, K)), (Some(Slow), Slow), "demoted");

		worker.handle_get(K, Some(Slow));

		let drain = drain_and_apply(&mut worker);
		assert_eq!(of(&drain, K), vec![Fast], "the stack's entry, alone");
		assert_eq!(correctives(&drain, K), vec![], "a stack decision");
		assert_eq!(bytes_tier(&objects, K), Fast);
		assert_settled(&mut worker);
	}

	/// Review M1 (i), in the split builds (2Q, which the merged store does
	/// not implement): `K` placed fast in 2Q's main, its bytes still slow (as
	/// while its promotion is queued -- moved behind the stack's back here). A
	/// hit is served slow; the client deletes `K` and sets it again, built
	/// slow as 2Q admits a new key. The worker takes the hit first and heals
	/// `(K, Fast)` -- nothing of the bucket was in flight -- which lands on
	/// the FRESH value; the `Set` then admits `K` to the slow FIFO, where it
	/// was built. Nothing is in flight any more, but a migration of the bucket
	/// LANDED after the client's mark: the new-key rule queues `(K, Slow)`
	/// last, and the value ends where the stack placed it. Red with the rule
	/// off (`nofence`) and with the in-flight count alone (`pendingonly`):
	/// "stranded". No consumer is parked, so it runs inline too
	/// (`MIGRATION_QUEUE_THREADS=0`), where the heal lands on the worker.
	#[cfg(not(feature = "merged_object_store"))]
	#[test]
	fn m1_i_a_heal_landing_on_a_deleted_and_reset_2q_key_is_undone_at_its_set() {
		m1_i(true);
	}

	/// (i) with the corrections off (the default): the slow-served hit queues
	/// no heal, so nothing lands on the fresh value, and the `Set` admits it
	/// slow where it was built -- nothing stranded, nothing to correct.
	#[cfg(not(feature = "merged_object_store"))]
	#[test]
	fn corrections_off_m1_i_a_slow_hit_before_a_2q_delete_and_reset_heals_nothing_and_strands_nothing() {
		m1_i(false);
	}

	#[cfg(not(feature = "merged_object_store"))]
	fn m1_i(corrections: bool) {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::TwoQCompactHybrid(0.25));
		worker.status.set_corrections(corrections);

		const K: HashedKey = 1;

		let built = built_by_the_client(&mut worker, &objects, K);
		assert_eq!(built, Slow, "2Q builds a new key slow");
		set(&mut worker, &objects, K, LEN, built);
		drain_and_apply(&mut worker);

		// A hit in the FIFO promotes K to main, and fast.
		worker.handle_get(K, Some(Slow));
		drain_and_apply(&mut worker);
		assert_eq!((placement(&worker, K), bytes_tier(&objects, K)), (Some(Fast), Fast));

		move_bytes(&objects, K, Slow);

		// The client: a hit served slow, then `del(K)`, `set(K)` -- new, so
		// built slow -- before the worker has taken any of it.
		let served = bytes_tier(&objects, K);
		let status = worker.status.clone();
		let overhead_manager = worker.overhead_manager.clone();

		publish_del(&status, &overhead_manager, &objects, K);
		let built = built_by_the_client(&mut worker, &objects, K);
		assert_eq!(built, Slow);
		let published = publish(&status, &overhead_manager, &objects, K, LEN, built);
		assert!(published.fresh());

		// The worker: the hit, healed onto the fresh value -- with the
		// corrections on; off, not healed at all.
		worker.handle_get(K, Some(served));

		match corrections {
			true => {
				assert_eq!(correctives(&drain_and_apply(&mut worker), K), vec![Fast], "the heal");
				assert_eq!(bytes_tier(&objects, K), Fast, "it landed on the FRESH value");
			},

			false => {
				assert_eq!(correctives(&drain_and_apply(&mut worker), K), vec![], "corrections off: no heal");
				assert_eq!(bytes_tier(&objects, K), Slow, "the fresh value stays where it was built");
			},
		}

		assert_eq!(worker.status.migration_in_flight().pending(K), 0, "and nothing is in flight");

		worker.handle_del(K);
		drain_and_apply(&mut worker);

		handle(&mut worker, K, published);
		assert_eq!(placement(&worker, K), Some(Slow), "admitted to the slow FIFO, where it was built");

		let drain = drain_and_apply(&mut worker);
		assert_eq!(bytes_tier(&objects, K), Slow, "the fresh value is where the stack placed it");
		assert_settled(&mut worker);

		match corrections {
			true => assert_eq!(correctives(&drain, K), vec![Slow], "the new-key rule's corrective"),
			false => assert_eq!(correctives(&drain, K), vec![], "nothing landed on it: nothing to correct"),
		}
	}

	/// Review M1 (ii), in both stores: LFU's value v1 is built slow under a
	/// stale latched mirror and admitted FAST by the open stack, so the
	/// reconcile queues a corrective `(K, Fast)` -- and here it waits
	/// behind a parked migration on its consumer. `K` is EVICTED; the stack
	/// latches; v2 is set, built slow, and admitted slow with no push. The
	/// parked consumer is released and the stale corrective lands on v2; only
	/// then does the worker take v2's `Set`: nothing in flight, but the bucket
	/// landed since the mark, so the new-key rule queues `(K, Slow)` last. Red
	/// with the rule off (`nofence`) and with the in-flight count alone
	/// (`pendingonly`).
	#[test]
	fn m1_ii_a_corrective_landing_on_an_evicted_and_reset_lfu_key_is_undone_at_its_set() {
		m1_ii(true, "m1_ii_a_corrective_landing_on_an_evicted_and_reset_lfu_key_is_undone_at_its_set");
	}

	/// (ii) with the corrections off (the default): the stale plain-rule
	/// corrective lands on the fresh value and its `Set` queues nothing, so
	/// v2 is left STRANDED in DRAM, placed slow -- until the key's next `Set`,
	/// whose plain rule demotes the new value. Transient, and fixed there.
	#[test]
	fn corrections_off_m1_ii_a_stale_corrective_strands_a_reset_lfu_key_until_its_next_set() {
		m1_ii(false, "corrections_off_m1_ii_a_stale_corrective_strands_a_reset_lfu_key_until_its_next_set");
	}

	fn m1_ii(corrections: bool, test: &str) {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::LfuCompactHybrid);
		worker.status.set_corrections(corrections);

		if !queue_or_skip(&worker, test) {
			return;
		}

		const K: HashedKey = 1;
		let j = same_consumer(K, 4);

		// J: read often, so K -- read never -- is the key an eviction takes.
		set(&mut worker, &objects, j, LEN, Fast);
		drain_and_apply(&mut worker);
		for _ in 0..3 {
			worker.handle_get(j, Some(Fast));
			drain_and_apply(&mut worker);
		}

		worker.test_flush = false;
		let j_tier = bytes_tier(&objects, j);
		let release = park(&worker, &objects, j);

		// v1: built slow, admitted fast -- one corrective, queued behind J's.
		set(&mut worker, &objects, K, LEN, Slow);
		let drain = drain_and_apply(&mut worker);
		assert_eq!(placement(&worker, K), Some(Fast), "the open stack admits v1 fast");
		assert_eq!(correctives(&drain, K), vec![Fast]);
		assert_eq!(worker.status.migration_in_flight().pending(K), 1, "queued behind the parked one");

		evict_one_key(&mut worker);
		assert_eq!(placement(&worker, K), None, "K, the least frequent, was evicted");
		assert!(placement(&worker, j).is_some(), "J was not");

		// Fresh keys until the stack latches.
		fill(&mut worker, &objects, 100..=131, LEN);
		assert_eq!(placement(&worker, 131), Some(Slow), "latched");

		// v2, built slow: as the client builds a new key under the latch the
		// worker published, in both stores.
		assert_eq!(built_by_the_client(&mut worker, &objects, K), Slow, "the latched mirror builds slow");
		let published = publish(&worker.status, &worker.overhead_manager, &objects, K, LEN, Slow);
		assert!(published.fresh());

		unpark(&worker, j, j_tier, release);
		assert_eq!(bytes_tier(&objects, K), Fast, "the stale corrective promoted the FRESH value");

		handle(&mut worker, K, published);
		assert_eq!(placement(&worker, K), Some(Slow), "admitted slow, latched, with no push");

		let drain = drain_and_apply(&mut worker);

		worker.test_flush = true;
		worker.migration_queue.as_ref().expect("a queue").flush();

		if !corrections {
			stranded_until_the_next_set(&mut worker, &objects, K, drain);
			return;
		}

		assert_eq!(bytes_tier(&objects, K), Slow, "the fresh value is where the stack placed it");
		assert_settled(&mut worker);
		assert_eq!(correctives(&drain, K), vec![Slow], "the new-key rule's corrective");
	}

	/// Corrections off: `drain`, the fresh value's `Set`'s, fenced nothing, and
	/// the stale promotion left the value STRANDED -- in DRAM, placed slow.
	/// The key's next `Set` -- built where the client builds it -- ends with
	/// the new value where the stack places it, by the plain rule (or the
	/// stack's own entry), and the cache clean.
	fn stranded_until_the_next_set(worker: &mut Worker, objects: &Objects, key: HashedKey, drain: Vec<TaggedMigration>) {
		assert_eq!(correctives(&drain, key), vec![], "corrections off: no fence");
		assert_eq!((placement(worker, key), bytes_tier(objects, key)), (Some(Slow), Fast), "stranded: in DRAM, placed slow");

		let audit = worker.placement_audit();
		assert_eq!((audit.stranded, audit.lagging, audit.untracked), (1, 0, 0), "{audit:?}");

		let built = built_by_the_client(worker, objects, key);
		set(worker, objects, key, LEN + 7, built);
		let drain = drain_and_apply(worker);

		let placed = placement(worker, key).expect("still tracked");
		assert_eq!(bytes_tier(objects, key), placed, "the next Set's value is where the stack places it");

		if built != placed {
			assert_eq!(of(&drain, key).last(), Some(&placed), "moved there by its own Set's drain");
		}

		assert_settled(worker);
	}

	/// Review M1 (iii), in both stores, the rule's IN-FLIGHT path: a stale
	/// STACK promotion. `K` is slow in a latched LFU; a hit promotes it, and
	/// the stack's `(K, Fast)` waits behind a parked migration. The client
	/// deletes `K` and sets it again, built slow, and the worker takes the
	/// `Set` WHILE the promotion is still queued: admitted slow with no push,
	/// but its bucket is in flight, so the new-key rule queues `(K, Slow)`
	/// behind the stale promotion. Released, the promotion lands on the fresh
	/// value and the corrective takes it back. Red with the rule off
	/// (`nofence`); green with the in-flight count alone (`pendingonly`),
	/// which is this path.
	#[test]
	fn m1_iii_a_stale_stack_promotion_of_a_deleted_key_does_not_strand_its_slow_readmission() {
		m1_iii(true, "m1_iii_a_stale_stack_promotion_of_a_deleted_key_does_not_strand_its_slow_readmission");
	}

	/// (iii) with the corrections off (the default): the stale stack promotion
	/// lands on the fresh value, admitted slow with no fence -- STRANDED in
	/// DRAM -- until the key's next `Set`.
	#[test]
	fn corrections_off_m1_iii_a_stale_stack_promotion_strands_a_reset_key_until_its_next_set() {
		m1_iii(false, "corrections_off_m1_iii_a_stale_stack_promotion_strands_a_reset_key_until_its_next_set");
	}

	fn m1_iii(corrections: bool, test: &str) {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::LfuCompactHybrid);
		worker.status.set_corrections(corrections);

		if !queue_or_skip(&worker, test) {
			return;
		}

		fill(&mut worker, &objects, 1..=32, LEN);

		const K: HashedKey = 32;
		assert_eq!((placement(&worker, K), bytes_tier(&objects, K)), (Some(Slow), Slow), "latched");

		let j = K - 4 * migration_queue::threads() as HashedKey;

		worker.test_flush = false;
		let j_tier = bytes_tier(&objects, j);
		let release = park(&worker, &objects, j);

		// Hits until the stack promotes K; its entry waits behind J's.
		let mut promoted = Vec::new();
		for _ in 0..8 {
			worker.handle_get(K, Some(Slow));
			promoted.extend(of(&drain_and_apply(&mut worker), K));

			if placement(&worker, K) == Some(Fast) {
				break;
			}
		}
		assert_eq!(promoted, vec![Fast], "the stack's promotion, once");
		assert!(worker.status.migration_in_flight().pending(K) >= 1, "queued behind the parked one");

		// The client: `del(K)`, `set(K)`, built slow as the client builds it
		// under the latch the worker published.
		let status = worker.status.clone();
		let overhead_manager = worker.overhead_manager.clone();

		publish_del(&status, &overhead_manager, &objects, K);
		assert_eq!(built_by_the_client(&mut worker, &objects, K), Slow, "the latched mirror builds slow");
		let published = publish(&status, &overhead_manager, &objects, K, LEN, Slow);

		worker.handle_del(K);
		drain_and_apply(&mut worker);

		handle(&mut worker, K, published);
		assert_eq!(placement(&worker, K), Some(Slow), "admitted slow, with no push");
		let drain = drain_and_apply(&mut worker);

		unpark(&worker, j, j_tier, release);

		worker.test_flush = true;

		if !corrections {
			stranded_until_the_next_set(&mut worker, &objects, K, drain);
			return;
		}

		assert_eq!(bytes_tier(&objects, K), Slow, "the fresh value is where the stack placed it");
		assert_settled(&mut worker);
		assert_eq!(correctives(&drain, K), vec![Slow], "the new-key rule's corrective, behind the stale promotion");
	}

	/// Race (b), in both stores, now fixed at the re-set's `Set` rather than
	/// at the key's first slow hit: `K`'s demotion is queued behind `J`'s,
	/// which is parked; the client deletes `K` and sets it again -- new, built
	/// in DRAM; released, the stale `(K, Slow)` demotes the FRESH value. The
	/// worker takes the `Set` after that: LRU admits `K` fast with no push,
	/// nothing is in flight, and a migration of the bucket landed since the
	/// mark -- the new-key rule queues `(K, Fast)`. Red with the rule off
	/// (`nofence`, which leaves `K` lagging for the heal) and with the
	/// in-flight count alone (`pendingonly`).
	#[test]
	fn race_b_a_stale_demotion_of_a_deleted_and_reset_key_is_undone_at_its_set() {
		race_b(true, "race_b_a_stale_demotion_of_a_deleted_and_reset_key_is_undone_at_its_set");
	}

	/// Race (b) with the corrections off (the default): the stale demotion
	/// leaves the fresh value LAGGING -- in CXL, placed fast -- and its `Set`
	/// fences nothing (`fence: false`); a slow-served hit on it is probed and
	/// counted `lagging_probe`, not healed; the key's next `Set` replaces it
	/// with a value built fast, where it is placed, and the cache is clean.
	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn corrections_off_race_b_a_stale_demotion_leaves_a_reset_key_lagging_until_its_next_set() {
		race_b(false, "corrections_off_race_b_a_stale_demotion_leaves_a_reset_key_lagging_until_its_next_set");
	}

	fn race_b(corrections: bool, test: &str) {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::LruCompactHybrid);
		worker.status.set_corrections(corrections);

		if !queue_or_skip(&worker, test) {
			return;
		}

		const J: HashedKey = 64;
		let k = same_consumer(J, 4);

		set(&mut worker, &objects, J, LEN, Fast);
		set(&mut worker, &objects, k, LEN, Fast);
		drain_and_apply(&mut worker);
		assert_eq!((placement(&worker, J), placement(&worker, k)), (Some(Fast), Some(Fast)));

		let status = worker.status.clone();
		let overhead_manager = worker.overhead_manager.clone();

		let (entered, release) = after_copy::arm(J);

		// A settle that demotes J and K: the fast tier shrunk (S5: a value
		// twice the tier, this fixture until then, is placed slow with no
		// settle), then restored once its drain is applied.
		let admitting = std::thread::spawn(move || {
			shrink_fast(&mut worker);
			// Returns once the consumers are done: after the release.
			let drain = drain_and_apply(&mut worker);
			restore_fast(&mut worker);
			(worker, drain)
		});

		entered
			.recv_timeout(Duration::from_secs(10))
			.expect("J's demotion never reached the park point");

		// The client: `del(K)`, then `set(K)` -- new, so built in DRAM.
		publish_del(&status, &overhead_manager, &objects, k);
		let published = publish(&status, &overhead_manager, &objects, k, LEN, Fast);

		release.send(()).unwrap();
		let (mut worker, drain) = admitting.join().unwrap();
		assert_eq!(of(&drain, k), vec![Slow], "K's demotion was queued behind J's");
		assert_eq!(bytes_tier(&objects, k), Slow, "the stale demotion moved the FRESH value");

		// The worker takes the del and the set only now.
		worker.handle_del(k);
		handle(&mut worker, k, published);
		assert_eq!(placement(&worker, k), Some(Fast), "the stack admitted the fresh K fast");

		if !corrections {
			assert_eq!(worker.observed, vec![Observed::Built { key: k, built: Fast, fence: false }], "corrections off: never fenced");

			let drain = drain_and_apply(&mut worker);
			assert_eq!(correctives(&drain, k), vec![], "nothing queued for the fresh value");
			assert_eq!(bytes_tier(&objects, k), Slow, "LAGGING: in CXL, placed fast");

			let audit = worker.placement_audit();
			assert_eq!((audit.lagging, audit.stranded, audit.untracked), (1, 0, 0), "{audit:?}");

			// A slow-served hit: probed (the worker's first such hit), not healed.
			let probe = lagging_probe(&worker);
			worker.handle_get(k, Some(bytes_tier(&objects, k)));
			assert_eq!(worker.observed, vec![Observed::Probe { key: k, quiet: true }], "sampled");
			assert_eq!(correctives(&drain_and_apply(&mut worker), k), vec![], "not healed");
			assert_eq!(lagging_probe(&worker), (probe.0 + 1, probe.1 + 1), "counted lagging");
			assert_eq!(bytes_tier(&objects, k), Slow, "still lagging");

			// The next Set: built fast as LRU builds, where it is placed.
			set(&mut worker, &objects, k, LEN + 7, Fast);
			drain_and_apply(&mut worker);
			assert_eq!((placement(&worker, k), bytes_tier(&objects, k)), (Some(Fast), Fast), "fixed by the next Set");
			assert_settled(&mut worker);
			return;
		}

		let drain = drain_and_apply(&mut worker);
		assert_eq!(bytes_tier(&objects, k), Fast, "the fresh value is where the stack placed it");
		assert_settled(&mut worker);
		assert_eq!(correctives(&drain, k), vec![Fast], "the new-key rule's corrective");
	}

	/// The new-key rule's NON-FRESH branch, in the split builds (in the merged
	/// store the racing `Del` retires the DEAD slot the delete left and never
	/// the live one, so it cannot untrack a live key): a `del` on one thread
	/// races two sets on
	/// another and reaches the worker BETWEEN their `Set`s, untracking a key
	/// whose value is live. `K`'s v1 is placed fast. The clients delete v1,
	/// set v2 -- fresh -- and v3 over it, NOT fresh, v3's mark read before
	/// its insert. The worker takes Set(v2), then another client's admission
	/// of twice the fast tier, whose settle demotes `K`: that entry lands on
	/// v3, the value holding the key, after v3's mark (since S5 a shrink of the
	/// fast tier: that value is structural, placed slow with no settle). Then
	/// the `Del`, which
	/// untracks `K` while v3 is live, then Set(v3): LRU re-admits `K` fast,
	/// where v3 was built, with no push, and nothing is in flight. v3's
	/// insert replaced a value, but the stack did not place `K` before the
	/// event (`placement_of` None) and a migration of its bucket landed since
	/// the mark, so the rule queues `(K, Fast)` last and v3 ends where the
	/// stack placed it. Red with that `placement_of` clause removed
	/// (`nonfresh`): `fresh` alone does not fence v3, which is left in CXL,
	/// placed fast. No consumer is parked, so it runs inline too.
	#[cfg(not(feature = "merged_object_store"))]
	#[test]
	fn a_set_that_replaced_a_value_a_racing_del_untracked_is_fenced_like_a_new_key() {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::LruCompactHybrid);
		corrections_on(&worker);

		const K: HashedKey = 1;

		set(&mut worker, &objects, K, LEN, Fast);
		drain_and_apply(&mut worker);
		assert_eq!((placement(&worker, K), bytes_tier(&objects, K)), (Some(Fast), Fast));

		// The clients: `del(K)` on one thread; `set(K, v2)` and `set(K, v3)`
		// on another, both built in DRAM as LRU admits.
		let status = worker.status.clone();
		let overhead_manager = worker.overhead_manager.clone();

		publish_del(&status, &overhead_manager, &objects, K);
		let v2 = publish(&status, &overhead_manager, &objects, K, LEN, Fast);
		let v3 = publish(&status, &overhead_manager, &objects, K, LEN + 100, Fast);
		assert!(v2.fresh() && !v3.fresh(), "v2 was new to the map, v3 replaced it");

		// The worker: Set(v2), `K` still tracked.
		handle(&mut worker, K, v2);
		drain_and_apply(&mut worker);
		assert_eq!(placement(&worker, K), Some(Fast));

		// A settle demotes `K`: the entry lands on v3. (The fast tier shrunk,
		// then restored: S5 places this fixture's old trigger -- another
		// client's admission of a value twice the tier -- slow, with no
		// settle.)
		shrink_fast(&mut worker);
		let drain = drain_and_apply(&mut worker);
		restore_fast(&mut worker);
		assert_eq!(of(&drain, K), vec![Slow], "the settle demoted K");
		assert_eq!(bytes_tier(&objects, K), Slow, "and the demotion moved v3");

		// The racing `Del`, then Set(v3).
		worker.handle_del(K);
		drain_and_apply(&mut worker);
		assert_eq!(placement(&worker, K), None, "the del untracked K, v3 live");
		assert_eq!(worker.status.migration_in_flight().pending(K), 0, "nothing in flight: the landed path");

		handle(&mut worker, K, v3);
		assert_eq!(placement(&worker, K), Some(Fast), "re-admitted fast, where v3 was built, with no push");
		let observed = worker.observed.clone();

		let drain = drain_and_apply(&mut worker);
		assert_eq!(bytes_tier(&objects, K), Fast, "v3 is where the stack placed it");
		assert_settled(&mut worker);
		assert_eq!(
			observed,
			vec![Observed::Built { key: K, built: Fast, fence: true }],
			"fenced: v3 replaced a value, but the stack did not place K before its Set",
		);
		assert_eq!(correctives(&drain, K), vec![Fast], "the new-key rule's corrective (built where placed)");
	}

	/// Review M2, in both stores: slow-served hits while a promotion of their
	/// key's bucket is in flight queue at most ONE heal. `K` is placed fast
	/// with its bytes slow, and the consumer that owns it is parked: its first
	/// slow hit heals (nothing was in flight), and the heal waits; twenty more
	/// hits, served slow meanwhile, queue nothing. `M` is demoted, and a hit
	/// promotes it -- the stack's own entry, parked the same way -- and twenty
	/// slow hits after it queue no heal at all. Counted off the drains, not
	/// off the cache's `reconcile_get_to_fast` (its own since S8). Red with
	/// the bucket check off (`noquiet`): 21 and 20. The 40 hits that found
	/// their bucket busy are each counted a skipped heal --
	/// `reconcile_get_heal_skipped`, asserted as at least 40. Red with that
	/// count off (`noskipcount`).
	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn m2_slow_hits_while_their_buckets_promotion_is_in_flight_queue_at_most_one_heal() {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::LruCompactHybrid);
		corrections_on(&worker);

		if !queue_or_skip(&worker, "m2_slow_hits_while_their_buckets_promotion_is_in_flight_queue_at_most_one_heal") {
			return;
		}

		fill(&mut worker, &objects, 1..=24, LEN);

		const M: HashedKey = 1;
		assert_eq!((placement(&worker, M), bytes_tier(&objects, M)), (Some(Slow), Slow), "demoted");

		let threads = migration_queue::threads() as HashedKey;
		let consumer = |key: HashedKey| key % threads == M % threads;

		let k = (2..=24).rev().find(|&key| consumer(key) && placement(&worker, key) == Some(Fast))
			.expect("a fast key on M's consumer");
		let j = (2..=24).find(|&key| consumer(key) && key != k).expect("a third key on M's consumer");

		worker.test_flush = false;
		let j_tier = bytes_tier(&objects, j);
		let release = park(&worker, &objects, j);

		let skipped_before = worker.status.hybrid_stats().reconcile_get_heal_skipped;

		// K: one heal, then its own heal in flight.
		move_bytes(&objects, k, Slow);

		let mut heals = 0;
		for _ in 0..21 {
			worker.handle_get(k, Some(Slow));
			heals += correctives(&drain_and_apply(&mut worker), k).len();
		}
		assert_eq!(heals, 1, "the first slow hit heals; the rest find it in flight");

		// M: the stack's promotion in flight, and no heal at all.
		worker.handle_get(M, Some(Slow));
		let drain = drain_and_apply(&mut worker);
		assert_eq!((of(&drain, M), correctives(&drain, M)), (vec![Fast], vec![]), "the stack promotes M");

		let mut heals = 0;
		for _ in 0..20 {
			worker.handle_get(M, Some(Slow));
			heals += correctives(&drain_and_apply(&mut worker), M).len();
		}
		assert_eq!(heals, 0, "M's promotion is in flight: it decides");

		let skipped = worker.status.hybrid_stats().reconcile_get_heal_skipped - skipped_before;
		assert!(skipped >= 40, "the 40 slow hits on busy buckets are counted skipped heals: {skipped}");

		unpark(&worker, j, j_tier, release);

		worker.test_flush = true;
		assert_settled(&mut worker);
		assert_eq!((bytes_tier(&objects, k), bytes_tier(&objects, M)), (Fast, Fast));
	}

	/// Review m4, in both stores: a corrective that lands is counted in the
	/// cache's `reconcile_applied_*`, not as a promotion or a demotion. The
	/// heal promotes `K`; a FIFO overwrite built fast on a key placed slow is
	/// demoted by the reconcile (FIFO counts completed slow moves as
	/// demotions: `inline_demotion_accounting`). Red with the tag dropped
	/// (`notag`): the promotion and the demotion are counted.
	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn a_landed_corrective_is_counted_apart_from_promotions_and_demotions() {
		let _serialised = migration_test_lock::lock();

		// To fast: the heal.
		let (mut worker, objects) = make_worker(PaperPolicy::LruCompactHybrid);
		corrections_on(&worker);

		const K: HashedKey = 1;
		set(&mut worker, &objects, K, LEN, Fast);
		drain_and_apply(&mut worker);
		move_bytes(&objects, K, Slow);

		let before = worker.status.hybrid_stats();
		worker.handle_get(K, Some(Slow));
		let drain = drain_and_apply(&mut worker);
		assert_settled(&mut worker);
		let after = worker.status.hybrid_stats();

		assert_eq!(
			(after.promotions - before.promotions, after.reconcile_applied_to_fast - before.reconcile_applied_to_fast),
			(0, 1),
			"the heal landed: (promotions, correctives to fast)",
		);
		assert_eq!((of(&drain, K), correctives(&drain, K)), (vec![Fast], vec![Fast]), "one entry, the heal");

		// To slow: FIFO, an overwrite built fast on a key placed slow.
		let (mut worker, objects) = make_worker(PaperPolicy::FifoCompactHybrid);

		fill(&mut worker, &objects, 1..=24, LEN);
		assert_eq!((placement(&worker, K), bytes_tier(&objects, K)), (Some(Slow), Slow), "demoted");

		let before = worker.status.hybrid_stats();
		set(&mut worker, &objects, K, LEN + 100, Fast);
		let drain = drain_and_apply(&mut worker);
		assert_settled(&mut worker);
		let after = worker.status.hybrid_stats();

		assert_eq!(
			(after.demotions - before.demotions, after.reconcile_applied_to_slow - before.reconcile_applied_to_slow),
			(0, 1),
			"the corrective landed: (demotions, correctives to slow)",
		);
		assert_eq!((of(&drain, K), correctives(&drain, K)), (vec![Slow], vec![Slow]), "one entry, the corrective");
	}

	/// Race (a), promotion side, deterministically, in both stores (LFU keeps
	/// an existing key's PHYSICAL tier on a re-set). A hit promotes slow `K`,
	/// and the promotion is parked after its copy. The client overwrites `K`:
	/// `admission_tier` reads the bytes' tier -- still slow -- and the new
	/// value is built there; released, the parked swap loses to the overwrite.
	/// The stack places `K` fast, its bytes are slow, nothing is queued: the
	/// reconcile of the overwrite's `Set` queues the one promotion that fixes
	/// it. The swap LOSING stands in for a swap landing between the read and
	/// the insert, which no hook can pause: either way the new value is built
	/// from a read the migration has made stale, and ends in the same state.
	/// Red with the reconcile off.
	#[test]
	fn race_a_an_overwrite_that_beats_its_keys_promotion_is_promoted_by_the_reconcile() {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::LfuCompactHybrid);

		if !queue_or_skip(&worker, "race_a_an_overwrite_that_beats_its_keys_promotion_is_promoted_by_the_reconcile") {
			return;
		}

		fill(&mut worker, &objects, 1..=32, LEN);

		const K: HashedKey = 32;
		assert_eq!((placement(&worker, K), bytes_tier(&objects, K)), (Some(Slow), Slow));

		let status = worker.status.clone();
		let overhead_manager = worker.overhead_manager.clone();

		let (entered, release) = after_copy::arm(K);

		let hit = {
			let objects = objects.clone();

			std::thread::spawn(move || {
				worker.handle_get(K, Some(bytes_tier(&objects, K)));
				let drain = drain_and_apply(&mut worker);
				(worker, drain)
			})
		};

		entered
			.recv_timeout(Duration::from_secs(10))
			.expect("K's promotion never reached the park point");

		let built = admission_tier(PaperPolicy::LfuCompactHybrid, K, &status, &objects);
		assert_eq!(built, Slow, "admission_tier read the bytes' tier before the swap");

		let published = publish(&status, &overhead_manager, &objects, K, LEN + 500, built);

		release.send(()).unwrap();
		let (mut worker, drain) = hit.join().unwrap();

		assert_eq!(of(&drain, K), vec![Fast], "the hit promoted K");
		assert_eq!(bytes_tier(&objects, K), Slow, "its swap lost to the overwrite");
		assert_eq!(placement(&worker, K), Some(Fast));

		handle(&mut worker, K, published);

		assert_eq!(of(&drain_and_apply(&mut worker), K), vec![Fast], "exactly one corrective");
		assert_eq!(bytes_tier(&objects, K), Fast);
		assert_settled(&mut worker);
	}

	/// Race (a), demotion side, in both stores (FIFO keeps an existing key's
	/// physical tier on a re-set): a settle demotes `K` (since S5 a shrink of
	/// the fast tier: the admission of a value twice the tier this used is
	/// placed slow, with no settle), parked after its copy; the client overwrites `K` reading its bytes still fast, and builds
	/// the new value in DRAM; the demotion's swap loses. The stack places `K`
	/// slow with its bytes in DRAM -- stranded -- until the reconcile of the
	/// overwrite's `Set` demotes it. Red with the reconcile off.
	#[test]
	fn race_a_an_overwrite_that_beats_its_keys_demotion_is_demoted_by_the_reconcile() {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::FifoCompactHybrid);

		if !queue_or_skip(&worker, "race_a_an_overwrite_that_beats_its_keys_demotion_is_demoted_by_the_reconcile") {
			return;
		}

		const K: HashedKey = 1;

		fill(&mut worker, &objects, K..=4, LEN);
		assert_eq!((placement(&worker, K), bytes_tier(&objects, K)), (Some(Fast), Fast));

		let status = worker.status.clone();
		let overhead_manager = worker.overhead_manager.clone();

		let (entered, release) = after_copy::arm(K);

		// A settle that demotes K: the fast tier shrunk, then restored (S5
		// places this fixture's old trigger, a value twice the tier, slow with
		// no settle).
		let admitting = std::thread::spawn(move || {
			shrink_fast(&mut worker);
			let drain = drain_and_apply(&mut worker);
			restore_fast(&mut worker);
			(worker, drain)
		});

		entered
			.recv_timeout(Duration::from_secs(10))
			.expect("K's demotion never reached the park point");

		let built = admission_tier(PaperPolicy::FifoCompactHybrid, K, &status, &objects);
		assert_eq!(built, Fast, "admission_tier read the bytes' tier before the swap");

		let published = publish(&status, &overhead_manager, &objects, K, LEN + 500, built);

		release.send(()).unwrap();
		let (mut worker, drain) = admitting.join().unwrap();

		assert_eq!(of(&drain, K), vec![Slow], "the settle demoted K");
		assert_eq!(bytes_tier(&objects, K), Fast, "its swap lost to the overwrite");
		assert_eq!(placement(&worker, K), Some(Slow));

		handle(&mut worker, K, published);

		assert_eq!(of(&drain_and_apply(&mut worker), K), vec![Slow], "exactly one corrective");
		assert_eq!(bytes_tier(&objects, K), Slow);
		assert_settled(&mut worker);
	}

	/// The heal end to end, in both stores: through a real cache, so the
	/// served tier is the one the cache reads off its snapshot and sends --
	/// through `get` for one key and `get_into` for another, each a producer
	/// of its own. Two values moved to the slow tier behind the stack's back
	/// are seen lagging by `PaperCache::placement_audit`; one `get` of the
	/// first and one `get_into` of the second -- each served from the slow
	/// tier -- and the worker promotes both. Red when either producer reports
	/// its hit served fast (`servedfast_get`, `servedfast_getinto`).
	#[test]
	fn a_get_served_from_the_slow_tier_heals_its_value_through_the_cache() {
		let _serialised = migration_test_lock::lock();

		// The per-object metadata model (S5): at this toy fast tier the MEASURED
		// M of the cache's own structures would leave the strict key ceiling
		// no room, and every new key would fail with `MetadataOverflow`.
		let _per_object = crate::object::overhead::test_overheads::per_object();

		let cache = crate::PaperCache::<u64, TieredBuffer>::new(
			1 << 20,
			crate::CacheTierSize::Bytes(FAST),
			PaperPolicy::LruCompactHybrid,
		)
		.expect("an LRU hybrid cache");

		// The heal: corrections on.
		cache.status.set_corrections(true);

		const K: u64 = 1;
		const L: u64 = 2;
		cache.set(K, &[1u8; LEN], None).expect("set");
		cache.set(L, &[2u8; LEN], None).expect("set");

		let wait = |what: &str, done: &dyn Fn() -> bool| {
			let deadline = std::time::Instant::now() + Duration::from_secs(10);

			while !done() {
				assert!(std::time::Instant::now() < deadline, "{what}");
				std::thread::sleep(Duration::from_millis(1));
			}
		};

		wait("the worker never took the sets", &|| cache.hybrid_stats().fast_objects == 2);
		assert_eq!((cache.tier_of(&K), cache.tier_of(&L)), (Some(Fast), Some(Fast)));

		move_bytes(&cache.objects, cache.hash_key(&K), Slow);
		move_bytes(&cache.objects, cache.hash_key(&L), Slow);

		let audit = cache.placement_audit().expect("an audit");
		assert_eq!((audit.lagging, audit.stranded), (2, 0), "{audit:?}");

		cache.get(&K).expect("a hit");
		let mut out = Vec::new();
		cache.get_into(&L, &mut out).expect("a hit");
		assert_eq!(out, vec![2u8; LEN]);

		wait("the slow-served get was never healed", &|| cache.tier_of(&K) == Some(Fast));
		wait("the slow-served get_into was never healed", &|| cache.tier_of(&L) == Some(Fast));
		assert!(cache.placement_audit().expect("an audit").is_clean());
		assert_eq!(cache.migrations_in_flight(), 0, "and the buckets balance");
	}

	/// The audit's classes and units, in both stores. After a workload that
	/// demoted some keys every key agrees; then one value placed slow is moved
	/// to DRAM and one placed fast to CXL behind the stack's back, and -- in
	/// the split stores, where the map and the stack are two structures -- one
	/// value is put in the map the stack never saw. Each is reported once with
	/// its own charge, and the per-tier totals are the tags' own. Red with
	/// `PlacementAudit::record`'s stranded and lagging arms swapped
	/// (`auditswap`), and in the split builds with its untracked arm dropped
	/// (`auditnountracked`). In the merged store the untracked value is one
	/// the client published and the worker has not linked.
	#[test]
	fn the_audit_reports_each_misplaced_value_once_with_its_charge() {
		let _serialised = migration_test_lock::lock();

		let (mut worker, objects) = make_worker(PaperPolicy::LruCompactHybrid);

		// Distinct lengths, so a value counted in the wrong class shows.
		let lens: Vec<(HashedKey, usize)> =
			(1..=24).map(|key| (key, 300 + 97 * key as usize)).collect();

		for &(key, len) in &lens {
			set(&mut worker, &objects, key, len, Fast);
			drain_and_apply(&mut worker);
		}

		let clean = worker.placement_audit();
		assert!(clean.is_clean(), "{clean:?}");
		assert!(clean.fast > 0 && clean.slow > 0, "the workload kept some fast and demoted some: {clean:?}");

		let charge = |len: usize| value_charge::<u64>(len as u32);

		let stranded = *lens.iter().find(|(key, _)| placement(&worker, *key) == Some(Slow)).unwrap();
		let lagging = *lens.iter().rev().find(|(key, _)| placement(&worker, *key) == Some(Fast)).unwrap();

		move_bytes(&objects, stranded.0, Fast);
		move_bytes(&objects, lagging.0, Slow);

		let untracked = {
			const U: HashedKey = 1_000;
			const U_LEN: usize = 5_000;

			objects.insert(U, Object::new_in(U, &[0u8; U_LEN], Fast, None));
			Some(charge(U_LEN))
		};

		let (mut fast, mut fast_bytes, mut slow, mut slow_bytes) = (0, 0, 0, 0);

		for &(key, len) in &lens {
			match bytes_tier(&objects, key) {
				Fast => (fast, fast_bytes) = (fast + 1, fast_bytes + charge(len)),
				Slow => (slow, slow_bytes) = (slow + 1, slow_bytes + charge(len)),
			}
		}

		if let Some(bytes) = untracked {
			(fast, fast_bytes) = (fast + 1, fast_bytes + bytes);
		}

		assert_eq!(
			worker.placement_audit(),
			PlacementAudit {
				live: lens.len() as u64 + untracked.is_some() as u64,
				fast,
				fast_bytes,
				slow,
				slow_bytes,
				stranded: 1,
				stranded_bytes: charge(stranded.1),
				lagging: 1,
				lagging_bytes: charge(lagging.1),
				untracked: untracked.is_some() as u64,
				untracked_bytes: untracked.unwrap_or(0),
			},
		);
	}
}

/// `tiered_object_map`: the production migration swap (`apply_migration`, the
/// path the consumers take) racing sets, deletes and reads on the same keys.
/// Every row stays in the table of its value's tier, the stats add up, and no
/// set is lost to a migration (a swap lands only on the value it copied).
#[cfg(all(test, feature = "tiered_object_map"))]
mod tiered_map_migration_tests {
	use std::sync::{Arc, atomic::{AtomicBool, Ordering}};

	use crate::{HashedKey, ObjectMapRef, Tier, TieredBuffer};
	use crate::object::Object;
	use crate::removal::Removal;
	use super::migstats;
	use super::migration_queue::apply_migration;

	const KEYS: u64 = 256;
	const LEN: usize = 200;

	fn key(i: u64) -> HashedKey {
		i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1
	}

	#[test]
	#[cfg_attr(not(feature = "stats"), ignore = "asserts on stats-only counters: needs the `stats` feature")]
	fn migrations_racing_set_del_get_keep_every_row_in_its_table() {
		let _serialised = super::migration_test_lock::lock();

		let objects: ObjectMapRef<u64, TieredBuffer> = crate::new_hybrid_object_map();
		let stats = Arc::new(migstats::Stats::default());
		let stop = Arc::new(AtomicBool::new(false));

		for i in 0..KEYS {
			objects.insert(key(i), Object::new_in(key(i), &[1u8; LEN], Tier::Fast, None));
		}

		let mut threads = Vec::new();

		// Four migrators: flip random keys between the tiers.
		for t in 0..4u64 {
			let (objects, stats, stop) = (objects.clone(), stats.clone(), stop.clone());

			threads.push(std::thread::spawn(move || {
				let mut x = (t + 1).wrapping_mul(0x2545_F491_4F6C_DD1D);
				let mut n = 0u64;

				while !stop.load(Ordering::Relaxed) || n < 20_000 {
					x ^= x << 13;
					x ^= x >> 7;
					x ^= x << 17;

					let tier = if x & 1 == 0 { Tier::Fast } else { Tier::Slow };
					apply_migration(&objects, key(x % KEYS), tier, &stats);
					n += 1;

					if n >= 200_000 {
						break;
					}
				}
			}));
		}

		// Two setters (a byte that names the writer and a sequence), one
		// deleter, one reader.
		let mut clients = Vec::new();

		for t in 0..4u64 {
			let objects = objects.clone();

			clients.push(std::thread::spawn(move || {
				let mut x = (t + 11).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;

				for _ in 0..30_000 {
					x ^= x << 13;
					x ^= x >> 7;
					x ^= x << 17;

					let k = key(x % KEYS);
					let tier = if x & 2 == 0 { Tier::Fast } else { Tier::Slow };

					match t {
						0 | 1 => {
							let mark = (t as u8 + 2, (x >> 8) as u8);
							let mut bytes = [mark.1; LEN];
							bytes[0] = mark.0;
							objects.insert(k, Object::new_in(k, &bytes, tier, None));

							// The set is visible (or a later set/del already
							// replaced it): a migration never brings back an
							// older value over it.
							if let Some(object) = objects.get_ref(&k) {
								let first = object.bytes()[0];
								assert!(first == 1 || first == 2 || first == 3, "a value no set wrote: {first}");
							}
						},
						2 => {
							let _ = Removal::take_if(&*objects, &k, |_| x & 4 == 0);
						},
						_ => {
							if let Some(object) = objects.get_ref(&k) {
								let bytes = object.bytes();
								assert!(bytes[1..].iter().all(|&b| b == bytes[1]), "a torn value");
							}
						},
					}
				}
			}));
		}

		for client in clients {
			client.join().expect("a client panicked");
		}

		stop.store(true, Ordering::Relaxed);

		for thread in threads {
			thread.join().expect("a migrator panicked");
		}

		let audit = objects.audit();
		assert_eq!((audit.misplaced_in_fast, audit.misplaced_in_slow), (0, 0), "{audit:?}");
		assert_eq!(audit.fast_rows + audit.slow_rows, objects.len() as u64);

		let applied = stats.mig_applied.load(Ordering::Relaxed);
		assert!(applied > 0, "no migration landed");
		assert!(objects.moves() >= applied, "every applied migration moved its row");
		assert_eq!(objects.table_bytes(), objects.table_bytes_by_layout());
	}

	/// A migration whose copy is overtaken by a set does not land, and the
	/// set's row is where its value is.
	#[test]
	fn a_set_during_the_copy_supersedes_the_migration() {
		let _serialised = super::migration_test_lock::lock();

		const K: HashedKey = 0x5EED_0001;

		let objects: ObjectMapRef<u64, TieredBuffer> = crate::new_hybrid_object_map();
		objects.insert(K, Object::new_in(K, &[1u8; LEN], Tier::Fast, None));

		let (entered, release) = super::migration_queue::after_copy::arm(K);
		let migrating = objects.clone();
		let migration = std::thread::spawn(move || {
			apply_migration(&migrating, K, Tier::Slow, &migstats::Stats::default())
		});

		entered.recv_timeout(std::time::Duration::from_secs(10)).expect("the migration never parked");
		objects.insert(K, Object::new_in(K, &[2u8; LEN], Tier::Fast, None));
		release.send(()).expect("release");

		assert!(!migration.join().expect("the migration panicked"), "superseded");
		assert_eq!(objects.table_of(&K), Some(Tier::Fast));
		assert_eq!(objects.get_ref(&K).unwrap().bytes()[0], 2);
		assert_eq!(objects.moves(), 0);
	}
}
