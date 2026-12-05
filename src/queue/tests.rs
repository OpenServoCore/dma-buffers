extern crate std;

use std::boxed::Box;
use std::vec;
use std::vec::Vec;

use super::{Error, GrantR, Queue};

const SEEDS: u64 = if cfg!(miri) { 3 } else { 200 };
const STEPS: usize = if cfg!(miri) { 400 } else { 20_000 };

struct Rng(u64);

impl Rng {
    fn new(seed: u64, mix: u64) -> Self {
        Self(seed.wrapping_mul(mix) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

/// Heap storage that a test hands to a queue as storage for the rest of the
/// program, freed when the test ends. A leaked `Box` would do, but Miri
/// reports it as a leak.
struct Heap<const N: usize>(*mut [u8; N]);

impl<const N: usize> Heap<N> {
    fn new(fill: u8) -> Self {
        Self(Box::into_raw(Box::new([fill; N])))
    }

    /// Returns a queue over the storage. A test does not use the queue after
    /// it drops `self`.
    fn queue<const ALIGN: usize>(&self) -> Queue<N, ALIGN> {
        // SAFETY: the storage lives until `self` drops, and only the queue
        // uses it until then.
        unsafe { Queue::from_ptr(self.0) }
    }

    fn base(&self) -> usize {
        self.0 as *const u8 as usize
    }

    /// The storage offset and the length of `read`.
    fn at(&self, read: &GrantR<N>) -> (usize, usize) {
        (read.as_ptr() as usize - self.base(), read.len())
    }
}

impl<const N: usize> Drop for Heap<N> {
    fn drop(&mut self) {
        // SAFETY: `self.0` came from `Box::into_raw`, and no queue over it is
        // used any more.
        drop(unsafe { Box::from_raw(self.0) });
    }
}

/// A bip buffer of fixed-size slots, written separately from `Queue`: a
/// slot of `SLOT` bytes, a wrap mark as an `Option`, `%` for the storage
/// offset and `next_multiple_of` for the realign. `end_rule` false lets a
/// slot end on the storage end, the case `Queue` forbids.
struct Reference<const N: usize, const SLOT: usize> {
    head: usize,
    sent: usize,
    tail: usize,
    mark: Option<usize>,
    slot: usize,
    end_rule: bool,
    storage: Vec<u8>,
}

impl<const N: usize, const SLOT: usize> Reference<N, SLOT> {
    fn new(end_rule: bool) -> Self {
        Self {
            head: 0,
            sent: 0,
            tail: 0,
            mark: None,
            slot: 0,
            end_rule,
            storage: vec![0; N],
        }
    }

    fn clear(&mut self) {
        let storage = core::mem::take(&mut self.storage);
        *self = Self {
            storage,
            ..Self::new(self.end_rule)
        };
    }

    fn has_unsent(&self) -> bool {
        self.sent != self.tail
    }

    fn has_slot(&self) -> bool {
        self.next_slot().is_some()
    }

    fn next_slot(&self) -> Option<usize> {
        let t = self.tail;
        let left = N - t % N;
        let fits = if self.end_rule {
            left > SLOT
        } else {
            left >= SLOT
        };
        let at = if fits { t } else { t.wrapping_add(left) };
        (at.wrapping_add(SLOT).wrapping_sub(self.head) <= N).then_some(at)
    }

    fn slot(&mut self) -> Option<&mut [u8]> {
        let at = self.next_slot()?;
        self.slot = at;
        let p = at % N;
        Some(&mut self.storage[p..p + SLOT])
    }

    fn commit(&mut self, len: usize) {
        assert!(len <= SLOT);
        if self.slot != self.tail {
            assert!(self.mark.is_none(), "a second wrap in flight");
            self.mark = Some(self.tail);
            self.pass_mark();
        }
        self.tail = self.slot.wrapping_add(len);
        self.slot = self.tail;
    }

    fn take(&mut self, max: usize, align: usize) -> (usize, usize) {
        let end = self.mark.unwrap_or(self.tail);
        let n = end.wrapping_sub(self.sent).min(max);
        let at = self.sent % N;
        self.sent = self.sent.wrapping_add(n);
        if n < max && self.sent == self.tail {
            self.tail = self.tail.next_multiple_of(align);
            self.sent = self.tail;
        }
        self.pass_mark();
        (at, n)
    }

    fn release(&mut self) {
        self.head = self.sent;
        if self.head == self.tail {
            self.clear();
        }
    }

    fn pass_mark(&mut self) {
        if self.mark == Some(self.sent) {
            self.sent = self.sent.wrapping_add(N - self.sent % N);
            self.mark = None;
        }
    }
}

/// `reserve` / `commit` / `take` / `release` give the same read grants as the
/// reference with the end rule, step for step.
#[test]
fn the_queue_matches_the_reference_step_for_step() {
    const N: usize = 4096;
    const SLOT: usize = 300;
    const ALIGN: usize = 4;
    for seed in 1..SEEDS {
        let mut r = Rng::new(seed, 0x9E37_79B9_7F4A_7C15);
        let mut t = Reference::<N, SLOT>::new(true);
        let s = Heap::<N>::new(0);
        let mut q = s.queue::<ALIGN>();
        let mut in_flight = false;
        for _ in 0..STEPS {
            match r.below(4) {
                0 | 1 => {
                    let len = 1 + r.below(SLOT);
                    let rec = r.bytes(len);
                    let want = t.slot().is_some();
                    let got = q.reserve(SLOT);
                    assert_eq!(got.is_ok(), want);
                    if let Ok(mut g) = got {
                        g[..len].copy_from_slice(&rec);
                        g.commit(len);
                        t.slot().unwrap()[..len].copy_from_slice(&rec);
                        t.commit(len);
                    } else {
                        assert_eq!(got.unwrap_err(), Error::Full);
                    }
                }
                2 if !in_flight => {
                    let max = if r.below(2) == 0 { 64 } else { 512 };
                    let (at, len) = t.take(max, ALIGN);
                    let got = q.take(max);
                    assert_eq!(s.at(&got), (at, len));
                    assert_eq!(q.bytes(&got), &t.storage[at..at + len]);
                    in_flight = true;
                }
                3 if in_flight => {
                    t.release();
                    q.release();
                    in_flight = false;
                }
                _ => {}
            }
            assert_eq!(!q.is_empty(), t.has_unsent());
            assert_eq!(q.can_reserve(SLOT), t.has_slot());
        }
    }
}

/// Mixed `reserve` and `reserve_up_to` of any size, against the model
/// "the read grants, concatenated, are the commits, concatenated". Every read grant is
/// aligned and inside the storage, no grant covers a byte in flight, and no
/// padding is sent.
#[test]
fn reserve_and_reserve_up_to_keep_the_stream() {
    const N: usize = 256;
    const ALIGN: usize = 4;
    for seed in 1..SEEDS {
        let mut r = Rng::new(seed, 0xD1B5_4A32_D192_ED03);
        let s = Heap::<N>::new(0);
        let mut q = s.queue::<ALIGN>();
        let base = s.base();
        let mut wrote: Vec<u8> = Vec::new();
        let mut sent: Vec<u8> = Vec::new();
        let mut in_flight: Vec<GrantR<N>> = Vec::new();
        for _ in 0..STEPS {
            match r.below(5) {
                0 | 1 => {
                    let want = r.below(300);
                    let exact = r.below(2) == 0;
                    let can = q.can_reserve(want);
                    let g = if exact {
                        q.reserve(want)
                    } else {
                        q.reserve_up_to(want)
                    };
                    if exact {
                        assert_eq!(g.is_ok(), can);
                        if want >= N {
                            assert_eq!(g.as_ref().err(), Some(&Error::TooLarge));
                        }
                    } else if let Err(e) = &g {
                        assert_eq!(*e, Error::Full);
                    }
                    if let Ok(mut g) = g {
                        if exact {
                            assert_eq!(g.len(), want);
                        } else {
                            assert!(g.len() <= want);
                        }
                        let at = g.as_ptr() as usize - base;
                        assert!(at + g.len() < N, "a grant ends before the storage end");
                        for grant in &in_flight {
                            assert!(
                                at + g.len() <= s.at(grant).0 || s.at(grant).0 + grant.len() <= at,
                                "a grant over bytes in flight"
                            );
                        }
                        let used = r.below(g.len() + 1);
                        let rec = r.bytes(used);
                        g[..used].copy_from_slice(&rec);
                        g.commit(used);
                        wrote.extend_from_slice(&rec);
                    }
                }
                2 | 3 => {
                    let max = [0, 1, 3, 4, 16, 64, 1000][r.below(7)];
                    let got = q.take(max);
                    assert_eq!(s.at(&got).0 % ALIGN, 0);
                    assert!(s.at(&got).0 + got.len() <= N);
                    assert!(got.len() <= max);
                    sent.extend_from_slice(q.bytes(&got));
                    in_flight.push(got);
                }
                _ => {
                    q.release();
                    in_flight.clear();
                }
            }
            assert_eq!(
                &sent[..],
                &wrote[..sent.len()],
                "the read grants are the commits, in order"
            );
            assert_eq!(q.is_empty(), sent.len() == wrote.len());
        }
    }
}

/// The adapter-sized driver that makes a slot end on the storage end: two
/// short records that move the write position off a multiple of 64, a row
/// of 300-byte records up to the end, then packets of 64 with a record at
/// the base whenever there is room. Returns the end of the furthest read grant.
fn drive_to_the_end<M: Model>(m: &mut M) -> usize {
    m.record(7);
    m.take(64);
    m.release();
    m.record(7);
    m.take(64);
    m.record(296);
    m.release();
    for _ in 0..11 {
        m.record(300);
    }
    m.record(192);
    m.record(300);
    let mut furthest = 0;
    for _ in 0..80 {
        let (at, n) = m.take(64);
        m.release();
        furthest = furthest.max(at + n);
        if m.has_slot() && !m.has_unsent() {
            break;
        }
        if m.has_slot() {
            m.record(10);
        }
    }
    furthest
}

trait Model {
    fn record(&mut self, len: usize) -> bool;
    fn take(&mut self, max: usize) -> (usize, usize);
    fn release(&mut self);
    fn has_slot(&self) -> bool;
    fn has_unsent(&self) -> bool;
}

impl Model for Reference<4096, 300> {
    fn record(&mut self, len: usize) -> bool {
        let ok = self.slot().is_some();
        if ok {
            self.commit(len);
        }
        ok
    }
    fn take(&mut self, max: usize) -> (usize, usize) {
        Reference::take(self, max, 4)
    }
    fn release(&mut self) {
        Reference::release(self);
    }
    fn has_slot(&self) -> bool {
        Reference::has_slot(self)
    }
    fn has_unsent(&self) -> bool {
        Reference::has_unsent(self)
    }
}

// The queue comes first, so it drops before its storage.
struct WithStorage(Queue<4096, 4>, Heap<4096>);

impl Model for WithStorage {
    fn record(&mut self, len: usize) -> bool {
        match self.0.reserve(300) {
            Ok(g) => {
                g.commit(len);
                true
            }
            Err(_) => false,
        }
    }
    fn take(&mut self, max: usize) -> (usize, usize) {
        let grant = self.0.take(max);
        self.1.at(&grant)
    }
    fn release(&mut self) {
        self.0.release();
    }
    fn has_slot(&self) -> bool {
        self.0.can_reserve(300)
    }
    fn has_unsent(&self) -> bool {
        !self.0.is_empty()
    }
}

/// Without the end rule, a slot that ends on the storage end and a record
/// behind it at the base make a read grant past the storage end. The queue keeps
/// every read grant inside on the same sequence.
#[test]
fn a_record_ending_on_the_storage_end_would_send_past_it() {
    let mut without = Reference::<4096, 300>::new(false);
    assert!(drive_to_the_end(&mut without) > 4096);
    let mut with = Reference::<4096, 300>::new(true);
    assert!(drive_to_the_end(&mut with) <= 4096);
    let s = Heap::new(0);
    let mut q = WithStorage(s.queue(), s);
    assert!(drive_to_the_end(&mut q) <= 4096);
}

#[test]
fn a_grant_holds_at_most_n_minus_1_bytes() {
    let s = Heap::<16>::new(0);
    let mut q = s.queue::<1>();
    assert_eq!(q.reserve(16).err(), Some(Error::TooLarge));
    assert_eq!(q.reserve(15).map(|g| g.len()), Ok(15));
    assert_eq!(q.reserve_up_to(usize::MAX).map(|g| g.len()), Ok(15));
}

#[test]
fn a_reserve_past_the_storage_is_refused() {
    let s = Heap::<16>::new(0);
    let mut q = s.queue::<1>();
    assert_eq!(q.reserve(17).err(), Some(Error::TooLarge));
    assert_eq!(q.reserve(usize::MAX - 3).err(), Some(Error::TooLarge));
    assert_eq!(q.reserve(usize::MAX).err(), Some(Error::TooLarge));
    assert!(!q.can_reserve(16));
    assert!(!q.can_reserve(usize::MAX));
}

#[test]
fn a_full_queue_refuses_until_release() {
    let s = Heap::<16>::new(0);
    let mut q = s.queue::<1>();
    q.reserve(10).unwrap().commit(10);
    assert_eq!(q.reserve(10).err(), Some(Error::Full));
    assert!(!q.can_reserve(10));
    assert_eq!(q.take(16).len(), 10);
    assert_eq!(q.reserve(10).err(), Some(Error::Full), "still in flight");
    q.release();
    assert!(q.can_reserve(10));
    assert_eq!(q.reserve(10).map(|g| g.len()), Ok(10));
}

#[test]
fn a_cleared_queue_starts_at_the_base() {
    let s = Heap::<4096>::new(0);
    let mut q = s.queue::<4>();
    q.reserve(300).unwrap().commit(100);
    q.take(64);
    q.clear();
    assert!(q.is_empty());
    let mut g = q.reserve(300).unwrap();
    g[..3].copy_from_slice(&[1, 2, 3]);
    g.commit(3);
    let grant = q.take(64);
    assert_eq!(s.at(&grant).0, 0);
    assert_eq!(q.bytes(&grant), [1, 2, 3]);
}

#[test]
fn a_short_run_moves_the_write_position_to_a_multiple_of_align() {
    let s = Heap::<4096>::new(0);
    let mut q = s.queue::<4>();
    q.reserve(300).unwrap().commit(7);
    let grant = q.take(64);
    assert_eq!(s.at(&grant), (0, 7));
    q.reserve(300).unwrap().commit(5);
    let grant = q.take(64);
    assert_eq!(s.at(&grant), (8, 5), "one byte skipped");
}

#[test]
fn records_are_packed_while_bytes_wait() {
    let s = Heap::<64>::new(0);
    let mut q = s.queue::<4>();
    q.reserve(8).unwrap().commit(3);
    q.reserve(8).unwrap().commit(3);
    let grant = q.take(64);
    assert_eq!(s.at(&grant), (0, 6));
}

#[test]
fn an_idle_queue_returns_to_the_base() {
    let s = Heap::<4096>::new(0);
    let mut q = s.queue::<4>();
    q.reserve(300).unwrap().commit(70);
    q.take(64);
    q.release();
    q.take(64);
    q.release();
    assert_eq!(s.at(&q.take(64)), (0, 0), "nothing queued, at the base");
}

#[test]
fn a_dropped_grant_queues_nothing() {
    let s = Heap::<64>::new(0);
    let mut q = s.queue::<1>();
    {
        let mut g = q.reserve(8).unwrap();
        g.fill(1);
    }
    assert!(q.is_empty());
    let _ = q.reserve_up_to(8).unwrap();
    assert!(q.is_empty());
    assert_eq!(q.take(64).len(), 0);
}

#[test]
fn a_commit_of_0_queues_nothing() {
    let s = Heap::<64>::new(0);
    let mut q = s.queue::<1>();
    q.reserve(8).unwrap().commit(0);
    assert!(q.is_empty());
}

#[test]
fn a_commit_past_the_grant_queues_the_grant() {
    let s = Heap::<64>::new(0);
    let mut q = s.queue::<1>();
    q.reserve(8).unwrap().commit(100);
    assert_eq!(q.take(64).len(), 8);
}

#[test]
fn a_record_that_does_not_fit_before_the_end_starts_at_the_base() {
    let s = Heap::<16>::new(0);
    let mut q = s.queue::<1>();
    let mut g = q.reserve(10).unwrap();
    g.fill(1);
    g.commit(10);
    assert_eq!(q.take(16).len(), 10);
    q.reserve(1).unwrap().commit(1); // 10..11, keeps the queue busy
    q.release();
    // 5 bytes before the end, but a grant of 5 would end on it.
    let base = s.base();
    let mut g = q.reserve(5).unwrap();
    assert_eq!(g.as_ptr() as usize - base, 0);
    g.fill(2);
    g.commit(5);
    let first = q.take(16);
    assert_eq!(s.at(&first), (10, 1), "the read grant stops at the wrap");
    let second = q.take(16);
    assert_eq!(s.at(&second), (0, 5), "the skipped bytes are not sent");
    assert_eq!(q.bytes(&second), [2; 5]);
}

#[test]
fn reserve_up_to_stops_before_the_storage_end() {
    let s = Heap::<16>::new(0);
    let mut q = s.queue::<1>();
    q.reserve(10).unwrap().commit(10);
    assert_eq!(q.reserve_up_to(16).map(|g| g.len()), Ok(5));
    assert_eq!(q.reserve_up_to(3).map(|g| g.len()), Ok(3));
}

#[test]
fn reserve_up_to_on_the_last_byte_starts_at_the_base() {
    let s = Heap::<16>::new(0);
    let mut q = s.queue::<1>();
    q.reserve(15).unwrap().commit(15);
    assert_eq!(q.take(16).len(), 15);
    q.release();
    // Idle: back at the base.
    q.reserve(15).unwrap().commit(15);
    q.take(4);
    q.release();
    // Bytes 4..15 wait, the write position is on the last byte.
    let base = s.base();
    let g = q.reserve_up_to(16).unwrap();
    assert_eq!(g.as_ptr() as usize - base, 0);
    assert_eq!(g.len(), 4);
    g.commit(4);
    assert_eq!(s.at(&q.take(16)), (4, 11));
    assert_eq!(s.at(&q.take(16)), (0, 4));
}

#[test]
fn reserve_up_to_is_full_while_bytes_wait_everywhere() {
    let s = Heap::<16>::new(0);
    let mut q = s.queue::<1>();
    q.reserve(15).unwrap().commit(15);
    q.take(4);
    q.release();
    q.reserve_up_to(16).unwrap().commit(4);
    assert_eq!(q.reserve_up_to(16).err(), Some(Error::Full));
    assert_eq!(q.reserve(1).err(), Some(Error::Full));
}

#[test]
fn reserve_up_to_0_gives_an_empty_grant() {
    let s = Heap::<16>::new(0);
    let mut q = s.queue::<1>();
    let g = q.reserve_up_to(0).unwrap();
    assert!(g.is_empty());
    g.commit(5);
    assert!(q.is_empty());
}

#[test]
fn take_rounds_max_down_to_align() {
    let s = Heap::<64>::new(0);
    let mut q = s.queue::<4>();
    q.reserve(20).unwrap().commit(20);
    assert_eq!(s.at(&q.take(7)), (0, 4));
    assert_eq!(s.at(&q.take(3)), (4, 0));
    assert_eq!(s.at(&q.take(9)), (4, 8));
    assert_eq!(s.at(&q.take(64)), (12, 8));
}

#[test]
fn a_run_reports_its_bytes() {
    let s = Heap::<16>::new(0);
    let mut q = s.queue::<2>();
    let mut g = q.reserve(5).unwrap();
    g.copy_from_slice(b"hello");
    g.commit(5);
    let grant = q.take(16);
    assert_eq!(grant.as_ptr() as usize, s.base());
    assert_eq!(grant.len(), 5);
    assert!(!grant.is_empty());
    assert_eq!(q.bytes(&grant), b"hello");
    let empty = q.take(16);
    assert!(empty.is_empty());
    assert_eq!(q.bytes(&empty), b"");
}

#[test]
fn release_with_nothing_taken_changes_nothing() {
    let s = Heap::<16>::new(0);
    let mut q = s.queue::<1>();
    q.release();
    q.reserve(3).unwrap().commit(3);
    q.release();
    assert_eq!(s.at(&q.take(16)), (0, 3));
}

#[test]
fn a_grant_derefs_to_its_bytes() {
    let s = Heap::<16>::new(9);
    let mut q = s.queue::<1>();
    let mut g = q.reserve(4).unwrap();
    assert_eq!(&*g, [9; 4], "the old storage bytes");
    g[0] = 1;
    assert_eq!(g[0], 1);
    g.commit(4);
    let read = q.take(16);
    assert_eq!(q.bytes(&read), [1, 9, 9, 9]);
}

#[test]
fn new_takes_a_static_mut_reference() {
    static mut STORAGE: [u8; 16] = [0; 16];
    let storage = &raw mut STORAGE;
    // SAFETY: only this test uses `STORAGE`, and it makes one reference.
    let mut q = Queue::<16, 4>::new(unsafe { &mut *storage });
    assert!(q.is_empty());
    assert!(q.can_reserve(15));
    q.reserve(2).unwrap().copy_from_slice(b"ab");
    let mut g = q.reserve(2).unwrap();
    g.copy_from_slice(b"cd");
    g.commit(2);
    let read = q.take(16);
    assert_eq!(read.as_ptr(), (&raw const STORAGE).cast());
    assert_eq!(q.bytes(&read), b"cd");
}

#[test]
fn a_queue_can_be_a_static() {
    static mut STORAGE: [u8; 16] = [0; 16];
    // SAFETY: only `QUEUE` uses `STORAGE`.
    static mut QUEUE: Queue<16, 1> = unsafe { Queue::from_ptr(&raw mut STORAGE) };
    let queue = &raw mut QUEUE;
    // SAFETY: only this test uses `QUEUE`, and it makes one reference.
    let q = unsafe { &mut *queue };
    q.reserve(3).unwrap().commit(3);
    assert_eq!(q.take(16).len(), 3);
}

/// `Queue::bytes` is safe because a write grant, the only `&mut` to storage
/// bytes, borrows the queue `&mut` and so cannot exist while `bytes` borrows
/// it. A read grant kept past `release` names bytes that a later write grant
/// covers. Reading it afterwards gives the bytes committed last, with no
/// aliasing, which Miri checks here.
#[test]
fn a_stale_read_grant_reads_the_bytes_committed_last() {
    let s = Heap::<16>::new(0);
    let mut q = s.queue::<1>();
    let mut g = q.reserve(4).unwrap();
    g.copy_from_slice(b"abcd");
    g.commit(4);
    let stale = q.take(16);
    assert_eq!(q.bytes(&stale), b"abcd");
    q.release();
    let mut g = q.reserve(4).unwrap();
    assert_eq!(
        g.as_ptr() as usize,
        stale.as_ptr() as usize,
        "the same bytes"
    );
    g.copy_from_slice(b"wxyz");
    g.commit(4);
    assert_eq!(q.bytes(&stale), b"wxyz");
    let read = q.take(16);
    assert_eq!(read, stale);
    assert_eq!(q.bytes(&read), b"wxyz");
}

/// A read grant from another queue reads inside this queue's storage.
#[test]
fn a_read_grant_of_another_queue_stays_in_the_storage() {
    let s = Heap::<16>::new(1);
    let mut q = s.queue::<1>();
    let other = Heap::<16>::new(2);
    let mut o = other.queue::<1>();
    o.reserve(10).unwrap().commit(10);
    o.take(4);
    let foreign = o.take(16);
    assert_eq!(other.at(&foreign), (4, 6));
    let bytes = q.bytes(&foreign);
    let at = bytes.as_ptr() as usize - s.base();
    assert!(at + bytes.len() <= 16);
    assert!(bytes.iter().all(|&b| b == 1));
    q.reserve(3).unwrap().commit(3);
    let mine = q.take(16);
    assert!(o.bytes(&mine).len() <= 3);
}

#[test]
fn queues_and_read_grants_cross_threads() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Queue<16, 4>>();
    send_sync::<GrantR<16>>();
}

#[test]
fn a_read_grant_is_two_words() {
    use core::mem::size_of;
    assert_eq!(size_of::<GrantR<16>>(), 2 * size_of::<usize>());
    assert_eq!(size_of::<Option<GrantR<16>>>(), 2 * size_of::<usize>());
}

#[test]
fn the_errors_display() {
    assert_eq!(std::format!("{}", Error::Full), "queue is full");
    assert_eq!(
        std::format!("{}", Error::TooLarge),
        "reservation does not fit in the queue"
    );
}
