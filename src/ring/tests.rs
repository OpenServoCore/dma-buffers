extern crate std;

use std::format;
use std::vec::Vec;

use super::*;

const N: usize = 8;
type R8 = [u8; N];

/// The elements 10, 11, ..., 17. Nothing writes it.
static mut RING8: R8 = {
    let mut r = [0; N];
    let mut i = 0;
    while i < N {
        r[i] = 10 + i as u8;
        i += 1;
    }
    r
};

/// Returns a view of `storage` and a shared reference to it.
///
/// # Safety
///
/// `storage` is a `static mut` that nothing writes.
unsafe fn view<A: RingArray>(storage: *const A) -> (Ring<A>, &'static A) {
    // SAFETY: the caller's contract.
    unsafe { (Ring::from_ptr(storage), &*storage) }
}

fn ring8() -> (Ring<R8>, &'static R8) {
    // SAFETY: nothing writes `RING8`.
    unsafe { view(&raw const RING8) }
}

/// The elements of a region, read the long way: `ring[(pos + i) % N]`.
fn model(ring: &R8, pos: usize, len: usize) -> Vec<u8> {
    (0..len).map(|i| ring[(pos + i) % N]).collect()
}

fn pieces(r: &Region<'_, u8>) -> Vec<u8> {
    let (h, t) = r.segments();
    h.iter().chain(t).copied().collect()
}

#[test]
fn ring_constants_describe_the_array() {
    assert_eq!(<[u8; 8] as RingArray>::LEN, 8);
    assert_eq!(<[u8; 8] as RingArray>::MASK, 7);
    assert_eq!(<[u16; 1024] as RingArray>::MASK, 1023);
    assert_eq!(<[u32; 1] as RingArray>::MASK, 0);
}

#[test]
fn index_masks_a_position_of_any_width() {
    assert_eq!(Ring::<R8>::index(0), 0);
    assert_eq!(Ring::<R8>::index(13), 5);
    assert_eq!(Ring::<R8>::index(u16::MAX as usize), 7);
    assert_eq!(Ring::<R8>::index(u32::MAX as usize), 7);
    assert_eq!(Ring::<R8>::index(usize::MAX), 7);
}

#[test]
fn dist_is_lap_blind() {
    assert_eq!(Ring::<R8>::dist(3, 3), 0);
    assert_eq!(Ring::<R8>::dist(3, 5), 2);
    assert_eq!(Ring::<R8>::dist(6, 1), 3);
    assert_eq!(Ring::<R8>::dist(3, 3 + N), 0);
    assert_eq!(Ring::<R8>::dist(usize::MAX, 1), 2);
}

#[test]
fn laps_counts_a_full_ring_as_one() {
    assert_eq!(Ring::<R8>::laps(0), 0);
    assert_eq!(Ring::<R8>::laps(7), 0);
    assert_eq!(Ring::<R8>::laps(8), 1);
    assert_eq!(Ring::<R8>::laps(17), 2);
    assert_eq!(Ring::<[u8; 1]>::laps(5), 5);
    assert_eq!(Ring::<[u8; 1024]>::laps(u32::MAX), u32::MAX >> 10);
}

#[test]
fn at_and_array_read_modulo_the_ring() {
    let (ring, r) = ring8();
    for pos in 0..3 * N {
        assert_eq!(ring.at(pos), r[pos % N]);
        assert_eq!(ring.array::<1>(pos), [r[pos % N]]);
        assert_eq!(ring.array::<2>(pos), [r[pos % N], r[(pos + 1) % N]]);
        let four: [u8; 4] = core::array::from_fn(|k| r[(pos + k) % N]);
        assert_eq!(ring.array::<4>(pos), four);
    }
    assert_eq!(ring.array::<0>(5), []);
    assert_eq!(ring.array::<2>(usize::MAX), [r[7], r[0]]);
}

#[test]
fn from_ptr_reads_the_same_storage() {
    let r = ring8().1;
    // SAFETY: nothing writes `RING8`.
    let ring = unsafe { Ring::<R8>::from_ptr(&raw const RING8) };
    assert_eq!(ring.as_ptr(), r.as_ptr());
    assert_eq!(ring.array::<4>(6), [16, 17, 10, 11]);
    assert_eq!(ring.region(6, 4), Region::from(&[16u8, 17, 10, 11][..]));
}

#[test]
fn observe_returns_its_position() {
    let ring = ring8().0;
    assert_eq!(ring.observe(12345), 12345);
}

#[test]
fn region_clamps_its_length_to_the_ring() {
    let (ring, r) = ring8();
    assert_eq!(ring.region(3, N).len(), N);
    assert_eq!(ring.region(3, N + 1).len(), N);
    assert_eq!(ring.region(3, usize::MAX).len(), N);
    assert_eq!(pieces(&ring.region(3, usize::MAX)), model(r, 3, N));
}

#[test]
fn region_reads_as_the_modular_ring() {
    let (ring, r) = ring8();
    for pos in 0..2 * N {
        for len in 0..=N + 1 {
            let reg = ring.region(pos, len);
            let len = len.min(N);
            let want = model(r, pos, len);
            assert_eq!(reg.len(), len);
            assert_eq!(reg.is_empty(), len == 0);
            assert_eq!(pieces(&reg), want);
            assert_eq!(reg.iter().collect::<Vec<_>>(), want);
            assert_eq!(reg, Region::from(&want[..]));
            assert_eq!(format!("{reg:?}"), format!("{want:?}"));

            let (h, t) = reg.segments();
            assert_eq!(h.as_ptr(), r[pos % N..].as_ptr());
            assert!(h.len() <= N - pos % N);
            assert!(t.is_empty() || t.as_ptr() == r.as_ptr());
            assert_eq!(t.is_empty(), pos % N + len <= N);
            assert_eq!(reg.as_slice(), t.is_empty().then_some(&want[..]));

            for i in 0..len + 2 {
                assert_eq!(reg.get(i), want.get(i).copied().ok_or(Error::OutOfRange));
                let a2 = (i + 2 <= len).then(|| [want[i], want[i + 1]]);
                assert_eq!(reg.array_at::<2>(i), a2.ok_or(Error::OutOfRange));
                assert_eq!(
                    reg.u16_le_at(i),
                    a2.map(u16::from_le_bytes).ok_or(Error::OutOfRange)
                );
                let a4 = (i + 4 <= len).then(|| [want[i], want[i + 1], want[i + 2], want[i + 3]]);
                assert_eq!(reg.array_at::<4>(i), a4.ok_or(Error::OutOfRange));
                assert_eq!(
                    reg.u32_le_at(i),
                    a4.map(u32::from_le_bytes).ok_or(Error::OutOfRange)
                );
                assert_eq!(
                    reg.array_at::<0>(i),
                    if i <= len {
                        Ok([])
                    } else {
                        Err(Error::OutOfRange)
                    }
                );
            }

            for start in 0..=len + 1 {
                for n in 0..=len + 1 {
                    let sub = reg.sub(start, n);
                    if start + n <= len {
                        let sub = sub.unwrap();
                        assert_eq!(pieces(&sub), want[start..start + n]);
                        assert_eq!(sub, ring.region(pos + start, n));
                    } else {
                        assert_eq!(sub, Err(Error::OutOfRange));
                    }
                }
            }
        }
    }
}

#[test]
fn sub_rejects_a_range_that_overflows() {
    let reg = ring8().0.region(5, 6);
    assert_eq!(reg.sub(usize::MAX, 2), Err(Error::OutOfRange));
    assert_eq!(reg.sub(2, usize::MAX), Err(Error::OutOfRange));
    assert_eq!(reg.sub(6, 0).map(|s| s.len()), Ok(0));
    assert_eq!(reg.get(usize::MAX), Err(Error::OutOfRange));
    assert_eq!(reg.array_at::<2>(usize::MAX), Err(Error::OutOfRange));
}

#[test]
fn region_unchecked_matches_region_up_to_the_ring_length() {
    let ring = ring8().0;
    for pos in 0..2 * N {
        for len in 0..=N {
            // SAFETY: `len <= N`.
            let u = unsafe { ring.region_unchecked(pos, len) };
            assert_eq!(u.segments(), ring.region(pos, len).segments());
        }
    }
}

#[test]
fn a_region_at_the_ring_end_does_not_wrap() {
    let (ring, r) = ring8();
    let reg = ring.region(5, 3);
    assert_eq!(reg.as_slice(), Some(&r[5..]));
    assert_eq!(reg.segments(), (&r[5..], &r[..0]));
    assert_eq!(ring.region(0, N).as_slice(), Some(&r[..]));
    assert_eq!(ring.region(5, 4).as_slice(), None);
    assert_eq!(ring.region(5, 4).segments(), (&r[5..], &r[..1]));
}

#[test]
fn a_slice_region_never_wraps() {
    let s: Vec<u8> = (0..20).collect();
    for start in 0..=s.len() {
        for end in start..=s.len() {
            let reg = Region::from(&s[..]).sub(start, end - start).unwrap();
            assert_eq!(reg.segments(), (&s[start..end], &[][..]));
            assert_eq!(reg.as_slice(), Some(&s[start..end]));
            assert_eq!(reg.iter().collect::<Vec<_>>(), s[start..end]);
        }
    }
    let empty: &[u8] = &[];
    assert_eq!(Region::from(empty).segments(), (empty, empty));
    assert_eq!(Region::from(empty).get(0), Err(Error::OutOfRange));
}

#[test]
fn crc_pieces_are_halfword_clean() {
    static mut R: [u8; 64] = [0; 64];
    // SAFETY: nothing writes `R`.
    let (ring, r) = unsafe { view(&raw const R) };
    for start in (0..2 * 64).step_by(2) {
        for len in (0..=64).step_by(2) {
            let (h, t) = ring.region(start, len).segments();
            for piece in [h, t] {
                assert_eq!(piece.len() % 2, 0);
                assert_eq!((piece.as_ptr() as usize - r.as_ptr() as usize) % 2, 0);
            }
        }
    }
}

#[test]
fn copy_to_copies_the_shorter_length() {
    let (ring, r) = ring8();
    for pos in 0..2 * N {
        for len in 0..=N {
            let reg = ring.region(pos, len);
            let want = model(r, pos, len);
            for cap in 0..=N + 1 {
                let mut dst = [0xEEu8; N + 1];
                let n = reg.copy_to(&mut dst[..cap]);
                assert_eq!(n, len.min(cap));
                assert_eq!(dst[..n], want[..n]);
                assert!(dst[n..].iter().all(|&b| b == 0xEE));

                let mut un = [MaybeUninit::<u8>::uninit(); N + 1];
                let init = reg.copy_to_uninit(&mut un[..cap]);
                assert_eq!(init, &want[..len.min(cap)]);
            }
        }
    }
}

#[test]
fn copy_to_at_most_stops_at_the_cap() {
    let (ring, r) = ring8();
    for pos in 0..2 * N {
        for len in 0..=N {
            let reg = ring.region(pos, len);
            let want = model(r, pos, len);
            for cap in 0..=6 {
                macro_rules! check {
                    ($max:literal) => {{
                        let mut dst = [0xEEu8; 6];
                        let n = reg.copy_to_at_most::<$max>(&mut dst[..cap]);
                        assert_eq!(n, len.min(cap).min($max));
                        assert_eq!(dst[..n], want[..n]);
                        assert!(dst[n..].iter().all(|&b| b == 0xEE));
                    }};
                }
                check!(0);
                check!(1);
                check!(2);
                check!(3);
                check!(4);
            }
        }
    }
}

#[test]
fn copies_of_wider_elements_keep_the_order() {
    static mut R: [u32; 4] = [100, 101, 102, 103];
    // SAFETY: nothing writes `R`.
    let (ring, _) = unsafe { view(&raw const R) };
    let reg = ring.region(3, 4);
    let mut dst = [0u32; 4];
    assert_eq!(reg.copy_to(&mut dst), 4);
    assert_eq!(dst, [103, 100, 101, 102]);
    let mut dst = [0u32; 3];
    assert_eq!(reg.copy_to_at_most::<4>(&mut dst), 3);
    assert_eq!(dst, [103, 100, 101]);

    static mut E: [u16; 1024] = {
        let mut e = [0; 1024];
        let mut i = 0;
        while i < 1024 {
            e[i] = i as u16;
            i += 1;
        }
        e
    };
    // SAFETY: nothing writes `E`.
    let (ring, _) = unsafe { view(&raw const E) };
    let mut dst = [0u16; 40];
    assert_eq!(ring.region(1000, 40).copy_to(&mut dst), 40);
    assert!(
        dst.iter()
            .enumerate()
            .all(|(i, &v)| v == ((1000 + i) % 1024) as u16)
    );
}

#[test]
fn a_write_count_folds_across_the_counter_wrap() {
    let mut w = WriteCount::<R8>::new();
    assert_eq!(w.count(), 0);
    assert_eq!(w.update(5), 5);
    assert_eq!(w.update(2), 10);
    assert_eq!(w.update(2), 10);
    assert_eq!(w.count(), 10);

    let mut w = WriteCount::<R8> {
        index: 4,
        count: u32::MAX - 3,
        _a: PhantomData,
    };
    assert_eq!(w.update(7), u32::MAX);
    assert_eq!(w.update(1), 1);
    assert_eq!(WriteCount::<R8>::default().count(), 0);
}

#[test]
fn error_displays_a_message() {
    assert_eq!(format!("{}", Error::OutOfRange), "index out of range");
}

#[test]
fn views_are_one_pointer_and_four_words() {
    use core::mem::size_of;
    assert_eq!(size_of::<Ring<[u8; 512]>>(), size_of::<usize>());
    assert_eq!(size_of::<Region<'static, u8>>(), 4 * size_of::<usize>());
    assert_eq!(
        size_of::<Option<Region<'static, u8>>>(),
        size_of::<Region<'static, u8>>()
    );
    assert_eq!(size_of::<Result<u16, Error>>(), size_of::<Option<u16>>());
}

#[test]
fn array_of_three_reads_modulo_the_ring() {
    let (ring, r) = ring8();
    for pos in 0..2 * N {
        let three: [u8; 3] = core::array::from_fn(|k| r[(pos + k) % N]);
        assert_eq!(ring.array::<3>(pos), three);
    }
}

#[test]
fn unread_is_an_overrun_at_one_ring() {
    let r = Reader::<R8>::new(5);
    assert_eq!(r.unread(5), Ok(0));
    assert_eq!(r.unread(12), Ok(7));
    assert_eq!(r.unread(13), Err(reader::Error::Overrun));
    assert_eq!(r.unread(5 + 8 * 3 + 1), Err(reader::Error::Overrun));
    assert_eq!(r.unread(4), Err(reader::Error::Overrun));
}

#[test]
fn unread_spans_the_u32_wrap() {
    let r = Reader::<R8>::new(u32::MAX - 2);
    assert_eq!(r.unread(4), Ok(7));
    assert_eq!(r.unread(5), Err(reader::Error::Overrun));
}

#[test]
fn a_ring_of_one_is_overrun_by_one_write() {
    let r = Reader::<[u8; 1]>::new(9);
    assert_eq!(r.unread(9), Ok(0));
    assert_eq!(r.unread(10), Err(reader::Error::Overrun));
}

#[test]
fn set_pos_and_advance_move_the_reader() {
    let mut r = Reader::<R8>::new(0);
    r.advance(5);
    assert_eq!(r.pos(), 5);
    r.set_pos(2);
    assert_eq!(r.pos(), 2);
    r.set_pos(u32::MAX);
    r.advance(3);
    assert_eq!(r.pos(), 2);
}

#[test]
fn skip_laps_keeps_the_ring_index() {
    let mut r = Reader::<R8>::new(3);
    assert_eq!(r.skip_laps(3 + 8 * 2 + 5), 2);
    assert_eq!(r.pos(), 3 + 16);
    assert_eq!(r.unread(3 + 8 * 2 + 5), Ok(5));
    assert_eq!(r.skip_laps(24), 0);
    assert_eq!(r.pos(), 19);
    assert_eq!(r.skip_laps(27), 1);
    assert_eq!(r.pos(), 27);
    assert_eq!(r.unread(27), Ok(0));
}

#[test]
fn keep_newest_leaves_one_short_of_a_ring() {
    let mut r = Reader::<R8>::new(0);
    assert_eq!(r.keep_newest(7), 0);
    assert_eq!(r.pos(), 0);
    assert_eq!(r.keep_newest(8), 1);
    assert_eq!(r.pos(), 1);
    assert_eq!(r.unread(8), Ok(7));
    assert_eq!(r.keep_newest(100), 100 - 7 - 1);
    assert_eq!(r.unread(100), Ok(7));

    let mut r = Reader::<R8>::new(u32::MAX - 1);
    assert_eq!(r.keep_newest(10), 12 - 7);
    assert_eq!(r.pos(), 3);
}

#[test]
fn take_consumes_and_wraps() {
    let ring = ring8().0;
    let mut r = Reader::<R8>::new(6);
    let g = r.take(ring, 11, 4).unwrap();
    assert_eq!(g.len(), 4);
    assert_eq!(g, Region::from(&[16u8, 17, 10, 11][..]));
    assert_eq!(r.pos(), 10);
    assert_eq!(r.take(ring, 11, 4).unwrap().len(), 1);
    assert_eq!(r.take(ring, 11, 4).unwrap().len(), 0);
    assert_eq!(r.take(ring, 11 + 8, 4).unwrap_err(), reader::Error::Overrun);
    assert_eq!(r.pos(), 11, "a failed take consumes nothing");
    let g = r.take(ring, 11 + 7, usize::MAX).unwrap();
    assert_eq!(g.iter().collect::<Vec<_>>(), model(ring8().1, 11, 7));
    assert_eq!(r.pos(), 18);
}

#[test]
fn reader_error_displays_a_message() {
    assert_eq!(
        format!("{}", reader::Error::Overrun),
        "the writer lapped the reader"
    );
}

#[test]
fn a_reader_is_one_u32() {
    assert_eq!(core::mem::size_of::<Reader<[u16; 1024]>>(), 4);
}
