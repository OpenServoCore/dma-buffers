//! A buffer that DMA writes and the CPU reads.
//!
//! A ring is an array whose length is a power of two. A DMA channel in
//! circular mode writes it from the start to the end and then from the start
//! again. The CPU reads the elements in place, behind the DMA write position.
//!
//! A position is a wrapping integer. Its low bits are the index in the ring,
//! so a position of any width works, from a `u16` index to a running `u32`
//! count. [`Ring`] reads at a position with one mask per index. [`Region`] is
//! a sequence of elements at a position. It reads fields with one length
//! compare. It gives the sequence as two slices only when the caller asks for
//! them. The head ends at the end of the sequence or of the ring, and the tail holds the rest
//! from the start of the ring.
//!
//! The storage of a ring is `'static`, because a DMA transfer can outlive any
//! stack frame. It is usually a `static mut` array. A `StaticCell` from the
//! `static_cell` crate or `singleton!` from the `cortex-m` crate also gives
//! `'static` storage. [`Ring::from_ptr`] is the only way to make a view. It
//! is `unsafe`, because the DMA channel writes the storage and the compiler
//! does not see those writes.
//!
//! [`WriteCount`] keeps a running count of the elements that DMA has written.
//! [`Reader`] keeps the running position of a reader that reads the ring as a
//! stream. It finds an overrun, gives two ways to recover from it and
//! consumes the elements it reads. A reader that keeps several positions in
//! one ring, or one that does not track laps, uses [`Ring`] alone.
//!
//! The module does no synchronization. One context owns the view, and the
//! caller supplies the DMA write position. A ring length that is not a power
//! of two fails the build:
//!
//! ```compile_fail
//! use dma_buffers::ring::Ring;
//!
//! static mut R: [u8; 3] = [0; 3];
//! let _ = unsafe { Ring::from_ptr(&raw const R) }.array::<2>(0);
//! ```

use core::fmt;
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ptr::NonNull;
use core::sync::atomic::{Ordering, compiler_fence};

pub mod reader;
#[cfg(test)]
mod tests;

mod sealed {
    pub trait Sealed {}
}

/// An array that can be a ring. It is implemented for `[T; N]` with
/// `T: Copy + 'static`.
///
/// The trait is sealed. A length `N` that is not a power of two fails the
/// build when [`MASK`](RingArray::MASK) is used, and every constructor of
/// [`Ring`] uses it. The error comes when the code is compiled to a program
/// or a test, and `cargo check` alone does not report it.
pub trait RingArray: sealed::Sealed + 'static {
    /// The element type.
    type Item: Copy;
    /// The number of elements, `N`.
    const LEN: usize;
    /// `N - 1`. The ring index of a position `pos` is `pos & MASK`.
    const MASK: usize;
}

impl<T: Copy + 'static, const N: usize> sealed::Sealed for [T; N] {}

impl<T: Copy + 'static, const N: usize> RingArray for [T; N] {
    type Item = T;
    const LEN: usize = N;
    const MASK: usize = {
        assert!(
            N.is_power_of_two(),
            "a ring's length must be a power of two, such as 256"
        );
        N - 1
    };
}

struct Cap<const K: usize>;

impl<const K: usize> Cap<K> {
    const OK: () = assert!(K <= 4, "a fixed-size read or copy takes at most 4 elements");
}

/// Marks the branch that calls it as rarely taken. It is the stable form of
/// `core::hint::cold_path`. The layout of [`Region::segments`] and of the
/// clamp in [`Ring::region`] depends on it.
#[cold]
#[inline(always)]
fn cold_path() {}

/// The error of a [`Region`] read that does not fit in the region.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub enum Error {
    /// The index or the range is past the end of the region.
    OutOfRange,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::OutOfRange => f.write_str("index out of range"),
        }
    }
}

impl core::error::Error for Error {}

/// A read view of a ring of type `A`.
///
/// The view is one pointer in size. It does not own the storage. The storage
/// is `'static`. [`Ring::from_ptr`] makes the view.
pub struct Ring<A: RingArray> {
    base: NonNull<A::Item>,
    _a: PhantomData<&'static A>,
}

impl<A: RingArray> Clone for Ring<A> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<A: RingArray> Copy for Ring<A> {}

// SAFETY: the view only reads, as `&A` does. The `from_ptr` contract covers
// the writes of the DMA channel.
unsafe impl<A: RingArray> Send for Ring<A> where A::Item: Sync {}
// SAFETY: as for `Send`.
unsafe impl<A: RingArray> Sync for Ring<A> where A::Item: Sync {}

impl<A: RingArray> Ring<A> {
    /// Returns a view of `storage`, which a DMA channel writes.
    ///
    /// The storage is usually a `static mut` array, and the caller passes it
    /// as `&raw const`. The function is `const`, so a view can be the value of
    /// a `static`.
    ///
    /// There is no safe constructor from a `&'static A`. Such a reference
    /// accepts an immutable `static`. The compiler can put an immutable
    /// `static` in flash or replace each read of it with the initial value,
    /// because it assumes the bytes never change. Storage that DMA writes is a
    /// `static mut` or is inside an `UnsafeCell`, and the caller states the
    /// contract below for it.
    ///
    /// # Safety
    ///
    /// - `storage` is not null, is aligned, and is valid for reads of `A`
    ///   for the rest of the program.
    /// - `storage` is not an immutable `static` or other memory that the
    ///   compiler may assume never changes.
    /// - No Rust reference writes `storage` while the view, a copy of it or
    ///   a region made from it is in use.
    /// - The DMA channel does not write an element while a read of that
    ///   element is in progress, or while a slice from [`Region::segments`] or
    ///   [`Region::as_slice`] that covers the element exists.
    /// - Every value the DMA channel writes is a valid `A::Item`. All
    ///   integer types meet this rule.
    #[inline(always)]
    pub const unsafe fn from_ptr(storage: *const A) -> Self {
        let _ = A::MASK;
        Self {
            // SAFETY: the caller guarantees that `storage` is not null.
            base: unsafe { NonNull::new_unchecked(storage.cast_mut()) }.cast(),
            _a: PhantomData,
        }
    }

    /// Returns `pos` and keeps every later read through a view after the
    /// read of `pos`.
    ///
    /// The caller passes the DMA write position through this function just
    /// after it reads the position from the hardware. The function is a
    /// compiler fence with `Acquire` ordering. It emits no instruction.
    #[inline(always)]
    pub fn observe(self, pos: usize) -> usize {
        compiler_fence(Ordering::Acquire);
        pos
    }

    /// Returns the ring index of `pos`, `pos & MASK`.
    #[inline(always)]
    pub fn index(pos: usize) -> usize {
        pos & A::MASK
    }

    /// Returns the number of elements from `from` to `to`, modulo the ring
    /// length.
    ///
    /// The result is below the ring length. It does not count full laps.
    #[inline(always)]
    pub fn dist(from: usize, to: usize) -> usize {
        to.wrapping_sub(from) & A::MASK
    }

    /// Returns the number of full laps in `unread` elements, `unread / LEN`.
    ///
    /// A reader with one full ring or more unread has lost its oldest
    /// elements.
    #[inline(always)]
    pub fn laps(unread: u32) -> u32 {
        unread.checked_shr(A::LEN.trailing_zeros()).unwrap_or(0)
    }

    /// Returns the element at `pos`, with one masked load.
    #[inline(always)]
    pub fn at(self, pos: usize) -> A::Item {
        // SAFETY: the masked index is below `LEN`, inside the storage.
        unsafe { *self.base.as_ptr().add(pos & A::MASK) }
    }

    /// Returns the `K` elements from `pos`, each with one masked load.
    ///
    /// `K` is at most 4. A larger `K` fails the build:
    ///
    /// ```compile_fail
    /// use dma_buffers::ring::Ring;
    ///
    /// static mut R: [u8; 8] = [0; 8];
    /// let _ = unsafe { Ring::from_ptr(&raw const R) }.array::<5>(0);
    /// ```
    #[inline(always)]
    pub fn array<const K: usize>(self, pos: usize) -> [A::Item; K] {
        let () = Cap::<K>::OK;
        // `core::array::from_fn` can stay an outlined call inside a large
        // function, even at opt-level 3. The chain is always inline.
        let mut out = [self.at(pos); K];
        if K > 1 {
            out[1] = self.at(pos.wrapping_add(1));
        }
        if K > 2 {
            out[2] = self.at(pos.wrapping_add(2));
        }
        if K > 3 {
            out[3] = self.at(pos.wrapping_add(3));
        }
        out
    }

    /// Returns the `len` elements from `pos` as a region.
    ///
    /// A `len` above the ring length is clamped to the ring length.
    #[inline(always)]
    pub fn region(self, pos: usize, len: usize) -> Region<'static, A::Item> {
        let len = if len <= A::LEN {
            len
        } else {
            cold_path();
            A::LEN
        };
        Region {
            base: self.base,
            mask: A::MASK,
            pos,
            len,
            _l: PhantomData,
        }
    }

    /// Returns the `len` elements from `pos` as a region, with no clamp.
    ///
    /// # Safety
    ///
    /// `len` is at most the ring length.
    #[inline(always)]
    pub unsafe fn region_unchecked(self, pos: usize, len: usize) -> Region<'static, A::Item> {
        Region {
            base: self.base,
            mask: A::MASK,
            pos,
            len,
            _l: PhantomData,
        }
    }

    /// Returns a pointer to the first element of the storage.
    #[inline(always)]
    pub fn as_ptr(self) -> *const A::Item {
        self.base.as_ptr()
    }
}

/// The running count of elements a DMA channel has written into a ring of
/// type `A`.
///
/// The count is a `u32` and wraps. [`update`](WriteCount::update) folds the
/// hardware write index into it. The count is correct while less than one
/// full ring is written between two updates. The index moves modulo the ring
/// length. Thus `update` cannot see a full lap between two calls, and the
/// count misses that lap. The caller updates the count at least once in the
/// time DMA takes to write one ring.
pub struct WriteCount<A: RingArray> {
    index: usize,
    count: u32,
    _a: PhantomData<fn(A)>,
}

impl<A: RingArray> WriteCount<A> {
    /// Returns a count of 0 at index 0.
    pub const fn new() -> Self {
        Self {
            index: 0,
            count: 0,
            _a: PhantomData,
        }
    }

    /// Adds the elements written from the last index to `index` and returns
    /// the new count.
    ///
    /// The caller passes the DMA write index just after it reads it from the
    /// hardware. Like [`Ring::observe`], the function keeps every later read
    /// through a view after the read of `index`.
    #[inline(always)]
    pub fn update(&mut self, index: usize) -> u32 {
        compiler_fence(Ordering::Acquire);
        let landed = Ring::<A>::dist(self.index, index);
        self.index = index;
        self.count = self.count.wrapping_add(landed as u32);
        self.count
    }

    /// Returns the count at the last update.
    #[inline(always)]
    pub fn count(&self) -> u32 {
        self.count
    }
}

impl<A: RingArray> Default for WriteCount<A> {
    fn default() -> Self {
        Self::new()
    }
}

/// The read position of one reader of a ring of type `A`.
///
/// The position is a running `u32` count of the elements read. It is on the
/// same count as a [`WriteCount`] and wraps the same way. The reader keeps no
/// view, no write count and no fence. Each method that needs the write count
/// takes it as `written`, so one write count serves several readers. The
/// caller gets `written` from [`WriteCount::update`], or from an `Acquire`
/// load when a CPU writer keeps the count. Each one includes the fence.
///
/// The reader is one full ring or more behind the writer when
/// `written - pos >= LEN`. At exactly `LEN`, the oldest unread element is the
/// next element that the writer overwrites. The contract of
/// [`Ring::from_ptr`] does not allow a read of an element while the writer
/// writes it. [`unread`](Reader::unread) and [`take`](Reader::take) then
/// return [`reader::Error::Overrun`]. The caller recovers with one of two
/// methods:
///
/// - [`skip_laps`](Reader::skip_laps) drops whole laps and keeps the ring
///   index. A frame boundary that the reader found in the ring stays valid.
/// - [`keep_newest`](Reader::keep_newest) moves the reader to the newest
///   `LEN - 1` elements.
///
/// The ring length is at most `2^31`. A larger ring fails the build.
pub struct Reader<A: RingArray> {
    pos: u32,
    _a: PhantomData<fn(A)>,
}

impl<A: RingArray> Reader<A> {
    const SHIFT: u32 = {
        let _ = A::MASK;
        assert!(
            A::LEN as u64 <= 1 << 31,
            "a ring that a Reader reads holds at most 2^31 elements"
        );
        A::LEN.trailing_zeros()
    };

    /// Returns a reader at position `pos`.
    pub const fn new(pos: u32) -> Self {
        let _ = Self::SHIFT;
        Self {
            pos,
            _a: PhantomData,
        }
    }

    /// Returns the position of the next element to read.
    #[inline(always)]
    pub fn pos(&self) -> u32 {
        self.pos
    }

    /// Moves the reader to `pos`, forward or back.
    #[inline(always)]
    pub fn set_pos(&mut self, pos: u32) {
        self.pos = pos;
    }

    /// Moves the reader `n` elements forward.
    ///
    /// A parser that reads in place through [`Ring::at`], [`Ring::array`] or
    /// [`Ring::region_unchecked`] at [`pos`](Reader::pos) calls `advance`
    /// when it has read a whole frame. A partial frame stays unread.
    #[inline(always)]
    pub fn advance(&mut self, n: u32) {
        self.pos = self.pos.wrapping_add(n);
    }

    /// Returns the number of unread elements up to `written`. The reader
    /// does not move.
    ///
    /// The result is below the ring length. The method sees an overrun only
    /// when the write count is correct. A write count that misses a lap (see
    /// [`WriteCount`]) hides the overrun.
    ///
    /// # Errors
    ///
    /// [`reader::Error::Overrun`] when the reader is one full ring or more
    /// behind `written`.
    #[inline(always)]
    pub fn unread(&self, written: u32) -> Result<u32, reader::Error> {
        let n = written.wrapping_sub(self.pos);
        if n >> Self::SHIFT == 0 {
            Ok(n)
        } else {
            cold_path();
            Err(reader::Error::Overrun)
        }
    }

    /// Drops the whole laps that the reader is behind `written` and returns
    /// their number.
    ///
    /// The reader keeps its ring index. After the call, fewer than `LEN`
    /// elements are unread. The method returns 0 and does not move the
    /// reader when it is less than one full ring behind.
    #[inline(always)]
    pub fn skip_laps(&mut self, written: u32) -> u32 {
        let n = written.wrapping_sub(self.pos);
        self.pos = self.pos.wrapping_add(n & !(A::MASK as u32));
        n >> Self::SHIFT
    }

    /// On an overrun, moves the reader to the oldest of the newest `LEN - 1`
    /// elements up to `written` and returns the number of elements dropped.
    ///
    /// The method returns 0 and does not move the reader when it is less
    /// than one full ring behind.
    #[inline(always)]
    pub fn keep_newest(&mut self, written: u32) -> u32 {
        let n = written.wrapping_sub(self.pos);
        if n >> Self::SHIFT == 0 {
            0
        } else {
            cold_path();
            self.pos = written.wrapping_sub(A::MASK as u32);
            n - A::MASK as u32
        }
    }

    /// Returns at most `max` unread elements up to `written` as a region of
    /// `ring`, and moves the reader past them.
    ///
    /// # Errors
    ///
    /// [`reader::Error::Overrun`] when the reader is one full ring or more
    /// behind `written`. The reader does not move.
    #[inline(always)]
    pub fn take(
        &mut self,
        ring: Ring<A>,
        written: u32,
        max: usize,
    ) -> Result<Region<'static, A::Item>, reader::Error> {
        let n = self.unread(written)? as usize;
        let n = if max < n { max } else { n };
        // SAFETY: `unread` gives a count below the ring length.
        let r = unsafe { ring.region_unchecked(self.pos as usize, n) };
        self.pos = self.pos.wrapping_add(n as u32);
        Ok(r)
    }
}

/// A sequence of elements in a ring or in a slice.
///
/// A region is the storage, a position and a length. It is four words in
/// size, and `Option<Region>` has the same size. A region of a ring is a
/// `Region<'static, T>` and can wrap the end of the ring. A region made from
/// a slice borrows the slice and never wraps.
///
/// The field reads ([`get`](Region::get), [`array_at`](Region::array_at),
/// [`u16_le_at`](Region::u16_le_at)) make one length compare and a masked
/// load per element. [`segments`](Region::segments) gives the region as two
/// slices.
pub struct Region<'a, T> {
    // Invariant: for every `i < len`, `(pos + i) & mask` (a wrapping add)
    // indexes an element of the storage, valid for reads for 'a. Ring form:
    // `mask = N - 1` and `len <= N`. Slice form: `mask = usize::MAX` and
    // `pos + len` is at most the slice length.
    base: NonNull<T>,
    mask: usize,
    pos: usize,
    len: usize,
    _l: PhantomData<&'a [T]>,
}

impl<T> Clone for Region<'_, T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Region<'_, T> {}

// SAFETY: a region only reads, as `&[T]` does.
unsafe impl<T: Sync> Send for Region<'_, T> {}
// SAFETY: as for `Send`.
unsafe impl<T: Sync> Sync for Region<'_, T> {}

impl<'a, T: Copy> From<&'a [T]> for Region<'a, T> {
    /// Returns a region of all elements of `s`. It never wraps.
    #[inline(always)]
    fn from(s: &'a [T]) -> Self {
        Self {
            base: NonNull::from(s).cast(),
            mask: usize::MAX,
            pos: 0,
            len: s.len(),
            _l: PhantomData,
        }
    }
}

impl<'a, T: Copy> Region<'a, T> {
    /// Returns the number of elements.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the region has no elements.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Reads element `i`, for `i < len`.
    #[inline(always)]
    fn load(&self, i: usize) -> T {
        // SAFETY: the type invariant, for `i < len`.
        unsafe { *self.base.as_ptr().add(self.pos.wrapping_add(i) & self.mask) }
    }

    /// Returns element `i`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] when `i` is not below the length.
    #[inline(always)]
    pub fn get(&self, i: usize) -> Result<T, Error> {
        if i < self.len {
            Ok(self.load(i))
        } else {
            Err(Error::OutOfRange)
        }
    }

    /// Returns the `K` elements from `i`, with one length compare.
    ///
    /// `K` is at most 4. A larger `K` fails the build.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] when the elements do not all fit in the region.
    #[inline(always)]
    pub fn array_at<const K: usize>(&self, i: usize) -> Result<[T; K], Error> {
        let () = Cap::<K>::OK;
        if self.len >= K && i <= self.len - K {
            Ok(core::array::from_fn(|k| self.load(i + k)))
        } else {
            Err(Error::OutOfRange)
        }
    }

    /// Returns the `len` elements from `start` as a region.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] when the range does not fit in the region.
    #[inline(always)]
    pub fn sub(&self, start: usize, len: usize) -> Result<Self, Error> {
        if start <= self.len && len <= self.len - start {
            Ok(Self {
                pos: self.pos.wrapping_add(start),
                len,
                ..*self
            })
        } else {
            Err(Error::OutOfRange)
        }
    }

    /// Returns the region as a head and a tail slice.
    ///
    /// The head starts at the region's index in the storage and ends at the
    /// end of the region or of the ring, whichever comes first. The tail
    /// holds the rest from the start of the ring. It is empty unless the
    /// region wraps. The code is laid out for the case with no wrap.
    #[inline(always)]
    pub fn segments(&self) -> (&'a [T], &'a [T]) {
        let at = self.pos & self.mask;
        let room = self.mask - at;
        let head = if self.len > room {
            cold_path();
            room + 1
        } else {
            self.len
        };
        // SAFETY: by the type invariant. Ring form: `at <= mask`, the head
        // is `at..at + head` with `at + head <= N`, and the tail is
        // `0..len - head` with `len - head <= at`. Slice form: `room` is at
        // least `len`, so the head is the region and the tail is empty.
        unsafe {
            (
                core::slice::from_raw_parts(self.base.as_ptr().add(at), head),
                core::slice::from_raw_parts(self.base.as_ptr(), self.len - head),
            )
        }
    }

    /// Returns the region as one slice, or `None` when it wraps the end of the
    /// ring.
    #[inline(always)]
    pub fn as_slice(&self) -> Option<&'a [T]> {
        let (head, tail) = self.segments();
        if tail.is_empty() { Some(head) } else { None }
    }

    /// Returns an iterator over the elements in order.
    #[inline(always)]
    pub fn iter(&self) -> impl Iterator<Item = T> + 'a {
        let (head, tail) = self.segments();
        head.iter().chain(tail).copied()
    }

    /// Copies the first `min(len, dst.len())` elements into `dst` and returns
    /// that count.
    ///
    /// Each piece of 0 to 3 elements is copied inline, with no call. A larger
    /// piece is copied with `core::ptr::copy_nonoverlapping`. The elements of
    /// `dst` past the count keep their values.
    #[must_use]
    #[inline(always)]
    pub fn copy_to(&self, dst: &mut [T]) -> usize {
        let n = if dst.len() < self.len {
            dst.len()
        } else {
            self.len
        };
        // SAFETY: `n` elements fit in `dst`, and a `&mut` slice does not
        // overlap the region.
        unsafe { self.copy_prefix(dst.as_mut_ptr(), n) };
        n
    }

    /// Copies the first `min(len, dst.len())` elements into `dst` and returns
    /// them as an initialized slice.
    ///
    /// It copies the same way as [`copy_to`](Region::copy_to). The elements of
    /// `dst` past the count keep their state.
    #[inline(always)]
    pub fn copy_to_uninit<'d>(&self, dst: &'d mut [MaybeUninit<T>]) -> &'d mut [T] {
        let n = if dst.len() < self.len {
            dst.len()
        } else {
            self.len
        };
        let d = dst.as_mut_ptr().cast::<T>();
        // SAFETY: `n` elements fit in `dst`, and a `&mut` slice does not
        // overlap the region. The first `n` elements are written before the
        // slice is made.
        unsafe {
            self.copy_prefix(d, n);
            core::slice::from_raw_parts_mut(d, n)
        }
    }

    /// Copies the first `min(len, dst.len(), MAX)` elements into `dst` and
    /// returns that count.
    ///
    /// Each element is copied with one masked load and one store, with no
    /// loop and no call. `MAX` is at most 4. A larger `MAX` fails the build.
    /// The elements of `dst` past the count keep their values.
    #[inline(always)]
    pub fn copy_to_at_most<const MAX: usize>(&self, dst: &mut [T]) -> usize {
        let () = Cap::<MAX>::OK;
        let n = if dst.len() < self.len {
            dst.len()
        } else {
            self.len
        };
        let n = if n < MAX { n } else { MAX };
        let d = dst.as_mut_ptr();
        // SAFETY: each store is at an index below `n <= dst.len()`, and each
        // load at an index below `n <= len`. The chain is written out
        // because a loop with the constant bound `MAX` stays a loop at
        // opt-level "s".
        unsafe {
            if n == 0 {
                return 0;
            }
            *d = self.load(0);
            if MAX == 1 || n == 1 {
                return n;
            }
            *d.add(1) = self.load(1);
            if MAX == 2 || n == 2 {
                return n;
            }
            *d.add(2) = self.load(2);
            if MAX == 3 || n == 3 {
                return n;
            }
            *d.add(3) = self.load(3);
        }
        n
    }

    /// Copies the first `n` elements to `dst`.
    ///
    /// # Safety
    ///
    /// `n <= len`, `dst` is valid for writes of `n` elements, and it does not
    /// overlap the region.
    #[inline(always)]
    unsafe fn copy_prefix(&self, dst: *mut T, n: usize) {
        let (head, tail) = Self { len: n, ..*self }.segments();
        // SAFETY: the caller's contract. The pieces hold `n` elements. The
        // compiler cannot see that each piece is at most `n`. With the
        // assert, it drops the `memcpy` arm of a copy of at most 3 elements.
        unsafe {
            core::hint::assert_unchecked(head.len() <= n && tail.len() <= n);
            copy_short(head.as_ptr(), dst, head.len());
            copy_short(tail.as_ptr(), dst.add(head.len()), tail.len());
        }
    }
}

impl Region<'_, u8> {
    /// Returns the little-endian `u16` at byte `i`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] when the two bytes do not fit in the region.
    #[inline(always)]
    pub fn u16_le_at(&self, i: usize) -> Result<u16, Error> {
        self.array_at::<2>(i).map(u16::from_le_bytes)
    }

    /// Returns the little-endian `u32` at byte `i`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] when the four bytes do not fit in the region.
    #[inline(always)]
    pub fn u32_le_at(&self, i: usize) -> Result<u32, Error> {
        self.array_at::<4>(i).map(u32::from_le_bytes)
    }
}

impl<T: Copy + PartialEq> PartialEq for Region<'_, T> {
    /// Two regions are equal when they hold equal elements in the same
    /// order, wherever they are stored.
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.iter().eq(other.iter())
    }
}

impl<T: Copy + Eq> Eq for Region<'_, T> {}

impl<T: Copy + fmt::Debug> fmt::Debug for Region<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// Copies `n` elements from `src` to `dst`. Counts of 0 to 3 are copied
/// inline, larger counts with `core::ptr::copy_nonoverlapping`.
///
/// The compiler makes a `memcpy` call of any copy of a run-time count, even a
/// count known to be at most 3, so the short counts are written out.
///
/// # Safety
///
/// The contract of `core::ptr::copy_nonoverlapping` for `n` elements.
#[inline(always)]
unsafe fn copy_short<T: Copy>(src: *const T, dst: *mut T, n: usize) {
    // SAFETY: the caller's contract.
    unsafe {
        if n <= 3 {
            if n == 0 {
                return;
            }
            *dst = *src;
            if n == 1 {
                return;
            }
            *dst.add(1) = *src.add(1);
            if n == 2 {
                return;
            }
            *dst.add(2) = *src.add(2);
        } else {
            core::ptr::copy_nonoverlapping(src, dst, n)
        }
    }
}
