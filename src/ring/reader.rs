//! The read position of a stream on a ring, and its error.

use core::fmt;
use core::marker::PhantomData;

use super::{Region, Ring, RingArray, cold_path};

/// The error of a [`Reader`] that is too far behind the writer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[non_exhaustive]
pub enum Error {
    /// The reader is one full ring or more behind the writer. The oldest
    /// unread element is the next element that the writer overwrites, or it
    /// is already gone.
    Overrun,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Overrun => f.write_str("the writer lapped the reader"),
        }
    }
}

impl core::error::Error for Error {}

/// The read position of one reader of a ring of type `A`.
///
/// The position is a running `u32` count of the elements read. It is on the
/// same count as a [`WriteCount`](super::WriteCount) and wraps the same way.
/// The reader keeps no view, no write count and no fence. Each method that
/// needs the write count takes it as `written`, so one write count serves
/// several readers. The caller gets `written` from
/// [`WriteCount::update`](super::WriteCount::update), or from an `Acquire`
/// load when a CPU writer keeps the count. Each one includes the fence.
///
/// The reader is one full ring or more behind the writer when
/// `written - pos >= LEN`. At exactly `LEN`, the oldest unread element is the
/// next element that the writer overwrites. The contract of
/// [`Ring::from_ptr`] does not allow a read of an element while the writer
/// writes it. [`unread`](Reader::unread) and [`take`](Reader::take) then
/// return [`Error::Overrun`]. The caller recovers with one of two methods:
///
/// - [`skip_laps`](Reader::skip_laps) drops whole laps and keeps the ring
///   index. A frame boundary that the reader found in the ring stays valid.
/// - [`keep_newest`](Reader::keep_newest) moves the reader to the newest
///   `LEN - 1` elements. With `LEN - 1` elements unread, one more element
///   written overruns the reader again, so the caller sizes the ring such
///   that a read finishes before DMA laps it.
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
    /// [`WriteCount`](super::WriteCount)) hides the overrun.
    ///
    /// # Errors
    ///
    /// [`Error::Overrun`] when the reader is one full ring or more behind
    /// `written`.
    #[inline(always)]
    pub fn unread(&self, written: u32) -> Result<u32, Error> {
        let n = written.wrapping_sub(self.pos);
        if n >> Self::SHIFT == 0 {
            Ok(n)
        } else {
            cold_path();
            Err(Error::Overrun)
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
    /// than one full ring behind. With `LEN - 1` elements unread, one more
    /// element written overruns the reader again, so the caller sizes the
    /// ring such that a read finishes before DMA laps it.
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
    /// [`Error::Overrun`] when the reader is one full ring or more behind
    /// `written`. The reader does not move.
    #[inline(always)]
    pub fn take(
        &mut self,
        ring: Ring<A>,
        written: u32,
        max: usize,
    ) -> Result<Region<'static, A::Item>, Error> {
        let n = self.unread(written)? as usize;
        let n = if max < n { max } else { n };
        // SAFETY: `unread` gives a count below the ring length.
        let r = unsafe { ring.region_unchecked(self.pos as usize, n) };
        self.pos = self.pos.wrapping_add(n as u32);
        Ok(r)
    }
}

impl<A: RingArray> fmt::Debug for Reader<A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Reader").field("pos", &self.pos).finish()
    }
}
