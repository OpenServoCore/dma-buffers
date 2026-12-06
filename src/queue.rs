//! A buffer the CPU writes and DMA reads.
//!
//! [`Queue`] is a bip buffer over `'static` storage. The CPU reserves room
//! for a record, writes the record and commits it. The queue gives out
//! committed bytes in contiguous read grants, and DMA reads each read grant
//! straight from the storage. A record never splits across the storage end,
//! so every read grant is one DMA transfer.
//!
//! [`Queue::new`] takes a `&'static mut [u8; N]`. [`Queue::from_ptr`] takes
//! a pointer to a `static mut` and is `const`, so a queue can be the value of
//! a `static`. The queue keeps a pointer to the storage. No method takes the
//! storage as an argument.
//!
//! One context owns the queue through `&mut`. The queue has no atomics and no
//! critical sections. The caller supplies the facts that only the hardware
//! knows. These are the size of one transfer (the `max` of [`Queue::take`])
//! and the end of the transfers in flight ([`Queue::release`]).
//!
//! [`Queue::take`] is a compiler fence with `Release` ordering, so the
//! writes of a record stay before the transfer that the caller starts after
//! the call. [`Queue::release`] is a compiler fence with `Acquire` ordering,
//! so later writes to the freed bytes stay after the caller's check that the
//! transfers are done. The fences emit no instruction. A core with a data
//! cache or out-of-order memory accesses, such as a Cortex-M7, also needs
//! cache maintenance, a hardware barrier or both.
//!
//! The cycle has four steps:
//!
//! 1. [`Queue::reserve`] or [`Queue::reserve_up_to`] gives a write grant,
//!    [`GrantW`]. A write grant is a contiguous byte slice of the storage.
//! 2. The caller writes the record into the write grant and calls
//!    [`GrantW::commit`] with the length it used.
//! 3. [`Queue::take`] gives a read grant, [`GrantR`], for the next
//!    contiguous committed bytes. The caller starts a transfer of
//!    [`GrantR::len`] bytes from [`GrantR::as_ptr`].
//! 4. When the transfers are done, [`Queue::release`] frees every byte that
//!    `take` gave out. The release has no length. A partial release is not
//!    part of the model.
//!
//! ```
//! use dma_buffers::queue::Queue;
//!
//! #[repr(align(4))]
//! struct Storage([u8; 64]);
//!
//! static mut STORAGE: Storage = Storage([0; 64]);
//!
//! // SAFETY: only this queue uses `STORAGE`.
//! let mut queue = unsafe { Queue::<64, 4>::from_ptr(&raw mut STORAGE.0) };
//!
//! let mut grant = queue.reserve(8).unwrap();
//! grant[..3].copy_from_slice(b"abc");
//! grant.commit(3);
//!
//! let read = queue.take(16);
//! assert_eq!(queue.bytes(&read), b"abc");
//! // Start the transfer of `read.len()` bytes from `read.as_ptr()` here,
//! // and release when it is done.
//! queue.release();
//! assert!(queue.is_empty());
//! ```

use core::fmt;
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;
use core::sync::atomic::{Ordering, compiler_fence};

#[cfg(test)]
mod tests;

/// The reason a reservation fails.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
#[non_exhaustive]
pub enum Error {
    /// The queue has no room for the reservation now. Room comes back after
    /// [`Queue::release`].
    Full,
    /// The reservation is `N` bytes or more. A write grant holds at most `N - 1`
    /// bytes, so it never fits.
    TooLarge,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::Full => "queue is full",
            Error::TooLarge => "reservation does not fit in the queue",
        })
    }
}

impl core::error::Error for Error {}

/// A bip buffer of `N` bytes whose read grants start at multiples of `ALIGN`.
///
/// The queue holds a pointer to `'static` storage of type `[u8; N]` and its
/// positions. It keeps no reference to the storage, because a `&mut` to the
/// whole array would also cover the bytes that DMA reads.
///
/// `N` and `ALIGN` are powers of two, `N` is at least 2 and `ALIGN` is at
/// most `N`. A wrong value fails the build at the first call of
/// [`Queue::new`] or [`Queue::from_ptr`]:
///
/// ```compile_fail,E0080
/// use dma_buffers::queue::Queue;
///
/// static mut STORAGE: [u8; 64] = [0; 64];
///
/// // SAFETY: only this queue uses `STORAGE`.
/// let _ = unsafe { Queue::<64, 3>::from_ptr(&raw mut STORAGE) };
/// ```
///
/// # Alignment
///
/// Every [`GrantR`] starts at a storage offset that is a multiple of `ALIGN`.
/// Records are packed back to back while bytes wait to be taken. When a read
/// grant drains the queue, the next record starts at the next multiple of `ALIGN`.
/// Thus the padding is at most `ALIGN - 1` bytes per idle gap, and no read
/// grant contains padding.
///
/// The queue cannot align the storage itself. In order to get word-aligned
/// transfers, the caller puts the storage in an aligned wrapper:
///
/// ```
/// use dma_buffers::queue::Queue;
///
/// #[repr(align(4))]
/// struct Storage([u8; 1024]);
///
/// static mut STORAGE: Storage = Storage([0; 1024]);
///
/// // SAFETY: only this queue uses `STORAGE`.
/// static mut QUEUE: Queue<1024, 4> = unsafe { Queue::from_ptr(&raw mut STORAGE.0) };
/// ```
///
/// # The storage end
///
/// No grant ends on the last byte of the storage. A record that does not fit
/// before the end starts at the base, and the bytes it skips are not sent.
/// Therefore a grant holds at most `N - 1` bytes.
#[derive(Debug)]
pub struct Queue<const N: usize, const ALIGN: usize = 1> {
    /// The first of the `N` bytes of the storage. They are valid for reads
    /// and writes for the rest of the program, and only the queue makes
    /// references to them.
    storage: NonNull<u8>,
    /// The first byte not released.
    head: usize,
    /// The first byte not taken.
    sent: usize,
    /// The end of the committed bytes.
    tail: usize,
    /// The end of the bytes ahead of a wrap to the base, while `wrapped`.
    wrap: usize,
    // A flag beside `wrap`, because an `Option<usize>` makes `take` five
    // instructions longer on riscv32imc.
    wrapped: bool,
}

// SAFETY: the queue owns its storage as a `&'static mut [u8; N]` would,
// and `&Queue` only reads it.
unsafe impl<const N: usize, const ALIGN: usize> Send for Queue<N, ALIGN> {}
// SAFETY: as for `Send`.
unsafe impl<const N: usize, const ALIGN: usize> Sync for Queue<N, ALIGN> {}

impl<const N: usize, const ALIGN: usize> Queue<N, ALIGN> {
    const CHECK: () = assert!(
        N.is_power_of_two() && N >= 2 && ALIGN.is_power_of_two() && ALIGN <= N,
        "N and ALIGN must be powers of two, with N >= 2 and ALIGN <= N"
    );

    /// Returns an empty queue over `storage`.
    ///
    /// The queue keeps `storage` for the rest of the program.
    #[inline(always)]
    pub const fn new(storage: &'static mut [u8; N]) -> Self {
        // SAFETY: a `&'static mut` is valid for ever, and nothing else uses
        // it after this call.
        unsafe { Self::from_ptr(storage) }
    }

    /// Returns an empty queue over the storage at `storage`.
    ///
    /// The function is `const`, so a queue can be the value of a `static`.
    /// The storage is then a `static mut` array, and the caller passes it as
    /// `&raw mut`.
    ///
    /// # Safety
    ///
    /// - `storage` is not null and is valid for reads and writes of `N`
    ///   bytes for the rest of the program.
    /// - Nothing but this queue reads or writes the storage, except DMA
    ///   reading the bytes of the read grants that [`Queue::take`] gives
    ///   out.
    #[inline(always)]
    pub const unsafe fn from_ptr(storage: *mut [u8; N]) -> Self {
        let () = Self::CHECK;
        Self {
            // SAFETY: the caller guarantees that `storage` is not null.
            storage: unsafe { NonNull::new_unchecked(storage.cast()) },
            head: 0,
            sent: 0,
            tail: 0,
            wrap: 0,
            wrapped: false,
        }
    }

    /// Forgets every byte and starts again at the base of the storage.
    ///
    /// The caller calls it only while no transfer reads the storage.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.head = 0;
        self.sent = 0;
        self.tail = 0;
        self.wrap = 0;
        self.wrapped = false;
    }

    /// Returns `true` when no committed byte waits for [`Queue::take`].
    pub fn is_empty(&self) -> bool {
        self.sent == self.tail
    }

    /// Returns `true` when [`Queue::reserve`] of `len` bytes would succeed.
    pub fn can_reserve(&self, len: usize) -> bool {
        self.place(len).is_ok()
    }

    /// The write position of a record of `len` bytes.
    #[inline(always)]
    fn place(&self, len: usize) -> Result<usize, Error> {
        if len >= N {
            return Err(Error::TooLarge);
        }
        let t = self.tail;
        let p = t & (N - 1);
        // The test is `<`, so no grant ends on the storage end. A record
        // that ends there would leave the next one at the base with no wrap,
        // and `take` would then hand out a read grant past the end.
        let at = if p < N - len {
            t
        } else {
            t.wrapping_add(N - p)
        };
        if at.wrapping_add(len).wrapping_sub(self.head) <= N {
            Ok(at)
        } else {
            Err(Error::Full)
        }
    }

    /// Reserves `len` contiguous bytes for one record.
    ///
    /// The grant never splits across the storage end and never ends on it.
    /// Its bytes hold whatever the storage held before.
    ///
    /// # Errors
    ///
    /// - [`Error::TooLarge`] when `len` is `N` or more.
    /// - [`Error::Full`] when the bytes would reach bytes not yet released.
    #[inline(always)]
    pub fn reserve(&mut self, len: usize) -> Result<GrantW<'_, N, ALIGN>, Error> {
        let at = self.place(len)?;
        let p = at & (N - 1);
        // SAFETY: `place` returns a position with `p < N - len`, or the base
        // of the next lap with `len < N`.
        unsafe { core::hint::assert_unchecked(p + len < N) };
        Ok(self.grant(at, p, len))
    }

    /// Makes the write grant of `len` bytes at storage offset `p`.
    ///
    /// The caller guarantees `p + len < N` and that no byte of the grant is
    /// in flight.
    #[inline(always)]
    fn grant(&mut self, at: usize, p: usize, len: usize) -> GrantW<'_, N, ALIGN> {
        // SAFETY: the bytes are inside the storage. The slice covers only
        // the grant, never the whole array, so it claims no byte that DMA
        // reads. No other reference to these bytes exists. A slice from
        // `Queue::bytes` borrows the queue, and this call borrows it `&mut`.
        let buf = unsafe { core::slice::from_raw_parts_mut(self.storage.as_ptr().add(p), len) };
        GrantW {
            queue: self,
            at,
            buf,
        }
    }

    /// Reserves the contiguous room at the write position, at most `max`
    /// bytes.
    ///
    /// The grant stops one byte before the storage end. When the write
    /// position is on that last byte, the grant starts at the base. A `max`
    /// of 0 gives an empty grant.
    ///
    /// # Errors
    ///
    /// [`Error::Full`] when there is no room before bytes not yet released.
    #[inline(always)]
    pub fn reserve_up_to(&mut self, max: usize) -> Result<GrantW<'_, N, ALIGN>, Error> {
        let t = self.tail;
        let room = !t & (N - 1);
        let (at, room) = if room != 0 {
            (t, room)
        } else {
            (t.wrapping_add(1), N - 1)
        };
        // A drain can round `tail` up past `head + N`, so this is a
        // comparison and not only a subtraction.
        let used = at.wrapping_sub(self.head);
        if used >= N {
            return Err(Error::Full);
        }
        let len = max.min(N - used).min(room);
        let p = at & (N - 1);
        // SAFETY: `len <= room`, and `room` ends one byte before the storage
        // end.
        unsafe { core::hint::assert_unchecked(p + len < N) };
        Ok(self.grant(at, p, len))
    }

    #[inline(always)]
    fn commit_at(&mut self, at: usize, len: usize) {
        if at != self.tail {
            self.wrap = self.tail;
            self.wrapped = true;
            self.pass_wrap();
        }
        self.tail = at.wrapping_add(len);
    }

    /// Takes a read grant for the next contiguous committed bytes, at most
    /// `max`.
    ///
    /// The bytes of the read grant count as in flight until [`Queue::release`].
    /// The read grant starts at a multiple of `ALIGN`. The queue rounds `max` down
    /// to a multiple of `ALIGN`, so every full read grant keeps the next one
    /// aligned. The read grant is empty when no committed byte waits, or when `max`
    /// is below `ALIGN`.
    ///
    /// The call is a compiler fence with `Release` ordering. The writes of
    /// every committed record stay before it, and thus before the transfer
    /// that the caller starts after it.
    #[must_use]
    #[inline(always)]
    pub fn take(&mut self, max: usize) -> GrantR<N> {
        let max = max & !(ALIGN - 1);
        let end = if self.wrapped { self.wrap } else { self.tail };
        let n = end.wrapping_sub(self.sent).min(max);
        let offset = self.sent & (N - 1);
        self.sent = self.sent.wrapping_add(n);
        if n < max && self.sent == self.tail {
            self.tail = self.tail.wrapping_add(ALIGN - 1) & !(ALIGN - 1);
            self.sent = self.tail;
        }
        self.pass_wrap();
        compiler_fence(Ordering::Release);
        GrantR {
            // SAFETY: `offset < N`, inside the storage.
            ptr: unsafe { self.storage.add(offset) },
            len: n,
        }
    }

    /// Returns the bytes of `read` in the storage.
    ///
    /// A write grant is the only `&mut` to bytes of the storage, and it
    /// borrows the queue `&mut`. Thus no write grant exists while this `&self`
    /// borrow does, and the slice aliases no `&mut`. A read grant kept after
    /// [`Queue::release`] names bytes that a later write grant may cover.
    /// For this reason the bytes are read through the queue, and the read
    /// grant alone gives only a raw pointer.
    ///
    /// The slice is always inside this queue's storage. A read grant from
    /// another queue gives unspecified bytes of this storage.
    #[inline(always)]
    pub fn bytes(&self, read: &GrantR<N>) -> &[u8] {
        let base = self.storage.as_ptr();
        let offset = read.ptr.as_ptr().addr().wrapping_sub(base.addr()) & (N - 1);
        let len = read.len.min(N - offset);
        // SAFETY: `offset + len <= N`, inside the storage, and no `&mut` to
        // the storage exists while `&self` is borrowed, as above.
        unsafe { core::slice::from_raw_parts(base.add(offset), len) }
    }

    /// Frees every byte that [`Queue::take`] gave out.
    ///
    /// The caller calls it when the transfers of all read grants are done.
    /// It has no length, and the queue has no partial release. When nothing
    /// else waits, the queue starts again at the base.
    ///
    /// The call is a compiler fence with `Acquire` ordering. Every later
    /// write to the freed bytes stays after it, and thus after the caller's
    /// check that the transfers are done.
    #[inline(always)]
    pub fn release(&mut self) {
        compiler_fence(Ordering::Acquire);
        self.head = self.sent;
        if self.head == self.tail {
            self.clear();
        }
    }

    #[inline(always)]
    fn pass_wrap(&mut self) {
        if self.wrapped && self.wrap == self.sent {
            self.sent = self.sent.wrapping_add(N - (self.sent & (N - 1)));
            self.wrapped = false;
        }
    }
}

/// A write grant: room for one record in the storage of a [`Queue`].
///
/// A write grant is a byte slice through [`Deref`] and [`DerefMut`]. It
/// borrows the queue, so no other call on the queue compiles while the grant
/// is alive. Only [`GrantW::commit`] queues bytes. A write grant that is
/// dropped queues nothing.
#[derive(Debug)]
pub struct GrantW<'a, const N: usize, const ALIGN: usize> {
    queue: &'a mut Queue<N, ALIGN>,
    at: usize,
    buf: &'a mut [u8],
}

impl<const N: usize, const ALIGN: usize> GrantW<'_, N, ALIGN> {
    /// Queues the first `len` bytes of the grant.
    ///
    /// A `len` past the grant queues the whole grant. A `len` of 0 queues
    /// nothing.
    #[inline(always)]
    pub fn commit(self, len: usize) {
        let len = len.min(self.buf.len());
        if len != 0 {
            self.queue.commit_at(self.at, len);
        }
    }
}

impl<const N: usize, const ALIGN: usize> Deref for GrantW<'_, N, ALIGN> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        self.buf
    }
}

impl<const N: usize, const ALIGN: usize> DerefMut for GrantW<'_, N, ALIGN> {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.buf
    }
}

/// A read grant: contiguous committed bytes in the storage, from
/// [`Queue::take`].
///
/// A read grant holds only a pointer and a length. It does not borrow the
/// queue, so the CPU can reserve and commit more records while DMA reads the
/// bytes. The bytes stay reserved until [`Queue::release`]. [`Queue::bytes`]
/// gives them as a slice.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
pub struct GrantR<const N: usize> {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: a read grant is an address and a length. Its bytes are read only
// through `Queue::bytes` or through the raw pointer.
unsafe impl<const N: usize> Send for GrantR<N> {}
// SAFETY: as for `Send`.
unsafe impl<const N: usize> Sync for GrantR<N> {}

impl<const N: usize> GrantR<N> {
    /// Returns a pointer to the first byte. It is the source address of the
    /// DMA transfer.
    #[inline(always)]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    /// Returns the number of bytes.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the read grant has no bytes.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}
