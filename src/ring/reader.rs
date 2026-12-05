//! The error of a [`Reader`](super::Reader).

use core::fmt;

/// The error of a [`Reader`](super::Reader) that is too far behind the
/// writer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "defmt", derive(defmt::Format))]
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
