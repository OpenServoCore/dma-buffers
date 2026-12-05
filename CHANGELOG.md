# Changelog

## 0.1.0 - unreleased

- `ring`: a read view of a ring buffer that DMA writes and the CPU reads. The ring length is a power of two, checked
  at build time. `Region` reads a sequence of elements that may wrap the ring end, field by field or as a head and a tail
  slice. `WriteCount` keeps a running count of the elements that DMA has written.
- `queue`: a bip buffer that the CPU writes and DMA reads. Every read grant that `take` returns is contiguous, so
  one read grant is one DMA transfer. `release` frees all taken bytes at once.
- The storage of a `Ring` or a `Queue` is `'static`, because a DMA transfer can outlive any stack frame.
  `Ring::from_ptr` is the only ring constructor and is `unsafe` and `const`. `Queue::new` takes a
  `&'static mut [u8; N]`. `Queue::from_ptr` is `const` and takes a pointer to a `static mut`. The queue keeps a
  pointer to its storage. `Queue::bytes` reads the bytes of a read grant.
- `ring::Error` and `queue::Error`. The API has no panic paths.
- Feature `defmt`, which derives `defmt::Format` for the error types and `queue::GrantR`.
- Minimum supported Rust version 1.92.
