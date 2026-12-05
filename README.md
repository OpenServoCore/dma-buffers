# dma-buffers

[![CI](https://github.com/OpenServoCore/dma-buffers/actions/workflows/ci.yml/badge.svg)](https://github.com/OpenServoCore/dma-buffers/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/OpenServoCore/dma-buffers#license)
[![Rust 1.92+](https://img.shields.io/badge/rust-1.92%2B-orange.svg)](https://github.com/OpenServoCore/dma-buffers/blob/main/Cargo.toml)

Ring and queue buffers for DMA transfers on small microcontrollers, in `no_std` Rust.

When a UART or an ADC receives through DMA in circular mode, the data wraps the end of the buffer, and the CPU has to read it across that end. A transmit path needs the opposite: the CPU writes records, and DMA sends them, which works best when every transfer reads one contiguous block of memory. dma-buffers has a type for each case. `ring` reads a circular buffer that DMA writes. `queue` is a bip buffer that the CPU writes and DMA reads. A bip buffer is a ring buffer that keeps every record in one piece.

## Highlights

- `ring` reads a DMA receive buffer in place, element by element, field by field, or as one or two slices.
- `queue` hands out read grants that never wrap the storage end, so one read grant is one DMA transfer.
- The buffers do not allocate and use no atomics or critical sections. One context owns each buffer through `&mut`.
- No call in the API can panic.

## Getting started

Add it to `Cargo.toml`:

```toml
[dependencies]
dma-buffers = "0.1"
```

To read a receive ring, make a view of the `static mut` array that the DMA channel writes in circular mode. Its length must be a power of two. Read the DMA write position. Pass it through `observe`. `observe` is a compiler fence that keeps the reads of the ring after it. Then read the elements from the last read position up to the write position:

```rust
use dma_buffers::ring::Ring;

type Rx = [u8; 256];

// The DMA channel writes this array in circular mode.
static mut RX: Rx = [0; 256];

// Stands in for reading the DMA write index from the channel.
fn dma_write_index() -> usize {
    0
}

// Hands every byte written since the last call to `handle`.
fn poll(ring: Ring<Rx>, read: &mut usize, handle: impl FnMut(u8)) {
    let write = ring.observe(dma_write_index());
    let new = Ring::<Rx>::dist(*read, write);
    ring.region(*read, new).iter().for_each(handle);
    *read = write;
}

// SAFETY: only the DMA channel writes `RX`, and it does not overwrite bytes
// while `poll` reads them.
let ring = unsafe { Ring::from_ptr(&raw const RX) };
let mut read = 0;
poll(ring, &mut read, |byte| {
    let _ = byte;
});
```

To send through a queue, make the queue over a `static mut` array. Reserve room for a record. Write the record and commit it. Take a read grant and point the DMA channel at its bytes. Release the queue when the transfer is done:

```rust
use dma_buffers::queue::Queue;

#[repr(align(4))]
struct Storage([u8; 256]);

static mut STORAGE: Storage = Storage([0; 256]);

// Stands in for starting a DMA transfer of `len` bytes from `src`.
fn start_transfer(src: *const u8, len: usize) {
    let _ = (src, len);
}

// 256 bytes of storage, and every read grant starts at a multiple of 4 bytes.
// SAFETY: only this queue uses `STORAGE`.
let mut queue = unsafe { Queue::<256, 4>::from_ptr(&raw mut STORAGE.0) };

if let Ok(mut grant) = queue.reserve(5) {
    grant.copy_from_slice(b"hello");
    grant.commit(5);
}

// A read grant for at most 64 bytes.
let read = queue.take(64);
if !read.is_empty() {
    start_transfer(read.as_ptr(), read.len());
}

// When the transfer is done:
queue.release();
```

## Feature flags

| Feature | What it turns on | Default |
|---|---|---|
| `defmt` | `defmt::Format` for `ring::Error`, `queue::Error` and `queue::GrantR`. | off |

## Using it well

### Storage

The storage of a `Ring` or a `Queue` is `'static`, because a DMA transfer can outlive any stack frame. A buffer on the stack could go out of scope while the DMA channel still reads or writes it. The usual storage is a `static mut` array. `StaticCell` from the `static_cell` crate and `singleton!` from the `cortex-m` crate also give `'static` storage.

`Ring::from_ptr` is the only way to make a ring view. It is `unsafe`, because its contract has two parts that the compiler cannot check. The storage must be memory that the compiler does not assume constant, and the DMA channel must not overwrite elements while the CPU reads them. A safe constructor from a `&'static` array would break the first part. It would accept an immutable `static`, which the compiler can put in flash or whose reads it can replace with the initial value, because it assumes the bytes never change. Storage that DMA writes is a `static mut` or is inside an `UnsafeCell`.

`Queue::new` takes a `&'static mut [u8; N]`, which `StaticCell` and `singleton!` give. `Queue::from_ptr` takes a pointer to a `static mut` array. It is `const`, so a queue can be the value of a `static`. The queue keeps a pointer to its storage and never a `&mut` to the whole array, because such a reference would also cover the bytes that DMA reads. No method of the queue takes the storage as an argument.

### Positions and the DMA write position

A ring position is a wrapping integer, and its low bits are the index in the ring. Any width works, from a `u16` index to a running `u32` count. The caller reads the DMA write position from the hardware and passes it through `Ring::observe` at once. `observe` is a compiler fence and emits no instruction. It keeps the reads of the ring after the read of the position. `Ring::dist` gives the number of elements between two positions, modulo the ring length, so it cannot see a full lap.

### Overruns

The contract of `Ring::from_ptr` says that the DMA channel does not overwrite elements while the CPU reads them. A reader that falls one full ring behind loses its oldest elements. To find out, keep a `WriteCount`. Its `update` folds the DMA write index into a running `u32` count. After an overrun, `Ring::laps` of the unread count is 1 or more. The count is correct while less than one full ring is written between two updates.

### Regions

`Ring::region` gives a `Region`. A `Region` is a sequence of elements that may wrap the end of the ring. Its field reads (`get`, `array_at`, `u16_le_at`, `u32_le_at`) check the length once and return `Err(Error::OutOfRange)` when the field does not fit. `segments` gives the region as a head and a tail slice, for a CRC or a copy, and `as_slice` gives one slice when the region does not wrap. A `Region` can also be made from a plain slice, so one parser reads both.

### The queue cycle

`reserve` gives a write grant, `GrantW`, and only `commit` queues its bytes. A dropped write grant queues nothing. `take` gives a read grant, `GrantR`, for the next contiguous committed bytes and counts them as in flight. A read grant holds only a pointer and a length and does not borrow the queue, so the CPU can queue more records while DMA reads the bytes. `Queue::bytes` gives the bytes of a read grant as a slice. It borrows the queue, so no write grant can exist while the slice does. `release` frees every byte that `take` gave out, so the caller calls it only when the transfers of all read grants are done. The queue has no partial release. A write grant holds at most `N - 1` bytes, and a record that does not fit before the storage end starts at the base.

`Queue<N, ALIGN>` starts every read grant at a multiple of `ALIGN`, counted from the start of the storage. The queue cannot align the storage itself, so the caller puts it in a wrapper such as `#[repr(align(4))]`.

### Checks at build time

A ring length, and the `N` and `ALIGN` of a queue, must be powers of two, with `ALIGN` at most `N`. `Ring::array`, `Region::array_at` and `Region::copy_to_at_most` take at most 4 elements. A wrong value fails the build with a message that names the rule. The check runs when the code is compiled to a program or a test, so `cargo build` reports it and `cargo check` does not.

## Further reading

- [API documentation](https://docs.rs/dma-buffers): every type and function, with its errors and safety rules.
- [CHANGELOG.md](https://github.com/OpenServoCore/dma-buffers/blob/main/CHANGELOG.md): the changes in each release.

## Contributing

dma-buffers was built for OpenServoCore, an open smart-servo project.

CI runs on every pull request. It checks the formatting, runs clippy for the host, `riscv32imc-unknown-none-elf` and `thumbv6m-none-eabi` with and without `defmt`, runs the tests, builds the docs with missing docs denied and checks the package. It also runs the tests and the bare-metal builds on Rust 1.92, the minimum supported version, and the tests under Miri. The [workflow file](https://github.com/OpenServoCore/dma-buffers/blob/main/.github/workflows/ci.yml) has the details.

To run the checks locally:

```sh
cargo fmt --check
cargo clippy --tests -- -D warnings
cargo test
cargo +nightly miri test
```

Raising the minimum supported Rust version is a minor version change.

## License

Licensed under either of [MIT](https://github.com/OpenServoCore/dma-buffers/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/OpenServoCore/dma-buffers/blob/main/LICENSE-APACHE), at your option.
