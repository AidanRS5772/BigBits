// Without the `std` feature the crate is the static family alone: `core` only, one thread, no
// heap (docs/parallel.md, "Without std"). Static code is the same in both builds and has no
// `cfg(feature = "std")` of its own; each dynamic-only item carries one where it stands.
#![cfg_attr(not(feature = "std"), no_std)]
#![allow(unused_imports)]
#![allow(long_running_const_eval)]
extern crate core;
// The tuner's check workloads are shared with a benchmark, which names this crate from outside.
#[cfg(feature = "tune")]
extern crate self as big_bits;

pub mod bit_nums;
#[doc(hidden)]
pub mod tuning;
pub mod utils;

#[cfg(all(test, feature = "std"))]
mod tests;

#[cfg(feature = "_bench_internals")]
#[doc(hidden)]
pub use utils::{mul::*, utils::*};
