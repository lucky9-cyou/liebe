//! Zero-cost compile-time coordinate frames (design doc §4).
#![no_std]

#[cfg(feature = "dyn-frame")]
extern crate alloc;
