//! Differential tests of liebe against mature reference libraries.
//!
//! This crate has no library code; see `tests/`. Each test file pits one liebe module
//! against an independent implementation (`nalgebra`, `glam`) or an independent formula
//! (truncated power series, Padé matrix exponential), so a bug cannot hide behind tests
//! that only check liebe against itself.
#![no_std]
