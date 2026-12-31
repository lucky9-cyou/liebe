//! Plane-based 3D projective geometric algebra `R(3,0,1)` (design doc §3.1–3.2).
//!
//! Basis and storage (fixed; see `docs/decisions.md`):
//! - [`Plane`] `[e0, e1, e2, e3]`: `ax + by + cz + d = 0  <->  d e0 + a e1 + b e2 + c e3`.
//! - [`Line`] `d = [e23, e31, e12]` (Euclidean/direction), `m = [e01, e02, e03]` (ideal/moment).
//! - [`Point`] `[e032, e013, e021, e123]` = homogeneous `(x, y, z, w)`; `w = 0` is ideal.
//! - [`Motor`] `p1 = [s, e23, e31, e12]`, `p2 = [e0123, e01, e02, e03]`;
//!   quaternion `(w, x, y, z) = (s, -e23, -e31, -e12)`.

use crate::Scalar;

/// Plane `d e0 + a e1 + b e2 + c e3` stored as `[d, a, b, c]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Plane<S: Scalar>(pub [S; 4]);

/// Line (simple bivector, `d · m = 0`): direction `[e23, e31, e12]`, moment `[e01, e02, e03]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Line<S: Scalar> {
    /// Euclidean part `[e23, e31, e12]`.
    pub d: [S; 3],
    /// Ideal part `[e01, e02, e03]`.
    pub m: [S; 3],
}

/// Homogeneous point `x e032 + y e013 + z e021 + w e123` stored as `[x, y, z, w]`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Point<S: Scalar>(pub [S; 4]);

/// Even-subalgebra element (rigid motion when `M M̃ = 1`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Motor<S: Scalar> {
    /// Rotor lane `[s, e23, e31, e12]`.
    pub p1: [S; 4],
    /// Ideal lane `[e0123, e01, e02, e03]`.
    pub p2: [S; 4],
}

impl<S: Scalar> Point<S> {
    /// Euclidean point `(x, y, z, 1)`.
    #[inline(always)]
    pub const fn new(x: S, y: S, z: S) -> Self {
        Self([x, y, z, S::ONE])
    }
    /// Ideal point (direction) `(x, y, z, 0)`.
    #[inline(always)]
    pub const fn direction(x: S, y: S, z: S) -> Self {
        Self([x, y, z, S::ZERO])
    }
    /// Euclidean coordinates `(x/w, y/w, z/w)`. Undefined for ideal points.
    #[inline(always)]
    pub fn xyz(&self) -> [S; 3] {
        let iw = S::ONE / self.0[3];
        [self.0[0] * iw, self.0[1] * iw, self.0[2] * iw]
    }
}

impl<S: Scalar> Motor<S> {
    /// Identity motor.
    #[inline(always)]
    pub const fn identity() -> Self {
        let z = S::ZERO;
        Self {
            p1: [S::ONE, z, z, z],
            p2: [z, z, z, z],
        }
    }
}
