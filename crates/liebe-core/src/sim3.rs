//! `Sim(3)` similarity transforms (§3.3).
//!
//! Storage `(R, t, s)` with `s > 0`, acting as `p ↦ sRp + t`: scale first, then the rigid motion.
//! The tangent is `ζ = [v; ω; σ]` with `σ = ln s`, i.e. `ζ^ = [[[ω]× + σI, v], [0, 0]]` in the
//! homogeneous `4 × 4` representation `[[sR, t], [0, 1]]`.
//!
//! The left Jacobian `J_l(ζ) = Σ ad_ζⁿ/(n + 1)! = ∫₀¹ Ad(exp(τζ)) dτ` is block upper triangular,
//! `[[W, Q, c], [0, J, 0], [0, 0, 1]]`, with `W = W(σ, ω)` the translation factor of `exp`,
//! `J = J_l^{SO(3)}(ω)`, `Q` the Sim(3) analogue of Barfoot's coupling block and
//! `c = −∫₀¹ t(τζ) dτ`. It is evaluated by scaling and squaring: a Taylor series of `φ(ad_ζ)` at
//! `ζ/2ᵏ`, then `k` exact doublings `J_l(2ζ) = ½ (I + Ad(exp ζ)) J_l(ζ)`.

use core::ops::Mul;

use crate::Scalar;
use crate::lie::{LieAlgebra, LieGroup, LieJacobian};
use crate::linalg::{Mat3, Matrix, Vec3, Vector};
use crate::se3::{Se3, homogeneous};
use crate::series::sim3_w;
use crate::so3::{So3, is_rotation_matrix};

/// A similarity transform `p ↦ sRp + t` with `s > 0`.
///
/// ```
/// use liebe_core::{Sim3, So3, Vec3, Vector};
///
/// let g = Sim3::new(So3::IDENTITY, Vec3::new(3.0, 0.0, 0.0), 2.0);
/// let m = g.to_matrix();
/// assert_eq!(m * Vector([1.0, 0.0, 0.0, 1.0]), Vector([5.0, 0.0, 0.0, 1.0]));
/// assert_eq!(m * Vector([1.0, 0.0, 0.0, 0.0]), Vector([2.0, 0.0, 0.0, 0.0]));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Sim3<S: Scalar> {
    rotation: So3<S>,
    translation: Vec3<S>,
    scale: S,
}

impl<S: Scalar> Sim3<S> {
    /// The identity transform.
    pub const IDENTITY: Self =
        Self { rotation: So3::IDENTITY, translation: Vector([S::ZERO; 3]), scale: S::ONE };

    /// The transform `p ↦ scale · rotation · p + translation` with positive, finite `scale`.
    ///
    /// # Panics
    ///
    /// Debug builds panic on a nonpositive or non-finite scale. Release builds skip
    /// the check. Use [`Self::try_new`] for untrusted inputs.
    #[inline]
    pub fn new(rotation: So3<S>, translation: Vec3<S>, scale: S) -> Self {
        debug_assert!(scale > S::ZERO && scale.is_finite(), "scale must be positive: {scale:?}");
        Self { rotation, translation, scale }
    }

    /// The pure rotation `p ↦ R p`.
    #[inline]
    pub fn from_rotation(rotation: So3<S>) -> Self {
        Self::new(rotation, Vec3::zeros(), S::ONE)
    }

    /// The pure translation `p ↦ p + t`.
    #[inline]
    pub fn from_translation(translation: Vec3<S>) -> Self {
        Self::new(So3::IDENTITY, translation, S::ONE)
    }

    /// `p ↦ s R p + t` for finite inputs with `s > 0`, otherwise `None`.
    ///
    /// ```
    /// use liebe_core::{Sim3, So3, Vec3};
    ///
    /// assert!(Sim3::try_new(So3::IDENTITY, Vec3::zeros(), 0.0).is_none());
    /// ```
    #[inline]
    pub fn try_new(rotation: So3<S>, translation: Vec3<S>, scale: S) -> Option<Self> {
        let valid = scale > S::ZERO
            && scale.is_finite()
            && Vector(rotation.quaternion()).is_finite()
            && translation.is_finite();
        valid.then_some(Self { rotation, translation, scale })
    }

    /// The rotation `R`.
    #[inline(always)]
    pub const fn rotation(&self) -> So3<S> {
        self.rotation
    }

    /// The translation `t`.
    #[inline(always)]
    pub const fn translation(&self) -> Vec3<S> {
        self.translation
    }

    /// The scale `s > 0`.
    #[inline(always)]
    pub const fn scale(&self) -> S {
        self.scale
    }

    /// The homogeneous matrix `[[sR, t], [0, 1]]`.
    ///
    /// Near [`Scalar::MAX`], an entry of `R` rounded just past ±1 can overflow
    /// when scaled. If `R` passes the rotation check, that entry becomes ±s.
    #[inline]
    pub fn to_matrix(&self) -> Matrix<S, 4, 4> {
        homogeneous(scaled_rotation(self.rotation.to_matrix(), self.scale), self.translation)
    }

    /// The rigid part `p ↦ Rp + t`, dropping the scale.
    #[inline]
    pub fn rigid_part(&self) -> Se3<S> {
        Se3::new(self.rotation, self.translation)
    }
}

impl<S: Scalar> LieGroup<7> for Sim3<S> {
    const IDENTITY: Self = Self::IDENTITY;

    /// `(R, t, s)⁻¹ = (Rᵀ, −Rᵀt/s, 1/s)`.
    #[inline]
    fn inverse(&self) -> Self {
        let rotation = self.rotation.inverse();
        let scale = S::ONE / self.scale;
        Self { rotation, translation: -(rotation * self.translation) * scale, scale }
    }

    /// `exp(ζ) = (exp(ω), W(σ, ω) v, eᶠ)` with `W v = A v + B ω × v + C ω × (ω × v)`.
    #[inline]
    fn exp(zeta: Vector<S, 7>) -> Self {
        let (v, omega, sigma) = split(zeta);
        let (a, b, c) = sim3_w(sigma, omega.norm());
        let omega_v = omega.cross(&v);
        let translation = v * a + omega_v * b + omega.cross(&omega_v) * c;
        Self { rotation: So3::exp(omega), translation, scale: sigma.exp() }
    }

    /// `log(R, t, s) = [W(σ, ω)⁻¹ t; log R; ln s]`.
    #[inline]
    fn log(&self) -> Vector<S, 7> {
        let omega = self.rotation.log();
        let sigma = self.scale.ln();
        let v = solve(&w(sigma, omega), self.translation);
        join(v, omega, sigma)
    }

    /// `Ad = [[sR, [t]×R, −t], [0, R, 0], [0, 0, 1]]`.
    #[inline]
    fn adjoint(&self) -> Matrix<S, 7, 7> {
        let r = self.rotation.to_matrix();
        let t = self.translation;
        let mut ad = Matrix::zeros();
        ad.set_block(0, 0, &scaled_rotation(r, self.scale));
        ad.set_block(0, 3, &(t.skew() * r));
        ad.set_block(0, 6, &Matrix::<S, 3, 1>::from_fn(|i, _| -t[i]));
        ad.set_block(3, 3, &r);
        ad[6][6] = S::ONE;
        ad
    }
}

impl<S: Scalar> LieJacobian<7> for Sim3<S> {
    /// `J_l(ζ) = [[W, Q, c], [0, J, 0], [0, 0, 1]]` by scaling and squaring (see the module docs).
    ///
    /// The closed forms of `Q` and `c` are divided differences of `exp` over the nodes
    /// `0, σ, σ ± iθ`; outside the unit disc they cancel both as `θ → 0` (nodes `σ ± iθ` merge)
    /// and as `σ → 0` (nodes `0` and `σ` merge). Halving `ζ` until `|σ + iθ| ≤ ½` and doubling
    /// back with the exact identity `J_l(2ζ) = ½ (I + Ad(exp ζ)) J_l(ζ)` has no such cancellation.
    #[inline]
    fn left_jacobian(zeta: Vector<S, 7>) -> Matrix<S, 7, 7> {
        Blocks::left_jacobian(zeta).to_matrix()
    }

    /// `J_l⁻¹(ζ) = [[W⁻¹, −W⁻¹ Q J⁻¹, −W⁻¹ c], [0, J⁻¹, 0], [0, 0, 1]]`, for rotation angle `< 2π`.
    #[inline]
    fn left_jacobian_inv(zeta: Vector<S, 7>) -> Matrix<S, 7, 7> {
        let (_, omega, _) = split(zeta);
        let Blocks { w, q, c, .. } = Blocks::left_jacobian(zeta);
        let (w_inv, j_inv) = (inverse(&w), So3::left_jacobian_inv(omega));
        Blocks { w: w_inv, q: -(w_inv * q * j_inv), c: -(w_inv * c), j: j_inv }.to_matrix()
    }
}

/// The nonzero blocks of a matrix `[[w, q, c], [0, j, 0], [0, 0, 1]]` on `[v; ω; σ]`, the shape
/// shared by `ad`-power series, adjoints and Jacobians of `Sim(3)`.
#[derive(Clone, Copy)]
struct Blocks<S: Scalar> {
    w: Mat3<S>,
    q: Mat3<S>,
    c: Vec3<S>,
    j: Mat3<S>,
}

impl<S: Scalar> Blocks<S> {
    /// `J_l(ζ)`: the Taylor series at `ζ/2ᵏ`, then `k` doublings with `exp(ζ/2ᵏ)` squared along.
    #[inline]
    fn left_jacobian(zeta: Vector<S, 7>) -> Self {
        let (_, omega, sigma) = split(zeta);
        let halvings = halvings(sigma.squared() + omega.norm_squared());
        let small = (0..halvings).fold(zeta, |z, _| z * S::HALF);
        let (mut jacobian, mut g) = (Self::taylor(small), Sim3::exp(small));
        for _ in 0..halvings {
            jacobian = jacobian.doubled(&g);
            g = g * g;
        }
        jacobian
    }

    /// `φ(ad_ζ) = Σ ad_ζⁿ/(n + 1)!` by Horner, `H ← I + ad_ζ H / d` for `d = N + 1, …, 2`, with
    /// `ad_ζ = [[[ω]× + σI, [v]×, −v], [0, [ω]×, 0], [0, 0, 0]]`. Accurate for `|σ + iθ| ≤ ½`.
    #[inline]
    fn taylor(zeta: Vector<S, 7>) -> Self {
        let (v, omega, sigma) = split(zeta);
        let (k, v_hat) = (omega.skew(), v.skew());
        let rotate_scale = |m: Mat3<S>| k * m + m * sigma;
        let identity = Mat3::identity();
        let mut h = Self { w: identity, q: Mat3::zeros(), c: Vector::zeros(), j: identity };
        for d in (2..=taylor_terms::<S>() + 1).rev() {
            let inv = S::ONE / S::lit(d as f64);
            h = Self {
                w: identity + rotate_scale(h.w) * inv,
                q: (rotate_scale(h.q) + v_hat * h.j) * inv,
                c: (k * h.c + h.c * sigma - v) * inv,
                j: identity + k * h.j * inv,
            };
        }
        h
    }

    /// `½ (I + Ad(g)) H` with `Ad(g) = [[sR, [t]×R, −t], [0, R, 0], [0, 0, 1]]`.
    #[inline]
    fn doubled(&self, g: &Sim3<S>) -> Self {
        let r = g.rotation.to_matrix();
        let (sr, t) = (r * g.scale, g.translation);
        let half = |m: Mat3<S>| m * S::HALF;
        Self {
            w: half(self.w + sr * self.w),
            q: half(self.q + sr * self.q + t.skew() * r * self.j),
            c: (self.c + sr * self.c - t) * S::HALF,
            j: half(self.j + r * self.j),
        }
    }

    /// The full `7 × 7` matrix.
    #[inline]
    fn to_matrix(self) -> Matrix<S, 7, 7> {
        let mut m = Matrix::zeros();
        m.set_block(0, 0, &self.w);
        m.set_block(0, 3, &self.q);
        m.set_block(0, 6, &Matrix::<S, 3, 1>::from_fn(|i, _| self.c[i]));
        m.set_block(3, 3, &self.j);
        m[6][6] = S::ONE;
        m
    }
}

/// Halvings `k` that bring `|σ + iθ|²` (`modulus_sq`) to at most `¼`. `ad_ζ` has spectral radius
/// `|σ + iθ|` on the rotation-scale blocks and enters the translation blocks linearly, so this
/// bounds every Taylor term.
///
/// A non-finite `modulus_sq` takes no halvings (it would never shrink): the Taylor sum of a
/// non-finite `ζ` is already non-finite, so the Jacobian comes out NaN or infinite, not stuck.
#[inline(always)]
fn halvings<S: Scalar>(mut modulus_sq: S) -> u32 {
    let quarter = S::lit(0.25);
    let mut k = 0;
    while modulus_sq > quarter && modulus_sq.is_finite() {
        modulus_sq *= quarter;
        k += 1;
    }
    k
}

/// Taylor terms `N` of `φ(ad)` for `|σ + iθ| ≤ ½`: the translation blocks' terms are bounded by
/// `n ρⁿ⁻¹/(n + 1)!`, below `ε` at `N = 14` (f64) and `N = 8` (f32).
const fn taylor_terms<S>() -> usize {
    if size_of::<S>() == size_of::<f32>() { 8 } else { 14 }
}

impl<S: Scalar> LieAlgebra<7> for Sim3<S> {
    /// `ad_ζ = [[[ω]× + σI, [v]×, −v], [0, [ω]×, 0], [0, 0, 0]]`, the derivative of `Ad` at the
    /// identity: `[ζ₁, ζ₂] = [([ω₁]× + σ₁)v₂ − ([ω₂]× + σ₂)v₁; ω₁ × ω₂; 0]`.
    #[inline]
    fn ad(zeta: Vector<S, 7>) -> Matrix<S, 7, 7> {
        let (v, omega, sigma) = split(zeta);
        let w = omega.skew();
        let mut ad = Matrix::zeros();
        ad.set_block(0, 0, &(w + Mat3::identity() * sigma));
        ad.set_block(0, 3, &v.skew());
        ad.set_block(0, 6, &Matrix::<S, 3, 1>::from_fn(|i, _| -v[i]));
        ad.set_block(3, 3, &w);
        ad
    }
}

/// `(R₁, t₁, s₁)(R₂, t₂, s₂) = (R₁R₂, s₁R₁t₂ + t₁, s₁s₂)`.
impl<S: Scalar> Mul for Sim3<S> {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self {
            rotation: self.rotation * rhs.rotation,
            translation: self * rhs.translation,
            scale: self.scale * rhs.scale,
        }
    }
}

/// `p ↦ sRp + t`.
impl<S: Scalar> Mul<Vec3<S>> for Sim3<S> {
    type Output = Vec3<S>;

    #[inline]
    fn mul(self, p: Vec3<S>) -> Vec3<S> {
        self.rotation * p * self.scale + self.translation
    }
}

/// `sR` with `|Rᵢⱼ| ≤ 1` for exact rotations.
#[inline]
fn scaled_rotation<S: Scalar>(r: Mat3<S>, s: S) -> Mat3<S> {
    let sr = r * s;
    // A rounded rotation entry stays below 2 in magnitude, so scales up to MAX/2 are safe.
    if s > S::HALF * S::MAX && s.is_finite() && is_rotation_matrix(r) {
        return sr.map(|x| if x.abs() > S::MAX { s.copysign(x) } else { x });
    }
    sr
}

/// `ζ ↦ (v, ω, σ)`.
#[inline(always)]
const fn split<S: Scalar>(zeta: Vector<S, 7>) -> (Vec3<S>, Vec3<S>, S) {
    let [vx, vy, vz, wx, wy, wz, sigma] = zeta.0;
    (Vector([vx, vy, vz]), Vector([wx, wy, wz]), sigma)
}

/// `(v, ω, σ) ↦ ζ`.
#[inline(always)]
const fn join<S: Scalar>(v: Vec3<S>, omega: Vec3<S>, sigma: S) -> Vector<S, 7> {
    let ([vx, vy, vz], [wx, wy, wz]) = (v.0, omega.0);
    Vector([vx, vy, vz, wx, wy, wz, sigma])
}

/// `W(σ, ω) = A I + B [ω]× + C [ω]×²`.
#[inline(always)]
fn w<S: Scalar>(sigma: S, omega: Vec3<S>) -> Mat3<S> {
    let (a, b, c) = sim3_w(sigma, omega.norm());
    let k = omega.skew();
    Mat3::identity() * a + k * b + (k * k) * c
}

/// `W⁻¹ t`, with [`inverse`].
#[inline(always)]
fn solve<S: Scalar>(w: &Mat3<S>, t: Vec3<S>) -> Vec3<S> {
    inverse(w) * t
}

/// `W⁻¹` by Cramer's rule on `W/m`, `m = max |Wᵢⱼ|`: the rows of `(W/m)⁻¹` are
/// `(c₁ × c₂, c₂ × c₀, c₀ × c₁)/det(W/m)` for its columns `cᵢ`, and `W⁻¹ = (W/m)⁻¹/m`.
///
/// The structured inverse `W⁻¹ = a I + b [ω]× + c [ω]×²` would add another removable singularity
/// at `θ = 0`; Cramer needs no branch and is well conditioned here, since
/// `det W = A |φ(σ + iθ)|² > 0` for `θ ≤ π` (see [`sim3_w`]). Unscaled, though, `det W` grows
/// like `e^{3σ}/σ³` and overflows long before `W` does (`σ ≈ 30` in `f32`, `≈ 236` in `f64`),
/// which turned `W⁻¹` into zero; scaling by `m` keeps every entry of `W/m` at most one.
#[inline(always)]
fn inverse<S: Scalar>(w: &Mat3<S>) -> Mat3<S> {
    let inv_m = S::ONE / w.max_abs();
    let [c0, c1, c2] = (*w * inv_m).transpose().0.map(Vector);
    let rows = [c1.cross(&c2), c2.cross(&c0), c0.cross(&c1)];
    Matrix(rows.map(|r| r.0)) * (inv_m / c0.dot(&rows[0]))
}

#[cfg(test)]
mod tests {
    use super::{Mat3, scaled_rotation};

    #[test]
    fn scaling_does_not_hide_invalid_rotation_entries() {
        let mut r = Mat3::identity();
        // (1 + 17ε)² − 1 exceeds the 32ε budget for the Gram matrix.
        for x in [1. + 17. * f64::EPSILON, f64::INFINITY, f64::NEG_INFINITY] {
            r[0][0] = x;
            assert_eq!(scaled_rotation(r, f64::MAX), r * f64::MAX);
        }
        r[0][0] = f64::NAN;
        assert!(scaled_rotation(r, f64::MAX)[0][0].is_nan());
    }
}
