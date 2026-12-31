//! Fixed-size vectors, row-major matrices and symmetric factorizations.
//!
//! Vectors and matrices are `#[repr(transparent)]` over plain arrays and deref to them, so
//! `v[i]`, `m[row][col]` and `let [x, y, z] = *v;` all work.

mod factor;

use core::ops::{Add, AddAssign, Deref, DerefMut, Mul, MulAssign, Neg, Sub, SubAssign};

pub use factor::{Cholesky, LdltError, PivotedLdlt};

use crate::scalar::power_of_two_near;
// Qualify Lanes to keep Scalar::mul_add unambiguous.
use crate::{Scalar, lanes};

mod cramer;

/// Column vector `[S; N]`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
#[repr(transparent)]
pub struct Vector<S, const N: usize>(pub [S; N]);

/// Row-major `R × C` matrix, indexed `m[row][col]`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
#[repr(transparent)]
pub struct Matrix<S, const R: usize, const C: usize>(pub [[S; C]; R]);

/// 3-vector.
pub type Vec3<S> = Vector<S, 3>;
/// 3 × 3 matrix.
pub type Mat3<S> = Matrix<S, 3, 3>;

/// `maxᵢ |xᵢ|`, zero for an empty input and NaN if any entry is NaN.
///
/// ```
/// use liebe_core::linalg::max_abs;
///
/// assert_eq!(max_abs([-2.0, 1.0]), 2.0);
/// assert!(max_abs([f64::INFINITY, f64::NAN]).is_nan());
/// ```
#[inline]
pub fn max_abs<S: Scalar>(entries: impl IntoIterator<Item = S>) -> S {
    // Scalar::max skips a lone NaN and can make an invalid residual look small.
    entries.into_iter().fold(S::ZERO, |largest, x| {
        let magnitude = x.abs();
        if magnitude.is_nan() || magnitude > largest { magnitude } else { largest }
    })
}

/// `s √(Σᵢ (xᵢ / s)²)` with `s = maxᵢ |xᵢ|` for a replayable iterator.
///
/// A clone supplies the first pass for [`max_abs`]. Empty or all-zero inputs
/// return zero. A non-finite scale is returned unchanged.
///
/// ```
/// use liebe_core::linalg::scaled_norm;
///
/// let tiny = f64::from_bits(1);
/// let blocks = [[tiny, -tiny], [tiny, -tiny]];
/// assert_eq!(scaled_norm(blocks.iter().flatten().copied()), 2.0 * tiny);
/// ```
#[inline]
pub fn scaled_norm<S: Scalar>(entries: impl Iterator<Item = S> + Clone) -> S {
    let scale = max_abs(entries.clone());
    if scale == S::ZERO || !scale.is_finite() {
        return scale;
    }
    // A subnormal scale can have an infinite reciprocal.
    let scaled = entries.map(|x| x / scale);
    let squared = scaled.fold(S::ZERO, |sum, x| x.mul_add(x, sum));
    squared.sqrt() * scale
}

/// `⟨x,y⟩` with compensated products and sums for absolute residual checks.
///
/// Stores up to `2N` terms in double precision and uses `O(N²)` operations.
/// Use [`Vector::dot`] for ordinary products. Compensation cannot recover
/// terms lost to underflow or prevent intermediate overflow.
///
/// ```
/// use liebe_core::{Vector, linalg::compensated_dot};
///
/// let x = Vector([1e16, 1.0, -1e16]);
/// assert_eq!(compensated_dot(x, Vector([1.0; 3])), 1.0);
/// ```
#[inline]
pub fn compensated_dot<S: Scalar, const N: usize>(x: Vector<S, N>, y: Vector<S, N>) -> S {
    // A single correction can itself lose a small term between opposite product errors.
    // Grow a low-to-high expansion, with at most two components per product.
    let mut storage = [[0.0; 2]; N];
    let expansion = storage.as_flattened_mut();
    let mut len = 0;
    for (a, b) in x.0.into_iter().zip(y.0) {
        let (product, error) = two_product(a, b);
        for mut term in [error, product] {
            if term == 0.0 {
                continue;
            }
            for part in &mut expansion[..len] {
                (term, *part) = two_sum(term, *part);
            }
            expansion[len] = term;
            len += 1;
        }
    }
    S::lit(expansion[..len].iter().sum())
}

/// Knuth's TwoSum recovers the rounding error regardless of which addend is larger.
#[inline]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let sum = a + b;
    let rounded_b = sum - a;
    (sum, (a - (sum - rounded_b)) + (b - rounded_b))
}

/// A widened `f32` product fits exactly in `f64`. For `f64` the subtraction must
/// fuse even on targets where [`Scalar::mul_add`] rounds the product first.
#[inline]
fn two_product<S: Scalar>(a: S, b: S) -> (f64, f64) {
    let (a, b) = (a.to_f64(), b.to_f64());
    let product = a * b;
    if size_of::<S>() == size_of::<f32>() {
        return (product, 0.0);
    }
    #[cfg(feature = "std")]
    let error = a.mul_add(b, -product);
    #[cfg(not(feature = "std"))]
    let error = libm::fma(a, b, -product);
    (product, error)
}

impl<S: lanes::Lanes, const N: usize> Vector<S, N> {
    /// Builds a vector from `f(i)`.
    #[inline(always)]
    pub fn from_fn(f: impl FnMut(usize) -> S) -> Self {
        Self(core::array::from_fn(f))
    }

    /// Applies `f` to every entry.
    #[inline(always)]
    pub fn map(self, f: impl Fn(S) -> S) -> Self {
        Self(self.0.map(f))
    }

    /// Combines entries pairwise with `f`.
    #[inline(always)]
    pub fn zip_map(self, rhs: Self, f: impl Fn(S, S) -> S) -> Self {
        Self::from_fn(|i| f(self[i], rhs[i]))
    }

    /// `⟨self, rhs⟩`.
    #[inline(always)]
    pub fn dot(&self, rhs: &Self) -> S {
        (0..N).fold(S::splat(Scalar::ZERO), |acc, i| self[i].mul_add(rhs[i], acc))
    }

    /// `‖self‖²`.
    #[inline(always)]
    pub fn norm_squared(&self) -> S {
        self.dot(self)
    }

    /// `‖self‖`.
    #[inline(always)]
    pub fn norm(&self) -> S {
        self.norm_squared().sqrt()
    }
}

impl<S: Scalar, const N: usize> Vector<S, N> {
    /// The zero vector.
    #[inline(always)]
    pub const fn zeros() -> Self {
        Self([S::ZERO; N])
    }

    /// `[a; b]`, with `A + B = N` checked at compile time.
    ///
    /// ```
    /// use liebe_core::Vector;
    ///
    /// const X: Vector<f64, 3> = Vector::concat(Vector([1.0, 2.0]), Vector([3.0]));
    /// assert_eq!(X.segment::<2>(0), Vector([1.0, 2.0]));
    /// assert_eq!(X.segment::<1>(2), Vector([3.0]));
    /// ```
    ///
    /// ```compile_fail
    /// use liebe_core::Vector;
    ///
    /// const X: Vector<f64, 2> = Vector::concat(Vector([1.0, 2.0]), Vector([3.0]));
    /// ```
    #[inline(always)]
    pub const fn concat<const A: usize, const B: usize>(a: Vector<S, A>, b: Vector<S, B>) -> Self {
        const { assert!(A + B == N) }
        let mut joined = Self::zeros();
        let (first, second) = joined.0.split_at_mut(A);
        first.copy_from_slice(&a.0);
        second.copy_from_slice(&b.0);
        joined
    }

    /// The `i`-th standard basis vector, or zero if `i >= N`.
    #[inline(always)]
    pub fn unit(i: usize) -> Self {
        Self::from_fn(|k| if k == i { S::ONE } else { S::ZERO })
    }

    /// `‖self‖∞`, zero for an empty vector and NaN if any entry is NaN.
    #[inline(always)]
    pub fn max_abs(&self) -> S {
        max_abs(self.iter().copied())
    }

    /// Whether every component is finite.
    #[inline(always)]
    pub fn is_finite(&self) -> bool {
        self.iter().all(|x| x.is_finite())
    }

    /// `s ‖self / s‖₂` with `s = ‖self‖∞`, avoiding overflow and underflow in the squares.
    ///
    /// Zero and non-finite scales are returned unchanged.
    ///
    /// ```
    /// use liebe_core::Vector;
    ///
    /// let v = Vector([f64::MAX, 0.0]);
    /// assert!(v.is_finite() && v.norm().is_infinite());
    /// assert_eq!(v.scaled_norm(), v.max_abs());
    /// ```
    #[inline]
    pub fn scaled_norm(&self) -> S {
        scaled_norm(self.iter().copied())
    }

    /// A binary multiplier for rescaling coordinates, bounded even for subnormals.
    #[inline]
    pub(crate) fn inverse_binary_scale(&self) -> S {
        S::ONE / power_of_two_near(max_abs(self.iter().copied().chain([S::MIN_POSITIVE])))
    }

    /// `self / ‖self‖` for any finite nonzero vector, even if the norm overflows.
    #[inline(always)]
    pub fn normalized(&self) -> Self {
        let squared = self.norm_squared();
        if (S::MIN_POSITIVE..=S::MAX).contains(&squared) {
            return *self * (S::ONE / squared.sqrt());
        }
        // Keep the largest component at ±1 even if its reciprocal would overflow.
        let scale = self.max_abs();
        let scaled = self.map(|x| x / scale);
        scaled * (S::ONE / scaled.norm())
    }

    /// `self rhsᵀ`.
    #[inline(always)]
    pub fn outer<const C: usize>(&self, rhs: &Vector<S, C>) -> Matrix<S, N, C> {
        Matrix::from_fn(|i, j| self[i] * rhs[j])
    }

    /// The `N × 1` matrix with this vector as its only column.
    #[inline(always)]
    pub fn to_column(&self) -> Matrix<S, N, 1> {
        Matrix(self.0.map(|x| [x]))
    }

    /// The sub-vector of length `M` starting at `start`.
    ///
    /// # Panics
    ///
    /// If any requested entry is outside the vector.
    #[inline(always)]
    pub const fn segment<const M: usize>(&self, start: usize) -> Vector<S, M> {
        if M == 0 {
            return Vector::zeros();
        }
        let (_, tail) = self.0.split_at(start);
        Vector(*tail.first_chunk().expect("segment exceeds vector"))
    }

    /// Overwrites the sub-vector starting at `start` with `src`.
    ///
    /// # Panics
    ///
    /// If the destination range `start..start + M` is outside the vector.
    #[inline(always)]
    pub fn set_segment<const M: usize>(&mut self, start: usize, src: &Vector<S, M>) {
        self[start..start + M].copy_from_slice(&src.0);
    }
}

impl<S: lanes::Lanes> Vec3<S> {
    /// `(x, y, z)`.
    #[inline(always)]
    pub const fn new(x: S, y: S, z: S) -> Self {
        Self([x, y, z])
    }

    /// `self × rhs`.
    #[inline(always)]
    pub fn cross(&self, rhs: &Self) -> Self {
        let [a, b, c] = self.0;
        let [x, y, z] = rhs.0;
        Self([b * z - c * y, c * x - a * z, a * y - b * x])
    }
}

impl<S: Scalar> Vec3<S> {
    /// A unit vector orthogonal to this finite vector, or `+x` for zero.
    ///
    /// The direction can jump when the least aligned coordinate axis changes.
    #[inline]
    pub fn any_perpendicular(&self) -> Self {
        let scale = self.max_abs();
        if scale == S::ZERO {
            return Self::unit(0);
        }
        // Crossing with the least aligned axis keeps a component of magnitude one.
        let [x, y, z] = self.0.map(S::abs);
        let axis = if x <= y && x <= z {
            0
        } else if y <= z {
            1
        } else {
            2
        };
        self.map(|v| v / scale).cross(&Self::unit(axis)).normalized()
    }

    /// Orthonormal tangent basis `[b₁ b₂]` with `b₁ × b₂ = self` for a **unit** normal.
    ///
    /// The Duff et al. (2017) construction is valid at both poles. Choose a fixed normal
    /// for differentiation since the basis changes charts across `z = 0`.
    ///
    /// # Panics
    ///
    /// Debug builds panic unless [`Self::is_unit`] holds. Release builds skip the check.
    #[inline]
    pub fn tangent_basis(&self) -> Matrix<S, 3, 2> {
        debug_assert!(self.is_unit(), "tangent_basis requires a unit normal");
        let [x, y, z] = self.0;
        let sign = S::ONE.copysign(z);
        let a = -S::ONE / (sign + z);
        let b = x * y * a;
        Matrix([[S::ONE + sign * x * x * a, b], [sign * b, sign + y * y * a], [-sign * x, -y]])
    }

    /// Whether `|n·n − 1| ≤ 32ε`, allowing for normalization, rotation and the dot product.
    #[inline]
    pub fn is_unit(&self) -> bool {
        (self.norm_squared() - S::ONE).abs() <= S::lit(32.0) * S::EPSILON
    }

    /// The skew-symmetric matrix `[self]×`, with `[a]× b = a × b`.
    #[inline(always)]
    pub fn skew(&self) -> Mat3<S> {
        let [x, y, z] = self.0;
        let o = S::ZERO;
        Matrix([[o, -z, y], [z, o, -x], [-y, x, o]])
    }
}

impl<S: lanes::Lanes, const R: usize, const C: usize> Matrix<S, R, C> {
    /// Builds a matrix from `f(row, col)`.
    #[inline(always)]
    pub fn from_fn(mut f: impl FnMut(usize, usize) -> S) -> Self {
        Self(core::array::from_fn(|i| core::array::from_fn(|j| f(i, j))))
    }

    /// Applies `f` to every entry.
    #[inline(always)]
    pub fn map(self, f: impl Fn(S) -> S) -> Self {
        Self(self.0.map(|row| row.map(&f)))
    }

    /// Combines entries pairwise with `f`.
    #[inline(always)]
    pub fn zip_map(self, rhs: Self, f: impl Fn(S, S) -> S) -> Self {
        Self::from_fn(|i, j| f(self[i][j], rhs[i][j]))
    }
}

impl<S: Scalar, const R: usize, const C: usize> Matrix<S, R, C> {
    /// The zero matrix.
    #[inline(always)]
    pub const fn zeros() -> Self {
        Self([[S::ZERO; C]; R])
    }

    /// `selfᵀ`.
    #[inline(always)]
    pub fn transpose(&self) -> Matrix<S, C, R> {
        Matrix::from_fn(|i, j| self[j][i])
    }

    /// Column `j`.
    ///
    /// # Panics
    ///
    /// If `j >= C` and the matrix has at least one row.
    #[inline(always)]
    pub fn column(&self, j: usize) -> Vector<S, R> {
        Vector::from_fn(|i| self[i][j])
    }

    /// Overwrites column `j` with `src`.
    ///
    /// # Panics
    ///
    /// If `j >= C` and the matrix has at least one row.
    #[inline(always)]
    pub fn set_column(&mut self, j: usize, src: &Vector<S, R>) {
        for (row, &x) in self.iter_mut().zip(src.iter()) {
            row[j] = x;
        }
    }

    /// The `BR × BC` block at `(r0, c0)`.
    ///
    /// # Panics
    ///
    /// If any requested entry is outside the matrix.
    #[inline(always)]
    pub fn block<const BR: usize, const BC: usize>(
        &self,
        r0: usize,
        c0: usize,
    ) -> Matrix<S, BR, BC> {
        Matrix::from_fn(|i, j| self[r0 + i][c0 + j])
    }

    /// Overwrites the block at `(r0, c0)` with `src`.
    ///
    /// # Panics
    ///
    /// If the destination rows exceed `0..R` or a written column range exceeds `0..C`.
    #[inline(always)]
    pub fn set_block<const BR: usize, const BC: usize>(
        &mut self,
        r0: usize,
        c0: usize,
        src: &Matrix<S, BR, BC>,
    ) {
        for (row, src_row) in self[r0..r0 + BR].iter_mut().zip(src.iter()) {
            row[c0..c0 + BC].copy_from_slice(src_row);
        }
    }

    /// `maxᵢⱼ |mᵢⱼ|`, zero for an empty matrix and NaN if any entry is NaN.
    #[inline(always)]
    pub fn max_abs(&self) -> S {
        max_abs(self.iter().flatten().copied())
    }
}

impl<S: Scalar, const N: usize> Matrix<S, N, N> {
    /// The identity matrix.
    #[inline(always)]
    pub fn identity() -> Self {
        Self::from_fn(|i, j| if i == j { S::ONE } else { S::ZERO })
    }

    /// `diag(d)`.
    #[inline(always)]
    pub fn diagonal(d: &Vector<S, N>) -> Self {
        Self::from_fn(|i, j| if i == j { d[i] } else { S::ZERO })
    }
}

impl<S: Scalar> Mat3<S> {
    /// Builds a matrix from its columns.
    #[inline(always)]
    pub fn from_columns(c0: &Vec3<S>, c1: &Vec3<S>, c2: &Vec3<S>) -> Self {
        Self::from_fn(|i, j| [c0, c1, c2][j][i])
    }

    /// `det(self)`.
    #[inline(always)]
    pub fn determinant(&self) -> S {
        Vector(self[0]).dot(&Vector(self[1]).cross(&Vector(self[2])))
    }

    /// `A⁻¹` by Cramer's rule with an independent binary scale for each row.
    ///
    /// Returns `None` for a numerically singular matrix or non-finite input or output.
    /// For a single right-hand side, [`Self::solve`] can also handle a matrix
    /// whose inverse is too large to represent.
    ///
    /// ```
    /// use liebe_core::{Mat3, Vec3};
    ///
    /// let a = Mat3::diagonal(&Vec3::new(2.0, 1.0, -4.0));
    /// assert_eq!(a.try_inverse().unwrap() * a, Mat3::identity());
    /// assert!(Mat3::<f64>::zeros().try_inverse().is_none());
    /// ```
    #[inline]
    pub fn try_inverse(&self) -> Option<Self> {
        let (adj, det, scale) = self.cramer_factors()?;
        let result = if self.has_tiny_entries(scale) {
            Self::from_fn(|i, j| self.cramer_component(i, Vec3::unit(j), scale, det))
        } else {
            let inv_det = S::ONE / det;
            Self::from_fn(|i, j| adj[i][j] * inv_det * scale[j])
        };
        result.max_abs().is_finite().then_some(result)
    }

    /// `x = A⁻¹ b` from the row-scaled system `(D A) x = D b`.
    ///
    /// Returns `None` for a numerically singular matrix or non-finite input or output.
    ///
    /// ```
    /// use liebe_core::{Mat3, Vec3};
    ///
    /// let a = Mat3::identity() * f64::MIN_POSITIVE;
    /// let x = Vec3::new(1.0, 0.0, -1.0);
    /// assert_eq!(a.solve(a * x), Some(x));
    /// ```
    #[inline]
    pub fn solve(&self, b: Vec3<S>) -> Option<Vec3<S>> {
        if !b.is_finite() {
            return None;
        }
        let (adj, det, scale) = self.cramer_factors()?;
        let rhs = Vec3::from_fn(|i| b[i] * scale[i]);
        // A component smaller than one ulp of the largest can disappear
        // in a partial sum even when the two larger terms cancel exactly.
        let floor = max_abs([S::MIN_POSITIVE.sqrt(), S::EPSILON * rhs.max_abs()]);
        if !self.has_tiny_entries(scale) && (0..3).all(|i| b[i] == S::ZERO || rhs[i].abs() >= floor)
        {
            let x = (adj * rhs) * (S::ONE / det);
            if x.is_finite() {
                return Some(x);
            }
        }
        // Evaluate the original numerators with separate binary exponents.
        let x = Vec3::from_fn(|i| self.cramer_component(i, b, scale, det));
        x.is_finite().then_some(x)
    }

    /// Whether a nonzero entry of `A` scales below the fourth root of MIN_POSITIVE.
    /// Each Cramer term uses two such factors and one scaled right-hand side,
    /// whose square-root threshold accounts for the remaining half exponent.
    #[inline]
    fn has_tiny_entries(&self, scale: Vec3<S>) -> bool {
        let floor = S::MIN_POSITIVE.sqrt().sqrt();
        (0..3).any(|i| self[i].iter().any(|&v| v != S::ZERO && (v * scale[i]).abs() < floor))
    }

    /// `(adj B, det B, diag D)` for `B = D A`. The adjugate has columns
    /// `(b × c, c × a, a × b)` for the rows `a, b, c` of `B`. An unscaled
    /// determinant grows cubically.
    #[inline]
    fn cramer_factors(&self) -> Option<(Self, S, Vec3<S>)> {
        let rows = self.0.map(Vector);
        let scale = Vector(rows.map(|row| row.inverse_binary_scale()));
        let [a, b, c] = core::array::from_fn(|i| rows[i] * scale[i]);
        let adjugate = |cross: fn(&Vec3<S>, &Vec3<S>) -> Vec3<S>| {
            Self::from_columns(&cross(&b, &c), &cross(&c, &a), &cross(&a, &b))
        };
        let mut adj = adjugate(Vec3::cross);
        let mut det = a.dot(&adj.column(0));
        if !det.is_finite() {
            return None;
        }
        // Six triple products with up to five roundings each. Near rank one,
        // cancellation in the minors can make this error scale much larger
        // than ε max |B| max |adj B| even if det B is well above roundoff.
        let norms = [a, b, c].map(|row| row.max_abs());
        let [u, v, w] = norms;
        let row_product = u * v * w;
        let largest = max_abs(norms);
        if det.abs() <= S::lit(16.0) * S::EPSILON * row_product
            || largest * adj.max_abs() < row_product
        {
            adj = adjugate(compensated_cross);
            det = compensated_dot(a, adj.column(0));
            // Bound the reciprocal condition estimate |det B| / (max |B| max |adj B|).
            if det.abs() <= S::lit(4.0) * S::EPSILON * largest * adj.max_abs() {
                return None;
            }
        }
        Some((adj, det, scale))
    }

    /// The axial vector of the antisymmetric part, inverse of [`Vec3::skew`].
    #[inline(always)]
    pub fn vee(&self) -> Vec3<S> {
        let m = &self.0;
        Vector([m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]]) * S::HALF
    }
}

/// `a × b` with compensated 2 × 2 minors.
#[inline]
pub(crate) fn compensated_cross<S: Scalar>(a: &Vec3<S>, b: &Vec3<S>) -> Vec3<S> {
    let [x, y, z] = a.0;
    let [u, v, w] = b.0;
    Vector([
        compensated_dot(Vector([y, -z]), Vector([w, v])),
        compensated_dot(Vector([z, -x]), Vector([u, w])),
        compensated_dot(Vector([x, -y]), Vector([v, u])),
    ])
}

// ---- Deref / conversions ------------------------------------------------------------

impl<S, const N: usize> Deref for Vector<S, N> {
    type Target = [S; N];
    #[inline(always)]
    fn deref(&self) -> &[S; N] {
        &self.0
    }
}

impl<S, const N: usize> DerefMut for Vector<S, N> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [S; N] {
        &mut self.0
    }
}

impl<S, const R: usize, const C: usize> Deref for Matrix<S, R, C> {
    type Target = [[S; C]; R];
    #[inline(always)]
    fn deref(&self) -> &[[S; C]; R] {
        &self.0
    }
}

impl<S, const R: usize, const C: usize> DerefMut for Matrix<S, R, C> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [[S; C]; R] {
        &mut self.0
    }
}

impl<S, const N: usize> From<[S; N]> for Vector<S, N> {
    #[inline(always)]
    fn from(a: [S; N]) -> Self {
        Self(a)
    }
}

impl<S, const N: usize> From<Vector<S, N>> for [S; N] {
    #[inline(always)]
    fn from(v: Vector<S, N>) -> Self {
        v.0
    }
}

impl<S, const R: usize, const C: usize> From<[[S; C]; R]> for Matrix<S, R, C> {
    #[inline(always)]
    fn from(a: [[S; C]; R]) -> Self {
        Self(a)
    }
}

// ---- Operators ----------------------------------------------------------------------

macro_rules! elementwise {
    ($ty:ident<$($n:ident),+>) => {
        impl<S: lanes::Lanes, $(const $n: usize),+> Add for $ty<S, $($n),+> {
            type Output = Self;
            #[inline(always)]
            fn add(self, rhs: Self) -> Self {
                self.zip_map(rhs, |a, b| a + b)
            }
        }

        impl<S: lanes::Lanes, $(const $n: usize),+> Sub for $ty<S, $($n),+> {
            type Output = Self;
            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                self.zip_map(rhs, |a, b| a - b)
            }
        }

        impl<S: lanes::Lanes, $(const $n: usize),+> Neg for $ty<S, $($n),+> {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                self.map(|a| -a)
            }
        }

        impl<S: lanes::Lanes, $(const $n: usize),+> Mul<S> for $ty<S, $($n),+> {
            type Output = Self;
            #[inline(always)]
            fn mul(self, k: S) -> Self {
                self.map(|a| a * k)
            }
        }

        impl<S: lanes::Lanes, $(const $n: usize),+> AddAssign for $ty<S, $($n),+> {
            #[inline(always)]
            fn add_assign(&mut self, rhs: Self) {
                *self = *self + rhs;
            }
        }

        impl<S: lanes::Lanes, $(const $n: usize),+> SubAssign for $ty<S, $($n),+> {
            #[inline(always)]
            fn sub_assign(&mut self, rhs: Self) {
                *self = *self - rhs;
            }
        }

        impl<S: lanes::Lanes, $(const $n: usize),+> MulAssign<S> for $ty<S, $($n),+> {
            #[inline(always)]
            fn mul_assign(&mut self, k: S) {
                *self = *self * k;
            }
        }
    };
}

elementwise!(Vector<N>);
elementwise!(Matrix<R, C>);

/// `k * v` and `k * m` with the scalar on the left, as in the formulas.
macro_rules! scalar_left_mul {
    ($($t:ty),*) => {$(
        impl<const N: usize> Mul<Vector<$t, N>> for $t {
            type Output = Vector<$t, N>;
            #[inline(always)]
            fn mul(self, v: Vector<$t, N>) -> Vector<$t, N> {
                v * self
            }
        }

        impl<const R: usize, const C: usize> Mul<Matrix<$t, R, C>> for $t {
            type Output = Matrix<$t, R, C>;
            #[inline(always)]
            fn mul(self, m: Matrix<$t, R, C>) -> Matrix<$t, R, C> {
                m * self
            }
        }
    )*};
}

scalar_left_mul!(f32, f64);

impl<S: Scalar, const R: usize, const K: usize, const C: usize> Mul<Matrix<S, K, C>>
    for Matrix<S, R, K>
{
    type Output = Matrix<S, R, C>;
    #[inline(always)]
    fn mul(self, rhs: Matrix<S, K, C>) -> Matrix<S, R, C> {
        Matrix::from_fn(|i, j| (0..K).fold(S::ZERO, |acc, k| self[i][k].mul_add(rhs[k][j], acc)))
    }
}

impl<S: Scalar, const R: usize, const C: usize> Mul<Vector<S, C>> for Matrix<S, R, C> {
    type Output = Vector<S, R>;
    #[inline(always)]
    fn mul(self, x: Vector<S, C>) -> Vector<S, R> {
        Vector::from_fn(|i| Vector(self[i]).dot(&x))
    }
}
