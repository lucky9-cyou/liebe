//! Fixed-size convex quadratic programs for velocity control.
//!
//! [`solve`] uses a dual active set to project the origin onto the feasible region,
//! then a primal active set to minimize the cost. A rank-revealing factorization
//! distinguishes flat directions from directions of unbounded descent. All storage
//! is on the stack, with space proportional to `N²` independent of the number of rows.
//!
//! A working set with rows `A = L Q₁` leaves an orthonormal null space `Z = Q₂ᵀ`.
//! Primal steps solve `Zᵀ H Z p = −Zᵀ(H x + g)`, then stop at the first blocking
//! inequality. At the minimum on a face, a negative inequality multiplier means
//! that releasing its row opens a descent direction. The relative precision for
//! rank and sign decisions is `8 (N + 1) ε`, after row and diagonal scaling.

use core::fmt;

use liebe_core::linalg::compensated_dot;
use liebe_core::{Matrix, Scalar, Vector};

mod step;

/// A quadratic program without a finite solution, or a failed numerical solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QpError {
    /// A coefficient is non-finite or a bound is NaN.
    NonFinite,
    /// The bounds and linear constraints have empty intersection.
    Infeasible,
    /// The Hessian is asymmetric or has a negative pivot.
    NonConvex,
    /// A feasible ray decreases the cost without limit at the numerical rank.
    /// Nearly dependent rows or weak curvature can mask a finite minimum.
    Unbounded,
    /// The active set failed to settle within the pivot budget.
    IterationLimit,
    /// An intermediate overflowed or the result failed a feasibility check.
    NumericalFailure,
}

impl fmt::Display for QpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NonFinite => "non-finite quadratic program input",
            Self::Infeasible => "infeasible linear constraints",
            Self::NonConvex => "expected a symmetric positive semidefinite Hessian",
            Self::Unbounded => "unbounded quadratic objective",
            Self::IterationLimit => "active-set pivot limit reached",
            Self::NumericalFailure => "quadratic solve lost numerical accuracy",
        })
    }
}

impl core::error::Error for QpError {}

/// A minimizer of a convex quadratic program.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solution<S, const N: usize> {
    x: Vector<S, N>,
    active_count: usize,
    iterations: usize,
}

impl<S: Scalar, const N: usize> Solution<S, N> {
    /// The primal variables at the minimum.
    pub const fn x(&self) -> Vector<S, N> {
        self.x
    }

    /// Number of tight inequality rows and variables touching a bound.
    pub const fn active_count(&self) -> usize {
        self.active_count
    }

    /// Feasibility and minimization iterations, excluding the optional recession check.
    pub const fn iterations(&self) -> usize {
        self.iterations
    }
}

/// The halfspace `normalᵀ x ≤ offset`.
///
/// In the equality slice of [`solve`] or [`solve_from`], each row specifies
/// the boundary equation `normalᵀ x = offset`.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Halfspace<S, const N: usize> {
    normal: Vector<S, N>,
    offset: S,
}

impl<S: Scalar, const N: usize> Halfspace<S, N> {
    /// The row `aᵀ x ≤ b`. The solver checks both coefficients for finiteness.
    pub const fn new(normal: Vector<S, N>, offset: S) -> Self {
        Self { normal, offset }
    }

    /// The coefficient vector `a` as supplied, before scaling.
    pub const fn normal(&self) -> Vector<S, N> {
        self.normal
    }

    /// The right-hand side `b` as supplied, before scaling.
    pub const fn offset(&self) -> S {
        self.offset
    }

    /// Divide by `‖a‖∞` directly since its reciprocal can overflow on subnormal rows.
    /// A zero normal still constrains the sign of b.
    fn normalized(self) -> Result<Self, QpError> {
        let Self { normal, offset } = self;
        let scale = normal.max_abs();
        if !scale.is_finite() || !offset.is_finite() {
            return Err(QpError::NonFinite);
        }
        if scale == S::ZERO {
            let sign = if offset == S::ZERO { offset } else { S::ONE.copysign(offset) };
            return Ok(Self::new(normal, sign));
        }
        let rhs = offset / scale;
        if !rhs.is_finite() {
            return Err(QpError::NumericalFailure);
        }
        Ok(Self::new(normal.map(|x| x / scale), rhs))
    }

    /// `aᵀ x − b`, positive outside the halfspace.
    fn residual(&self, x: &Vector<S, N>) -> S {
        self.normal.dot(x) - self.offset
    }

    /// `τ (1 + |b| + |a|ᵀ |x|)`. Scale before summing near the largest finite bound.
    fn tolerance(&self, x: &Vector<S, N>) -> S {
        let tolerance = precision::<S, N>();
        tolerance * (S::ONE + self.offset.abs())
            + self.normal.map(S::abs).dot(&(x.map(S::abs) * tolerance))
    }

    fn on_boundary(&self, x: &Vector<S, N>) -> bool {
        let error = self.residual(x).abs();
        error.is_finite() && error <= self.tolerance(x)
    }

    /// `(b − aᵀ x) / (aᵀ d)` for a reliably positive slope.
    fn blocking_distance(&self, x: &Vector<S, N>, direction: &Vector<S, N>) -> Option<S> {
        let slope = self.normal.dot(direction);
        let error = precision::<S, N>() * self.normal.map(S::abs).dot(&direction.map(S::abs));
        (slope > error).then(|| (self.offset - self.normal.dot(x)) / slope)
    }
}

/// At most `N` orthonormal rows representing an arbitrary number of equalities.
#[must_use]
#[derive(Clone, Copy, Debug)]
pub struct Equalities<S, const N: usize> {
    rows: [Halfspace<S, N>; N],
    rank: usize,
}

impl<S: Scalar, const N: usize> Default for Equalities<S, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Scalar, const N: usize> Equalities<S, N> {
    /// An unconstrained affine space.
    pub const fn new() -> Self {
        Self { rows: [Halfspace::new(Vector::zeros(), S::ZERO); N], rank: 0 }
    }

    /// A row basis `(qᵢ, tᵢ)` defining the same set `qᵢᵀ x = tᵢ` as the original equations.
    pub fn as_slice(&self) -> &[Halfspace<S, N>] {
        &self.rows[..self.rank]
    }

    /// Intersects the current affine space with `aᵀ x = b`. Redundant rows cost no storage.
    ///
    /// # Errors
    ///
    /// Returns [`QpError::Infeasible`] for a contradiction, [`QpError::NonFinite`] for a
    /// non-finite input or [`QpError::NumericalFailure`] for arithmetic overflow. The basis
    /// stays unchanged on error.
    pub fn insert(&mut self, a: Vector<S, N>, b: S) -> Result<(), QpError> {
        self.extend(a, b, None)
    }

    /// Adds `aᵀ y = aᵀ x` through a known feasible point `x`.
    ///
    /// Computing the right-hand side after orthogonalization avoids subtracting
    /// nearly equal task values when two priority levels are almost dependent.
    ///
    /// # Errors
    ///
    /// Returns [`QpError::Infeasible`] if `x` violates the existing equations,
    /// [`QpError::NonFinite`] for non-finite input or [`QpError::NumericalFailure`]
    /// on arithmetic overflow.
    pub fn insert_through(&mut self, a: Vector<S, N>, x: &Vector<S, N>) -> Result<(), QpError> {
        if !x.is_finite() {
            return Err(QpError::NonFinite);
        }
        if !self.satisfied_by(x) {
            return Err(QpError::Infeasible);
        }
        self.extend(a, S::ZERO, Some(x))
    }

    fn satisfied_by(&self, x: &Vector<S, N>) -> bool {
        self.as_slice().iter().all(|row| row.on_boundary(x))
    }

    fn extend(
        &mut self,
        a: Vector<S, N>,
        b: S,
        through: Option<&Vector<S, N>>,
    ) -> Result<(), QpError> {
        let Halfspace { normal: mut row, offset: mut rhs } = Halfspace::new(a, b).normalized()?;
        let mut scale = S::ONE + rhs.abs();
        // Reorthogonalization keeps a nearly redundant task from contaminating
        // all subsequent priority levels.
        for _ in 0..2 {
            for &Halfspace { normal: q, offset: t } in self.as_slice() {
                let coefficient = row.dot(&q);
                row -= q * coefficient;
                if through.is_none() {
                    rhs -= t * coefficient;
                    scale += (t * coefficient).abs();
                }
            }
        }
        let norm = row.norm();
        let tolerance = precision::<S, N>();
        if !scale.is_finite() || !rhs.is_finite() {
            return Err(QpError::NumericalFailure);
        }
        if self.rank == N || norm <= tolerance {
            return if rhs.abs() <= tolerance * scale { Ok(()) } else { Err(QpError::Infeasible) };
        }
        let q = row * (S::ONE / norm);
        let t = match through {
            Some(x) => q.dot(x),
            None => rhs / norm,
        };
        if !t.is_finite() {
            return Err(QpError::NumericalFailure);
        }
        self.rows[self.rank] = Halfspace::new(q, t);
        self.rank += 1;
        Ok(())
    }
}

/// `min ½ xᵀ H x + gᵀ x` subject to `lower ≤ x ≤ upper`, inequalities and equalities.
///
/// Each [`Halfspace`] specifies `aᵀ x ≤ b` or the equation `aᵀ x = b`. Use `−∞` for an
/// absent lower bound and `+∞` for an absent upper bound. Designed for `N ≤ 40`.
/// Redundant rows and positive semidefinite Hessians are supported. The returned
/// variables obey box bounds exactly, with roundoff tolerated on linear rows.
///
/// Numerical rank is determined after scaling, at relative tolerance `8 (N + 1) ε`.
/// Curvature or independent constraint components below that scale can be lost.
/// A bounded problem may then return [`QpError::Unbounded`] or an inaccurate
/// minimizer along a poorly resolved direction.
///
/// ```
/// use liebe::{Matrix, Vector, assert_close};
/// use liebe::kinematics::differential::qp;
///
/// let solution = qp::solve(
///     &Matrix::identity(), &Vector([-1.0_f64, -1.0]),
///     &Vector::zeros(), &Vector([2.0, 2.0]),
///     &[qp::Halfspace::new(Vector([1.0, 1.0]), 1.0)], &[],
/// )?;
/// // Project onto x₁ + x₂ = 1 with one rotation and back substitution.
/// assert_close!((solution.x() - Vector([0.5, 0.5])).norm(), 0.0, 16.0 * f64::EPSILON);
/// assert_eq!(solution.active_count(), 1);
/// # Ok::<(), qp::QpError>(())
/// ```
///
/// # Errors
///
/// Returns [`QpError`] for invalid inputs, infeasibility, unbounded cost or a solver failure.
pub fn solve<S: Scalar, const N: usize>(
    h: &Matrix<S, N, N>,
    g: &Vector<S, N>,
    lower: &Vector<S, N>,
    upper: &Vector<S, N>,
    inequalities: &[Halfspace<S, N>],
    equalities: &[Halfspace<S, N>],
) -> Result<Solution<S, N>, QpError> {
    let constraints = Constraints { lower, upper, inequalities };
    constraints.solve(h, g, &Vector::zeros(), equalities, None)
}

/// [`solve`] starting from a known feasible point, skipping the projection phase.
///
/// In a task hierarchy the previous solution satisfies every new equality by
/// construction. Starting there avoids projecting back onto a sharp corner.
///
/// # Errors
///
/// Returns [`QpError::Infeasible`] if the starting point violates a constraint.
/// The remaining errors are the same as for [`solve`].
pub fn solve_from<S: Scalar, const N: usize>(
    h: &Matrix<S, N, N>,
    g: &Vector<S, N>,
    lower: &Vector<S, N>,
    upper: &Vector<S, N>,
    inequalities: &[Halfspace<S, N>],
    equalities: &[Halfspace<S, N>],
    feasible: &Vector<S, N>,
) -> Result<Solution<S, N>, QpError> {
    let constraints = Constraints { lower, upper, inequalities };
    constraints.solve(h, g, &Vector::zeros(), equalities, Some(*feasible))
}

// Dot products and Givens rotations contribute O(N ε) rounding error.
fn precision<S: Scalar, const N: usize>() -> S {
    S::lit(8.0 * (N + 1) as f64) * S::EPSILON
}

/// `|A| x` by row to avoid another `N × N` temporary for the error bound.
fn absolute_product<S: Scalar, const N: usize>(
    a: &Matrix<S, N, N>,
    x: &Vector<S, N>,
) -> Vector<S, N> {
    Vector::from_fn(|i| Vector(a[i]).map(S::abs).dot(x))
}

/// Symmetry and zero-row conditions before the full convexity check by LDLᵀ.
fn check_hessian<S: Scalar, const N: usize>(h: &Matrix<S, N, N>) -> Result<(), QpError> {
    let tolerance = precision::<S, N>();
    let scale = h.max_abs();
    if !scale.is_finite() {
        return Err(QpError::NonFinite);
    }
    // A zero diagonal requires an exactly zero row, even if the whole
    // objective is far below unit scale.
    let coupled_zero = (0..N).any(|i| h[i][i] == S::ZERO && h[i].iter().any(|&v| v != S::ZERO));
    if coupled_zero || (*h - h.transpose()).max_abs() > tolerance * scale {
        return Err(QpError::NonConvex);
    }
    Ok(())
}

/// Bland's order is lower₀, upper₀, lower₁, upper₁, …, then the linear rows.
/// Keeping the variable index first makes sorting agree with `Constraints::rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum RowId {
    Bound(usize, Side),
    Linear(usize),
    Locked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Side {
    Lower,
    Upper,
}

/// Thin LQ of the independent working rows. The trailing rows of Q span their
/// null space, so every primal step preserves all active equalities.
struct Active<S, const N: usize> {
    q: Matrix<S, N, N>,
    l: Matrix<S, N, N>,
    ids: [RowId; N],
    fixed: usize,
    rank: usize,
}

impl<S: Scalar, const N: usize> Active<S, N> {
    fn new() -> Self {
        Self {
            q: Matrix::identity(),
            l: Matrix::zeros(),
            ids: [RowId::Locked; N],
            fixed: 0,
            rank: 0,
        }
    }

    fn contains(&self, id: RowId) -> bool {
        self.ids[self.fixed..self.rank].contains(&id)
    }

    /// `Q v` in working-set and free coordinates.
    // Release the matrix temporary before the next face factorization.
    #[inline(never)]
    fn coordinates(&self, v: Vector<S, N>) -> Vector<S, N> {
        self.q * v
    }

    /// `Lᵀ z = Q_active a`, so `a = A_activeᵀ z + P_null a`.
    fn coefficients(&self, mut coordinates: Vector<S, N>) -> Vector<S, N> {
        for i in (0..self.rank).rev() {
            coordinates[i] /= self.l[i][i];
            let z = coordinates[i];
            for j in 0..i {
                coordinates[j] -= z * self.l[i][j];
            }
        }
        coordinates
    }

    /// `Lᵀ μ = −Q₁(H x + g)`. Propagate componentwise roundoff through the
    /// triangular solve so that unrelated task scales cannot hide a negative μ.
    fn release(
        &self,
        gradient: Vector<S, N>,
        scale: Vector<S, N>,
        correction_error: Vector<S, N>,
    ) -> Result<Option<usize>, QpError> {
        let multipliers = self.coefficients(self.coordinates(-gradient));
        let mut error = absolute_product(&self.q, &scale) * precision::<S, N>() + correction_error;
        for i in (self.fixed..self.rank).rev() {
            let coupled =
                (i + 1..self.rank).fold(S::ZERO, |sum, j| sum + self.l[j][i].abs() * error[j]);
            error[i] = (error[i] + coupled) / self.l[i][i].abs();
        }
        if !multipliers.is_finite() || !error.is_finite() {
            return Err(QpError::NumericalFailure);
        }
        // Bland's order resolves ties on degenerate faces deterministically.
        Ok((self.fixed..self.rank)
            .filter(|&i| multipliers[i] < -error[i])
            .min_by_key(|&i| self.ids[i]))
    }

    /// A nearly singular active vertex magnifies row roundoff by `‖z‖`.
    /// For `a = Aᵀ z` the smallest backward correction to the active right-hand
    /// sides is `δb = −(aᵀ x − b) z / ‖z‖²`. Accept it only at roundoff scale.
    fn refine(
        &self,
        x: &mut Vector<S, N>,
        residual: S,
        mut z: Vector<S, N>,
    ) -> Result<(), QpError> {
        z[self.rank..].fill(S::ZERO);
        let square = z.norm_squared();
        if square == S::ZERO {
            return Err(QpError::Infeasible);
        }
        let mut change = z * (-residual / square);
        let backward_error = change.max_abs();
        if !backward_error.is_finite()
            || backward_error > precision::<S, N>() * (S::ONE + x.max_abs())
        {
            return Err(QpError::Infeasible);
        }
        for i in 0..self.rank {
            let previous = (0..i).fold(S::ZERO, |sum, j| sum + self.l[i][j] * change[j]);
            change[i] = (change[i] - previous) / self.l[i][i];
            *x += Vector(self.q[i]) * change[i];
        }
        Ok(())
    }

    /// `min(α, μᵢ / zᵢ)` over decreasing multipliers `μᵢ − α zᵢ`.
    fn dual_step(
        &self,
        multipliers: &Vector<S, N>,
        z: &Vector<S, N>,
        mut length: S,
    ) -> (S, Option<usize>) {
        let mut blocker = None;
        for i in self.fixed..self.rank {
            if z[i] > precision::<S, N>() {
                let distance = multipliers[i] / z[i];
                if distance < length {
                    length = distance;
                    blocker = Some(i);
                }
            }
        }
        (length, blocker)
    }

    /// Increase the new multiplier until its row binds, releasing any
    /// blocking inequalities on the way. This also handles parallel rows.
    fn project_row(
        &mut self,
        x: &mut Vector<S, N>,
        (id, row): Row<S, N>,
        multipliers: &mut Vector<S, N>,
        iterations: &mut usize,
        limit: usize,
    ) -> Result<(), QpError> {
        let mut multiplier = S::ZERO;
        loop {
            if *iterations == limit {
                return Err(QpError::IterationLimit);
            }
            *iterations += 1;
            let r = self.coordinates(row.normal);
            let z = self.coefficients(r);
            let slope = self.free_slope(&row.normal, &r);
            let residual = row.residual(x);
            let distance = match slope {
                Some(s) => residual / s,
                None => S::INFINITY,
            };
            let (length, blocker) = self.dual_step(multipliers, &z, distance);
            if slope.is_none() && blocker.is_none() {
                return self.refine(x, residual, z);
            }
            if slope.is_some() {
                *x -= self.free(&r) * length;
            }
            multiplier += length;
            if !x.is_finite() || !multiplier.is_finite() {
                return Err(QpError::NumericalFailure);
            }
            for i in self.fixed..self.rank {
                let mu = multipliers[i] - z[i] * length;
                multipliers[i] = if mu < S::ZERO { S::ZERO } else { mu };
            }
            let Some(k) = blocker else {
                self.insert(id, r)?;
                multipliers[self.rank - 1] = multiplier;
                return Ok(());
            };
            multipliers.copy_within(k + 1..self.rank, k);
            self.remove(k);
        }
    }

    /// `‖Q_free a‖²` for coordinates `r = Q a`. Both active sets must agree
    /// on which normals can change the dimension of the face.
    fn free_slope(&self, a: &Vector<S, N>, r: &Vector<S, N>) -> Option<S> {
        let slope = r[self.rank..].iter().fold(S::ZERO, |sum, &v| sum + v.squared());
        let tolerance = precision::<S, N>();
        if slope > tolerance.squared() {
            return Some(slope);
        }
        // A large coefficient on a coordinate fixed by the face contributes
        // nothing to the slope. Keep small, well-resolved bounds on free axes.
        let moving = Vector::<S, N>::from_fn(|j| {
            if self.q[self.rank..].iter().any(|q| q[j] != S::ZERO) { a[j] } else { S::ZERO }
        });
        (slope > (tolerance * moving.max_abs()).squared()).then_some(slope)
    }

    /// A row is fixed across the face when its normal has no free component.
    fn fixes(&self, normal: Vector<S, N>) -> bool {
        self.free_slope(&normal, &self.coordinates(normal)).is_none()
    }

    /// `Q_freeᵀ u_free`.
    fn free(&self, u: &Vector<S, N>) -> Vector<S, N> {
        (self.rank..N).fold(Vector::zeros(), |x, i| x + Vector(self.q[i]) * u[i])
    }

    fn rotate(&mut self, i: usize, j: usize, c: S, s: S) {
        let (u, v) = (Vector(self.q[i]), Vector(self.q[j]));
        self.q[i] = (u * c + v * s).0;
        self.q[j] = (v * c - u * s).0;
    }

    /// Extends the factorization by a row with coordinates `r = Q a`.
    fn insert(&mut self, id: RowId, mut r: Vector<S, N>) -> Result<(), QpError> {
        let k = self.rank;
        if k == N {
            return Err(QpError::NumericalFailure);
        }
        for j in k + 1..N {
            if r[j] != S::ZERO {
                let (c, s) = givens(r[k], r[j]);
                self.rotate(k, j, c, s);
                r[k] = r[k] * c + r[j] * s;
                r[j] = S::ZERO;
            }
        }
        if r[k] == S::ZERO || !r[k].is_finite() {
            return Err(QpError::NumericalFailure);
        }
        self.l[k] = r.0;
        self.ids[k] = id;
        self.rank += 1;
        self.clear_fixed();
        Ok(())
    }

    fn clear_fixed(&mut self) {
        // A coordinate fixed by a linear combination of active rows has a
        // numerically zero projection. Leaving rotation noise here can turn
        // a constant linear cost into a spurious unbounded descent ray.
        for j in 0..N {
            if (self.rank..N).all(|i| self.q[i][j].abs() <= precision::<S, N>()) {
                for row in &mut self.q[self.rank..] {
                    row[j] = S::ZERO;
                }
            }
        }
    }

    /// Deleting a row leaves a single superdiagonal to eliminate.
    fn remove(&mut self, k: usize) {
        self.ids.copy_within(k + 1..self.rank, k);
        self.l.copy_within(k + 1..self.rank, k);
        self.rank -= 1;
        for i in k..self.rank {
            let (c, s) = givens(self.l[i][i], self.l[i][i + 1]);
            self.rotate(i, i + 1, c, s);
            for row in &mut self.l[i..self.rank] {
                let (u, v) = (row[i], row[i + 1]);
                row[i] = u * c + v * s;
                row[i + 1] = v * c - u * s;
            }
            self.l[i][i + 1] = S::ZERO;
        }
        self.clear_fixed();
    }
}

/// `[[c, s], [−s, c]] [u; v] = [hypot(u, v); 0]` for a nonzero pair.
fn givens<S: Scalar>(u: S, v: S) -> (S, S) {
    let scale = u.abs() + v.abs();
    let (u, v) = (u / scale, v / scale);
    let norm = (u.squared() + v.squared()).sqrt();
    (u / norm, v / norm)
}

struct Step<S, const N: usize> {
    direction: Vector<S, N>,
    ray: bool,
    correction_error: Vector<S, N>,
}

#[derive(Clone, Copy)]
enum Projection {
    Point,
    Direction,
}

/// `−D P_null g` with `D = det(B Bᵀ)` for the independent face normals B.
/// The common factor avoids introducing fractions for small integer rows.
/// Adding a normal updates the Gram determinant by its Schur complement.
fn projected_descent<const N: usize>(
    g: Vector<f64, N>,
    normals: impl Iterator<Item = Vector<f64, N>>,
) -> Vector<f64, N> {
    let mut p = Matrix::<f64, N, N>::identity();
    let mut determinant = 1.0;
    for a in normals {
        let z = p * a;
        let next = a.dot(&z);
        if next != 0.0 {
            p = (p * next - z.outer(&z)).map(|x| x / determinant);
            determinant = next;
        }
    }
    -(p * g)
}

type Row<S, const N: usize> = (RowId, Halfspace<S, N>);

pub(super) struct Constraints<'a, S, const N: usize> {
    pub(super) lower: &'a Vector<S, N>,
    pub(super) upper: &'a Vector<S, N>,
    pub(super) inequalities: &'a [Halfspace<S, N>],
}

impl<S: Scalar, const N: usize> Constraints<'_, S, N> {
    /// Generate implicit box rows and normalized linear rows in Bland's order.
    fn rows(&self) -> impl Iterator<Item = Result<Row<S, N>, QpError>> {
        let bounds = (0..N)
            .filter(|&i| self.lower[i] != self.upper[i])
            .flat_map(|i| [(i, Side::Lower), (i, Side::Upper)])
            .filter_map(|(i, side)| {
                let row = match side {
                    Side::Lower => Halfspace::new(-Vector::unit(i), -self.lower[i]),
                    Side::Upper => Halfspace::new(Vector::unit(i), self.upper[i]),
                };
                row.offset.is_finite().then_some(Ok((RowId::Bound(i, side), row)))
            });
        let linear = self
            .inequalities
            .iter()
            .enumerate()
            .map(|(i, row)| Ok((RowId::Linear(i), row.normalized()?)));
        bounds.chain(linear)
    }

    /// A singleton bound is an equality, so its multiplier can have either sign.
    fn equations_into(
        &self,
        fixed: &mut Equalities<S, N>,
        equalities: &[Halfspace<S, N>],
        feasible: Option<&Vector<S, N>>,
        priority: &[Halfspace<S, N>],
    ) -> Result<usize, QpError> {
        if feasible.is_some_and(|x| !x.is_finite()) {
            return Err(QpError::NonFinite);
        }
        // Reuse the same basis storage during exchanges.
        fixed.rank = 0;
        let mut fixed_bounds = 0;
        for i in 0..N {
            let (lo, hi) = (self.lower[i], self.upper[i]);
            if lo.is_nan() || hi.is_nan() {
                return Err(QpError::NonFinite);
            }
            if lo > hi || (lo == hi && !lo.is_finite()) {
                return Err(QpError::Infeasible);
            }
            if lo == hi {
                fixed.insert(Vector::unit(i), lo)?;
                fixed_bounds += 1;
            }
        }

        for row in priority.iter().chain(equalities) {
            if let Some(x) = feasible {
                let row = row.normalized()?;
                if !row.on_boundary(x) {
                    return Err(QpError::Infeasible);
                }
                fixed.insert_through(row.normal, x)?;
            } else {
                // A nearly dependent equation can look inconsistent until a
                // better basis is chosen. The original equations are all
                // rechecked in initial_face, in their own units.
                match fixed.insert(row.normal, row.offset) {
                    Ok(()) | Err(QpError::Infeasible) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(fixed_bounds)
    }

    /// Snap only coordinates fixed by the equations. Free coordinates still
    /// need the minimum-norm projection onto the feasible region.
    fn snap_fixed(&self, x: &mut Vector<S, N>, active: &Active<S, N>) {
        for i in 0..N {
            let bound = if x[i] < self.lower[i] {
                self.lower[i]
            } else if x[i] > self.upper[i] {
                self.upper[i]
            } else {
                continue;
            };
            let a = Vector::unit(i);
            if (x[i] - bound).abs() <= Halfspace::new(a, bound).tolerance(x) && active.fixes(a) {
                x[i] = bound;
            }
        }
    }

    /// Largest violation among the equations and the inequalities they fix.
    fn fixed_pivot(
        &self,
        x: &Vector<S, N>,
        active: &Active<S, N>,
        equalities: &[Halfspace<S, N>],
    ) -> Result<Option<Halfspace<S, N>>, QpError> {
        let equations = equalities.iter().map(|row| Ok((RowId::Locked, row.normalized()?)));
        let mut pivot = None;
        let mut largest = S::ZERO;
        for row in equations.chain(self.rows()) {
            let (id, row) = row?;
            let mut violation = row.residual(x);
            if id == RowId::Locked {
                if !violation.is_finite() {
                    return Err(QpError::NumericalFailure);
                }
                violation = violation.abs();
            }
            let tolerance = match id {
                RowId::Bound(..) => S::ZERO,
                RowId::Linear(_) | RowId::Locked => row.tolerance(x),
            };
            if violation > tolerance
                && violation > largest
                && (id == RowId::Locked || active.fixes(row.normal))
            {
                pivot = Some(row);
                largest = violation;
            }
        }
        Ok(pivot)
    }

    /// Exchange tightly constrained rows into a poorly conditioned basis.
    /// A row determined by the equations has no freedom to correct its
    /// residual later. Rebuilding with that row first removes the amplified
    /// roundoff without changing the face or enlarging the feasibility budget.
    // Keep the basis exchange workspace off the stack during minimization.
    #[inline(never)]
    fn initial_face(
        &self,
        active: &mut Active<S, N>,
        fixed: &mut Equalities<S, N>,
        equalities: &[Halfspace<S, N>],
    ) -> Result<Vector<S, N>, QpError> {
        let mut priority = Equalities::new();
        loop {
            let mut x = Vector::zeros();
            for &Halfspace { normal: a, offset: b } in fixed.as_slice() {
                active.insert(RowId::Locked, active.coordinates(a))?;
                x += a * b;
            }
            active.fixed = active.rank;
            if equalities.is_empty() {
                return Ok(x);
            }
            if !x.is_finite() {
                return Err(QpError::NumericalFailure);
            }
            let estimate = x;
            self.snap_fixed(&mut x, active);
            let Some(row) = self.fixed_pivot(&x, active, equalities)? else {
                // Only the original rows can certify a snapped point. Store it
                // in the compressed basis after that check succeeds.
                if estimate != x {
                    for row in &mut fixed.rows[..fixed.rank] {
                        row.offset = row.normal.dot(&x);
                    }
                }
                return Ok(x);
            };
            // Each exchange must add an independent row, limiting retries to N.
            let rank = priority.rank;
            priority.insert(row.normal, row.offset)?;
            if priority.rank == rank {
                return Err(QpError::Infeasible);
            }
            let original_rank = fixed.rank;
            self.equations_into(fixed, equalities, None, priority.as_slice())?;
            if fixed.rank != original_rank {
                return Err(QpError::NumericalFailure);
            }
            *active = Active::new();
        }
    }

    /// A zero column of H makes the cost linear in that coordinate.
    /// Use the exact signs of the original rows before rotations can obscure
    /// an axis along which every constraint stays fixed or becomes looser.
    fn has_axis_ray(
        &self,
        h: &Matrix<S, N, N>,
        g: &Vector<S, N>,
        equalities: &[Halfspace<S, N>],
    ) -> bool {
        (0..N).any(|i| {
            if h[i][i] != S::ZERO || g[i] == S::ZERO {
                return false;
            }
            let increasing = g[i] < S::ZERO;
            let bound = if increasing { self.upper[i] } else { self.lower[i] };
            !bound.is_finite()
                && h.iter().all(|row| row[i] == S::ZERO)
                && equalities.iter().all(|row| row.normal[i] == S::ZERO)
                && self.inequalities.iter().all(|row| {
                    if increasing { row.normal[i] <= S::ZERO } else { row.normal[i] >= S::ZERO }
                })
        })
    }

    /// Project `−g` onto the recession cone intersected with `ker H`.
    /// Its nonzero projection d satisfies `gᵀd = −‖d‖²`. Rotations can leave
    /// roundoff in a stationary component, so use them only to select a face.
    fn has_oblique_ray(
        &self,
        h: &Matrix<S, N, N>,
        g: &Vector<S, N>,
        equalities: &[Halfspace<S, N>],
        limit: usize,
    ) -> bool {
        let bounded = |i: usize| self.lower[i].is_finite() && self.upper[i].is_finite();
        if (0..N).all(bounded) {
            return false;
        }
        let axes = (0..N).filter(|&i| bounded(i)).map(Vector::unit);
        let equations = axes
            .chain(h.iter().copied().map(Vector))
            .chain(equalities.iter().map(Halfspace::normal));
        let mut active = Active::new();
        for a in equations.clone() {
            let Ok(Halfspace { normal: a, .. }) = Halfspace::new(a, S::ZERO).normalized() else {
                return false;
            };
            let r = active.coordinates(a);
            if active.free_slope(&a, &r).is_some() && active.insert(RowId::Locked, r).is_err() {
                return false;
            }
        }
        active.fixed = active.rank;
        let scale = g.max_abs();
        let mut d = active.free(&active.coordinates(g.map(|v| -v / scale)));
        if self.project(&mut active, &mut d, &mut 0, limit, Projection::Direction).is_err() {
            return false;
        }

        // Recover the original normals. Try row scaling only if the raw
        // determinant update loses accuracy or runs out of exponent range.
        let face = active.ids[active.fixed..active.rank].iter().filter_map(|&id| match id {
            RowId::Bound(i, _) => Some(Vector::unit(i)),
            RowId::Linear(i) => Some(self.inequalities[i].normal),
            RowId::Locked => None,
        });
        let normals = equations.chain(face).map(|a| Vector(a.0.map(S::to_f64)));
        let cost = Vector(g.0.map(S::to_f64));
        let scaled = |a: Vector<f64, N>| {
            let scale = a.max_abs();
            if scale == 0.0 { a } else { a.map(|v| v / scale) }
        };
        let certifies = |ray| self.certifies_ray(h, g, equalities, ray);
        certifies(projected_descent(cost, normals.clone()))
            || certifies(projected_descent(scaled(cost), normals.map(scaled)))
    }

    /// `H d = 0`, `gᵀd < 0` and no tightening constraint in the original units.
    /// A genuine positive slope, however small, still limits the step.
    fn certifies_ray(
        &self,
        h: &Matrix<S, N, N>,
        g: &Vector<S, N>,
        equalities: &[Halfspace<S, N>],
        ray: Vector<f64, N>,
    ) -> bool {
        let slope = |a: Vector<S, N>| {
            let a = Vector(a.0.map(S::to_f64));
            // Compensation cannot recover a product lost to underflow.
            if (0..N).any(|i| a[i] != 0.0 && ray[i] != 0.0 && !(a[i] * ray[i]).is_normal()) {
                return None;
            }
            let value = compensated_dot(a, ray);
            value.is_finite().then_some(value)
        };
        ray.is_finite()
            && slope(*g).is_some_and(|v| v < 0.0)
            && h.iter().all(|&row| slope(Vector(row)) == Some(0.0))
            && equalities.iter().all(|row| slope(row.normal) == Some(0.0))
            && (0..N).all(|i| {
                (!self.lower[i].is_finite() || ray[i] >= 0.0)
                    && (!self.upper[i].is_finite() || ray[i] <= 0.0)
            })
            && self.inequalities.iter().all(|row| slope(row.normal).is_some_and(|v| v <= 0.0))
    }

    /// A supplied linear term has no assembly error. For least squares,
    /// account for cancellation in Jᵀr when deciding whether a ray exists.
    pub(super) fn solve(
        &self,
        h: &Matrix<S, N, N>,
        g: &Vector<S, N>,
        g_error: &Vector<S, N>,
        equalities: &[Halfspace<S, N>],
        feasible: Option<Vector<S, N>>,
    ) -> Result<Solution<S, N>, QpError> {
        if !g.is_finite() || !g_error.is_finite() {
            return Err(QpError::NonFinite);
        }
        check_hessian(h)?;
        let mut fixed = Equalities::new();
        let fixed_bounds = self.equations_into(&mut fixed, equalities, feasible.as_ref(), &[])?;
        let mut active = Active::new();
        // Check convexity on the whole space, including directions that may
        // later disappear under an equality or an active bound.
        let unconstrained = active.step(h, g, &g.map(S::abs), g_error, false)?;
        let may_escape = unconstrained.ray;
        let mut first = Some(unconstrained);
        // Warm starts have already passed a check against the original rows.
        let cold_rows = if feasible.is_none() { equalities } else { &[] };
        let mut x = self.initial_face(&mut active, &mut fixed, cold_rows)?;

        let limit = 16 * (N + 1) * (N + 1 + self.inequalities.len());
        let mut iterations = 0;
        if let Some(start) = feasible {
            self.check(&start, &fixed).map_err(|error| match error {
                QpError::NumericalFailure => QpError::Infeasible,
                other => other,
            })?;
            x = start;
            first = None;
        } else {
            self.project(&mut active, &mut x, &mut iterations, limit, Projection::Point)?;
            if active.rank != 0 {
                first = None;
            }
        }

        // A recession direction certifies unboundedness only from a feasible point.
        if self.has_axis_ray(h, g, equalities)
            || (may_escape && self.has_oblique_ray(h, g, equalities, limit))
        {
            return Err(QpError::Unbounded);
        }
        self.minimize(h, g, g_error, &mut active, &mut x, first, &mut iterations, limit)?;
        let (x, tight) = self.finish(x, &active, &fixed, equalities)?;
        Ok(Solution { x, active_count: fixed_bounds + tight, iterations })
    }

    /// Minimize on successive faces until every inequality multiplier is nonnegative.
    fn minimize(
        &self,
        h: &Matrix<S, N, N>,
        g: &Vector<S, N>,
        g_error: &Vector<S, N>,
        active: &mut Active<S, N>,
        x: &mut Vector<S, N>,
        mut first: Option<Step<S, N>>,
        iterations: &mut usize,
        limit: usize,
    ) -> Result<(), QpError> {
        let gradient =
            |x: Vector<S, N>| (*h * x + *g, absolute_product(h, &x.map(S::abs)) + g.map(S::abs));
        let mut released = None;
        let mut reblocked = false;
        while *iterations < limit {
            *iterations += 1;
            let step = if let Some(step) = first.take() {
                step
            } else {
                let (grad, scale) = gradient(*x);
                active.step(h, &grad, &scale, g_error, reblocked)?
            };
            if let Some(id) = self.advance(x, active, &step)? {
                reblocked = released.take() == Some(id);
                continue;
            }
            let (grad, scale) = gradient(*x);
            let Some(k) = active.release(grad, scale, step.correction_error)? else {
                return Ok(());
            };
            reblocked = false;
            released = Some(active.ids[k]);
            active.remove(k);
        }
        Err(QpError::IterationLimit)
    }

    /// `x ← x + α d` with the largest feasible step. Returns the blocking
    /// row, or `None` at the minimum of this face.
    fn advance(
        &self,
        x: &mut Vector<S, N>,
        active: &mut Active<S, N>,
        step: &Step<S, N>,
    ) -> Result<Option<RowId>, QpError> {
        let direction = step.direction;
        let mut length = if step.ray { S::INFINITY } else { S::ONE };
        let mut blocker = None;
        let mut positive_slope = false;
        for row in self.rows() {
            let (id, row) = row?;
            if active.contains(id) {
                continue;
            }
            let Some(distance) = row.blocking_distance(x, &direction) else { continue };
            positive_slope = true;
            if distance < length {
                // A dependent normal has zero slope in exact arithmetic.
                // Givens roundoff can give it a positive slope at a vertex.
                let r = active.coordinates(row.normal);
                if active.free_slope(&row.normal, &r).is_some() {
                    length = if distance < S::ZERO { S::ZERO } else { distance };
                    blocker = Some((id, r));
                }
            }
        }
        if let Some((id, r)) = blocker {
            *x += direction * length;
            active.insert(id, r)?;
            return Ok(Some(id));
        }
        if step.ray {
            // A positive slope unresolved at working precision cannot certify a ray.
            return Err(if positive_slope {
                QpError::NumericalFailure
            } else {
                QpError::Unbounded
            });
        }
        *x += direction;
        Ok(None)
    }

    /// The first inactive inequality with `aᵀ x − b` beyond its roundoff budget.
    fn first_violated(
        &self,
        x: &Vector<S, N>,
        active: &Active<S, N>,
        projection: Projection,
    ) -> Result<Option<Row<S, N>>, QpError> {
        for row in self.rows() {
            let (id, mut row) = row?;
            if matches!(projection, Projection::Direction) {
                row.offset = S::ZERO;
            }
            if !active.contains(id) && row.residual(x) > row.tolerance(x) {
                return Ok(Some((id, row)));
            }
        }
        Ok(None)
    }

    /// Project onto the feasible set or its cone of recession directions.
    fn project(
        &self,
        active: &mut Active<S, N>,
        x: &mut Vector<S, N>,
        iterations: &mut usize,
        limit: usize,
        projection: Projection,
    ) -> Result<(), QpError> {
        let mut multipliers = Vector::zeros();
        while let Some(row) = self.first_violated(x, active, projection)? {
            active.project_row(x, row, &mut multipliers, iterations, limit)?;
        }
        Ok(())
    }

    /// Even one ulp matters to a velocity limiter. Snap only after checking
    /// feasibility, then recheck all coupled constraints if anything moved.
    fn finish(
        &self,
        mut x: Vector<S, N>,
        active: &Active<S, N>,
        fixed: &Equalities<S, N>,
        equalities: &[Halfspace<S, N>],
    ) -> Result<(Vector<S, N>, usize), QpError> {
        let mut tight = self.check(&x, fixed)?;
        let exact = Vector::from_fn(|i| {
            if x[i] < self.lower[i] || active.contains(RowId::Bound(i, Side::Lower)) {
                self.lower[i]
            } else if x[i] > self.upper[i] || active.contains(RowId::Bound(i, Side::Upper)) {
                self.upper[i]
            } else {
                x[i]
            }
        });
        if exact != x {
            x = exact;
            tight = self.check(&x, fixed)?;
        }
        // A replacement basis is valid only if the final point satisfies
        // the original equations with their own roundoff budgets.
        for row in equalities {
            if !row.normalized()?.on_boundary(&x) {
                return Err(QpError::NumericalFailure);
            }
        }
        Ok((x, tight))
    }

    fn check(&self, x: &Vector<S, N>, fixed: &Equalities<S, N>) -> Result<usize, QpError> {
        if !x.is_finite() || !fixed.satisfied_by(x) {
            return Err(QpError::NumericalFailure);
        }
        let mut count = 0;
        let mut previous_bound = None;
        for row in self.rows() {
            let (id, row) = row?;
            let residual = row.residual(x);
            let tolerance = row.tolerance(x);
            if !residual.is_finite() || residual > tolerance {
                return Err(QpError::NumericalFailure);
            }
            if residual.abs() <= tolerance {
                // Two distinct bounds can be within one rounding budget.
                // The report counts their variable just once.
                if let RowId::Bound(i, _) = id {
                    if previous_bound == Some(i) {
                        continue;
                    }
                    previous_bound = Some(i);
                }
                count += 1;
            }
        }
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use RowId::{Bound, Linear};
    use Side::{Lower, Upper};

    use super::*;

    #[test]
    fn implicit_and_linear_rows_follow_blands_order() {
        let constraints = Constraints {
            lower: &Vector([-1.0; 2]),
            upper: &Vector([1.0; 2]),
            inequalities: &[Halfspace::new(Vector([1.0, -1.0]), 0.0)],
        };
        let order = [Bound(0, Lower), Bound(0, Upper), Bound(1, Lower), Bound(1, Upper), Linear(0)];
        assert!(order.is_sorted());
        assert!(constraints.rows().map(|row| row.unwrap().0).eq(order));
    }

    #[test]
    fn release_prefers_the_earliest_row_even_if_it_joined_last() {
        let mut active = Active::new();
        active.insert(Bound(1, Lower), -Vector::unit(1)).unwrap();
        active.insert(Bound(0, Upper), active.coordinates(Vector::unit(0))).unwrap();
        let gradient = Vector([1.0_f64, -2.0]);
        let index = active.release(gradient, gradient.map(f64::abs), Vector::zeros()).unwrap();
        assert_eq!(index, Some(1));
    }
}
