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

use liebe_core::linalg::{LdltError, PivotedLdlt, compensated_dot};
use liebe_core::{Matrix, Scalar, Vector};

/// A quadratic program without a finite solution, or a failed numerical solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QpError {
    /// A coefficient is non-finite or a bound is NaN.
    NonFinite,
    /// The bounds and linear constraints have empty intersection.
    Infeasible,
    /// The Hessian is asymmetric or has a negative pivot.
    NonConvex,
    /// A feasible ray makes the cost decrease without limit.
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

/// At most `N` orthonormal rows representing an arbitrary number of equalities.
#[must_use]
#[derive(Clone, Copy, Debug)]
pub struct Equalities<S, const N: usize> {
    rows: [(Vector<S, N>, S); N],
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
        Self { rows: [(Vector::zeros(), S::ZERO); N], rank: 0 }
    }

    /// A row basis `(qᵢ, tᵢ)` defining the same set `qᵢᵀ x = tᵢ` as the original equations.
    pub fn as_slice(&self) -> &[(Vector<S, N>, S)] {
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
        self.as_slice().iter().all(|&(a, b)| {
            let error = (a.dot(x) - b).abs();
            error.is_finite() && error <= row_tolerance(&a, b, x)
        })
    }

    fn extend(
        &mut self,
        a: Vector<S, N>,
        b: S,
        through: Option<&Vector<S, N>>,
    ) -> Result<(), QpError> {
        let (mut row, mut rhs) = normalize(a, b)?;
        let mut scale = S::ONE + rhs.abs();
        // Reorthogonalization keeps a nearly redundant task from contaminating
        // all subsequent priority levels.
        for _ in 0..2 {
            for &(q, t) in self.as_slice() {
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
        self.rows[self.rank] = (q, t);
        self.rank += 1;
        Ok(())
    }
}

/// `min ½ xᵀ H x + gᵀ x` subject to `lower ≤ x ≤ upper`, inequalities and equalities.
///
/// Each row is a pair `(a, b)` encoding `aᵀ x ≤ b` or `aᵀ x = b`. Use `−∞` for an
/// absent lower bound and `+∞` for an absent upper bound. Designed for `N ≤ 40`.
/// Redundant rows and positive semidefinite Hessians are supported. The returned
/// variables obey box bounds exactly, with roundoff tolerated on linear rows.
///
/// ```
/// use liebe::{Matrix, Vector};
/// use liebe::kinematics::differential::qp;
///
/// let solution = qp::solve(
///     &Matrix::identity(), &Vector([-1.0_f64, -1.0]),
///     &Vector::zeros(), &Vector([2.0, 2.0]),
///     &[(Vector([1.0, 1.0]), 1.0)], &[],
/// )?;
/// assert!((solution.x() - Vector([0.5, 0.5])).norm() < 1e-14);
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
    inequalities: &[(Vector<S, N>, S)],
    equalities: &[(Vector<S, N>, S)],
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
    inequalities: &[(Vector<S, N>, S)],
    equalities: &[(Vector<S, N>, S)],
    feasible: &Vector<S, N>,
) -> Result<Solution<S, N>, QpError> {
    let constraints = Constraints { lower, upper, inequalities };
    constraints.solve(h, g, &Vector::zeros(), equalities, Some(*feasible))
}

// Dot products and Givens rotations contribute O(N ε) rounding error.
fn precision<S: Scalar, const N: usize>() -> S {
    S::lit(8.0 * (N + 1) as f64) * S::EPSILON
}

// Scaling by the largest entry also handles subnormal rows, whose reciprocal
// may itself overflow. A zero row still constrains the sign of b.
fn normalize<S: Scalar, const N: usize>(
    a: Vector<S, N>,
    b: S,
) -> Result<(Vector<S, N>, S), QpError> {
    let scale = a.max_abs();
    if !scale.is_finite() || !b.is_finite() {
        return Err(QpError::NonFinite);
    }
    if scale == S::ZERO {
        return Ok((a, if b == S::ZERO { b } else { S::ONE.copysign(b) }));
    }
    let rhs = b / scale;
    if !rhs.is_finite() {
        return Err(QpError::NumericalFailure);
    }
    Ok((a.map(|x| x / scale), rhs))
}

/// Thin LQ of the independent working rows. The trailing rows of Q span their
/// null space, so every primal step preserves all active equalities.
struct Active<S, const N: usize> {
    q: Matrix<S, N, N>,
    l: Matrix<S, N, N>,
    ids: [usize; N],
    fixed: usize,
    rank: usize,
}

impl<S: Scalar, const N: usize> Active<S, N> {
    fn new() -> Self {
        Self { q: Matrix::identity(), l: Matrix::zeros(), ids: [0; N], fixed: 0, rank: 0 }
    }

    fn contains(&self, id: usize) -> bool {
        self.ids[self.fixed..self.rank].contains(&id)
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
        let multipliers = self.coefficients(self.q * -gradient);
        let mut error = (self.q.map(S::abs) * scale) * precision::<S, N>() + correction_error;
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
    fn insert(&mut self, id: usize, mut r: Vector<S, N>) -> Result<(), QpError> {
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

impl<S: Scalar, const N: usize> Active<S, N> {
    /// Uncertainty in `Q₁ H d` caused by roundoff in the reduced gradient.
    /// With scaled free rows Z and `Z H Zᵀ = L D Lᵀ`, the forward-solved
    /// gradient error e contributes at most `|Q₁ H Zᵀ L⁻ᵀ| D⁻¹ e`.
    fn correction_error(
        &self,
        h: &Matrix<S, N, N>,
        factor: &PivotedLdlt<S, N>,
        scale: &Vector<S, N>,
        error: &Vector<S, N>,
    ) -> Vector<S, N> {
        let mut bound = Vector::zeros();
        let uncertainty = factor.solve_diagonal(*error);
        for k in self.fixed..self.rank {
            let hq = *h * Vector(self.q[k]);
            let coupling = self.forward_substitute(factor, scale, |z| z.dot(&hq));
            for i in self.rank..self.rank + factor.rank() {
                bound[k] += coupling[i].abs() * uncertainty[i];
            }
        }
        bound
    }

    /// `L⁻¹ Z v` on the positive pivots of the scaled free block.
    fn forward_substitute(
        &self,
        factor: &PivotedLdlt<S, N>,
        scale: &Vector<S, N>,
        projection: impl Fn(Vector<S, N>) -> S,
    ) -> Vector<S, N> {
        let mut projected = Vector::zeros();
        for i in self.rank..self.rank + factor.rank() {
            projected[i] = projection(Vector(self.q[i])) / scale[i];
        }
        factor.solve_lower(projected)
    }

    /// `Zᵀ L⁻ᵀ u` maps the scaled free coordinates to x.
    fn back_substitute(
        &self,
        factor: &PivotedLdlt<S, N>,
        scale: &Vector<S, N>,
        coordinates: Vector<S, N>,
    ) -> Vector<S, N> {
        let mut coordinates = factor.solve_upper(coordinates);
        for i in self.rank..N {
            coordinates[i] /= scale[i];
        }
        self.free(&coordinates)
    }

    /// A small positive pivot can amplify roundoff enough to rotate a computed
    /// null vector into the range of H. Refine against the original H, keeping
    /// the chosen free kernel coordinate fixed throughout.
    fn kernel_vector(
        &self,
        h: &Matrix<S, N, N>,
        factor: &PivotedLdlt<S, N>,
        scale: &Vector<S, N>,
        index: usize,
    ) -> Result<Vector<S, N>, QpError> {
        let mut z = self.back_substitute(factor, scale, Vector::unit(index));
        if !z.is_finite() {
            return Err(QpError::NumericalFailure);
        }
        // Reuse the positive pivots to remove the projected residual H z.
        // Cap refinement even if the residual stagnates near numerical rank.
        for _ in 0..16 {
            let hz = Vector::from_fn(|i| compensated_dot(Vector(h[i]), z));
            let correction = self.forward_substitute(factor, scale, |row| -row.dot(&hz));
            let update = self.back_substitute(factor, scale, factor.solve_diagonal(correction));
            z += update;
            if !z.is_finite() {
                return Err(QpError::NumericalFailure);
            }
            if update.max_abs() <= S::EPSILON * z.max_abs() {
                break;
            }
        }
        Ok(z)
    }

    /// Minimizes the quadratic along the active face. Pivoted LDLᵀ exposes a
    /// linear objective on the kernel of H when no finite Newton step exists.
    fn step(
        &mut self,
        h: &Matrix<S, N, N>,
        gradient: &Vector<S, N>,
        gradient_scale: &Vector<S, N>,
        g_error: &Vector<S, N>,
        reblocked: bool,
    ) -> Result<Step<S, N>, QpError> {
        if self.rank == 0 {
            self.q = Matrix::identity();
        }
        let mut reduced = Matrix::<S, N, N>::zeros();
        let mut rhs = Vector::<S, N>::zeros();
        let mut error = Vector::<S, N>::zeros();
        let mut scale = Vector::<S, N>::zeros();
        let tolerance = precision::<S, N>();
        for i in self.rank..N {
            let z = Vector(self.q[i]);
            let hz = *h * z;
            // Equilibrate independent coordinates and account for cancellation
            // when the projection nearly annihilates a row.
            let magnitude = if self.rank == 0 {
                h[i][i].abs()
            } else {
                z.map(S::abs).dot(&(h.map(S::abs) * z.map(S::abs)))
            };
            scale[i] = if magnitude > S::ZERO { magnitude.sqrt() } else { S::ONE };
            rhs[i] = -z.dot(gradient) / scale[i];
            error[i] = tolerance * z.map(S::abs).dot(gradient_scale) / scale[i];
            for j in self.rank..=i {
                reduced[i][j] = Vector(self.q[j]).dot(&hz) / scale[i] / scale[j];
            }
        }
        if !rhs.is_finite() {
            return Err(QpError::NumericalFailure);
        }

        let factor =
            PivotedLdlt::try_trailing(reduced, self.rank, tolerance).map_err(|e| match e {
                LdltError::Indefinite => QpError::NonConvex,
                LdltError::NonFinite | LdltError::InvalidArgument => QpError::NumericalFailure,
            })?;
        let rank = self.rank + factor.rank();
        factor.permute(&mut self.q);
        factor.permute(&mut scale);
        factor.permute(&mut rhs);
        factor.permute(&mut error);
        factor.solve_lower_with_error(&mut rhs, &mut error);

        if !rhs.is_finite() || !error.is_finite() {
            return Err(QpError::NumericalFailure);
        }
        let mut ray = false;
        for index in rank..N {
            if rhs[index].abs() <= error[index] {
                continue;
            }
            if rank == self.rank {
                // The entire face is flat, so no positive pivot needs correction.
                let assembly = Vector(self.q[index]).map(S::abs).dot(g_error) / scale[index];
                if !assembly.is_finite() {
                    return Err(QpError::NumericalFailure);
                }
                if rhs[index].abs() - error[index] <= assembly {
                    continue;
                }
                ray = true;
                break;
            }
            let z = self.kernel_vector(h, &factor, &scale, index)?;
            let slope = gradient.dot(&z);
            let bound = error[index]
                + tolerance * gradient_scale.dot(&z.map(S::abs))
                + g_error.dot(&z.map(S::abs));
            if !slope.is_finite() || !bound.is_finite() {
                return Err(QpError::NumericalFailure);
            }
            if slope.abs() > bound {
                ray = true;
                break;
            }
        }
        if ray {
            // Move along the full reduced descent, so a blocker of one basis
            // vector does not obscure descent in the other flat directions.
            rhs[self.rank..rank].fill(S::ZERO);
            let length = rhs.max_abs();
            rhs[rank..].iter_mut().for_each(|r| *r /= length);
        } else {
            rhs = factor.solve_diagonal(rhs);
        }
        let direction = self.back_substitute(&factor, &scale, rhs);
        if !direction.is_finite() {
            return Err(QpError::NumericalFailure);
        }
        // A released inequality can immediately block the next Newton step
        // when weak curvature amplifies roundoff. Only that tie needs the
        // full propagated error, so a genuinely negative multiplier can move.
        let correction_error = if reblocked && !ray {
            self.correction_error(h, &factor, &scale, &error)
        } else {
            Vector::zeros()
        };
        Ok(Step { direction, ray, correction_error })
    }
}

pub(super) struct Constraints<'a, S, const N: usize> {
    pub(super) lower: &'a Vector<S, N>,
    pub(super) upper: &'a Vector<S, N>,
    pub(super) inequalities: &'a [(Vector<S, N>, S)],
}

struct Row<S, const N: usize> {
    id: usize,
    a: Vector<S, N>,
    b: S,
}

fn row_tolerance<S: Scalar, const N: usize>(a: &Vector<S, N>, b: S, x: &Vector<S, N>) -> S {
    let tolerance = precision::<S, N>();
    tolerance * (S::ONE + b.abs()) + a.map(S::abs).dot(&(x.map(S::abs) * tolerance))
}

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

impl<S: Scalar, const N: usize> Constraints<'_, S, N> {
    /// Bound rows are implicit, so even a full box costs only two vectors.
    fn rows(&self) -> impl Iterator<Item = Result<Row<S, N>, QpError>> {
        let bounds = (0..2 * N).filter_map(|id| {
            let i = id / 2;
            let (a, b) = if id % 2 == 0 {
                (-Vector::unit(i), -self.lower[i])
            } else {
                (Vector::unit(i), self.upper[i])
            };
            (b.is_finite() && self.lower[i] != self.upper[i]).then_some(Ok(Row { id, a, b }))
        });
        let linear = self.inequalities.iter().enumerate().map(|(i, &(a, b))| {
            let (a, b) = normalize(a, b)?;
            Ok(Row { id: 2 * N + i, a, b })
        });
        bounds.chain(linear)
    }

    /// A singleton bound is an equality, so its multiplier can have either sign.
    fn equations(
        &self,
        equalities: &[(Vector<S, N>, S)],
        feasible: Option<&Vector<S, N>>,
        priority: &[(Vector<S, N>, S)],
    ) -> Result<(Equalities<S, N>, usize), QpError> {
        if feasible.is_some_and(|x| !x.is_finite()) {
            return Err(QpError::NonFinite);
        }
        let mut fixed = Equalities::new();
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

        for &(a, b) in priority.iter().chain(equalities) {
            if let Some(x) = feasible {
                let (a, b) = normalize(a, b)?;
                let residual = a.dot(x) - b;
                if !residual.is_finite() || residual.abs() > row_tolerance(&a, b, x) {
                    return Err(QpError::Infeasible);
                }
                fixed.insert_through(a, x)?;
            } else {
                // A nearly dependent equation can look inconsistent until a
                // better basis is chosen. The original equations are all
                // rechecked in initial_face, in their own units.
                match fixed.insert(a, b) {
                    Ok(()) | Err(QpError::Infeasible) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        Ok((fixed, fixed_bounds))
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
            if (x[i] - bound).abs() <= row_tolerance(&a, bound, x)
                && active.free_slope(&a, &(active.q * a)).is_none()
            {
                x[i] = bound;
            }
        }
    }

    /// Exchange tightly constrained rows into a poorly conditioned basis.
    /// A row determined by the equations has no freedom to correct its
    /// residual later. Rebuilding with that row first removes the amplified
    /// roundoff without changing the face or enlarging the feasibility budget.
    fn initial_face(
        &self,
        active: &mut Active<S, N>,
        fixed: &mut Equalities<S, N>,
        equalities: &[(Vector<S, N>, S)],
    ) -> Result<Vector<S, N>, QpError> {
        let mut priority = Equalities::new();
        loop {
            let mut x = Vector::zeros();
            for &(a, b) in fixed.as_slice() {
                active.insert(usize::MAX, active.q * a)?;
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
            let mut pivot = None;
            let mut largest_violation = S::ZERO;
            for &(a, b) in equalities {
                let (a, b) = normalize(a, b)?;
                let residual = (a.dot(&x) - b).abs();
                if !residual.is_finite() {
                    return Err(QpError::NumericalFailure);
                }
                if residual > row_tolerance(&a, b, &x) && residual > largest_violation {
                    pivot = Some((a, b));
                    largest_violation = residual;
                }
            }
            for row in self.rows() {
                let Row { id, a, b } = row?;
                let residual = a.dot(&x) - b;
                let tolerance = if id < 2 * N { S::ZERO } else { row_tolerance(&a, b, &x) };
                if residual > tolerance
                    && residual > largest_violation
                    && active.free_slope(&a, &(active.q * a)).is_none()
                {
                    pivot = Some((a, b));
                    largest_violation = residual;
                }
            }
            let Some((a, b)) = pivot else {
                // Only the original rows can certify a snapped point. Store it
                // in the compressed basis after that check succeeds.
                if estimate != x {
                    for (q, b) in &mut fixed.rows[..fixed.rank] {
                        *b = q.dot(&x);
                    }
                }
                return Ok(x);
            };
            // Each exchange must add an independent row, limiting retries to N.
            let rank = priority.rank;
            priority.insert(a, b)?;
            if priority.rank == rank {
                return Err(QpError::Infeasible);
            }
            let (next, _) = self.equations(equalities, None, priority.as_slice())?;
            if next.rank != fixed.rank {
                return Err(QpError::NumericalFailure);
            }
            *fixed = next;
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
        equalities: &[(Vector<S, N>, S)],
    ) -> bool {
        (0..N).any(|i| {
            if h[i][i] != S::ZERO || g[i] == S::ZERO {
                return false;
            }
            let increasing = g[i] < S::ZERO;
            let bound = if increasing { self.upper[i] } else { self.lower[i] };
            !bound.is_finite()
                && h.iter().all(|row| row[i] == S::ZERO)
                && equalities.iter().all(|(a, _)| a[i] == S::ZERO)
                && self
                    .inequalities
                    .iter()
                    .all(|(a, _)| if increasing { a[i] <= S::ZERO } else { a[i] >= S::ZERO })
        })
    }

    /// Project `−g` onto the recession cone intersected with `ker H`.
    /// Its nonzero projection d satisfies `gᵀd = −‖d‖²`. Rotations can leave
    /// roundoff in a stationary component, so use them only to select a face.
    fn has_oblique_ray(
        &self,
        h: &Matrix<S, N, N>,
        g: &Vector<S, N>,
        equalities: &[(Vector<S, N>, S)],
        limit: usize,
    ) -> bool {
        let bounded = |i: usize| self.lower[i].is_finite() && self.upper[i].is_finite();
        if (0..N).all(bounded) {
            return false;
        }
        let axes = (0..N).filter(|&i| bounded(i)).map(Vector::unit);
        let equations =
            axes.chain(h.iter().copied().map(Vector)).chain(equalities.iter().map(|&(a, _)| a));
        let mut active = Active::new();
        for a in equations.clone() {
            let Ok((a, _)) = normalize(a, S::ZERO) else { return false };
            let r = active.q * a;
            if active.free_slope(&a, &r).is_some() && active.insert(usize::MAX, r).is_err() {
                return false;
            }
        }
        active.fixed = active.rank;
        let scale = g.max_abs();
        let mut d = active.free(&(active.q * g.map(|v| -v / scale)));
        if self.project(&mut active, &mut d, &mut 0, limit, Projection::Direction).is_err() {
            return false;
        }

        // Recover the original normals. Try row scaling only if the raw
        // determinant update loses accuracy or runs out of exponent range.
        let face = active.ids[active.fixed..active.rank].iter().map(|&id| {
            if id < 2 * N { Vector::unit(id / 2) } else { self.inequalities[id - 2 * N].0 }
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
        equalities: &[(Vector<S, N>, S)],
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
            && equalities.iter().all(|&(a, _)| slope(a) == Some(0.0))
            && (0..N).all(|i| {
                (!self.lower[i].is_finite() || ray[i] >= 0.0)
                    && (!self.upper[i].is_finite() || ray[i] <= 0.0)
            })
            && self.inequalities.iter().all(|&(a, _)| slope(a).is_some_and(|v| v <= 0.0))
    }

    /// A supplied linear term has no assembly error. For least squares,
    /// account for cancellation in Jᵀr when deciding whether a ray exists.
    pub(super) fn solve(
        &self,
        h: &Matrix<S, N, N>,
        g: &Vector<S, N>,
        g_error: &Vector<S, N>,
        equalities: &[(Vector<S, N>, S)],
        feasible: Option<Vector<S, N>>,
    ) -> Result<Solution<S, N>, QpError> {
        let tolerance = precision::<S, N>();
        if !g.is_finite() || !g_error.is_finite() || !h.max_abs().is_finite() {
            return Err(QpError::NonFinite);
        }
        // A zero diagonal requires an exactly zero row, even if the whole
        // objective is far below unit scale.
        let coupled_zero = (0..N).any(|i| h[i][i] == S::ZERO && h[i].iter().any(|&v| v != S::ZERO));
        if coupled_zero || (*h - h.transpose()).max_abs() > tolerance * h.max_abs() {
            return Err(QpError::NonConvex);
        }
        let (mut fixed, fixed_bounds) = self.equations(equalities, feasible.as_ref(), &[])?;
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
        let mut released = None;
        let mut reblocked = false;
        while iterations < limit {
            iterations += 1;
            let step = if let Some(step) = first.take() {
                step
            } else {
                let scale = h.map(S::abs) * x.map(S::abs) + g.map(S::abs);
                active.step(h, &(*h * x + *g), &scale, g_error, reblocked)?
            };
            if self.advance(&mut x, &mut active, &step)? {
                reblocked = released.take() == Some(active.ids[active.rank - 1]);
                continue;
            }
            reblocked = false;
            let gradient = *h * x + *g;
            let scale = h.map(S::abs) * x.map(S::abs) + g.map(S::abs);
            if let Some(k) = active.release(gradient, scale, step.correction_error)? {
                released = Some(active.ids[k]);
                active.remove(k);
            } else {
                let (x, tight) = self.finish(x, &active, &fixed)?;
                // A replacement row is valid only if the final, snapped point
                // satisfies all the original equations at their original scale.
                for &(a, b) in equalities {
                    let (a, b) = normalize(a, b)?;
                    let residual = (a.dot(&x) - b).abs();
                    if !residual.is_finite() || residual > row_tolerance(&a, b, &x) {
                        return Err(QpError::NumericalFailure);
                    }
                }
                return Ok(Solution { x, active_count: fixed_bounds + tight, iterations });
            }
        }
        Err(QpError::IterationLimit)
    }

    /// `x ← x + α d` with the largest feasible step. Returns whether a new
    /// inequality blocked the step before reaching the minimum of this face.
    fn advance(
        &self,
        x: &mut Vector<S, N>,
        active: &mut Active<S, N>,
        step: &Step<S, N>,
    ) -> Result<bool, QpError> {
        let tolerance = precision::<S, N>();
        let direction = step.direction;
        let mut length = if step.ray { S::INFINITY } else { S::ONE };
        let mut blocker = None;
        let mut positive_slope = false;
        for row in self.rows() {
            let row = row?;
            if active.contains(row.id) {
                continue;
            }
            let slope = row.a.dot(&direction);
            if slope > tolerance * row.a.map(S::abs).dot(&direction.map(S::abs)) {
                positive_slope = true;
                let distance = (row.b - row.a.dot(x)) / slope;
                if distance < length {
                    // A dependent normal has zero slope in exact arithmetic.
                    // Givens roundoff can give it a positive slope at a vertex.
                    let r = active.q * row.a;
                    if active.free_slope(&row.a, &r).is_some() {
                        length = if distance < S::ZERO { S::ZERO } else { distance };
                        blocker = Some((row.id, r));
                    }
                }
            }
        }
        if let Some((id, r)) = blocker {
            *x += direction * length;
            active.insert(id, r)?;
            return Ok(true);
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
        Ok(false)
    }

    /// Project onto the feasible set or its cone of recession directions.
    /// Increase a violated row’s multiplier until it binds or an earlier
    /// inequality loses its multiplier. The latter case also handles parallel
    /// rows with different right-hand sides.
    fn project(
        &self,
        active: &mut Active<S, N>,
        x: &mut Vector<S, N>,
        iterations: &mut usize,
        limit: usize,
        projection: Projection,
    ) -> Result<(), QpError> {
        let mut multipliers = Vector::<S, N>::zeros();
        let tolerance = precision::<S, N>();
        loop {
            let mut violated = None;
            for row in self.rows() {
                let mut row = row?;
                if matches!(projection, Projection::Direction) {
                    row.b = S::ZERO;
                }
                if !active.contains(row.id)
                    && row.a.dot(x) - row.b > row_tolerance(&row.a, row.b, x)
                {
                    violated = Some(row);
                    break;
                }
            }
            let Some(row) = violated else { return Ok(()) };
            let mut multiplier = S::ZERO;
            loop {
                if *iterations == limit {
                    return Err(QpError::IterationLimit);
                }
                *iterations += 1;
                let r = active.q * row.a;
                let z = active.coefficients(r);
                let slope = active.free_slope(&row.a, &r);
                let mut length = match slope {
                    Some(s) => (row.a.dot(x) - row.b) / s,
                    None => S::INFINITY,
                };
                let mut blocker = None;
                for i in active.fixed..active.rank {
                    if z[i] > tolerance {
                        let distance = multipliers[i] / z[i];
                        if distance < length {
                            length = distance;
                            blocker = Some(i);
                        }
                    }
                }
                if slope.is_none() && blocker.is_none() {
                    active.refine(x, row.a.dot(x) - row.b, z)?;
                    break;
                }
                if slope.is_some() {
                    *x -= active.free(&r) * length;
                }
                multiplier += length;
                if !x.is_finite() || !multiplier.is_finite() {
                    return Err(QpError::NumericalFailure);
                }
                for i in active.fixed..active.rank {
                    let mu = multipliers[i] - z[i] * length;
                    multipliers[i] = if mu < S::ZERO { S::ZERO } else { mu };
                }
                if let Some(k) = blocker {
                    multipliers.copy_within(k + 1..active.rank, k);
                    active.remove(k);
                } else {
                    active.insert(row.id, r)?;
                    multipliers[active.rank - 1] = multiplier;
                    break;
                }
            }
        }
    }

    /// Even one ulp matters to a velocity limiter. Snap only after checking
    /// feasibility, then recheck all coupled constraints if anything moved.
    fn finish(
        &self,
        x: Vector<S, N>,
        active: &Active<S, N>,
        fixed: &Equalities<S, N>,
    ) -> Result<(Vector<S, N>, usize), QpError> {
        let tight = self.check(&x, fixed)?;
        let exact = Vector::from_fn(|i| {
            if x[i] < self.lower[i] || active.contains(2 * i) {
                self.lower[i]
            } else if x[i] > self.upper[i] || active.contains(2 * i + 1) {
                self.upper[i]
            } else {
                x[i]
            }
        });
        if exact == x { Ok((x, tight)) } else { Ok((exact, self.check(&exact, fixed)?)) }
    }

    fn check(&self, x: &Vector<S, N>, fixed: &Equalities<S, N>) -> Result<usize, QpError> {
        if !x.is_finite() || !fixed.satisfied_by(x) {
            return Err(QpError::NumericalFailure);
        }
        let mut count = 0;
        let mut previous = None;
        for row in self.rows() {
            let row = row?;
            let residual = row.a.dot(x) - row.b;
            let tolerance = row_tolerance(&row.a, row.b, x);
            if !residual.is_finite() || residual > tolerance {
                return Err(QpError::NumericalFailure);
            }
            if residual.abs() <= tolerance {
                if row.id >= 2 * N || previous != Some(row.id / 2) {
                    count += 1;
                }
                previous = Some(row.id / 2);
            }
        }
        Ok(count)
    }
}
