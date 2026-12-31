//! Body derivatives of the two link attachments, shared by IK and dynamics.

use liebe::kinematics::{JointId, Tree, task};
use liebe::{LieAlgebra, Matrix, Scalar, Se3, Vec3, Vector};

use super::super::factors::{Branch, PairKeys, RelativeFactor};
use super::{Closure, ClosureError, Equation};
use crate::problem::Term;
use crate::{Constraint, Jacobians, Keys, Problem, Values};

/// Pose, body Jacobian, twist and body acceleration at zero joint acceleration.
pub(super) struct Link<S: Scalar, const N: usize> {
    pose: Se3<S>,
    pub(super) jacobian: Matrix<S, 6, N>,
    velocity: Vector<S, 6>,
    drift: Vector<S, 6>,
}

impl<S: Scalar, const N: usize> Link<S, N> {
    pub(super) fn new(tree: &Tree<S>, link: JointId, q: &Vector<S, N>, qd: &Vector<S, N>) -> Self {
        let mut jacobian = Matrix::zeros();
        let mut velocity = Vector::zeros();
        let mut drift = Vector::zeros();
        let pose = tree.kinematics_with(link, |j, column| {
            jacobian.set_column(j.index(), &column);
            // J̇_b q̇ = Σ_{i<j} [V_i, V_j]. Descendants are visited first.
            let twist = column * qd[j.index()];
            drift += Se3::ad(twist) * velocity;
            velocity += twist;
            q[j.index()]
        });
        Self { pose, jacobian, velocity, drift }
    }

    /// `R(v + ω × p)` and its time derivative at `q̈ = 0`.
    fn point_motion(&self, p: Vec3<S>) -> (Vec3<S>, Vec3<S>) {
        let (v, omega) = (self.velocity.segment::<3>(0), self.velocity.segment::<3>(3));
        let local = v + omega.cross(&p);
        let drift = self.drift.segment::<3>(0) + self.drift.segment::<3>(3).cross(&p);
        let rotation = self.pose.rotation();
        (rotation * local, rotation * (drift + omega.cross(&local)))
    }
}

/// `c(T_a, T_b)`, its body derivatives and `Ċ q̇` at a closed, tangent state.
trait Measure<S: Scalar, const R: usize>: 'static {
    fn residual(&self, a: &Se3<S>, b: &Se3<S>) -> Vector<S, R>;
    fn derivatives(&self, a: &Se3<S>, b: &Se3<S>) -> (Matrix<S, R, 6>, Matrix<S, R, 6>);
    fn curvature<const N: usize>(&self, a: &Link<S, N>, b: &Link<S, N>) -> Vector<S, R>;

    fn append<const N: usize>(
        &self,
        a: &Link<S, N>,
        b: &Link<S, N>,
        scale: S,
        rows: &mut Vec<Equation<S, N>>,
    ) {
        let c = self.residual(&a.pose, &b.pose);
        let (da, db) = self.derivatives(&a.pose, &b.pose);
        append_rows(c, (da, a), (db, b), self.curvature(a, b), scale, rows);
    }
}

fn append_weld<S: Scalar, const N: usize>(
    a: &Link<S, N>,
    b: &Link<S, N>,
    a_from_b: &Se3<S>,
    scale: S,
    rows: &mut Vec<Equation<S, N>>,
) {
    let (c, da, db) = task::relative(&a.pose, &b.pose, a_from_b);
    // Both dlog and Ad_{T_b⁻¹ T_a} are constant along a welded motion.
    let drift = da * a.drift + db * b.drift;
    append_rows(c, (da, a), (db, b), drift, scale, rows);
}

fn append_rows<S: Scalar, const N: usize, const R: usize>(
    c: Vector<S, R>,
    (da, a): (Matrix<S, R, 6>, &Link<S, N>),
    (db, b): (Matrix<S, R, 6>, &Link<S, N>),
    drift: Vector<S, R>,
    scale: S,
    rows: &mut Vec<Equation<S, N>>,
) {
    let jacobian = da * a.jacobian + db * b.jacobian;
    // Bound the roundoff of the two six-term dot products before cancellation.
    // A small coefficient with no cancellation still carries rank information.
    let error = |x: S| S::lit(16.0) * S::EPSILON * x.abs();
    let noise = da.map(error) * a.jacobian.map(S::abs) + db.map(error) * b.jacobian.map(S::abs);
    rows.extend((0..R).map(|i| Equation {
        residual: c[i],
        ends_loop: i + 1 == R,
        resolved: (0..N).any(|j| jacobian[i][j].abs() > noise[i][j]),
        jacobian: Vector(jacobian[i]),
        curvature: drift[i],
        scale: if i < 3 { scale } else { S::ONE },
    }));
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Points<S> {
    pub(super) a: Vec3<S>,
    pub(super) b: Vec3<S>,
}

impl<S: Scalar> Points<S> {
    pub(super) fn try_new(a: Vec3<S>, b: Vec3<S>) -> Result<Self, ClosureError> {
        if !a.is_finite() || !b.is_finite() {
            return Err(ClosureError::NonFinite);
        }
        Ok(Self { a, b })
    }

    /// `‖T_b p_b − T_a p_a‖` in physical units, even when squaring would overflow.
    pub(crate) fn distance(&self, a: &Se3<S>, b: &Se3<S>) -> S {
        self.residual(a, b).scaled_norm()
    }
}

impl<S: Scalar> Measure<S, 3> for Points<S> {
    fn residual(&self, a: &Se3<S>, b: &Se3<S>) -> Vec3<S> {
        *b * self.b - *a * self.a
    }

    fn derivatives(&self, a: &Se3<S>, b: &Se3<S>) -> (Matrix<S, 3, 6>, Matrix<S, 3, 6>) {
        (-task::point_jacobian(a, self.a), task::point_jacobian(b, self.b))
    }

    fn curvature<const N: usize>(&self, a: &Link<S, N>, b: &Link<S, N>) -> Vec3<S> {
        b.point_motion(self.b).1 - a.point_motion(self.a).1
    }
}

struct Rod<S> {
    points: Points<S>,
    length: S,
}

impl<S: Scalar> Rod<S> {
    // Scale one factor before each dot product to avoid forming ℓ² or 1/ℓ.
    fn per_length(&self, v: Vec3<S>) -> Vec3<S> {
        v.map(|x| x / self.length)
    }
}

/// `c = (dᵀd − ℓ²)/(2ℓ)` is smooth even at coincident endpoints and has units of length.
impl<S: Scalar> Measure<S, 1> for Rod<S> {
    fn residual(&self, a: &Se3<S>, b: &Se3<S>) -> Vector<S, 1> {
        let d = self.points.residual(a, b);
        Vector([(d.dot(&self.per_length(d)) - self.length) * S::HALF])
    }

    fn derivatives(&self, a: &Se3<S>, b: &Se3<S>) -> (Matrix<S, 1, 6>, Matrix<S, 1, 6>) {
        let d = self.points.residual(a, b);
        let row = Matrix([self.per_length(d).0]);
        let (da, db) = self.points.derivatives(a, b);
        (row * da, row * db)
    }

    fn curvature<const N: usize>(&self, a: &Link<S, N>, b: &Link<S, N>) -> Vector<S, 1> {
        let d = self.points.residual(&a.pose, &b.pose);
        let (va, aa) = a.point_motion(self.points.a);
        let (vb, ab) = b.point_motion(self.points.b);
        let velocity = vb - va;
        Vector([velocity.dot(&self.per_length(velocity)) + self.per_length(d).dot(&(ab - aa))])
    }
}

impl<S: Scalar> Closure<S> {
    pub(super) fn append<const N: usize>(
        self,
        a: &Link<S, N>,
        b: &Link<S, N>,
        scale: S,
        rows: &mut Vec<Equation<S, N>>,
    ) {
        match self {
            Self::Ball(points) => points.append(a, b, scale, rows),
            Self::Rod(points, length) => Rod { points, length }.append(a, b, scale, rows),
            Self::Weld(pose) => append_weld(a, b, &pose, scale, rows),
        }
    }

    /// A weld can also be a soft relative pose goal with separate angular weights.
    pub(crate) fn add(
        self,
        problem: &mut Problem<S>,
        a: Branch<S>,
        b: Branch<S>,
        (wt, wr): (S, S),
        term: Term<S>,
    ) {
        match self {
            Self::Ball(points) => {
                problem.add_constraint(ClosureConstraint { a, b, weight: wt, measure: points })
            }
            Self::Rod(points, length) => problem.add_constraint(ClosureConstraint {
                a,
                b,
                weight: wt,
                measure: Rod { points, length },
            }),
            Self::Weld(a_from_b) => problem.add_term(
                RelativeFactor { a, b, a_from_b, weight: Vector([wt, wt, wt, wr, wr, wr]) },
                term,
            ),
        }
    }
}

struct ClosureConstraint<S: Scalar, M> {
    a: Branch<S>,
    b: Branch<S>,
    weight: S,
    measure: M,
}

impl<S: Scalar, M: Measure<S, R>, const R: usize> Constraint<S, R> for ClosureConstraint<S, M> {
    fn keys(&self) -> impl Keys {
        PairKeys(&self.a, &self.b)
    }

    fn residual(&self, x: &Values<S>) -> Vector<S, R> {
        self.measure.residual(&self.a.pose(x), &self.b.pose(x)) * self.weight
    }

    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, R>) {
        let (a, b) = (self.a.pose(x), self.b.pose(x));
        let (da, db) = self.measure.derivatives(&a, &b);
        // Both paths may contain a common prefix, so shared blocks accumulate.
        for (branch, derivative) in [(&self.a, da), (&self.b, db)] {
            branch.for_each_column(x, |id, column| {
                j.add(id, (derivative * column * self.weight).to_column());
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use liebe::assert_close;
    use liebe::kinematics::Screw;
    use liebe::numeric::central_difference;

    use super::*;
    use crate::check::max_jacobian_error;
    use crate::ik::chart::Chart;
    use crate::ik::factors::Model;

    fn drift_at_home<S: Scalar>() {
        let mut tree = Tree::new();
        let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
        let origin = Vec3::zeros();
        let roll = tree.add(None, Screw::revolute(x, origin), Se3::IDENTITY).unwrap();
        let pitch = tree.add(Some(roll), Screw::revolute(y, origin), Se3::IDENTITY).unwrap();
        let home = Se3::from_translation(Vec3::new(S::TWO, S::lit(3.0), S::lit(5.0)));
        let tip = tree.add(Some(pitch), Screw::revolute(z, origin), home).unwrap();
        let link = Link::new(&tree, tip, &Vector::zeros(), &Vector([S::ONE, S::TWO, S::lit(3.0)]));

        // The Lean sample sums all three brackets separately. At zero angles
        // every intermediate is a small integer or its exact binary half.
        assert_eq!(link.velocity, Vector([1.0, 1.0, -1.0, 1.0, 2.0, 3.0].map(S::lit)));
        assert_eq!(link.drift, Vector([-21.0, -26.0, 24.0, 6.0, -3.0, 2.0].map(S::lit)));
    }

    #[test]
    fn descendant_first_drift_counts_each_ordered_pair_once() {
        drift_at_home::<f32>();
        drift_at_home::<f64>();
    }

    // h³ ≈ ε. At unit scale allow ε/h for the O(h²) term and four
    // more for differencing rounded poses and their point velocities.
    const H: f64 = 6.0e-6;
    const DIFFERENCE_TOLERANCE: f64 = 5.0 * f64::EPSILON / H;

    fn fork() -> (Tree<f64>, JointId, JointId) {
        let mut tree = Tree::new();
        let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
        let base = tree.add(None, Screw::revolute(z, x), Se3::IDENTITY).unwrap();
        let left = tree.add(Some(base), Screw::revolute(y, z), Se3::IDENTITY).unwrap();
        let right = tree.add(Some(base), Screw::prismatic(x), Se3::IDENTITY).unwrap();
        (tree, left, right)
    }

    fn check_chart_jacobian<const R: usize, M: Measure<f64, R>>(
        measure: impl Fn(Points<f64>) -> M,
    ) {
        let (tree, left, right) = fork();
        let mut problem = Problem::new();
        // The left joint is on a reflected branch, so its slope must be −1.
        let charts = [Chart::Free, Chart::new(0.0, 1.0), Chart::Free];
        let variables = charts
            .into_iter()
            .zip([0.2, 1.3, -0.8])
            .map(|(chart, phi)| problem.add_variable(chart.at(phi)))
            .collect();
        let model = Arc::new(Model { tree: Arc::new(tree), variables });
        let points = Points::try_new(Vec3::unit(0), Vec3::unit(2)).unwrap();
        // Non-unit weights must scale both contributions to the common base column.
        for weight in [1.0, 0.5] {
            let closure = ClosureConstraint {
                a: Branch::new(Arc::clone(&model), left),
                b: Branch::new(Arc::clone(&model), right),
                weight,
                measure: measure(points),
            };
            let error = max_jacobian_error(&closure.into_factor(), problem.values(), H);
            assert_close!(error, 0.0, DIFFERENCE_TOLERANCE * weight);
        }
    }

    #[test]
    fn ball_jacobian_matches_chart_differences_with_a_shared_base() {
        check_chart_jacobian(|points| points);
    }

    #[test]
    fn rod_jacobian_matches_chart_differences_with_a_shared_base() {
        check_chart_jacobian(|points| Rod { points, length: 0.8 });
    }

    #[test]
    fn body_drift_matches_the_time_derivative_of_the_body_twist() {
        let (mut tree, left, _) = fork();
        let tip = tree.add(Some(left), Screw::prismatic(Vec3::unit(0)), Se3::IDENTITY).unwrap();
        let q = Vector([0.2, 0.7, -0.8, 0.3]);
        let velocity = Vector([0.3, -0.5, 0.6, 0.7]);
        let link = Link::new(&tree, tip, &q, &velocity);
        // With constant joint rates, d(J_b q̇)/dt = J̇_b q̇. Summing columns
        // along the path avoids the Lie brackets used to compute the drift.
        let twist = |Vector([t])| {
            let body = tree.kinematics(tip, &(q + velocity * t).0);
            body.path()
                .iter()
                .zip(body.body_jacobian())
                .fold(Vector::zeros(), |v, (j, column)| v + *column * velocity[j.index()])
        };
        assert_close!(link.drift, central_difference(twist, H).column(0), DIFFERENCE_TOLERANCE);
    }
}
