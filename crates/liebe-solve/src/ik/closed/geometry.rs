//! Body derivatives of the two link attachments, shared by IK and dynamics.

use liebe::kinematics::{JointId, Tree, task};
use liebe::{LieAlgebra, Matrix, Scalar, Se3, Vec3, Vector};

use super::super::factors::{Branch, PairKeys};
use super::Equation;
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
        let pose = tree.kinematics_with(
            link,
            |j| q[j.index()],
            |j, column| {
                for (row, &entry) in jacobian.iter_mut().zip(column.iter()) {
                    row[j.index()] = entry;
                }
                // J̇_b q̇ = Σ_{i<j} [V_i, V_j]. Descendants are visited first.
                let twist = column * qd[j.index()];
                drift += Se3::ad(twist) * velocity;
                velocity += twist;
            },
        );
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
        append_rows(c, da * a.jacobian + db * b.jacobian, self.curvature(a, b), scale, rows);
    }
}

pub(super) fn append_weld<S: Scalar, const N: usize>(
    a: &Link<S, N>,
    b: &Link<S, N>,
    a_from_b: &Se3<S>,
    scale: S,
    rows: &mut Vec<Equation<S, N>>,
) {
    let (c, da, db) = task::relative(&a.pose, &b.pose, a_from_b);
    // Both dlog and Ad_{T_b⁻¹ T_a} are constant along a welded motion.
    let drift = da * a.drift + db * b.drift;
    append_rows(c, da * a.jacobian + db * b.jacobian, drift, scale, rows);
}

fn append_rows<S: Scalar, const N: usize, const R: usize>(
    c: Vector<S, R>,
    jacobian: Matrix<S, R, N>,
    drift: Vector<S, R>,
    scale: S,
    rows: &mut Vec<Equation<S, N>>,
) {
    rows.extend((0..R).map(|i| Equation {
        residual: c[i],
        jacobian: Vector(jacobian[i]),
        curvature: drift[i],
        scale: if i < 3 { scale } else { S::ONE },
    }));
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Points<S> {
    pub(super) a: Vec3<S>,
    pub(super) b: Vec3<S>,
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
    fn in_rod_lengths(&self, v: Vec3<S>) -> Vec3<S> {
        v.map(|x| x / self.length)
    }
}

/// `c = (dᵀd − ℓ²)/(2ℓ)` is smooth even at coincident endpoints and has units of length.
impl<S: Scalar> Measure<S, 1> for Rod<S> {
    fn residual(&self, a: &Se3<S>, b: &Se3<S>) -> Vector<S, 1> {
        let d = self.points.residual(a, b);
        Vector([(d.dot(&self.in_rod_lengths(d)) - self.length) * S::HALF])
    }

    fn derivatives(&self, a: &Se3<S>, b: &Se3<S>) -> (Matrix<S, 1, 6>, Matrix<S, 1, 6>) {
        let d = self.points.residual(a, b);
        let row = Matrix([self.in_rod_lengths(d).0]);
        let (da, db) = self.points.derivatives(a, b);
        (row * da, row * db)
    }

    fn curvature<const N: usize>(&self, a: &Link<S, N>, b: &Link<S, N>) -> Vector<S, 1> {
        let d = self.points.residual(&a.pose, &b.pose);
        let (va, aa) = a.point_motion(self.points.a);
        let (vb, ab) = b.point_motion(self.points.b);
        let velocity = vb - va;
        Vector([
            velocity.dot(&self.in_rod_lengths(velocity)) + self.in_rod_lengths(d).dot(&(ab - aa))
        ])
    }
}

/// A pair of ball ends joined directly or by a constant-length rod.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Connection<S> {
    pub(super) points: Points<S>,
    pub(super) length: Option<S>,
}

impl<S: Scalar> Connection<S> {
    pub(crate) fn error(&self, a: &Se3<S>, b: &Se3<S>) -> S {
        let separation = self.points.residual(a, b).scaled_norm();
        self.length.map_or(separation, |length| (separation - length).abs())
    }

    pub(super) fn append<const N: usize>(
        &self,
        a: &Link<S, N>,
        b: &Link<S, N>,
        scale: S,
        rows: &mut Vec<Equation<S, N>>,
    ) {
        let points = self.points;
        match self.length {
            Some(length) => Rod { points, length }.append(a, b, scale, rows),
            None => points.append(a, b, scale, rows),
        }
    }

    pub(crate) fn add(self, problem: &mut Problem<S>, a: Branch<S>, b: Branch<S>, weight: S) {
        let points = self.points;
        match self.length {
            Some(length) => {
                problem.add_constraint(Join { a, b, weight, measure: Rod { points, length } })
            }
            None => problem.add_constraint(Join { a, b, weight, measure: points }),
        }
    }
}

struct Join<S: Scalar, M> {
    a: Branch<S>,
    b: Branch<S>,
    weight: S,
    measure: M,
}

impl<S: Scalar, M: Measure<S, R>, const R: usize> Constraint<S, R> for Join<S, M> {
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
                j.add(id, Matrix([(derivative * column * self.weight).0]).transpose());
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use liebe::kinematics::Screw;

    use super::*;
    use crate::check::max_jacobian_error;
    use crate::ik::chart::Chart;
    use crate::ik::factors::Model;

    #[test]
    fn joint_chart_slopes_and_shared_ancestors_match_central_differences() {
        let mut tree = Tree::new();
        let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
        let base = tree.add(None, Screw::revolute(z, x), Se3::IDENTITY).unwrap();
        let left = tree.add(Some(base), Screw::revolute(y, z), Se3::IDENTITY).unwrap();
        let right = tree.add(Some(base), Screw::prismatic(x), Se3::IDENTITY).unwrap();
        let mut problem = Problem::new();
        let variables = [0.2, 1.3, -0.8].map(|phi| problem.add_variable(Vector([phi])));
        let branch = |link| {
            let model = Model {
                tree: tree.clone(),
                charts: [Chart::Free, Chart::new(0.0, 1.0), Chart::Free].into(),
                variables: variables.into(),
            };
            Branch::new(model.into(), link)
        };
        let points = Points { a: x, b: z };
        let ball = Join { a: branch(left), b: branch(right), weight: 1.0, measure: points };
        let rod = Join {
            a: branch(left),
            b: branch(right),
            weight: 1.0,
            measure: Rod { points, length: 0.8 },
        };
        let h = 6.0e-6_f64;
        assert!(max_jacobian_error(&ball.into_factor(), problem.values(), h) < 2e-10);
        assert!(max_jacobian_error(&rod.into_factor(), problem.values(), h) < 2e-10);
    }
}
