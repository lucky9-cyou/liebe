//! Position and orientation decouple at the common centre of axes 4–6.

use liebe_core::{LieGroup, Scalar, Se3, So3, Vec3, Vector};

use super::super::subproblem::{rotate_both_onto, rotate_three_onto, rotate_to_distance};
use super::{
    Axis, Branches, Chain, Fit, Solutions, StructureError, axes, require, rotate,
    rotate_into_plane, rotate_onto,
};

/// Closed-form IK for six revolute joints whose last three axes meet at a point `c`.
///
/// The wrist fixes `c`, so the first three turns must place it at `w = G c`, where
/// `G = target M⁻¹`. For axis points `oᵢ`, this gives the SP5 equation
/// `o₁ − o₂ + R₁ᵀ(w − o₁) = R₂(o₃ − o₂ + R₃(c − o₃))`.
/// For each of up to four positions, SP2 and SP1 give up to two wrist orientations.
/// See [IK-Geo, §IV-A](https://arxiv.org/pdf/2211.05737).
///
/// With parallel axes 2 and 3 (PUMA, KUKA and ABB layouts), height along their
/// common direction fixes joint 1 directly, avoiding the quartic.
///
/// ```
/// use liebe::kinematics::{Chain, Screw, analytic::SphericalWrist};
/// use liebe::{Se3, Vec3, Vector};
///
/// let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
/// let centre = Vec3::new(0.9, 0.2, 1.0);
/// let arm = Chain::new([
///     Screw::revolute(z, Vec3::zeros()),
///     Screw::revolute(y, Vec3::new(0.2, 0.0, 0.3)),
///     Screw::revolute(x + y, Vec3::new(0.4, 0.1, 0.9)),
///     Screw::revolute(x, centre),
///     Screw::revolute(y, centre),
///     Screw::revolute(x, centre),
/// ], Se3::from_translation(centre + x * 0.1));
/// let q = Vector([0.2_f64, -0.5, 0.8, 0.4, 0.6, -1.1]);
/// let roots = SphericalWrist::new(&arm).unwrap().solve(&arm.forward(&q));
/// // Forward sweep and angular decomposition away from singularities.
/// let tolerance = 256.0 * f64::EPSILON * q.norm();
/// assert!(roots.iter().any(|joint| (joint - q).norm() < tolerance));
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SphericalWrist<S: Scalar> {
    axes: [Axis<S>; 6],
    wrist: Vec3<S>,
    home_inverse: Se3<S>,
    parallel: bool,
    probe: Vec3<S>,
}

impl<S: Scalar> SphericalWrist<S> {
    /// Detects the common wrist centre and selects the arm position equations.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError`] for non-revolute joints, coincident neighbours,
    /// a missing wrist centre or an elbow unable to change the reach.
    pub fn new(chain: &Chain<S, 6>) -> Result<Self, StructureError> {
        let axes = axes(chain)?;
        let [base, shoulder, elbow, forearm, bend, tip] = axes;
        let parallel = shoulder.parallel(&elbow);
        require(!parallel || !base.parallel(&shoulder), StructureError::Parallel(0, 1))?;
        require(!forearm.parallel(&bend), StructureError::Parallel(3, 4))?;
        require(!bend.parallel(&tip), StructureError::Parallel(4, 5))?;
        let wrist = forearm.meet(&bend).ok_or(StructureError::NotIntersecting(3, 4))?;
        require(tip.passes_through(wrist), StructureError::NotIntersecting(4, 5))?;
        let centre = base.meet(&shoulder);
        require(
            !elbow.passes_through(wrist) && !centre.is_some_and(|p| elbow.passes_through(p)),
            StructureError::DegenerateElbow,
        )?;
        Ok(Self {
            axes,
            wrist,
            home_inverse: chain.home().inverse(),
            parallel,
            probe: tip.k.any_perpendicular(),
        })
    }

    /// Up to eight configurations ignoring joint limits, with approximate branches
    /// returned as [`Fit::LeastSquares`] only when there is no exact branch.
    pub fn solve(&self, target: &Se3<S>) -> Solutions<Vector<S, 6>, 8> {
        let [base, shoulder, elbow, ..] = self.axes;
        let g = *target * self.home_inverse;
        let w = g * self.wrist;
        let mut branches = Branches::new();
        if self.parallel {
            let k = shoulder.k;
            let turns = rotate_into_plane(k, base.k, w - base.o, k.dot(&(self.wrist - base.o)));
            for inverse in turns.iter() {
                let x = base.turn(inverse, w) - shoulder.o;
                let bends = rotate_to_distance(
                    elbow.k,
                    self.wrist - elbow.o,
                    shoulder.o - elbow.o,
                    x.norm(),
                );
                for q3 in bends.iter() {
                    let (q2, fit) = rotate_onto(k, elbow.turn(q3, self.wrist) - shoulder.o, x);
                    let position = Vector([-inverse, q2, q3]);
                    let fit = turns.fit().and(bends.fit()).and(fit);
                    self.orient(g.rotation(), position, fit, &mut branches);
                }
            }
        } else {
            let positions = rotate_three_onto(
                base.o - shoulder.o,
                -base.k,
                w - base.o,
                shoulder.k,
                elbow.o - shoulder.o,
                elbow.k,
                self.wrist - elbow.o,
            );
            for q in positions.iter() {
                self.orient(g.rotation(), Vector(q), positions.fit(), &mut branches);
            }
        }
        branches.finish()
    }

    /// `R₄R₅R₆ = (R₁R₂R₃)ᵀ R_G`. Applying both sides to `k₆` eliminates joint 6.
    fn orient(&self, rotation: So3<S>, position: Vec3<S>, fit: Fit, branches: &mut Branches<S>) {
        let [base, shoulder, elbow, forearm, bend, tip] = self.axes;
        let [q1, q2, q3] = position.0;
        let arm = So3::from_axis_angle(base.k, q1)
            * So3::from_axis_angle(shoulder.k, q2)
            * So3::from_axis_angle(elbow.k, q3);
        let wrist = arm.inverse() * rotation;
        let tips = rotate_both_onto(forearm.k, wrist * tip.k, bend.k, tip.k);
        for (inverse, q5) in tips.iter() {
            let reached = rotate(bend.k, -q5, rotate(forearm.k, inverse, wrist * self.probe));
            let (q6, fit6) = rotate_onto(tip.k, self.probe, reached);
            branches.push(Vector([q1, q2, q3, -inverse, q5, q6]), fit.and(tips.fit()).and(fit6));
        }
    }
}
