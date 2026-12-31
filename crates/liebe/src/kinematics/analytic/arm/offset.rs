//! Seven revolute joints with a spherical shoulder and an offset wrist.

use liebe_core::linalg::Cholesky;
use liebe_core::{LieGroup, Matrix, Scalar, Se3, So3, Vec3, Vector};

use super::super::subproblem::{principal, roundoff};
use super::srs::{Ball, Elbow, Limit, Orbit, revolute_axes};
use super::{Chain, Fit, Solutions, StructureError, require, rotate, rotate_onto, tolerance, wrap};

/// Closed-form IK at a fixed seventh joint, including Franka Panda wrist offsets.
///
/// Axes 1–3 share a shoulder centre `s`, axes 5 and 6 intersect at `w`, and axis 4
/// avoids both points. Axis 7 is arbitrary. The parameter is the final joint angle,
/// following [He & Liu, 2021](https://doi.org/10.1109/ICCMA54375.2021.9646185).
/// For a spherical wrist parametrized by swivel, see [`SevenSrs`](super::SevenSrs).
///
/// 1. Strip the tool and joint 7 to obtain `G = T* M⁻¹ exp(−S₇ q₇)`. Then
///    `G w − s = R₁ R₂ R₃ (exp(S₄ q₄) w − s)`. Its length determines `q₄`.
/// 2. Express the same reach vector in the wrist and elbow frames. The two
///    vectors satisfy `R₅ R₆ p = r`, a two-circle intersection.
/// 3. Decompose the remaining rotation `R_G (R₄ R₅ R₆)⁻¹` at the shoulder.
///    Each step has at most two branches, including both elbow bends.
///
/// ```
/// use liebe::kinematics::{Chain, Screw, analytic::SevenOffset};
/// use liebe::{Se3, So3, Vec3, Vector};
///
/// let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
/// let shoulder = z * 0.333;
/// let elbow = shoulder + z * 0.316 + x * 0.0825;
/// let wrist = shoulder + z * 0.7;
/// let last = wrist + x * 0.088;
/// let flip = So3::from_quaternion([0.0, 1.0, 0.0, 0.0]);
/// let arm = Chain::new([
///     Screw::revolute(z, shoulder), Screw::revolute(y, shoulder),
///     Screw::revolute(z, shoulder), Screw::revolute(-y, elbow),
///     Screw::revolute(z, wrist), Screw::revolute(-y, wrist),
///     Screw::revolute(-z, last),
/// ], Se3::new(flip, last - z * 0.107));
/// let q = Vector([0.4_f64, -0.7, 0.2, -1.7, 0.15, 1.4, -0.2]);
/// let roots = SevenOffset::new(&arm).unwrap().solve(&arm.forward(&q), q[6]);
/// // Forward sweep and angular decomposition away from singularities.
/// let tolerance = 256.0 * f64::EPSILON * q.norm();
/// assert!(roots.iter().any(|joint| (joint - q).norm() < tolerance));
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SevenOffset<S: Scalar> {
    shoulder: Ball<S>,
    elbow: Elbow<S>,
    wrist: Vec3<S>,
    fifth: Vec3<S>,
    sixth: Vec3<S>,
    chain: Chain<S, 7>,
}

impl<S: Scalar> SevenOffset<S> {
    /// Detects the common shoulder centre, wrist intersection and elbow levers.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError`] for a non-revolute joint, parallel neighbours in
    /// axes 1–3 or 5–6, missing intersections or an elbow through either centre.
    pub fn new(chain: &Chain<S, 7>) -> Result<Self, StructureError> {
        let [a, b, c, hinge, fifth, sixth, _] = revolute_axes(chain)?;
        let shoulder = Ball::new([a, b, c], 0)?;
        require(!fifth.parallel(&sixth), StructureError::Parallel(4, 5))?;
        let wrist = fifth.meet(&sixth).ok_or(StructureError::NotIntersecting(4, 5))?;
        let elbow = Elbow::new(hinge, shoulder.centre, wrist)?;
        Ok(Self { shoulder, elbow, wrist, fifth: fifth.k, sixth: sixth.k, chain: *chain })
    }

    /// Up to eight exact configurations at `q7` radians, ignoring joint limits.
    ///
    /// An unreachable target, nonfinite input or coincident centres give no roots.
    /// A continuous family at a shoulder or wrist singularity is represented by a
    /// feasible member. Close to a reach extremum or tangent circles, small pose
    /// perturbations can produce much larger changes in joint angles.
    /// The solve uses the phase of `q7` and returns the prescribed angle
    /// unchanged. Reduce very large angles before calling [`Chain::forward`]
    /// to avoid overflow in the screw exponential.
    pub fn solve(&self, target: &Se3<S>, q7: S) -> Solutions<Vector<S, 7>, 8> {
        let infinity = Vector([S::INFINITY; 7]);
        self.solve_with_limits(target, q7, (-infinity, infinity))
    }

    /// Exact configurations with the given `q7` in the closed joint intervals `limits`.
    ///
    /// Pass [`Chain::limits`] to use the chain's limits. The first six joints may
    /// shift by full turns. If the prescribed `q7` is out of bounds the set is empty.
    /// At large stops the nearest turn can round outside the `64ε` phase
    /// budget. Later turns are also searched, but the interval may contain
    /// no representable angle within budget.
    /// A root just outside a stop can be recovered by fixing the joint to the
    /// stop and correcting the other axes once. All candidates must reproduce
    /// the target under forward kinematics of the original chain.
    pub fn solve_with_limits(
        &self,
        target: &Se3<S>,
        q7: S,
        limits: (Vector<S, 7>, Vector<S, 7>),
    ) -> Solutions<Vector<S, 7>, 8> {
        let mut roots = Solutions::new(Fit::Exact);
        if !q7.is_finite() || !(limits.0[6] <= q7 && q7 <= limits.1[6]) {
            return roots;
        }
        let bounds = core::array::from_fn(|i| Limit { lo: limits.0[i], hi: limits.1[i] });
        let [first, second, third, fourth, fifth, sixth, _] = bounds;
        let shoulder = [first, second, third];
        let wrist = [fifth, sixth];
        // Exact locks and singular families influence the geometric decomposition.
        // Isolated roots are tested against all limits once the branch is complete.
        let free = Limit { lo: -S::INFINITY, hi: S::INFINITY };
        let elbow = if fourth.lo == fourth.hi { fourth } else { free };
        // Transform the wrist point through the short tool offset first, keeping
        // the products with the longer base translation out of the subtraction.
        let tip_from_wrist =
            self.chain.home().inverse() * self.chain.screws()[6].motion(-principal(q7));
        let rotation = target.rotation() * tip_from_wrist.rotation();
        let reach = *target * (tip_from_wrist * self.wrist) - self.shoulder.centre;
        let p = rotation.inverse() * reach;
        for bend in self.elbow.bends(reach.norm(), elbow, S::EPSILON).regular {
            let bend = fourth.round_to_bound(bend);
            let r = self.elbow.wrist_reach(bend);
            for branch in self.wrists(p, r, wrist) {
                let Some((q5, q6)) = self.representative(branch, rotation, bend, shoulder, wrist)
                else {
                    continue;
                };
                let pair =
                    So3::from_axis_angle(self.fifth, q5) * So3::from_axis_angle(self.sixth, q6);
                let Some(q4) = self.elbow.verify_bend(bend, r, pair * p, elbow) else {
                    continue;
                };
                let turn = So3::from_axis_angle(self.elbow.hinge, q4);
                let remaining = rotation * (turn * pair).inverse();
                let decomposition = self.shoulder.decompose(remaining);
                // A single branch may represent a whole family at a pole.
                // Regular pairs go to admit() for the endpoint correction.
                let limits = if decomposition.is_single() { shoulder } else { [free; 3] };
                for Vector([q1, q2, q3]) in decomposition.angles(limits) {
                    let q = Vector([q1, q2, q3, q4, q5, q6, q7]);
                    if let Some(solution) = self.admit(target, q, &bounds) {
                        roots.push(solution);
                    }
                }
            }
        }
        roots
    }

    /// Lift regular roots into the joint intervals. A near-singular inverse can
    /// amplify a few ulps in the pose beyond the angular rounding budget. Fix a
    /// nearby endpoint and remove the induced first-order residual on free axes,
    /// then require both exact limits and the original Cartesian error bounds.
    fn admit(
        &self,
        target: &Se3<S>,
        mut q: Vector<S, 7>,
        limits: &[Limit<S>; 7],
    ) -> Option<Vector<S, 7>> {
        let mut fixed = Vector::unit(6);
        let mut at_edge = false;
        for i in 0..6 {
            let bound = limits[i];
            if let Some(angle) = bound.lift(q[i]) {
                q[i] = angle;
                if bound.lo == bound.hi {
                    fixed[i] = S::ONE;
                }
            } else {
                // A √ε angle correction has an O(ε) second-order remainder.
                let gap = |edge: S| wrap(principal(edge) - principal(q[i])).abs();
                q[i] = [bound.lo, bound.hi]
                    .into_iter()
                    .filter(|&edge| edge.is_finite() && gap(edge) <= tolerance::<S>())
                    .min_by(|&a, &b| gap(a).total_cmp(&gap(b)))?;
                fixed[i] = S::ONE;
                at_edge = true;
            }
        }
        if at_edge {
            q = self.correct_endpoint(target, q, fixed, limits)?;
        }
        // Even a gap inside the structural tolerance can move the tool by
        // more than roundoff when the wrist turns about the actual screw.
        let error = self.chain.forward(&q.map(principal)).inverse() * *target;
        (error.translation().norm() <= self.elbow.precision
            && error.rotation().angle() <= roundoff::<S>())
        .then_some(q)
    }

    /// `min ‖J_free δ − log(T(q)⁻¹ T*)‖²`. Unit diagonal entries on the
    /// omitted columns keep their increments zero without dynamic storage.
    fn correct_endpoint(
        &self,
        target: &Se3<S>,
        mut q: Vector<S, 7>,
        fixed: Vector<S, 7>,
        limits: &[Limit<S>; 7],
    ) -> Option<Vector<S, 7>> {
        let kinematics = self.chain.kinematics(&q.map(principal));
        let residual = (kinematics.pose().inverse() * *target).log();
        let body_jacobian = kinematics.body_jacobian();
        let j = Matrix::<S, 6, 7>::from_fn(|i, k| {
            if fixed[k] == S::ONE { S::ZERO } else { body_jacobian[i][k] }
        });
        let normal = Cholesky::try_new(j.transpose() * j + Matrix::diagonal(&fixed))?;
        let step = normal.solve(j.transpose() * residual);
        if !step.is_finite() {
            return None;
        }
        for i in 0..6 {
            if fixed[i] == S::ZERO {
                q[i] = limits[i].round_to_bound(q[i] + step[i]);
            }
            if !(limits[i].lo <= q[i] && q[i] <= limits[i].hi) {
                return None;
            }
        }
        Some(q)
    }

    /// A free wrist joint sweeps the remaining shoulder rotation through a circle.
    fn representative(
        &self,
        branch: Wrist<S>,
        rotation: So3<S>,
        bend: S,
        shoulder: [Limit<S>; 3],
        [fifth, sixth]: [Limit<S>; 2],
    ) -> Option<(S, S)> {
        let orbit = |axis, home| Orbit { ball: self.shoulder, axis, home, limits: shoulder };
        let turn = || So3::from_axis_angle(self.elbow.hinge, bend);
        match branch {
            Wrist::Fixed(q5, q6) => Some((q5, q6)),
            Wrist::FreeFifth(q6) => {
                let prefix = rotation * So3::from_axis_angle(self.sixth, -q6);
                let q5 = orbit(-(prefix * self.fifth), prefix * turn().inverse())
                    .representative(fifth)?;
                Some((q5, q6))
            }
            Wrist::FreeSixth(q5) => {
                let prefix = turn() * So3::from_axis_angle(self.fifth, q5);
                let q6 = orbit(-(rotation * self.sixth), rotation * prefix.inverse())
                    .representative(sixth)?;
                Some((q5, q6))
            }
        }
    }

    /// SP2, `R₅⁻¹ r = R₆ p = X`. In the two circle planes, `X` has coordinates
    /// `(u, h)` and `(v, h)` with the common ordinate along `k₅ × k₆`.
    fn wrists(
        &self,
        p: Vec3<S>,
        r: Vec3<S>,
        [fifth, sixth]: [Limit<S>; 2],
    ) -> Solutions<Wrist<S>, 2> {
        let mut pairs = Solutions::new(Fit::Exact);
        let (a, b) = (self.fifth, self.sixth);
        let (ra, rb) = (a.cross(&r), b.cross(&p));
        let (radius_a, radius_b) = (ra.norm(), rb.norm());
        if fifth.lo == fifth.hi && sixth.lo == sixth.hi {
            pairs.push(Wrist::Fixed(fifth.lo, sixth.lo));
        } else if radius_a <= self.elbow.precision {
            if let Some(q6) = sixth.lift(rotate_onto(b, rb, b.cross(&r)).0) {
                pairs.push(Wrist::FreeFifth(q6));
            }
        } else if radius_b <= self.elbow.precision {
            if let Some(q5) = fifth.lift(rotate_onto(a, a.cross(&p), ra).0) {
                pairs.push(Wrist::FreeSixth(q5));
            }
        } else if fifth.lo == fifth.hi {
            let u = rotate(a, -fifth.lo, r);
            let q6 = rotate_onto(b, rb, b.cross(&u)).0;
            pairs.push(Wrist::Fixed(fifth.lo, q6));
        } else if sixth.lo == sixth.hi {
            let u = rotate(b, sixth.lo, p);
            let q5 = rotate_onto(a, a.cross(&u), ra).0;
            pairs.push(Wrist::Fixed(q5, sixth.lo));
        } else {
            let cos = a.dot(&b);
            // Subtract the nearer of ±a before crossing. The products then
            // scale with sin θ even when both directions are oblique.
            let across = a.cross(&(b - a * S::ONE.copysign(cos)));
            let sin = across.norm();
            let normal = across * (S::ONE / sin);
            let (x, y) = (normal.cross(&a), normal.cross(&b));
            let (u, v) = wrist_coordinates((a.dot(&r), radius_a), (b.dot(&p), radius_b), sin, cos);
            // The smaller circle retains the height near a pole. As in the elbow
            // equation, round to tangency from the interior only within ε of the radius.
            // Exterior tangents are always checked against the full Cartesian vector.
            let (radius, chord) = if radius_a < radius_b { (radius_a, u) } else { (radius_b, v) };
            let gap = radius - chord.abs();
            let height = if gap <= S::EPSILON * radius {
                S::ZERO
            } else {
                (gap * (radius + chord.abs())).sqrt()
            };
            let alpha = normal.dot(&r).atan2(x.dot(&r));
            let beta = normal.dot(&p).atan2(y.dot(&p));
            for h in [height, -height] {
                let q5 = wrap(alpha - h.atan2(u));
                let q6 = wrap(h.atan2(v) - beta);
                pairs.push(Wrist::Fixed(q5, q6));
                if height == S::ZERO {
                    break;
                }
            }
        }
        pairs
    }
}

/// `hᵦ = cos θ hₐ + sin θ u` and `v = cos θ u − sin θ hₐ` in the two circle planes.
/// Solving both heights independently would amplify their rounding by `1/sin θ`.
fn wrist_coordinates<S: Scalar>((ha, ra): (S, S), (hb, rb): (S, S), sin: S, cos: S) -> (S, S) {
    let sign = S::ONE.copysign(cos);
    let heights = sign * ha + hb;
    if heights.abs() > ra + rb {
        // Near a pole the radii resolve u² − v² = rₐ² − rᵦ². Factor it
        // using the stable half-angle form of δ = u − sign(cos θ) v.
        let delta = heights * sin / (S::ONE + cos.abs());
        let sum = (ra - rb) * ((ra + rb) / delta);
        ((sum + delta) * S::HALF, sign * (sum - delta) * S::HALF)
    } else if ra < rb {
        let u = (hb - cos * ha) / sin;
        (u, cos * u - sin * ha)
    } else {
        let v = (cos * hb - ha) / sin;
        (cos * v + sin * hb, v)
    }
}

/// A circle shrinking to a point leaves its joint free.
#[derive(Clone, Copy)]
enum Wrist<S> {
    Fixed(S, S),
    FreeFifth(S),
    FreeSixth(S),
}
