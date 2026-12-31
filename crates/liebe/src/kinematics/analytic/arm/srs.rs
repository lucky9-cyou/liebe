//! A spherical shoulder, a revolute elbow and a spherical wrist.

use liebe_core::{LieGroup, Mat3, Scalar, Se3, So3, Vec3, Vector};

use super::super::subproblem::{principal, roundoff};
use super::{
    Axis, Chain, Fit, Solutions, StructureError, perpendicular, require, rotate, rotate_into_plane,
    rotate_onto, wrap,
};

/// Closed-form inverse kinematics for seven revolute joints with spherical shoulder and
/// wrist (SRS). The shoulder axes 1–3 meet at `s`, the wrist axes 5–7 meet at `w`, and
/// neither centre lies on the elbow axis. The two spherical triples may be nonorthogonal.
/// Arms with offset wrist axes such as the Franka Panda can use [`super::SevenOffset`].
///
/// For `G = target M⁻¹`, joint 4 alone determines the reach `‖G w − s‖`. For each of its
/// two possible angles, the shoulder rotation maps the bent arm onto the required reach
/// vector. This leaves one swivel `ψ` about the vector. The remaining rotation fixes the
/// wrist. Each spherical triple has up to two decompositions, giving `2 × 2 × 2` branches.
///
/// For `u = (G w − s) / ‖G w − s‖`, swivel is the azimuth of `u × k₄` with `k₄`
/// the moved elbow axis. In a planar arm this measures the arm plane with a consistent
/// sign through elbow extension. On arms that fold close to the hinge direction,
/// the cross product can vanish and change sign. For these arms the azimuth uses
/// the upper arm transported from the nearer hinge pole to `u` at every elbow angle.
/// The right-handed reference basis is `(x, u × x, u)`, where the shortest rotation
/// taking `e₃` to `u` carries `e₂` to `x`. For `u₃ < −½ − 64ε` the transport starts
/// at `−e₃` instead. This keeps a downward reach regular. The two charts can differ
/// by up to π at their seam. [`Self::psi`] chooses the chart from [`Chain::forward`]
/// when its reach agrees with the direct shoulder and elbow geometry.
/// A separately rounded target or a recovered joint vector can cross the seam
/// within a few ulps. Recompute the swivel after a chart change.
/// Coincident centres leave more than one degree of freedom and have no swivel in
/// this parametrization.
///
/// ```
/// use liebe::kinematics::{Chain, Screw, analytic::SevenSrs};
/// use liebe::{Se3, Vec3, Vector};
///
/// let (y, z) = (Vec3::unit(1), Vec3::unit(2));
/// let arm = Chain::new([
///     Screw::revolute(z, Vec3::zeros()), Screw::revolute(y, Vec3::zeros()),
///     Screw::revolute(z, Vec3::zeros()), Screw::revolute(y, z * 0.4),
///     Screw::revolute(z, z * 0.8), Screw::revolute(y, z * 0.8),
///     Screw::revolute(z, z * 0.8),
/// ], Se3::from_translation(z * 0.9));
/// let solver = SevenSrs::new(&arm).unwrap();
/// let q = Vector([0.2_f64, -0.6, 0.1, 1.0, -0.5, 0.4, 0.2]);
/// let target = arm.forward(&q);
/// let psi = solver.psi(&q).unwrap();
/// let solutions = solver.solve(&target, psi);
/// assert!(solutions.iter().any(|joint| (Vector(joint) - q).norm() < 1e-12));
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SevenSrs<S: Scalar> {
    shoulder: Ball<S>,
    wrist: Ball<S>,
    elbow: Elbow<S>,
    chain: Chain<S, 7>,
}

impl<S: Scalar> SevenSrs<S> {
    /// Detects the spherical centres and the two nonzero lever arms about joint 4.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError`] for non-revolute joints, parallel neighbours within either
    /// triple, missing common centres or a degenerate elbow.
    pub fn new(chain: &Chain<S, 7>) -> Result<Self, StructureError> {
        let [a, b, c, hinge, d, e, f] = revolute_axes(chain)?;
        let shoulder = Ball::new([a, b, c], 0)?;
        let wrist = Ball::new([d, e, f], 4)?;
        let elbow = Elbow::new(hinge, shoulder.centre, wrist.centre)?;
        Ok(Self { shoulder, wrist, elbow, chain: *chain })
    }

    /// The signed elbow azimuth in `[−π, π]`, or `None` for coincident centres or nonfinite joints.
    pub fn psi(&self, q: &Vector<S, 7>) -> Option<S> {
        if !q.is_finite() {
            return None;
        }
        let reach = self.elbow.reach(q[3]);
        if reach.norm() <= self.elbow.precision {
            return None;
        }
        let shoulder = self.shoulder.product([q[0], q[1], q[2]]);
        let u = reach.normalized();
        let axis = shoulder * u;
        // Match the inverse solve's rounded reach at chart boundaries. Very
        // large turns can corrupt the screw exponential even if it stays
        // finite. The hinge geometry uses only sines and cosines of angles.
        let (_, displacement) = self.target_geometry(&self.chain.forward(q));
        let direct = shoulder * reach;
        let chart = if (displacement - direct).norm() <= self.elbow.precision {
            displacement
        } else {
            direct
        };
        let x = meridian(axis, chart);
        let direction = shoulder * self.elbow.reference(u);
        let psi = axis.cross(&x).dot(&direction).atan2(x.dot(&direction));
        psi.is_finite().then_some(psi)
    }

    /// Up to eight exact configurations at swivel `psi`, in radians, ignoring joint limits.
    ///
    /// The set is empty for an unreachable pose or undefined swivel. At a spherical
    /// singularity one representative of each continuous family is returned.
    /// Elbow bends merge within relative distance `8ε` of either reach
    /// extremum. Outside this band they can still be close, since their
    /// separation grows with the square root of the gap.
    pub fn solve(&self, target: &Se3<S>, psi: S) -> Solutions<[S; 7], 8> {
        let infinity = Vector([S::lit(f64::INFINITY); 7]);
        self.solve_with_limits(target, psi, (-infinity, infinity))
    }

    /// Exact configurations at swivel `psi` in the closed joint intervals `limits`.
    ///
    /// Pass [`Chain::limits`] to use a chain's limits. One admissible representative per
    /// branch is selected modulo full turns, including at a spherical singularity.
    /// A joint interval shorter than one full turn keeps distinct numerical
    /// bends near an extremum. A joint limit can distinguish them even if an
    /// unbounded solve would report a double root. Locking all three shoulder
    /// or wrist angles fixes the elbow from a vector, including at full reach.
    /// If neither rounded bend fits the bounds, a double root is accepted
    /// only when it reproduces the reach within its roundoff budget.
    /// Near coincident centres or a spherical singularity, pose roundoff
    /// can perturb a joint angle by more than its allowed interval. A
    /// forward-generated target can then lose a feasible branch.
    pub fn solve_with_limits(
        &self,
        target: &Se3<S>,
        psi: S,
        limits: (Vector<S, 7>, Vector<S, 7>),
    ) -> Solutions<[S; 7], 8> {
        let mut roots = Solutions::new(Fit::Exact);
        if !psi.is_finite() {
            return roots;
        }
        let branches = self.branches(target, limits);
        for branch in branches.regular {
            branch.append(psi, &mut roots);
        }
        if roots.is_empty()
            && let Some(tangent) = branches.tangent
        {
            tangent.append(psi, &mut roots);
        }
        roots
    }

    /// Sorted, disjoint closed intervals in `[−π, π]` admitting at least one configuration
    /// within `limits`. An isolated feasible angle is a zero-width interval. The cut at
    /// `±π` splits wrapping intervals.
    ///
    /// Every joint-limit crossing and spherical branch endpoint solves a linear harmonic
    /// equation. The set of feasible branches is constant between successive roots, so a
    /// single test per interval suffices, regardless of its width. A limiting
    /// double root contributes its own crossings when floating-point reach
    /// cannot distinguish it from the two regular branches.
    pub fn feasible_psi(
        &self,
        target: &Se3<S>,
        limits: (Vector<S, 7>, Vector<S, 7>),
    ) -> Solutions<(S, S), MAX_CUTS> {
        let branches = self.branches(target, limits);
        let mut cuts = Cuts::new();
        for branch in branches.iter() {
            branch.shoulder.boundaries(&mut cuts);
            branch.wrist.boundaries(&mut cuts);
        }
        let feasible = |psi| {
            branches.iter().any(|branch| {
                let (left, right) = branch.angles(psi);
                !left.is_empty() && !right.is_empty()
            })
        };
        let cuts = cuts.sorted();
        let mut intervals = Solutions::new(Fit::Exact);
        let mut start = None;
        for (i, &psi) in cuts.iter().enumerate() {
            let inside =
                cuts.get(i + 1).map(|&next| (psi + next) * S::HALF).filter(|&mid| feasible(mid));
            match (start, inside) {
                (None, Some(mid)) => start = Some(endpoint(psi, mid, feasible)),
                (Some(lo), None) => {
                    let mid = (cuts[i - 1] + psi) * S::HALF;
                    intervals.push((lo, endpoint(psi, mid, feasible)));
                    start = None;
                }
                (None, None) if feasible(psi) => intervals.push((psi, psi)),
                _ => {}
            }
        }
        intervals
    }

    /// The rotation of `G = target M⁻¹` and the reach `G w − s`.
    fn target_geometry(&self, target: &Se3<S>) -> (So3<S>, Vec3<S>) {
        // Form the short tool offset first. Applying G directly to the full
        // wrist centre can cancel two long rotated vectors at extension.
        let tool_from_base = self.chain.home().inverse();
        let wrist_in_tool = tool_from_base * self.wrist.centre;
        let rotation = target.rotation() * tool_from_base.rotation();
        let reach = target.translation() - self.shoulder.centre + target.rotation() * wrist_in_tool;
        (rotation, reach)
    }

    /// `Q(ψ) = R(u, ψ)Q₀` and `P(ψ) = R₄⁻¹ Q(ψ)⁻¹ R_G`.
    fn branches(
        &self,
        target: &Se3<S>,
        limits: (Vector<S, 7>, Vector<S, 7>),
    ) -> Candidates<Branch<S>> {
        let mut branches = Candidates::new();
        let (rotation, direction) = self.target_geometry(target);
        let bound = |i| Limit { lo: limits.0[i], hi: limits.1[i] };
        let shoulder_limits = [0, 1, 2].map(bound);
        let wrist_limits = [4, 5, 6].map(bound);
        let distance = direction.norm();
        if !distance.is_finite() || distance <= self.elbow.precision {
            return branches;
        }
        let fixed_shoulder = locked(shoulder_limits).map(|q| self.shoulder.product(q));
        let fixed_arm = locked(wrist_limits).map(|q| rotation * self.wrist.product(q).inverse());
        // A locked triple gives the reach in the frame before or after the
        // elbow. SP1 then remains regular where the length equation is tangent.
        let elbow = self.elbow;
        let bends = if let Some(shoulder) = fixed_shoulder {
            let lower = shoulder.inverse() * direction - elbow.upper;
            elbow.bend_from_vector(elbow.lower, lower, bound(3))
        } else if let Some(arm) = fixed_arm {
            let upper = arm.inverse() * direction - elbow.lower;
            elbow.bend_from_vector(upper, elbow.upper, bound(3))
        } else {
            // A joint limit can distinguish two otherwise coincident bends.
            let full_turns = (0..7).all(|i| limits.1[i] - limits.0[i] >= S::TWO * S::PI);
            let resolution = if full_turns { S::lit(8.0) * S::EPSILON } else { S::ZERO };
            elbow.bends(distance, bound(3), resolution)
        };
        let branch = |q4| {
            let turn = So3::from_axis_angle(elbow.hinge, q4);
            let reach = elbow.reach(q4);
            if reach.norm() <= elbow.precision {
                return None;
            }
            let local = reach.normalized();
            // Normalizing a short reach near a fold loses its direction.
            let prescribed = fixed_shoulder.or_else(|| fixed_arm.map(|arm| arm * turn.inverse()));
            let u = if let Some(shoulder) = prescribed {
                let residual = (shoulder * reach - direction).norm();
                if !residual.is_finite() || residual > elbow.precision {
                    return None;
                }
                shoulder * local
            } else {
                direction.normalized()
            };
            let frame = |z: Vec3<S>, x: Vec3<S>| Mat3::from_columns(&x, &z.cross(&x), &z);
            let shoulder = So3::from_matrix(
                &(frame(u, meridian(u, direction))
                    * frame(local, self.elbow.reference(local)).transpose()),
            );
            let inverse = (shoulder * turn).inverse();
            Some(Branch {
                shoulder: Orbit {
                    ball: self.shoulder,
                    axis: u,
                    home: shoulder,
                    limits: shoulder_limits,
                },
                q4,
                wrist: Orbit {
                    ball: self.wrist,
                    axis: -(inverse * u),
                    home: inverse * rotation,
                    limits: wrist_limits,
                },
            })
        };
        for q4 in bends.regular {
            if let Some(solution) = branch(q4) {
                branches.regular.push(solution);
            }
        }
        branches.tangent = bends.tangent.and_then(branch);
        branches
    }
}

/// Seven finite unit revolute axes in product order.
pub(super) fn revolute_axes<S: Scalar>(
    chain: &Chain<S, 7>,
) -> Result<[Axis<S>; 7], StructureError> {
    let screws = chain.screws();
    let axis = |i: usize| Axis::of(&screws[i], i);
    Ok([axis(0)?, axis(1)?, axis(2)?, axis(3)?, axis(4)?, axis(5)?, axis(6)?])
}

/// Both seven-axis families have the same reach equation about joint four.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Elbow<S: Scalar> {
    pub(super) hinge: Vec3<S>,
    upper: Vec3<S>,
    lower: Vec3<S>,
    pub(super) precision: S,
}

impl<S: Scalar> Elbow<S> {
    pub(super) fn new(
        axis: Axis<S>,
        shoulder: Vec3<S>,
        wrist: Vec3<S>,
    ) -> Result<Self, StructureError> {
        require(
            !axis.passes_through(shoulder) && !axis.passes_through(wrist),
            StructureError::DegenerateElbow,
        )?;
        let pivot = axis.o + axis.k * axis.k.dot(&(shoulder - axis.o));
        Ok(Self {
            hinge: axis.k,
            upper: pivot - shoulder,
            lower: wrist - pivot,
            // A reach assembled from two centres and FK accumulates a few dozen ulps.
            precision: roundoff::<S>() * (S::ONE + shoulder.norm() + wrist.norm()),
        })
    }

    /// The reach vector before the shoulder turns.
    pub(super) fn reach(&self, q4: S) -> Vec3<S> {
        self.upper + rotate(self.hinge, q4, self.lower)
    }

    /// `R₄⁻¹ (upper + R₄ lower)`, the same reach expressed just after the elbow.
    pub(super) fn wrist_reach(&self, q4: S) -> Vec3<S> {
        rotate(self.hinge, -q4, self.upper) + self.lower
    }

    /// Check the full reach vector, recovering the elbow by SP1 when a tangent wrist
    /// supplies a more accurate direction than reach inversion near full extension.
    pub(super) fn verify_bend(
        &self,
        bend: S,
        nominal: Vec3<S>,
        direction: Vec3<S>,
        limit: Limit<S>,
    ) -> Option<S> {
        if (direction - nominal).norm() <= self.precision {
            return Some(bend);
        }
        // The correction must stay on this side of the elbow's reach extremum.
        let side = |r: Vec3<S>| self.hinge.dot(&(r - self.lower).cross(&self.upper));
        if side(nominal) * side(direction) < S::ZERO {
            return None;
        }
        let q4 = limit.lift(rotate_onto(self.hinge, direction - self.lower, self.upper).0)?;
        ((direction - self.wrist_reach(q4)).norm() <= self.precision).then_some(q4)
    }

    /// A smooth elbow reference over one full turn of this arm.
    fn reference(&self, u: Vec3<S>) -> Vec3<S> {
        let k = self.hinge;
        let height = k.dot(&self.lower);
        let radius = (self.lower - k * height).norm();
        // Choose by geometry, never by the current bend. A transverse reach
        // of at least |height| bounds ‖u × k‖ below by 1/√2 at every bend.
        // Unresolvable heights are smaller than half the shortest valid reach.
        if height.abs() <= self.precision * S::HALF
            || height.abs() < (self.upper.norm() - radius).abs()
        {
            return u.cross(&k).normalized();
        }
        let pole = k * S::ONE.copysign(height);
        let upper = k.cross(&self.upper).cross(&k).normalized();
        transport(upper, pole, u)
    }

    /// `R₄ from = to`. The full reach residual is checked in the base frame.
    fn bend_from_vector(&self, from: Vec3<S>, to: Vec3<S>, limit: Limit<S>) -> Candidates<S> {
        let mut bends = Candidates::new();
        if limit.lo == limit.hi && limit.lo.is_finite() {
            bends.regular.push(limit.lo);
        } else if let Some(q4) = limit.lift(rotate_onto(self.hinge, from, to).0) {
            bends.regular.push(q4);
        }
        bends
    }

    /// SP3 written in half angles, so nearly folded arms retain the small reach directly.
    pub(super) fn bends(&self, distance: S, limit: Limit<S>, resolution: S) -> Candidates<S> {
        let k = self.hinge;
        let height = k.dot(&self.lower);
        let radius = self.lower - k * height;
        let (a, b) = (self.upper.norm(), radius.norm());
        let min = ((a - b).squared() + height.squared()).sqrt();
        let max = ((a + b).squared() + height.squared()).sqrt();
        let precision = self.precision;
        if !distance.is_finite()
            || distance <= precision
            || distance < min - precision
            || distance > max + precision
        {
            return Candidates::new();
        }
        let phase = rotate_onto(k, radius, self.upper).0;
        // Two point actions and a norm can lose several ulps of reach.
        // A double root then splits by O(√ε) even at a straight elbow.
        let spread = if max - distance <= resolution * max {
            S::ZERO
        } else if distance - min <= resolution * min {
            S::PI
        } else {
            let sin = ((max - distance) * (max + distance)).sqrt();
            let cos = ((distance - min) * (distance + min)).sqrt();
            S::TWO * sin.atan2(cos)
        };
        let mut bends = Candidates::new();
        for bend in [wrap(phase + spread), wrap(phase - spread)] {
            if let Some(q4) = limit.lift(bend) {
                bends.regular.push(q4);
            }
            if spread == S::ZERO || spread == S::PI {
                break;
            }
        }
        let fits = |q: S| q.is_finite() && (self.reach(q).norm() - distance).abs() <= precision;
        // A single bound on the shoulder or wrist can reject both rounded
        // bends but admit the tangent configuration. Check the same reach
        // residual as at a locked elbow before retaining that representative.
        if resolution == S::ZERO && spread != S::ZERO && spread != S::PI {
            let extremum =
                if max - distance < distance - min { phase } else { wrap(phase + S::PI) };
            bends.tangent = limit.lift(extremum).filter(|&q4| fits(q4));
        }
        // Rounding at a double root can move both bends out of the box.
        // When reach cannot distinguish the endpoints, the midpoint minimizes
        // the worst angular error. Check it in reach space as well.
        if bends.regular.is_empty() && limit.lo <= limit.hi {
            if fits(limit.lo) {
                let mid = limit.lo + (limit.hi - limit.lo) * S::HALF;
                bends.regular.push(if fits(limit.hi) && fits(mid) { mid } else { limit.lo });
            } else if fits(limit.hi) {
                bends.regular.push(limit.hi);
            }
        }
        bends
    }
}

/// Shortest-arc transport of `e₂` from `s e₃` to `u`.
///
/// The north chart winds twice around the south pole. Switching to the south
/// chart bounds the reciprocal below two up to rounding. Give the common
/// 120° inclination a roundoff band so both FK and IK choose the north chart.
fn meridian<S: Scalar>(u: Vec3<S>, reach: Vec3<S>) -> Vec3<S> {
    let cos_inclination = reach[2] / reach.norm();
    let pole = if cos_inclination < -S::HALF - roundoff::<S>() { -S::ONE } else { S::ONE };
    transport(Vec3::unit(1), Vec3::unit(2) * pole, u)
}

/// Rotate `x ⟂ pole` along the shortest arc from `pole` to `u`.
fn transport<S: Scalar>(x: Vec3<S>, pole: Vec3<S>, u: Vec3<S>) -> Vec3<S> {
    x - (pole + u) * (x.dot(&u) / (S::ONE + pole.dot(&u)))
}

/// A spherical joint, with axis directions in product order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Ball<S: Scalar> {
    pub(super) centre: Vec3<S>,
    axes: [Vec3<S>; 3],
}

impl<S: Scalar> Ball<S> {
    pub(super) fn new(
        [first, middle, last]: [Axis<S>; 3],
        i: usize,
    ) -> Result<Self, StructureError> {
        require(!first.parallel(&middle), StructureError::Parallel(i, i + 1))?;
        require(!middle.parallel(&last), StructureError::Parallel(i + 1, i + 2))?;
        let centre = first.meet(&middle).ok_or(StructureError::NotIntersecting(i, i + 1))?;
        require(last.passes_through(centre), StructureError::NotIntersecting(i + 1, i + 2))?;
        Ok(Self { centre, axes: [first.k, middle.k, last.k] })
    }

    fn product(&self, [alpha, beta, gamma]: [S; 3]) -> So3<S> {
        let [a, b, c] = self.axes;
        So3::from_axis_angle(a, alpha)
            * So3::from_axis_angle(b, beta)
            * So3::from_axis_angle(c, gamma)
    }

    /// `R(a,α) R(b,β) R(c,γ) = R` by SP4 on `aᵀR c`, then SP1 twice.
    pub(super) fn angles(&self, rotation: So3<S>, limits: [Limit<S>; 3]) -> Triples<S> {
        let mut triples = Solutions::new(Fit::Exact);
        let [a, b, c] = self.axes;
        if let Some(joints) = locked(limits) {
            if (rotation.inverse() * self.product(joints)).angle() <= roundoff::<S>() {
                triples.push(joints);
            }
            return triples;
        }
        let direction = rotation * c;
        let d = a.dot(&direction);
        let (offset, radius, phase) = self.harmonic();
        let cosine = d - offset;
        if cosine.abs() > radius + roundoff::<S>() {
            return triples;
        }
        // Evaluate radius² − cosine² via ‖a × Rc‖² instead of subtracting
        // 1 − d². Near a pole the subtraction loses the middle angle.
        let sign = S::ONE.copysign(d);
        let across = a.cross(&direction);
        let gap = a.dot(&b) - sign * b.dot(&c);
        let sine2 = across.norm_squared() * (S::ONE - S::TWO * sign * offset / (S::ONE + d.abs()))
            - gap.squared();
        let sine = if sine2 < S::ZERO { S::ZERO } else { sine2.sqrt() };
        let spread = sine.atan2(cosine);
        for beta in [wrap(phase + spread), wrap(phase - spread)] {
            if let Some(q2) = limits[1].lift(beta)
                && let Some((q1, q3)) = self.outer(rotation, beta, across, sign, limits)
            {
                triples.push([q1, q2, q3]);
            }
            if sine <= roundoff::<S>() * radius || across.norm() <= roundoff::<S>() {
                break;
            }
        }
        triples
    }

    /// Solve `R(a,α) R(b,β) c = R c` in the transverse plane, then peel off both turns.
    fn outer(
        &self,
        rotation: So3<S>,
        beta: S,
        across: Vec3<S>,
        sign: S,
        limits: [Limit<S>; 3],
    ) -> Option<(S, S)> {
        let [a, b, c] = self.axes;
        let [first, _, last] = limits;
        let turn = So3::from_axis_angle(b, beta);
        let rotated = a.cross(&(turn * c));
        // A height match alone cannot distinguish nearby directions at a pole.
        if (rotated.norm() - across.norm()).abs() > roundoff::<S>() {
            return None;
        }
        if across.norm() <= roundoff::<S>() {
            // At a pole only α + sign γ is observable. If zero is excluded,
            // at least one endpoint of the two allowed arcs is feasible.
            let probe = perpendicular(a);
            let phase = rotate_onto(a, probe, rotation * turn.inverse() * probe).0;
            let candidates = [
                S::ZERO,
                principal(first.lo),
                principal(first.hi),
                wrap(phase - sign * principal(last.lo)),
                wrap(phase - sign * principal(last.hi)),
            ];
            return candidates.into_iter().find_map(|alpha| {
                Some((first.lift(alpha)?, last.lift(wrap(sign * (phase - alpha)))?))
            });
        }
        let alpha = rotate_onto(a, rotated, across).0;
        let residual = (So3::from_axis_angle(a, alpha) * turn).inverse() * rotation;
        let probe = perpendicular(c);
        let gamma = rotate_onto(c, probe, residual * probe).0;
        Some((first.lift(alpha)?, last.lift(gamma)?))
    }

    /// `aᵀR c = aᵀR(b,β)c = offset + radius cos(β − phase)`.
    fn harmonic(&self) -> (S, S, S) {
        let [a, b, c] = self.axes;
        let (x, y) = (b.cross(&a).dot(&b.cross(&c)), a.dot(&b.cross(&c)));
        (a.dot(&b) * b.dot(&c), (x.squared() + y.squared()).sqrt(), y.atan2(x))
    }
}

type Triples<S> = Solutions<[S; 3], 2>;

/// Two regular elbow bends and the double root used only if neither fits.
#[derive(Clone, Copy)]
pub(super) struct Candidates<T> {
    /// Branches admitted by the reach equation and the elbow interval.
    pub(super) regular: Solutions<T, 2>,
    tangent: Option<T>,
}

impl<T: Copy> Candidates<T> {
    const fn new() -> Self {
        Self { regular: Solutions::new(Fit::Exact), tangent: None }
    }

    fn iter(&self) -> impl Iterator<Item = T> + '_ {
        self.regular.iter().chain(self.tangent)
    }
}

#[derive(Clone, Copy)]
struct Branch<S: Scalar> {
    shoulder: Orbit<S>,
    q4: S,
    wrist: Orbit<S>,
}

impl<S: Scalar> Branch<S> {
    fn append(&self, psi: S, roots: &mut Solutions<[S; 7], 8>) {
        let (left, right) = self.angles(psi);
        for [q1, q2, q3] in left {
            for [q5, q6, q7] in right {
                roots.push([q1, q2, q3, self.q4, q5, q6, q7]);
            }
        }
    }

    fn angles(&self, psi: S) -> (Triples<S>, Triples<S>) {
        (self.shoulder.angles(psi), self.wrist.angles(psi))
    }
}

#[derive(Clone, Copy)]
pub(super) struct Limit<S> {
    pub(super) lo: S,
    pub(super) hi: S,
}

impl<S: Scalar> Limit<S> {
    /// Round to a nearby endpoint before another joint amplifies the last few ulps.
    pub(super) fn round_to_bound(self, angle: S) -> S {
        if (angle - self.lo).abs() <= roundoff::<S>() {
            self.lo
        } else if (angle - self.hi).abs() <= roundoff::<S>() {
            self.hi
        } else {
            angle
        }
    }

    /// One representative of `angle + 2πℤ` in this interval, allowing rounding at the ends.
    pub(super) fn lift(self, angle: S) -> Option<S> {
        if !angle.is_finite() || self.lo.is_nan() || self.hi.is_nan() || self.hi < self.lo {
            return None;
        }
        if self.lo <= angle && angle <= self.hi {
            return Some(angle);
        }
        let lower = angle < self.lo;
        let edge = if lower { self.lo } else { self.hi };
        let gap = wrap(angle - principal(edge));
        if gap.abs() <= roundoff::<S>() {
            return Some(edge);
        }
        let lifted = if lower && gap < S::ZERO {
            edge + gap + S::TWO * S::PI
        } else if !lower && gap > S::ZERO {
            edge + gap - S::TWO * S::PI
        } else {
            edge + gap
        };
        let candidate = self.round_to_bound(lifted);
        // At very large angles the spacing between floats can exceed the
        // requested correction. Only return a representable equivalent angle.
        (self.lo <= candidate
            && candidate <= self.hi
            && wrap(principal(candidate) - angle).abs() <= roundoff::<S>())
        .then_some(candidate)
    }
}

/// A spherical triple realizing `R(axis, ψ) home`.
#[derive(Clone, Copy)]
pub(super) struct Orbit<S: Scalar> {
    pub(super) ball: Ball<S>,
    pub(super) axis: Vec3<S>,
    pub(super) home: So3<S>,
    pub(super) limits: [Limit<S>; 3],
}

/// A locked spherical joint has a known rotation even at an Euler pole.
fn locked<S: Scalar>(limits: [Limit<S>; 3]) -> Option<[S; 3]> {
    limits.iter().all(|l| l.lo.is_finite() && l.lo == l.hi).then(|| limits.map(|l| l.lo))
}

impl<S: Scalar> Orbit<S> {
    fn angles(&self, psi: S) -> Triples<S> {
        self.ball.angles(So3::from_axis_angle(self.axis, psi) * self.home, self.limits)
    }

    /// One feasible point on a free wrist joint's orbit. The spherical shoulder can
    /// change feasibility only at its branch endpoints or a joint bound.
    pub(super) fn representative(&self, limit: Limit<S>) -> Option<S> {
        let feasible = |psi| limit.lift(psi).filter(|&q| !self.angles(q).is_empty());
        if let Some(neutral) = feasible(S::ZERO) {
            return Some(neutral);
        }
        let mut cuts = Cuts::new();
        self.boundaries(&mut cuts);
        cuts.push(principal(limit.lo));
        cuts.push(principal(limit.hi));
        let cuts = cuts.sorted();
        for (i, &psi) in cuts.iter().enumerate() {
            if let Some(q) = feasible(psi) {
                return Some(q);
            }
            if let Some(&next) = cuts.get(i + 1)
                && let Some(q) = feasible((psi + next) * S::HALF)
            {
                return Some(q);
            }
        }
        None
    }

    /// Fixing an outer angle leaves two rotations, hence one height condition.
    /// Fixing the middle angle gives that same SP4 condition as decomposition.
    fn boundaries(&self, cuts: &mut Cuts<S>) {
        if let Some(joints) = locked(self.limits) {
            let probe = perpendicular(self.axis);
            let turn = self.ball.product(joints) * self.home.inverse();
            cuts.push(rotate_onto(self.axis, probe, turn * probe).0);
            return;
        }
        let [a, b, c] = self.ball.axes;
        let [first, middle, last] = self.limits;
        let direction = self.home * c;
        for alpha in [first.lo, first.hi] {
            if alpha.is_finite() {
                cuts.crossings(rotate(a, alpha, b), self.axis, direction, b.dot(&c));
            }
        }
        for gamma in [last.lo, last.hi] {
            if gamma.is_finite() {
                cuts.crossings(a, self.axis, self.home * rotate(c, -gamma, b), a.dot(&b));
            }
        }
        for beta in [middle.lo, middle.hi] {
            if beta.is_finite() {
                cuts.crossings(a, self.axis, direction, a.dot(&rotate(b, beta, c)));
            }
        }
        let (offset, radius, phase) = self.ball.harmonic();
        for extremum in [offset - radius, offset + radius] {
            cuts.crossings(a, self.axis, direction, extremum);
        }

        // If every swivel is a pole, the height equations are constant. The only
        // boundaries left are sums or differences of the two outer limits.
        if a.cross(&self.axis).norm() <= roundoff::<S>()
            && a.cross(&direction).norm() <= roundoff::<S>()
        {
            let beta = if a.dot(&direction) > S::ZERO { phase } else { wrap(phase + S::PI) };
            let probe = perpendicular(c);
            for alpha in [first.lo, first.hi] {
                for gamma in [last.lo, last.hi] {
                    if alpha.is_finite() && gamma.is_finite() {
                        let end = self.ball.product([alpha, beta, gamma]);
                        cuts.push(rotate_onto(self.axis, self.home * probe, end * probe).0);
                    }
                }
            }
        }
    }
}

/// Two bends and one limiting tangent, each with two spherical triples.
/// Each triple has eight height equations (two roots plus tangency) and
/// four limit pairs at a pole. The swivel domain adds two cut ends.
const MAX_CUTS: usize = 3 * 2 * (8 * 3 + 4) + 2;

struct Cuts<S> {
    angles: [S; MAX_CUTS],
    len: usize,
}

impl<S: Scalar> Cuts<S> {
    fn new() -> Self {
        let mut cuts = Self { angles: [S::ZERO; MAX_CUTS], len: 0 };
        cuts.push(-S::PI);
        cuts.push(S::PI);
        cuts
    }

    fn push(&mut self, psi: S) {
        if psi.is_finite() {
            self.angles[self.len] = psi;
            self.len += 1;
        }
    }

    /// `hᵀ R(k, ψ) p = d`. The transverse projections isolate small circles from
    /// constant offsets. A tangent contact may exist at one isolated angle only.
    fn crossings(&mut self, h: Vec3<S>, k: Vec3<S>, p: Vec3<S>, d: S) {
        let height = h.dot(&k) * p.dot(&k);
        let (x, y) = (k.cross(&h), k.cross(&p));
        let radius = x.norm() * y.norm();
        if radius <= roundoff::<S>() {
            return;
        }
        let gap = d - height;
        if (gap.abs() - radius).abs() <= roundoff::<S>() {
            self.push(rotate_onto(k, y, x * S::ONE.copysign(gap)).0);
        }
        let roots = rotate_into_plane(x.normalized(), k, y.normalized(), gap / radius);
        if roots.fit() == Fit::Exact {
            for psi in roots {
                self.push(psi);
            }
        }
    }

    fn sorted(&mut self) -> &[S] {
        let angles = &mut self.angles[..self.len];
        angles.sort_unstable_by(|x, y| x.to_f64().total_cmp(&y.to_f64()));
        let mut count = 1;
        for i in 1..angles.len() {
            if angles[i] - angles[count - 1] > roundoff::<S>() {
                angles[count] = angles[i];
                count += 1;
            }
        }
        angles[count - 1] = S::PI;
        &angles[..count]
    }
}

/// An analytic crossing can round to the wrong side of a joint bound, especially
/// at a spherical singularity. Keep the nearest feasible representative inside
/// the known feasible cell. Isolated crossings are tested separately.
fn endpoint<S: Scalar>(mut edge: S, mut inside: S, feasible: impl Fn(S) -> bool) -> S {
    if feasible(edge) {
        return edge;
    }
    // 64 halvings exceed the mantissa width of both supported scalars.
    for _ in 0..64 {
        let mid = (edge + inside) * S::HALF;
        if mid == edge || mid == inside {
            break;
        }
        if feasible(mid) {
            inside = mid;
        } else {
            edge = mid;
        }
    }
    inside
}
