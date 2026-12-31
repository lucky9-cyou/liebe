//! A spherical shoulder, a revolute elbow and a spherical wrist.

mod intervals;

pub use intervals::{Interval, Intervals};
use liebe_core::{LieGroup, Mat3, Scalar, Se3, So3, Vec3, Vector};

use super::super::subproblem::{principal, roundoff};
use super::{
    Axis, Chain, Fit, Solutions, StructureError, require, rotate, rotate_into_plane, rotate_onto,
    wrap,
};
use crate::kinematics::valid_joint_limits;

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
/// // Forward sweep and angular decomposition away from singularities.
/// let tolerance = 256.0 * f64::EPSILON * q.norm();
/// assert!(solutions.iter().any(|joint| (joint - q).norm() < tolerance));
/// let margin = Vector([0.1; 7]);
/// let intervals = solver.feasible_psi(&target, (q - margin, q + margin));
/// assert!(intervals.iter().any(|interval| interval.contains(psi)));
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
        let shoulder = self.shoulder.product(q.segment(0));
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
    pub fn solve(&self, target: &Se3<S>, psi: S) -> Solutions<Vector<S, 7>, 8> {
        let infinity = Vector([S::INFINITY; 7]);
        self.solve_with_limits(target, psi, (-infinity, infinity))
    }

    /// Exact configurations at swivel `psi` in the closed joint intervals `limits`.
    ///
    /// Pass [`Chain::limits`] to use a chain's limits. One admissible representative per
    /// branch is selected modulo full turns, including at a spherical singularity.
    /// If the nearest turn misses the `64ε` phase budget, later turns can
    /// still fit. At very large stops the entire interval may lack a
    /// representable angle within budget. Phase comparisons at the threshold
    /// depend on rounding in the trigonometric functions.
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
    ) -> Solutions<Vector<S, 7>, 8> {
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
    /// At very large stops, gaps in representable joint phases can interrupt
    /// a continuous interval between crossings. Check the desired swivel
    /// with [`Self::solve_with_limits`] in that case.
    pub fn feasible_psi(
        &self,
        target: &Se3<S>,
        limits: (Vector<S, 7>, Vector<S, 7>),
    ) -> Intervals<S> {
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
        Intervals::from_cuts(cuts.sorted(), feasible)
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
            let prescribed = fixed_shoulder.or_else(|| fixed_arm.map(|arm| arm * turn.inverse()));
            let (u, shoulder) = elbow.swivel_frame(q4, direction, prescribed)?;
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

    /// `Q₀ = [x, u × x, u] [x₀, u₀ × x₀, u₀]ᵀ` matches the reach at zero swivel.
    fn swivel_frame(
        &self,
        q4: S,
        direction: Vec3<S>,
        prescribed: Option<So3<S>>,
    ) -> Option<(Vec3<S>, So3<S>)> {
        let reach = self.reach(q4);
        if reach.norm() <= self.precision {
            return None;
        }
        let local = reach.normalized();
        // Normalizing a short measured reach near a fold loses its direction.
        // A locked triple provides a more accurate unit vector.
        let u = if let Some(shoulder) = prescribed {
            let residual = (shoulder * reach - direction).norm();
            if !residual.is_finite() || residual > self.precision {
                return None;
            }
            shoulder * local
        } else {
            direction.normalized()
        };
        let frame = |z: Vec3<S>, x: Vec3<S>| Mat3::from_columns(&x, &z.cross(&x), &z);
        let base = frame(u, meridian(u, direction));
        let arm = frame(local, self.reference(local));
        Some((u, So3::from_matrix(&(base * arm.transpose()))))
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
        if bends.regular.is_empty() && valid_joint_limits(limit.lo, limit.hi) {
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

    fn product(&self, Vector([alpha, beta, gamma]): Vec3<S>) -> So3<S> {
        let [a, b, c] = self.axes;
        So3::from_axis_angle(a, alpha)
            * So3::from_axis_angle(b, beta)
            * So3::from_axis_angle(c, gamma)
    }

    /// `aᵀR c = aᵀR(b,β)c` gives the middle turns by SP4.
    pub(super) fn decompose(&self, rotation: So3<S>) -> Decomposition<S> {
        let [a, b, c] = self.axes;
        let direction = rotation * c;
        let d = a.dot(&direction);
        let across = a.cross(&direction);
        let transverse2 = across.norm_squared();
        let transverse = transverse2.sqrt();
        let pole = Pole::classify(transverse, d);
        let mut turns = Solutions::new(Fit::Exact);
        let (offset, radius, phase) = self.harmonic();
        let cosine = d - offset;
        if cosine.abs() <= radius + roundoff::<S>() {
            let sine = self.half_chord(transverse2, d, offset);
            let spread = sine.atan2(cosine);
            for beta in [wrap(phase + spread), wrap(phase - spread)] {
                let turn = So3::from_axis_angle(b, beta);
                let rotated = a.cross(&(turn * c));
                // A height match alone cannot distinguish nearby directions at a pole.
                if (rotated.norm() - transverse).abs() <= roundoff::<S>() {
                    turns.push(MiddleTurn { beta, turn, rotated });
                }
                if matches!(pole, Pole::At(_)) || sine <= roundoff::<S>() * radius {
                    break;
                }
            }
        }
        Decomposition { ball: *self, rotation, across, pole, turns }
    }

    /// `√(radius² − (d − offset)²)` via `‖a × Rc‖²`. Subtracting `1 − d²`
    /// near a pole would lose the middle angle.
    fn half_chord(&self, transverse2: S, d: S, offset: S) -> S {
        let [a, b, c] = self.axes;
        let sign = S::ONE.copysign(d);
        let gap = a.dot(&b) - sign * b.dot(&c);
        let sine2 =
            transverse2 * (S::ONE - S::TWO * sign * offset / (S::ONE + d.abs())) - gap.squared();
        if sine2 < S::ZERO { S::ZERO } else { sine2.sqrt() }
    }

    /// `aᵀR c = aᵀR(b,β)c = offset + radius cos(β − phase)`.
    fn harmonic(&self) -> (S, S, S) {
        let [a, b, c] = self.axes;
        let (x, y) = (b.cross(&a).dot(&b.cross(&c)), a.dot(&b.cross(&c)));
        (a.dot(&b) * b.dot(&c), (x.squared() + y.squared()).sqrt(), y.atan2(x))
    }
}

type Triples<S> = Solutions<Vec3<S>, 2>;

/// At a pole `R c = sign · a` and the two outer turns are coupled.
#[derive(Clone, Copy)]
enum Pole<S> {
    At(S),
    Away,
}

impl<S: Scalar> Pole<S> {
    fn classify(transverse: S, height: S) -> Self {
        if transverse <= roundoff::<S>() { Self::At(S::ONE.copysign(height)) } else { Self::Away }
    }
}

#[derive(Clone, Copy)]
struct MiddleTurn<S: Scalar> {
    beta: S,
    turn: So3<S>,
    rotated: Vec3<S>,
}

/// The geometry of `R = R(a,α) R(b,β) R(c,γ)`, before imposing joint limits.
pub(super) struct Decomposition<S: Scalar> {
    ball: Ball<S>,
    rotation: So3<S>,
    across: Vec3<S>,
    pole: Pole<S>,
    turns: Solutions<MiddleTurn<S>, 2>,
}

impl<S: Scalar> Decomposition<S> {
    /// A pole or tangent leaves a single middle turn.
    pub(super) const fn is_single(&self) -> bool {
        self.turns.len() == 1
    }

    /// The spherical decompositions in the three closed joint intervals.
    pub(super) fn angles(&self, limits: [Limit<S>; 3]) -> Triples<S> {
        let mut triples = Solutions::new(Fit::Exact);
        if let Some(joints) = locked(limits) {
            if (self.rotation.inverse() * self.ball.product(joints)).angle() <= roundoff::<S>() {
                triples.push(joints);
            }
            return triples;
        }
        let [first, middle, last] = limits;
        for turn in self.turns {
            if let Some(q2) = middle.lift(turn.beta)
                && let Some((q1, q3)) = self.outer(turn, first, last)
            {
                triples.push(Vector([q1, q2, q3]));
            }
        }
        triples
    }

    /// Solve `R(a,α) R(b,β) c = R c` in the transverse plane, then peel off both turns.
    fn outer(&self, middle: MiddleTurn<S>, first: Limit<S>, last: Limit<S>) -> Option<(S, S)> {
        let [a, _, c] = self.ball.axes;
        match self.pole {
            Pole::At(sign) => {
                let probe = a.any_perpendicular();
                let phase = rotate_onto(a, probe, self.rotation * middle.turn.inverse() * probe).0;
                coupled_angles(phase, sign, first, last)
            }
            Pole::Away => {
                let alpha = rotate_onto(a, middle.rotated, self.across).0;
                let residual =
                    (So3::from_axis_angle(a, alpha) * middle.turn).inverse() * self.rotation;
                let probe = c.any_perpendicular();
                let gamma = rotate_onto(c, probe, residual * probe).0;
                Some((first.lift(alpha)?, last.lift(gamma)?))
            }
        }
    }
}

/// `α + sign γ = phase (mod 2π)`. If zero is excluded, the intersection of
/// the two allowed arcs contains an endpoint of at least one arc.
fn coupled_angles<S: Scalar>(phase: S, sign: S, first: Limit<S>, last: Limit<S>) -> Option<(S, S)> {
    let candidates = [
        S::ZERO,
        principal(first.lo),
        principal(first.hi),
        wrap(phase - sign * principal(last.lo)),
        wrap(phase - sign * principal(last.hi)),
    ];
    candidates
        .into_iter()
        .find_map(|alpha| Some((first.lift(alpha)?, last.lift(wrap(sign * (phase - alpha)))?)))
}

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
    fn append(&self, psi: S, roots: &mut Solutions<Vector<S, 7>, 8>) {
        let (left, right) = self.angles(psi);
        for Vector([q1, q2, q3]) in left {
            for Vector([q5, q6, q7]) in right {
                roots.push(Vector([q1, q2, q3, self.q4, q5, q6, q7]));
            }
        }
    }

    fn angles(&self, psi: S) -> (Triples<S>, Triples<S>) {
        (self.shoulder.angles(psi), self.wrist.angles(psi))
    }
}

/// One joint's possibly unbounded stops, checked when choosing a representative.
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

    /// `θ + 2πk` with `k = ⌈(lo − θ)/(2π)⌉`, reflected for an upper stop.
    pub(super) fn lift(self, angle: S) -> Option<S> {
        if !angle.is_finite() || !valid_joint_limits(self.lo, self.hi) {
            return None;
        }
        if self.lo <= angle && angle <= self.hi {
            return Some(angle);
        }
        let (near, far, sign) =
            if angle < self.lo { (self.lo, self.hi, S::ONE) } else { (self.hi, self.lo, -S::ONE) };
        // Count turns relative to the nearer stop. Multiplying a huge k by
        // the rounded value of 2π would discard the phase of the solution.
        let (lo, theta) = (sign * principal(near), sign * principal(angle));
        let turn = S::TWO * S::PI;
        let k = ((lo - theta) / turn).ceil();
        let lifted = near + sign * (theta - lo + turn * k);
        // Correct a last-bit error in the lift and check both closed stops.
        let gap = |q| wrap(theta - sign * principal(q));
        let corrected = lifted + sign * gap(lifted);
        let fits = |&q: &S| {
            q.is_finite() && self.lo <= q && q <= self.hi && gap(q).abs() <= roundoff::<S>()
        };
        if let Some(q) = [near, lifted, corrected, far].into_iter().find(fits) {
            return Some(q);
        }
        // A later turn can round closer to θ. Search only if the first
        // turn was inside and the grid can actually lose that much phase.
        let (lo, hi) = (sign * near, sign * far);
        if sign * lifted < hi && lo * S::EPSILON > roundoff::<S>() {
            return interior_turn(theta, lo, hi).map(|q| sign * q).filter(fits);
        }
        None
    }
}

/// Each interval between powers of two is a uniform grid, even when one
/// grid step spans many turns. There are at most 1024 positive exponents.
fn interior_turn<S: Scalar>(theta: S, mut lo: S, hi: S) -> Option<S> {
    const EXPONENT: u64 = 0x7ff0_0000_0000_0000;
    let hi = if hi.is_finite() { hi } else { S::MAX };
    while lo < hi {
        let base = S::lit(f64::from_bits(lo.to_f64().to_bits() & EXPONENT));
        let end = hi.min(base * S::TWO);
        if let Some(q) = grid_turn(theta, lo, end, base * S::EPSILON) {
            return Some(q);
        }
        lo = end;
    }
    None
}

/// Find `q = lo + n·step` with phase θ by the Euclidean algorithm.
///
/// Two grid displacements advance the phase by +h and −H in the current
/// direction. They start at one ulp and zero (a full turn in phase).
/// Bracket θ with steps of +h. The first point past θ is the origin for
/// the reverse search with displacement `previous + floor(H/h)·step`.
/// This preserves the lattice and reduces the phase to `H mod h`.
/// The steps grow at least as fast as Fibonacci numbers and there are
/// at most 2⁵² grid gaps, so each grid needs at most 75 iterations.
fn grid_turn<S: Scalar>(theta: S, mut q: S, hi: S, mut step: S) -> Option<S> {
    let turn = S::TWO * S::PI;
    let (mut previous, mut span) = (S::ZERO, turn);
    let gap = |angle| wrap(theta - principal(angle));
    let mut error = gap(q);
    if error.abs() <= roundoff::<S>() {
        return Some(q);
    }
    while step <= hi - q {
        // Recompute both phases from exact grid displacements. Reusing
        // rounded remainders would amplify error over many turns.
        let phase = principal(step);
        let directed = S::ONE.copysign(phase) * error;
        let distance = if directed < S::ZERO { directed + turn } else { directed };
        let count = (distance / phase.abs()).ceil();
        let remaining = ((hi - q) / step).floor();
        q += count.min(remaining) * step;
        if gap(q - step).abs() <= roundoff::<S>() {
            return Some(q - step);
        }
        error = gap(q);
        if error.abs() <= roundoff::<S>() {
            return Some(q);
        }
        if count > remaining {
            break;
        }
        let next = previous + (span / phase.abs()).floor() * step;
        if next <= step {
            break;
        }
        (previous, step, span) = (step, next, phase.abs());
    }
    None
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
fn locked<S: Scalar>(limits: [Limit<S>; 3]) -> Option<Vec3<S>> {
    limits.iter().all(|l| l.lo.is_finite() && l.lo == l.hi).then(|| Vector(limits.map(|l| l.lo)))
}

impl<S: Scalar> Orbit<S> {
    fn angles(&self, psi: S) -> Triples<S> {
        let rotation = So3::from_axis_angle(self.axis, psi) * self.home;
        self.ball.decompose(rotation).angles(self.limits)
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
            let probe = self.axis.any_perpendicular();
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
        if let Pole::At(_) = Pole::classify(a.cross(&self.axis).norm(), a.dot(&self.axis))
            && let Pole::At(sign) = Pole::classify(a.cross(&direction).norm(), a.dot(&direction))
        {
            let beta = if sign > S::ZERO { phase } else { wrap(phase + S::PI) };
            let probe = c.any_perpendicular();
            for alpha in [first.lo, first.hi] {
                for gamma in [last.lo, last.hi] {
                    if alpha.is_finite() && gamma.is_finite() {
                        let end = self.ball.product(Vector([alpha, beta, gamma]));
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
        angles.sort_unstable_by(S::total_cmp);
        let mut count = 1;
        for i in 1..angles.len() {
            if angles[i] - angles[count - 1] > roundoff::<S>() {
                angles[count] = angles[i];
                count += 1;
            }
        }
        // A crossing just below π can absorb the right endpoint during
        // deduplication. Keep the exact cut so the domain still ends at π.
        angles[count - 1] = S::PI;
        &angles[..count]
    }
}

#[cfg(test)]
mod tests {
    use super::{Limit, Scalar, principal};
    use crate::assert_close;

    #[test]
    fn the_nearest_turn_survives_rounding_of_the_lift() {
        // The two floats bracketing −3.1 + 26·2π differ in phase from
        // −3.1 by 66ε and 62ε. Only the upper one fits the 64ε budget.
        let limit = Limit { lo: 154.0_f64, hi: 161.0 };
        let angle = limit.lift(-3.1).unwrap();
        assert_close!(principal(angle), -3.1, 64.0 * f64::EPSILON);
        assert!(limit.lo <= angle && angle <= limit.hi);
    }

    #[test]
    fn an_interior_turn_can_fit_the_phase_budget_when_the_nearest_misses() {
        fn check<S: Scalar>() {
            // At both precisions the 52nd turn misses by more than 64ε,
            // but the 53rd is representable within the same phase budget.
            let limit = |lo, hi| Limit { lo: S::lit(lo), hi: S::lit(hi) };
            assert_eq!(limit(326.0, 330.0).lift(S::HALF), None);
            for (bounds, angle) in
                [(limit(326.0, 337.0), S::HALF), (limit(-337.0, -326.0), -S::HALF)]
            {
                let lifted = bounds.lift(angle).unwrap();
                assert!((S::lit(330.0)..=S::lit(337.0)).contains(&lifted.abs()));
                assert_close!(
                    principal(lifted).to_f64(),
                    angle.to_f64(),
                    64.0 * S::EPSILON.to_f64()
                );
            }
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn known_phases_survive_every_spacing_above_the_roundoff_budget() {
        fn check<S: Scalar>() {
            let mut base = S::lit(128.0);
            while base.is_finite() {
                // Cross a grid boundary. The last interval has no upper stop.
                let limit = Limit { lo: base * S::lit(0.99), hi: base * S::TWO };
                let angle = principal(base * S::lit(1.37));
                let q = limit.lift(angle).unwrap();
                assert!(limit.lo <= q && q <= limit.hi);
                assert_close!(principal(q).to_f64(), angle.to_f64(), 64.0 * S::EPSILON.to_f64());
                base *= S::TWO;
            }
        }
        check::<f32>();
        check::<f64>();
    }

    #[test]
    fn a_representable_stop_survives_spacing_larger_than_a_full_turn() {
        let stop = 1e20_f64;
        let limit = Limit { lo: stop.next_down(), hi: stop };
        assert_eq!(limit.lift(principal(stop)), Some(stop));
        let opposite = Limit { lo: -stop, hi: -stop.next_down() };
        assert_eq!(opposite.lift(-principal(stop)), Some(-stop));
    }
}
