//! Two height constraints isolate the shoulder and the offset wrist.

use liebe_core::{LieGroup, Matrix, Scalar, Se3, So3, Vec3, Vector};

use super::super::subproblem::{
    polish_pair, principal, rotate_both_onto, rotate_pairs_into_planes, rotate_to_distance,
};
use super::{
    Axis, Branches, Chain, Fit, Solutions, StructureError, axes, require, rotate,
    rotate_into_plane, rotate_onto, roundoff, tolerance, wrap,
};

/// Closed-form IK for six revolute joints with parallel axes 2, 3 and 4.
///
/// Let `k` be the direction of axis 2 and `G = target M⁻¹`. The three parallel joints
/// preserve height along `k`. Apply this to a point `o₆` on axis 6 and to its direction
/// `k₆`. The resulting SP6 equations in `q₁, q₅` are
///
/// `kᵀ R₁ᵀ(G o₆ − o₁) − kᵀ R₅(o₆ − o₅) = kᵀ(o₅ − o₁)` and
/// `kᵀ R₁ᵀ R_G k₆ − kᵀ R₅ k₆ = 0`.
///
/// Each of up to four pairs leaves a planar elbow with up to two bends.
/// When axes 5 and 6 meet (the UR family), choosing their intersection for
/// both origins removes `q₅` from the first equation and avoids the quartic.
/// See [IK-Geo, §IV-B](https://arxiv.org/pdf/2211.05737).
///
/// ```
/// use liebe::kinematics::{Chain, Screw, analytic::ThreeParallel};
/// use liebe::{Se3, Vec3, Vector};
///
/// let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
/// let arm = Chain::new([
///     Screw::revolute(z, Vec3::zeros()),
///     Screw::revolute(y, z * 0.3),
///     Screw::revolute(-y, z * 0.3 + x * 0.5),
///     Screw::revolute(y, z * 0.3 + x),
///     Screw::revolute(z, x + y * 0.2),
///     Screw::revolute(y, x * 1.2 + z * 0.4),
/// ], Se3::from_translation(x * 1.2 + y * 0.3 + z * 0.4));
/// let q = Vector([0.3_f64, -0.4, 0.6, 0.7, 0.8, -1.1]);
/// let roots = ThreeParallel::new(&arm).unwrap().solve(&arm.forward(&q));
/// // Forward sweep and angular decomposition away from singularities.
/// let tolerance = 256.0 * f64::EPSILON * q.norm();
/// assert!(roots.iter().any(|joint| (joint - q).norm() < tolerance));
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThreeParallel<S: Scalar> {
    axes: [Axis<S>; 6],
    wrist: Option<Vec3<S>>,
    home_inverse: Se3<S>,
    probe: Vec3<S>,
}

impl<S: Scalar> ThreeParallel<S> {
    /// Detects the planar three-joint group and the optional wrist intersection.
    ///
    /// # Errors
    ///
    /// Returns [`StructureError`] for non-revolute joints, coincident neighbours,
    /// missing parallelism of axes 2–4 or an extra parallel axis 1 or 5.
    pub fn new(chain: &Chain<S, 6>) -> Result<Self, StructureError> {
        let axes = axes(chain)?;
        let [base, shoulder, elbow, forearm, bend, tip] = axes;
        require(shoulder.parallel(&elbow), StructureError::NotParallel(1, 2))?;
        require(shoulder.parallel(&forearm), StructureError::NotParallel(1, 3))?;
        require(!base.parallel(&shoulder), StructureError::Parallel(0, 1))?;
        require(!bend.parallel(&shoulder), StructureError::Parallel(1, 4))?;
        Ok(Self {
            axes,
            wrist: bend.meet(&tip),
            home_inverse: chain.home().inverse(),
            probe: tip.k.any_perpendicular(),
        })
    }

    /// Up to eight configurations ignoring joint limits, with approximate branches
    /// returned as [`Fit::LeastSquares`] only when there is no exact branch.
    /// If joint 6 aligns with the parallel group, a feasible representative
    /// of the free rotation is chosen using the elbow's reach.
    pub fn solve(&self, target: &Se3<S>) -> Solutions<Vector<S, 6>, 8> {
        let [base, shoulder, _, _, bend, tip] = self.axes;
        let k = shoulder.k;
        let g = *target * self.home_inverse;
        let mut branches = Branches::new();
        if let Some(wrist) = self.wrist {
            let w = g * wrist;
            let turns = rotate_into_plane(k, base.k, w - base.o, k.dot(&(wrist - base.o)));
            for inverse in turns.iter() {
                let rotation = So3::from_axis_angle(base.k, inverse) * g.rotation();
                let wrists = rotate_both_onto(k, rotation * tip.k, bend.k, tip.k);
                for (_, q5) in wrists.iter() {
                    let fit = turns.fit().and(wrists.fit());
                    self.elbows(g, -inverse, q5, fit, &mut branches);
                }
            }
        } else {
            let pairs = self.offset_pairs(g);
            for (q1, q5) in pairs.iter() {
                self.elbows(g, q1, q5, pairs.fit(), &mut branches);
            }
        }
        branches.finish()
    }

    /// `kᵀe₁⁻¹ G o₆ = kᵀe₅ o₆` and `kᵀR₁ᵀR_G k₆ = kᵀR₅ k₆`.
    fn offset_pairs(&self, g: Se3<S>) -> Solutions<(S, S), 4> {
        let [base, shoulder, _, _, bend, tip] = self.axes;
        let k = shoulder.k;
        let pairs = rotate_pairs_into_planes(
            [k, -k, k, -k],
            [-base.k, bend.k, -base.k, bend.k],
            [g * tip.o - base.o, tip.o - bend.o, g.rotation() * tip.k, tip.k],
            [k.dot(&(bend.o - base.o)), S::ZERO],
        );

        // At a pole, two roots closer than √ε can still give distinct sums
        // of joints 2–4. Keep these transverse solutions ahead of the quartic
        // estimates, which are affected by rounding of the axial height.
        let polish = |q1, q5| polish_pair(q1, q5, |a, b| self.direction_gap(g, a, b));
        let mut poles = Solutions::new(Fit::Exact);
        for (q1, q5) in self.poles(g, k).into_iter().chain(self.poles(g, -k)) {
            let pair = polish(q1, q5);
            if !poles.iter().any(|other| pair_gap(pair, other) <= roundoff::<S>()) {
                poles.push(pair);
            }
        }
        if pairs.fit() == Fit::LeastSquares {
            return if poles.is_empty() { pairs } else { poles };
        }
        let mut roots = poles;
        for (q1, q5) in pairs {
            let pair = polish(q1, q5);
            if roots.len() < 4
                && !poles.iter().any(|other| pair_gap(pair, other) <= tolerance::<S>())
            {
                roots.push(pair);
            }
        }
        roots
    }

    /// A repeated SP6 root can move off the real line under rounding when
    /// both directions point along `±k`. Recover it from their transverse parts.
    fn poles(&self, g: Se3<S>, pole: Vec3<S>) -> Solutions<(S, S), 2> {
        let [base, shoulder, _, _, bend, tip] = self.axes;
        let k = shoulder.k;
        let direction = g.rotation() * tip.k;
        let q1 = rotate_onto(base.k, pole, direction).0;
        let q5 = rotate_onto(bend.k, tip.k, pole).0;
        let u = rotate(base.k, -q1, direction);
        let v = rotate(bend.k, q5, tip.k);
        let x = rotate(base.k, -q1, g * tip.o - base.o);
        let y = rotate(bend.k, q5, tip.o - bend.o);
        let r = k.dot(&(base.o + x - bend.o - y));
        let scale = S::ONE + x.norm() + y.norm();
        let error = (u - pole).norm() + (v - pole).norm() + r.abs() / scale;
        let mut pairs = Solutions::new(Fit::Exact);
        if error > tolerance::<S>() {
            return pairs;
        }
        if error <= roundoff::<S>() {
            return Solutions::one((q1, q5), Fit::Exact);
        }

        // Near the two extrema let s,t be the transverse displacements.
        // To leading order, a s + b t = −r and (s + t)(s − t) = gap.
        // Factoring avoids subtracting two heights that both round to ±1.
        let (left, right) = (k.cross(&base.k).norm(), k.cross(&bend.k).norm());
        let a = k.dot(&x.cross(&base.k)) / left;
        let b = k.dot(&y.cross(&bend.k)) / right;
        let gap = k.cross(&v).norm_squared() - k.cross(&u).norm_squared();
        let discriminant = r.squared() - (a + b) * (a - b) * gap;
        if discriminant >= S::ZERO {
            let numerator = -r - discriminant.sqrt().copysign(r);
            if numerator == S::ZERO {
                return Solutions::one((q1, q5), Fit::Exact);
            }
            for sign in [S::ONE, -S::ONE] {
                let denominator = a + sign * b;
                if denominator == S::ZERO {
                    continue;
                }
                let sum = numerator / denominator;
                let difference = gap / sum;
                let s = S::HALF * (sum + difference);
                let t = sign * S::HALF * (sum - difference);
                pairs.push((principal(q1 + s / left), principal(q5 + t / right)));
            }
        }
        pairs
    }

    /// Height and polar angle differences and their Jacobian in `(q₁, q₅)`.
    ///
    /// Near coaxial directions, matching heights loses the sine of the polar
    /// angle. The angle difference itself remains accurate to machine precision.
    fn direction_gap(&self, g: Se3<S>, q1: S, q5: S) -> (Vector<S, 2>, Matrix<S, 2, 2>) {
        let [base, shoulder, _, _, bend, tip] = self.axes;
        let k = shoulder.k;
        let w = g * tip.o - base.o;
        let direction = g.rotation() * tip.k;
        let x = rotate(base.k, -q1, w);
        let y = rotate(bend.k, q5, tip.o - bend.o);
        let u = rotate(base.k, -q1, direction);
        let v = rotate(bend.k, q5, tip.k);
        let (left, right) = (k.cross(&u), k.cross(&v));
        let (su, sv) = (left.norm(), right.norm());
        let height = k.dot(&(base.o + x - bend.o - y));
        let (hu, hv) = (k.dot(&u), k.dot(&v));
        let angle = (hu * sv - hv * su).atan2(hu * hv + su * sv);
        let residual = Vector([height, angle]);
        if su == S::ZERO || sv == S::ZERO {
            return (residual, Matrix::zeros());
        }
        let (a, b) = (k.dot(&x.cross(&base.k)), k.dot(&y.cross(&bend.k)));
        let (c, d) = (base.k.dot(&left) / su, bend.k.dot(&right) / sv);
        (residual, Matrix([[a, b], [c, d]]))
    }

    /// `R(k,σ) R₅ k₆ = R₁ᵀ R_G k₆` fixes the signed sum of joints 2–4.
    fn elbows(&self, g: Se3<S>, q1: S, q5: S, fit: Fit, branches: &mut Branches<S>) {
        let [base, shoulder, elbow, forearm, bend, tip] = self.axes;
        let k = shoulder.k;
        let rotation = So3::from_axis_angle(base.k, -q1) * g.rotation();
        let wrist = So3::from_axis_angle(bend.k, q5);
        // SP1 extracts the transverse directions. Pass the full axes so
        // the residual near a pole is measured at the unit-vector scale.
        let from = wrist * tip.k;
        let to = rotation * tip.k;
        let upper = elbow.o - shoulder.o;
        let lower = forearm.o - elbow.o;
        let centre = base.turn(-q1, g * tip.o);
        let radius = forearm.o - bend.turn(q5, tip.o);
        let at_pole = |axis| k.cross(&axis).norm() <= roundoff::<S>();
        let (sum, fit_sum) = if at_pole(from) && at_pole(to) {
            // Only σ ± q₆ is fixed. The middle of the elbow's distance interval
            // is the longer link length. SP3 picks that distance or the nearest
            // available one, which is feasible whenever the intervals overlap.
            let (a, b) = (upper.norm(), lower.norm());
            let middle = if a > b { a } else { b };
            let turns = rotate_to_distance(k, radius, shoulder.o - centre, middle);
            let Some(sum) = turns.get(0) else { return };
            (sum, Fit::Exact)
        } else {
            rotate_onto(k, from, to)
        };
        let planar = So3::from_axis_angle(k, sum);
        let last = (planar * wrist).inverse() * rotation;
        let (q6, fit6) = rotate_onto(tip.k, self.probe, last * self.probe);

        // `y = e₂ e₃ o₄` follows from fixing o₆ under joint 6 and o₄ under joint 4.
        let y = centre + planar * radius;
        let distance = (y - shoulder.o).norm();
        let bends = rotate_to_distance(elbow.k, lower, -upper, distance);
        // SP3 may clamp a slightly unreachable cosine to ±1. Test reach
        // itself within the rounding budget of the two-link forward sweep.
        let budget = roundoff::<S>() * (S::ONE + upper.norm() + lower.norm());
        for q3 in bends.iter() {
            let reach = upper + rotate(elbow.k, q3, lower);
            let (q2, fit2) = rotate_onto(k, reach, y - shoulder.o);
            // Parallel axes can have opposite screw directions.
            let sign = |axis: Axis<S>| S::ONE.copysign(k.dot(&axis.k));
            let q4 = sign(forearm) * wrap(wrap(sum - q2) - sign(elbow) * q3);
            let fit = if (reach.norm() - distance).abs() <= budget {
                fit.and(fit_sum).and(fit6).and(bends.fit()).and(fit2)
            } else {
                Fit::LeastSquares
            };
            branches.push(Vector([q1, q2, q3, q4, q5, q6]), fit);
        }
    }
}

/// Distance on the two joint circles, modulo complete revolutions.
fn pair_gap<S: Scalar>((q1, q5): (S, S), (other1, other5): (S, S)) -> S {
    wrap(q1 - other1).abs() + wrap(q5 - other5).abs()
}

#[cfg(test)]
mod tests {
    use liebe_core::numeric::central_difference;

    use super::*;
    use crate::assert_close;
    use crate::kinematics::Screw;

    #[test]
    fn sp6_height_and_polar_angle_jacobian_matches_central_differences() {
        let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
        let arm = Chain::new(
            [
                Screw::revolute(z, x * 0.1),
                Screw::revolute(y, Vec3::zeros()),
                Screw::revolute(y, x * 0.5),
                Screw::revolute(y, x),
                Screw::revolute(z + y * 0.2, x + y * 0.2),
                Screw::revolute(y, x * 1.1 + z * 0.3),
            ],
            Se3::IDENTITY,
        );
        let solver = ThreeParallel::new(&arm).unwrap();
        let g = arm.forward(&Vector([0.5, 0.3, -0.2, -0.3, 0.6, 0.1]));
        let gap = |Vector([a, b])| solver.direction_gap(g, a, b);
        let q = Vector([0.7_f64, -0.3]);
        // h³ = ε balances truncation and rounding in the centred stencil.
        // Allow 16ε for evaluating each unit-scale projection before differencing.
        let h = f64::EPSILON.cbrt();
        let numeric = central_difference(|delta| gap(q + delta).0, h);
        assert_close!(numeric, gap(q).1, 16.0 * f64::EPSILON / h);
    }
}
