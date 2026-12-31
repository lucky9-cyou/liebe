//! Registration (Kabsch/Umeyama) and group means.

mod common;

use core::f64::consts::PI;

use common::{any_vector, assert_close, rotation_vector, ulps};
use liebe_core::align::{AlignError, Alignment, MeanOptions, chordal_mean, mean};
use liebe_core::{LieGroup, Manifold, Scalar, Se3, Sim3, So3, Vec3, Vector};
use nalgebra::{Matrix4, Vector4};
use proptest::prelude::*;

// Up to twenty centered outer products followed by a 3 × 3 Jacobi SVD.
// The samples are random, so reserve another factor of ten for conditioning.
const REGISTRATION: f64 = ulps(32.0) * 20.0 * 10.0;
// The default fixed-point stopping criterion is 64 ε (1 + spread).
// Compare two runs and allow for the chart and final matrix conversion.
const MEAN: f64 = ulps(64.0) * 2.0 * 4.0;

#[test]
fn a_mean_without_iterations_has_no_finite_step() {
    let initial = So3::<f64>::IDENTITY;
    let options = MeanOptions { max_iterations: 0, ..Default::default() };
    let report = mean(&[initial], None, initial, &options).unwrap();
    assert!(!report.converged());
    assert_eq!(report.step(), f64::INFINITY);
}

#[test]
fn equal_extreme_weights_preserve_a_common_rotation() {
    fn check<S: Scalar>() {
        let rotation = So3::from_quaternion([S::ONE, S::ZERO, S::ZERO, S::lit(0.1)]);
        for w in [S::MAX, S::MIN_POSITIVE * S::EPSILON] {
            let report =
                mean(&[rotation; 2], Some(&[w; 2]), So3::IDENTITY, &MeanOptions::default())
                    .unwrap();
            assert!(report.converged(), "{report:?}");
            // A log/exp round trip and two quaternion products at unit scale.
            assert_close!(
                report.mean().to_matrix(),
                rotation.to_matrix(),
                16.0 * S::EPSILON.to_f64()
            );
        }
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn chordal_mean_is_invariant_to_extreme_weight_scales() {
    let rotation = So3::from_quaternion([1.0, 0.0, 0.0, 0.1]);
    let points = [So3::IDENTITY, rotation];
    let expected = chordal_mean(&points, None).unwrap();
    for w in [f64::MAX, f64::from_bits(1)] {
        assert_eq!(chordal_mean(&points, Some(&[w; 2])), Ok(expected));
    }
}

#[test]
fn registration_is_invariant_to_extreme_weight_scales() {
    let points = [Vec3::unit(0), Vec3::unit(1), Vec3::unit(2)];
    let expected = Alignment::new(&points, &points, None).unwrap();
    for w in [f64::MAX, f64::from_bits(1)] {
        assert_eq!(Alignment::new(&points, &points, Some(&[w; 3])), Ok(expected));
    }
}

#[test]
fn large_translation_steps_are_finite_and_require_a_second_iteration() {
    let one_step = MeanOptions { max_iterations: 1, ..Default::default() };
    for distance in [1e200, f64::MAX] {
        let pose = Se3::from_translation(Vec3::new(distance, 0.0, 0.0));
        let first = mean(&[pose], None, Se3::IDENTITY, &one_step).unwrap();
        assert_eq!(first.step(), distance);
        assert!(!first.converged());

        let report = mean(&[pose; 2], None, Se3::IDENTITY, &MeanOptions::default()).unwrap();
        assert!(report.converged(), "{report:?}");
        assert_eq!(report.mean(), pose);
        assert_eq!(report.iterations(), 2);
        assert_eq!(report.step(), 0.0);
    }
}

#[test]
fn an_unrepresentable_residual_norm_precludes_convergence() {
    let pose = Se3::from_translation(Vec3::new(f64::MAX, f64::MAX, 0.0));
    // The full step overflows. Averaging with the identity gives a finite step
    // but the spread still overflows and cannot set a stopping tolerance.
    for points in [[pose, pose], [pose, Se3::IDENTITY]] {
        let report = mean(&points, None, Se3::IDENTITY, &MeanOptions::default()).unwrap();
        assert!(!report.converged(), "{report:?}");
        assert_eq!(report.mean(), Se3::IDENTITY);
        assert_eq!(report.step().is_finite(), points[1] == Se3::IDENTITY);
    }
}

#[test]
fn nonfinite_tolerances_cannot_certify_a_mean() {
    for tolerance in [f64::NAN, f64::INFINITY] {
        let options = MeanOptions { tolerance, ..Default::default() };
        let report = mean(&[So3::IDENTITY], None, So3::IDENTITY, &options).unwrap();
        assert!(!report.converged(), "{report:?}");
    }
}

fn point_cloud() -> impl Strategy<Value = Vec<Vec3<f64>>> {
    proptest::collection::vec(any_vector::<3>(2.0), 6..20)
}

fn rotation() -> impl Strategy<Value = So3<f64>> {
    rotation_vector(0.0..PI).prop_map(So3::exp)
}

/// Rotations compared through their matrices, so `q` and `−q` agree.
fn rotation_gap(a: So3<f64>, b: So3<f64>) -> f64 {
    (a.to_matrix() - b.to_matrix()).max_abs()
}

fn cost(g: impl Fn(Vec3<f64>) -> Vec3<f64>, source: &[Vec3<f64>], target: &[Vec3<f64>]) -> f64 {
    source.iter().zip(target).map(|(&p, &q)| (g(p) - q).norm_squared()).sum()
}

/// Deterministic noise in `[−1, 1]³`.
fn noise(k: usize) -> Vec3<f64> {
    let phase = k as f64 * 2.399_963;
    Vec3::new(phase.sin(), (1.7 * phase).cos(), (2.3 * phase + 1.0).sin())
}

/// Horn's closed form (1987): the rotation is the dominant eigenvector of the symmetric 4 × 4
/// matrix built from the cross-covariance, found here by shifted power iteration. Shares no
/// code with `Alignment`, which goes through the SVD.
fn horn_rotation(source: &[Vec3<f64>], target: &[Vec3<f64>]) -> So3<f64> {
    let centroid = |points: &[Vec3<f64>]| {
        points.iter().fold(Vec3::zeros(), |acc, &p| acc + p) * (1.0 / points.len() as f64)
    };
    let (ps, qs) = (centroid(source), centroid(target));
    let mut s = [[0.0; 3]; 3];
    for (&p, &q) in source.iter().zip(target) {
        let (p, q) = (p - ps, q - qs);
        for i in 0..3 {
            for j in 0..3 {
                s[i][j] += p[i] * q[j];
            }
        }
    }
    let [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = s;
    let n = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let shift = n.iter().flatten().map(|x| x.abs()).sum::<f64>();
    let mut q = [1.0, 0.3, -0.2, 0.1];
    for _ in 0..20_000 {
        let next: Vec<f64> =
            (0..4).map(|i| (0..4).map(|j| n[i][j] * q[j]).sum::<f64>() + shift * q[i]).collect();
        let norm = next.iter().map(|x| x * x).sum::<f64>().sqrt();
        q = [next[0] / norm, next[1] / norm, next[2] / norm, next[3] / norm];
    }
    So3::from_quaternion(q)
}

proptest! {
    #[test]
    fn rigid_recovers_an_exact_motion(
        source in point_cloud(),
        r in rotation(),
        t in any_vector::<3>(10.0),
    ) {
        let truth = Se3::new(r, t);
        let target: Vec<_> = source.iter().map(|&p| truth * p).collect();
        let Ok(alignment) = Alignment::new(&source, &target, None) else { unreachable!() };
        let estimate = alignment.rigid();
        prop_assume!(estimate.is_ok()); // nearly collinear random clouds
        let estimate = estimate.unwrap();
        prop_assert!(rotation_gap(estimate.rotation(), r) < REGISTRATION);
        prop_assert!((estimate.translation() - t).norm() < REGISTRATION);
    }

    #[test]
    fn similarity_recovers_scales_across_twelve_decades(
        source in point_cloud(),
        r in rotation(),
        t in any_vector::<3>(10.0),
        log_scale in -6.0..6.0f64,
    ) {
        let scale = 10f64.powf(log_scale);
        let truth = Sim3::new(r, t, scale);
        let target: Vec<_> = source.iter().map(|&p| truth * p).collect();
        let estimate = Alignment::new(&source, &target, None).unwrap().similarity();
        prop_assume!(estimate.is_ok());
        let estimate = estimate.unwrap();
        // Targets carry rounding ε·‖t‖ on a signal of size s·‖p‖, so the attainable relative
        // accuracy is about ε(1 + ‖t‖ / (s·‖p‖)), amplified by the cloud's conditioning.
        let extent = liebe_core::linalg::max_abs(source.iter().map(|p| p.norm()));
        let conditioning = 1.0 + t.norm() / (scale * extent);
        prop_assert!((estimate.scale() / scale - 1.0).abs() < REGISTRATION * conditioning);
        prop_assert!(rotation_gap(estimate.rotation(), r) < REGISTRATION * conditioning);
        // Centering and undoing a scale up to 10⁶ loses absolute precision
        // in the recovered translation even when t is near zero.
        let absolute = ulps(4.0) * 1e6;
        prop_assert!((estimate.translation() - t).norm() < absolute * (1.0 + t.norm()));
    }

    #[test]
    fn kabsch_recovers_a_rotation_about_the_origin(source in point_cloud(), r in rotation()) {
        let target: Vec<_> = source.iter().map(|&p| r * p).collect();
        let estimate = Alignment::new(&source, &target, None).unwrap().rotation();
        prop_assume!(estimate.is_ok());
        prop_assert!(rotation_gap(estimate.unwrap(), r) < REGISTRATION);
    }

    #[test]
    fn noisy_rigid_fit_matches_horns_quaternion_method(r in rotation(), t in any_vector::<3>(5.0)) {
        let source: Vec<_> = (0..30).map(|k| noise(k + 7) * 3.0).collect();
        let truth = Se3::new(r, t);
        let target: Vec<_> = source.iter().enumerate().map(|(k, &p)| truth * p + noise(k) * 0.05).collect();
        let estimate = Alignment::new(&source, &target, None).unwrap().rigid().unwrap();
        // The reference does 20 000 shifted four-term products and normalizations.
        let tolerance = ulps(16.0) * 20_000.0;
        prop_assert!(rotation_gap(estimate.rotation(), horn_rotation(&source, &target)) < tolerance);
    }

    #[test]
    fn mean_is_left_equivariant_on_every_group(
        g in (rotation(), any_vector::<3>(5.0), -2.0..2.0f64),
        spread in proptest::collection::vec((any_vector::<3>(0.4), any_vector::<3>(0.4), -0.3..0.3f64), 3..8),
    ) {
        let options = MeanOptions::default();
        let rotations: Vec<So3<f64>> = spread.iter().map(|(_, w, _)| So3::exp(*w)).collect();
        let r = mean(&rotations, None, rotations[0], &options).unwrap();
        let moved: Vec<_> = rotations.iter().map(|&x| g.0 * x).collect();
        let r_moved = mean(&moved, None, moved[0], &options).unwrap();
        prop_assert!(r.converged() && r_moved.converged());
        prop_assert!(rotation_gap(r_moved.mean(), g.0 * r.mean()) < MEAN);

        let motions: Vec<_> = spread.iter().map(|&(v, w, _)| Se3::exp(Vector::concat(v, w))).collect();
        let h = Se3::new(g.0, g.1);
        let m = mean(&motions, None, motions[0], &options).unwrap();
        let m_moved = mean(&motions.iter().map(|&x| h * x).collect::<Vec<_>>(), None, h * motions[0], &options).unwrap();
        prop_assert!(m.converged() && m_moved.converged());
        prop_assert!(m_moved.mean().boxminus(&(h * m.mean())).norm() < MEAN * 10.0);

        let similarities: Vec<_> = spread.iter()
            .map(|&(v, w, s)| Sim3::exp(common::sim3_tangent(v, w, s)))
            .collect();
        let k = Sim3::new(g.0, g.1, g.2.exp());
        let s = mean(&similarities, None, similarities[0], &options).unwrap();
        let s_moved = mean(&similarities.iter().map(|&x| k * x).collect::<Vec<_>>(), None, k * similarities[0], &options).unwrap();
        prop_assert!(s.converged() && s_moved.converged());
        prop_assert!(s_moved.mean().boxminus(&(k * s.mean())).norm() < MEAN * 10.0);
    }

    #[test]
    fn positive_weights_match_the_spherical_newton_solution(
        radius in (1.0 / 65_536.0)..0.5f64,
        weights in proptest::array::uniform5((1.0 / 64.0)..4.0f64),
    ) {
        check_karcher::<f64>(radius, Some(weights));
        check_karcher::<f32>(radius, Some(weights));
    }

    #[test]
    fn weighted_mean_of_two_points_lies_on_the_geodesic(a in rotation(), xi in rotation_vector(0.0..2.5), t in 0.0..1.0f64) {
        let b = a * So3::exp(xi);
        let result = mean(&[a, b], Some(&[1.0 - t, t]), a, &MeanOptions::default()).unwrap();
        prop_assert!(result.converged());
        prop_assert!(rotation_gap(result.mean(), a * So3::exp(xi * t)) < MEAN);
    }
}

#[test]
fn half_turns_are_recovered_for_spatial_and_planar_clouds() {
    let spatial = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(0.0, 0.0, 3.0),
        Vec3::new(1.0, 1.0, -1.0),
    ];
    let planar = [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 2.0, 0.0), Vec3::new(-1.0, 1.0, 0.0)];
    for axis in [Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, -2.0, 0.5)] {
        let half_turn = So3::from_axis_angle(axis, PI);
        for source in [&spatial[..], &planar[..]] {
            let target: Vec<_> = source.iter().map(|&p| half_turn * p).collect();
            let estimate = Alignment::new(source, &target, None).unwrap().rotation().unwrap();
            assert!(rotation_gap(estimate, half_turn) < ulps(64.0) * 4.0, "axis {axis:?}");
        }
    }
}

#[test]
fn mirrored_data_gets_the_best_proper_rotation_not_a_reflection() {
    let source: Vec<_> = (0..12).map(|k| noise(k) * 2.0).collect();
    let mirror = |p: Vec3<f64>| Vec3::new(p[0], p[1], -p[2]);
    let target: Vec<_> = source.iter().map(|&p| mirror(p)).collect();
    let estimate = Alignment::new(&source, &target, None).unwrap().rotation().unwrap();
    assert_close!(estimate.to_matrix().determinant(), 1.0, ulps(32.0));
    let best = cost(|p| estimate * p, &source, &target);
    for k in 0..500 {
        let other = So3::exp(noise(k + 100) * 3.0);
        // Twelve squared distances, each bounded by (4√3)².
        let tolerance = ulps(32.0) * 12.0 * 48.0;
        assert!(best <= cost(|p| other * p, &source, &target) + tolerance);
    }
}

#[test]
fn zero_weights_remove_outliers_exactly() {
    let truth = Se3::new(So3::exp(Vec3::new(0.3, -1.1, 0.4)), Vec3::new(2.0, 0.0, -1.0));
    let source: Vec<_> = (0..10).map(|k| noise(k) * 2.0).collect();
    let mut target: Vec<_> = source.iter().map(|&p| truth * p).collect();
    let mut weights = vec![1.0; 10];
    for k in [2, 7] {
        target[k] += Vec3::new(50.0, -30.0, 10.0);
        weights[k] = 0.0;
    }
    let estimate = Alignment::new(&source, &target, Some(&weights)).unwrap().rigid().unwrap();
    assert!(rotation_gap(estimate.rotation(), truth.rotation()) < ulps(64.0) * 10.0);
    assert!((estimate.translation() - truth.translation()).norm() < ulps(64.0) * 10.0);
}

#[test]
fn far_from_the_origin_the_centred_moments_keep_full_precision() {
    let offset = Vec3::new(1e6, -2e6, 5e5);
    let truth = Se3::new(So3::exp(Vec3::new(0.2, 0.5, -0.3)), Vec3::new(1.0, 2.0, 3.0));
    let source: Vec<_> = (0..10).map(|k| offset + noise(k)).collect();
    let target: Vec<_> = source.iter().map(|&p| truth * p).collect();
    let estimate = Alignment::new(&source, &target, None).unwrap().rigid().unwrap();
    // Centering unit-scale variation costs a few ulps of the original coordinates.
    assert!(rotation_gap(estimate.rotation(), truth.rotation()) < ulps(2.0) * offset.max_abs());
}

#[test]
fn degenerate_inputs_are_reported() {
    let p = Vec3::new(1.0, 2.0, 3.0);
    let line: Vec<_> = (0..5).map(|k| p * k as f64).collect();
    let alignment = Alignment::new(&line, &line, None).unwrap();
    assert_eq!(alignment.rigid(), Err(AlignError::Degenerate));
    assert_eq!(alignment.rotation(), Err(AlignError::Degenerate));

    let same = [p; 4];
    assert_eq!(
        Alignment::new(&same, &same, None).unwrap().similarity(),
        Err(AlignError::Degenerate)
    );

    assert_eq!(Alignment::new(&line, &line[..3], None), Err(AlignError::LengthMismatch));
    assert_eq!(Alignment::new(&line, &line, Some(&[1.0; 3])), Err(AlignError::LengthMismatch));
    assert_eq!(
        Alignment::new(&line, &line, Some(&[1.0, -1.0, 1.0, 1.0, 1.0])),
        Err(AlignError::InvalidWeight)
    );
    assert_eq!(
        Alignment::new(&line, &line, Some(&[1.0, f64::NAN, 1.0, 1.0, 1.0])),
        Err(AlignError::InvalidWeight)
    );
    assert_eq!(Alignment::new(&line, &line, Some(&[0.0; 5])), Err(AlignError::NoWeight));
    assert_eq!(Alignment::<f64>::new(&[], &[], None), Err(AlignError::NoWeight));
    assert_eq!(
        mean::<So3<f64>, 3>(&[], None, So3::IDENTITY, &MeanOptions::default()).map(|_| ()),
        Err(AlignError::NoWeight)
    );

    let half_turn = So3::from_axis_angle(Vec3::new(0.0, 0.0, 1.0), PI);
    assert_eq!(chordal_mean(&[So3::IDENTITY, half_turn], None), Err(AlignError::Degenerate));
}

/// Minimize `½ Σ wᵢ acos²(|q·qᵢ|)` on the unit sphere in ℝ⁴ by Newton's method.
/// Each spherical distance is half the angular distance on SO(3).
fn sphere_mean(samples: &[Vector4<f64>; 5], weights: &[f64; 5]) -> Vector4<f64> {
    let total = weights.iter().sum::<f64>();
    let mut q = Vector4::new(0.0, 1.0, 0.0, 0.0);
    for _ in 0..8 {
        let radial = q * q.transpose();
        let tangent = Matrix4::identity() - radial;
        let mut descent = Vector4::zeros();
        // Give the unused radial direction unit curvature per unit weight.
        let mut hessian = radial * total;
        for (sample, &weight) in samples.iter().zip(weights) {
            let dot = q.dot(sample);
            let v = sample * dot.signum() - q * dot.abs();
            let sine = v.norm();
            let theta = sine.atan2(dot.abs());
            // The fixtures keep the samples distinct from each iterate and
            // within the cap where the Hessian eigenvalues exceed 1/2.
            assert!(0.0 < theta && theta < PI / 3.0);
            // In the geodesic direction the curvature is 1, transversely θ cot θ.
            let direction = v / sine;
            let transverse = theta * dot.abs() / sine;
            descent += direction * (weight * theta);
            let along = direction * direction.transpose();
            hessian += (along + (tangent - along) * transverse) * weight;
        }
        // Sum of five weighted tangent projections of unit four-vectors.
        if descent.norm() <= 16.0 * f64::EPSILON * total {
            return q;
        }
        let step = hessian.cholesky().unwrap().solve(&descent);
        q = (q + step).normalize();
    }
    panic!("spherical Newton iteration failed to reach stationarity");
}

fn check_karcher<S: Scalar>(radius: f64, weights: Option<[f64; 5]>) {
    // Noncommuting rotations around a half turn, using both lifts to S³.
    let samples = [
        Vector4::new(radius, 1.0, 0.0, 0.0),
        Vector4::new(0.0, -1.0, radius, 0.0),
        Vector4::new(0.0, 1.0, 0.0, radius),
        Vector4::new(-0.6 * radius, 1.0, 0.8 * radius, 0.0),
        Vector4::new(0.0, -1.0, -0.6 * radius, 0.8 * radius),
    ]
    .map(|q| q.normalize());
    let reference = sphere_mean(&samples, &weights.unwrap_or([1.0; 5]));
    let points = samples.map(|q| So3::from_quaternion(core::array::from_fn(|i| S::lit(q[i]))));
    let weights = weights.map(|w| w.map(S::lit));
    let weights = weights.as_ref().map(|w| &w[..]);
    let report = mean(&points, weights, points[0], &MeanOptions::default()).unwrap();
    assert!(report.converged(), "{report:?}");

    let actual = Vector(report.mean().quaternion().map(Scalar::to_f64));
    let expected = Vector::from_fn(|i| reference[i]);
    let sign = actual.dot(&expected).signum();
    // The SO(3) diameter is at most 4 atan(radius). For θ < π/3 on S³,
    // θ cot θ > 1/2, so the half-angle absorbs the inverse curvature
    // in the default 64 ε stopping budget.
    let scale = 1.0 + 4.0 * radius.atan();
    assert_close!(actual, expected * sign, 64.0 * S::EPSILON.to_f64() * scale);
}

#[test]
fn karcher_mean_matches_newton_on_the_quaternion_sphere() {
    for radius in [1.0 / 1024.0, 0.5] {
        for weights in [None, Some([1.0, 0.0, 0.5, 2.0, 4.0])] {
            check_karcher::<f64>(radius, weights);
            check_karcher::<f32>(radius, weights);
        }
    }
}

#[test]
fn mean_converges_from_a_start_near_the_cut_locus() {
    let center = So3::exp(Vec3::new(0.4, -0.2, 0.9));
    let cluster: Vec<_> = (0..20).map(|k| center * So3::exp(noise(k) * 0.3)).collect();
    let options = MeanOptions::default();
    let reference = mean(&cluster, None, chordal_mean(&cluster, None).unwrap(), &options).unwrap();

    let axis = Vec3::new(0.3, 1.0, -0.4).normalized();
    let far_start = center * So3::from_axis_angle(axis, 2.9);
    let result = mean(&cluster, None, far_start, &options).unwrap();
    assert!(result.converged(), "{result:?}");
    assert!(rotation_gap(result.mean(), reference.mean()) < MEAN);
    assert!(reference.iterations() < result.iterations(), "the chordal start should help");
}

#[test]
fn chordal_mean_starts_close_to_the_karcher_mean() {
    let center = So3::exp(Vec3::new(-1.0, 0.5, 2.0));
    let cluster: Vec<_> = (0..15).map(|k| center * So3::exp(noise(k) * 0.1)).collect();
    let chordal = chordal_mean(&cluster, None).unwrap();
    let karcher = mean(&cluster, None, chordal, &MeanOptions::default()).unwrap();
    let from_a_sample = mean(&cluster, None, cluster[0], &MeanOptions::default()).unwrap();
    assert!(karcher.converged() && from_a_sample.converged());
    assert!(karcher.iterations() < from_a_sample.iterations(), "{karcher:?} vs {from_a_sample:?}");
    // The chordal mean is within O(spread³) of the Karcher mean: spread 0.1 gives about 1e-3.
    assert!(chordal.boxminus(&karcher.mean()).norm() < 1e-3);
}

#[test]
fn symmetric_spread_averages_back_to_its_center() {
    let center = Se3::new(So3::exp(Vec3::new(0.0, 2.0, 0.3)), Vec3::new(3.0, -1.0, 2.0));
    let offsets =
        [Vector([0.2, 0.0, -0.1, 0.3, 0.0, 0.1]), Vector([0.0, 0.4, 0.2, -0.1, 0.2, 0.0])];
    let points: Vec<_> =
        offsets.iter().flat_map(|&d| [center * Se3::exp(d), center * Se3::exp(-d)]).collect();
    let result = mean(&points, None, points[0], &MeanOptions::default()).unwrap();
    assert!(result.converged());
    // Symmetric in the tangent at the center, so the barycenter equation holds there.
    assert!(result.mean().boxminus(&center).norm() < MEAN);
}

#[test]
fn f32_alignment_and_mean_track_f64() {
    let r = So3::<f32>::exp(Vec3::new(0.3, -0.8, 1.2));
    let truth = Sim3::new(r, Vec3::new(1.0, 2.0, -0.5), 3.0);
    let source: Vec<Vec3<f32>> =
        (0..12).map(|k| Vector(noise(k).0.map(|x| x as f32)) * 2.0).collect();
    let target: Vec<_> = source.iter().map(|&p| truth * p).collect();
    let estimate = Alignment::new(&source, &target, None).unwrap().similarity().unwrap();
    // Twelve centered products per entry, followed by Jacobi and a scale division.
    let tolerance = 24.0 * f32::EPSILON * 3.0;
    assert!((estimate.scale() - 3.0).abs() < tolerance);
    assert!((estimate.rotation().to_matrix() - r.to_matrix()).max_abs() < tolerance);

    let cluster: Vec<So3<f32>> =
        (0..10).map(|k| r * So3::exp(Vector(noise(k).0.map(|x| x as f32)) * 0.2)).collect();
    let result =
        mean(&cluster, None, chordal_mean(&cluster, None).unwrap(), &MeanOptions::default())
            .unwrap();
    assert!(result.converged(), "{result:?}");
}
