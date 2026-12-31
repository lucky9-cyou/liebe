//! Rational examples evaluated by the Lean kernel in `LiebeProofs/Ik/Samples.lean`.

use liebe::kinematics::analytic::{
    Fit, SevenSrs, real_roots, rotate_pairs_into_planes, rotate_three_onto,
};
use liebe::kinematics::{Chain, Screw};
use liebe::{Scalar, Se3, So3, Vec3, Vector};

fn quartics<S: Scalar>() {
    let (zero, one) = (S::ZERO, S::ONE);
    // The touching SP5 circles give 3t²(t²+2). The SP6 pair gives 8t²(t²+1).
    for coefficients in [[0.0, 0.0, 6.0, 0.0, 3.0], [0.0, 0.0, 8.0, 0.0, 8.0]] {
        let roots = real_roots(coefficients.map(S::lit));
        assert_eq!(roots.len(), 1);
        assert_eq!(roots.get(0), Some(zero));
    }

    // Slightly inside tangency, (4096t²−1)(t²+1) has two simple dyadic roots.
    let roots = real_roots([-one, zero, S::lit(4095.0), zero, S::lit(4096.0)]);
    assert_eq!(roots.len(), 2);
    for (actual, expected) in roots.iter().zip([-one, one]) {
        // The factored polynomial has well-conditioned simple roots.
        assert!((actual * S::lit(64.0) - expected).abs() <= S::lit(8.0) * S::EPSILON);
    }
}

#[test]
fn stationary_roots_merge_only_at_contact() {
    quartics::<f32>();
    quartics::<f64>();
}

/// `t = 0` and `t = ±1/64`, with a tolerance for angular sensitivity at contact.
fn turns<S: Scalar>() -> [(S, S, S); 2] {
    let sin = S::lit(128.0) / S::lit(4097.0);
    // A few dozen ulps in the projected heights cost O(ε/sin θ) in the
    // separated case and O(√ε) where the height derivative vanishes.
    [
        (S::ONE, S::ZERO, S::lit(8.0) * S::EPSILON.sqrt()),
        (S::lit(4095.0) / S::lit(4097.0), sin, S::lit(32.0) * S::EPSILON / sin),
    ]
}

fn on_circle<S: Scalar>(angle: S, c: S, s: S, tolerance: S) -> bool {
    let (sin, cos) = angle.sin_cos();
    (cos - c).abs() <= tolerance && (sin - s).abs() <= tolerance
}

fn sp5<S: Scalar>() {
    let (x, y, z) = (Vec3::unit(0), Vec3::unit(1), Vec3::unit(2));
    let (a, b) = (S::lit(3.0) / S::lit(5.0), S::lit(4.0) / S::lit(5.0));
    let axis = x * b + z * a;
    let radius = x * a - z * b;
    for (c, s, tolerance) in turns::<S>() {
        // The middle rotation maps radius to x. The two endpoints then
        // coincide at (2+c, ±s, 0), with the last cosine equal to −c.
        let offset = radius * (S::TWO + S::TWO * c);
        let roots = rotate_three_onto(x * S::TWO, z, x, y, offset, axis, radius);
        assert_eq!(roots.fit(), Fit::Exact);
        for sin in [s, -s] {
            assert!(
                roots.iter().any(|[theta, psi, phi]| {
                    on_circle(theta, c, sin, tolerance)
                        && on_circle(psi, a, -b, tolerance)
                        && on_circle(phi, -c, sin, tolerance)
                }),
                "sin {sin:?}, roots {roots:?}"
            );
        }
    }
}

#[test]
fn sp5_recovers_the_bent_and_tangent_circles() {
    sp5::<f32>();
    sp5::<f64>();
}

fn sp6<S: Scalar>() {
    let k = Vec3::new(S::lit(0.6), S::lit(0.8), S::ZERO);
    let x = Vec3::unit(2);
    let y = k.cross(&x);
    for (c, s, tolerance) in turns::<S>() {
        // cos θ + cos φ = 2c and sin θ + sin φ = 0.
        let roots = rotate_pairs_into_planes([x, x, y, y], [k; 4], [x; 4], [S::TWO * c, S::ZERO]);
        assert_eq!(roots.fit(), Fit::Exact);
        for sin in [s, -s] {
            assert!(
                roots.iter().any(|(theta, phi)| {
                    on_circle(theta, c, sin, tolerance) && on_circle(phi, c, -sin, tolerance)
                }),
                "sin {sin:?}, roots {roots:?}"
            );
        }
    }
}

#[test]
fn sp6_separates_the_two_branches_before_contact() {
    sp6::<f32>();
    sp6::<f64>();
}

fn srs<S: Scalar>() {
    let (x, z) = (Vec3::unit(0), Vec3::unit(2));
    let elbow = x * S::lit(28.0);
    let wrist = x * S::lit(45.0) + z * S::lit(60.0);
    let a = Vec3::new(S::lit(0.6), S::ZERO, S::lit(0.8));
    let c = Vec3::new(S::ZERO, S::lit(0.8), S::lit(-0.6));
    let shoulder = Vec3::zeros();
    let arm = Chain::new(
        [
            Screw::revolute(a, shoulder),
            Screw::revolute(z, shoulder),
            Screw::revolute(c, shoulder),
            Screw::revolute(z, elbow),
            Screw::revolute(a, wrist),
            Screw::revolute(z, wrist),
            Screw::revolute(c, wrist),
        ],
        Se3::from_translation(wrist),
    );
    let solver = SevenSrs::new(&arm).unwrap();
    let mut joints = Vector::zeros();
    joints[3] = S::lit(15.0).atan2(S::lit(-8.0));
    // Height 60 exceeds the transverse gap |28 − 17|. The hinge and
    // meridian transport x and y from the north pole to the same reach.
    let psi = -S::PI * S::HALF;
    // The link geometry fixes the target without using the Rust forward map.
    let rotation = So3::from_quaternion([S::lit(3.0), S::ZERO, S::ZERO, S::lit(5.0)]);
    let target = Se3::new(rotation, Vec3::new(S::lit(20.0), S::lit(15.0), S::lit(60.0)));
    // Each spherical extraction divides by a transverse radius of 12/25.
    // Budget a few dozen ulps for the pose and each of the two extractions.
    let tolerance = S::lit(256.0) * S::EPSILON;
    assert!((solver.psi(&joints).unwrap() - psi).abs() <= tolerance);
    let roots = solver.solve(&target, psi);
    assert!(roots.iter().any(|q| (q - joints).max_abs() <= tolerance), "{roots:?}");
}

#[test]
fn seven_srs_inverts_a_rational_skew_hinge_at_the_prescribed_swivel() {
    srs::<f32>();
    srs::<f64>();
}
