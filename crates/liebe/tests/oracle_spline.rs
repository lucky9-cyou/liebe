//! Full cumulative spline replay against the rational matrix and dual-number oracle.

use common::oracle::{self, Case, Precision};
use liebe::spline::Segment;
use liebe::{LieAlgebra, LieJacobian, Matrix, Scalar, Se3, Sim3, So3, Vector};

#[path = "../../liebe-core/tests/common/mod.rs"]
mod common;

// Use the core replay's normalized-product budget. Each control is a
// floating-point group product and the recovered logarithms feed three
// more products. The fixed cases measure below 8 ulp in both precisions.
const NORMALIZED: f64 = 16.0;

/// Four row-major Jacobians in control-point order.
fn blocks<S: Scalar, const D: usize, const N: usize>(jacobians: &[Matrix<S, D, D>; 4]) -> [S; N] {
    assert_eq!(N, 4 * D * D);
    core::array::from_fn(|k| jacobians[k / (D * D)][k / D % D][k % D])
}

fn replay<G, S, const D: usize, const H: usize, const P: usize, const J: usize>(
    case: &Case,
    matrix: fn(&G) -> Matrix<S, H, H>,
) where
    S: Precision,
    G: LieAlgebra<D, Scalar = S> + LieJacobian<D>,
{
    // Reconstruct controls from the dyadic tangents so the public segment
    // builder takes the logarithms, including the one just short of π.
    let exp = |key| G::exp(Vector(case.input_as::<S, _>(key)));
    let p0 = exp("base");
    let p1 = p0 * exp("omega1");
    let p2 = p1 * exp("omega2");
    let segment = Segment::from_points([p0, p1, p2, p2 * exp("omega3")]);
    let ([u], [step]) = (case.input_as::<S, _>("u"), case.input_as::<S, _>("step"));
    let sample = segment.sample(u, step);
    let pose = segment.linearize(u);
    let motion = segment.linearize_motion(u, step);

    assert_eq!(P, H * H);
    for (api, value) in [
        ("Segment::evaluate", segment.evaluate(u)),
        ("Segment::sample", sample.pose()),
        ("Segment::linearize", pose.pose()),
        ("Segment::linearize_motion", motion.sample().pose()),
    ] {
        let m = matrix(&value);
        case.check::<P>(api, "pose", core::array::from_fn(|i| m[i / H][i % H]), NORMALIZED);
    }
    for (api, value) in
        [("Segment::sample", &sample), ("Segment::linearize_motion", motion.sample())]
    {
        case.check(api, "velocity", value.velocity().0, NORMALIZED);
        case.check(api, "acceleration", value.acceleration().0, NORMALIZED);
    }
    case.check::<J>(
        "Segment::linearize",
        "pose_jacobians",
        blocks(pose.pose_jacobians()),
        NORMALIZED,
    );
    let api = "Segment::linearize_motion";
    case.check::<J>(api, "velocity_jacobians", blocks(motion.velocity_jacobians()), NORMALIZED);
    case.check::<J>(
        api,
        "acceleration_jacobians",
        blocks(motion.acceleration_jacobians()),
        NORMALIZED,
    );
}

fn replay_splines<S: Precision>(output: fn(&Case, &str) -> [S; 1]) {
    let fixture = oracle::load("spline");
    assert_eq!(fixture.category, "spline");
    for case in &fixture.cases {
        let [bound] = output(case, "bound");
        assert!((0.0..1e-40).contains(&bound.to_f64()), "{}", case.name);
        match case.name.split_once('/').expect("group/sample").0 {
            "so3" => replay::<_, S, 3, 3, 9, 36>(case, So3::to_matrix),
            "se3" => replay::<_, S, 6, 4, 16, 144>(case, Se3::to_matrix),
            "sim3" => replay::<_, S, 7, 4, 16, 196>(case, Sim3::to_matrix),
            group => panic!("unknown group {group}"),
        }
    }
}

#[test]
fn spline_pose_motion_and_control_jacobians_match_lean() {
    replay_splines(Case::output);
}

#[test]
fn spline_pose_motion_and_control_jacobians_match_lean_in_f32() {
    replay_splines(Case::output_f32);
}
