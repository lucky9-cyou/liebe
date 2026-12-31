//! Full cumulative spline replay against the rational matrix and dual-number oracle.

use common::oracle::{self, Case};
use liebe::spline::Segment;
use liebe::{LieAlgebra, LieJacobian, Matrix, Scalar, Se3, Sim3, So3, Vector};

#[path = "../../liebe-core/tests/common/mod.rs"]
mod common;

// Use the core replay's normalized-product budget. Each control is a
// floating-point group product and the recovered logarithms feed three
// more products. The fixed cases measure below 8 ulp in both precisions.
const NORMALIZED: f64 = 16.0;

/// Read decimals directly at the precision of the segment.
trait Replay: Scalar {
    fn input<const N: usize>(case: &Case, key: &str) -> [Self; N];
    fn check<const N: usize>(case: &Case, key: &str, actual: [Self; N], budget: f64);
    fn bound(case: &Case) -> f64;
}

macro_rules! precision {
    ($s:ty, $input:ident, $check:ident, $output:ident) => {
        impl Replay for $s {
            fn input<const N: usize>(case: &Case, key: &str) -> [Self; N] {
                case.$input(key)
            }

            fn check<const N: usize>(case: &Case, key: &str, actual: [Self; N], budget: f64) {
                case.$check(key, actual, budget);
            }

            fn bound(case: &Case) -> f64 {
                f64::from(case.$output::<1>("bound")[0])
            }
        }
    };
}

precision!(f64, input, check, output);
precision!(f32, input_f32, check_f32, output_f32);

/// Four row-major Jacobians in control-point order.
fn blocks<S: Scalar, const D: usize, const N: usize>(jacobians: &[Matrix<S, D, D>; 4]) -> [S; N] {
    assert_eq!(N, 4 * D * D);
    core::array::from_fn(|k| jacobians[k / (D * D)][k / D % D][k % D])
}

fn replay<G, S, const D: usize, const H: usize, const P: usize, const J: usize>(
    case: &Case,
    matrix: fn(&G) -> Matrix<S, H, H>,
) where
    S: Replay,
    G: LieAlgebra<D, Scalar = S> + LieJacobian<D>,
{
    // Reconstruct controls from the dyadic tangents so the public segment
    // builder takes the logarithms, including the one just short of π.
    let exp = |key| G::exp(Vector(S::input(case, key)));
    let p0 = exp("base");
    let p1 = p0 * exp("omega1");
    let p2 = p1 * exp("omega2");
    let segment = Segment::from_points([p0, p1, p2, p2 * exp("omega3")]);
    let ([u], [step]) = (S::input(case, "u"), S::input(case, "step"));
    let sample = segment.sample(u, step);
    let pose = segment.linearize(u);
    let motion = segment.linearize_motion(u, step);

    assert_eq!(P, H * H);
    for value in [segment.evaluate(u), sample.pose(), pose.pose(), motion.sample().pose()] {
        let m = matrix(&value);
        S::check::<P>(case, "pose", core::array::from_fn(|i| m[i / H][i % H]), NORMALIZED);
    }
    for value in [&sample, motion.sample()] {
        S::check(case, "velocity", value.velocity().0, NORMALIZED);
        S::check(case, "acceleration", value.acceleration().0, NORMALIZED);
    }
    S::check::<J>(case, "pose_jacobians", blocks(pose.pose_jacobians()), NORMALIZED);
    S::check::<J>(case, "velocity_jacobians", blocks(motion.velocity_jacobians()), NORMALIZED);
    S::check::<J>(
        case,
        "acceleration_jacobians",
        blocks(motion.acceleration_jacobians()),
        NORMALIZED,
    );
}

fn replay_splines<S: Replay>() {
    let fixture = oracle::load("spline");
    assert_eq!(fixture.category, "spline");
    for case in &fixture.cases {
        assert!((0.0..1e-40).contains(&S::bound(case)), "{}", case.name);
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
    replay_splines::<f64>();
}

#[test]
fn spline_pose_motion_and_control_jacobians_match_lean_in_f32() {
    replay_splines::<f32>();
}
