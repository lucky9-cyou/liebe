//! Compare the analytic seed sets with independent parameter continuation.

#[path = "common/branches.rs"]
mod branches;
#[path = "../../robots.rs"]
pub mod robots;

use branches::{ANGLE_TOLERANCE, angle_gap, assert_same_branches};
use liebe::kinematics::{Chain, Screw};
use liebe::{LieGroup, Vec3, Vector};
use liebe_solve::ik::{AnalyticSeeds, General6R};

fn same(q: Vector<f64, 6>, other: Vector<f64, 6>) -> bool {
    angle_gap(q, other).iter().all(|d| d.abs() < ANGLE_TOLERANCE)
}

fn compare(chain: Chain<f64, 6>) {
    let analytic = AnalyticSeeds::new(&chain).expect("a quartic IK family");
    let general = General6R::new(&chain).expect("a nonredundant 6R arm");
    for q in [
        Vector([0.3, -0.7, 1.1, 0.4, -0.9, 0.6]),
        Vector([-1.4, 0.5, -0.8, 1.7, 0.35, -1.2]),
        Vector([0.1, 0.6, -1.7, 0.8, 0.2, 2.4]),
        Vector([core::f64::consts::PI, -0.7, 1.1, 0.4, -0.9, 0.6]),
    ] {
        let target = chain.forward(&q);
        let seeds: Vec<_> = analytic.starts(&target).map(Vector).collect();
        let roots = general.solve(&target);
        assert!(seeds.iter().any(|joint| same(*joint, q)));
        assert_same_branches(&seeds, roots, same);
        // Match the quartic solver tests’ 1e−12 budget (about 4500 ε on
        // metre-scale arms) for root recovery and the forward product.
        for joint in seeds {
            assert!((chain.forward(&joint).inverse() * target).log().norm() < 1e-12);
        }
    }
}

#[test]
fn sp5_seeds_match_continuation_for_a_skew_elbow() {
    let chain = robots::industrial();
    let mut screws = *chain.screws();
    screws[2] = Screw::revolute(Vec3::new(0.3, 1.0, 0.4), Vec3::new(0.2, 0.1, 1.2));
    compare(Chain::new(screws, chain.home()));
}

#[test]
fn sp6_seeds_match_continuation_for_an_offset_wrist() {
    let chain = robots::ur5();
    let mut screws = *chain.screws();
    screws[5] = Screw::revolute(Vec3::unit(1), Vec3::new(0.932, 0.0, -0.006));
    compare(Chain::new(screws, chain.home()));
}
