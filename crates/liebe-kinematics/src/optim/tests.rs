//! Every factor's analytic Jacobian against central differences on the chart coordinates.

use alloc::rc::Rc;
use alloc::vec::Vec;

use liebe_core::{LieGroup, Se3, So3, Vec3, Vector};
use liebe_optim::Problem;
use liebe_optim::check::max_jacobian_error;
use proptest::prelude::*;

use super::chart::Chart;
use super::factors::{Branch, Model, OrientationFactor, PoseFactor, PositionFactor, PriorFactor};
use crate::screw::Screw;
use crate::tree::{JointId, Tree};

/// A two-branch tree mixing every joint kind, under every chart kind.
fn tree() -> (Tree<f64>, [Chart<f64>; 5]) {
    let v = Vec3::new;
    let mut tree = Tree::new();
    let base = tree.add(None, Screw::revolute(v(0.0, 0.0, 1.0), v(0.0, 0.0, 0.0)), Se3::IDENTITY);
    let lift = tree.add(Some(base), Screw::prismatic(v(0.0, 0.0, 1.0)), Se3::IDENTITY);
    let home = Se3::from_rotation_translation(So3::exp(Vector([0.2, -0.1, 0.4])), v(0.8, 0.1, 0.5));
    tree.add(Some(lift), Screw::helical(v(1.0, 0.0, 1.0), v(0.3, 0.0, 0.5), 0.05), home);
    let elbow = tree.add(Some(base), Screw::revolute(v(0.0, 1.0, 0.0), v(0.4, 0.0, 0.2)), home);
    tree.add(Some(elbow), Screw::revolute(v(1.0, 0.0, 0.0), v(0.9, 0.0, 0.2)), home);
    let charts = [
        Chart::Free,
        Chart::new(-0.5, 1.5),
        Chart::new(-1.0, f64::INFINITY),
        Chart::new(f64::NEG_INFINITY, 2.0),
        Chart::new(-2.0, 2.0),
    ];
    (tree, charts)
}

fn setup(phi: [f64; 5]) -> (Problem<f64>, Rc<Model<f64>>) {
    let (tree, charts) = tree();
    let mut problem = Problem::new();
    let variables: Vec<_> = phi.iter().map(|&p| problem.add_variable(Vector([p]))).collect();
    let model = Rc::new(Model { tree, charts: charts.into(), variables: variables.into() });
    (problem, model)
}

/// Coordinates on both sides of the limits, so the mirrored branches are checked too, but
/// never so close to a fold that the difference stencil straddles it.
fn coordinates() -> impl Strategy<Value = [f64; 5]> {
    let charts = tree().1;
    proptest::array::uniform5(-3.5..3.5).prop_filter("away from the folds", move |phi| {
        charts.iter().zip(phi).all(|(c, &p)| c.slope(p - 1e-4) == c.slope(p + 1e-4))
    })
}

fn target() -> impl Strategy<Value = Se3<f64>> {
    (proptest::array::uniform3(-2.0..2.0), proptest::array::uniform3(-1.0..1.0)).prop_map(
        |(w, t)| Se3::from_rotation_translation(So3::exp(Vector(w)), Vec3::new(t[0], t[1], t[2])),
    )
}

const H: f64 = 1e-6;

/// `log` jumps at a rotation error of `π`, so no finite difference is meaningful there.
fn clear_of_the_cut_locus(branch: &Branch<f64>, problem: &Problem<f64>, t: &Se3<f64>) -> bool {
    let pose = branch.pose(problem.values());
    (t.rotation().inverse() * pose.rotation()).angle() < core::f64::consts::PI - 0.05
}
const TOLERANCE: f64 = 1e-7;

proptest! {
    #[test]
    fn pose_factor_jacobians_match_central_differences(phi in coordinates(), t in target()) {
        let (problem, model) = setup(phi);
        for link in [2, 4] {
            let branch = Branch::new(model.clone(), JointId(link));
            if !clear_of_the_cut_locus(&branch, &problem, &t) {
                continue;
            }
            let factor = PoseFactor {
                branch,
                target_inverse: t.inverse(),
                weight: Vector([2.0, 2.0, 2.0, 0.5, 0.5, 0.5]),
            };
            prop_assert!(max_jacobian_error(&factor, problem.values(), H) < TOLERANCE);
        }
    }

    #[test]
    fn position_factor_jacobians_match_central_differences(phi in coordinates(), t in target()) {
        let (problem, model) = setup(phi);
        for link in [2, 4] {
            let factor = PositionFactor {
                branch: Branch::new(model.clone(), JointId(link)),
                target: t.translation(),
                weight: 3.0,
            };
            prop_assert!(max_jacobian_error(&factor, problem.values(), H) < TOLERANCE);
        }
    }

    #[test]
    fn orientation_factor_jacobians_match_central_differences(phi in coordinates(), t in target()) {
        let (problem, model) = setup(phi);
        for link in [2, 4] {
            let branch = Branch::new(model.clone(), JointId(link));
            if !clear_of_the_cut_locus(&branch, &problem, &t) {
                continue;
            }
            let factor = OrientationFactor {
                branch,
                target_inverse: t.rotation().inverse(),
                weight: 0.7,
            };
            prop_assert!(max_jacobian_error(&factor, problem.values(), H) < TOLERANCE);
        }
    }

    #[test]
    fn prior_factor_jacobians_match_central_differences(phi in coordinates()) {
        let (problem, model) = setup(phi);
        for joint in 0..5 {
            let factor = PriorFactor { model: model.clone(), joint: JointId(joint), rest: 0.3, weight: 1.5 };
            prop_assert!(max_jacobian_error(&factor, problem.values(), H) < TOLERANCE);
        }
    }
}

#[test]
fn branch_pose_matches_tree_forward_kinematics() {
    let phi = [0.3, -0.8, 1.1, -0.2, 0.9];
    let (problem, model) = setup(phi);
    let q: Vec<_> = (0..5).map(|j| model.charts[j].joint(phi[j])).collect();
    let poses = model.tree.forward(&q);
    for link in 0..5 {
        let pose = Branch::new(model.clone(), JointId(link)).pose(problem.values());
        assert!(pose.boxminus(&poses[link]).norm() < 1e-14);
    }
}
