//! Every factor's analytic Jacobian against central differences on the chart coordinates.

use std::sync::Arc;

use liebe::kinematics::proximity::{Capsule, DistanceQuery, ShapePair, Sphere};
use liebe::kinematics::{Screw, Tree, task};
use liebe::{LieGroup, Manifold, Se3, So3, Vec3, Vector};
use proptest::prelude::*;

use super::chart::Chart;
use super::factors::{Branch, Model, PriorFactor, SeparationFactor};
use super::goal::{Anchor, Query};
use crate::check::max_jacobian_error;
use crate::{Factor, Key, Keys, Problem, Values};

/// A two-branch tree mixing every joint kind, under every chart kind.
fn tree() -> (Tree<f64>, [Chart<f64>; 5]) {
    let v = Vec3::new;
    let mut tree = Tree::new();
    let base =
        tree.add(None, Screw::revolute(v(0.0, 0.0, 1.0), v(0.0, 0.0, 0.0)), Se3::IDENTITY).unwrap();
    let lift = tree.add(Some(base), Screw::prismatic(v(0.0, 0.0, 1.0)), Se3::IDENTITY).unwrap();
    let home = Se3::new(So3::exp(Vector([0.2, -0.1, 0.4])), v(0.8, 0.1, 0.5));
    let _ = tree
        .add(Some(lift), Screw::helical(v(1.0, 0.0, 1.0), v(0.3, 0.0, 0.5), 0.05), home)
        .unwrap();
    let elbow =
        tree.add(Some(base), Screw::revolute(v(0.0, 1.0, 0.0), v(0.4, 0.0, 0.2)), home).unwrap();
    let _ =
        tree.add(Some(elbow), Screw::revolute(v(1.0, 0.0, 0.0), v(0.9, 0.0, 0.2)), home).unwrap();
    let charts = [
        Chart::Free,
        Chart::new(-0.5, 1.5),
        Chart::new(-1.0, f64::INFINITY),
        Chart::new(f64::NEG_INFINITY, 2.0),
        Chart::new(-2.0, 2.0),
    ];
    (tree, charts)
}

fn setup(phi: [f64; 5]) -> (Problem<f64>, Arc<Model<f64>>) {
    let (tree, charts) = tree();
    let mut problem = Problem::new();
    let variables =
        charts.into_iter().zip(phi).map(|(chart, p)| problem.add_variable(chart.at(p))).collect();
    let model = Arc::new(Model { tree: Arc::new(tree), variables });
    (problem, model)
}

/// Coordinates on both sides of the limits, so the mirrored branches are checked too, but
/// never so close to a fold that the difference stencil straddles it.
fn coordinates() -> impl Strategy<Value = [f64; 5]> {
    let charts = tree().1;
    proptest::array::uniform5(-3.5..3.5).prop_filter("away from the folds", move |phi| {
        charts.iter().zip(phi).all(|(c, &p)| c.at(p - 1e-4).slope() == c.at(p + 1e-4).slope())
    })
}

fn target() -> impl Strategy<Value = Se3<f64>> {
    (proptest::array::uniform3(-2.0..2.0), proptest::array::uniform3(-1.0..1.0))
        .prop_map(|(w, t)| Se3::new(So3::exp(Vector(w)), Vec3::new(t[0], t[1], t[2])))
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
            let branch = Branch::new(model.clone(), model.tree.joint(link).unwrap());
            if !clear_of_the_cut_locus(&branch, &problem, &t) {
                continue;
            }
            let weight = Vector([2.0, 2.0, 2.0, 0.5, 0.5, 0.5]);
            let factor = branch.task(weight, move |pose| task::pose(pose, &t));
            prop_assert!(max_jacobian_error(&factor, problem.values(), H) < TOLERANCE);
        }
    }

    #[test]
    fn position_factor_jacobians_match_central_differences(phi in coordinates(), t in target()) {
        let (problem, model) = setup(phi);
        for link in [2, 4] {
            let branch = Branch::new(model.clone(), model.tree.joint(link).unwrap());
            let factor = branch.task(Vector([3.0; 3]), move |pose| task::position(pose, t.translation()));
            prop_assert!(max_jacobian_error(&factor, problem.values(), H) < TOLERANCE);
        }
    }

    #[test]
    fn orientation_factor_jacobians_match_central_differences(phi in coordinates(), t in target()) {
        let (problem, model) = setup(phi);
        for link in [2, 4] {
            let branch = Branch::new(model.clone(), model.tree.joint(link).unwrap());
            if !clear_of_the_cut_locus(&branch, &problem, &t) {
                continue;
            }
            let factor = branch.task(Vector([0.7; 3]), move |pose| task::orientation(pose, &t.rotation()));
            prop_assert!(max_jacobian_error(&factor, problem.values(), H) < TOLERANCE);
        }
    }

    #[test]
    fn prior_factor_jacobians_match_central_differences(phi in coordinates()) {
        let (problem, model) = setup(phi);
        for &variable in &model.variables {
            let factor = PriorFactor { variable, rest: 0.3, weight: 1.5 };
            prop_assert!(max_jacobian_error(&factor, problem.values(), H) < TOLERANCE);
        }
    }
}

#[test]
fn branch_pose_matches_tree_forward_kinematics() {
    let phi = [0.3, -0.8, 1.1, -0.2, 0.9];
    let (problem, model) = setup(phi);
    let q: Vec<_> = model.variables.iter().map(|&id| problem[id].q()).collect();
    let poses = model.tree.forward(&q);
    for link in model.tree.joints() {
        let pose = Branch::new(model.clone(), link).pose(problem.values());
        assert!(pose.boxminus(&poses[link.index()]).norm() < 1e-14);
    }
}

#[test]
fn problems_sharing_a_tree_keep_independent_limits() {
    use super::IkProblem;
    use crate::LmOptions;

    let tree = Arc::new(tree().0);
    let joint = tree.joint(1).unwrap();
    let free = IkProblem::from(Arc::clone(&tree));
    let fixed = free.clone().limit(joint, 0.5, 0.5);
    assert_eq!(Arc::strong_count(&tree), 3);
    let solve = |problem: &IkProblem<_>| problem.solve(&[0.0; 5], &LmOptions::default());
    assert_eq!(solve(&fixed).q()[joint.index()], 0.5);
    assert_eq!(solve(&free).q()[joint.index()], 0.0);
}

// ---- Separation ----------------------------------------------------------------------------

/// A separation factor between two anchors at a given margin.
fn separation(
    model: &Arc<Model<f64>>,
    a: Anchor,
    b: Anchor,
    query: impl DistanceQuery<f64> + Send + Sync + 'static,
    margin: f64,
) -> SeparationFactor<f64> {
    SeparationFactor::new(
        Branch::of(Arc::clone(model), a),
        Branch::of(Arc::clone(model), b),
        Query(Arc::new(query)),
        margin,
        1.7,
    )
}

fn keys_of<F: Factor<f64, 1>>(factor: &F) -> Vec<Key> {
    let mut keys = Vec::new();
    factor.keys().for_each_key(|key| keys.push(key));
    keys
}

/// Whether the residual is smooth at `x` along every coordinate. The distance is only C⁰
/// where the closest features switch, and a central difference across such a kink means
/// nothing, so compare the one-sided slopes first.
fn smooth_at<F: Factor<f64, 1>>(factor: &F, x: &Values<f64>) -> bool {
    let r0 = factor.residual(x)[0];
    let mut perturbed = x.clone();
    keys_of(factor).into_iter().all(|key| {
        let mut slope = |h: f64| {
            perturbed.retract_one(x, key, &[h]);
            let r = factor.residual(&perturbed)[0];
            perturbed.retract_one(x, key, &[0.0]);
            (r - r0) / h
        };
        (slope(1e-5) - slope(-1e-5)).abs() < 1e-3
    })
}

proptest! {
    #[test]
    fn separation_jacobians_match_central_differences(phi in coordinates()) {
        let (problem, model) = setup(phi);
        let v = Vec3::new;
        let capsule = Capsule::new(v(0.0, 0.0, 0.0), v(0.3, 0.1, 0.4), 0.05);
        let ball = Sphere::new(v(0.2, -0.1, 0.1), 0.08);
        let obstacle = Capsule::new(v(-1.0, 2.0, 0.5), v(1.0, 2.5, 0.0), 0.1);
        let link2 = Anchor::Link(model.tree.joint(2).unwrap());
        let link4 = Anchor::Link(model.tree.joint(4).unwrap());
        // Links 2 and 4 share joint 0, whose column must add both contributions.
        let cases = [
            separation(&model, link2, link4, ShapePair::new(capsule, ball), 50.0),
            separation(&model, link4, Anchor::World, ShapePair::new(capsule, obstacle), 50.0),
            separation(&model, Anchor::World, link2, ShapePair::new(obstacle, ball), 50.0),
        ];
        for factor in &cases {
            if smooth_at(factor, problem.values()) {
                prop_assert!(max_jacobian_error(factor, problem.values(), H) < 1e-6);
            }
        }
    }
}

#[test]
fn shared_ancestors_are_listed_once() {
    let (_, model) = setup([0.1, 0.2, 0.3, 0.4, 0.5]);
    let ball = Sphere::new(Vec3::zeros(), 0.1);
    let (link2, link4) =
        (Anchor::Link(model.tree.joint(2).unwrap()), Anchor::Link(model.tree.joint(4).unwrap()));
    let factor = separation(&model, link2, link4, ShapePair::new(ball, ball), 50.0);
    // Link 2's path is 0, 1, 2 and link 4's is 0, 3, 4: five distinct joints.
    assert_eq!(keys_of(&factor).len(), 5);
}

#[test]
fn shared_joint_column_adds_both_branches() {
    // Two balls make the distance smooth everywhere, so no kink filter is needed here.
    let (problem, model) = setup([0.1, 0.2, 0.3, 0.4, 0.5]);
    let ball = Sphere::new(Vec3::new(0.1, 0.2, 0.0), 0.1);
    let (link2, link4) =
        (Anchor::Link(model.tree.joint(2).unwrap()), Anchor::Link(model.tree.joint(4).unwrap()));
    let factor = separation(&model, link2, link4, ShapePair::new(ball, ball), 50.0);
    assert!(factor.residual(problem.values())[0] > 0.0);
    assert!(max_jacobian_error(&factor, problem.values(), H) < 1e-7);
}

#[test]
fn separation_is_inactive_beyond_the_margin() {
    let (problem, model) = setup([0.1, 0.2, 0.3, 0.4, 0.5]);
    let ball = Sphere::new(Vec3::zeros(), 0.01);
    let link2 = Anchor::Link(model.tree.joint(2).unwrap());
    let factor = separation(&model, link2, Anchor::World, ShapePair::new(ball, ball), 1e-3);
    assert_eq!(factor.residual(problem.values())[0], 0.0);
    assert_eq!(max_jacobian_error(&factor, problem.values(), H), 0.0);
}

#[test]
fn separation_residual_and_jacobian_share_one_query_per_pose() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use liebe::kinematics::proximity::Contact;

    use crate::LevenbergMarquardt;

    struct CountedPair {
        calls: Arc<AtomicUsize>,
        pair: ShapePair<f64>,
    }

    impl DistanceQuery<f64> for CountedPair {
        fn query(&self, a: &Se3<f64>, b: &Se3<f64>, margin: f64) -> Option<Contact<f64>> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            self.pair.query(a, b, margin)
        }
    }

    let (mut problem, model) = setup([0.0; 5]);
    let link = Anchor::Link(model.tree.joint(1).unwrap());
    let ball = Sphere::new(Vec3::zeros(), 0.1);
    let calls = Arc::new(AtomicUsize::new(0));
    let query = CountedPair { calls: Arc::clone(&calls), pair: ShapePair::new(ball, ball) };
    let factor = separation(&model, link, Anchor::World, query, 0.5);
    problem.add_factor(factor);

    let mut solver = LevenbergMarquardt::default();
    solver.options.max_iterations = 0;
    // At a fixed iterate LM evaluates the residual and then its Jacobian.
    // Move between active and inactive clearances, including a return to the start.
    for phi in [0.25, 1.0, 0.25] {
        problem[model.variables[1]] = Chart::new(-0.5, 1.5).at(phi);
        let _ = solver.solve(&mut problem);
        assert_eq!(calls.swap(0, Ordering::Relaxed), 1);
    }
}

#[cfg(feature = "parry")]
mod parry {
    use parry3d_f64::shape::SharedShape;

    use super::*;
    use crate::parry::ParryPair;

    proptest! {
        /// The gradient liebe derives from parry's witnesses matches central differences
        /// for a ball against a box, which is C¹ outside the box.
        #[test]
        fn parry_separation_jacobians_match_central_differences(phi in coordinates()) {
            let (problem, model) = setup(phi);
            let rotation = So3::exp(Vector([0.3, 0.2, -0.4]));
            let offset = Se3::new(rotation, Vec3::new(0.0, 3.0, 1.0));
            let pair = ParryPair::new(SharedShape::ball(0.1), SharedShape::cuboid(0.4, 0.3, 0.2))
                .with_offsets(Se3::IDENTITY, offset);
            let link = Anchor::Link(model.tree.joint(4).unwrap());
            let factor = separation(&model, link, Anchor::World, pair, 50.0);
            prop_assert!(max_jacobian_error(&factor, problem.values(), H) < 1e-6);
        }
    }
}

mod partial {
    use liebe::{Line, Matrix, Plane};

    use super::*;

    // Sweep both hemispheres up to the cut locus, keeping the angular error known.
    fn angled(pose: &Se3<f64>, local: Vec3<f64>, angle: f64) -> Vec3<f64> {
        let axis = local.normalized();
        let tangent = axis.tangent_basis().column(0);
        pose.rotation() * (axis * angle.cos() + tangent * angle.sin())
    }

    fn check_task<const D: usize>(
        problem: &Problem<f64>,
        branch: Branch<f64>,
        weight: Vector<f64, D>,
        task: impl Fn(&Se3<f64>) -> (Vector<f64, D>, Matrix<f64, D, 6>) + 'static,
    ) {
        let factor = branch.task(weight, task);
        let error = max_jacobian_error(&factor, problem.values(), H);
        assert!(error < TOLERANCE, "Jacobian discrepancy {error:e}");
    }

    proptest! {
        #[test]
        fn axis_jacobian_matches_central_differences(phi in coordinates(), angle in -3.0..3.0) {
            let (problem, model) = setup(phi);
            let branch = Branch::new(model.clone(), model.tree.joint(2).unwrap());
            let local = Vec3::new(0.5, -0.2, 1.0);
            let axis = angled(&branch.pose(problem.values()), local, angle) * 3.0;
            let weight = Vector([2.0, 2.0, 2.0, 0.5, 0.5]);
            check_task(&problem, branch, weight, move |pose| {
                task::axis_with(pose, local, Vec3::new(0.4, -0.2, 1.2), axis)
            });
        }

        #[test]
        fn look_at_jacobian_matches_central_differences(phi in coordinates(), angle in -3.0..3.0) {
            let (problem, model) = setup(phi);
            let branch = Branch::new(model.clone(), model.tree.joint(4).unwrap());
            let pose = branch.pose(problem.values());
            let local = Vec3::new(1.2, 0.5, -0.4);
            let point = pose.translation() + angled(&pose, local, angle) * 1.7;
            check_task(&problem, branch, Vector([0.7; 2]), move |pose| {
                task::look_at(pose, local, point)
            });
        }

        #[test]
        fn line_jacobian_matches_central_differences(phi in coordinates(), t in target()) {
            let (problem, model) = setup(phi);
            let line = Line::through(t.translation(), t.rotation() * Vec3::new(0.2, 0.7, -2.0));
            let branch = Branch::new(model.clone(), model.tree.joint(2).unwrap());
            check_task(&problem, branch, Vector([1.6; 2]), move |pose| {
                task::on_line(pose, Vec3::new(0.8, 0.3, -0.2), line)
            });
        }

        #[test]
        fn plane_jacobian_matches_central_differences(phi in coordinates(), t in target()) {
            let (problem, model) = setup(phi);
            let plane = Plane::from_normal(t.rotation() * Vec3::new(-3.0, 0.1, 0.3), -1.2);
            let branch = Branch::new(model.clone(), model.tree.joint(4).unwrap());
            check_task(&problem, branch, Vector([2.1]), move |pose| {
                task::on_plane(pose, Vec3::new(-0.2, 0.3, 0.1), plane)
            });
        }
    }
}

proptest! {
    #[test]
    fn relative_pose_jacobians_match_both_branches_and_common_ancestors(
        phi in coordinates(), angle in -3.0..3.0,
    ) {
        use super::factors::RelativeFactor;

        let (problem, model) = setup(phi);
        let offset = Se3::new(
            So3::from_axis_angle(Vec3::new(0.4, 0.2, -0.8), angle),
            Vec3::new(-0.3, 0.6, 0.1),
        );
        for (i, j) in [(2, 4), (1, 2), (4, 0), (2, 2)] {
            let a = Branch::new(model.clone(), model.tree.joint(i).unwrap());
            let b = Branch::new(model.clone(), model.tree.joint(j).unwrap());
            let current = a.pose(problem.values()).inverse() * b.pose(problem.values());
            let factor = RelativeFactor {
                a,
                b,
                a_from_b: current * offset.inverse(),
                weight: Vector([1.5, 1.5, 1.5, 0.7, 0.7, 0.7]),
            };
            let error = max_jacobian_error(&factor, problem.values(), H);
            prop_assert!(error < TOLERANCE, "links {i} and {j}, discrepancy {error:e}");
        }
    }
}
