//! Floating-base dynamics checked with space-frame kinematics, a local-coordinate
//! Lagrangian and a zero-gravity trajectory.

#[path = "../../liebe-core/tests/common/mod.rs"]
mod common;

use common::{any_vector, rotation_vector, stress_angle};
use liebe::dynamics::multibody::{
    Base, CenterOfMass, FloatingBase, Link, Multibody, SpatialInertia, World,
};
use liebe::frames::{Transform, Twist, Wrench};
use liebe::kinematics::{JointId, Screw, Tree};
use liebe::numeric::central_difference;
use liebe::{LieGroup, LieJacobian, Manifold, Mat3, Matrix, Se3, So3, Vec3, Vector, assert_close};
use proptest::prelude::*;

const N: usize = 5;
const D: usize = 6 + N;
type Joints = Vector<f64, N>;
type Generalized = Vector<f64, D>;
type Pose = Transform<World, Base>;
type Mass = Matrix<f64, D, D>;

const GRAVITY: Vec3<f64> = Vector([0.5, -1.0, -9.8]);
const Q: Joints = Vector([0.65, -0.18, 0.2, -0.35, 0.1]);
const RATE: Generalized = Vector([0.4, 0.1, -0.5, -0.4, 0.6, -0.2, 0.3, 0.2, -0.1, -0.7, 0.2]);
const EPS: f64 = f64::EPSILON;

fn pose() -> Pose {
    Transform::new(Se3::new(So3::exp(Vector([0.5, 0.6, -0.7])), Vector([1.8, -0.2, 0.7])))
}

fn motion(rate: &Generalized) -> (Twist<Base>, &[f64]) {
    (Twist::new(rate.segment(0)), &rate[6..])
}

fn joints(entries: &[f64]) -> Joints {
    Vector(entries.try_into().expect("one entry per joint"))
}

fn inertia(mass: f64) -> SpatialInertia<f64> {
    let rotational = Matrix([[0.2, -0.01, 0.03], [-0.01, 0.26, 0.02], [0.03, 0.02, 0.25]]);
    SpatialInertia::new(mass, Vector([0.12, -0.08, 0.03]), rotational * mass)
}

fn base() -> SpatialInertia<f64> {
    inertia(2.8)
}

fn links() -> [SpatialInertia<f64>; N] {
    [1.1, 0.8, 0.6, 1.4, 0.7].map(inertia)
}

/// Two distinct roots on the same platform and a fork below the first root.
fn tree() -> Tree<f64> {
    let mut tree = Tree::new();
    let mut add = |parent, screw, position| {
        let home = Se3::new(So3::exp(position * 0.7), position);
        tree.add(parent, screw, home).expect("parent inserted first")
    };
    let x = Vec3::unit(0);
    let y = Vec3::unit(1);
    let z = Vec3::unit(2);
    let arm = add(None, Screw::revolute(x + z, y), x * 0.4);
    let _rail = add(None, Screw::prismatic(y - x), z * 0.6);
    let shaft = add(Some(arm), Screw::helical(y, x, 0.05), x - y * 0.3);
    let _finger = add(Some(arm), Screw::revolute(z, x), x + z * 0.2);
    let _tip = add(Some(shaft), Screw::prismatic(y + z), x + y);
    tree
}

fn model(gravity: Vec3<f64>) -> FloatingBase<f64> {
    FloatingBase::new(Multibody::new(&tree(), &links(), gravity), base())
}

/// Each column perturbs a single screw, so the relative log is linear in the
/// step up to the half-turn cut. A quarter-unit step keeps roundoff small.
fn jacobian(tree: &Tree<f64>, link: JointId, q: Joints) -> Matrix<f64, 6, D> {
    central_difference(
        |delta: Generalized| {
            let world_from_base = pose().get().boxplus(delta.segment(0));
            let moved = q + delta.segment(6);
            world_from_base * tree.forward(&moved.0)[link.index()]
        },
        0.25,
    )
}

#[test]
fn link_poses_and_body_jacobians_match_space_frame_differences() {
    let tree = tree();
    let robot = model(GRAVITY);
    let poses = robot.forward((pose(), &Q.0));
    let reference = tree.forward(&Q.0);
    for link in tree.joints() {
        let i = link.index();
        let expected = *pose().get() * reference[i];
        // Three joint products and the base pose in opposite evaluation orders.
        assert_close!(poses[i].get().boxminus(&expected), Vector::zeros(), 64.0 * EPS);
        let columns = robot.body_jacobian(link, &Q.0);
        let measured = jacobian(&tree, link, Q);
        // The differenced body log divides the placement error by 2h = 1/2.
        for (k, column) in columns.iter().enumerate() {
            assert_close!(column.into_inner(), measured.column(k), 192.0 * EPS);
        }
    }
}

/// Euclidean inertia in the chart (T exp(ξ), q+δq). Its base rate map is Jᵣ(ξ).
fn metric(tree: &Tree<f64>, delta: Generalized) -> Mass {
    let q = Q + delta.segment(6);
    let mut rate_map = Mass::identity();
    rate_map.set_block(0, 0, &Se3::right_jacobian(delta.segment(0)));
    let mut mass = Mass::zeros();
    mass.set_block(0, 0, &base().to_matrix());
    for (link, inertia) in tree.joints().zip(links()) {
        let j = jacobian(tree, link, q);
        mass += j.transpose() * inertia.to_matrix() * j;
    }
    rate_map.transpose() * mass * rate_map
}

/// World potential from the positions of the individual centres of mass.
fn potential(tree: &Tree<f64>, delta: Generalized) -> f64 {
    let world_from_base = pose().get().boxplus(delta.segment(0));
    let q = Q + delta.segment(6);
    let mut moment = (world_from_base * base().center_of_mass()) * base().mass();
    for (base_from_link, inertia) in tree.forward(&q.0).into_iter().zip(links()) {
        let com = world_from_base * (base_from_link * inertia.center_of_mass());
        moment += com * inertia.mass();
    }
    -GRAVITY.dot(&moment)
}

#[test]
fn composite_mass_includes_base_and_all_coupling_columns() {
    let robot = model(GRAVITY);
    let mut reused = [f64::NAN; D * D];
    robot.mass_matrix_into(&mut robot.workspace(), &Q.0, &mut reused);
    let mass = Mass::from_fn(|i, j| reused[i * D + j]);
    assert_eq!(mass, mass.transpose());
    let reference = metric(&tree(), Generalized::zeros());
    // Two factors of the differenced Jacobian per body and a six-body sum.
    assert_close!(mass, reference, 256.0 * EPS * reference.max_abs());
    // Six body energies versus an eleven-term matrix-vector product.
    assert_close!(
        robot.kinetic_energy(&Q.0, motion(&RATE)),
        0.5 * RATE.dot(&(mass * RATE)),
        128.0 * EPS
    );
}

#[test]
fn inverse_dynamics_matches_lagranges_equations_in_a_right_chart() {
    let robot = model(GRAVITY);
    let tree = tree();
    let acceleration = Vector([0.4, 0.0, 0.2, 0.1, -0.05, 0.3, 0.15, -0.2, 0.4, 0.5, -0.6]);
    let (force, tau) = robot.inverse_dynamics((pose(), &Q.0), motion(&RATE), motion(&acceleration));

    // At the chart origin dJᵣ(0)[V] V = −[V,V]/2 = 0, so ξ̈ agrees with V̇.
    let lagrange = |h| {
        let momentum_rate: Matrix<f64, D, 1> = central_difference(
            |Vector([t])| metric(&tree, RATE * t) * (RATE + acceleration * t),
            h,
        );
        let gradient: Matrix<f64, 1, D> = central_difference(
            |delta| {
                Vector([0.5 * RATE.dot(&(metric(&tree, delta) * RATE)) - potential(&tree, delta)])
            },
            h,
        );
        momentum_rate.column(0) - gradient.transpose().column(0)
    };
    let h = 1.0 / 512.0;
    let expected = (lagrange(h) * 4.0 - lagrange(2.0 * h)) * (1.0 / 3.0);
    // Richardson leaves O(h⁴) truncation and O(ε/h) roundoff in each derivative.
    let tolerance = (h.powi(4) + 64.0 * EPS / h) * (1.0 + expected.norm());
    assert_close!(Generalized::concat(force.into_inner(), joints(&tau)), expected, tolerance);
    // Six world-frame projections weighted by mass and gravity.
    assert_close!(
        robot.potential_energy((pose(), &Q.0)),
        potential(&tree, Generalized::zeros()),
        256.0 * EPS
    );
}

#[test]
fn potential_energy_keeps_a_small_link_displacement() {
    let mut tree = Tree::<f32>::new();
    let x = Vec3::unit(0);
    let offset = Se3::from_translation(Vector([32768.0, 32768.0, 0.0]));
    let _far = tree.add(None, Screw::prismatic(x), offset).unwrap();
    let _near = tree.add(None, Screw::prismatic(x), Se3::IDENTITY).unwrap();
    let point = SpatialInertia::point(1.0, Vec3::zeros());
    let model = Multibody::new(&tree, &[point; 2], x - Vec3::unit(1));
    // The offset lies in an equipotential plane. One millimetre is below half an ulp there.
    let q = [0.0, 0.001];
    assert_eq!(model.potential_energy(&q), -q[1]);
    let robot = FloatingBase::new(model, point);
    assert_eq!(robot.potential_energy((Transform::new(offset), &q)), -q[1]);
}

#[test]
fn potential_energy_ignores_overflow_perpendicular_to_gravity() {
    let mut tree = Tree::<f64>::new();
    let x = Vec3::unit(0);
    let offset = Se3::from_translation(Vector([2.0, 1.0, 0.0]));
    for _ in 0..2 {
        let _link = tree.add(None, Screw::prismatic(x), offset).unwrap();
    }
    let point = SpatialInertia::point(5e307, Vec3::zeros());
    let model = Multibody::new(&tree, &[point; 2], -Vec3::unit(1));
    // The combined x moment exceeds f64::MAX. Doubling the y moment is exact.
    let q = [0.0; 2];
    assert_eq!(model.potential_energy(&q), 1e308);
    let robot = FloatingBase::new(model, point);
    let pose = Transform::new(Se3::from_translation(x * 4.0));
    assert_eq!(robot.potential_energy((pose, &q)), 1e308);
}

#[test]
fn potential_energy_keeps_a_small_local_center_of_mass() {
    let offset = Se3::from_translation(Vector([32768.0, 32768.0, 0.0]));
    let mut tree = Tree::<f32>::new();
    let x = Vec3::unit(0);
    let _link = tree.add(None, Screw::prismatic(x), offset).unwrap();
    let point = SpatialInertia::point(1.0, x * 0.001);
    let model = Multibody::new(&tree, &[point], x - Vec3::unit(1));
    assert_eq!(model.potential_energy(&[0.0]), -0.001);
    let robot = FloatingBase::new(model, point);
    assert_eq!(robot.potential_energy((Transform::new(offset), &[0.0])), -0.002);
}

#[test]
fn potential_energy_survives_overflow_and_underflow_of_the_unit_mass_projection() {
    let x = Vec3::unit(0);
    // All powers of two. The unweighted product is 2¹²⁰⁰ or 2⁻¹²⁰⁰, while m g = 1.
    for sign in [1, -1] {
        let mut tree = Tree::<f64>::new();
        let distance = 2.0_f64.powi(sign * 500);
        let offset = Se3::from_translation(x * distance);
        let _link = tree.add(None, Screw::prismatic(x), offset).unwrap();
        let point = SpatialInertia::point(2.0_f64.powi(-sign * 700), Vec3::zeros());
        let model = Multibody::new(&tree, &[point], x * 2.0_f64.powi(sign * 700));
        assert_eq!(model.potential_energy(&[0.0]), -distance);
        let robot = FloatingBase::new(model, point);
        assert_eq!(robot.potential_energy((Transform::new(offset), &[0.0])), -3.0 * distance);
    }
}

#[test]
fn transverse_components_do_not_mask_an_underflowing_projection() {
    let mut tree = Tree::<f64>::new();
    let mass = 2.0_f64.powi(700);
    let distance = 2.0_f64.powi(-500);
    let offset = Se3::from_translation(Vector([distance, 0.0, mass]));
    let _link = tree.add(None, Screw::prismatic(Vec3::unit(0)), offset).unwrap();
    let point = SpatialInertia::point(mass, Vec3::zeros());
    let model = Multibody::new(&tree, &[point], Vector([mass.recip(), mass, 0.0]));
    // Only x contributes. Scaling either whole vector would overflow in y or z.
    assert_eq!(model.potential_energy(&[0.0]), -distance);
}

#[test]
fn an_equipotential_offset_stays_neutral_when_mass_weighting_overflows() {
    let mut tree = Tree::<f64>::new();
    let displacement = Vector([1.0, 1.0, 0.0]) * 2.0_f64.powi(500);
    let offset = Se3::from_translation(displacement);
    let _link = tree.add(None, Screw::prismatic(Vec3::unit(0)), offset).unwrap();
    let point = SpatialInertia::point(2.0_f64.powi(700), Vec3::zeros());
    let model = Multibody::new(&tree, &[point], Vector([1.0, -1.0, 0.0]));
    // Both x and y would overflow separately. Their difference is exactly zero.
    assert_eq!(model.potential_energy(&[0.0]), 0.0);
    let robot = FloatingBase::new(model, point);
    assert_eq!(robot.potential_energy((Transform::new(offset), &[0.0])), 0.0);
}

#[test]
fn potential_energy_keeps_a_zero_projection_with_a_noninteger_mass() {
    let mut tree = Tree::<f32>::new();
    let offset = Se3::from_translation(Vector([7.0, 3.0, 0.0]));
    let _link = tree.add(None, Screw::prismatic(Vec3::unit(0)), offset).unwrap();
    let point = SpatialInertia::point(1.1, Vec3::zeros());
    let model = Multibody::new(&tree, &[point], Vector([3.0, -7.0, 0.0]));
    // 3·7 − 7·3 is exact before multiplying by the rounded mass.
    assert_eq!(model.potential_energy(&[0.0]), 0.0);
}

#[test]
fn potential_energy_is_zero_at_the_origin_even_when_both_projections_overflow() {
    let mut tree = Tree::<f64>::new();
    let x = Vec3::unit(0);
    let displacement = x * 2.0_f64.powi(500);
    let offset = Se3::from_translation(displacement);
    let _link = tree.add(None, Screw::prismatic(x), offset).unwrap();
    let point = SpatialInertia::point(1.0, -displacement);
    let gravity = x * 2.0_f64.powi(700);
    let model = Multibody::new(&tree, &[point], gravity);
    assert_eq!(model.potential_energy(&[0.0]), 0.0);
    let robot = FloatingBase::new(Multibody::new(&Tree::new(), &[], gravity), point);
    assert_eq!(robot.potential_energy((Transform::new(offset), &[])), 0.0);
}

#[test]
fn external_wrenches_project_onto_joint_and_base_coordinates() {
    let robot = model(GRAVITY);
    let tree = tree();
    let loads = [0.1, -0.5, 0.2, 0.3, 0.6]
        .map(|scale| Wrench::<Link>::new(Vector([0.3, 1.2, -0.7, 0.4, 0.25, 0.8]) * scale));
    let mut ws = robot.workspace();
    let mut tau = [f64::NAN; N];
    let force = robot.inverse_dynamics_into(
        &mut ws,
        (pose(), &Q.0),
        motion(&RATE),
        motion(&RATE),
        Some(&loads),
        &mut tau,
    );
    let mut joint_bias = [f64::NAN; N];
    let bias = robot.bias_forces_into(&mut ws, (pose(), &Q.0), motion(&RATE), &mut joint_bias);
    assert_eq!((bias, joint_bias.to_vec()), robot.bias_forces((pose(), &Q.0), motion(&RATE)));
    let flat = robot.mass_matrix(&Q.0);
    let mass = Mass::from_fn(|i, j| flat[i * D + j]);
    let mut expected = mass * RATE + Generalized::concat(bias.into_inner(), joints(&joint_bias));
    for (link, wrench) in tree.joints().zip(loads) {
        expected -= jacobian(&tree, link, Q).transpose() * wrench.into_inner();
    }
    // The differenced Jacobian multiplies five independent wrenches.
    assert_close!(Generalized::concat(force.into_inner(), joints(&tau)), expected, 512.0 * EPS);

    let mut qdd = [f64::NAN; N];
    let a = robot
        .forward_dynamics_into(
            &mut ws,
            (pose(), &Q.0),
            motion(&RATE),
            (force, &tau),
            Some(&loads),
            &mut qdd,
        )
        .expect("positive articulated inertia");
    // Joint elimination and substitution around a 6×6 base solve.
    assert_close!(Generalized::concat(a.into_inner(), joints(&qdd)), RATE, 256.0 * EPS);
}

proptest! {
    #[test]
    fn articulated_body_solve_inverts_rnea_across_half_turns(
        rotation in rotation_vector(stress_angle()),
        q in any_vector::<N>(1.0),
        rate in any_vector::<D>(1.0),
        effort in any_vector::<D>(3.0),
    ) {
        let robot = model(GRAVITY);
        let pose = Transform::new(Se3::from_rotation(So3::exp(rotation)));
        let wrench = Wrench::new(effort.segment(0));
        let (a, qdd) = robot.forward_dynamics(
            (pose, &q.0), motion(&rate), (wrench, &effort[6..]),
        ).expect("positive articulated inertia");
        let (force, tau) = robot.inverse_dynamics((pose, &q.0), motion(&rate), (a, &qdd));
        // Account for cancellation against gravity in a six-body tree.
        let scale = effort.norm() + GRAVITY.norm() * base().mass();
        assert_close!(Generalized::concat(force.into_inner(), joints(&tau)), effort, 128.0 * EPS * scale);
    }
}

#[test]
fn centroidal_columns_are_individual_momenta_referred_to_the_com() {
    let robot = model(GRAVITY);
    let tree = tree();
    let (centroidal, columns) = robot.centroidal((pose(), &Q.0), motion(&RATE));
    let poses = tree.forward(&Q.0);
    let world_from_base = *pose().get();
    let mut total = world_from_base * base();
    for (&placement, inertia) in poses.iter().zip(links()) {
        total += (world_from_base * placement) * inertia;
    }
    let com = total.center_of_mass();
    let com_from_world = Se3::from_translation(-com);
    // The independent inertia shift goes through the world origin.
    assert_close!(centroidal.center_of_mass(), com, 32.0 * EPS);
    let inertia = (com_from_world * total).to_matrix();
    assert_close!(centroidal.inertia().to_matrix(), inertia, 64.0 * EPS * total.mass());

    let mut expected = Matrix::<f64, 6, D>::zeros();
    let base_from_com = (com_from_world * world_from_base).inverse();
    expected.set_block(0, 0, &(base_from_com.adjoint().transpose() * base().to_matrix()));
    for (link, inertia) in tree.joints().zip(links()) {
        let link_from_com = poses[link.index()].inverse() * base_from_com;
        expected +=
            link_from_com.adjoint().transpose() * inertia.to_matrix() * jacobian(&tree, link, Q);
    }
    let matrix = Matrix::from_fn(|i, j| columns[j].get()[i]);
    // Sum six adjoint products with differenced Jacobians.
    let tolerance = 128.0 * EPS * total.mass();
    assert_close!(matrix, expected, tolerance);
    assert_close!(centroidal.momentum().into_inner(), expected * RATE, tolerance);
}

#[derive(Clone, Copy)]
struct State {
    pose: Pose,
    q: Joints,
    rate: Generalized,
}

impl State {
    /// One classical RK4 step in a chart centred on the current configuration.
    fn step(self, robot: &FloatingBase<f64>, tau: Joints, h: f64) -> Self {
        let moved = |delta: Generalized, rate| Self {
            pose: Transform::new(self.pose.get().boxplus(delta.segment(0))),
            q: self.q + delta.segment(6),
            rate,
        };
        let derivative = |delta: Generalized, rate: Generalized| {
            let state = moved(delta, rate);
            let (a, qdd) = robot
                .forward_dynamics((state.pose, &state.q.0), motion(&rate), (Wrench::ZERO, &tau.0))
                .expect("positive articulated inertia");
            let mut chart_rate = rate;
            chart_rate
                .set_segment(0, &(Se3::right_jacobian_inv(delta.segment(0)) * rate.segment(0)));
            (chart_rate, Generalized::concat(a.into_inner(), joints(&qdd)))
        };
        let half = h / 2.0;
        let (k1, b1) = derivative(Generalized::zeros(), self.rate);
        let (k2, b2) = derivative(k1 * half, self.rate + b1 * half);
        let (k3, b3) = derivative(k2 * half, self.rate + b2 * half);
        let (k4, b4) = derivative(k3 * h, self.rate + b3 * h);
        moved(
            (k1 + (k2 + k3) * 2.0 + k4) * (h / 6.0),
            self.rate + (b1 + (b2 + b3) * 2.0 + b4) * (h / 6.0),
        )
    }

    fn momentum(self, robot: &FloatingBase<f64>) -> Wrench<World> {
        let (centroidal, _) = robot.centroidal((self.pose, &self.q.0), motion(&self.rate));
        let world_from_com = Transform::<World, CenterOfMass>::new(Se3::from_translation(
            centroidal.center_of_mass(),
        ));
        world_from_com * centroidal.momentum()
    }
}

#[test]
fn internal_actuation_preserves_world_momentum_in_zero_gravity() {
    let robot = model(Vec3::zeros());
    let start = State { pose: pose(), q: Q, rate: RATE };
    let initial = start.momentum(&robot);
    let energy = robot.kinetic_energy(&Q.0, motion(&RATE));
    let h = 1.0 / 1024.0;
    for tau in [Joints::zeros(), Vector([0.1, -0.2, 0.05, 0.4, -0.15])] {
        let mut state = start;
        for _ in 0..128 {
            state = state.step(&robot, tau, h);
        }
        // Global RK4 error O(h⁴) plus 128 steps of pose composition.
        let tolerance = h.powi(4) + 128.0 * 32.0 * EPS;
        let final_momentum = state.momentum(&robot);
        assert_close!(
            final_momentum.into_inner(),
            initial.into_inner(),
            tolerance * initial.get().norm()
        );
        let work = tau.dot(&(state.q - Q));
        let final_energy = robot.kinetic_energy(&state.q.0, motion(&state.rate));
        assert_close!(final_energy, energy + work, tolerance * energy);
    }
}

#[test]
fn rotating_free_body_in_uniform_gravity_has_the_body_velocity_derivative() {
    let uniform = SpatialInertia::new(2.0, Vec3::zeros(), Mat3::identity());
    let robot = FloatingBase::new(Multibody::new(&Tree::new(), &[], GRAVITY), uniform);
    let velocity = Twist::new(RATE.segment(0));
    let (a, qdd) = robot
        .forward_dynamics((pose(), &[]), (velocity, &[]), (Wrench::ZERO, &[]))
        .expect("the base has positive mass and rotational inertia");
    let g = pose().get().rotation().inverse() * GRAVITY;
    let expected = g - velocity.angular().cross(&velocity.linear());
    // Roundoff in solving the diagonal inertia system.
    assert_close!(a.linear(), expected, 8.0 * EPS);
    assert_eq!(a.angular(), Vec3::zeros());
    assert!(qdd.is_empty());
}

#[test]
fn singular_articulated_inertias_have_no_unique_acceleration() {
    let free = FloatingBase::new(
        Multibody::new(&Tree::new(), &[], GRAVITY),
        SpatialInertia::point(1.0, Vec3::zeros()),
    );
    assert!(
        free.forward_dynamics((pose(), &[]), (Twist::ZERO, &[]), (Wrench::ZERO, &[])).is_none()
    );

    let mut tree = Tree::new();
    let _slide = tree.add(None, Screw::prismatic(Vec3::unit(0)), Se3::IDENTITY).expect("root");
    let empty = Multibody::new(&tree, &[SpatialInertia::ZERO], GRAVITY);
    let robot = FloatingBase::new(empty, base());
    assert!(
        robot
            .forward_dynamics((pose(), &[0.0]), (Twist::ZERO, &[0.0]), (Wrench::ZERO, &[0.0]))
            .is_none()
    );
}

#[test]
fn nonfinite_loads_are_reported_by_the_articulated_solve() {
    let mut tau = Joints::zeros();
    tau[2] = f64::NAN;
    let robot = model(GRAVITY);
    assert!(
        robot.forward_dynamics((pose(), &Q.0), motion(&RATE), (Wrench::ZERO, &tau.0)).is_none()
    );
}

#[test]
fn f32_slider_recoil_balances_the_internal_force() {
    let mut tree = Tree::<f32>::new();
    let x = Vec3::unit(0);
    let _slide = tree.add(None, Screw::prismatic(x), Se3::IDENTITY).expect("root");
    let slider = SpatialInertia::point(1.2, Vec3::zeros());
    let base = SpatialInertia::new(2.4, Vec3::zeros(), Mat3::identity());
    let robot = FloatingBase::new(Multibody::new(&tree, &[slider], Vec3::zeros()), base);
    let pose = Transform::new(Se3::IDENTITY);
    let (a, qdd) = robot
        .forward_dynamics((pose, &[0.2]), (Twist::ZERO, &[0.0]), (Wrench::ZERO, &[1.8]))
        .expect("positive articulated inertia");
    // Two scalar eliminations and a diagonal Cholesky solve.
    let tolerance = 8.0 * f64::from(f32::EPSILON);
    assert_close!(a.linear(), -x * (1.8 / base.mass()), tolerance);
    assert_close!(a.linear() + x * qdd[0], x * (1.8 / slider.mass()), tolerance);
}

#[test]
fn a_heavy_slider_does_not_change_the_recoil_of_a_light_base() {
    let mut tree = Tree::<f32>::new();
    let x = Vec3::unit(0);
    let _slide = tree.add(None, Screw::prismatic(x), Se3::IDENTITY).expect("root");
    let slider = SpatialInertia::point(2.0, Vec3::zeros());
    let mass = 16.0 * f32::EPSILON * slider.mass();
    let platform = SpatialInertia::new(mass, Vec3::zeros(), Mat3::identity());
    let robot = FloatingBase::new(Multibody::new(&tree, &[slider], Vec3::zeros()), platform);
    let (a, qdd) = robot
        .forward_dynamics(
            (Transform::new(Se3::IDENTITY), &[0.0]),
            (Twist::ZERO, &[0.0]),
            (Wrench::ZERO, &[mass]),
        )
        .expect("the base mass exceeds the rank threshold");
    // Both masses and the Cholesky pivot for x are powers of two.
    assert_eq!(a.linear(), -x);
    assert_eq!(qdd[0], 1.0 + mass / slider.mass());
}

#[test]
fn an_offset_point_mass_still_has_singular_base_rotation() {
    let point = SpatialInertia::point(2.0_f64, Vector([1.0, 1.0, 1.0]));
    let robot = FloatingBase::new(Multibody::new(&Tree::new(), &[], Vec3::zeros()), point);
    let position = Transform::new(Se3::IDENTITY);
    let torque = Wrench::from_load(Vec3::zeros(), Vec3::unit(0));
    for wrench in [torque, Wrench::ZERO] {
        let acceleration =
            robot.forward_dynamics((position, &[]), (Twist::ZERO, &[]), (wrench, &[]));
        assert!(acceleration.is_none(), "{acceleration:?}");
    }
}

#[test]
fn a_revolute_axis_through_a_point_mass_has_zero_joint_inertia() {
    let point = Vector([0.1, 0.2, 0.0]);
    let mut tree = Tree::new();
    let hinge = Screw::revolute(Vec3::unit(2), point);
    let _joint = tree.add(None, hinge, Se3::IDENTITY).expect("root");
    let model = Multibody::new(&tree, &[SpatialInertia::point(1.2, point)], Vec3::zeros());
    let platform = SpatialInertia::new(1.0_f64, Vec3::zeros(), Mat3::identity());
    let robot = FloatingBase::new(model, platform);
    let acceleration = robot.forward_dynamics(
        (Transform::new(Se3::IDENTITY), &[0.0]),
        (Twist::ZERO, &[0.0]),
        (Wrench::ZERO, &[1.0]),
    );
    assert!(acceleration.is_none(), "{acceleration:?}");
}

#[test]
fn a_massless_base_cannot_be_distinguished_from_a_collinear_slider() {
    for (mass, axis) in [(3.7, Vec3::unit(0)), (1.0, Vector([1.0, 1.0, 0.1]))] {
        let mut tree = Tree::new();
        let _slide = tree.add(None, Screw::prismatic(axis), Se3::IDENTITY).expect("root");
        let slider = SpatialInertia::new(mass, Vec3::zeros(), Mat3::identity());
        let model = Multibody::new(&tree, &[slider], Vec3::zeros());
        let robot = FloatingBase::new(model, SpatialInertia::ZERO);
        let acceleration = robot.forward_dynamics(
            (Transform::new(Se3::IDENTITY), &[0.0]),
            (Twist::ZERO, &[0.0]),
            (Wrench::ZERO, &[1.0]),
        );
        assert!(acceleration.is_none(), "{axis:?}: {acceleration:?}");
    }
}

#[test]
fn three_coplanar_slides_cannot_independently_move_one_mass() {
    let mut tree = Tree::new();
    let mut parent = None;
    for axis in [Vec3::unit(1), Vec3::unit(0), Vector([1.0, 0.03, 0.0])] {
        parent =
            Some(tree.add(parent, Screw::prismatic(axis), Se3::IDENTITY).expect("serial chain"));
    }
    let mut masses = [SpatialInertia::ZERO; 3];
    masses[2] = SpatialInertia::point(1.0, Vec3::zeros());
    let robot = FloatingBase::new(Multibody::new(&tree, &masses, Vec3::zeros()), base());
    let acceleration = robot.forward_dynamics(
        (Transform::new(Se3::IDENTITY), &[0.0; 3]),
        (Twist::ZERO, &[0.0; 3]),
        (Wrench::ZERO, &[1.0, 0.0, 0.0]),
    );
    assert!(acceleration.is_none(), "{acceleration:?}");
}

#[test]
fn a_massless_base_can_be_supported_by_two_distinct_slider_axes() {
    let mut tree = Tree::new();
    let x = Vec3::unit(0);
    for axis in [x, Vec3::unit(1)] {
        let _joint = tree.add(None, Screw::prismatic(axis), Se3::IDENTITY).expect("root");
    }
    // A global pivot tolerance would confuse the angular and translational scales.
    let mass = 1e-20_f64;
    let moment = 1e-40;
    let slider = SpatialInertia::new(mass, Vec3::zeros(), Mat3::identity() * moment);
    let model = Multibody::new(&tree, &[slider; 2], Vec3::zeros());
    let robot = FloatingBase::new(model, SpatialInertia::ZERO);
    let wrench = Wrench::from_load(x * mass, x * (2.0 * moment));
    let (a, qdd) = robot
        .forward_dynamics(
            (Transform::new(Se3::IDENTITY), &[0.0; 2]),
            (Twist::ZERO, &[0.0; 2]),
            (wrench, &[0.0; 2]),
        )
        .expect("no shared free translation");
    // A scalar division, a Cholesky solve and one joint substitution.
    assert_close!(a.linear(), x, 16.0 * EPS);
    assert_close!(a.angular(), x, 16.0 * EPS);
    assert_close!(qdd[0], -1.0, 16.0 * EPS);
    assert_eq!(qdd[1], 0.0);
}

#[test]
fn centroidal_momentum_is_independent_of_world_translation() {
    let robot = model(GRAVITY);
    let far = Transform::new(Se3::new(pose().get().rotation(), Vector([1e12, -1e11, 1e10])));
    let (nearby, columns) = robot.centroidal((pose(), &Q.0), motion(&RATE));
    let (distant, moved) = robot.centroidal((far, &Q.0), motion(&RATE));
    assert_eq!(distant.momentum(), nearby.momentum());
    assert_eq!(distant.inertia(), nearby.inertia());
    assert_eq!(moved, columns);
}

#[test]
fn slider_recoil_is_invariant_to_uniform_mass_and_force_scaling() {
    let mut tree = Tree::new();
    let x = Vec3::unit(0);
    let _slide = tree.add(None, Screw::prismatic(x), Se3::IDENTITY).expect("root");
    for mass in [1e-200_f64, 1.0, 1e200] {
        let slider = SpatialInertia::point(mass, Vec3::zeros());
        let platform = SpatialInertia::new(2.0 * mass, Vec3::zeros(), Mat3::identity() * mass);
        let robot = FloatingBase::new(Multibody::new(&tree, &[slider], Vec3::zeros()), platform);
        let (a, qdd) = robot
            .forward_dynamics(
                (Transform::new(Se3::IDENTITY), &[0.0]),
                (Twist::ZERO, &[0.0]),
                (Wrench::ZERO, &[2.0 * mass]),
            )
            .expect("positive scaled mass");
        // Two scalar eliminations and one Cholesky solve at the same scale.
        assert_close!(a.linear(), -x, 16.0 * EPS);
        assert_close!(qdd[0], 3.0, 16.0 * EPS);
    }
}

#[test]
fn a_mass_translated_onto_its_parent_axis_keeps_zero_rotational_inertia() {
    let mut tree = Tree::new();
    let z = Vec3::unit(2);
    let offset = Vector([0.1, 0.2, 0.0]);
    let hinge = tree.add(None, Screw::revolute(z, Vec3::zeros()), Se3::IDENTITY).expect("root");
    let _slide =
        tree.add(Some(hinge), Screw::prismatic(z), Se3::from_translation(-offset)).expect("child");
    let masses = [SpatialInertia::ZERO, SpatialInertia::point(1.2, offset)];
    let robot = FloatingBase::new(Multibody::new(&tree, &masses, Vec3::zeros()), base());
    let acceleration = robot.forward_dynamics(
        (Transform::new(Se3::IDENTITY), &[0.0; 2]),
        (Twist::ZERO, &[0.0; 2]),
        (Wrench::ZERO, &[1.0, 0.0]),
    );
    assert!(acceleration.is_none(), "{acceleration:?}");
}
