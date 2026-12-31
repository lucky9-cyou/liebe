//! Exact spatial two-link dynamics from `LiebeProofs/Multibody.lean`.

#[path = "../../liebe-core/tests/common/mod.rs"]
mod common;

use common::oracle::{self, Case, Precision};
use liebe::dynamics::multibody::{Multibody, SpatialInertia};
use liebe::kinematics::{Screw, Tree};
use liebe::{Mat3, Scalar, Se3, Vec3, Vector};

/// Skew joint axes through the link origins at home. The second axis is fixed in link 1.
fn chain<S: Precision>(case: &Case) -> Multibody<S> {
    let vector = |key| Vector(case.input_as::<S, 3>(key));
    let offset = vector("offset");
    let mut tree = Tree::new();
    let shoulder = Screw::revolute(Vec3::unit(2), Vec3::zeros());
    let elbow = Screw::revolute(Vec3::unit(0), offset);
    let root = tree.add(None, shoulder, Se3::IDENTITY).expect("root joint");
    let _child = tree.add(Some(root), elbow, Se3::from_translation(offset)).expect("child joint");

    let inertia = |mass, center, moments| {
        SpatialInertia::new(mass, vector(center), Mat3::diagonal(&vector(moments)))
    };
    let [proximal, distal] = case.input_as::<S, 2>("masses");
    let links = [inertia(proximal, "center1", "moments1"), inertia(distal, "center2", "moments2")];
    Multibody::new(&tree, &links, vector("gravity"))
}

fn entries<S: Scalar, const N: usize>(values: &[S]) -> [S; N] {
    values.try_into().expect("one entry per joint or pair of joints")
}

fn replay<S: Precision>() {
    let fixture = oracle::load("multibody");
    assert_eq!(fixture.category, "multibody");
    for case in &fixture.cases {
        let model = chain::<S>(case);
        let q = ["q1", "q2"].map(|key| {
            let [cos, sin] = case.input_as::<S, 2>(key);
            sin.atan2(cos)
        });
        let qd = case.input_as::<S, 2>("qd");
        let qdd = case.input_as::<S, 2>("qdd");
        let applied = case.input_as::<S, 2>("applied");

        // At home all polynomial intermediates are small dyadics. Otherwise each
        // atan2 → exp → placement costs the same 16 ulp as an adjoint replay.
        let placement = if q == [S::ZERO; 2] { 0.0 } else { 16.0 };
        let tau = model.inverse_dynamics(&q, &qd, &qdd);
        let bias = model.bias_forces(&q, &qd);
        let mass = model.mass_matrix(&q);
        case.check::<2>("Multibody::inverse_dynamics", "tau", entries(&tau), 2.0 * placement);
        case.check::<2>("Multibody::bias_forces", "bias", entries(&bias), 2.0 * placement);
        case.check::<4>("Multibody::mass_matrix", "mass", entries(&mass), placement);

        // ABA uses an independent torque. Budget one placement for the motion
        // pass and 8 ulp for the two-pivot solve, amplified by κ∞(M).
        let condition = case.output_scalar("condition");
        assert!(condition.is_finite() && condition >= 1.0);
        let acceleration = model.forward_dynamics(&q, &qd, &applied);
        case.check::<2>(
            "Multibody::forward_dynamics",
            "acceleration",
            entries(&acceleration),
            placement + 8.0 * condition,
        );

        let jac = model.inverse_dynamics_derivatives(&q, &qd, &qdd);
        let api = "Multibody::inverse_dynamics_derivatives";
        case.check::<2>(api, "tau", entries(jac.tau()), 2.0 * placement);
        case.check::<4>(api, "dq", entries(jac.dq()), 2.0 * placement);
        case.check::<4>(api, "dqd", entries(jac.dqd()), 2.0 * placement);
        case.check::<4>(api, "dqdd", entries(jac.dqdd()), placement);
    }
}

#[test]
fn spatial_dynamics_and_torque_jacobians_match_the_oracle() {
    replay::<f64>();
}

#[test]
fn spatial_dynamics_and_torque_jacobians_match_the_oracle_in_f32() {
    replay::<f32>();
}
