//! Differential tests against Pinocchio on the same branched tree with a fixed or free base.
//! See `pinocchio/generate.py` for the frame conventions and regeneration commands.
//! Both precisions replay the double-precision reference without invoking Python.

use liebe::dynamics::multibody::{
    Base, CenterOfMass, Centroidal, FloatingBase, Link, Multibody, SpatialInertia, World,
};
use liebe::frames::{Transform, Twist, Wrench};
use liebe::kinematics::{JointId, Screw, Tree};
use liebe::{LieGroup, Matrix, Scalar, Se3, So3, Vec3, Vector};
use serde_json::Value;

const N: usize = 5;

fn number<S: Scalar>(entry: &Value) -> S {
    S::lit(entry.as_f64().expect("numeric fixture entry"))
}

fn vector<S: Scalar, const D: usize>(entries: &Value) -> Vector<S, D> {
    let entries = entries.as_array().expect("fixture vector");
    assert_eq!(entries.len(), D);
    Vector::from_fn(|i| number(&entries[i]))
}

fn pose<S: Scalar>(body: &Value) -> Se3<S> {
    Se3::new(So3::exp(vector(&body["rotation"])), vector(&body["translation"]))
}

fn inertia<S: Scalar>(body: &Value) -> SpatialInertia<S> {
    let rotational = Matrix::from_fn(|i, j| number(&body["inertia"][i][j]));
    SpatialInertia::new(number(&body["mass"]), vector(&body["com"]), rotational)
}

struct Case<S: Scalar> {
    model: Multibody<S>,
    tip: JointId,
    q: [S; N],
    qd: [S; N],
    qdd: [S; N],
    tau: [S; N],
    external: Vec<Wrench<Link, S>>,
    base: SpatialInertia<S>,
    world_from_base: Transform<World, Base, Se3<S>>,
    velocity: Twist<Base, S>,
    acceleration: Twist<Base, S>,
    wrench: Wrench<Base, S>,
    reference: Value,
}

impl<S: Scalar> Case<S> {
    fn load() -> Self {
        let case: Value =
            serde_json::from_str(include_str!("pinocchio/model.json")).expect("model");
        let mut tree = Tree::new();
        let mut ids = vec![None]; // Parent 0 in model.json denotes the base.
        let mut inertias = Vec::new();
        let mut external = Vec::new();
        for link in case["links"].as_array().expect("links") {
            let index = link["parent"].as_u64().expect("parent index");
            let parent = ids[usize::try_from(index).expect("index fits usize")];
            // Pinocchio specifies M_parent,link and A_link. Tree takes M_link and Ad(M_link) A_link.
            let home = parent.map_or(Se3::IDENTITY, |id| tree.home(id)) * pose(link);
            let axis = vector(&link["axis"]);
            let local = match link["joint"].as_str() {
                Some("revolute") => Screw::revolute(axis, Vec3::zeros()),
                Some("prismatic") => Screw::prismatic(axis),
                Some("helical") => Screw::helical(axis, Vec3::zeros(), number(&link["pitch"])),
                kind => panic!("unknown joint {kind:?}"),
            };
            ids.push(Some(tree.add(parent, home * local, home).expect("parent precedes link")));
            inertias.push(inertia(link));
            external.push(Wrench::new(vector(&link["external"])));
        }
        assert_eq!(tree.len(), N);
        let base = &case["base"];
        Self {
            model: Multibody::new(&tree, &inertias, vector(&case["gravity"])),
            tip: tree.joint(N - 1).expect("last joint"),
            q: vector(&case["q"]).0,
            qd: vector(&case["qd"]).0,
            qdd: vector(&case["qdd"]).0,
            tau: vector(&case["tau"]).0,
            external,
            base: inertia(base),
            world_from_base: Transform::new(pose(base)),
            velocity: Twist::new(vector(&base["velocity"])),
            acceleration: Twist::new(vector(&base["acceleration"])),
            wrench: Wrench::new(vector(&base["wrench"])),
            reference: serde_json::from_str(include_str!("pinocchio/reference.json"))
                .expect("Pinocchio outputs"),
        }
    }
}

/// Reserve 16ε per level of the deepest path (three links plus the base) for
/// placement, dot products and wrench accumulation. The absolute term covers
/// cancellation, in particular when shifting first moments to the COM.
#[track_caller]
fn compare<S: Scalar>(reference: &Value, key: &str, actual: impl IntoIterator<Item = S>) {
    let expected = reference[key].as_array().expect("reference vector");
    let actual: Vec<_> = actual.into_iter().collect();
    let precision = core::any::type_name::<S>();
    assert_eq!(actual.len(), expected.len(), "{key} length");
    let mut worst = 0.0;
    for (index, (&entry, target)) in actual.iter().zip(expected).enumerate() {
        let target = target.as_f64().expect("Pinocchio double");
        let error = (entry.to_f64() - target).abs();
        let unit = S::EPSILON.to_f64() * (1.0 + target.abs());
        assert!(
            error <= 64.0 * unit,
            "{precision} {key}[{index}] {entry:?} vs Pinocchio {target:?}, error {error:e}"
        );
        if error / unit > worst {
            worst = error / unit;
        }
    }
    if std::env::var_os("LIEBE_ORACLE_REPORT").is_some() {
        eprintln!("Pinocchio {precision} {key}[{}] worst |Δ|/(1+|x|) = {worst:.2}ε", actual.len());
    }
}

fn generalized<S: Scalar>(base: Vector<S, 6>, joints: &[S]) -> impl Iterator<Item = S> {
    base.0.into_iter().chain(joints.iter().copied())
}

#[test]
fn rnea_with_local_link_loads_matches_pinocchio() {
    fn check<S: Scalar>() {
        let case = Case::<S>::load();
        let mut ws = case.model.workspace();
        let mut tau = [S::ZERO; N];
        case.model.inverse_dynamics_into(
            &mut ws,
            &case.q,
            &case.qd,
            &case.qdd,
            Some(&case.external),
            &mut tau,
        );
        compare(&case.reference["fixed"], "rnea", tau);

        let floating = FloatingBase::new(case.model, case.base);
        let force = floating.inverse_dynamics_into(
            &mut ws,
            (case.world_from_base, &case.q),
            (case.velocity, &case.qd),
            (case.acceleration, &case.qdd),
            Some(&case.external),
            &mut tau,
        );
        compare(&case.reference["floating"], "rnea", generalized(force.into_inner(), &tau));
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn aba_with_local_link_loads_matches_pinocchio() {
    fn check<S: Scalar>() {
        let case = Case::<S>::load();
        let mut ws = case.model.workspace();
        let mut qdd = [S::ZERO; N];
        case.model.forward_dynamics_into(
            &mut ws,
            &case.q,
            &case.qd,
            &case.tau,
            Some(&case.external),
            &mut qdd,
        );
        compare(&case.reference["fixed"], "aba", qdd);

        let floating = FloatingBase::new(case.model, case.base);
        let acceleration = floating
            .forward_dynamics_into(
                &mut ws,
                (case.world_from_base, &case.q),
                (case.velocity, &case.qd),
                (case.wrench, &case.tau),
                Some(&case.external),
                &mut qdd,
            )
            .expect("positive definite inertia");
        compare(&case.reference["floating"], "aba", generalized(acceleration.into_inner(), &qdd));
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn crba_matches_pinocchio() {
    fn check<S: Scalar>() {
        let case = Case::<S>::load();
        compare(&case.reference["fixed"], "mass", case.model.mass_matrix(&case.q));
        let floating = FloatingBase::new(case.model, case.base);
        compare(&case.reference["floating"], "mass", floating.mass_matrix(&case.q));
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn bias_forces_match_pinocchio() {
    fn check<S: Scalar>() {
        let case = Case::<S>::load();
        compare(&case.reference["fixed"], "bias", case.model.bias_forces(&case.q, &case.qd));
        let floating = FloatingBase::new(case.model, case.base);
        let (force, tau) =
            floating.bias_forces((case.world_from_base, &case.q), (case.velocity, &case.qd));
        compare(&case.reference["floating"], "bias", generalized(force.into_inner(), &tau));
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn kinetic_and_gravitational_energies_match_pinocchio() {
    fn check<S: Scalar>() {
        let case = Case::<S>::load();
        let kinetic = case.model.kinetic_energy(&case.q, &case.qd);
        let potential = case.model.potential_energy(&case.q);
        compare(&case.reference["fixed"], "energy", [kinetic, potential]);

        let floating = FloatingBase::new(case.model, case.base);
        let kinetic = floating.kinetic_energy(&case.q, (case.velocity, &case.qd));
        let potential = floating.potential_energy((case.world_from_base, &case.q));
        compare(&case.reference["floating"], "energy", [kinetic, potential]);
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn floating_tip_pose_and_body_jacobian_match_pinocchio() {
    fn check<S: Scalar>() {
        let case = Case::<S>::load();
        let expected = &case.reference["floating"];
        let floating = FloatingBase::new(case.model, case.base);
        let poses = floating.forward((case.world_from_base, &case.q));
        let tip = poses[case.tip.index()].get().to_matrix();
        compare(expected, "tip_pose", tip.0.into_iter().flatten());
        let columns = floating.body_jacobian(case.tip, &case.q);
        compare(expected, "tip_columns", columns.into_iter().flat_map(|c| c.into_inner().0));
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn centroidal_quantities_in_world_axes_match_pinocchio() {
    fn check_centroidal<S: Scalar>(
        reference: &Value,
        (centroidal, columns): (Centroidal<S>, Vec<Wrench<CenterOfMass, S>>),
    ) {
        compare(reference, "com", centroidal.center_of_mass().0);
        compare(reference, "momentum", centroidal.momentum().into_inner().0);
        compare(reference, "inertia", centroidal.inertia().to_matrix().0.into_iter().flatten());
        compare(reference, "columns", columns.into_iter().flat_map(|c| c.into_inner().0));
    }
    fn check<S: Scalar>() {
        let case = Case::<S>::load();
        check_centroidal(&case.reference["fixed"], case.model.centroidal(&case.q, &case.qd));
        let floating = FloatingBase::new(case.model, case.base);
        check_centroidal(
            &case.reference["floating"],
            floating.centroidal((case.world_from_base, &case.q), (case.velocity, &case.qd)),
        );
    }
    check::<f64>();
    check::<f32>();
}

#[test]
fn fixed_base_rnea_derivatives_with_local_loads_match_pinocchio() {
    fn check<S: Scalar>() {
        let case = Case::<S>::load();
        let mut tau = [S::ZERO; N];
        let [mut dq, mut dqd, mut dqdd] = [[S::ZERO; N * N]; 3];
        case.model.inverse_dynamics_derivatives_into(
            &mut case.model.workspace(),
            &case.q,
            &case.qd,
            &case.qdd,
            Some(&case.external),
            &mut tau,
            &mut dq,
            &mut dqd,
            &mut dqdd,
        );
        let fixed = &case.reference["fixed"];
        compare(fixed, "rnea", tau);
        compare(fixed, "dq", dq);
        compare(fixed, "dqd", dqd);
        compare(fixed, "dqdd", dqdd);
    }
    check::<f64>();
    check::<f32>();
}
