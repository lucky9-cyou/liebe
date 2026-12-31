//! Articulated-body dynamics against independent references: textbook closed forms,
//! a Lagrangian built from finite-difference Jacobians, and conservation laws.

#[path = "multibody/derivatives.rs"]
mod derivatives;

use liebe::dynamics::multibody::{
    CenterOfMass, Link, Multibody, SpatialInertia, bracket, bracket_dual,
};
use liebe::frames::{InFrame, Transform, Twist, Wrench, frames, power};
use liebe::kinematics::{JointId, Screw, Tree};
use liebe::{LieAlgebra, LieGroup, Mat3, Matrix, Scalar, Se3, So3, Vec3, Vector, assert_close};

frames!(World);

const EPS: f64 = f64::EPSILON;
const GRAVITY: Vec3<f64> = Vec3::new(0.0, 0.0, -9.81);

// ---- Fixtures --------------------------------------------------------------------------------

/// Deterministic xorshift samples in `[-1, 1)`.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    fn vec3(&mut self, scale: f64) -> Vec3<f64> {
        Vec3::new(self.next(), self.next(), self.next()) * scale
    }

    fn joints(&mut self, n: usize, scale: f64) -> Vec<f64> {
        (0..n).map(|_| self.next() * scale).collect()
    }

    fn rotation(&mut self) -> So3<f64> {
        So3::exp(self.vec3(2.0))
    }

    /// A link with mass in [0.5, 3], an off-origin centre of mass and a random SPD inertia.
    fn inertia(&mut self) -> SpatialInertia<f64> {
        let a: Mat3<f64> = Matrix::from_fn(|_, _| self.next() * 0.2);
        let spd = a * a.transpose() + Mat3::identity() * 0.01;
        SpatialInertia::new(1.75 + 1.25 * self.next(), self.vec3(0.2), spd)
    }
}

const fn v3(x: f64, y: f64, z: f64) -> Vec3<f64> {
    Vec3::new(x, y, z)
}

/// A 7-DoF arm whose link frames sit at the joints with arbitrary orientations, so every
/// offset `M_{λ,i}` has a nontrivial rotation.
fn arm7() -> (Tree<f64>, Vec<SpatialInertia<f64>>) {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (x, y, z) = (v3(1.0, 0.0, 0.0), v3(0.0, 1.0, 0.0), v3(0.0, 0.0, 1.0));
    let joints = [
        (z, v3(0.0, 0.0, 0.3)),
        (y, v3(0.0, 0.0, 0.3)),
        (z, v3(0.0, 0.0, 0.5)),
        (y, v3(0.0, 0.0, 0.7)),
        (z, v3(0.0, 0.0, 0.9)),
        (y, v3(0.0, 0.0, 1.1)),
        (x, v3(0.0, 0.0, 1.2)),
    ];
    let mut tree = Tree::new();
    let mut parent = None;
    for (axis, point) in joints {
        let home = Se3::new(rng.rotation(), point);
        parent = Some(tree.add(parent, Screw::revolute(axis, point), home).unwrap());
    }
    let inertias = (0..7).map(|_| rng.inertia()).collect();
    (tree, inertias)
}

/// A 30-joint tree: a 6-joint trunk with four 6-joint branches, mixing revolute, prismatic
/// and helical joints.
fn tree30() -> (Tree<f64>, Vec<SpatialInertia<f64>>) {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut tree = Tree::new();
    let mut add = |tree: &mut Tree<f64>, parent: Option<JointId>, k: usize| {
        let (axis, point) = (rng.vec3(1.0), rng.vec3(1.0));
        let screw = match k % 5 {
            3 => Screw::prismatic(axis),
            4 => Screw::helical(axis, point, 0.05),
            _ => Screw::revolute(axis, point),
        };
        let home = Se3::new(rng.rotation(), rng.vec3(1.0));
        tree.add(parent, screw, home).unwrap()
    };
    let mut trunk = None;
    for k in 0..6 {
        trunk = Some(add(&mut tree, trunk, k));
    }
    for branch in 0..4 {
        let mut parent = trunk.and_then(|t| tree.joint(t.index() - branch));
        for k in 0..6 {
            parent = Some(add(&mut tree, parent, k + branch));
        }
    }
    let mut rng = Rng(7);
    let inertias = (0..tree.len()).map(|_| rng.inertia()).collect();
    (tree, inertias)
}

fn arm7_model() -> Multibody<f64> {
    let (tree, inertias) = arm7();
    Multibody::new(&tree, &inertias, GRAVITY)
}

fn tree30_model() -> Multibody<f64> {
    let (tree, inertias) = tree30();
    Multibody::new(&tree, &inertias, GRAVITY)
}

// ---- Small dense helpers ---------------------------------------------------------------------

fn mat_vec(m: &[f64], x: &[f64]) -> Vec<f64> {
    let n = x.len();
    (0..n).map(|i| (0..n).map(|j| m[i * n + j] * x[j]).sum()).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn max_abs<S: Scalar>(a: &[S]) -> S {
    liebe::linalg::max_abs(a.iter().copied())
}

fn axpy(x: &[f64], h: f64, d: &[f64]) -> Vec<f64> {
    x.iter().zip(d).map(|(a, b)| a + h * b).collect()
}

// h ≈ ε^(1/5) balances fourth-order truncation with cancellation in a difference.
const H: f64 = 1e-3;
const DIFFERENCE_ERROR: f64 = H * H * H * H + EPS / H;

/// Fourth-order central difference `(−f(2h) + 8f(h) − 8f(−h) + f(−2h)) / 12h`.
///
/// The five-point stencil cancels the O(h²) term of `central_difference`.
/// At h = 10⁻³ this keeps truncation on the scale of ε/h before summing link torques.
fn derivative(f: impl Fn(f64) -> Vec<f64>) -> Vec<f64> {
    let h = H;
    let (a, b, c, d) = (f(2.0 * h), f(h), f(-h), f(-2.0 * h));
    (0..a.len()).map(|i| (-a[i] + 8.0 * b[i] - 8.0 * c[i] + d[i]) / (12.0 * h)).collect()
}

/// Cholesky succeeds exactly when the matrix is symmetric positive definite.
fn is_positive_definite(m: &[f64], n: usize) -> bool {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s = m[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            if i == j {
                if !s.is_finite() || s <= 0.0 {
                    return false;
                }
                l[i * n + i] = s.sqrt();
            } else {
                l[i * n + j] = s / l[j * n + j];
            }
        }
    }
    true
}

// ---- Independent references --------------------------------------------------------------------

/// The body Jacobian of every link by fourth-order differences of the tree's own forward
/// kinematics: `J_i e_k = d/dε log(T_i(q)⁻¹ T_i(q + ε e_k))`.
fn body_jacobians(tree: &Tree<f64>, q: &[f64]) -> Vec<Vec<Twist<Link>>> {
    let at = tree.forward(q);
    let n = q.len();
    let mut columns = vec![vec![Twist::ZERO; n]; n];
    for k in 0..n {
        let column = derivative(|e| {
            let mut moved = q.to_vec();
            moved[k] += e;
            let poses = tree.forward(&moved);
            (0..n).flat_map(|i| (at[i].inverse() * poses[i]).log().0).collect()
        });
        for i in 0..n {
            columns[i][k] = Twist::new(Vector::from_fn(|r| column[6 * i + r]));
        }
    }
    columns
}

/// `M(q) = Σ J_iᵀ G_i J_i` from finite-difference Jacobians.
fn reference_mass(tree: &Tree<f64>, inertias: &[SpatialInertia<f64>], q: &[f64]) -> Vec<f64> {
    let n = q.len();
    let jacobians = body_jacobians(tree, q);
    let mut mass = vec![0.0; n * n];
    for (columns, inertia) in jacobians.iter().zip(inertias) {
        for a in 0..n {
            let momentum = inertia.momentum(&columns[a]);
            for b in 0..n {
                mass[a * n + b] += power(columns[b], momentum);
            }
        }
    }
    mass
}

/// `V(q) = −Σ m_i g · c_i` from the tree's forward kinematics.
fn reference_potential(tree: &Tree<f64>, inertias: &[SpatialInertia<f64>], q: &[f64]) -> f64 {
    tree.forward(q)
        .iter()
        .zip(inertias)
        .map(|(pose, inertia)| -inertia.mass() * GRAVITY.dot(&(*pose * inertia.center_of_mass())))
        .sum()
}

/// Lagrange's equations `τ = M q̈ + Ṁ q̇ − ½ ∂(q̇ᵀ M q̇)/∂q + ∂V/∂q`, with every derivative a
/// fourth-order difference of `M(q)` and of the reference potential.
fn lagrangian_torques(model: &Multibody<f64>, q: &[f64], qd: &[f64], qdd: &[f64]) -> Vec<f64> {
    let (tree, inertias) = arm7();
    let n = q.len();
    let mass = model.mass_matrix(q);
    let mass_dot_qd = derivative(|e| mat_vec(&model.mass_matrix(&axpy(q, e, qd)), qd));
    let mut tau = mat_vec(&mass, qdd);
    for k in 0..n {
        let along_k = |e: f64| {
            let mut moved = q.to_vec();
            moved[k] += e;
            let quadratic = dot(qd, &mat_vec(&model.mass_matrix(&moved), qd));
            vec![quadratic, reference_potential(&tree, &inertias, &moved)]
        };
        let [d_quadratic, d_potential] = derivative(along_k)[..] else { unreachable!() };
        tau[k] += mass_dot_qd[k] - 0.5 * d_quadratic + d_potential;
    }
    tau
}

// ---- Spatial algebra -----------------------------------------------------------------------------

#[test]
fn inertia_matrix_acts_like_momentum() {
    let mut rng = Rng(1);
    for _ in 0..50 {
        let inertia = rng.inertia();
        let twist = Twist::<Link>::new(Vector::from_fn(|_| rng.next()));
        let g = inertia.to_matrix();
        // The dense and block multiplications sum the same short dot products in
        // different orders. Spatial inertia stores the two cross blocks exactly.
        let error = g * twist.into_inner() - inertia.momentum(&twist).into_inner();
        assert_close!(error.norm(), 0.0, 4.0 * EPS);
        assert_eq!(g, g.transpose());
    }
}

#[test]
fn transported_inertia_is_the_adjoint_congruence_and_keeps_kinetic_energy() {
    let mut rng = Rng(2);
    for _ in 0..50 {
        let inertia = rng.inertia();
        let pose = Se3::new(rng.rotation(), rng.vec3(2.0));
        let world_from_link = Transform::<World, Link>::new(pose);
        let moved = world_from_link * inertia.in_frame::<Link>();
        // G_a = Ad_{T_ba}ᵀ G_b Ad_{T_ba} with T_ba = pose⁻¹.
        let ad = pose.inverse().adjoint();
        // Two 6×6 products and a frame change. The parallel-axis term has
        // scale m ‖t‖² ≤ 3 · (3 · 2²), including cancellation in energy.
        let tolerance = 12.0 * EPS * (1.0 + inertia.mass() * pose.translation().norm_squared());
        assert_close!(
            moved.get().to_matrix(),
            ad.transpose() * inertia.to_matrix() * ad,
            tolerance
        );
        // A body twist seen in {a} has the same kinetic energy.
        let twist = Twist::<Link>::new(Vector::from_fn(|_| rng.next()));
        let seen = world_from_link * twist;
        assert_close!(moved.get().kinetic_energy(&seen), inertia.kinetic_energy(&twist), tolerance);
        let momentum = world_from_link * inertia.momentum(&twist);
        assert_close!((moved.get().momentum(&seen) - momentum).get().norm(), 0.0, tolerance);
    }
}

#[test]
fn inertia_round_trips_through_its_center_of_mass_form() {
    let mut rng = Rng(3);
    let a: Mat3<f64> = Matrix::from_fn(|_, _| rng.next());
    let inertia_c = a * a.transpose();
    let (mass, com) = (2.5, v3(0.1, -0.3, 0.2));
    let inertia = SpatialInertia::new(mass, com, inertia_c);
    // Forming and dividing the first moment costs two roundings. Shifting
    // the tensor to the origin and back also rounds two cross products.
    assert_close!((inertia.center_of_mass() - com).norm(), 0.0, 4.0 * EPS);
    assert_close!(inertia.inertia_about_com(), inertia_c, 16.0 * EPS);
    assert!(SpatialInertia::try_new(-1.0, com, inertia_c).is_none());
    assert!(SpatialInertia::try_new(f64::NAN, com, inertia_c).is_none());
    assert!(SpatialInertia::try_new(mass, com, a).is_none() || a == a.transpose());
    assert_eq!(SpatialInertia::try_new(mass, com, inertia_c), Some(inertia));
}

#[test]
fn inertia_symmetry_tolerance_scales_with_the_tensor() {
    fn check<S: Scalar>() {
        // At these powers of two an ulp is exactly ε times the diagonal.
        for scale in [S::EPSILON, S::ONE, S::ONE / S::EPSILON] {
            let accepts = |ulps| {
                let mut tensor = Mat3::identity() * scale;
                tensor[0][1] = S::lit(ulps) * S::EPSILON * scale;
                SpatialInertia::try_new(S::ONE, Vec3::zeros(), tensor).is_some()
            };
            assert!(accepts(64.0));
            assert!(!accepts(65.0));
        }
    }
    check::<f32>();
    check::<f64>();
}

#[test]
fn brackets_match_the_se3_adjoint_matrices() {
    let mut rng = Rng(4);
    for _ in 0..50 {
        let v = Twist::<Link>::new(Vector::from_fn(|_| rng.next()));
        let w = Vector::from_fn(|_| rng.next());
        let ad = Se3::ad(v.into_inner());
        let motion = bracket(&v, &Twist::new(w));
        let force = bracket_dual(&v, &Wrench::new(w));
        // Each coordinate sums at most four products of unit-scale components.
        assert_close!((motion.into_inner() - ad * w).norm(), 0.0, 4.0 * EPS);
        assert_close!((force.into_inner() + ad.transpose() * w).norm(), 0.0, 4.0 * EPS);
    }
}

// ---- Mass matrix --------------------------------------------------------------------------------

#[test]
fn mass_matrix_is_symmetric_positive_definite() {
    for model in [arm7_model(), tree30_model()] {
        let mut rng = Rng(5);
        let n = model.len();
        for _ in 0..20 {
            let mass = model.mass_matrix(&rng.joints(n, 3.0));
            // CRBA copies the computed triangle, so symmetry is exact.
            for i in 0..n {
                for j in 0..i {
                    assert_eq!(mass[i * n + j], mass[j * n + i]);
                }
            }
            assert!(is_positive_definite(&mass, n));
        }
    }
}

#[test]
fn mass_matrix_overwrites_structural_zeros_between_branches() {
    let model = tree30_model();
    let q = vec![0.25; model.len()];
    let mut reused = vec![f64::NAN; model.len() * model.len()];
    model.mass_matrix_into(&mut model.workspace(), &q, &mut reused);
    assert_eq!(reused, model.mass_matrix(&q));
}

#[test]
fn mass_matrix_matches_finite_difference_jacobians() {
    for (tree, inertias) in [arm7(), tree30()] {
        let model = Multibody::new(&tree, &inertias, GRAVITY);
        let mut rng = Rng(6);
        for _ in 0..5 {
            let q = rng.joints(tree.len(), 2.0);
            let (crba, reference) = (model.mass_matrix(&q), reference_mass(&tree, &inertias, &q));
            // Two differenced Jacobians and up to 30 body terms in Jᵀ G J.
            let tolerance = 8.0 * tree.len() as f64 * DIFFERENCE_ERROR * max_abs(&reference);
            assert_close!(&crba[..], &reference[..], tolerance, "{q:?}");
        }
    }
}

#[test]
fn kinetic_energy_is_the_mass_matrix_quadratic_form() {
    let model = tree30_model();
    let mut rng = Rng(8);
    let (q, qd) = (rng.joints(30, 2.0), rng.joints(30, 1.0));
    let quadratic = 0.5 * dot(&qd, &mat_vec(&model.mass_matrix(&q), &qd));
    // Compare a 30-term quadratic form with 30 transported body energies.
    let tolerance = 16.0 * 30.0 * EPS * quadratic;
    assert_close!(model.kinetic_energy(&q, &qd), quadratic, tolerance);
}

// ---- Inverse and forward dynamics -----------------------------------------------------------------

#[test]
fn inverse_dynamics_inverts_forward_dynamics() {
    for model in [arm7_model(), tree30_model()] {
        let mut rng = Rng(9);
        let n = model.len();
        let mut ws = model.workspace();
        for _ in 0..20 {
            let (q, qd, tau) = (rng.joints(n, 3.0), rng.joints(n, 2.0), rng.joints(n, 20.0));
            let external: Vec<Wrench<Link>> =
                (0..n).map(|_| Wrench::new(Vector::from_fn(|_| rng.next() * 5.0))).collect();
            let (mut qdd, mut back) = (vec![0.0; n], vec![0.0; n]);
            model.forward_dynamics_into(&mut ws, &q, &qd, &tau, Some(&external), &mut qdd);
            model.inverse_dynamics_into(&mut ws, &q, &qd, &qdd, Some(&external), &mut back);
            // Two tree recursions with six-dimensional products, joint
            // elimination, and cancellation against gravity and applied loads.
            let tolerance = 64.0 * n as f64 * EPS * (1.0 + max_abs(&tau));
            assert_close!(&back[..], &tau[..], tolerance, "{q:?}");
        }
    }
}

/// At fixed motion an external link wrench reduces actuator torques by `J_bᵀ F`.
#[test]
fn external_link_wrenches_match_the_transposed_body_jacobian() {
    let (tree, inertias) = tree30();
    let model = Multibody::new(&tree, &inertias, GRAVITY);
    let mut rng = Rng(17);
    let n = model.len();
    let (q, qd, qdd) = (rng.joints(n, 2.0), rng.joints(n, 1.0), rng.joints(n, 1.0));
    let external: Vec<_> =
        (0..n).map(|_| Wrench::from_load(rng.vec3(1.0), rng.vec3(1.0))).collect();
    let mut loaded = vec![0.0; n];
    model.inverse_dynamics_into(
        &mut model.workspace(),
        &q,
        &qd,
        &qdd,
        Some(&external),
        &mut loaded,
    );
    let mut expected = model.inverse_dynamics(&q, &qd, &qdd);
    for (columns, wrench) in body_jacobians(&tree, &q).iter().zip(external) {
        for (tau, &column) in expected.iter_mut().zip(columns) {
            *tau -= power(column, wrench);
        }
    }
    // The finite-difference body Jacobians set the same error scale as in the CRBA test.
    let tolerance = 8.0 * n as f64 * DIFFERENCE_ERROR * (1.0 + max_abs(&expected));
    assert_close!(&loaded[..], &expected[..], tolerance);
}

#[test]
fn inverse_dynamics_is_mass_times_acceleration_plus_bias() {
    for model in [arm7_model(), tree30_model()] {
        let mut rng = Rng(10);
        let n = model.len();
        for _ in 0..20 {
            let (q, qd, qdd) = (rng.joints(n, 3.0), rng.joints(n, 2.0), rng.joints(n, 5.0));
            let expected =
                axpy(&mat_vec(&model.mass_matrix(&q), &qdd), 1.0, &model.bias_forces(&q, &qd));
            let tau = model.inverse_dynamics(&q, &qd, &qdd);
            // The split evaluation adds an n-term dot product to the bias
            // after propagating accelerations and wrenches along each path.
            let tolerance = 32.0 * n as f64 * EPS * (1.0 + max_abs(&tau));
            assert_close!(&tau[..], &expected[..], tolerance);
        }
    }
}

#[test]
fn inverse_dynamics_matches_lagranges_equations() {
    let model = arm7_model();
    let mut rng = Rng(11);
    for _ in 0..10 {
        let (q, qd, qdd) = (rng.joints(7, 3.0), rng.joints(7, 2.0), rng.joints(7, 5.0));
        let (rnea, lagrange) =
            (model.inverse_dynamics(&q, &qd, &qdd), lagrangian_torques(&model, &q, &qd, &qdd));
        // Three derivatives on a seven-link chain, including a difference
        // of kinetic and potential terms that can cancel in the torque.
        let tolerance = 16.0 * 7.0 * DIFFERENCE_ERROR * (1.0 + max_abs(&rnea));
        assert_close!(&rnea[..], &lagrange[..], tolerance);
    }
}

/// A free x hinge removes both x couplings even when `I_xy/I_xx` underflows.
#[test]
fn eliminating_a_free_hinge_preserves_the_transverse_inertia() {
    let mut tree = Tree::<f32>::new();
    let hinge = |axis| Screw::revolute(axis, Vec3::zeros());
    let parent = tree.add(None, hinge(Vector([0.6, 0.8, 0.0])), Se3::IDENTITY).unwrap();
    let _free = tree.add(Some(parent), hinge(Vec3::unit(0)), Se3::IDENTITY).unwrap();
    let large = 2.0_f32.powi(100);
    let small = 2.0_f32.powi(-60);
    let inertia = Matrix([[large, small, 0.0], [small, small, 0.0], [0.0, 0.0, large]]);
    let link = SpatialInertia::new(1.0, Vec3::zeros(), inertia);
    let model = Multibody::new(&tree, &[SpatialInertia::ZERO, link], Vec3::zeros());
    // I_yy − I_xy²/I_xx rounds to I_yy. Only the parent's y component costs torque.
    let [_, y, _] = model.axis(parent).angular().0;
    let torque = y * (small * y);
    let qdd = model.forward_dynamics(&[0.0; 2], &[0.0; 2], &[torque, 0.0]);
    assert_eq!(qdd[0], 1.0);
}

/// The subnormal pivot gives `I_xy / I_xx = 2¹³⁶`, but `I_xy² / I_xx = 2¹²³`.
#[test]
fn a_subnormal_hinge_inertia_can_have_a_finite_schur_complement() {
    let mut tree = Tree::<f32>::new();
    let hinge = |axis| Screw::revolute(Vec3::unit(axis), Vec3::zeros());
    let parent = tree.add(None, hinge(1), Se3::IDENTITY).unwrap();
    let _free = tree.add(Some(parent), hinge(0), Se3::IDENTITY).unwrap();
    let small = f32::from_bits(1);
    let cross = 2.0_f32.powi(-13);
    let large = 2.0_f32.powi(124);
    let inertia = Matrix([[small, cross, 0.0], [cross, large, 0.0], [0.0, 0.0, large]]);
    let link = SpatialInertia::new(1.0, Vec3::zeros(), inertia);
    let model = Multibody::new(&tree, &[SpatialInertia::ZERO, link], Vec3::zeros());
    // With a torque of 2¹⁰⁷ both resulting angular accelerations are powers of two.
    let qdd = model.forward_dynamics(&[0.0; 2], &[0.0; 2], &[2.0_f32.powi(107), 0.0]);
    assert_eq!(qdd, [2.0_f32.powi(-16), -2.0_f32.powi(120)]);
}

/// A planar 2-link arm in the x–y plane with gravity along −y, against the textbook
/// closed forms (e.g. Spong, *Robot Modeling and Control*, §7.4).
#[test]
fn two_link_arm_matches_the_textbook_equations() {
    let (l1, lc1, lc2) = (1.1, 0.45, 0.6);
    let (m1, m2, i1, i2, g) = (2.0, 1.3, 0.2, 0.15, 9.81);
    let z = v3(0.0, 0.0, 1.0);
    let mut tree = Tree::new();
    let shoulder = tree.add(None, Screw::revolute(z, Vec3::zeros()), Se3::IDENTITY).unwrap();
    let elbow_at = v3(l1, 0.0, 0.0);
    let _elbow = tree
        .add(Some(shoulder), Screw::revolute(z, elbow_at), Se3::new(So3::IDENTITY, elbow_at))
        .unwrap();
    let rod = |m: f64, lc: f64, i: f64| {
        SpatialInertia::new(m, v3(lc, 0.0, 0.0), Mat3::diagonal(&v3(0.1, 0.1, i)))
    };
    let model = Multibody::new(&tree, &[rod(m1, lc1, i1), rod(m2, lc2, i2)], v3(0.0, -g, 0.0));

    let mut rng = Rng(12);
    for _ in 0..50 {
        let (q, qd) = (rng.joints(2, 3.0), rng.joints(2, 2.0));
        let (c2, s2) = (q[1].cos(), q[1].sin());
        let m11 = m1 * lc1 * lc1 + m2 * (l1 * l1 + lc2 * lc2 + 2.0 * l1 * lc2 * c2) + i1 + i2;
        let m12 = m2 * (lc2 * lc2 + l1 * lc2 * c2) + i2;
        let m22 = m2 * lc2 * lc2 + i2;
        let hc = -m2 * l1 * lc2 * s2;
        let gravity = [
            (m1 * lc1 + m2 * l1) * g * q[0].cos() + m2 * lc2 * g * (q[0] + q[1]).cos(),
            m2 * lc2 * g * (q[0] + q[1]).cos(),
        ];
        let bias = [
            hc * (2.0 * qd[0] * qd[1] + qd[1] * qd[1]) + gravity[0],
            -hc * qd[0] * qd[0] + gravity[1],
        ];
        // Two placements and two wrench transforms, scaled by total mass and weight.
        let tolerance = 64.0 * EPS * (m1 + m2);
        assert_close!(&model.mass_matrix(&q)[..], &[m11, m12, m12, m22][..], tolerance);
        assert_close!(&model.bias_forces(&q, &qd)[..], &bias[..], tolerance * g);
        assert_close!(&model.gravity_torques(&q)[..], &gravity[..], tolerance * g);
    }
}

// ---- Conservation and structure --------------------------------------------------------------------

/// With constant torques `τ`, `E(T) − E(0) = τᵀ (q(T) − q(0))`: the energy balance
/// integrated along an RK4 trajectory of the forward dynamics.
#[test]
fn energy_changes_by_the_work_of_the_joint_torques() {
    let model = arm7_model();
    let mut rng = Rng(13);
    let (mut q, mut qd, tau) = (rng.joints(7, 2.0), rng.joints(7, 1.0), rng.joints(7, 3.0));
    let energy = |q: &[f64], qd: &[f64]| model.kinetic_energy(q, qd) + model.potential_energy(q);
    let (q0, e0) = (q.clone(), energy(&q, &qd));
    let rate = |q: &[f64], qd: &[f64]| (qd.to_vec(), model.forward_dynamics(q, qd, &tau));
    let h = 1e-3;
    for _ in 0..200 {
        let (k1q, k1v) = rate(&q, &qd);
        let (k2q, k2v) = rate(&axpy(&q, h / 2.0, &k1q), &axpy(&qd, h / 2.0, &k1v));
        let (k3q, k3v) = rate(&axpy(&q, h / 2.0, &k2q), &axpy(&qd, h / 2.0, &k2v));
        let (k4q, k4v) = rate(&axpy(&q, h, &k3q), &axpy(&qd, h, &k3v));
        for i in 0..7 {
            q[i] += h / 6.0 * (k1q[i] + 2.0 * k2q[i] + 2.0 * k3q[i] + k4q[i]);
            qd[i] += h / 6.0 * (k1v[i] + 2.0 * k2v[i] + 2.0 * k3v[i] + k4v[i]);
        }
    }
    let work = dot(&tau, &axpy(&q, -1.0, &q0));
    // Global O(h⁴) truncation plus 200 RK4 steps, each with four
    // evaluations of the seven-link acceleration.
    let tolerance = 4.0 * 7.0 * (h.powi(4) + 200.0 * EPS) * (1.0 + e0.abs());
    assert_close!(energy(&q, &qd) - e0, work, tolerance);
}

/// `q̇ᵀ (Ṁ − 2C) q̇ = 0`, with `C q̇ = h − g` from RNEA and `Ṁ` by differences of CRBA.
#[test]
fn mass_matrix_rate_minus_twice_coriolis_is_skew() {
    for model in [arm7_model(), tree30_model()] {
        let mut rng = Rng(14);
        let n = model.len();
        for _ in 0..10 {
            let (q, qd) = (rng.joints(n, 3.0), rng.joints(n, 2.0));
            let mass_dot_qd = derivative(|e| mat_vec(&model.mass_matrix(&axpy(&q, e, &qd)), &qd));
            let coriolis = axpy(&model.bias_forces(&q, &qd), -1.0, &model.gravity_torques(&q));
            // The difference acts on a dense n²-term quadratic form. The
            // fifth derivative along q̇ amplifies the stencil error at high rates.
            let rate = dot(&qd, &mass_dot_qd);
            let tolerance = 4.0 * (n * n) as f64 * DIFFERENCE_ERROR * (1.0 + rate.abs());
            assert_close!(rate, 2.0 * dot(&qd, &coriolis), tolerance);
        }
    }
}

/// `h_G = A_G q̇` equals the sum of every link's momentum moved to the centre of mass,
/// with link twists from differences of the tree's forward kinematics.
#[test]
fn centroidal_momentum_is_the_sum_of_link_momenta() {
    for (tree, inertias) in [arm7(), tree30()] {
        let model = Multibody::new(&tree, &inertias, GRAVITY);
        let mut rng = Rng(15);
        let n = tree.len();
        for _ in 0..5 {
            let (q, qd) = (rng.joints(n, 2.0), rng.joints(n, 1.0));
            let (centroidal, columns) = model.centroidal(&q, &qd);

            let poses = tree.forward(&q);
            let mass: f64 = inertias.iter().map(SpatialInertia::mass).sum();
            let com = poses.iter().zip(&inertias).fold(Vec3::zeros(), |sum, (pose, inertia)| {
                sum + (*pose * inertia.center_of_mass()) * inertia.mass()
            }) * (1.0 / mass);
            // Each summand uses a pose action and a mass weighting.
            let roundoff = 12.0 * n as f64 * EPS;
            assert_close!((centroidal.center_of_mass() - com).norm(), 0.0, roundoff);

            let twists = derivative(|e| {
                let moved = tree.forward(&axpy(&q, e, &qd));
                (0..n).flat_map(|i| (poses[i].inverse() * moved[i]).log().0).collect()
            });
            let com_frame = Se3::new(So3::IDENTITY, com);
            let mut expected = Vector::<f64, 6>::zeros();
            for (i, inertia) in inertias.iter().enumerate() {
                let twist = Twist::<Link>::new(Vector::from_fn(|r| twists[6 * i + r]));
                let link_from_com = (poses[i].inverse() * com_frame).adjoint();
                expected += link_from_com.transpose() * inertia.momentum(&twist).into_inner();
            }
            let scale = 1.0 + expected.norm();
            // Differentiate n poses, then transport and sum six-vectors.
            let tolerance = 16.0 * n as f64 * DIFFERENCE_ERROR * scale;
            assert_close!((centroidal.momentum().into_inner() - expected).norm(), 0.0, tolerance);
            let summed =
                columns.iter().zip(&qd).fold(Wrench::<CenterOfMass>::ZERO, |s, (c, &v)| s + *c * v);
            assert_close!((summed - centroidal.momentum()).get().norm(), 0.0, roundoff * scale);

            // The CCRBI has the total mass and its centre of mass at the frame origin, and
            // the linear part of h_G is m ċ_G.
            assert_close!(centroidal.inertia().mass(), mass, roundoff * mass);
            assert_close!(centroidal.inertia().first_moment().norm(), 0.0, roundoff * mass);
            let com_rate = derivative(|e| {
                let moved = tree.forward(&axpy(&q, e, &qd));
                let sum = moved.iter().zip(&inertias).fold(Vec3::zeros(), |s, (pose, inertia)| {
                    s + (*pose * inertia.center_of_mass()) * inertia.mass()
                });
                sum.0.to_vec()
            });
            let linear = centroidal.momentum().force();
            assert_close!(&linear.0[..], &com_rate[..], tolerance);
        }
    }
}

// ---- f32 ---------------------------------------------------------------------------------------

#[test]
fn f32_dynamics_stay_consistent() {
    let (tree, inertias) = arm7();
    let to_f32 = |x: &SpatialInertia<f64>| {
        let c = x.center_of_mass();
        let i = x.inertia_about_com();
        SpatialInertia::<f32>::new(
            x.mass() as f32,
            Vec3::new(c[0] as f32, c[1] as f32, c[2] as f32),
            Matrix::from_fn(|r, k| i[r][k] as f32),
        )
    };
    let mut tree32 = Tree::<f32>::new();
    for joint in tree.joints() {
        let screw = tree.screw(joint);
        let home = tree.home(joint);
        let [w, x, y, z] = home.rotation().quaternion();
        let t = home.translation();
        let narrow = |v: Vec3<f64>| Vector(v.0.map(|s| s as f32));
        let _link = tree32
            .add(
                tree.parent(joint),
                Screw::new(narrow(screw.v()), narrow(screw.omega())),
                Se3::new(
                    So3::from_quaternion([w as f32, x as f32, y as f32, z as f32]),
                    Vec3::new(t[0] as f32, t[1] as f32, t[2] as f32),
                ),
            )
            .unwrap();
    }
    let inertias32: Vec<_> = inertias.iter().map(to_f32).collect();
    let model = Multibody::new(&tree32, &inertias32, Vec3::new(0.0f32, 0.0, -9.81));
    let mut rng = Rng(16);
    for _ in 0..10 {
        let pick =
            |rng: &mut Rng, s: f64| (0..7).map(|_| (rng.next() * s) as f32).collect::<Vec<f32>>();
        let (q, qd, tau) = (pick(&mut rng, 3.0), pick(&mut rng, 2.0), pick(&mut rng, 20.0));
        let qdd = model.forward_dynamics(&q, &qd, &tau);
        let back = model.inverse_dynamics(&q, &qd, &qdd);
        // The same ABA/RNEA budget per link as in double precision.
        let tolerance = 64.0 * 7.0 * f32::EPSILON * (1.0 + max_abs(&tau));
        assert_close!(&back[..], &tau[..], tolerance);
    }
}
