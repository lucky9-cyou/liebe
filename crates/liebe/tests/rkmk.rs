//! RK-MK4 against classical RK4 in a matrix chart, with a Padé exponential.

use core::f64::consts::PI;

use liebe::dynamics::{ExternalLoad, Integrator, RigidBody, RkMk4, State};
use liebe::{LieGroup, Mat3, Matrix, Scalar, So3, Vec3, Vector, assert_close};

/// `(exp K, Jᵣ(σ)⁻¹)` from the same [16/16] Padé approximant, `K = [σ]×`.
fn pade(sigma: Vec3<f64>) -> (Mat3<f64>, Mat3<f64>) {
    // On the imaginary axis the residual |P(−z) exp(z) − P(z)| is bounded by
    // |z|³³ (16!)² / (32! 33!), below 4e-24 for these stages.
    assert!(sigma.norm() <= 1.5 * PI);
    let k = sigma.skew();
    let identity = Mat3::identity();
    // P(K) = I + K B(K). Horner's rule uses cₙ/cₙ₋₁ = (17 − n)/(n(33 − n)).
    let mut b = Mat3::zeros();
    for n in (1..=16).rev() {
        let ratio = f64::from(17 - n) / f64::from(n * (33 - n));
        b = (identity + k * b) * ratio;
    }
    let p = identity + k * b;
    // P(−K) = P(K)ᵀ. Cancel K symbolically in Jᵣ = (I − exp(−K))/K
    // to get P(K)⁻¹ (B(K) + B(K)ᵀ), including the nullspace of K.
    let rotation = p.transpose().try_inverse().unwrap() * p;
    let jr_inverse = (b + b.transpose()).try_inverse().unwrap() * p;
    (rotation, jr_inverse)
}

// The quaternion (1, 1, 1, 1)/2 cyclically permutes the coordinate axes.
const ATTITUDE: Mat3<f64> = Matrix([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
const MOMENTS: Vec3<f64> = Vec3::new(1.0, 1.5, 2.0);
const MASS: f64 = 2.0;
const LEVER: Vec3<f64> = Vec3::new(0.25, 0.5, -0.125);

// Each row holds a three-vector, in the order σ, x, Π, p.
type Chart = Matrix<f64, 4, 3>;
const INITIAL: Chart = Matrix([[0.0; 3], [-0.5, 0.75, 0.125], [1.0, -1.5, 0.5], [0.5, 0.25, 1.5]]);

/// An off-centre spring couples the attitude and translation at every stage.
fn rate(y: Chart) -> Chart {
    let [sigma, x, pi, p] = y.0.map(Vector);
    let (increment, jr_inverse) = pade(sigma);
    let r = ATTITUDE * increment;
    let omega = pi.zip_map(MOMENTS, |momentum, inertia| momentum / inertia);
    let force = -(x + r * LEVER);
    let torque = LEVER.cross(&(r.transpose() * force));
    Matrix([(jr_inverse * omega).0, (p * (1.0 / MASS)).0, (pi.cross(&omega) + torque).0, force.0])
}

fn reference_step(h: f64) -> Chart {
    let k1 = rate(INITIAL);
    let k2 = rate(INITIAL + k1 * (h / 2.0));
    let k3 = rate(INITIAL + k2 * (h / 2.0));
    let k4 = rate(INITIAL + k3 * h);
    INITIAL + (k1 + 2.0 * k2 + 2.0 * k3 + k4) * (h / 6.0)
}

fn check_step<S: Scalar>(h: f64) {
    let vector = |v: Vec3<f64>| Vector(v.0.map(S::lit));
    let [_, position, angular_momentum, linear_momentum] = INITIAL.0.map(Vector).map(vector);
    let attitude = So3::from_quaternion([S::HALF; 4]);
    let initial = State { attitude, position, angular_momentum, linear_momentum };
    let body = RigidBody::principal(vector(MOMENTS), S::lit(MASS));
    let lever = vector(LEVER);
    let spring = |r: &So3<S>, x: &Vec3<S>| {
        let force = -(*x + *r * lever);
        ExternalLoad { force, torque: lever.cross(&(r.inverse() * force)) }
    };
    let step = RkMk4.step(&body, &spring, &initial, S::lit(h)).state();
    let [sigma, x, pi, p] = reference_step(h).0.map(Vector);

    // ‖Jᵣ⁻¹‖₂ ≤ 3π/(2√2). Budget 16 ε per stage for the short products and solves,
    // at unit scale for rotations and at the scale of each state vector otherwise.
    let tolerance = 4.0 * 16.0 * S::EPSILON.to_f64();
    let rotation = step.attitude.to_matrix();
    let actual = Mat3::from_fn(|i, j| rotation[i][j].to_f64());
    assert_close!(actual, ATTITUDE * pade(sigma).0, tolerance);
    for (actual, expected) in
        [(step.position, x), (step.angular_momentum, pi), (step.linear_momentum, p)]
    {
        assert_close!(actual, vector(expected), tolerance * (1.0 + expected.max_abs()));
    }
}

#[test]
fn rkmk4_matches_the_pade_step() {
    // The last step goes beyond π, where folding the stage angles changes Jᵣ.
    for h in [0.0, 1.0 / 65_536.0, 0.125, -0.5, 1.5, 2.0] {
        check_step::<f64>(h);
        check_step::<f32>(h);
    }
}
