//! Shared factors and a deterministic random source. Include with `mod common;`.
#![allow(dead_code)]

pub mod se3;

use liebe_core::{LieGroup, LieJacobian, So3, Vec3, Vector};
use liebe_solve::{Factor, Jacobians, Keys, Values, VarId};

/// xorshift64*: deterministic, so solver tests never flake.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    /// Uniform in `[0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let bits = self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11;
        bits as f64 / (1u64 << 53) as f64
    }

    /// Standard normal, by Box–Muller.
    pub fn normal(&mut self) -> f64 {
        let (u, v) = (1.0 - self.uniform(), self.uniform());
        (-2.0 * u.ln()).sqrt() * (core::f64::consts::TAU * v).cos()
    }

    /// `N(0, σ² I)`.
    pub fn gaussian<const N: usize>(&mut self, sigma: f64) -> Vector<f64, N> {
        Vector::from_fn(|_| sigma * self.normal())
    }

    /// A unit vector, uniform on the sphere.
    pub fn direction(&mut self) -> Vec3<f64> {
        self.gaussian::<3>(1.0).normalized()
    }

    /// A rotation, uniform on `SO(3)`.
    pub fn rotation(&mut self) -> So3<f64> {
        So3::from_quaternion(self.gaussian::<4>(1.0).0)
    }

    /// A rotation vector of length up to `max_angle`.
    pub fn rotation_vector(&mut self, max_angle: f64) -> Vec3<f64> {
        self.direction() * (max_angle * self.uniform())
    }
}

/// Rotation angle of `a⁻¹ b`.
pub fn angle_between(a: So3<f64>, b: So3<f64>) -> f64 {
    (a.inverse() * b).angle()
}

/// `r = log(R̄⁻¹ R)`.
pub struct Prior {
    pub rotation: VarId<So3<f64>>,
    pub measured: So3<f64>,
}

impl Factor<f64, 3> for Prior {
    fn keys(&self) -> impl Keys {
        self.rotation
    }

    fn residual(&self, x: &Values<f64>) -> Vector<f64, 3> {
        (self.measured.inverse() * x[self.rotation]).log()
    }

    /// `∂r/∂δ = J_r⁻¹(r)`.
    fn jacobians(&self, x: &Values<f64>, j: &mut Jacobians<f64, 3>) {
        j.set(self.rotation, So3::right_jacobian_inv(self.residual(x)));
    }
}

/// `r = log(R̄ᵢⱼ⁻¹ Rᵢ⁻¹ Rⱼ)` for a relative rotation measurement.
pub struct Between {
    pub from: VarId<So3<f64>>,
    pub to: VarId<So3<f64>>,
    pub measured: So3<f64>,
}

impl Factor<f64, 3> for Between {
    fn keys(&self) -> impl Keys {
        (self.from, self.to)
    }

    fn residual(&self, x: &Values<f64>) -> Vector<f64, 3> {
        (self.measured.inverse() * x[self.from].inverse() * x[self.to]).log()
    }

    /// `∂r/∂δⱼ = J_r⁻¹(r)` and `∂r/∂δᵢ = −J_r⁻¹(r) Ad(Rⱼ⁻¹ Rᵢ)`.
    fn jacobians(&self, x: &Values<f64>, j: &mut Jacobians<f64, 3>) {
        let jr_inv = So3::right_jacobian_inv(self.residual(x));
        let relative = (x[self.to].inverse() * x[self.from]).adjoint();
        j.set(self.from, -(jr_inv * relative));
        j.set(self.to, jr_inv);
    }
}
