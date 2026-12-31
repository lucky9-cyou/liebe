//! Forward kinematics observations for surveyed anchors and uncharted footholds.

use super::{
    FilterError, InEkf, condition, imu_noise, observation, propagate, symmetrize, transition,
    try_covariance,
};
use crate::kinematics::{Chain, task};
use crate::{LieGroup, LieJacobian, Mat3, Matrix, Scalar, Se3, Se23, So3, Vec3, Vector};

/// A stance foot's contact point and first-order encoder covariance in IMU coordinates.
///
/// Build one sample per observation. The chain's base is the IMU frame, including
/// any mounting offset. Its tip can be an ankle or the sole itself. Supply the
/// coordinates of the contacting point in that tip frame.
///
/// ```
/// use liebe::{Mat3, Matrix, Se3, Se23, Vec3, Vector};
/// use liebe::estimation::{FootContact, InEkf};
/// use liebe::kinematics::{Chain, Screw};
///
/// let pitch = Vec3::unit(1);
/// let leg = Chain::new(
///     [Screw::revolute(pitch, Vec3::zeros()),
///      Screw::revolute(pitch, Vec3::new(0., 0., -0.3))],
///     Se3::from_translation(Vec3::new(0., 0., -0.55)),
/// );
/// let toe = Vec3::new(0., 0., -0.05);
/// let contact = FootContact::try_new(&leg, &Vector([-0.3, 0.6]), toe, Matrix::identity() * 1e-6)?;
/// let gravity = Vec3::new(0., 0., -9.81);
/// let mut filter = InEkf::new(Se23::IDENTITY, Matrix::identity(), gravity);
/// filter.update_contact(contact, Vec3::zeros(), Mat3::zeros())?;
/// assert!(filter.state().position()[2] > 0.57);
/// # Ok::<(), liebe::estimation::FilterError>(())
/// ```
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FootContact<S: Scalar> {
    position: Vec3<S>,
    covariance: Mat3<S>,
}

impl<S: Scalar> FootContact<S> {
    /// `y = T(q) x`, `Cov(y) = J Q Jᵀ` for the tip-local point `x` and encoder covariance `Q`.
    ///
    /// The joint samples `q` use radians or metres according to the joint type.
    /// Encoder errors may be correlated within one sample. Each sample
    /// needs errors independent of the IMU noise and the filter prior.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::InvalidCovariance`] for an invalid encoder covariance
    /// and [`FilterError::NonFinite`] for a non-finite point or propagated covariance.
    pub fn try_new<const N: usize>(
        leg: &Chain<S, N>,
        q: &Vector<S, N>,
        local_point: Vec3<S>,
        encoder_noise: Matrix<S, N, N>,
    ) -> Result<Self, FilterError> {
        let encoder_noise = try_covariance(encoder_noise)?;
        let foot = leg.kinematics(q);
        let position = foot.pose * local_point;
        let j = task::point_jacobian(&foot.pose, local_point) * foot.body_jacobian;
        let covariance = j * encoder_noise * j.transpose();
        if !position.iter().all(|x| x.is_finite()) || !covariance.max_abs().is_finite() {
            return Err(FilterError::NonFinite);
        }
        Ok(Self { position, covariance: symmetrize(covariance) })
    }

    /// Contact point relative to the IMU, expressed in the IMU frame.
    pub const fn position(&self) -> Vec3<S> {
        self.position
    }

    /// `J Q Jᵀ` in the IMU frame, including rotation of the tip-local offset.
    pub const fn covariance(&self) -> Mat3<S> {
        self.covariance
    }

    /// Rotate both the lever arm and its uncertainty into world axes.
    fn in_world(self, attitude: So3<S>) -> (Vec3<S>, Mat3<S>) {
        let r = attitude.to_matrix();
        (attitude * self.position, symmetrize(r * self.covariance * r.transpose()))
    }
}

impl<S: Scalar> InEkf<S> {
    /// Conditions on a stance foot at an independently observed world point `d`.
    ///
    /// The residual `d − p̂ − R̂ y` has Jacobian `[0, I, −[d]×]` for the
    /// right-invariant error. One point gives three constraints on position and
    /// attitude together. Pass zero `anchor_noise` for an exact surveyed point, or
    /// the world covariance of a fresh independent reading. Skip the foot during
    /// swing. Reusing a noisy landmark estimate as an independent reading at each
    /// step would count its information repeatedly. For a foothold estimated from
    /// the leg itself use [`Self::touchdown`].
    ///
    /// # Errors
    ///
    /// An invalid covariance, singular innovation or non-finite value returns a
    /// [`FilterError`] and leaves the estimate unchanged.
    pub fn update_contact(
        &mut self,
        foot: FootContact<S>,
        anchor: Vec3<S>,
        anchor_noise: Mat3<S>,
    ) -> Result<(), FilterError> {
        let anchor_noise = try_covariance(anchor_noise)?;
        let (lever, noise) = foot.in_world(self.state.rotation());
        self.correct(
            observation(anchor),
            anchor - self.state.position() - lever,
            noise + anchor_noise,
        )
    }

    /// Augments the filter with an unknown stationary foothold at `d̂ = p̂ + R̂ y`.
    ///
    /// This first sample initializes the [`Stance`] without constraining the
    /// navigation state. Use a fresh encoder sample for the next update.
    ///
    /// # Errors
    ///
    /// Returns [`FilterError::NonFinite`] if the world point or covariance overflows.
    pub fn touchdown(self, foot: FootContact<S>) -> Result<Stance<S>, FilterError> {
        let (lever, noise) = foot.in_world(self.state.rotation());
        // For u = d − p, δu = δd − δp depends only on this sample's encoder noise.
        let mut covariance = Matrix::zeros();
        covariance.set_block(0, 0, &self.covariance);
        covariance.set_block(9, 9, &noise);
        Stance::try_new(self.state, self.gravity, lever, covariance)
    }
}

/// A single fixed contact and the navigation state, with all cross covariances.
///
/// The additional spatial column is the world-frame lever `u = d − p`. Using this
/// difference directly avoids subtracting correlated position covariances to
/// recover a much smaller leg uncertainty. With IMU and relative contacts alone,
/// a common translation and rotation about gravity remain unobservable.
///
/// Feed [`Self::update_contact`] only samples of the same point on the same
/// foot during no-slip stance. On slip, a change of contact point or a swing,
/// [lift off](Self::lift_off) and initialize the next foothold separately.
/// For multiple surveyed points use [`InEkf::update_contact`] on independent samples.
#[must_use]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stance<S: Scalar> {
    state: Se23<S>,
    gravity: Vec3<S>,
    lever: Vec3<S>,
    covariance: Matrix<S, 12, 12>,
}

impl<S: Scalar> Stance<S> {
    fn try_new(
        state: Se23<S>,
        gravity: Vec3<S>,
        lever: Vec3<S>,
        covariance: Matrix<S, 12, 12>,
    ) -> Result<Self, FilterError> {
        let anchor = state.position() + lever;
        if !state.to_matrix().max_abs().is_finite()
            || !anchor.iter().all(|x| x.is_finite())
            || !covariance.max_abs().is_finite()
        {
            return Err(FilterError::NonFinite);
        }
        Ok(Self { state, gravity, lever, covariance: symmetrize(covariance) })
    }

    /// Estimated body-to-world rotation, world velocity and world position.
    pub const fn state(&self) -> Se23<S> {
        self.state
    }

    /// Estimated world point `d̂ = p̂ + û` of the current support.
    pub fn anchor(&self) -> Vec3<S> {
        self.state.position() + self.lever
    }

    /// Right-invariant covariance in `[δv; δp; δθ; δu]` order, where `u = d − p`.
    pub const fn covariance(&self) -> Matrix<S, 12, 12> {
        self.covariance
    }

    /// Marginalizes the foot while retaining all information in the navigation state.
    pub fn lift_off(self) -> InEkf<S> {
        InEkf { state: self.state, gravity: self.gravity, covariance: self.covariance.block(0, 0) }
    }

    /// Integrates the [IMU sample](InEkf::predict) with the world point `d` fixed.
    ///
    /// # Errors
    ///
    /// An invalid interval, invalid covariance or non-finite result returns a
    /// [`FilterError`] and leaves the estimate unchanged.
    pub fn predict(
        &mut self,
        specific_force: Vec3<S>,
        angular_velocity: Vec3<S>,
        dt: S,
        noise: Matrix<S, 6, 6>,
    ) -> Result<(), FilterError> {
        let noise = imu_noise(dt, noise)?;
        let step = propagate(self.state, self.gravity, specific_force, angular_velocity, dt);
        let lever = self.lever - step.displacement;
        // δd stays constant for equal IMU inputs, so δu changes by −Δδp.
        let phi = transition(self.gravity, dt);
        let mut flow = Matrix::<_, 12, 12>::identity();
        flow.set_block(0, 0, &phi);
        flow.set_block(9, 0, &-(phi - Matrix::identity()).block::<3, 9>(3, 0));
        // δu⁺ = −d(Δp) + [u⁺]× δθ, using the ordinary derivative of Δp.
        let lever_gain = lever.skew() * step.b.block::<3, 6>(6, 0) - step.displacement_jacobian;
        let mut gain = Matrix::<_, 12, 6>::zeros();
        gain.set_block(0, 0, &step.b);
        gain.set_block(9, 0, &lever_gain);
        let p = flow * self.covariance * flow.transpose() + gain * noise * gain.transpose();
        *self = Self::try_new(step.next.normalized(), self.gravity, lever, p)?;
        Ok(())
    }

    /// Conditions on a new independent leg sample with `R̂ y − û ≈ δu`.
    ///
    /// # Errors
    ///
    /// A singular innovation or non-finite result returns a [`FilterError`] and
    /// leaves the estimate unchanged.
    pub fn update_contact(&mut self, foot: FootContact<S>) -> Result<(), FilterError> {
        let (lever, noise) = foot.in_world(self.state.rotation());
        let mut h = Matrix::zeros();
        h.set_block(0, 9, &Mat3::identity());
        self.correct(h, lever - self.lever, noise)
    }

    /// Conditions the joint estimate on an independent world position fix `z = p + n`.
    ///
    /// # Errors
    ///
    /// An invalid covariance, singular innovation or non-finite value returns a
    /// [`FilterError`] and leaves the estimate unchanged.
    pub fn update_position(&mut self, z: Vec3<S>, noise: Mat3<S>) -> Result<(), FilterError> {
        let noise = try_covariance(noise)?;
        let p = self.state.position();
        let mut h = Matrix::zeros();
        h.set_block(0, 0, &observation(p));
        self.correct(h, z - p, noise)
    }

    /// The extra column is an SE(3) translation sharing the attitude of SE₂(3).
    fn correct(
        &mut self,
        h: Matrix<S, 3, 12>,
        residual: Vec3<S>,
        noise: Mat3<S>,
    ) -> Result<(), FilterError> {
        let (delta, posterior) = condition(self.covariance, h, residual, noise)?;
        let navigation = delta.segment(0);
        let mut foot = Vector::zeros();
        foot.set_segment(0, &delta.segment::<3>(9));
        foot.set_segment(3, &delta.segment::<3>(6));
        let j = Se3::left_jacobian(foot);
        let mut reset = Matrix::<_, 12, 12>::zeros();
        reset.set_block(0, 0, &Se23::left_jacobian(navigation));
        reset.set_block(9, 6, &j.block::<3, 3>(0, 3));
        reset.set_block(9, 9, &j.block::<3, 3>(0, 0));
        let state = (Se23::exp(navigation) * self.state).normalized();
        let lever = Se3::exp(foot) * self.lever;
        *self = Self::try_new(state, self.gravity, lever, reset * posterior * reset.transpose())?;
        Ok(())
    }
}
