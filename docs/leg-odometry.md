# Leg observations for the invariant EKF

A stance foot measures the vector from the IMU to a point on the sole. If a
survey or an independent sensor gives that point's world coordinates, call
`InEkf::update_contact`. On uncharted terrain, call `InEkf::touchdown` to
estimate one stationary foothold together with the navigation state.

## Track an unknown foothold

Here the hip and knee each rotate about the leg's local y-axis. The chain
terminates at the ankle, 5 cm above the contact point. The example starts with
a small erroneous forward velocity. A second encoder sample at the same joint
angles shows that the body moved less than predicted.

```rust
use liebe::estimation::{FootContact, InEkf};
use liebe::kinematics::{Chain, Screw};
use liebe::{Matrix, Se3, Se23, So3, Vec3, Vector};

let y = Vec3::<f64>::unit(1);
let z = Vec3::unit(2);
let leg = Chain::new(
    [Screw::revolute(y, Vec3::zeros()), Screw::revolute(y, z * -0.30)],
    Se3::from_translation(z * -0.55),
);
let sample = |q| FootContact::try_new(&leg, &q, z * -0.05, Matrix::identity() * 1e-6);

let gravity = z * -9.81;
let velocity = Vec3::new(0.1, 0., 0.);
let state = Se23::new(So3::IDENTITY, velocity, z * 0.57);
let filter = InEkf::new(state, Matrix::identity() * 0.01, gravity);
let mut stance = filter.touchdown(sample(Vector([-0.3, 0.6])).unwrap()).unwrap();
stance.predict(-gravity, Vec3::zeros(), 0.02, Matrix::identity() * 1e-4).unwrap();
stance.update_contact(sample(Vector([-0.3, 0.6])).unwrap()).unwrap();
let filter = stance.lift_off();
assert!(filter.state().velocity()[0].abs() < 0.1);
```

The caller supplies contact timing. Start a new `Stance` on touchdown and
use fresh, time-aligned samples of the **same point** while it remains fixed.
An independent absolute position fix can also update the stance through
`Stance::update_position`. On lift-off, slip, rolling to another point, or
switching legs, marginalize the foot with `lift_off`. During flight call only
the navigation filter's prediction and available independent measurements.

One unknown support point fits in a fixed 12-dimensional covariance. The
implementation assumes rigid links, bias-corrected IMU samples, known gravity
and independent measurement errors across samples. It does not detect contact
or slip. The model leaves global translation and rotation about gravity
unobservable. A prior can still correlate those directions with measured ones.

## Map encoders to the contact point

The chain pose `T = imu_from_foot(q)` must include any fixed transform between
the hip and IMU. The local offset `x` is expressed in the tip frame. Let
`J_b` denote the body Jacobian and `Q` the encoder sample covariance in joint
order. Off-diagonal entries model correlations within this sample.

```text
y = T x
J = [R_T, −R_T [x]×] J_b
N = R̂ J Q Jᵀ R̂ᵀ
```

Here `R̂` rotates from IMU to world axes. The angular part of `J_b` rotates
the point around the ankle. Omitting that part changes the covariance when
the point is offset from the tip.

## Use a surveyed world point

For a known world point `d` the body observation is `y = Rᵀ(d − p)` before
noise. Substitute `X = exp(ξ) X̂` with `ξ = [δv; δp; δθ]` to obtain

```text
d − p̂ − R̂ y ≈ δp − [d]× δθ
H = [0, I, −[d]×]
```

A single point supplies three constraints. With gravity alone, a common yaw
about this anchor preserves the observation. Two surveyed points with a
horizontal separation also provide a heading reference.

Pass `filter.update_contact(sample, d, anchor_noise)` for each independently
measured contact. `anchor_noise` is a world-frame covariance added to `N`.
Use zero for a point whose coordinates are exact. When a noisy anchor is
measured just once, repeatedly fusing that reading would repeatedly count
the same information. A point computed from the prior pose and encoders
also shares their uncertainty. Use `touchdown` for such an unknown location.

## Propagate a stationary foot

The stance state adds the world-frame lever `u = d − p` as another vector
rotated by the group. Its right-invariant tangent is `δu = δd − δp`. At
touchdown `û = R̂ y`, so `δu` depends only on the new sample's encoder noise
to first order. The navigation covariance stays unchanged. Initialize the
lever block to `N` and its cross covariance to zero.

For a fixed foot, the nominal lever changes by the negative integrated IMU
displacement `Δp`. The invariant transition for equal inputs and the gain
for an IMU sample perturbation are

```text
δu⁺ = δu − dt δv − (dt²/2) [g]× δθ
B_u = [û⁺]× B_θ − ∂Δp/∂[f; ω]
```

The implementation carries `Δp` and its derivative directly to avoid loss of
precision far from the world origin. During stance the innovation
`R̂ y − û ≈ δu` selects the final three coordinates. The Joseph update and
left-Jacobian reset act on all twelve coordinates and retain correlations
with the foot. At lift-off the navigation marginal is the leading 9×9 block.

## Reproduce the simulation

The [walking test](../crates/liebe/src/estimation/tests/contact.rs) uses four
alternating 0.4 s support phases, a three-joint leg with an offset toe, and
50 Hz measurements. Closed-form inverse geometry supplies joint angles for
a body moving at 0.25 m/s and turning at 0.15 rad/s. Each trial draws fresh
initial, IMU, encoder and external point errors. The two leg filters share
the stance encoder samples. The world point sensor adds independent 2 mm
standard deviation per axis to each reading.

```sh
cargo test -p liebe --all-features --lib walking_with_changes_of_support -- --nocapture
```

Terminal errors over 400 independent trials of this simulated trajectory
use the Euclidean vector norm for position and velocity. The mean normalized
estimation error squared (NEES) uses the nine-dimensional navigation
marginal and has a target of 9 with a four-standard-error band of ±0.849.

| Inputs | Position RMS | Velocity RMS | Mean NEES |
| --- | ---: | ---: | ---: |
| IMU | 223.1 mm | 246.4 mm/s | 9.2152 |
| IMU and one unknown support at a time | 34.4 mm | 11.0 mm/s | 9.0328 |
| IMU and independently measured world contacts | 2.5 mm | 12.6 mm/s | 9.0385 |
