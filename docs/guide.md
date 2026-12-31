# A guide to liebe’s conventions

A camera moves one metre along its own x-axis. Which world coordinate changes?
The answer depends on the direction of the transform and the frame of the
increment. The examples below make both explicit.

Each Rust block runs independently with `cargo test -p liebe --all-features --doc`.
The [conventions and numerical thresholds](decisions.md) give the full storage
layouts. The [examples](../crates/liebe/examples) combine these operations in
complete programs.

## Read a transform from right to left

`world_from_camera` takes coordinates expressed in the camera frame and returns
coordinates in the world frame. The destination comes first in the type
`Transform<World, Camera>`. Its third parameter defaults to `Se3<f64>`.

```text
   p_camera ──── world_from_camera ────▶ p_world
              Transform<World, Camera>

   world_from_camera  =  world_from_rig  *  rig_from_camera
        World ← Camera      World ← Rig       Rig ← Camera
                                     └───┬───┘
                                     must match
```

Here the rig sits two metres above the origin and the camera sits one metre
along the rig’s x-axis. All three frames share the same orientation.

```rust
use liebe::frames::{In, Transform, frames};
use liebe::{Point, Se3, Vec3};

frames!(World, Rig, Camera);
let world_from_rig = Transform::<World, Rig>::new(Se3::from_translation(Vec3::unit(2) * 2.0));
let rig_from_camera = Transform::<Rig, Camera>::new(Se3::from_translation(Vec3::unit(0)));
let world_from_camera = world_from_rig * rig_from_camera;
assert_eq!(world_from_camera, rig_from_camera.then(world_from_rig));

let origin = In::<Camera, _>::new(Point::new(0.0, 0.0, 0.0));
let position: In<World, _> = world_from_camera * origin;
assert_eq!(position.get().xyz(), Vec3::new(1.0, 0.0, 2.0));
```

Reversing that product would give `Camera` and `World` as the inner frames.
Rust rejects the mismatch. When you learn the frame names at runtime,
`FrameTree::transform(dst, src)` uses the same order. Use `try_mul` to compose
transforms or move a value between frames. It checks the shared frame at
runtime. Use IDs from the same tree for both operands. Check both IDs to
recover a statically typed transform.

```rust
use liebe::frames::{FrameTree, frames};
use liebe::{Se3, Vec3};

frames!(World, Camera);
let mut tree = FrameTree::<Se3<f64>>::new();
let world = tree.add_root("world");
let pose = Se3::from_translation(Vec3::new(1.0, 0.0, 2.0));
let camera = tree.add("camera", world, pose).unwrap();
let world_from_camera = tree.transform(world, camera).unwrap();
assert_eq!((world_from_camera.dst(), world_from_camera.src()), (world, camera));
let origin = tree.tag(camera, Vec3::zeros()).unwrap();
let position = world_from_camera.try_mul(origin).unwrap();
assert_eq!(position.frame(), world);
assert_eq!(*position.get(), pose.translation());

let typed = world_from_camera.try_into_static::<World, Camera>(world, camera).unwrap();
assert_eq!(*typed.get(), pose);
```

## Read a tangent vector in blocks

Angular components are in radians. `Vector` stores the translational blocks
first and the rotation vector `ω` next. Only `Sim3` has a log-scale component.

| Group | Tangent | Meaning |
| --- | --- | --- |
| `So3` | `[ω]` | Rotation |
| `Se3` | `[v; ω]` | Linear and angular motion |
| `Se23` | `[v; p; ω]` | Velocity, position and attitude increments |
| `Sim3` | `[v; ω; σ]` | Rigid motion and log scale `σ = ln s` |

For `Se3::exp`, the translation is `J_l(ω) v`. Imagine moving forward at a
constant speed while turning left. Travelling a distance of `π/2` on a unit
circle takes you one metre forward and one metre left.

```rust
use core::f64::consts::FRAC_PI_2;
use liebe::{Bivector, LieGroup, Motor, Se3, Vec3, Vector, assert_close};

let arc = Vector([FRAC_PI_2, 0.0, 0.0, 0.0, 0.0, FRAC_PI_2]);
let pose = Se3::exp(arc);
// Allow four rounding units at the metre scale for the arc and its translation.
assert_close!((pose.translation() - Vec3::new(1.0, 1.0, 0.0)).norm(), 0.0, 4.0 * f64::EPSILON);
assert_eq!(pose.motor(), Motor::exp(Bivector::from_twist(arc)));
```

`Bivector::from_twist` converts the same motion to the plane-based algebra
using `B = −½ (vₓ e01 + vᵧ e02 + v_z e03 + ωₓ e23 + ωᵧ e31 + ω_z e12)`.

## Apply increments on the right

The `Manifold` methods `boxplus` and `boxminus` use body coordinates for Lie
groups. The increment of a `Transform<Dst, Src>` lives in `Src`.

```text
   x ⊞ δ = x · exp(δ)            x ⊟ y = log(y⁻¹ · x)
   x ──exp(δ)──▶ x ⊞ δ          y ⊞ (x ⊟ y) = x
```

Turn the camera by 90° around world z. A one-metre step along camera x now
moves it along world y.

```rust
use core::f64::consts::FRAC_PI_2;
use liebe::frames::{In, Transform, frames};
use liebe::{LieGroup, Manifold, Se3, So3, Vec3, Vector, assert_close};

frames!(World, Camera);
let yaw = So3::exp(Vec3::unit(2) * FRAC_PI_2);
let pose = Transform::<World, Camera>::new(Se3::from_rotation(yaw));
let step = In::<Camera, _>::new(Vector([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]));
let moved = pose.boxplus(step);
// Both checks measure a unit step after rotation and translation.
let tolerance = 4.0 * f64::EPSILON;
assert_close!((moved.get().translation() - Vec3::unit(1)).norm(), 0.0, tolerance);
assert_close!((*moved.boxminus(&pose).get() - *step.get()).norm(), 0.0, tolerance);
```

To differentiate `exp` under this convention, use the right Jacobian
`J_r(ξ) = J_l(−ξ)`. To first order,
`exp(ξ + δ) ≈ exp(ξ) · exp(J_r(ξ) δ)`.

## Change frames without changing power

The adjoint moves a tangent between frames according to
`g · exp(ξ) · g⁻¹ = exp(Ad_g ξ)`. Use `transform.transport(delta)` for a
frame-tagged increment. For spatial velocities and forces, `*` selects the
correct transformation from the type.

| Quantity | Blocks | Change of frame |
| --- | --- | --- |
| `Twist<F>` | `[linear velocity; angular velocity]` | `Ad_g` |
| `Wrench<F>` | `[force; torque about the origin]` | `Ad_g⁻ᵀ` |

A force of 4 N along y, applied two metres along x, adds 8 N·m of torque about
the base z-axis. The linear part of the twist changes too. Their pairing
`v · f + ω · τ` still gives 12 W.

```rust
use liebe::frames::{Transform, Twist, Wrench, frames, power};
use liebe::{Se3, Vec3};

frames!(Base, Tool);
let base_from_tool = Transform::<Base, Tool>::new(Se3::from_translation(Vec3::unit(0) * 2.0));
let motion = Twist::<Tool>::from_velocity(Vec3::unit(1) * 3.0, Vec3::unit(2));
let load = Wrench::<Tool>::from_load(Vec3::unit(1) * 4.0, Vec3::zeros());
assert_eq!((base_from_tool * load).torque(), Vec3::unit(2) * 8.0);
assert_eq!(power(motion, load), 12.0);
assert_eq!(power(base_from_tool * motion, base_from_tool * load), 12.0);
```

For a frame-tagged Jacobian `j`, the same pairing gives joint forces or
torques as `j.transpose() * load`. The frame of the load must match the
Jacobian’s spatial coordinates.

## Choose the principal logarithm

`log` returns a rotation vector of length in `[0, π]`. A 190° turn about
`+z` comes back as 170° about `−z`. The Hamilton quaternions `q` and `−q`
represent the same rotation. `PartialEq` compares the stored components
`[w, x, y, z]`. The logarithm picks the sign with positive `w`. At exactly
`w = 0`, it makes the first nonzero component of `[x, y, z]` positive.

```rust
use core::f64::consts::PI;
use liebe::{LieGroup, So3, Vec3, assert_close};

let z = Vec3::unit(2);
let turn = So3::exp(z * 190_f64.to_radians());
// Two ulps near π cover the conversion to radians and the principal logarithm.
assert_close!((turn.log() + z * 170_f64.to_radians()).norm(), 0.0, 4.0 * f64::EPSILON);

let a = So3::from_quaternion([0.0, 0.0, 0.0, 1.0]);
let b = So3::from_quaternion([0.0, 0.0, 0.0, -1.0]);
assert_ne!(a, b);
assert_eq!(a.log(), b.log());
assert_eq!(b.log(), z * PI);
```

After many products, call `So3::normalized()` to remove quaternion norm
drift while keeping the same sign. On `Se23` and `Sim3`, `normalized()`
only changes the rotation. On `Se3` it projects the whole motor back onto
the Study quadric.

## Sample a trajectory in body coordinates

A uniform cubic spline uses four controls per segment. With `n` controls it
covers `n − 3` time steps. Its controls shape the curve, so the curve can
start away from the first control. Keep consecutive rotations less than a
half turn apart to choose a unique short arc.

Here the camera controls are spaced one metre apart at half-second intervals.
The trajectory starts at `x = 1` and moves at 2 m/s. The derivative carries the
camera frame of the right increment.

```rust
use liebe::frames::{In, Transform, frames};
use liebe::spline::{Knots, Se3Spline};
use liebe::{Se3, Vec3, Vector, assert_close};

frames!(World, Camera);
let controls = [0.0, 1.0, 2.0, 3.0].into_iter()
    .map(|x| Transform::<World, Camera>::new(Se3::from_translation(Vec3::unit(0) * x)))
    .collect();
let path = Se3Spline::<f64, _>::new(Knots::new(0.0, 0.5, 4), controls);
let sample = path.sample(0.25);
let velocity: In<Camera, Vector<f64, 6>> = sample.velocity();
// Three increments with unit translations and rounded cubic weights.
assert_close!(sample.pose().get().translation()[0], 1.5, 4.0 * f64::EPSILON);
assert_close!(velocity.get()[0], 2.0, 4.0 * f64::EPSILON);
assert!(path.try_sample(0.6).is_none());
```

## Build flat geometry from planes

In projective geometric algebra (PGA) `R(3,0,1)`, the plane at infinity is
`e0`. The constructor `Plane::new(a, b, c, d)` takes the coefficients of
`ax + by + cz + d = 0` in equation order. `to_array()` gives basis order.

```text
   grade 1   plane     d e0 + a e1 + b e2 + c e3
   grade 2   line      direction (e23 e31 e12) + moment (e01 e02 e03)
   grade 3   point     x e032 + y e013 + z e021 + w e123
   even      motor     (1 e23 e31 e12) + (e0123 e01 e02 e03)

   meet  ^   plane ^ plane → line        plane ^ line → point
   join  &   point & point → line        point & line → plane
```

Joining a finite point with an ideal point gives the line through the first
point in the second point’s direction. Intersect that line with the ceiling
at `z = 3`, then reflect the intersection across the floor.

```rust
use liebe::{Plane, Point, Reflect, Vec3};

let ceiling = Plane::new(0.0, 0.0, 1.0, -3.0);
let floor = Plane::from_normal(Vec3::unit(2), 0.0);
assert_eq!(ceiling.to_array(), [-3.0, 0.0, 0.0, 1.0]);

let foot = Point::from_homogeneous(Vec3::new(1.0, 2.0, 0.0), 1.0);
let up = Point::ideal(0.0, 0.0, 1.0);
let hit = ceiling ^ (foot & up);
assert_eq!(hit.xyz(), Vec3::new(1.0, 2.0, 3.0));
assert_eq!(floor.reflect(hit).parts().1, -1.0);
assert_eq!(floor.reflect(hit).xyz(), Vec3::new(1.0, 2.0, -3.0));
assert_eq!(floor.reflect(foot & up), -(floor.reflect(foot) & floor.reflect(up)));
```

A motor acts by the sandwich `M X M̃` and preserves incidence. Reflections
preserve meets and negate joins. They also change a point’s weight from
`w` to `−w`. Use `xyz()` to divide by the weight for finite points. At
`w = 0`, the point represents a direction.

## Intersect round objects

The default `cga` feature adds conformal geometric algebra `R(4,1)`. Its null
basis is `{e1, e2, e3, e0, ei}`, with origin `e0`, infinity `ei` and
`e0 · ei = −1`. The inner product of two embedded points measures distance.

```text
   X = x + ½‖x‖² ei + e0                  X · Y = −½ ‖x − y‖²
   sphere = c + ½(‖c‖² − r²) ei + e0      plane = n − d ei     (n·x + d = 0)

   sphere ^ sphere → circle        circle ^ sphere → point pair
   plane ^ plane   → line          line ^ sphere   → point pair
   point & point   → point pair    pair & point    → circle
```

The crate root reserves `Point`, `Plane`, `Line` and `Motor` for PGA. Use
`cga::Point` and the other qualified names for conformal objects. Conversions
are explicit. `cga::Point::try_from` preserves the PGA weight. It rejects
ideal points, non-finite inputs and points whose last coefficient cannot
represent a null vector at that weight.

Far from the origin, squaring large coordinates can erase small distances.
Use `cga::Local` to shift coordinates before embedding them. Here two
spheres of radius 2 have centers two units apart. Their intersection is a
circle at the midpoint with squared radius `2² − 1² = 3`.

```rust
#[cfg(feature = "cga")]
{
    use liebe::{Vec3, cga};

    let midpoint = Vec3::new(1_000_000.0, 0.0, 0.0);
    let local = cga::Local::new(midpoint);
    let left = local.sphere(midpoint - Vec3::unit(0), 2.0);
    let right = local.sphere(midpoint + Vec3::unit(0), 2.0);
    let circle = left ^ right;
    assert_eq!(local.circle_center(&circle), Some(midpoint));
    assert_eq!(circle.radius_squared(), 3.0);
}
```

Use `cga::PointPair::points` to split a real pair into two points. It returns
`None` for an imaginary pair. `cga::Motor` combines rotations and translations,
and `cga::Similarity` adds dilations.

## Scale before adding the translation

A similarity maps `p ↦ s R p + t`. The displacement `t` is already in
destination units. `Sim3::rigid_part` keeps that displacement and the
rotation. The scalar `s` must be positive, and its logarithm is the last
component of the tangent.

```rust
use liebe::{LieGroup, Sim3, So3, Vec3, assert_close};

let x = Vec3::<f64>::unit(0);
let map = Sim3::try_new(So3::IDENTITY, x * 3.0, 2.0).unwrap();
assert_eq!(map * x, x * 5.0);
assert_eq!(map.rigid_part() * x, x * 4.0);
assert_close!(map.log()[6], 2_f64.ln(), f64::EPSILON);
assert!(Sim3::try_new(So3::IDENTITY, x, 0.0).is_none());
```

## Turn a pose residual into a velocity

For a target `T*` and current pose `T`, the body-frame residual is
`r = T ⊟ T* = log(T*⁻¹ T)`. Differential IK tries to achieve
`J q̇ = −k r`. Its output is a **rate**. Multiply by the interval `dt`
once to obtain a joint displacement.

A sliding joint at 0.9 m seeks a target at 2 m. Its 1 m stop leaves only
0.1 m of travel. With a 0.2 s interval, the maximum feasible rate is 0.5 m/s.

```rust
use liebe::kinematics::{Chain, Screw, differential::DifferentialIk};
use liebe::{Se3, Vec3, Vector, assert_close};

let x = Vec3::<f64>::unit(0);
let slide = Chain::new([Screw::prismatic(x)], Se3::IDENTITY)
    .with_limits(Vector([0.0]), Vector([1.0]));
let q = Vector([0.9]);
let dt = 0.2;
let step = DifferentialIk::new(&slide, &q, dt);
let task = step.linearize(&Se3::from_translation(x * 2.0));
let (rate, report) = step.solve(&[task.objective()]).unwrap();
assert_eq!(report.active_count(), 1);
// The stop, rate and residual are near one after subtraction and division by dt.
let tolerance = 4.0 * f64::EPSILON;
assert_close!(report.task_residuals()[0], 1.1, tolerance);
assert_close!(rate[0], 0.5, tolerance);
assert_close!((q + rate * dt)[0], 1.0, tolerance);
```

For a pose or orientation target, `step.linearize(&target)` uses
`kinematics::task::pose` or `kinematics::task::orientation`. To control
only the link origin, use `step.at_tip(|t| task::position(t, point))`
with a world point `point`. A vector passed to `step.linearize` specifies
a joint posture. Both `linearize` and `at_tip` return a `TaskLinearization`
with the task residual and its joint Jacobian.

Call `acceleration_limits(previous, lower, upper)` with the last commanded
velocity. The solver uses the acceleration opposing motion to leave room to
brake at each finite stop. For a speed `u` that takes more than one tick to
brake at rate `a`, leave at least `u dt / β + u² / (2a)` of travel, where
`β` is the barrier gain. The solver also reserves room for position rounding.

If a measured position is already past a stop, command a target inside the
range. Recovery can take several cycles. A joint at or beyond a stop cannot
move farther out. If that conflicts with the acceleration window, the solver
returns `QpError::Infeasible` through `DifferentialError::QuadraticProgram`.

With `solve`, the report gives one unweighted residual norm per task before
integration, in input order. Weights trade off tasks in a single solve.

With `solve_hierarchy(&[high, low])`, the lower level must preserve the
task velocities achieved at the higher level. The result is again
`(rate, report)`. Now `report.task_residuals()` gives one norm per level,
from highest to lowest priority. A level with several tasks stacks their
unweighted residuals before taking the norm. The report counts tight
constraints at the final rate and sums iterations over all levels.

## Predict motion from a body-mounted IMU

`Se23::new(rotation, velocity, position)` stores body-to-world attitude and
two vectors expressed in world coordinates. `InEkf::predict` takes
bias-corrected body measurements of specific force and angular velocity.
With gravity `g`, the world acceleration is `g + R f`. A stationary, level
sensor with identity attitude therefore measures `f = −g`.

```rust
use liebe::{Matrix, Se23, Vec3, estimation::InEkf};

let gravity = Vec3::new(0.0, 0.0, -9.81);
let mut filter = InEkf::new(Se23::<f64>::IDENTITY, Matrix::identity(), gravity);
let noise = Matrix::identity() * 1e-4;
filter.predict(-gravity, Vec3::zeros(), 0.01, noise).unwrap();
assert_eq!(filter.state().velocity(), Vec3::zeros());
assert_eq!(filter.state().position(), Vec3::zeros());
```

The filter tracks the right-invariant error `log(X X̂⁻¹)` in
`[δv; δp; δθ]` order. Its correction multiplies the estimate on the **left**.
To convert a body-frame covariance into this convention, use
`P = Ad_X̂ P_body Ad_X̂ᵀ`. As with `estimation::try_covariance`, the filter
averages the triangles when they agree within the pairwise roundoff budget.
If cancellation in a trusted change of frame exceeds that budget, form
`p.zip_map(p.transpose(), f64::midpoint)` before validation.
Position observations are in world coordinates. A numerically rank-deficient
innovation returns `FilterError::SingularInnovation` and leaves the estimate unchanged.

For [leg odometry](leg-odometry.md), use `FootContact::try_new` with a chain
based at the IMU. Call `update_contact` for an independently surveyed world
point or `touchdown` to estimate one unknown foothold during stance.

## Evaluate coefficients near zero

In `(θ − sin θ) / θ³`, subtraction can erase the numerator even when
`θ` is nonzero. The `series` functions use Taylor expansions where needed.
The half-angle identity `(1 − cos θ) / θ² = ½ sinc²(θ/2)` avoids a second
cancellation. These limits also give the identity rotation’s Jacobian.

```rust
use liebe::series::{one_minus_cos_over_sq, sinc, theta_minus_sin_over_cube};
use liebe::{LieJacobian, Mat3, So3, Vec3};

assert_eq!(sinc(0_f64), 1.0);
assert_eq!(one_minus_cos_over_sq(0_f64), 0.5);
assert_eq!(theta_minus_sin_over_cube(0_f64), 1.0 / 6.0);
assert_eq!(So3::<f64>::left_jacobian(Vec3::zeros()), Mat3::identity());
```
