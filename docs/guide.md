# A guide to liebe's conventions

Spatial math code mostly goes wrong in the conventions, not in the formulas: a transform
read backwards, a perturbation applied on the wrong side, a tangent vector whose halves
are swapped. liebe fixes one convention for each of these and uses it everywhere. This
guide explains them with pictures. The tables of record (storage orders, thresholds) live
in [`decisions.md`](decisions.md); when the two disagree, `decisions.md` wins.

## Transforms are named `Dst from Src`

A transform re-expresses a quantity given in one frame in another. liebe writes it
`ᴰˢᵗT_Src`, spells it `dst_from_src` in code, and types it `Transform<Dst, Src>`:

```text
   p_camera ──── world_from_camera ────▶ p_world
              Transform<World, Camera>
```

With that name, composition reads like cancelling units — the inner frames must match,
and the result keeps the outer ones:

```text
   world_from_camera  =  world_from_rig  *  rig_from_camera
        World ← Camera      World ← Rig       Rig ← Camera
                                     └───┬───┘
                                     must match
```

`liebe_core::frames` turns the "must match" into a type check: `rig_from_camera * world_from_rig`
does not compile, and neither does adding a `Camera` point to a `World` point. When the
frames are only known at runtime (a robot description, a scene graph), a `FrameTree`
uses `tree.transform(world, camera)` in the same destination-first order. The result's
`try_into_static::<World, Camera>(world, camera)` checks both ids and restores the static types.

`a.then(b)` is `b * a`, for code that reads better in time order: "first camera to rig,
then rig to world".

## Tangent vectors: translation, rotation, scale

Every group uses the same order in its tangent space:

```text
   so(3):   ω                    [ωx ωy ωz]
   se(3):   ξ = [v; ω]           [vx vy vz │ ωx ωy ωz]
   sim(3):  ζ = [v; ω; σ]        [vx vy vz │ ωx ωy ωz │ σ]      σ = ln s
```

So the rotational block of an `SE(3)` Jacobian always starts at index 3, and an `SE(3)`
tangent is literally the first six entries of a `Sim(3)` tangent with `σ = 0`.

## Perturbations act on the right

Increments are applied in the body frame, on the right of the current estimate:

```text
   x ⊞ δ = x · exp(δ)            x ⊟ y = log(y⁻¹ · x)

   x ──exp(δ)──▶ x ⊞ δ          y ⊞ (x ⊟ y) = x
   (δ is expressed in x's own frame)
```

The Jacobians follow suit. `J_r(ξ)` is the one that appears with right perturbations,

```text
   exp(ξ + δ) ≈ exp(ξ) · exp(J_r(ξ) δ),      J_r(ξ) = J_l(−ξ),
```

and the adjoint moves a tangent vector between frames:
`g · exp(ξ) · g⁻¹ = exp(Ad_g ξ)`. A `Transform<World, Camera>` has a tangent
`In<Camera, Vector<f64, 6>>` and can be optimized directly. The spatial velocity
`Twist<Camera>` transforms by `Ad_g`, while a `Wrench<Camera>` transforms by
`Ad_g⁻ᵀ`. This preserves `power(twist, wrench)` and makes `j.transpose() * wrench`
a vector of joint torques for a Jacobian `j` in the same frame.

## Logarithms are principal

`log` always returns the rotation angle in `[0, π]`. Rotating 190° about `+z` comes back as
170° about `−z`, and `exp(log(R)) = R` holds exactly through the half turn. Rotations are
stored as quaternions, where `q` and `−q` are the same rotation; `log` picks the
representative with `w ≥ 0`, breaking the `w = 0` tie deterministically, so equal
rotations always have equal logarithms.

Consecutive spline control points are differenced with this `log`, so they must be less
than a half turn apart.

## Geometry in plane-based PGA

`R(3,0,1)` has one basis vector per plane direction plus `e0` for the plane at infinity.
Everything else is built from planes:

```text
   grade 1   planes         a x + b y + c z + d = 0   ↔   d e0 + a e1 + b e2 + c e3
   grade 2   lines          direction (e23 e31 e12)  +  moment (e01 e02 e03)
   grade 3   points         (x, y, z, w)             ↔   x e032 + y e013 + z e021 + w e123
   even      motors         rotor (s, e23, e31, e12) +  ideal (e0123, e01, e02, e03)
```

Two operators do most of the work:

```text
   meet  ^   plane ^ plane → line        plane ^ line → point
   join  &   point & point → line        point & line → plane
```

Parallel planes meet in a line at infinity and directions are points with `w = 0`, so
none of these needs a special case. A motor `M` moves every kind of object with the same
sandwich `M X M̃` and preserves incidence: `M(a ^ b) = (M a) ^ (M b)`.

Reflections are the one place to be careful. They preserve meets but negate joins, and a
reflected point comes back with weight `−w`. Lines keep their sign under the sandwich,
which shows up as a flipped direction. `Point::xyz` divides by the weight, so Euclidean
coordinates come out right either way.

An `SE(3)` twist and a PGA bivector are the same object:

```text
   ξ = [v; ω]   ↔   B = −½ (v·e0i + ω·e_jk),      M = exp(B)
```

## Round geometry in conformal GA (`cga`)

`liebe_core::cga` (feature `cga`, on by default) is `R(4,1)` on the null basis
`{e1, e2, e3, e0, ei}`, with `e0` the origin, `ei = e∞` infinity and `e0 · ei = −1`. A point
embeds as a null vector, and inner products measure distance:

```text
   X = x + ½‖x‖² ei + e0            X · Y = −½ ‖x − y‖²
   sphere  σ = c + ½(‖c‖² − r²) ei + e0     plane  π = n − d ei   (n·x + d = 0)
```

Every object is stored in its IPNS form (`x` is on `A` when `X ⌋ A = 0`), so, as in PGA, the
outer product intersects and the grade climbs with each constraint:

```text
   grade 1   points, spheres, planes      sphere ^ sphere → circle       plane ^ plane → line
   grade 2   circles, lines               circle ^ sphere → point pair   line ^ sphere → pair
   grade 3   point pairs                  point & point   → point pair   pair & point  → circle
```

`PointPair::points` splits a pair into its two points (or reports an imaginary pair),
`Circle::center` and `radius_squared` read circles back, and `Sphere::invert` is inversion.
Versors are even: `cga::Motor` (translators, rotors) and `cga::Similarity` (plus dilators);
`v * x` is the sandwich on every object.

The names `Point`, `Plane`, `Line` and `Motor` also exist in PGA. The crate root keeps them
for PGA, so CGA types are always written `cga::Point` and so on, and every conversion is an
explicit `From`/`TryFrom` (an ideal PGA point has no conformal embedding).

The embedding stores `½‖x‖²`, so far from the origin it squares the magnitudes:
`cga::Local::new(reference)` embeds relative to a nearby point and maps results back. At
`‖x‖ ≈ 10⁶` that is the difference between a lost intersection and an error of one ulp.

## Similarity transforms scale first

`Sim3` acts as `p ↦ s R p + t`: scale, rotate, then translate. The scale is stored as
`s > 0` and enters the tangent space as `σ = ln s`, so it is additive and can never turn
negative under an update.

## Numbers near zero

Formulas like `sin θ / θ` or `(θ − sin θ) / θ³` are smooth but cannot be evaluated near
`θ = 0` as written. liebe evaluates all of them in one module, `liebe_core::series`, which
switches to a Taylor series below a threshold chosen from the measured cancellation error.
Call sites never branch on `θ`; they read as the formula. The thresholds and the reasoning
behind them are in [`decisions.md`](decisions.md), section 数值阈值.

## Where to go next

- [`decisions.md`](decisions.md): storage layouts, thresholds, the corrections proven in
  Lean, code style and commit format.
- [`design.md`](design.md): the full technical design, layer by layer.
- [`crates/liebe/examples`](../crates/liebe/examples): runnable tours of each area.
