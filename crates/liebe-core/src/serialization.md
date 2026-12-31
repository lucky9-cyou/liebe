
# Serde format

The `serde` feature implements [`serde::Serialize`] and [`serde::Deserialize`] for the
fixed-size types below. Text and binary formats use the same fixed-length tuples. The
scalar type determines the precision. Use a codec that round-trips that type exactly
(for example, `serde_json` with `float_roundtrip`) when every bit matters.

| Type | Representation |
| --- | --- |
| [`Vector`], [`Matrix`] | A tuple of components, or a tuple of row tuples. Dimensions come from the type. |
| [`Rot6D`], [`Rot9D`] | [`Rot6D::input`] stores two unnormalized columns in one six-vector. [`Rot9D::input`] gives the original matrix in row order. |
| [`So3`] | Hamilton quaternion `[w, x, y, z]`, preserving the hemisphere. |
| [`Se3`] | Eight coefficients in [`Motor::to_array`] order, including the sign of the rotor. |
| [`Sim3`], [`Se23`] | `(So3, translation, scale)` or `(So3, velocity, position)`. Each vector uses `[x, y, z]`. |
| [`Point`], [`Plane`], [`Bivector`], [`Line`], [`Motor`] | [PGA](pga) basis order, as returned by each type's `to_array()`. |
| `cga` objects with the `cga` feature | `Local` uses its origin vector. `Motor` and `Similarity` use all 16 versor coefficients. Other objects use `to_array()` order. |
| [`frames::In`] | `(frame_name, value)` using the wrapped value's own representation. |
| [`frames::Twist`], [`frames::Wrench`] | `(frame_name, value)` with six-vectors in `[v; ω]` or `[force; torque]` order. |
| [`frames::Transform`] | `(destination_name, source_name, group)`. |

Keep [frame names](frames::Frame::NAME) stable and unique in the application. The receiving
type determines the quantity, so a twist and a wrench in the same frame share a layout.

## Errors

The geometry types above reject non-finite coefficients and enforce the constraints
below on both encoding and decoding. Decoding also checks tuple lengths and frame names.

`In<F, X>` and `Transform<Dst, Src, G>` delegate value validation to the Serde
implementation of `X` or `G`. For example, `In<F, Vec3<f64>>` rejects non-finite
coordinates. For `In<F, f64>`, the codec determines how to handle NaN and infinity.

Rotations require `|q·q − 1| ≤ STUDY_TOL`. Rigid poses must pass [`Se3::try_from_motor`]
and similarities require positive scale. No projection or sign change occurs during decoding.
A raw PGA [`Motor`] accepts any finite, nonzero coefficient tuple, even if it fails the
Study condition. Use [`Se3`] to require a rigid pose. PGA points, planes and lines must be nonzero.
Both kinds of line must pass the [Plücker check](Line::try_from_plucker) at `√ε` tolerance.

Conformal points must be null with nonzero weight. Spheres have nonzero weight and planes
have zero weight. Circles and point pairs require a nonzero simple blade. A conformal motor
must be rigid and a similarity must have a positive finite scale and a finite translation.
The general `cga::Versor` accepts any finite even element.

The unit checks use an absolute [`Scalar::STUDY_TOL`] bound, including each coefficient
of `V Ṽ − 1` for a conformal similarity. Rounding during composition, large translations
or extreme dilations can take finite coefficients outside this bound. Encoding then
returns an error. To preserve those coefficients explicitly, store [`Se3::motor`] or the
conformal `versor()` as a raw value. To store a scale directly, use [`Sim3`].

## Example

```
use liebe_core::frames::{Transform, frames};
use liebe_core::{So3, Vec3};

frames!(World, Camera);
type Attitude = Transform<World, Camera, So3<f64>>;
let encoded = r#"["World","Camera",[0.0,0.0,0.0,-1.0]]"#;
let attitude: Attitude = serde_json::from_str(encoded)?;
assert_eq!(*attitude.get() * Vec3::unit(0), -Vec3::unit(0));
assert_eq!(serde_json::to_string(&attitude)?, encoded);
assert!(serde_json::from_str::<Attitude>(r#"["Camera","World",[1,0,0,0]]"#).is_err());
# Ok::<(), serde_json::Error>(())
```
