import LiebeProofs.Ik.SevenSrs
import LiebeProofs.Jacobian

/-! # Rational cases shared with `crates/liebe/tests/ik_rational.rs`

The Lean kernel evaluates the geometry, the unshifted quartics and the
pairwise body brackets. Rust checks the turns in both precisions and the
accumulated drift in `liebe-solve/src/ik/closed/geometry.rs`. -/

namespace Liebe.Ik.Samples

open Liebe.Lie Liebe.Rot Liebe.Ik.SevenSrs

private def x : V3 Rat := ⟨1, 0, 0⟩
private def y : V3 Rat := ⟨0, 1, 0⟩
private def z : V3 Rat := ⟨0, 0, 1⟩

-- SP5. Rotating the last axis and radius about y by (3/5,−4/5) gives z and x.
private def axis : V3 Rat := ⟨4/5, 0, 3/5⟩
private def radius : V3 Rat := ⟨3/5, 0, -4/5⟩
private def centre (c : Rat) := radius.smul (2 + 2 * c)

private def sp5Polynomial (c : Rat) : Quartic Rat :=
  let l := (Circle.new (x.smul 2) z x).rows y
  let r := (Circle.new (centre c) axis radius).rows y
  ((l.solve r (1 / r.det)).quadratic (1/2)).quartic

-- SP6. Two unit circles in a Pythagorean frame, with target (2c,0).
private def k : V3 Rat := ⟨3/5, 4/5, 0⟩
private def first : Projection Rat := ⟨z, k, z⟩
private def second : Projection Rat := ⟨k.cross z, k, z⟩

private def sp6Polynomial (c : Rat) : Quartic Rat :=
  let l : Rows Rat := ⟨first.left (2*c), second.left 0⟩
  let r : Rows Rat := ⟨first.row.scale (-1), second.row.scale (-1)⟩
  ((l.solve r (1 / r.det)).quadratic (1/2)).quartic

private def coefficients (p : Quartic Rat) : List Rat := [p.c₀, p.c₁, p.c₂, p.c₃, p.c₄]

/-- At tangency both eliminations have a zero of multiplicity two at `t = 0`. -/
theorem contact :
    coefficients (sp5Polynomial 1) = [0, 0, 6, 0, 3] ∧
    coefficients (sp6Polynomial 1) = [0, 0, 8, 0, 8] := by
  decide +kernel

/-- Just inside contact, scale SP6 to obtain `(4096t²−1)(t²+1)`. -/
theorem separated :
    (coefficients (sp6Polynomial (4095/4097))).map (· * ((4097 : Rat) ^ 2 / (8 * 4095))) =
      [-1, 0, 4095, 0, 4096] := by
  decide +kernel

private def sample (t c s : Rat) : Prop :=
  let θ := rationalTurn t
  let left := (x.smul 2).add (rotate z x θ)
  let last := (centre c).add (rotate axis radius ⟨-c, s⟩)
  let right := rotate y last ⟨3/5, -4/5⟩
  let sum := (rotate k z θ).add (rotate k z ⟨c, -s⟩)
  (θ.c, θ.s) = (c, s) ∧
    (left.x, left.y, left.z) = (right.x, right.y, right.z) ∧
    (dot z sum, dot (k.cross z) sum) = (2*c, 0) ∧
    (sp5Polynomial c).eval t = 0 ∧ (sp6Polynomial c).eval t = 0

/-- Check the original SP5 and SP6 constraints as well as both quartics. -/
theorem generating_turns :
    sample 0 1 0 ∧ sample (1/64) (4095/4097) (128/4097) ∧
    sample (-1/64) (4095/4097) (-128/4097) := by
  unfold sample
  decide +kernel

/-- The elbow has radii 28 and 17, height 60, and reachable lengths [61,75].
Since 60 > |28 − 17|, the hinge transports the upper-arm direction from z.
The shoulder and wrist are at identity, both with negative projection `d`. -/
theorem skew_hinge :
    let upper := x.smul 28
    let lower : V3 Rat := ⟨17, 0, 60⟩
    let bend := rationalTurn (5/3)
    let reach := upper.add (rotate z lower bend)
    let u := reach.smul (1/65)
    let reference := transport x z u (13/25)
    let ψ := swivel u (meridian u 1 (13/25)) reference
    let a : V3 Rat := ⟨3/5, 0, 4/5⟩
    let c : V3 Rat := ⟨0, 4/5, -3/5⟩
    (bend.c, bend.s) = (-8/17, 15/17) ∧
    (reach.x, reach.y, reach.z) = (20, 15, 60) ∧ dot reach reach = 65 ^ 2 ∧
    (75 - 65 : Rat) * (75 + 65) / ((65 - 61) * (65 + 61)) = (5/3 : Rat) ^ 2 ∧
    (ψ.c, ψ.s) = (0, -1) ∧
    dot a c = -12/25 ∧ sineSquared a z c c (-1) (25/37) = (12/25 : Rat) ^ 2 := by
  decide +kernel

open Liebe.Jacobian

/-- Three axes through the origin, transported to the home point (2,3,5).
Here `ad_is_bracket` identifies the three summands with matrix commutators. -/
theorem drift_at_home :
    let home : V3 Rat := ⟨2, 3, 5⟩
    let twist (ω : V3 Rat) : Tangent Rat := ⟨ω.cross home, ω, 0⟩
    let roll := twist x
    let pitch := twist (y.smul 2)
    let yaw := twist (z.smul 3)
    let velocity := (roll.add pitch).add yaw
    let drift := ((ad roll pitch).add (ad roll yaw)).add (ad pitch yaw)
    let components (v : Tangent Rat) := [v.v.x, v.v.y, v.v.z, v.ω.x, v.ω.y, v.ω.z]
    components velocity = [1, 1, -1, 1, 2, 3] ∧
    components drift = [-21, -26, 24, 6, -3, 2] := by
  decide +kernel

end Liebe.Ik.Samples
