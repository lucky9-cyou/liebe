import LiebeProofs.Pga
import LiebeProofs.Diff.So3Jacobian
import LiebeProofs.Diff.Rot

/-! # PGA motor, quaternion and tangent conventions

The inverse norm and the factor ½ are supplied as ring witnesses. The
half-turn formula uses the endpoint values sin(θ/2) = 1 and cos(θ/2) = 0.
Only the oracle evaluates a rational approximation of π. -/

namespace Liebe.Pga

open Lie

variable {α : Type} [Lean.Grind.CommRing α]

namespace MV

/-- M⁻¹ = r M̃ (1 − r⟨M M̃⟩₄), with r the inverse squared rotor norm. -/
def motorInverse (M : MV α) (r : α) : MV α :=
  smul r (reverse M * (scalar 1 - smul (r * (M * reverse M).e0123) e0123'))

/-- The ideal correction gives both inverse identities for any invertible motor. -/
theorem motor_inverse (s x y z c u v w r : α)
    (hr : r * (s * s + x * x + y * y + z * z) = 1) :
    let M := motor s x y z c u v w
    M * motorInverse M r = scalar 1 ∧ motorInverse M r * M = scalar 1 := by
  simp only [motorInverse]
  constructor <;> mv_ring

/-- B = −½(v·e0i + ω·e_jk) in direction-then-moment order, with h = ½. -/
def twistBivector (v ω : V3 α) (h : α) : MV α :=
  line (-h * ω.x) (-h * ω.y) (-h * ω.z) (-h * v.x) (-h * v.y) (-h * v.z)

/-- The infinitesimal sandwich acts on homogeneous points by the SE(3)
generator [[K,v],[0,0]], fixing both the sign and the factor of two. -/
theorem twist_action (v ω p : V3 α) (w h : α) (hh : 2 * h = 1) :
    let B := twistBivector v ω h
    let P := point p.x p.y p.z w
    let u := (ω.cross p).add (v.smul w)
    B * P + P * reverse B = point u.x u.y u.z 0 := by
  simp only [twistBivector, V3.cross, V3.add, V3.smul]
  mv_ring

/-- The commutator of the two bivectors represents the rigid-motion bracket. -/
theorem twist_bracket (v ω u ν : V3 α) (h : α) (hh : 2 * h = 1) :
    let X := twistBivector v ω h
    let Y := twistBivector u ν h
    X * Y - Y * X = twistBivector ((ω.cross u).add (v.cross ν)) (ω.cross ν) h := by
  simp only [twistBivector, V3.cross, V3.add]
  mv_ring

end MV

/-- A Hamilton quaternion (w,u), scalar first. -/
structure Quaternion (α : Type) where
  /-- Scalar part. -/
  w : α
  /-- Vector part. -/
  u : V3 α

namespace Quaternion

/-- Squared quaternion norm. -/
def normSq (q : Quaternion α) : α := q.w * q.w + Rot.dot q.u q.u

/-- The PGA rotor has the opposite vector signs. -/
def toRotor (q : Quaternion α) : MV α := MV.rotor q.w q.u.x q.u.y q.u.z

/-- Read the quaternion back from a geometric product of rotors. -/
def product (q p : Quaternion α) : Quaternion α :=
  let m := q.toRotor * p.toRotor
  ⟨m.s, ⟨-m.e23, -m.e31, -m.e12⟩⟩

/-- The readout gives Hamilton multiplication, including the sign of q.u × p.u. -/
theorem hamilton (q p : Quaternion α) :
    q.product p = ⟨q.w * p.w - Rot.dot q.u p.u,
      ((p.u.smul q.w).add (q.u.smul p.w)).add (q.u.cross p.u)⟩ := by
  simp only [product, toRotor, MV.rotor, MV.motor, MV.zero_def, MV.zero, MV.mul_def,
    MV.gp, Quaternion.mk.injEq, Rot.dot]
  constructor <;> lin_ring

/-- The product is normalized by the product of the input norms. -/
theorem product_norm (q p : Quaternion α) :
    (q.product p).normSq = q.normSq * p.normSq := by
  rw [hamilton]
  simp only [normSq, Rot.dot]
  lin_ring

/-- Apply the rotor sandwich to the three ideal basis points and divide by ‖q‖². -/
def rotationMatrix (q : Quaternion α) (r : α) : M3 α :=
  let col (x y z : α) := MV.sandwich q.toRotor (MV.point x y z 0)
  let a := col 1 0 0
  let b := col 0 1 0
  let c := col 0 0 1
  M3.smul r ⟨a.e032, b.e032, c.e032, a.e013, b.e013, c.e013, a.e021, b.e021, c.e021⟩

/-- R(q)p = p + 2(w u × p + u × (u × p))/‖q‖². -/
theorem rotation_action (q : Quaternion α) (r : α) (hr : r * q.normSq = 1) (p : V3 α) :
    let t := q.u.cross p
    (q.rotationMatrix r).app p = p.add (((t.smul q.w).add (q.u.cross t)).smul (2 * r)) := by
  simp only [rotationMatrix, toRotor, MV.rotor_point, normSq, Rot.dot] at *
  simp only [MV.point]
  lin_ring

/-- The columns give a positively oriented orthonormal frame. -/
theorem rotation_proper (q : Quaternion α) (r : α) (hr : r * q.normSq = 1) :
    let R := q.rotationMatrix r
    R.transpose.mul R = M3.one ∧ R.cof = R := by
  simp only [rotationMatrix, toRotor, MV.rotor_point, normSq, Rot.dot] at *
  simp only [MV.point]
  constructor <;> lin_ring

/-- Composition follows Hamilton multiplication in the same order, with
r and s equal to the reciprocal squared input norms for normalized action. -/
theorem rotation_product (q p : Quaternion α) (r s : α) :
    (q.product p).rotationMatrix (r * s) = (q.rotationMatrix r).mul (p.rotationMatrix s) := by
  rw [hamilton]
  simp only [rotationMatrix, toRotor, MV.rotor_point, Rot.dot]
  simp only [MV.point]
  lin_ring

end Quaternion

/-- Choose the representative whose first nonzero component is positive. -/
def canonicalAxis (a : V3 Rat) : V3 Rat :=
  let first := if a.x ≠ 0 then a.x else if a.y ≠ 0 then a.y else a.z
  if first < 0 then a.neg else a

/-- At a half turn the rule gives a unit axis on the input line with the required sign. -/
theorem canonical_axis (a : V3 Rat) (ha : So3Jacobian.sq a = 1) :
    let u := canonicalAxis a
    (u = a ∨ u = a.neg) ∧ So3Jacobian.sq u = 1 ∧
    (0 < u.x ∨ (u.x = 0 ∧ (0 < u.y ∨ (u.y = 0 ∧ 0 < u.z)))) := by
  simp only [canonicalAxis, So3Jacobian.sq, V3.neg] at *
  split <;> split <;> try split
  all_goals grind

/-- Half-turn twist (v,ω) with θ = π, h = ½ and canonical unit axis a. -/
def halfTurnLog (a t : V3 α) (θ h : α) : V3 α × V3 α :=
  ((a.smul (Rot.dot a t)).sub ((a.cross t).smul (θ * h)), a.smul θ)

/-- Substituting the half-turn values into Rodrigues and the left Jacobian
gives the rotor matrix and recovers the translation, including its axial part. -/
theorem half_turn (a t : V3 α) (θ i h : α) (ha : So3Jacobian.sq a = 1)
    (hi : θ * i = 1) (hh : 2 * h = 1) :
    let (v, ω) := halfTurnLog a t θ h
    let K := M3.skew ω
    let K₂ := K.mul K
    let J := M3.one.add ((K.smul (2 * i * i)).add (K₂.smul (i * i)))
    So3Jacobian.sq ω = θ * θ ∧
    (Quaternion.mk 0 a).rotationMatrix 1 = M3.one.add (K₂.smul (2 * i * i)) ∧
    J.app v = t := by
  have hs : So3Jacobian.sq (a.smul θ) = θ * θ := by
    simp only [So3Jacobian.sq, V3.smul] at *
    grind
  refine ⟨hs, ?_, ?_⟩
  · simp only [Quaternion.rotationMatrix, Quaternion.toRotor, MV.rotor_point,
      So3Jacobian.sq] at *
    simp only [MV.point]
    lin_ring
  · let K := M3.skew (a.smul θ)
    let Ji := M3.one.add ((K.smul (-h)).add ((K.mul K).smul (i * i)))
    have hv : (halfTurnLog a t θ h).1 = Ji.app t := by
      simp only [Ji, K, halfTurnLog, So3Jacobian.sq, Rot.dot] at *
      lin_ring
    have hinv := So3Jacobian.left_jacobian_inverse (a.smul θ) θ 1 0
      (2 * i * i) (i * i) h (i * i) i 1 hs.symm (by grind) hh hi
      (by grind) (by grind) (by grind) (by grind)
    simp only [halfTurnLog] at hv
    rw [hv, ← M3.app_mul]
    unfold Ji K
    rw [hinv, M3.one_app]

end Liebe.Pga
