import LiebeProofs.Diff.Rot

/-! # Sphere logarithm and direction tasks

Work in the oriented tangent frame at the fixed direction z. Write the moving
unit direction as a = s e + c z, where e = (cos φ, sin φ, 0), s = sin θ and
c = cos θ. The angular part of `axis_with` is the sphere log rotated by −π/2.
The differential below uses the meridian and azimuth velocities. The analytic
angle derivatives are hypotheses, as in the spline proofs. -/

namespace Liebe.Direction

open Lie
open Rot (dot)

variable {α : Type} [Lean.Grind.CommRing α]

def north : V3 α := ⟨0, 0, 1⟩

def bearing (e : V3 α) (s c : α) : V3 α := (e.smul s).add (north.smul c)

def sphereLog (e : V3 α) (θ : α) : V3 α := e.smul θ

def angular (e : V3 α) (θ : α) : V3 α := (sphereLog e θ).cross north

/-- Projecting either chord gives `s e`. At x = ±y the shorter chord is exactly zero. -/
theorem chord_projection (e : V3 α) (s c sign : α) (he : e.z = 0) :
    Rot.residual north ((bearing e s c).sub (north.smul sign)) = e.smul s := by
  simp only [bearing, Rot.residual, north, dot]
  lin_ring

/-- For k = θ/s, the S² logarithm from a chord and the projected cross-product
residual agree up to a quarter turn. No such k exists at θ = π. -/
theorem angular_scale (e : V3 α) (s c sign k θ : α) (he : e.z = 0) (hk : k * s = θ) :
    let a := bearing e s c
    (Rot.residual north (a.sub (north.smul sign))).smul k = sphereLog e θ ∧
      (a.cross north).smul k = angular e θ := by
  intro a
  unfold a
  rw [chord_projection e s c sign he]
  simp only [angular, sphereLog, bearing, north]
  constructor <;> lin_ring

/-- `d(θt) = t (m·da) − k e (t·da)`, with t = e × z and m = ∂a/∂θ. -/
def differential (e : V3 α) (s c k : α) (da : V3 α) : V3 α :=
  let t := e.cross north
  let m := bearing e c (-s)
  (t.smul (dot m da)).sub (e.smul (k * dot t da))

/-- A change `da = m dθ − s t dφ` maps to `t dθ + θ e dφ`. -/
theorem polar_derivative (e : V3 α) (s c k θ dθ dφ : α)
    (he : e.z = 0) (hu : dot e e = 1) (hc : s * s + c * c = 1) (hk : k * s = θ) :
    let t := e.cross north
    let m := bearing e c (-s)
    differential e s c k ((m.smul dθ).sub (t.smul (s * dφ))) =
      (t.smul dθ).add (e.smul (θ * dφ)) := by
  intro t m
  have h₁ : dot m m = 1 := by
    have h : dot m m = c * c * dot e e + s * s := by
      simp only [m, bearing, north, dot, V3.add, V3.smul]; grind
    rw [h, hu]; grind
  have h₂ : dot t t = 1 := by
    rw [show dot t t = dot e e by simp only [t, north, dot, V3.cross]; grind, hu]
  have h₃ : dot m t = 0 ∧ dot t m = 0 := by
    simp only [m, t, bearing, north, dot, V3.add, V3.smul, V3.cross]; constructor <;> grind
  have expand (u : V3 α) :
      dot u ((m.smul dθ).sub (t.smul (s * dφ))) = dot u m * dθ - dot u t * (s * dφ) := by
    simp only [dot, V3.smul, V3.sub]; grind
  change (t.smul _).sub (e.smul _) = _
  erw [expand m, expand t, h₁, h₂, h₃.1, h₃.2]
  lin_ring

/-- The implementation differentiates the cross product instead of the polar angles. -/
theorem cross_derivative (e da : V3 α) (s c k : α) (he : e.z = 0) :
    let t := e.cross north
    let dcross := da.cross north
    differential e s c k da =
      (t.smul (c * dot t dcross - s * da.z)).add (e.smul (k * dot e dcross)) := by
  simp only [differential, bearing, north, dot]
  lin_ring

/-- A radial change has no angular effect, so normalizing a look-at ray contributes
only its inverse distance to the translation columns. -/
theorem radial_kernel (e da : V3 α) (s c k r : α) (he : e.z = 0) (hu : dot e e = 1) :
    differential e s c k (da.add ((bearing e s c).smul r)) = differential e s c k da := by
  simp only [differential, bearing, north, dot] at hu ⊢
  lin_ring

/-- At the antipode the log is multivalued. The task selects its first component
and the sign of the meridian slope. There is no global derivative here. -/
theorem antipode_policy (π : α) (da : V3 α) :
    let e : V3 α := ⟨0, 1, 0⟩
    angular e π = ⟨π, 0, 0⟩ ∧ differential e 0 (-1) (-1) da = (da.cross north).neg := by
  simp only [angular, sphereLog, differential, bearing, north, dot]
  constructor <;> lin_ring

end Liebe.Direction
