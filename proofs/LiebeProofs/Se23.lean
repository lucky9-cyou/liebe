import LiebeProofs.Jacobian

/-! # Extended poses on `SE₂(3)`

The generator has two columns, `[[[ω]×, v, p], [0, 0, 0], [0, 0, 0]]`. Each
column together with the common angular block is an `se(3)` generator.
`adjoint_conjugates` checks both columns of the adjoint. `project_power`
justifies reusing the `SE(3)` Jacobian series on each column for any truncation.
The oracle sums the full nine-dimensional bracket powers independently. -/

namespace Liebe.Se23

open Lie

variable {α : Type} [Lean.Grind.CommRing α]

/-- The order is velocity, position, rotation. -/
@[ext] structure Tangent (α : Type) where
  v : V3 α
  p : V3 α
  ω : V3 α

/-- `Ad_(R,v,p) ξ`. -/
def adjoint (R : M3 α) (v p : V3 α) (ξ : Tangent α) : Tangent α :=
  let w := R.app ξ.ω
  ⟨(R.app ξ.v).add ((M3.skew v).app w), (R.app ξ.p).add ((M3.skew p).app w), w⟩

/-- Both vector columns of `(Ad_g ξ)^ = g ξ^ g⁻¹`. -/
theorem adjoint_conjugates (R : M3 α) (v p : V3 α) (ξ : Tangent α) (hc : R.cof = R) :
    let η := adjoint R v p ξ
    conj R v 1 1 ⟨M3.skew ξ.ω, ξ.v⟩ = ⟨M3.skew η.ω, η.v⟩ ∧
    conj R p 1 1 ⟨M3.skew ξ.ω, ξ.p⟩ = ⟨M3.skew η.ω, η.p⟩ :=
  ⟨se3_adjoint R v ξ.v ξ.ω hc, se3_adjoint R p ξ.p ξ.ω hc⟩

/-- `ad_ξ` on `[v; p; ω]`. -/
def ad (ξ η : Tangent α) : Tangent α :=
  ⟨(ξ.ω.cross η.v).add (ξ.v.cross η.ω),
   (ξ.ω.cross η.p).add (ξ.p.cross η.ω), ξ.ω.cross η.ω⟩

/-- Project one vector column and the common rotation into the unit-scale subalgebra. -/
def project (position : Bool) (ξ : Tangent α) : Jacobian.Tangent α :=
  ⟨if position then ξ.p else ξ.v, ξ.ω, 0⟩

/-- The projection commutes with the bracket. -/
theorem project_ad (position : Bool) (ξ η : Tangent α) :
    project position (ad ξ η) = Jacobian.ad (project position ξ) (project position η) := by
  cases position <;> simp [project, ad, Jacobian.ad] <;> lin_ring

/-- The bracket of the `5 × 5` generators, checked one column at a time. -/
theorem ad_is_bracket (position : Bool) (ξ η : Tangent α) :
    (project position (ad ξ η)).gen =
      Jacobian.bracket (project position ξ).gen (project position η).gen := by
  rw [project_ad, Jacobian.ad_is_bracket]

/-- `ad_ξⁿ η`. -/
def adPow (ξ : Tangent α) : Nat → Tangent α → Tangent α
  | 0, η => η
  | n + 1, η => ad ξ (adPow ξ n η)

/-- Every term of the projected Jacobian series is an `SE(3)` term. -/
theorem project_power (position : Bool) (ξ η : Tangent α) (n : Nat) :
    project position (adPow ξ n η) =
      Jacobian.adPow (project position ξ) n (project position η) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [adPow, project_ad, ih, Jacobian.adPow]

/-- Add `ad_ξⁿ η / (n + 1)!` to the sum and advance the power. -/
def jlStep (ξ : Tangent Rat) (s : Tangent Rat × Tangent Rat) (n : Nat) :
    Tangent Rat × Tangent Rat :=
  let k := 1 / (Series.factorial (n + 1) : Rat)
  (⟨s.1.v.add (s.2.v.smul k), s.1.p.add (s.2.p.smul k), s.1.ω.add (s.2.ω.smul k)⟩, ad ξ s.2)

def zero : Tangent Rat := ⟨V3.zero, V3.zero, V3.zero⟩

/-- `J_l(ξ) η = Σ_{n<N} ad_ξⁿ η/(n + 1)!`. -/
def jlApply (N : Nat) (ξ η : Tangent Rat) : Tangent Rat :=
  ((List.range N).foldl (jlStep ξ) (zero, η)).1

theorem jlStep_power (ξ η : Tangent Rat) (n : Nat) :
    ((List.range n).foldl (jlStep ξ) (zero, η)).2 = adPow ξ n η := by
  induction n with
  | zero => rfl
  | succ n ih => rw [List.range_succ, List.foldl_append]; simp [jlStep, ih, adPow]

end Liebe.Se23
