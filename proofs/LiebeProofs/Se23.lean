import LiebeProofs.Jacobian

/-! # Extended poses on `SE₂(3)`

The generator has two columns, `[[[ω]×, v, p], [0, 0, 0], [0, 0, 0]]`. Each
column together with the common angular block is an `se(3)` generator.
`adjoint_conjugates` checks both columns of the adjoint. `project_jlApply`
proves that summing the full nine-dimensional series, as the oracle does,
agrees with reusing the `SE(3)` Jacobian on each column for any truncation.
The same projections reduce the inverse to two rigid-motion block inverses. -/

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

/-- Together the two projections determine all nine coordinates. -/
theorem project_ext {ξ η : Tangent α} (hv : project false ξ = project false η)
    (hp : project true ξ = project true η) : ξ = η :=
  Tangent.ext (congrArg Jacobian.Tangent.v hv) (congrArg Jacobian.Tangent.v hp)
    (congrArg Jacobian.Tangent.ω hv)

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

/-- Componentwise addition on `[v; p; ω]`. -/
def Tangent.add (a b : Tangent α) : Tangent α := ⟨a.v.add b.v, a.p.add b.p, a.ω.add b.ω⟩

/-- Scalar multiplication on all three blocks. -/
def Tangent.smul (k : α) (a : Tangent α) : Tangent α := ⟨a.v.smul k, a.p.smul k, a.ω.smul k⟩

/-- Add `ad_ξⁿ η / (n + 1)!` to the sum and advance the power. -/
def jlStep (ξ : Tangent Rat) (s : Tangent Rat × Tangent Rat) (n : Nat) :
    Tangent Rat × Tangent Rat :=
  (s.1.add (Tangent.smul (1 / (Series.factorial (n + 1) : Rat)) s.2), ad ξ s.2)

/-- Initial sum for the nine-dimensional series. -/
def zero : Tangent Rat := ⟨V3.zero, V3.zero, V3.zero⟩

/-- `J_l(ξ) η = Σ_{n<N} ad_ξⁿ η/(n + 1)!`. -/
def jlApply (N : Nat) (ξ η : Tangent Rat) : Tangent Rat :=
  ((List.range N).foldl (jlStep ξ) (zero, η)).1

/-- The carried power after `n` steps is `ad_ξⁿ η`. -/
theorem jlStep_power (ξ η : Tangent Rat) (n : Nat) :
    ((List.range n).foldl (jlStep ξ) (zero, η)).2 = adPow ξ n η := by
  induction n with
  | zero => rfl
  | succ n ih => rw [List.range_succ, List.foldl_append]; simp [jlStep, ih, adPow]

/-- The first component gains exactly the term `ad_ξⁿ η/(n + 1)!`. -/
theorem jlApply_succ (ξ η : Tangent Rat) (n : Nat) :
    jlApply (n + 1) ξ η = (jlApply n ξ η).add
      (Tangent.smul (1 / (Series.factorial (n + 1) : Rat)) (adPow ξ n η)) := by
  simp [jlApply, List.range_succ, jlStep, jlStep_power]

/-- The nine-dimensional running sum equals `Σ_{n<N} ad_ξⁿ η/(n + 1)!`. -/
theorem jlApply_sum (ξ η : Tangent Rat) (N : Nat) :
    jlApply N ξ η = (List.range N).foldl (fun sum n =>
      sum.add (Tangent.smul (1 / (Series.factorial (n + 1) : Rat)) (adPow ξ n η))) zero := by
  induction N with
  | zero => rfl
  | succ n ih => rw [jlApply_succ, ih, List.range_succ, List.foldl_append]; rfl

/-- Each projected sum equals the corresponding unit-scale `SE(3)` sum, including at `N = 0`. -/
theorem project_jlApply (position : Bool) (ξ η : Tangent Rat) (N : Nat) :
    project position (jlApply N ξ η) =
      Jacobian.jlApply N (project position ξ) (project position η) := by
  induction N with
  | zero => cases position <;> rfl
  | succ n ih =>
    rw [jlApply_succ, Jacobian.jlApply_succ, ← ih, ← project_power]
    cases position <;>
      simp [project, Tangent.add, Tangent.smul, Jacobian.Tangent.add, Jacobian.Tangent.smul,
        Rat.add_zero]

/-- `J_l(ξ) ξ = ξ` for every truncation containing the constant term. -/
theorem jlApply_self (ξ : Tangent Rat) (n : Nat) : jlApply (n + 1) ξ ξ = ξ := by
  apply project_ext <;> rw [project_jlApply, Jacobian.jlApply_self]

/-! ## Block structure and inverse -/

/-- `[[J, 0, Qv], [0, J, Qp], [0, 0, J]]` acting on `[v; p; ω]`. -/
def blocks (J Qv Qp : M3 α) (η : Tangent α) : Tangent α :=
  ⟨(J.app η.v).add (Qv.app η.ω), (J.app η.p).add (Qp.app η.ω), J.app η.ω⟩

/-- Each vector column sees the rigid-motion Jacobian with its own coupling. -/
theorem project_blocks (position : Bool) (J Qv Qp : M3 α) (η : Tangent α) :
    project position (blocks J Qv Qp η) =
      Jacobian.blocks J (if position then Qp else Qv) V3.zero J (project position η) := by
  cases position <;> simp [project, blocks, Jacobian.blocks] <;> lin_ring

/-- All three diagonal blocks are the same `W_N(0, ω)` for every nonempty sum. -/
theorem jlApply_blocks (ξ : Tangent Rat) (n : Nat) :
    ∃ Qv Qp, ∀ η, jlApply (n + 1) ξ η =
      blocks (Jacobian.diagonal ξ.ω 0 (n + 1)) Qv Qp η := by
  obtain ⟨Qv, hv⟩ := Jacobian.se3_jlApply_blocks ξ.v ξ.ω n
  obtain ⟨Qp, hp⟩ := Jacobian.se3_jlApply_blocks ξ.p ξ.ω n
  refine ⟨Qv, Qp, fun η => ?_⟩
  apply project_ext <;> rw [project_jlApply, project_blocks]
  · exact hv η.v η.ω
  · exact hp η.p η.ω

/-- `J_l J_l⁻¹ = I` with both couplings replaced by `−J⁻¹ Q J⁻¹` in the inverse. -/
theorem blocks_mul_inv (J Qv Qp Ji : M3 α) (hJ : J.mul Ji = M3.one) (η : Tangent α) :
    blocks J Qv Qp (blocks Ji (Jacobian.inverseCoupling Ji Qv Ji)
      (Jacobian.inverseCoupling Ji Qp Ji) η) = η := by
  apply project_ext <;> simp [project_blocks, Jacobian.se3_blocks_mul_inv J _ Ji hJ]

/-- `J_l⁻¹ J_l = I` with both couplings replaced by `−J⁻¹ Q J⁻¹` in the inverse. -/
theorem blocks_inv_mul (J Qv Qp Ji : M3 α) (hJ : Ji.mul J = M3.one) (η : Tangent α) :
    blocks Ji (Jacobian.inverseCoupling Ji Qv Ji)
      (Jacobian.inverseCoupling Ji Qp Ji) (blocks J Qv Qp η) = η := by
  apply project_ext <;> simp [project_blocks, Jacobian.se3_blocks_inv_mul J _ Ji hJ]

end Liebe.Se23
