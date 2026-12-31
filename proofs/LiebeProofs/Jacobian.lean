import LiebeProofs.Exp
import LiebeProofs.Diff.So3Jacobian

/-! # Jacobians of the exponential map (§3.4)

The left Jacobian is `J_l(ζ) = Σₙ ad_ζⁿ/(n + 1)!`, and `J_r(ζ) = J_l(−ζ)`. Its ingredient is
the small adjoint `ad`, defined here on the `sim3` tangent `ζ = [v; ω; σ]` (`docs/decisions.md`
order). `ad_is_bracket` proves it is the commutator of the generators `[[[ω]× + σI, v], [0, 0]]`
(`Lie.Gen`), so it is the Lie bracket of `sim(3)`. Its restrictions are those of `se(3)`
(`σ = 0`) and `so(3)` (`v = 0`, `σ = 0`): the `σ` row of `ad` vanishes and the `ω` rows only
read `ω`, so the corresponding blocks of `ad_ζⁿ` are the smaller groups' powers.

`jlApply_sum` checks the full finite sum used by the rational oracle. Every nonempty
truncation fixes `ζ` (`jlApply_self`) since `ad_ζⁿ ζ = 0` for `n ≥ 1`. Its diagonal
blocks come from `Exp.wCoeffs` (`jlApply_blocks`). Given inverses of those blocks,
`blocks_mul_inv` and `blocks_inv_mul` verify the inverse used by the Rust implementation. -/

namespace Liebe.Jacobian

open Lie

variable {α : Type} [Lean.Grind.CommRing α]

/-- A `sim(3)` tangent `[v; ω; σ]`. -/
@[ext] structure Tangent (α : Type) where
  v : V3 α
  ω : V3 α
  σ : α

namespace Tangent

def zero : Tangent α := ⟨V3.zero, V3.zero, 0⟩
def add (a b : Tangent α) : Tangent α := ⟨a.v.add b.v, a.ω.add b.ω, a.σ + b.σ⟩
def smul (k : α) (a : Tangent α) : Tangent α := ⟨a.v.smul k, a.ω.smul k, k * a.σ⟩
def neg (a : Tangent α) : Tangent α := ⟨a.v.neg, a.ω.neg, -a.σ⟩

/-- The generator `[[[ω]× + σI, v], [0, 0]]` of the 4 × 4 homogeneous matrix. -/
def gen (a : Tangent α) : Gen α := ⟨M3.add (M3.skew a.ω) (M3.smul a.σ M3.one), a.v⟩

end Tangent

/-- The commutator `XY − YX` of two generators `[[A, b], [0, 0]]`. -/
def bracket (X Y : Gen α) : Gen α :=
  ⟨M3.add (X.A.mul Y.A) (M3.smul (-1) (Y.A.mul X.A)), (X.A.app Y.b).sub (Y.A.app X.b)⟩

/-- The small adjoint `ad_ζ η` on `[v; ω; σ]`:
`v ↦ ω × v' + σ v' + v × ω' − σ' v`, `ω ↦ ω × ω'`, `σ ↦ 0`, i.e. the matrix
`[[[ω]× + σI, [v]×, −v], [0, [ω]×, 0], [0, 0, 0]]` (`Sim3::ad`). -/
def ad (ζ η : Tangent α) : Tangent α :=
  ⟨((((ζ.ω.cross η.v).add (η.v.smul ζ.σ)).add (ζ.v.cross η.ω)).sub (ζ.v.smul η.σ)),
   ζ.ω.cross η.ω, 0⟩

/-- `ad` is the Lie bracket: `gen (ad_ζ η) = [gen ζ, gen η]`. -/
theorem ad_is_bracket (ζ η : Tangent α) :
    Tangent.gen (ad ζ η) = bracket (Tangent.gen ζ) (Tangent.gen η) := by
  obtain ⟨⟨vx, vy, vz⟩, ⟨wx, wy, wz⟩, s⟩ := ζ
  obtain ⟨⟨vx', vy', vz'⟩, ⟨wx', wy', wz'⟩, s'⟩ := η
  simp only [Tangent.gen, bracket, ad, Gen.mk.injEq]
  constructor <;> lin_ring

/-- `ad_ζ ζ = 0`. -/
theorem ad_self (ζ : Tangent α) : ad ζ ζ = Tangent.zero := by
  obtain ⟨⟨vx, vy, vz⟩, ⟨wx, wy, wz⟩, s⟩ := ζ
  simp only [ad, Tangent.zero, Tangent.mk.injEq]
  refine ⟨?_, ?_, trivial⟩ <;> lin_ring

/-- `ad_ζ` is linear, so it maps `0` to `0`. -/
theorem ad_zero (ζ : Tangent α) : ad ζ Tangent.zero = Tangent.zero := by
  obtain ⟨⟨vx, vy, vz⟩, ⟨wx, wy, wz⟩, s⟩ := ζ
  simp only [ad, Tangent.zero, Tangent.mk.injEq]
  refine ⟨?_, ?_, trivial⟩ <;> lin_ring

/-- `ad_ζⁿ η`. -/
def adPow (ζ : Tangent α) : Nat → Tangent α → Tangent α
  | 0, η => η
  | n + 1, η => ad ζ (adPow ζ n η)

/-- Every positive power of `ad_ζ` kills `ζ`. -/
theorem adPow_self (ζ : Tangent α) (n : Nat) : adPow ζ (n + 1) ζ = Tangent.zero := by
  induction n with
  | zero => exact ad_self ζ
  | succ n ih => simp only [adPow] at *; rw [ih, ad_zero]

/-- One step of the sum: add `pₙ/(n + 1)!` and advance `pₙ = ad_ζⁿ η` to `pₙ₊₁ = ad_ζ pₙ`. -/
def jlStep (ζ : Tangent Rat) (s : Tangent Rat × Tangent Rat) (n : Nat) :
    Tangent Rat × Tangent Rat :=
  (s.1.add (Tangent.smul (1 / (Series.factorial (n + 1) : Rat)) s.2), ad ζ s.2)

/-- `J_l(ζ) η = Σ_{n<N} ad_ζⁿ η/(n + 1)!`, at `Rat`, carrying the power `ad_ζⁿ η` along. -/
def jlApply (N : Nat) (ζ η : Tangent Rat) : Tangent Rat :=
  ((List.range N).foldl (jlStep ζ) (Tangent.zero, η)).1

/-- The carried power is `ad_ζⁿ η`: after `n` steps it equals `adPow ζ n η`. -/
theorem jlStep_power (ζ η : Tangent Rat) (n : Nat) :
    ((List.range n).foldl (jlStep ζ) (Tangent.zero, η)).2 = adPow ζ n η := by
  induction n with
  | zero => rfl
  | succ n ih => rw [List.range_succ, List.foldl_append]; simp [jlStep, ih, adPow]

/-- The first component gains exactly the term `ad_ζⁿ η/(n + 1)!`. -/
theorem jlApply_succ (ζ η : Tangent Rat) (n : Nat) :
    jlApply (n + 1) ζ η = (jlApply n ζ η).add
      (Tangent.smul (1 / (Series.factorial (n + 1) : Rat)) (adPow ζ n η)) := by
  simp [jlApply, List.range_succ, jlStep, jlStep_power]

/-- The oracle's running sum equals `Σ_{n<N} ad_ζⁿ η/(n + 1)!` with each power computed directly. -/
theorem jlApply_sum (ζ η : Tangent Rat) (N : Nat) :
    jlApply N ζ η = (List.range N).foldl (fun sum n =>
      sum.add (Tangent.smul (1 / (Series.factorial (n + 1) : Rat)) (adPow ζ n η))) Tangent.zero := by
  induction N with
  | zero => rfl
  | succ n ih => rw [jlApply_succ, ih, List.range_succ, List.foldl_append]; rfl

private theorem constant_weight : 1 / (Series.factorial (0 + 1) : Rat) = 1 := by
  decide +kernel

/-- The constant term of `J_l` is the identity. -/
theorem jlApply_one (ζ η : Tangent Rat) : jlApply 1 ζ η = η := by
  rw [jlApply_succ, constant_weight]
  change Tangent.zero.add (Tangent.smul 1 η) = η
  simp only [Tangent.zero, Tangent.add, Tangent.smul]
  lin_ring

/-- `J_l(ζ) ζ = ζ` for every truncation containing the constant term. -/
theorem jlApply_self (ζ : Tangent Rat) (n : Nat) : jlApply (n + 1) ζ ζ = ζ := by
  induction n with
  | zero => exact jlApply_one ζ ζ
  | succ n ih =>
    rw [jlApply_succ, ih, adPow_self]
    simp only [Tangent.zero, Tangent.add, Tangent.smul]
    lin_ring

/-! ## Block structure of the series -/

/-- `[[W, Q, c], [0, J, 0], [0, 0, 1]]` acting on `[v; ω; σ]`. -/
def blocks (W Q : M3 α) (c : V3 α) (J : M3 α) (η : Tangent α) : Tangent α :=
  ⟨((W.app η.v).add (Q.app η.ω)).add (c.smul η.σ), J.app η.ω, η.σ⟩

/-- `W_N(σ, ω) = Σ_{n<N} (σI + [ω]×)ⁿ/(n + 1)!` in the oracle's three-term basis. -/
def diagonal (ω : V3 Rat) (σ : Rat) (N : Nat) : M3 Rat :=
  let (a, b, c) := Exp.wCoeffs σ (So3Jacobian.sq ω) N
  (Exp.KPoly.mk a b c).toM3 ω

/-- The matrix power of the linear block of the generator, in the three-term basis. -/
def diagonalPower (ω : V3 α) (σ : α) (n : Nat) : M3 α :=
  (Exp.kpow (So3Jacobian.sq ω) σ n).toM3 ω

/-- Conversion to matrices preserves the step of the power recurrence. -/
theorem diagonalPower_succ (ω : V3 α) (σ : α) (n : Nat) :
    diagonalPower ω σ (n + 1) =
      (diagonalPower ω σ n).mul ((M3.skew ω).add (M3.smul σ M3.one)) := by
  have h : (Exp.KPoly.mk σ 1 0).toM3 ω = (M3.skew ω).add (M3.smul σ M3.one) := by
    simp only [Exp.KPoly.toM3]
    lin_ring
  unfold diagonalPower So3Jacobian.sq
  rw [Exp.kpow, Exp.kpoly_matrix, h]

/-- The new term of the integrated series is the corresponding weighted matrix power. -/
theorem diagonal_succ (ω : V3 Rat) (σ : Rat) (n : Nat) :
    diagonal ω σ (n + 1) = (diagonal ω σ n).add
      ((diagonalPower ω σ n).smul (1 / (Series.factorial (n + 1) : Rat))) := by
  simp only [diagonal, diagonalPower, Exp.wCoeffs, List.range_succ, List.foldl_append,
    List.foldl_cons, List.foldl_nil, Exp.KPoly.toM3]
  lin_ring

private theorem diagonal_one (ω : V3 Rat) (σ : Rat) : diagonal ω σ 1 = M3.one := by
  rw [diagonal_succ, constant_weight]
  change ((Exp.KPoly.mk 0 0 0).toM3 ω).add (((Exp.KPoly.mk 1 0 0).toM3 ω).smul 1) = M3.one
  simp only [Exp.KPoly.toM3]
  lin_ring

-- Multiplying on the right follows the order in `Exp.kpow` and drops the previous
-- scale column, since the scale row of `ad` is zero.
private theorem adPow_succ_right (ζ η : Tangent α) (n : Nat) :
    adPow ζ (n + 1) η = adPow ζ n (ad ζ η) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [adPow, ih]; rfl

private theorem adPow_blocks (ζ : Tangent α) (n : Nat) :
    ∃ (Q : M3 α) (c : V3 α), ∀ η : Tangent α, adPow ζ (n + 1) η =
      ⟨(((diagonalPower ζ.ω ζ.σ (n + 1)).app η.v).add (Q.app η.ω)).add (c.smul η.σ),
       (diagonalPower ζ.ω 0 (n + 1)).app η.ω, 0⟩ := by
  induction n with
  | zero =>
    refine ⟨M3.skew ζ.v, ζ.v.neg, fun η => ?_⟩
    simp only [adPow, ad, diagonalPower, Exp.kpow, Exp.KPoly.mul, Exp.KPoly.toM3]
    lin_ring
  | succ n ih =>
    obtain ⟨Q, c, h⟩ := ih
    let W := diagonalPower ζ.ω ζ.σ (n + 1)
    let V := M3.skew ζ.v
    let K := M3.skew ζ.ω
    refine ⟨(W.mul V).add (Q.mul K), (W.app ζ.v).neg, fun η => ?_⟩
    rw [adPow_succ_right, h, diagonalPower_succ _ _ (n + 1), diagonalPower_succ _ _ (n + 1)]
    simp only [ad, W, V, K]
    lin_ring

/-- Every nonempty sum has diagonal blocks `W_N(σ, ω)`, `W_N(0, ω)` and `1`. -/
theorem jlApply_blocks (ζ : Tangent Rat) (n : Nat) :
    ∃ Q c, ∀ η, jlApply (n + 1) ζ η =
      blocks (diagonal ζ.ω ζ.σ (n + 1)) Q c (diagonal ζ.ω 0 (n + 1)) η := by
  induction n with
  | zero =>
    refine ⟨M3.zero, V3.zero, fun η => ?_⟩
    rw [jlApply_one, diagonal_one, diagonal_one]
    simp only [blocks]
    lin_ring
  | succ n ih =>
    obtain ⟨Q, c, h⟩ := ih
    obtain ⟨P, d, hp⟩ := adPow_blocks ζ n
    let k := 1 / (Series.factorial (n + 1 + 1) : Rat)
    refine ⟨Q.add (P.smul k), c.add (d.smul k), fun η => ?_⟩
    rw [jlApply_succ, h, hp, diagonal_succ _ _ (n + 1), diagonal_succ _ _ (n + 1)]
    simp only [blocks, Tangent.add, Tangent.smul, k]
    lin_ring

/-- In the unit-scale subalgebra the two diagonal blocks coincide and the scale column drops out. -/
theorem se3_jlApply_blocks (v ω : V3 Rat) (n : Nat) :
    let J := diagonal ω 0 (n + 1)
    ∃ Q, ∀ u ν, jlApply (n + 1) ⟨v, ω, 0⟩ ⟨u, ν, 0⟩ = blocks J Q V3.zero J ⟨u, ν, 0⟩ := by
  obtain ⟨Q, c, h⟩ := jlApply_blocks ⟨v, ω, 0⟩ n
  refine ⟨Q, fun u ν => ?_⟩
  rw [h]
  simp only [blocks]
  lin_ring

/-! ## Block inverses

The inverse formulas in `Sim3` and `Se3` only need inverse witnesses for the diagonal
blocks. They hold for arbitrary couplings `Q` and `c`. -/

/-- The inverse coupling `−W⁻¹ Q J⁻¹`, with `W = J` for rigid motions. -/
def inverseCoupling (Wi Q Ji : M3 α) : M3 α :=
  ((Wi.mul Q).mul Ji).smul (-1)

private theorem inverseCoupling_app (Wi Q Ji : M3 α) (ω : V3 α) :
    (inverseCoupling Wi Q Ji).app ω = (Wi.app (Q.app (Ji.app ω))).neg := by
  simp only [inverseCoupling]
  lin_ring

private theorem inverse_app {A B : M3 α} (h : A.mul B = M3.one) (x : V3 α) :
    A.app (B.app x) = x := by rw [← M3.app_mul, h, M3.one_app]

private theorem app_neg (A : M3 α) (x : V3 α) : A.app x.neg = (A.app x).neg := by
  lin_ring

/-- `J_l J_l⁻¹ = I` for the similarity blocks given right inverses of `W` and `J`. -/
theorem blocks_mul_inv (W Q : M3 α) (c : V3 α) (J Wi Ji : M3 α)
    (hW : W.mul Wi = M3.one) (hJ : J.mul Ji = M3.one) (η : Tangent α) :
    blocks W Q c J (blocks Wi (inverseCoupling Wi Q Ji) (Wi.app c).neg Ji η) = η := by
  simp only [blocks, inverseCoupling_app, M3.app_add, M3.app_smul, app_neg, inverse_app hW,
    inverse_app hJ]
  lin_ring

/-- `J_l⁻¹ J_l = I` for the similarity blocks given left inverses of `W` and `J`. -/
theorem blocks_inv_mul (W Q : M3 α) (c : V3 α) (J Wi Ji : M3 α)
    (hW : Wi.mul W = M3.one) (hJ : Ji.mul J = M3.one) (η : Tangent α) :
    blocks Wi (inverseCoupling Wi Q Ji) (Wi.app c).neg Ji (blocks W Q c J η) = η := by
  simp only [blocks, inverseCoupling_app, M3.app_add, M3.app_smul, inverse_app hW,
    inverse_app hJ]
  lin_ring

private theorem neg_app_zero (A : M3 α) : (A.app V3.zero).neg = V3.zero := by lin_ring

/-- `J_l J_l⁻¹ = I` for the rigid-motion blocks with a common diagonal `J`. -/
theorem se3_blocks_mul_inv (J Q Ji : M3 α) (hJ : J.mul Ji = M3.one) (η : Tangent α) :
    blocks J Q V3.zero J (blocks Ji (inverseCoupling Ji Q Ji) V3.zero Ji η) = η := by
  simpa only [neg_app_zero] using blocks_mul_inv J Q V3.zero J Ji Ji hJ hJ η

/-- `J_l⁻¹ J_l = I` for the rigid-motion blocks with a common diagonal `J`. -/
theorem se3_blocks_inv_mul (J Q Ji : M3 α) (hJ : Ji.mul J = M3.one) (η : Tangent α) :
    blocks Ji (inverseCoupling Ji Q Ji) V3.zero Ji (blocks J Q V3.zero J η) = η := by
  simpa only [neg_app_zero] using blocks_inv_mul J Q V3.zero J Ji Ji hJ hJ η

end Liebe.Jacobian
