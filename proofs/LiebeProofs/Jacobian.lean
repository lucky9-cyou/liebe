import LiebeProofs.LieSim3
import LiebeProofs.Diff.Series

/-! # Jacobians of the exponential map (§3.4)

The left Jacobian is `J_l(ζ) = Σₙ ad_ζⁿ/(n + 1)!`, and `J_r(ζ) = J_l(−ζ)`. Its ingredient is
the small adjoint `ad`, defined here on the `sim3` tangent `ζ = [v; ω; σ]` (`docs/decisions.md`
order). `ad_is_bracket` proves it is the commutator of the generators `[[[ω]× + σI, v], [0, 0]]`
(`Lie.Gen`), so it is the Lie bracket of `sim(3)`. Its restrictions are those of `se(3)`
(`σ = 0`) and `so(3)` (`v = 0`, `σ = 0`): the `σ` row of `ad` vanishes and the `ω` rows only
read `ω`, so the leading blocks of `ad_ζⁿ` are the smaller groups' powers.

`ad_self` and `adPow_self` give `ad_ζⁿ ζ = 0` for `n ≥ 1`, so only the `n = 0` term of `J_l(ζ) ζ`
survives: `J_l(ζ) ζ = ζ`, the identity behind the exact Newton step of the IK solver. The
oracle evaluates `jlApply` at `Rat`. -/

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

end Liebe.Jacobian
