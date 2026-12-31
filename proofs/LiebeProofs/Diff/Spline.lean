import LiebeProofs.Diff.Jet

/-! # Tier 2: body velocity and acceleration of a cumulative Lie-group spline (§5.2)

Segment pose `T(t) = Tᵢ A₁(t) A₂(t) A₃(t)` with `Aⱼ = exp(B̃ⱼ(u) Ωⱼ)`. Write
`ηⱼ = (B̃ⱼ'/Δt) Ωⱼ` and `η̇ⱼ = (B̃ⱼ''/Δt²) Ωⱼ`. The design doc claims that
`ξ_b = T⁻¹Ṫ` and `ξ̇_b` come out of three adjoint steps from `ξ⁽⁰⁾ = ξ̇⁽⁰⁾ = 0`:

```
ξ⁽ʲ⁾ = Ad_{Aⱼ⁻¹} ξ⁽ʲ⁻¹⁾ + ηⱼ
ξ̇⁽ʲ⁾ = Ad_{Aⱼ⁻¹} ξ̇⁽ʲ⁻¹⁾ + η̇ⱼ + ad_{ξ⁽ʲ⁾} ηⱼ
```

with `Ad_{A⁻¹} x = A⁻¹ x A` and `ad_x y = [x, y]`. Both are proven here in any matrix ring, with
derivatives as jets (`Jet.lean`), so the recursion holds verbatim for `SO(3)`, `SE(3)` and
`Sim(3)`. The only rule assumed is `d/dt exp(αΩ) = exp(αΩ) (α̇Ω)^`, built into `expFactor`. -/

namespace Liebe.Spline

open Lean.Grind Liebe.Jet

variable {M : Type} [Ring M]

/-- `Ad_{A⁻¹} x = A⁻¹ x A`. -/
def adInv (a ai x : M) : M := ai * (x * a)

/-- One step of the recursion: `(ξ, ξ̇) ↦ (Ad_{A⁻¹} ξ + η, Ad_{A⁻¹} ξ̇ + η̇ + ad_{ξ'} η)`. -/
def step (a ai η η' : M) (s : M × M) : M × M :=
  let ξ := adInv a ai s.1 + η
  (ξ, adInv a ai s.2 + η' + ad ξ η)

/-- Appending one factor `A = exp(αΩ)` to a curve `X` advances its body velocity and
acceleration by exactly one recursion step. -/
theorem append_factor (x : Jet M) (xi a ai η η' : M) (hx : xi * x.v = 1) (ha : ai * a = 1)
    (ha' : a * ai = 1) :
    let y := mul x (expFactor a η η')
    (velocity y (ai * xi), acceleration y (ai * xi)) =
      step a ai η η' (velocity x xi, acceleration x xi) := by
  have hx' : ∀ z : M, xi * (x.v * z) = z := fun z => by
    rw [← Semiring.mul_assoc, hx, Semiring.one_mul]
  have ha₁ : ∀ z : M, ai * (a * z) = z := fun z => by
    rw [← Semiring.mul_assoc, ha, Semiring.one_mul]
  have ha₂ : ∀ z : M, a * (ai * z) = z := fun z => by
    rw [← Semiring.mul_assoc, ha', Semiring.one_mul]
  simp only [step, adInv, ad, velocity, acceleration, Prod.mk.injEq]
  constructor
  · nc_ring [hx, hx', ha, ha₁]
  · nc_ring [hx, hx', ha, ha', ha₁, ha₂]

/-- Inverses of products: `(B A)⁻¹ = A⁻¹ B⁻¹` on the left. -/
theorem inv_mul_left {b bi a ai : M} (hb : bi * b = 1) (ha : ai * a = 1) :
    (ai * bi) * (b * a) = 1 := by
  rw [Semiring.mul_assoc, ← Semiring.mul_assoc bi, hb, Semiring.one_mul, ha]

/-- The §5.2 recursion: for `T = Tᵢ A₁ A₂ A₃`, three steps from `(0, 0)` give exactly
`(T⁻¹Ṫ, (T⁻¹Ṫ)˙)`. The base pose is constant, so it never enters. -/
theorem body_velocity_recursion (t₀ t₀i : M) (a ai η η' : Fin 3 → M) (h₀ : t₀i * t₀ = 1)
    (ha : ∀ j, ai j * a j = 1) (ha' : ∀ j, a j * ai j = 1) :
    let t := mul (mul (mul (const t₀) (expFactor (a 0) (η 0) (η' 0)))
      (expFactor (a 1) (η 1) (η' 1))) (expFactor (a 2) (η 2) (η' 2))
    let ti := ai 2 * (ai 1 * (ai 0 * t₀i))
    (velocity t ti, acceleration t ti) =
      step (a 2) (ai 2) (η 2) (η' 2) (step (a 1) (ai 1) (η 1) (η' 1)
        (step (a 0) (ai 0) (η 0) (η' 0) (0, 0))) := by
  intro t ti
  have base : (velocity (const t₀) t₀i, acceleration (const t₀) t₀i) = ((0 : M), (0 : M)) := by
    simp only [velocity, acceleration, const, Prod.mk.injEq]
    constructor <;> nc_ring
  have h₁ := inv_mul_left (b := t₀) h₀ (ha 0)
  have h₂ := inv_mul_left h₁ (ha 1)
  rw [← base, ← append_factor _ _ _ _ _ _ h₀ (ha 0) (ha' 0),
    ← append_factor _ _ _ _ _ _ h₁ (ha 1) (ha' 1), ← append_factor _ _ _ _ _ _ h₂ (ha 2) (ha' 2)]

/-- `C²` continuity of the curve: a trailing factor at rest (`A = 1`, `η = η̇ = 0`, as
`B̃₃ = B̃₃' = B̃₃'' = 0` at `u = 0`, `Basis.trailing_factor_at_rest`) leaves velocity and
acceleration unchanged. Together with `Basis.jets_shift_across_knot` and
`Basis.leading_factor_freezes`, both sides of a knot run the same recursion. -/
theorem rest_factor_is_neutral (s : M × M) : step (1 : M) 1 0 0 s = s := by
  obtain ⟨x, y⟩ := s
  simp only [step, adInv, ad, Prod.mk.injEq]
  constructor <;> nc_ring

/-- A leading factor that is frozen (`η = η̇ = 0`, `B̃₁' = B̃₁'' = 0` at `u = 1`) produces no
velocity: from `(0, 0)` it stays at `(0, 0)`, so it only shifts the base pose `Tᵢ ↦ Tᵢ exp(Ω₁)`. -/
theorem frozen_factor_is_silent (a ai : M) : step a ai 0 0 ((0 : M), (0 : M)) = (0, 0) := by
  simp only [step, adInv, ad, Prod.mk.injEq]
  constructor <;> nc_ring

end Liebe.Spline
