import LiebeProofs.Diff.Jet

/-! # Tier 2: control-point Jacobians of a cumulative spline (§5.2)

Right perturbation `Tₖ ↦ Tₖ exp(δₖ)` of the four local control points, to first order. The
design doc claims, with suffix adjoints `P₃ = I`, `P₂ = Ad_{A₃⁻¹}`, `P₁ = Ad_{(A₂A₃)⁻¹}`,
`P₀ = Ad_{(A₁A₂A₃)⁻¹}` and `Dⱼ = B̃ⱼ Pⱼ J_r(B̃ⱼΩⱼ)`:

```
∂T/∂δ₀ = P₀ − D₁ J_l⁻¹(Ω₁)
∂T/∂δⱼ = Dⱼ J_r⁻¹(Ωⱼ) − Dⱼ₊₁ J_l⁻¹(Ωⱼ₊₁)     (j = 1, 2)
∂T/∂δ₃ = D₃ J_r⁻¹(Ω₃)
```

First-order calculus is dual numbers `M[ε]/(ε²)`, so the product rule is again algebra. The
only analytic input is the definition of the Jacobians of `exp`: its first-order map `d exp_Ω`
satisfies `d exp_Ω(u) = exp(Ω) (J_r u)^ = (J_l u)^ exp(Ω)`. Tangent vectors are taken already
hatted (elements of the matrix ring), and every Jacobian is an additive map. The proof has
three parts:

1. `perturbed_product`: the right-trivialized first-order change of `x₀ x₁ x₂ x₃` under
   `xₖ ↦ xₖ (1 + ε rₖ)` is `Σ Pₖ rₖ` (this is where the suffix adjoints come from);
2. `log_perturbation`: `Ωⱼ = log(T_{j−1}⁻¹ Tⱼ)` moves by `J_r⁻¹(Ωⱼ) δⱼ − J_l⁻¹(Ωⱼ) δⱼ₋₁`;
3. `control_point_jacobians`: collecting the coefficient of each `δₖ` gives the four formulas.
   The design doc's formulas are correct. -/

namespace Liebe.SplineJacobian

open Lean.Grind Liebe.Jet

variable {M : Type} [Ring M]

/-- A first-order dual number `x + ε dx`. -/
structure Dual (M : Type) where
  v : M
  d : M

/-- The Leibniz product of dual numbers. -/
def Dual.mul (a b : Dual M) : Dual M := ⟨a.v * b.v, a.d * b.v + a.v * b.d⟩

/-- Right perturbation `x (1 + ε r)`. -/
def perturb (x r : M) : Dual M := ⟨x, x * r⟩

/-- `Ad_{Y⁻¹} z = Y⁻¹ z Y`. -/
def adInv (y yi z : M) : M := yi * (z * y)

/-- Part 1. For `T = x₀ x₁ x₂ x₃` with every factor perturbed on the right by `rₖ`, the
right-trivialized change `T⁻¹ dT` is `P₀ r₀ + P₁ r₁ + P₂ r₂ + r₃` with suffix adjoints `Pₖ`. -/
theorem perturbed_product (x xi r : Fin 4 → M) (hl : ∀ k, xi k * x k = 1) :
    let t := Dual.mul (Dual.mul (Dual.mul (perturb (x 0) (r 0)) (perturb (x 1) (r 1)))
      (perturb (x 2) (r 2))) (perturb (x 3) (r 3))
    let ti := xi 3 * (xi 2 * (xi 1 * xi 0))
    ti * t.d =
      adInv (x 1 * (x 2 * x 3)) (xi 3 * (xi 2 * xi 1)) (r 0) +
      adInv (x 2 * x 3) (xi 3 * xi 2) (r 1) + adInv (x 3) (xi 3) (r 2) + r 3 := by
  have hl' : ∀ k (z : M), xi k * (x k * z) = z := fun k z => by
    rw [← Semiring.mul_assoc, hl, Semiring.one_mul]
  simp only [Dual.mul, perturb, adInv]
  nc_ring [hl, hl']

/-- Part 2. Let `e = exp(Ω) = T_{j−1}⁻¹ Tⱼ` and let `dexp` be the first-order map of `exp` at
`Ω`, characterized by `dexp u = e · J_r(u) = J_l(u) · e`. Perturbing both control points,
`(1 − ε a) e (1 + ε b)` (the inverse of `T_{j−1}(1 + ε a)` is `(1 − ε a) T_{j−1}⁻¹`), has
first-order part `dexp(J_r⁻¹ b − J_l⁻¹ a)`. Hence `dΩⱼ = J_r⁻¹(Ωⱼ) δⱼ − J_l⁻¹(Ωⱼ) δⱼ₋₁`. -/
theorem log_perturbation (e a b : M) (dexp jr jl jrInv jlInv : M → M)
    (hadd : ∀ u w, dexp (u - w) = dexp u - dexp w) (hr : ∀ u, dexp u = e * jr u)
    (hl : ∀ u, dexp u = jl u * e) (hjr : ∀ u, jr (jrInv u) = u) (hjl : ∀ u, jl (jlInv u) = u) :
    (Dual.mul (Dual.mul ⟨1, -a⟩ ⟨e, 0⟩) ⟨1, b⟩).d = dexp (jrInv b - jlInv a) := by
  rw [hadd, hr (jrInv b), hl (jlInv a), hjr, hjl]
  simp only [Dual.mul]
  nc_ring

/-- Part 3. With `dΩⱼ = J_r⁻¹(Ωⱼ) δⱼ − J_l⁻¹(Ωⱼ) δⱼ₋₁` and the first-order change of `T`
equal to `P₀ δ₀ + Σⱼ Dⱼ(dΩⱼ)` (part 1 with `r₀ = δ₀`, `rⱼ = B̃ⱼ J_r(B̃ⱼΩⱼ) dΩⱼ`, and
`Dⱼ = B̃ⱼ Pⱼ J_r(B̃ⱼΩⱼ)` additive), the coefficient of each `δₖ` is the design doc's formula. -/
theorem control_point_jacobians (p₀ : M → M) (D jrInv jlInv : Fin 3 → M → M) (δ : Fin 4 → M)
    (hD : ∀ j u w, D j (u - w) = D j u - D j w) :
    let dΩ : Fin 3 → M := fun j => jrInv j (δ j.succ) - jlInv j (δ j.castSucc)
    p₀ (δ 0) + D 0 (dΩ 0) + D 1 (dΩ 1) + D 2 (dΩ 2) =
      (p₀ (δ 0) - D 0 (jlInv 0 (δ 0))) +
      (D 0 (jrInv 0 (δ 1)) - D 1 (jlInv 1 (δ 1))) +
      (D 1 (jrInv 1 (δ 2)) - D 2 (jlInv 2 (δ 2))) +
      D 2 (jrInv 2 (δ 3)) := by
  intro dΩ
  simp only [dΩ, hD]
  simp only [Fin.succ, Fin.castSucc, Fin.castAdd, Fin.castLE]
  grind

end Liebe.SplineJacobian
