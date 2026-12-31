import LiebeProofs.LieSim3

/-! # Tier 2: `J_l(ω) J_l⁻¹(ω) = I` on `SO(3)` (design doc §3.4)

With `K = [ω]×` and `θ² = ω · ω`,

```
J_l   = I + a K + b K²,        a = (1 − cos θ)/θ²,  b = (θ − sin θ)/θ³
J_l⁻¹ = I − ½ K + γ K²,        γ = (1 − (θ/2) cot(θ/2))/θ²
```

Trigonometry enters only through half-angle symbols `s = sin(θ/2)`, `c = cos(θ/2)` with
`s² + c² = 1`, so `1 − cos θ = 2s²` and `sin θ = 2sc`. The coefficients are pinned by their
defining relations `θ²a = 2s²`, `θ³b = θ − 2sc`, `2sθ²γ = 2s − θc`, and `θ ≠ 0`, `s ≠ 0`
(`0 < θ < 2π`) are witnessed by inverses. The `θ → 0` limit is the series in `series.rs`,
whose coefficients `Series.lean` checks separately. -/

namespace Liebe.So3Jacobian

open Liebe.Lie

variable {α : Type} [Lean.Grind.CommRing α]

/-- `ω · ω`. -/
def sq (ω : V3 α) : α := ω.x * ω.x + ω.y * ω.y + ω.z * ω.z

/-- `K³ = −θ² K` for `K = [ω]×`. -/
theorem skew_cube (ω : V3 α) :
    (M3.skew ω).mul ((M3.skew ω).mul (M3.skew ω)) = M3.smul (-sq ω) (M3.skew ω) := by
  simp only [sq]; lin_ring

/-- `(I + aK + bK²)(I − hK + γK²) = I + pK + qK²` with `K³ = −θ²K` folded in:
`p = a − h − θ²(aγ − bh)`, `q = b + γ − ah − θ²bγ`. -/
theorem product_form (ω : V3 α) (a b h γ : α) :
    let k := M3.skew ω
    let k2 := k.mul k
    let θ2 := sq ω
    (M3.one.add ((k.smul a).add (k2.smul b))).mul (M3.one.add ((k.smul (-h)).add (k2.smul γ))) =
      M3.one.add ((k.smul (a - h - θ2 * (a * γ - b * h))).add
        (k2.smul (b + γ - a * h - θ2 * (b * γ)))) := by
  intro k k2 θ2
  simp only [k, k2, θ2, sq]
  lin_ring

/-- The `K` coefficient vanishes: `a − ½ − θ²(aγ − b/2) = 0`. It holds without
`s² + c² = 1`. -/
theorem coefficient_k (θ s c a b h γ θi si : α) (h2 : 2 * h = 1)
    (hθ : θ * θi = 1) (hs : s * si = 1) (ha : θ * θ * a = 2 * s * s)
    (hb : θ * θ * θ * b = θ - 2 * s * c) (hγ : 2 * s * (θ * θ) * γ = 2 * s - θ * c) :
    a - h - θ * θ * (a * γ - b * h) = 0 := by
  -- Clear denominators by `2sθ³`, then divide back out with the inverse witnesses.
  have e₁ : 2 * s * (θ * θ * θ) * a = 2 * s * θ * (θ * θ * a) := by grind
  have e₂ : 2 * s * (θ * θ * θ) * (θ * θ * (a * γ)) = θ * (θ * θ * a) * (2 * s * (θ * θ) * γ) := by
    grind
  have e₃ : 2 * s * (θ * θ * θ) * (θ * θ * (b * h)) = s * (θ * θ) * (θ * θ * θ * b) * (2 * h) := by
    grind
  have cleared : 2 * s * (θ * θ * θ) * (a - h - θ * θ * (a * γ - b * h)) = 0 := by
    have : 2 * s * (θ * θ * θ) * (a - h - θ * θ * (a * γ - b * h)) =
        2 * s * (θ * θ * θ) * a - s * (θ * θ * θ) * (2 * h) -
          2 * s * (θ * θ * θ) * (θ * θ * (a * γ)) + 2 * s * (θ * θ * θ) * (θ * θ * (b * h)) := by
      grind
    rw [this, e₁, e₂, e₃, ha, hγ, hb, h2]
    grind
  have : a - h - θ * θ * (a * γ - b * h) =
      h * si * (θi * θi * θi) * (2 * s * (θ * θ * θ) * (a - h - θ * θ * (a * γ - b * h))) := by
    grind
  rw [this, cleared]; grind

/-- The `K²` coefficient vanishes: `b + γ − a/2 − θ²bγ = 0`. -/
theorem coefficient_k2 (θ s c a b h γ θi si : α) (hsc : s * s + c * c = 1) (h2 : 2 * h = 1)
    (hθ : θ * θi = 1) (hs : s * si = 1) (ha : θ * θ * a = 2 * s * s)
    (hb : θ * θ * θ * b = θ - 2 * s * c) (hγ : 2 * s * (θ * θ) * γ = 2 * s - θ * c) :
    b + γ - a * h - θ * θ * (b * γ) = 0 := by
  -- Clear denominators by `2sθ³`: what remains is `2sθ (1 − s² − c²)`.
  have e₁ : 2 * s * (θ * θ * θ) * b = 2 * s * (θ * θ * θ * b) := by grind
  have e₂ : 2 * s * (θ * θ * θ) * γ = θ * (2 * s * (θ * θ) * γ) := by grind
  have e₃ : 2 * s * (θ * θ * θ) * (a * h) = s * θ * (θ * θ * a) * (2 * h) := by grind
  have e₄ : 2 * s * (θ * θ * θ) * (θ * θ * (b * γ)) = (θ * θ * θ * b) * (2 * s * (θ * θ) * γ) := by
    grind
  have cleared : 2 * s * (θ * θ * θ) * (b + γ - a * h - θ * θ * (b * γ)) = 0 := by
    have : 2 * s * (θ * θ * θ) * (b + γ - a * h - θ * θ * (b * γ)) =
        2 * s * (θ * θ * θ) * b + 2 * s * (θ * θ * θ) * γ - 2 * s * (θ * θ * θ) * (a * h) -
          2 * s * (θ * θ * θ) * (θ * θ * (b * γ)) := by
      grind
    rw [this, e₁, e₂, e₃, e₄, ha, hγ, hb, h2]
    have : 2 * s * (θ - 2 * s * c) + θ * (2 * s - θ * c) - s * θ * (2 * s * s) * 1 -
        (θ - 2 * s * c) * (2 * s - θ * c) = 2 * s * θ * (1 - (s * s + c * c)) := by
      grind
    rw [this, hsc]; grind
  have : b + γ - a * h - θ * θ * (b * γ) =
      h * si * (θi * θi * θi) * (2 * s * (θ * θ * θ) * (b + γ - a * h - θ * θ * (b * γ))) := by
    grind
  rw [this, cleared]; grind

/-- `J_l(ω) J_l⁻¹(ω) = I` for `0 < θ < 2π`, `θ² = ω · ω`. -/
theorem left_jacobian_inverse (ω : V3 α) (θ s c a b h γ θi si : α) (hθ2 : θ * θ = sq ω)
    (hsc : s * s + c * c = 1) (h2 : 2 * h = 1) (hθ : θ * θi = 1) (hs : s * si = 1)
    (ha : θ * θ * a = 2 * s * s) (hb : θ * θ * θ * b = θ - 2 * s * c)
    (hγ : 2 * s * (θ * θ) * γ = 2 * s - θ * c) :
    let k := M3.skew ω
    let k2 := k.mul k
    (M3.one.add ((k.smul a).add (k2.smul b))).mul (M3.one.add ((k.smul (-h)).add (k2.smul γ))) =
      M3.one := by
  intro k k2
  rw [product_form, ← hθ2, coefficient_k θ s c a b h γ θi si h2 hθ hs ha hb hγ,
    coefficient_k2 θ s c a b h γ θi si hsc h2 hθ hs ha hb hγ]
  lin_ring

end Liebe.So3Jacobian
