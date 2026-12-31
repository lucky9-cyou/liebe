/-! # Tier 2: cumulative cubic B-spline basis (design doc §5.1)

The uniform cumulative basis is `B̃(u) = C [1, u, u², u³]ᵀ` with

```
C = 1/6 [[6, 0,  0,  0],
         [5, 3, -3,  1],
         [1, 3,  3, -2],
         [0, 0,  0,  1]]
```

Segment `i` evaluates `T(u) = Tᵢ · Π_{j=1..3} exp(B̃ⱼ(u) Ωⱼ)` with `Ωⱼ = log(T_{i+j−1}⁻¹ T_{i+j})`.
Moving from segment `i` at `u = 1` to segment `i + 1` at `u = 0` shifts every `Ωⱼ` down by one
index and replaces `Tᵢ` with `T_{i+1} = Tᵢ exp(Ω₁)`. Pose, body velocity and body acceleration
are therefore continuous across the knot exactly when the triples
`(B̃ⱼ, B̃ⱼ', B̃ⱼ'')` shift the same way:

* `B̃₁(1) = 1`, `B̃₁'(1) = B̃₁''(1) = 0` (the first factor becomes the constant `exp(Ω₁)`);
* `B̃ⱼ₊₁(1) = B̃ⱼ(0)` and the same for both derivatives (`j = 1, 2`);
* `B̃₃(0) = B̃₃'(0) = B̃₃''(0) = 0` (the factor entering at `u = 0` is the identity at rest).

`Spline.lean` shows that this is enough for the Lie-group curve: an identity factor at rest
leaves the recursion unchanged and a constant leading factor only changes the base pose.
The third derivative jumps (`B̃ₙ'''` is piecewise constant), so the curve is `C²`, not `C³`. -/

namespace Liebe.Basis

/-- A cubic `c₀ + c₁u + c₂u² + c₃u³`, by its coefficients. -/
structure Cubic where
  c₀ : Rat
  c₁ : Rat
  c₂ : Rat
  c₃ : Rat

namespace Cubic

def eval (p : Cubic) (u : Rat) : Rat := p.c₀ + p.c₁ * u + p.c₂ * u * u + p.c₃ * u * u * u

/-- The formal derivative. -/
def deriv (p : Cubic) : Cubic := ⟨p.c₁, 2 * p.c₂, 3 * p.c₃, 0⟩

end Cubic

/-- Row `j` of the cumulative matrix `C` (design doc §5.1). -/
def cumulative : Fin 4 → Cubic
  | 0 => ⟨1, 0, 0, 0⟩
  | 1 => ⟨5 / 6, 3 / 6, -3 / 6, 1 / 6⟩
  | 2 => ⟨1 / 6, 3 / 6, 3 / 6, -2 / 6⟩
  | 3 => ⟨0, 0, 0, 1 / 6⟩

/-- The ordinary uniform cubic B-spline basis `B₀ … B₃` on one segment. -/
def basis : Fin 4 → Cubic
  | 0 => ⟨1 / 6, -3 / 6, 3 / 6, -1 / 6⟩
  | 1 => ⟨4 / 6, 0, -6 / 6, 3 / 6⟩
  | 2 => ⟨1 / 6, 3 / 6, 3 / 6, -3 / 6⟩
  | 3 => ⟨0, 0, 0, 1 / 6⟩

/-- `(value, first, second)` derivative of a cubic at `u`. -/
def jet (p : Cubic) (u : Rat) : Rat × Rat × Rat := (p.eval u, p.deriv.eval u, p.deriv.deriv.eval u)

/-- `B̃₀ ≡ 1`: the base control point always enters with full weight. -/
theorem cumulative_zero (u : Rat) : (cumulative 0).eval u = 1 := by
  simp only [cumulative, Cubic.eval]; grind

/-- `C` is the cumulative form of the standard basis: `B̃ⱼ = Σ_{k ≥ j} Bₖ`. -/
theorem cumulative_is_tail_sum (u : Rat) :
    (cumulative 1).eval u = (basis 1).eval u + (basis 2).eval u + (basis 3).eval u ∧
    (cumulative 2).eval u = (basis 2).eval u + (basis 3).eval u ∧
    (cumulative 3).eval u = (basis 3).eval u := by
  simp only [cumulative, basis, Cubic.eval]; refine ⟨?_, ?_, ?_⟩ <;> grind

/-- The standard basis is a partition of unity, so `B̃₀ = Σ Bₖ = 1` is consistent. -/
theorem basis_partition_of_unity (u : Rat) :
    (basis 0).eval u + (basis 1).eval u + (basis 2).eval u + (basis 3).eval u = 1 := by
  simp only [basis, Cubic.eval]; grind

/-- The first factor freezes at the end of a segment: `B̃₁ = 1`, `B̃₁' = B̃₁'' = 0` at `u = 1`. -/
theorem leading_factor_freezes : jet (cumulative 1) 1 = (1, 0, 0) := by decide +kernel

/-- The incoming factor is the identity at rest: `B̃₃ = B̃₃' = B̃₃'' = 0` at `u = 0`. -/
theorem trailing_factor_at_rest : jet (cumulative 3) 0 = (0, 0, 0) := by decide +kernel

/-- Across a knot the triples shift by one index: `jet B̃ⱼ₊₁ (1) = jet B̃ⱼ (0)` for `j = 1, 2`. -/
theorem jets_shift_across_knot :
    jet (cumulative 2) 1 = jet (cumulative 1) 0 ∧ jet (cumulative 3) 1 = jet (cumulative 2) 0 := by
  decide +kernel

/-- The spline is not `C³`: across a knot the shifted third derivatives disagree
(`B̃₂'''(1) = −2` but `B̃₁'''(0) = 1`), so `C²` is the exact smoothness class. -/
theorem third_derivative_jumps :
    (cumulative 2).deriv.deriv.deriv.eval 1 ≠ (cumulative 1).deriv.deriv.deriv.eval 0 := by
  decide +kernel

end Liebe.Basis
