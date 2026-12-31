/-! # Tier 2: second-order jets in a noncommutative ring

Time derivatives are modelled without analysis. A time-dependent matrix is replaced by its
second-order jet `(X, Ẋ, Ẍ)`, and jets multiply by the Leibniz rule
`(XY)˙ = ẊY + XẎ`, `(XY)¨ = ẌY + 2ẊẎ + XŸ`. This is exactly the algebra `M[ε]/(ε³)` of
second-order Taylor expansions, so it introduces no axioms.

`M` is any (noncommutative) ring: matrices of any matrix Lie group, so every result here holds
uniformly for `SO(3)`, `SE(3)` and `Sim(3)`. -/

namespace Liebe.Jet

open Lean.Grind

variable {M : Type} [Ring M]

/-- A second-order jet: value, first and second time derivative. -/
@[ext] structure Jet (M : Type) where
  v : M
  d : M
  dd : M

/-- The Leibniz product of jets. -/
def mul (a b : Jet M) : Jet M :=
  ⟨a.v * b.v, a.d * b.v + a.v * b.d, a.dd * b.v + 2 * (a.d * b.d) + a.v * b.dd⟩

/-- A constant (time-independent) matrix. -/
def const (x : M) : Jet M := ⟨x, 0, 0⟩

/-- The jet of `A(t) = exp(α(t) Ω)` under the rule `d/dt exp(αΩ) = exp(αΩ) (α̇Ω)^` (§5.2):
with `η = α̇Ω` and `η̇ = α̈Ω`, `Ȧ = A η` and `Ä = Ȧ η + A η̇ = A (η η + η̇)`. -/
def expFactor (a η η' : M) : Jet M := ⟨a, a * η, a * (η * η + η')⟩

/-- Rewrites a noncommutative ring goal to right-associated monomials, applies the supplied
inverse rules, and closes what is left with the ring normalizer. -/
syntax "nc_ring" (" [" Lean.Parser.Tactic.simpLemma,* "]")? : tactic
macro_rules
  | `(tactic| nc_ring) => `(tactic| nc_ring [])
  | `(tactic| nc_ring [$hs,*]) => `(tactic|
      (simp only [mul, const, expFactor, Ring.sub_eq_add_neg, Semiring.left_distrib,
          Semiring.right_distrib, Semiring.mul_assoc, Ring.neg_mul, Ring.mul_neg,
          Semiring.mul_one, Semiring.one_mul, Semiring.mul_zero, Semiring.zero_mul, $hs,*]
        <;> grind))

/-- Differentiating `T T⁻¹ = 1` gives `(T⁻¹)˙ = −T⁻¹ Ṫ T⁻¹`: this is why the body acceleration
below is `T⁻¹T̈ − ξ²`. -/
theorem inverse_derivative (t ti : Jet M) (hl : ti.v * t.v = 1) (h : mul t ti = const 1) :
    ti.d = -(ti.v * (t.d * ti.v)) := by
  have hd : t.d * ti.v + t.v * ti.d = 0 := by
    have := congrArg Jet.d h; simpa [mul, const] using this
  have hl' : ∀ x : M, ti.v * (t.v * x) = x := fun x => by
    rw [← Semiring.mul_assoc, hl, Semiring.one_mul]
  have : ti.v * (t.d * ti.v + t.v * ti.d) = 0 := by rw [hd, Semiring.mul_zero]
  rw [Semiring.left_distrib, hl'] at this
  grind

/-- Body velocity `ξ = T⁻¹ Ṫ`, given the inverse value `ti` of `t.v`. -/
def velocity (t : Jet M) (ti : M) : M := ti * t.d

/-- Body acceleration `ξ̇ = (T⁻¹ Ṫ)˙ = T⁻¹ T̈ − ξ²` (by `inverse_derivative`). -/
def acceleration (t : Jet M) (ti : M) : M := ti * t.dd - velocity t ti * velocity t ti

/-- The bracket `ad_x y = [x, y] = x y − y x`. -/
def ad (x y : M) : M := x * y - y * x

end Liebe.Jet
