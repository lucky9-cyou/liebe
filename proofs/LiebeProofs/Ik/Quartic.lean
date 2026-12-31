/-! # Half-angle quartics in `kinematics/analytic/polynomial.rs`

`Turn` stores cosine and sine. The phase shift is arbitrary, covering the
eight candidates used to move the missing half-turn out of the root set.
All divisions use witnesses, so the identities hold over commutative rings. -/

namespace Liebe.Ik

variable {α : Type} [Lean.Grind.CommRing α]

/-- The pair `(cos θ, sin θ)`. -/
structure Turn (α : Type) where
  c : α
  s : α

/-- `cos² θ + sin² θ = 1`. -/
def Turn.unit (x : Turn α) : Prop := x.c ^ 2 + x.s ^ 2 = 1

/-- Addition of angles in Cartesian coordinates. -/
def Turn.add (x y : Turn α) : Turn α :=
  ⟨x.c * y.c - x.s * y.s, x.s * y.c + x.c * y.s⟩

/-- Weierstrass parametrization, `t = tan(θ/2)`, `d = 1/(1+t²)`. -/
def halfAngle (t d : α) : Turn α := ⟨(1 - t ^ 2) * d, 2 * t * d⟩

/-- Every finite parameter with the stated denominator produces a unit pair. -/
theorem half_unit (t d : α) (hd : (1 + t ^ 2) * d = 1) : (halfAngle t d).unit := by
  simp only [Turn.unit, halfAngle]
  grind

/-- Exact Weierstrass coordinates for any rational half-angle parameter. -/
def rationalTurn (t : Rat) : Turn Rat := halfAngle t (1 / (1 + t ^ 2))

/-- The rational parameter has no finite pole. -/
theorem rational_denominator (t : Rat) : (1 + t ^ 2) * (1 / (1 + t ^ 2)) = 1 := by
  have h : 1 + t ^ 2 ≠ 0 := by
    by_cases ht : 0 ≤ t
    · have := Rat.pow_nonneg ht (n := 2)
      grind
    · have := Rat.pow_nonneg (show 0 ≤ -t by grind) (n := 2)
      grind
  rw [Rat.mul_comm, Rat.div_mul_cancel h]

/-- Unit pairs are closed under the phase shift. -/
theorem Turn.unit_add {x y : Turn α} (hx : x.unit) (hy : y.unit) : (x.add y).unit := by
  simp only [unit, add] at *
  grind

/-- Coefficients of `a₀ + a₁ cos θ + b₁ sin θ + a₂ cos 2θ + b₂ sin 2θ`. -/
structure TrigQuadratic (α : Type) where
  a₀ : α
  a₁ : α
  b₁ : α
  a₂ : α
  b₂ : α

/-- Coefficients of the polynomial in ascending powers of `t`. -/
structure Quartic (α : Type) where
  c₀ : α
  c₁ : α
  c₂ : α
  c₃ : α
  c₄ : α

namespace Quartic

/-- `P(t)` by Horner evaluation. -/
def eval (p : Quartic α) (t : α) : α :=
  (((p.c₄ * t + p.c₃) * t + p.c₂) * t + p.c₁) * t + p.c₀

/-- `P′(t)` by the derivative coefficients used for recursive isolation. -/
def slope (p : Quartic α) (t : α) : α :=
  ((4 * p.c₄ * t + 3 * p.c₃) * t + 2 * p.c₂) * t + p.c₁

/-- The joint Horner pass used for safeguarded Newton computes both polynomials. -/
theorem horner_with_slope (p : Quartic α) (t : α) :
    [p.c₀, p.c₁, p.c₂, p.c₃, p.c₄].foldr
      (fun c (f, df) => (f * t + c, df * t + f)) (0, 0) = (p.eval t, p.slope t) := by
  simp only [List.foldr_cons, List.foldr_nil, eval, slope, Prod.mk.injEq]
  constructor <;> grind

/-- Whenever a derivative root also solves the quartic, `(x−t)²` divides it.
Extra vanishing factors at `t` stay in the quadratic quotient. -/
theorem repeated (p : Quartic α) (t : α) (h : p.eval t = 0) (dh : p.slope t = 0) (x : α) :
    p.eval x = (x - t) ^ 2 *
      (p.c₄ * (x ^ 2 + 2 * t * x + 3 * t ^ 2) + p.c₃ * (x + 2 * t) + p.c₂) := by
  simp only [eval, slope] at *
  grind

end Quartic

namespace TrigQuadratic

/-- `Q(θ)` with the second harmonic evaluated by angle doubling. -/
def eval (q : TrigQuadratic α) (x : Turn α) : α :=
  q.a₀ + q.a₁ * x.c + q.b₁ * x.s + q.a₂ * (x.add x).c + q.b₂ * (x.add x).s

/-- `Q′(θ)` in the same harmonic basis. -/
def derivative (q : TrigQuadratic α) : TrigQuadratic α :=
  ⟨0, q.b₁, -q.a₁, 2 * q.b₂, -2 * q.a₂⟩

/-- Coefficients after shifting the origin to `δ`. -/
def shift (q : TrigQuadratic α) (δ : Turn α) : TrigQuadratic α :=
  let twice := δ.add δ
  ⟨q.a₀, q.a₁ * δ.c + q.b₁ * δ.s, q.b₁ * δ.c - q.a₁ * δ.s,
    q.a₂ * twice.c + q.b₂ * twice.s, q.b₂ * twice.c - q.a₂ * twice.s⟩

/-- Evaluation commutes with the phase shift. -/
theorem eval_shift (q : TrigQuadratic α) (δ x : Turn α) :
    (q.shift δ).eval x = q.eval (δ.add x) := by
  simp only [eval, shift, Turn.add]
  grind

/-- The five coefficients passed to `real_roots`. -/
def quartic (q : TrigQuadratic α) : Quartic α :=
  ⟨q.a₀ + q.a₁ + q.a₂, 2 * q.b₁ + 4 * q.b₂, 2 * q.a₀ - 6 * q.a₂,
    2 * q.b₁ - 4 * q.b₂, q.a₀ - q.a₁ + q.a₂⟩

/-- Clearing the two powers of the half-angle denominator gives exactly `P(t)`. -/
theorem eval_quartic (q : TrigQuadratic α) (t d : α) (hd : (1 + t ^ 2) * d = 1) :
    q.quartic.eval t = (1 + t ^ 2) ^ 2 * q.eval (halfAngle t d) := by
  simp only [quartic, Quartic.eval, eval, Turn.add, halfAngle]
  grind

/-- Angular derivative transported to the polynomial parameter. -/
theorem slope_quartic (q : TrigQuadratic α) (t d : α) (hd : (1 + t ^ 2) * d = 1) :
    q.quartic.slope t =
      2 * (1 + t ^ 2) * (2 * t * q.eval (halfAngle t d) + q.derivative.eval (halfAngle t d)) := by
  simp only [quartic, Quartic.slope, derivative, eval, Turn.add, halfAngle]
  grind

/-- Tangency at the generated angle yields a shared root of the shifted quartic
and its derivative, the case detected by the stationary-point test in `roots`. -/
theorem tangent (q : TrigQuadratic α) (δ : Turn α) (t d : α) (hd : (1 + t ^ 2) * d = 1)
    (h : q.eval (δ.add (halfAngle t d)) = 0)
    (dh : q.derivative.eval (δ.add (halfAngle t d)) = 0) :
    (q.shift δ).quartic.eval t = 0 ∧ (q.shift δ).quartic.slope t = 0 := by
  have commute : (q.shift δ).derivative = q.derivative.shift δ := by
    simp only [derivative, shift, TrigQuadratic.mk.injEq]
    grind
  rw [eval_quartic _ _ _ hd, slope_quartic _ _ _ hd, commute, eval_shift, eval_shift, h, dh]
  grind

end TrigQuadratic
end Liebe.Ik
