import LiebeProofs.Ik.Quartic
import LiebeProofs.Diff.Rot

/-! # The SP5 and SP6 reductions in `kinematics/analytic/subproblem.rs`

Both subproblems give two rows linear in the two circular coordinates.
After common row scaling and a possible interchange, the right-hand block
is invertible. Cramer's rule recovers the second turn and its unit length
gives the trigonometric quadratic. We prove necessity for every generated
solution on this branch, independently of the floating-point pivot rule. -/

namespace Liebe.Ik

open Liebe.Lie Liebe.Rot

variable {α : Type} [Lean.Grind.CommRing α]

/-- Coefficients of `a + b cos θ + c sin θ`. -/
structure Harmonic (α : Type) where
  a : α
  b : α
  c : α

/-- Two rows of the ellipse representation used by `circle_pair`. -/
structure Rows (α : Type) where
  x : Harmonic α
  y : Harmonic α

/-- Evaluate one row at angle `θ`. -/
def Harmonic.eval (h : Harmonic α) (θ : Turn α) : α := h.a + h.b * θ.c + h.c * θ.s

/-- Angular velocity of a projected point at unit speed. -/
def Harmonic.slope (h : Harmonic α) (θ : Turn α) : α := h.c * θ.c - h.b * θ.s

/-- The same scale must be applied to both sides of an equation. -/
def Harmonic.scale (h : Harmonic α) (s : α) : Harmonic α := ⟨s * h.a, s * h.b, s * h.c⟩

namespace Rows

/-- `L (1, cos θ, sin θ) = R (1, cos φ, sin φ)`. -/
def agree (l r : Rows α) (θ φ : Turn α) : Prop :=
  l.x.eval θ = r.x.eval φ ∧ l.y.eval θ = r.y.eval φ

/-- Common row scaling preserves every solution. -/
theorem scale {l r : Rows α} {θ φ : Turn α} (h : l.agree r θ φ) (x y : α) :
    agree ⟨l.x.scale x, l.y.scale y⟩ ⟨r.x.scale x, r.y.scale y⟩ θ φ := by
  simp only [agree, Harmonic.eval, Harmonic.scale] at *
  grind

/-- Either ellipse may be chosen for elimination. -/
theorem swap {l r : Rows α} {θ φ : Turn α} (h : l.agree r θ φ) : r.agree l φ θ :=
  ⟨h.1.symm, h.2.symm⟩

/-- Signed area of the right block, up to the area of the unit disk. -/
def det (r : Rows α) : α := r.x.b * r.y.c - r.x.c * r.y.b

/-- `W = R[:,1..]⁻¹ (L − [R[:,0],0,0])` by rows, with inverse determinant `inv`. -/
def solve (l r : Rows α) (inv : α) : Rows α :=
  let row (u v : α) : Harmonic α :=
    ⟨u * (l.x.a - r.x.a) + v * (l.y.a - r.y.a),
     u * l.x.b + v * l.y.b, u * l.x.c + v * l.y.c⟩
  ⟨(row r.y.c (-r.x.c)).scale inv, (row (-r.y.b) r.x.b).scale inv⟩

/-- Cramer's rule gives the original `(cos φ, sin φ)` at a solution. -/
theorem recover (l r : Rows α) (inv : α) (hi : r.det * inv = 1)
    (θ φ : Turn α) (h : l.agree r θ φ) :
    (l.solve r inv).x.eval θ = φ.c ∧ (l.solve r inv).y.eval θ = φ.s := by
  simp only [solve, det, Harmonic.scale, agree, Harmonic.eval] at *
  grind

/-- The harmonics of `‖W (1, cos θ, sin θ)‖² − 1`. -/
def quadratic (w : Rows α) (half : α) : TrigQuadratic α :=
  let n₁ := w.x.b ^ 2 + w.y.b ^ 2
  let n₂ := w.x.c ^ 2 + w.y.c ^ 2
  ⟨w.x.a ^ 2 + w.y.a ^ 2 - 1 + half * (n₁ + n₂),
   2 * (w.x.a * w.x.b + w.y.a * w.y.b), 2 * (w.x.a * w.x.c + w.y.a * w.y.c),
   half * (n₁ - n₂), w.x.b * w.x.c + w.y.b * w.y.c⟩

/-- The second harmonic comes from doubling the angle on the unit circle. -/
theorem eval_quadratic (w : Rows α) (half : α) (hh : 2 * half = 1) (θ : Turn α) (ht : θ.unit) :
    (w.quadratic half).eval θ = (w.x.eval θ) ^ 2 + (w.y.eval θ) ^ 2 - 1 := by
  simp only [quadratic, TrigQuadratic.eval, Turn.add, Harmonic.eval, Turn.unit] at *
  grind

/-- The derivative computed in Rust is the radial velocity of the solved
point multiplied by twice the radius. -/
theorem eval_derivative (w : Rows α) (half : α) (hh : 2 * half = 1) (θ : Turn α) :
    (w.quadratic half).derivative.eval θ =
      2 * (w.x.eval θ * w.x.slope θ + w.y.eval θ * w.y.slope θ) := by
  simp only [quadratic, TrigQuadratic.derivative, TrigQuadratic.eval, Turn.add,
    Harmonic.eval, Harmonic.slope]
  grind

/-- If the two projected curves meet with proportional tangent vectors, the
eliminated quadratic is stationary there. Together with `TrigQuadratic.tangent`
this detects the repeated root without a transversality assumption. -/
theorem contact (l r : Rows α) (inv half : α) (hi : r.det * inv = 1) (hh : 2 * half = 1)
    (θ φ : Turn α) (h : l.agree r θ φ) (speed : α)
    (dx : l.x.slope θ = speed * r.x.slope φ) (dy : l.y.slope θ = speed * r.y.slope φ) :
    ((l.solve r inv).quadratic half).derivative.eval θ = 0 := by
  obtain ⟨hc, hs⟩ := l.recover r inv hi _ _ h
  have velocity : (l.solve r inv).x.slope θ = -speed * φ.s ∧
      (l.solve r inv).y.slope θ = speed * φ.c := by
    simp only [solve, Harmonic.scale, Harmonic.slope, det] at dx dy hi ⊢
    grind
  rw [eval_derivative _ _ hh, hc, hs, velocity.1, velocity.2]
  grind

/-- The polynomial passed to `real_roots` vanishes at the generating parameter
`t = tan((θ−δ)/2)`. Use `sp5` or `sp6` below for the agreement hypothesis. -/
theorem generated_root (l r : Rows α) (inv half : α) (hi : r.det * inv = 1) (hh : 2 * half = 1)
    (δ φ : Turn α) (hδ : δ.unit) (hφ : φ.unit) (t d : α) (hd : (1 + t ^ 2) * d = 1)
    (h : l.agree r (δ.add (halfAngle t d)) φ) :
    (((l.solve r inv).quadratic half).shift δ).quartic.eval t = 0 := by
  obtain ⟨hc, hs⟩ := l.recover r inv hi _ _ h
  rw [TrigQuadratic.eval_quartic _ _ _ hd, TrigQuadratic.eval_shift,
      eval_quadratic _ _ hh _ (Turn.unit_add hδ (half_unit _ _ hd)), hc, hs]
  unfold Turn.unit at hφ
  rw [hφ]
  grind

/-- The rational specialization uses ordinary division, including when the
other turn is a half-turn outside the finite parameter chart. -/
theorem rational_root (l r : Rows Rat) (hr : r.det ≠ 0)
    (δ φ : Turn Rat) (hδ : δ.unit) (hφ : φ.unit) (t : Rat)
    (h : l.agree r (δ.add (rationalTurn t)) φ) :
    (((l.solve r (1 / r.det)).quadratic (1/2)).shift δ).quartic.eval t = 0 := by
  have hi : r.det * (1 / r.det) = 1 := by rw [Rat.mul_comm, Rat.div_mul_cancel hr]
  exact generated_root _ _ _ _ hi (by decide +kernel) _ _ hδ hφ _ _ (rational_denominator t) h

end Rows

/-- The orbit `centre + u cos θ + v sin θ`. -/
structure Circle (α : Type) where
  centre : V3 α
  u : V3 α
  v : V3 α

namespace Circle

/-- Rodrigues' split for `c + R(k,θ) p`. -/
def new (c k p : V3 α) : Circle α :=
  let along := k.smul (dot k p)
  ⟨c.add along, p.sub along, k.cross p⟩

/-- A point on the orbit. -/
def point (o : Circle α) (θ : Turn α) : V3 α :=
  (o.centre.add (o.u.smul θ.c)).add (o.v.smul θ.s)

/-- Coefficients of the height in a given direction. -/
def height (o : Circle α) (h : V3 α) : Harmonic α :=
  ⟨dot h o.centre, dot h o.u, dot h o.v⟩

/-- Squared norm, linear on a circle with equal, orthogonal radii. -/
def squared (o : Circle α) : Harmonic α :=
  ⟨dot o.centre o.centre + dot o.u o.u, 2 * dot o.centre o.u, 2 * dot o.centre o.v⟩

/-- Projecting the rotated point gives exactly the height row. -/
theorem eval_height (o : Circle α) (h : V3 α) (θ : Turn α) :
    (o.height h).eval θ = dot h (o.point θ) := by
  simp only [height, Harmonic.eval, point, dot, V3.add, V3.smul]
  grind

/-- For unit axes the cross and transverse radii are orthogonal and equal in length. -/
theorem eval_squared (c k p : V3 α) (hk : dot k k = 1) (θ : Turn α) (ht : θ.unit) :
    let o := new c k p
    o.squared.eval θ = dot (o.point θ) (o.point θ) := by
  intro o
  have orth : dot o.u o.v = 0 := by
    simp only [o, new, V3.smul, V3.sub, V3.cross, dot]
    grind
  have equal : dot o.u o.u = dot o.v o.v := by
    simp only [o, new, lagrange, hk]
    simp only [V3.smul, V3.sub, dot] at hk ⊢
    grind
  have expand : dot (o.point θ) (o.point θ) = dot o.centre o.centre +
      2 * dot o.centre o.u * θ.c + 2 * dot o.centre o.v * θ.s +
      dot o.u o.u * θ.c ^ 2 + dot o.v o.v * θ.s ^ 2 + 2 * dot o.u o.v * θ.c * θ.s := by
    simp only [point, dot, V3.add, V3.smul]
    grind
  rw [expand, orth, ← equal]
  simp only [squared, Harmonic.eval, Turn.unit] at ht ⊢
  grind

/-- The two invariants of a rotation about the middle axis. -/
def rows (o : Circle α) (k : V3 α) : Rows α := ⟨o.height k, o.squared⟩

end Circle

/-- Rodrigues rotation with no offset. -/
def rotate (k p : V3 α) (θ : Turn α) : V3 α := (Circle.new V3.zero k p).point θ

/-- Turning around `k` preserves both axial height and Euclidean length. -/
theorem rotate_invariants (k p : V3 α) (hk : dot k k = 1) (θ : Turn α) (ht : θ.unit) :
    dot k (rotate k p θ) = dot k p ∧ dot (rotate k p θ) (rotate k p θ) = dot p p := by
  unfold rotate
  rw [← Circle.eval_height, ← Circle.eval_squared _ _ _ hk _ ht]
  simp only [Circle.new, Circle.height, Circle.squared, Harmonic.eval, V3.add, V3.sub,
    V3.zero, V3.smul, V3.cross, dot] at hk ⊢
  constructor <;> grind

/-- SP5. A closure of the three rotations yields the pair of equations fed to elimination. -/
theorem sp5 (p₀ k₁ p₁ k₂ p₂ k₃ p₃ : V3 α) (θ ψ φ : Turn α)
    (hk₁ : dot k₁ k₁ = 1) (hk₂ : dot k₂ k₂ = 1) (hk₃ : dot k₃ k₃ = 1)
    (ht : θ.unit) (hp : ψ.unit) (hf : φ.unit)
    (closed : p₀.add (rotate k₁ p₁ θ) = rotate k₂ (p₂.add (rotate k₃ p₃ φ)) ψ) :
    ((Circle.new p₀ k₁ p₁).rows k₂).agree ((Circle.new p₂ k₃ p₃).rows k₂) θ φ := by
  have offset (c k p : V3 α) (x : Turn α) :
      (Circle.new c k p).point x = c.add (rotate k p x) := by
    simp only [Circle.point, Circle.new, rotate]
    lin_ring
  simp only [Rows.agree, Circle.rows, Circle.eval_height, Circle.eval_squared _ _ _ hk₁ _ ht,
    Circle.eval_squared _ _ _ hk₃ _ hf, offset, closed]
  exact rotate_invariants _ _ hk₂ _ hp

/-- One plane projection `hᵀ R(k,θ) p` in SP6. -/
structure Projection (α : Type) where
  h : V3 α
  k : V3 α
  p : V3 α

/-- Coefficients of the plane projection. -/
def Projection.row (a : Projection α) : Harmonic α :=
  (Circle.new V3.zero a.k a.p).height a.h

/-- Move the target to the left constant term. -/
def Projection.left (a : Projection α) (d : α) : Harmonic α :=
  { a.row with a := a.row.a - d }

/-- SP6. The two plane equations give the signed rows used by `rotate_pairs_into_planes`. -/
theorem sp6 (a b c e : Projection α) (d₁ d₂ : α) (θ φ : Turn α)
    (first : dot a.h (rotate a.k a.p θ) + dot b.h (rotate b.k b.p φ) = d₁)
    (second : dot c.h (rotate c.k c.p θ) + dot e.h (rotate e.k e.p φ) = d₂) :
    Rows.agree ⟨a.left d₁, c.left d₂⟩ ⟨b.row.scale (-1), e.row.scale (-1)⟩ θ φ := by
  unfold rotate at first second
  rw [← Circle.eval_height, ← Circle.eval_height] at first second
  simp only [Rows.agree, Projection.left, Projection.row, Harmonic.scale, Harmonic.eval] at *
  grind

end Liebe.Ik
