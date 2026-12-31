import LiebeProofs.MatrixExp

/-! # Remainder of a finite homogeneous matrix exponential

The same M bounds each absolute row sum of A and each component of b.
The entries of X^(n+1) are then bounded by M^(n+1), including A^n b.
The oracle checks these hypotheses on the generators it actually uses. -/

namespace Liebe.Exp

open Lie

/-- The hypothesis on the generator X = [[A,b],[0,0]] is ‖A‖∞, ‖b‖∞ ≤ M. -/
def dominates (X : Gen Rat) (M : Rat) : Prop :=
  0 ≤ M ∧
  X.A.a₁₁.abs + X.A.a₁₂.abs + X.A.a₁₃.abs ≤ M ∧
  X.A.a₂₁.abs + X.A.a₂₂.abs + X.A.a₂₃.abs ≤ M ∧
  X.A.a₃₁.abs + X.A.a₃₂.abs + X.A.a₃₃.abs ≤ M ∧
  X.b.x.abs ≤ M ∧ X.b.y.abs ≤ M ∧ X.b.z.abs ≤ M

instance (X : Gen Rat) (M : Rat) : Decidable (dominates X M) := by
  unfold dominates
  infer_instance

/-- The first three entries of a homogeneous matrix column. -/
def column (X : Gen Rat) : Fin 4 → V3 Rat
  | 0 => ⟨X.A.a₁₁, X.A.a₂₁, X.A.a₃₁⟩
  | 1 => ⟨X.A.a₁₂, X.A.a₂₂, X.A.a₃₂⟩
  | 2 => ⟨X.A.a₁₃, X.A.a₂₃, X.A.a₃₃⟩
  | 3 => X.b

/-- All three coordinates lie in [−M,M]. -/
def bounded (v : V3 Rat) (M : Rat) : Prop := v.x.abs ≤ M ∧ v.y.abs ≤ M ∧ v.z.abs ≤ M

private theorem abs_bounds (a : Rat) : -a.abs ≤ a ∧ a ≤ a.abs := by
  rcases Rat.le_total (a := 0) (b := a) with h | h
  · rw [Rat.abs_of_nonneg h]; grind
  · rw [Rat.abs_of_nonpos h]; grind

private theorem abs_le {x m : Rat} (lo : -m ≤ x) (hi : x ≤ m) : x.abs ≤ m := by
  rcases Rat.le_total (a := 0) (b := x) with h | h
  · rw [Rat.abs_of_nonneg h]; exact hi
  · rw [Rat.abs_of_nonpos h]; grind

private theorem abs_add (x y : Rat) : (x + y).abs ≤ x.abs + y.abs := by
  have := abs_bounds x
  have := abs_bounds y
  apply abs_le <;> grind

private theorem abs_mul (x y : Rat) : (x * y).abs ≤ x.abs * y.abs := by
  have h := abs_bounds y
  rcases Rat.le_total (a := 0) (b := x) with hx | hx
  · rw [Rat.abs_of_nonneg hx]
    have := Rat.mul_le_mul_of_nonneg_left h.1 hx
    have := Rat.mul_le_mul_of_nonneg_left h.2 hx
    apply abs_le <;> grind
  · rw [Rat.abs_of_nonpos hx]
    have hn : 0 ≤ -x := by grind
    have := Rat.mul_le_mul_of_nonneg_left h.1 hn
    have := Rat.mul_le_mul_of_nonneg_left h.2 hn
    apply abs_le <;> grind

private theorem row_bound {v : V3 Rat} {a b c M m : Rat}
    (hr : a.abs + b.abs + c.abs ≤ M) (hv : bounded v m) (hm : 0 ≤ m) :
    (a * v.x + b * v.y + c * v.z).abs ≤ m * M := by
  have term {x : Rat} (d : Rat) (hx : x.abs ≤ m) : (d * x).abs ≤ d.abs * m :=
    Rat.le_trans (abs_mul _ _) (Rat.mul_le_mul_of_nonneg_left hx Rat.abs_nonneg)
  have := term a hv.1
  have := term b hv.2.1
  have := term c hv.2.2
  have := abs_add (a * v.x) (b * v.y)
  have := Rat.mul_le_mul_of_nonneg_right hr hm
  apply Rat.le_trans (abs_add _ _)
  grind

private theorem first_bound {X : Gen Rat} {M : Rat} (h : dominates X M) (j : Fin 4) :
    bounded (column X j) M := by
  have row {a b c : Rat} (h : a.abs + b.abs + c.abs ≤ M) :
      a.abs ≤ M ∧ b.abs ≤ M ∧ c.abs ≤ M := by
    have := Rat.abs_nonneg (x := a)
    have := Rat.abs_nonneg (x := b)
    have := Rat.abs_nonneg (x := c)
    grind
  obtain ⟨_, x, y, z, b⟩ := h
  have := row x
  have := row y
  have := row z
  match j with
  | 0 | 1 | 2 => simp [bounded, column]; grind
  | 3 => exact b

private theorem power_bound {X : Gen Rat} {M : Rat} (h : dominates X M) (j : Fin 4) (n : Nat) :
    bounded (column (positivePower X n) j) (M ^ (n + 1)) := by
  induction n with
  | zero => rw [Rat.pow_one]; exact first_bound h j
  | succ n ih =>
    have step : column (positivePower X (n + 1)) j =
        X.A.app (column (positivePower X n) j) := by
      match j with
      | 0 | 1 | 2 | 3 => rfl
    rw [step, Rat.pow_succ]
    have hm := Rat.pow_nonneg (n := n + 1) h.1
    exact ⟨row_bound h.2.1 ih hm, row_bound h.2.2.1 ih hm, row_bound h.2.2.2.1 ih hm⟩

private theorem ratio {M : Rat} {n : Nat} (hM : 0 ≤ M) (h : 2 * M ≤ (n + 1 : Nat)) :
    2 * (Series.exp (n + 1) * M ^ (n + 1)) ≤ Series.exp n * M ^ n := by
  have := Rat.mul_le_mul_of_nonneg_right
    (Rat.mul_le_mul_of_nonneg_left h (weight_nonneg (n + 1))) (Rat.pow_nonneg (n := n) hM)
  have := weight_step n
  rw [Rat.pow_succ]
  grind

private theorem column_step (X : Gen Rat) (n : Nat) (j : Fin 4) :
    column (genExp X (n + 1)) j = (column (genExp X n) j).add
      ((column (positivePower X n) j).smul (Series.exp (n + 1))) := by
  match j with
  | 0 | 1 | 2 | 3 => rfl

private theorem add_term {w y x a b : Rat} (hy : y.abs ≤ a) (hx : x.abs ≤ b) (hw : 0 ≤ w)
    (hr : a ≤ w * b) : (y + w * x).abs ≤ 2 * (w * b) := by
  have := abs_add y (w * x)
  have := abs_mul w x
  have := Rat.mul_le_mul_of_nonneg_left hx hw
  rw [Rat.abs_of_nonneg hw] at *
  grind

/-- Twice the first omitted scalar majorant after including degree N. -/
def expBound (M : Rat) (N : Nat) : Rat := 2 * (Series.exp (N + 1) * M ^ (N + 1))

/-- Each entry changes by at most 2 M^(N+1)/(N+1)! for any finite continuation. -/
theorem genExp_tail {X : Gen Rat} {M : Rat} {N : Nat} (h : dominates X M)
    (hN : 2 * M ≤ (N + 2 : Nat)) (k : Nat) (j : Fin 4) :
    bounded ((column (genExp X (N + k)) j).sub (column (genExp X N) j)) (expBound M N) := by
  induction k generalizing N with
  | zero =>
    have hn := Rat.mul_nonneg (weight_nonneg (N + 1)) (Rat.pow_nonneg (n := N + 1) h.1)
    simp [bounded, V3.sub, expBound, Rat.sub_self]
    grind
  | succ k ih =>
    have next : 2 * M ≤ (↑(N + 1 + 2 : Nat) : Rat) :=
      Rat.le_trans hN (Rat.natCast_le_natCast.mpr (by omega))
    have hy := ih next
    have hx := power_bound h j N
    have hr : expBound M (N + 1) ≤ Series.exp (N + 1) * M ^ (N + 1) := ratio h.1 hN
    have hw := weight_nonneg (N + 1)
    rw [show N + (k + 1) = N + 1 + k by omega]
    have split (u : V3 Rat) : u.sub (column (genExp X N) j) =
        (u.sub (column (genExp X (N + 1)) j)).add
          ((column (positivePower X N) j).smul (Series.exp (N + 1))) := by
      rw [column_step]
      lin_ring
    rw [split]
    exact ⟨add_term hy.1 hx.1 hw hr, add_term hy.2.1 hx.2.1 hw hr, add_term hy.2.2 hx.2.2 hw hr⟩

end Liebe.Exp
