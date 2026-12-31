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

/-- Factorial series whose scalar majorant contracts by at least half after N terms. -/
private theorem factorial_tail (s p : Nat → V3 Rat) (m : Nat → Rat) {N : Nat}
    (step : ∀ n, s (n + 1) = (s n).add ((p n).smul (Series.exp (n + 1))))
    (power : ∀ n, bounded (p n) (m n))
    (halve : ∀ n, N ≤ n → 2 * (Series.exp (n + 2) * m (n + 1)) ≤ Series.exp (n + 1) * m n)
    (k : Nat) :
    bounded ((s (N + k)).sub (s N)) (2 * (Series.exp (N + 1) * m N)) := by
  induction k generalizing N with
  | zero =>
    have hn := Rat.mul_nonneg (weight_nonneg (N + 1)) (Rat.le_trans Rat.abs_nonneg (power N).1)
    simp [bounded, V3.sub, Rat.sub_self]
    grind
  | succ k ih =>
    have hy := ih (N := N + 1) (fun n h => halve n (by omega))
    have hx := power N
    have hr := halve N (Nat.le_refl _)
    have hw := weight_nonneg (N + 1)
    rw [show N + (k + 1) = N + 1 + k by omega]
    have split (u : V3 Rat) : u.sub (s N) =
        (u.sub (s (N + 1))).add ((p N).smul (Series.exp (N + 1))) := by
      rw [step]
      lin_ring
    rw [split]
    exact ⟨add_term hy.1 hx.1 hw hr, add_term hy.2.1 hx.2.1 hw hr, add_term hy.2.2 hx.2.2 hw hr⟩

/-- Twice the first omitted scalar majorant after including degree N. -/
def expBound (M : Rat) (N : Nat) : Rat := 2 * (Series.exp (N + 1) * M ^ (N + 1))

/-- Each entry changes by at most 2 M^(N+1)/(N+1)! for any finite continuation. -/
theorem genExp_tail {X : Gen Rat} {M : Rat} {N : Nat} (h : dominates X M)
    (hN : 2 * M ≤ (N + 2 : Nat)) (k : Nat) (j : Fin 4) :
    bounded ((column (genExp X (N + k)) j).sub (column (genExp X N) j)) (expBound M N) := by
  refine factorial_tail (fun n => column (genExp X n) j) (fun n => column (positivePower X n) j)
    (fun n => M ^ (n + 1)) (fun n => column_step X n j) (power_bound h j) ?_ k
  intro n hn
  exact ratio h.1 (Rat.le_trans hN (Rat.natCast_le_natCast.mpr (by omega)))

/-! ## Individual coefficients of W

The matrix bound alone cannot control the coefficients when K vanishes.
Replace each entry of the recurrence for (σI + K)ⁿ by a magnitude bound. -/

private def wMajorant (M : Rat) : Nat → KPoly Rat
  | 0 => ⟨1, 0, 0⟩
  | n + 1 =>
    let a := wMajorant M n
    ⟨M * a.p, a.p + M * a.q + M * M * a.r, a.q + M * a.r⟩

private theorem product_bound {a b A B : Rat} (ha : a.abs ≤ A) (hb : b.abs ≤ B) :
    (a * b).abs ≤ A * B :=
  Rat.le_trans (abs_mul _ _) (Rat.le_trans (Rat.mul_le_mul_of_nonneg_right ha Rat.abs_nonneg)
    (Rat.mul_le_mul_of_nonneg_left hb (Rat.le_trans Rat.abs_nonneg ha)))

private theorem w_power_bound {σ θ M : Rat} (hs : σ.abs ≤ M) (ht : θ.abs ≤ M) (n : Nat) :
    let k := kpow (θ * θ) σ n
    let a := wMajorant M n
    k.p.abs ≤ a.p ∧ k.q.abs ≤ a.q ∧ k.r.abs ≤ a.r := by
  induction n with
  | zero => simp only [kpow, wMajorant]; decide +kernel
  | succ n ih =>
    obtain ⟨hp, hq, hr⟩ := ih
    let k := kpow (θ * θ) σ n
    have := product_bound hp hs
    have := product_bound hq hs
    have := product_bound hr hs
    have := product_bound (product_bound ht ht) hr
    have := abs_add k.p (k.q * σ)
    have := abs_add (k.p + k.q * σ) (-(θ * θ * k.r))
    have := abs_add k.q (k.r * σ)
    simp only [kpow, wMajorant, KPoly.mul, Rat.mul_one, Rat.mul_zero, Rat.zero_add,
      Rat.abs_neg] at *
    grind

private def wMass (M : Rat) (n : Nat) : Rat :=
  let a := wMajorant M n
  a.p + a.q + a.r

/-- Majorant of each coefficient of (σI + K)ⁿ/(n+1)!. -/
def wSize (M : Rat) (n : Nat) : Rat := Series.exp (n + 1) * wMass M n

private theorem majorant_nonneg {M : Rat} (hM : 1 ≤ M) (n : Nat) :
    let a := wMajorant M n
    0 ≤ a.p ∧ 0 ≤ a.q ∧ 0 ≤ a.r := by
  have hz : (0 : Rat).abs ≤ M := by rw [Rat.abs_zero]; grind
  obtain ⟨hp, hq, hr⟩ := w_power_bound hz hz n
  exact ⟨Rat.le_trans Rat.abs_nonneg hp, Rat.le_trans Rat.abs_nonneg hq, Rat.le_trans Rat.abs_nonneg hr⟩

/-- The three column sums are M+1, M+1 and M²+M. The factorial supplies n+2. -/
theorem wSize_ratio {M : Rat} {n : Nat} (hM : 1 ≤ M) (h : 2 * (M * M + M) ≤ (n + 2 : Nat)) :
    2 * wSize M (n + 1) ≤ wSize M n := by
  obtain ⟨hp, hq, hr⟩ := majorant_nonneg hM n
  have hs : 0 ≤ wMass M n := Rat.add_nonneg (Rat.add_nonneg hp hq) hr
  have step : wMass M (n + 1) ≤ (M * M + M) * wMass M n := by
    have hm : 1 ≤ M * M := by
      have := Rat.mul_le_mul_of_nonneg_right hM (show 0 ≤ M by grind)
      grind
    have := Rat.mul_le_mul_of_nonneg_right hm (Rat.add_nonneg hp hq)
    simp only [wMass, wMajorant]
    grind
  have := Rat.mul_le_mul_of_nonneg_left step (weight_nonneg (n + 2))
  have := Rat.mul_le_mul_of_nonneg_right
    (Rat.mul_le_mul_of_nonneg_left h (weight_nonneg (n + 2))) hs
  unfold wSize
  rw [← weight_step (n + 1)]
  grind

/-- The three coefficients in the basis I, K, K². -/
def wVector (σ θ : Rat) (n : Nat) : V3 Rat :=
  let (a, b, c) := wCoeffs σ (θ * θ) n
  ⟨a, b, c⟩

private def wPower (σ θ : Rat) (n : Nat) : V3 Rat :=
  let p := kpow (θ * θ) σ n
  ⟨p.p, p.q, p.r⟩

private theorem w_step (σ θ : Rat) (n : Nat) :
    wVector σ θ (n + 1) = (wVector σ θ n).add ((wPower σ θ n).smul (Series.exp (n + 1))) := by
  simp [wVector, wPower, wCoeffs, List.range_succ, V3.add, V3.smul, Series.exp]

/-- After N terms of W, twice the first omitted majorant bounds the change in
each of A, B and C for every finite continuation of the series. -/
theorem wCoeffs_tail {M σ θ : Rat} {N : Nat} (hM : 1 ≤ M) (hs : σ.abs ≤ M) (ht : θ.abs ≤ M)
    (hN : 2 * (M * M + M) ≤ (N + 2 : Nat)) (k : Nat) :
    bounded ((wVector σ θ (N + k)).sub (wVector σ θ N)) (2 * wSize M N) := by
  refine factorial_tail (wVector σ θ) (wPower σ θ) (wMass M) (w_step σ θ) ?_ ?_ k
  · intro n
    obtain ⟨hp, hq, hr⟩ := majorant_nonneg hM n
    have := w_power_bound hs ht n
    simp only [bounded, wMass, wPower]
    grind
  · intro n hn
    exact wSize_ratio hM (Rat.le_trans hN (Rat.natCast_le_natCast.mpr (by omega)))

end Liebe.Exp
