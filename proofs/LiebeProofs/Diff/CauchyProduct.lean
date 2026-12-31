import LiebeProofs.Diff.Limits

/-! # Absolute convergence and evaluation of the formal Cauchy product

We work with rational sequences of terms. For a power series f at x these
are f n · xⁿ. In the product of two partial sums the terms of total degree
less than n form a triangle. It contains the square of side ⌊n/2⌋, so the
absolute mass omitted from the larger square tends to zero. -/

namespace Liebe.Series

def sumTo (u : PS) (n : Nat) : Rat :=
  (List.range n).foldl (fun s i => s + u i) 0

def mass (u : PS) : Nat → Rat := sumTo (fun i => (u i).abs)

/-- Bounded partial sums of absolute values. -/
def Absolute (u : PS) : Prop := ∃ C, ∀ n, mass u n ≤ C

/-- The difference of two sequences tends to zero. -/
def Equivalent (u v : PS) : Prop :=
  ∀ ε : Rat, 0 < ε → ∃ N, ∀ n, N ≤ n → (u n - v n).abs ≤ ε

theorem abs_le {a b : Rat} : a.abs ≤ b ↔ -b ≤ a ∧ a ≤ b := by
  unfold Rat.abs
  split <;> grind

theorem abs_mul (a b : Rat) : (a * b).abs = a.abs * b.abs := by
  rcases Rat.le_total (a := 0) (b := a) with ha | ha <;>
    rcases Rat.le_total (a := 0) (b := b) with hb | hb
  · rw [Rat.abs_of_nonneg (Rat.mul_nonneg ha hb), Rat.abs_of_nonneg ha, Rat.abs_of_nonneg hb]
  · have := Rat.mul_le_mul_of_nonneg_left hb ha
    rw [Rat.abs_of_nonpos (by grind), Rat.abs_of_nonneg ha, Rat.abs_of_nonpos hb]
    grind
  · have := Rat.mul_le_mul_of_nonneg_right ha hb
    rw [Rat.abs_of_nonpos (by grind), Rat.abs_of_nonpos ha, Rat.abs_of_nonneg hb]
    grind
  · have := Rat.mul_nonneg (Rat.neg_le_neg ha) (Rat.neg_le_neg hb)
    rw [Rat.abs_of_nonneg (by grind), Rat.abs_of_nonpos ha, Rat.abs_of_nonpos hb]
    grind

theorem abs_add_le (a b : Rat) : (a + b).abs ≤ a.abs + b.abs := by
  have := abs_le.mp (Rat.le_refl (a := a.abs))
  have := abs_le.mp (Rat.le_refl (a := b.abs))
  exact abs_le.mpr (by grind)

theorem sumTo_next (u : PS) (n : Nat) : sumTo u (n + 1) = sumTo u n + u n := by
  simp [sumTo, List.range_succ]

theorem sumTo_head (u : PS) (n : Nat) :
    sumTo u (n + 1) = u 0 + sumTo (fun i => u (i + 1)) n := by
  induction n with
  | zero => simp [sumTo, Rat.zero_add, Rat.add_zero]
  | succ n ih => rw [sumTo_next, ih, sumTo_next _ n]; grind

theorem sumTo_le {u v : PS} {n : Nat} (h : ∀ i, i < n → u i ≤ v i) :
    sumTo u n ≤ sumTo v n := by
  induction n with
  | zero => exact Rat.le_refl
  | succ n ih =>
    rw [sumTo_next, sumTo_next]
    have := h n (by omega)
    have := ih fun i hi => h i (by omega)
    grind

theorem sumTo_sub (u v : PS) (n : Nat) :
    sumTo (fun i => u i - v i) n = sumTo u n - sumTo v n := by
  induction n with
  | zero => exact Rat.sub_self.symm
  | succ n ih => rw [sumTo_next, ih, sumTo_next u, sumTo_next v]; grind

theorem sumTo_scale (a : Rat) (u : PS) (n : Nat) :
    sumTo (fun i => a * u i) n = a * sumTo u n := by
  induction n with
  | zero => exact (Rat.mul_zero _).symm
  | succ n ih => rw [sumTo_next, ih, sumTo_next u]; grind

theorem mass_mono (u : PS) {n m : Nat} (h : n ≤ m) :
    (sumTo u m - sumTo u n).abs ≤ mass u m - mass u n := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
  clear h
  induction k with
  | zero => simp [Rat.sub_self]
  | succ k ih =>
    have := abs_add_le (sumTo u (n + k) - sumTo u n) (u (n + k))
    rw [← Nat.add_assoc, sumTo_next,
      show sumTo u (n + k) + u (n + k) - sumTo u n = sumTo u (n + k) - sumTo u n + u (n + k) by grind]
    unfold mass at *
    rw [sumTo_next]
    grind

theorem mass_le (u : PS) {n m : Nat} (h : n ≤ m) : mass u n ≤ mass u m := by
  have := Rat.le_trans Rat.abs_nonneg (mass_mono u h)
  grind

theorem mass_nonneg (u : PS) (n : Nat) : 0 ≤ mass u n :=
  mass_le u (Nat.zero_le n)

theorem sumTo_abs_le (u : PS) (n : Nat) : (sumTo u n).abs ≤ mass u n := by
  have := mass_mono u (Nat.zero_le n)
  rw [show sumTo u 0 = 0 from rfl, show mass u 0 = 0 from rfl] at this
  grind

/-- Some term of a bounded sequence is within ε of every larger value. -/
private theorem near_sup {u : PS} {C ε : Rat} (h : ∀ n, u n ≤ C) (he : 0 < ε) :
    ∃ N, ∀ n, u n ≤ u N + ε := by
  obtain ⟨m, hm⟩ := arch ((C - u 0) / ε)
  rw [Rat.div_lt_iff he] at hm
  apply Classical.byContradiction
  intro hn
  have step (k : Nat) : ∃ i, u 0 + (k : Rat) * ε ≤ u i := by
    induction k with
    | zero => exact ⟨0, by grind⟩
    | succ k ih =>
      obtain ⟨i, hi⟩ := ih
      obtain ⟨j, hj⟩ := Classical.not_forall.mp (fun g => hn ⟨i, g⟩)
      rw [Rat.natCast_add, Rat.natCast_ofNat]
      exact ⟨j, by grind⟩
  obtain ⟨i, hi⟩ := step m
  have := h i
  grind

theorem Absolute.cauchy {u : PS} (h : Absolute u) : Cauchy (sumTo u) := by
  intro ε he
  obtain ⟨C, hc⟩ := h
  obtain ⟨N, hn⟩ := near_sup hc he
  refine ⟨N, ?_⟩
  intro i j hi hj
  rcases Nat.le_total i j with hij | hji
  · have := (abs_le.mp (mass_mono u hij)).1
    have := mass_le u hi
    have := hn j
    grind
  · have := (abs_le.mp (mass_mono u hji)).2
    have := mass_le u hj
    have := hn i
    grind

/-- Split the triangle at its first row. -/
theorem sumTo_mul (u v : PS) (n : Nat) : sumTo (mul u v) (n + 1) =
    u 0 * sumTo v (n + 1) + sumTo (mul (fun i => u (i + 1)) v) n := by
  induction n with
  | zero => simp [sumTo, mul_const, Rat.zero_add, Rat.add_zero]
  | succ n ih =>
    rw [sumTo_next, ih, mul_head, sumTo_next v (n + 1), sumTo_next (mul _ _) n]
    grind

private def triangle (u v : PS) : Nat → Rat :=
  sumTo (mul (fun i => (u i).abs) (fun i => (v i).abs))

/-- The absolute mass of the product is bounded by the triangle of term magnitudes. -/
private theorem mass_triangle (u v : PS) (n : Nat) :
    mass (mul u v) n ≤ triangle u v n := by
  unfold mass triangle
  apply sumTo_le
  intro i _
  simpa only [mass, abs_mul, mul, sumTo] using sumTo_abs_le (fun j => u j * v (i - j)) (i + 1)

private theorem triangle_lower (u v : PS) {k l n : Nat} (h : k + l ≤ n) :
    mass u k * mass v l ≤ triangle u v n := by
  induction k generalizing u n with
  | zero =>
    rw [show mass u 0 = 0 from rfl, Rat.zero_mul]
    exact Rat.le_trans (mass_nonneg (mul u v) n) (mass_triangle u v n)
  | succ k ih =>
    cases n with
    | zero => omega
    | succ n =>
      have := Rat.mul_le_mul_of_nonneg_left (mass_le v (show l ≤ n + 1 by omega))
        (Rat.abs_nonneg (x := u 0))
      have := ih (fun i => u (i + 1)) (n := n) (by omega)
      unfold triangle mass at *
      rw [sumTo_head _ k, sumTo_mul]
      grind

private theorem triangle_error (u v : PS) {k n : Nat} (h : k ≤ n) :
    (sumTo u k * sumTo v n - sumTo (mul u v) k).abs ≤
      mass u k * mass v n - triangle u v k := by
  induction k generalizing u with
  | zero =>
    change ((0 : Rat) * _ - 0).abs ≤ (0 : Rat) * _ - 0
    simp [Rat.sub_self]
  | succ k ih =>
    let w (i : Nat) := u (i + 1)
    have step := ih w (by omega)
    have ht := Rat.mul_le_mul_of_nonneg_left (mass_mono v h) (Rat.abs_nonneg (x := u 0))
    rw [← abs_mul] at ht
    have eq : sumTo u (k + 1) * sumTo v n - sumTo (mul u v) (k + 1) =
        u 0 * (sumTo v n - sumTo v (k + 1)) + (sumTo w k * sumTo v n - sumTo (mul w v) k) := by
      rw [sumTo_head, sumTo_mul]
      unfold w
      grind
    rw [eq]
    apply Rat.le_trans (abs_add_le _ _)
    unfold w triangle mass at *
    rw [sumTo_head (fun i => (u i).abs) k, sumTo_mul]
    grind

theorem mass_mul (u v : PS) (n : Nat) : mass (mul u v) n ≤ mass u n * mass v n := by
  have := Rat.le_trans Rat.abs_nonneg (triangle_error u v (Nat.le_refl n))
  have := mass_triangle u v n
  grind

/-- For absolutely convergent inputs the triangular partial sum and the
product of partial sums have the same limit. -/
theorem Absolute.mul {u v : PS} (hu : Absolute u) (hv : Absolute v) :
    Absolute (mul u v) ∧ Equivalent (sumTo (mul u v)) (fun n => sumTo u n * sumTo v n) := by
  obtain ⟨a, ha⟩ := hu
  obtain ⟨b, hb⟩ := hv
  have h (n : Nat) : mass u n * mass v n ≤ a * b :=
    Rat.le_trans (Rat.mul_le_mul_of_nonneg_right (ha n) (mass_nonneg v n))
      (Rat.mul_le_mul_of_nonneg_left (hb n) (Rat.le_trans (mass_nonneg u n) (ha n)))
  refine ⟨⟨a * b, fun n => Rat.le_trans (mass_mul u v n) (h n)⟩, ?_⟩
  intro ε he
  obtain ⟨N, hn⟩ := near_sup h he
  refine ⟨2 * N, ?_⟩
  intro n hN
  rw [Rat.abs_sub_comm]
  have := triangle_lower u v (show N + N ≤ n by omega)
  have := hn n
  have := triangle_error u v (Nat.le_refl n)
  grind


theorem Cauchy.reindex {u : PS} (h : Cauchy u) {k : Nat → Nat} (hk : ∀ n, n ≤ k n) :
    Equivalent u (fun n => u (k n)) := by
  intro ε he
  obtain ⟨N, hn⟩ := h ε he
  refine ⟨N, ?_⟩
  intro n hN
  have := hn n (k n) hN (Nat.le_trans hN (hk n))
  have := hn (k n) n (Nat.le_trans hN (hk n)) hN
  exact abs_le.mpr (by grind)

theorem Equivalent.symm {u v : PS} (h : Equivalent u v) : Equivalent v u := by
  intro ε he
  obtain ⟨N, hn⟩ := h ε he
  exact ⟨N, fun n hN => by rw [Rat.abs_sub_comm]; exact hn n hN⟩

theorem Equivalent.trans {u v w : PS} (h : Equivalent u v) (g : Equivalent v w) :
    Equivalent u w := by
  intro ε he
  obtain ⟨N, hn⟩ := h (ε / 2) (by grind)
  obtain ⟨M, hm⟩ := g (ε / 2) (by grind)
  refine ⟨N + M, ?_⟩
  intro n hN
  have := abs_le.mp (hn n (by omega))
  have := abs_le.mp (hm n (by omega))
  exact abs_le.mpr (by grind)

theorem Equivalent.add {u v f g : PS} (h : Equivalent u v) (k : Equivalent f g) :
    Equivalent (fun n => u n + f n) (fun n => v n + g n) := by
  intro ε he
  obtain ⟨N, hn⟩ := h (ε / 2) (by grind)
  obtain ⟨M, hm⟩ := k (ε / 2) (by grind)
  refine ⟨N + M, ?_⟩
  intro n hN
  have := abs_le.mp (hn n (by omega))
  have := abs_le.mp (hm n (by omega))
  exact abs_le.mpr (by grind)

theorem Equivalent.scale {u v : PS} (h : Equivalent u v) (a : Rat) :
    Equivalent (fun n => a * u n) (fun n => a * v n) := by
  intro ε he
  by_cases ha : a = 0
  · subst a
    exact ⟨0, by intro n _; exact abs_le.mpr (by grind)⟩
  have pos := Rat.abs_pos_iff.mpr ha
  obtain ⟨N, hn⟩ := h (ε / a.abs) (Rat.mul_pos he (Rat.inv_pos.mpr pos))
  refine ⟨N, ?_⟩
  intro n hN
  rw [show a * u n - a * v n = a * (u n - v n) by grind, abs_mul, Rat.mul_comm]
  have := Rat.mul_le_mul_of_nonneg_right (hn n hN) (Rat.le_of_lt pos)
  rwa [Rat.div_mul_cancel (Rat.ne_of_gt pos)] at this

theorem Equivalent.limit_eq {u v : PS} (h : Equivalent u v) : limit u = limit v := by
  have incl {a b : PS} (g : Equivalent a b) (q : Rat) : limit a q → limit b q := by
    rintro ⟨r, N, hr, hn⟩
    obtain ⟨M, hm⟩ := g ((r - q) / 2) (by grind)
    refine ⟨(q + r) / 2, N + M, by grind, ?_⟩
    intro n hN
    have := hn n (by omega)
    have := abs_le.mp (hm n (by omega))
    grind
  exact funext fun q => propext ⟨incl h q, incl h.symm q⟩

/-- Terms of f at a rational argument, before summation. -/
def terms (f : PS) (x : Rat) : PS := fun n => f n * x ^ n

theorem terms_mul (f g : PS) (x : Rat) :
    terms (mul f g) x = mul (terms f x) (terms g x) := by
  have pow_add (i j : Nat) : x ^ (i + j) = x ^ i * x ^ j := by
    induction j with
    | zero => simp
    | succ j ih =>
      rw [← Nat.add_assoc, Rat.pow_succ, ih, Rat.pow_succ x j, Rat.mul_assoc]
  funext n
  change sumTo (fun i => f i * g (n - i)) (n + 1) * x ^ n = _
  rw [Rat.mul_comm, ← sumTo_scale]
  apply fold_eq
  intro s i hi
  rw [List.mem_range] at hi
  have h := pow_add i (n - i)
  rw [Nat.add_sub_of_le (by omega)] at h
  unfold terms
  grind

/-- Evaluation of the formal product agrees in the limit with multiplying
the two evaluations at the same truncation index. -/
theorem cauchy_product {f g : PS} {x : Rat} (hf : Absolute (terms f x))
    (hg : Absolute (terms g x)) :
    Absolute (terms (mul f g) x) ∧ Equivalent (fun n => partialSum (mul f g) n x)
      (fun n => partialSum f n x * partialSum g n x) := by
  change Absolute (terms (mul f g) x) ∧ Equivalent (sumTo (terms (mul f g) x)) _
  rw [terms_mul]
  exact hf.mul hg

end Liebe.Series
