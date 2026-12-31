import LiebeProofs.Diff.Coefficients

/-! # Limits of the rational oracle sums

Represent a real number by its strict lower Dedekind cut in the rationals. A
Cauchy sequence converges to the cut of its eventual strict lower bounds with
a positive margin. Closed rational enclosures pass to this cut. We prove the
Cauchy property for the factorial series, atan/r on [0,1], and (exp x − 1)/x
on [−1,1]. These results concern exact sums, before any floating-point rounding. -/

namespace Liebe.Series

/-- A nonempty proper downward-closed set with no greatest element. -/
structure Cut (L : Rat → Prop) : Prop where
  inhabited : ∃ q, L q
  proper : ∃ q, ¬ L q
  down : ∀ p q, p < q → L q → L p
  rounded : ∀ p, L p → ∃ q, p < q ∧ L q

/-- The inclusions (−∞, a) ⊆ L ⊆ (−∞, b) express a ≤ L ≤ b. -/
def Encloses (a b : Rat) (L : Rat → Prop) : Prop :=
  (∀ q, q < a → L q) ∧ (∀ q, L q → q < b)

/-- Below some rational lower bound on the entire tail. -/
def limit (u : Nat → Rat) (q : Rat) : Prop :=
  ∃ r N, q < r ∧ ∀ n, N ≤ n → r ≤ u n

def Cauchy (u : Nat → Rat) : Prop :=
  ∀ ε : Rat, 0 < ε → ∃ N, ∀ i j, N ≤ i → N ≤ j → u i ≤ u j + ε

/-- A limit exists, with the usual ε criterion in both directions. -/
structure TendsTo (u : Nat → Rat) (L : Rat → Prop) : Prop where
  cut : Cut L
  approx : ∀ ε : Rat, 0 < ε → ∃ N, ∀ n, N ≤ n → Encloses (u n - ε) (u n + ε) L

private theorem limit_bounds {u : Nat → Rat} {a b : Rat} {N : Nat}
    (h : ∀ n, N ≤ n → a ≤ u n ∧ u n ≤ b) : Encloses a b (limit u) := by
  constructor
  · intro q hq
    exact ⟨a, N, hq, fun n hn => (h n hn).1⟩
  · rintro q ⟨r, M, hr, hM⟩
    have h₁ := hM (N + M) (by omega)
    have h₂ := (h (N + M) (by omega)).2
    grind

theorem Cauchy.tendsTo {u : Nat → Rat} (h : Cauchy u) : TendsTo u (limit u) := by
  have approx (ε : Rat) (hε : 0 < ε) :
      ∃ N, ∀ n, N ≤ n → Encloses (u n - ε) (u n + ε) (limit u) := by
    obtain ⟨N, hN⟩ := h ε hε
    refine ⟨N, fun n hn => limit_bounds (N := N) ?_⟩
    intro m hm
    have := hN n m hn hm
    exact ⟨by grind, hN m n hm hn⟩
  refine ⟨?_, approx⟩
  obtain ⟨N, hN⟩ := approx 1 (by decide)
  obtain ⟨lo, hi⟩ := hN N (Nat.le_refl _)
  constructor
  · exact ⟨u N - 2, lo _ (by grind)⟩
  · exact ⟨u N + 1, fun hq => Rat.lt_irrefl (hi _ hq)⟩
  · rintro p q hp ⟨r, M, hr, hM⟩
    exact ⟨r, M, by grind, hM⟩
  · rintro p ⟨r, M, hr, hM⟩
    exact ⟨(p + r) / 2, by grind, r, M, by grind, hM⟩

/-- A single sufficiently narrow bound on all continuations gives the
two-index Cauchy estimate by comparing both sums to the same partial sum. -/
private theorem cauchy_of_tail {u : Nat → Rat}
    (h : ∀ ε : Rat, 0 < ε → ∃ N, ∀ k, -ε ≤ u (N + k) - u N ∧ u (N + k) - u N ≤ ε) :
    Cauchy u := by
  intro ε hε
  obtain ⟨N, hN⟩ := h (ε / 2) (by grind)
  refine ⟨N, ?_⟩
  intro i j hi hj
  have a := (hN (i - N)).2
  have b := (hN (j - N)).1
  rw [Nat.add_sub_of_le hi] at a
  rw [Nat.add_sub_of_le hj] at b
  grind

private theorem arch (x : Rat) : ∃ n : Nat, x < (n : Rat) := by
  refine ⟨x.floor.toNat + 1, ?_⟩
  rw [← Rat.intCast_natCast, ← Rat.floor_lt_iff]
  omega

/-- Repeated halving eventually makes a nonnegative bound smaller than ε. -/
private theorem contraction {u : Nat → Rat} {start : Nat} (hu : ∀ n, 0 ≤ u n)
    (h : ∀ n, start ≤ n → 2 * u (n + 1) ≤ u n) (ε : Rat) (hε : 0 < ε) :
    ∃ n, start ≤ n ∧ u n ≤ ε := by
  obtain ⟨N, hN⟩ := arch (u start / ε)
  rw [Rat.div_lt_iff hε] at hN
  apply Classical.byContradiction
  intro hn
  have bound (n : Nat) : u (start + n) + (n : Rat) * ε ≤ u start := by
    induction n with
    | zero => simp [Rat.add_zero]
    | succ n ih =>
      have gt : ε < u (start + n + 1) :=
        Rat.not_le.mp (fun g => hn ⟨start + n + 1, by omega, g⟩)
      have := h (start + n) (by omega)
      rw [Rat.natCast_add, Rat.natCast_ofNat]
      grind
  have := bound N
  have := hu (start + N)
  grind

private theorem geometric_cauchy {u r : Nat → Rat} {start : Nat}
    (nonneg : ∀ n, 0 ≤ r n)
    (step : ∀ n, -r n ≤ u (n + 1) - u n ∧ u (n + 1) - u n ≤ r n)
    (ratio : ∀ n, start ≤ n → 2 * r (n + 1) ≤ r n) : Cauchy u := by
  have tail (n k : Nat) (hn : start ≤ n) :
      -(2 * r n) ≤ u (n + k) - u n ∧ u (n + k) - u n ≤ 2 * r n := by
    induction k generalizing n with
    | zero => have := nonneg n; grind
    | succ k ih =>
      rw [show n + (k + 1) = n + 1 + k by omega]
      have := ih (n + 1) (by omega)
      have := step n
      have := ratio n hn
      grind
  apply cauchy_of_tail
  intro ε hε
  obtain ⟨N, hN, small⟩ := contraction nonneg ratio (ε / 2) (by grind)
  exact ⟨N, fun k => by have := tail N k hN; grind⟩

private theorem fact_pos (n : Nat) : 0 < (factorial n : Rat) := by
  apply Rat.natCast_pos.mpr
  induction n with
  | zero => decide
  | succ n ih => exact Nat.mul_pos (Nat.succ_pos n) ih

private theorem weight_pos (a d : Nat) : 0 ≤ (a : Rat) / factorial d := by
  apply Rat.le_of_mul_le_mul_right _ (fact_pos d)
  rw [Rat.zero_mul, Rat.div_mul_cancel (Rat.ne_of_gt (fact_pos d))]
  exact Rat.natCast_nonneg

/-- For a fixed r ≥ 0 the ratio is eventually at most 1/2. The factor
(2n+s+2)(2n+s+1) exceeds 4r as soon as n ≥ max(1,r). -/
private theorem factorial_ratio (s : Nat) (w : Nat → Nat)
    (growth : ∀ n, w (n + 1) ≤ 2 * w n) (r : Rat) (hr : 0 ≤ r) (n : Nat)
    (hn : 1 ≤ n) (h : r ≤ n) :
    2 * ((w (n + 1) : Rat) / factorial (2 * (n + 1) + s) * r ^ (n + 1)) ≤
      (w n : Rat) / factorial (2 * n + s) * r ^ n := by
  let d := 2 * n + s
  have hw := Rat.natCast_le_natCast.mpr (growth n)
  rw [Rat.natCast_mul, Rat.natCast_ofNat] at hw
  have hw' : 2 * (w (n + 1) : Rat) * r ≤ 4 * (n : Rat) * w n := by
    have := Rat.mul_le_mul_of_nonneg_right hw hr
    have := Rat.mul_le_mul_of_nonneg_right h (Rat.natCast_nonneg (a := w n))
    grind
  have hd : 4 * n * factorial d ≤ factorial (d + 2) := by
    rw [factorial, factorial, ← Nat.mul_assoc]
    exact Nat.mul_le_mul_right _ (Nat.mul_le_mul (by omega) (by omega))
  have hb := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.mpr hd) (weight_pos (w n) d)
  rw [Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_ofNat, Rat.mul_assoc,
    Rat.mul_comm (factorial d : Rat), Rat.div_mul_cancel (Rat.ne_of_gt (fact_pos d))] at hb
  have hden := Rat.mul_le_mul_of_nonneg_right (Rat.le_trans hw' hb) (Rat.pow_nonneg (n := n) hr)
  have hdiv := @Rat.div_mul_cancel (w (n + 1)) (factorial (d + 2))
    (Rat.ne_of_gt (fact_pos (d + 2)))
  rw [Rat.pow_succ, show 2 * (n + 1) + s = d + 2 by omega]
  apply Rat.le_of_mul_le_mul_right _ (fact_pos (d + 2))
  grind

/-- The series converges for every squared radius r, independently of the
radius chosen for the sharper alternating remainder estimate. -/
theorem factorial_cauchy (s : Nat) (w : Nat → Nat) (growth : ∀ n, w (n + 1) ≤ 2 * w n)
    (r : Rat) (hr : 0 ≤ r) :
    Cauchy (fun n => partialSum (factorialTerm s w) n r) := by
  let a (n : Nat) := (w n : Rat) / factorial (2 * n + s) * r ^ n
  have nonneg (n : Nat) : 0 ≤ a n := Rat.mul_nonneg (weight_pos _ _) (Rat.pow_nonneg hr)
  obtain ⟨N, hN⟩ := arch r
  apply geometric_cauchy (start := N + 1) nonneg
  · intro n
    simp only [partialSum, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
    have := nonneg n
    unfold a at this ⊢
    unfold factorialTerm altSign
    split <;> grind
  · intro n hn
    exact factorial_ratio s w growth r hr n (by omega)
      (Rat.le_trans (Rat.le_of_lt hN) (Rat.natCast_le_natCast.mpr (by omega)))

theorem factorial_limit (s : Nat) (w : Nat → Nat) (growth : ∀ n, w (n + 1) ≤ 2 * w n)
    (x : Rat) :
    let u := fun n => evenPartialSum (factorialTerm s w) n x
    TendsTo u (limit u) := by
  have pos : 0 ≤ x ^ 2 := by
    rcases Rat.le_total (a := 0) (b := x) with h | h
    · exact Rat.pow_nonneg h
    · have := Rat.mul_nonneg (Rat.neg_le_neg h) (Rat.neg_le_neg h)
      grind
  simpa only [even_partial_sq] using (factorial_cauchy s w growth _ pos).tendsTo

/-- Every alternating enclosure with even truncation index contains the
limiting cut. The supplied convergence proof ensures it is a real cut. -/
theorem EvenTail.enclosure {t : PS} {R x : Rat} {N : Nat} (h : EvenTail t R)
    (hx : 0 ≤ x) (hr : x ^ 2 ≤ R) (hN : 4 ≤ N) (even : N % 2 = 0)
    (conv : TendsTo (fun n => evenPartialSum t n x) (limit (fun n => evenPartialSum t n x))) :
    let u := fun n => evenPartialSum t n x
    Cut (limit u) ∧ Encloses (u N) (u N + t N * x ^ (2 * N)) (limit u) := by
  refine ⟨conv.cut, limit_bounds (N := N) ?_⟩
  intro n hn
  have ht := h x N (n - N) hx hr hN
  simp only [Nat.add_sub_of_le hn, altSign, even, ↓reduceIte] at ht
  grind

/-- `atan r / r` also converges at r = 1. The alternating estimate uses
the bound r²ⁿ/(2n+1) ≤ 1/(2n+1), which needs no geometric ratio. -/
theorem atan_limit (r : Rat) (hr : 0 ≤ r) (hr₁ : r ^ 2 ≤ 1) :
    let u := fun n => evenPartialSum atanOverRTerm n r
    TendsTo u (limit u) := by
  apply Cauchy.tendsTo
  apply cauchy_of_tail
  intro ε hε
  obtain ⟨m, hm⟩ := arch (1 / ε)
  let N := m + 4
  have hdiv : 1 / ((2 * N + 1 : Nat) : Rat) < ε := by
    rw [Rat.div_lt_iff (Rat.natCast_pos.mpr (Nat.succ_pos _)), Rat.mul_comm]
    rw [← Rat.div_lt_iff hε]
    have := Rat.natCast_le_natCast.mpr (show m ≤ 2 * N + 1 by omega)
    grind
  have hpow (n : Nat) : r ^ (2 * n) ≤ 1 := by
    induction n with
    | zero => simp
    | succ n ih =>
      have := Rat.mul_le_mul_of_nonneg_right ih (Rat.pow_nonneg (n := 2) hr)
      rw [show 2 * (n + 1) = 2 * n + 2 by omega, Rat.pow_succ, Rat.pow_succ]
      grind
  have small := Rat.mul_le_mul_of_nonneg_right (Rat.le_of_lt hdiv)
    (Rat.pow_nonneg (n := 2 * N) hr)
  have := Rat.mul_le_mul_of_nonneg_left (hpow N) (Rat.le_of_lt hε)
  refine ⟨N, ?_⟩
  intro k
  have ht := atan_tail r N k hr hr₁ (by omega)
  simp only [atanOverRTerm, altSign] at ht
  split at ht <;> grind

/-- Endpoints of `evenEnclosure` for the factorial family on its original domain. -/
theorem factorial_enclosure (s : Nat) (w : Nat → Nat) (growth : ∀ n, w (n + 1) ≤ 2 * w n)
    {x : Rat} {N : Nat} (hx : 0 ≤ x) (hr : x ^ 2 ≤ 9) (hN : 4 ≤ N) (even : N % 2 = 0) :
    let u := fun n => evenPartialSum (factorialTerm s w) n x
    Cut (limit u) ∧ Encloses (u N) (u N + factorialTerm s w N * x ^ (2 * N)) (limit u) :=
  (factorial_tail s w growth).enclosure hx hr hN even (factorial_limit s w growth x)

/-- Endpoints of `evenEnclosure` for the arctangent family. -/
theorem atan_enclosure {r : Rat} {N : Nat} (hr : 0 ≤ r) (hr₁ : r ^ 2 ≤ 1)
    (hN : 4 ≤ N) (even : N % 2 = 0) :
    let u := fun n => evenPartialSum atanOverRTerm n r
    Cut (limit u) ∧ Encloses (u N) (u N + atanOverRTerm N * r ^ (2 * N)) (limit u) :=
  atan_tail.enclosure hr hr₁ hN even (atan_limit r hr hr₁)

/-- The exponential enclosure is symmetric for either sign of x. -/
theorem exp_limit (x : Rat) (hx : x.abs ≤ 1) (N : Nat) :
    let u := fun n => partialSum expM1OverXTerm n x
    let rad := 2 * (expM1OverXTerm N * x.abs ^ N)
    TendsTo u (limit u) ∧ Encloses (u N - rad) (u N + rad) (limit u) := by
  constructor
  · apply Cauchy.tendsTo
    apply cauchy_of_tail
    intro ε hε
    let a (n : Nat) := expM1OverXTerm n * x.abs ^ n
    have nonneg (n : Nat) : 0 ≤ a n :=
      Rat.mul_nonneg (weight_pos 1 _) (Rat.pow_nonneg Rat.abs_nonneg)
    have ratio (n : Nat) (_ : 0 ≤ n) : 2 * a (n + 1) ≤ a n :=
      exp_term_ratio x.abs n Rat.abs_nonneg hx
    obtain ⟨n, _, small⟩ := contraction nonneg ratio (ε / 2) (by grind)
    refine ⟨n, ?_⟩
    intro k
    have := exp_tail x n k hx
    unfold a at small
    grind
  · apply limit_bounds (N := N)
    intro n hn
    have h := exp_tail x N (n - N) hx
    rw [Nat.add_sub_of_le hn] at h
    grind

/-- For A ≥ 0 and B > 0, q < A/(4 B) iff there is a positive rational
upper bound d on B with q (4 d) < A. This defines division directly on cuts. -/
def quarterRatio (A B : Rat → Prop) (q : Rat) : Prop :=
  ∃ d : Rat, 0 < d ∧ ¬ B d ∧ A (q * (4 * d))

private theorem ordered {A : Rat → Prop} {a b : Rat} (h : Encloses a b A) : a ≤ b := by
  exact Rat.not_lt.mp fun hba => Rat.lt_irrefl (h.2 b (h.1 b hba))

private theorem ratio_bounds {A B : Rat → Prop} {a b c d : Rat}
    (hA : Cut A) (h : Encloses a b A) (g : Encloses c d B) (ha : 0 ≤ a) (hc : 0 < c) :
    Cut (quarterRatio A B) ∧ Encloses (a / (4 * d)) (b / (4 * c)) (quarterRatio A B) := by
  have hd := ordered g
  have hb := ordered h
  have lo (q : Rat) (hq : q < a / (4 * d)) : quarterRatio A B q :=
    ⟨d, by grind, fun hd' => Rat.lt_irrefl (g.2 d hd'),
      h.1 _ ((Rat.lt_div_iff (by grind)).mp hq)⟩
  have hi (q : Rat) (hq : quarterRatio A B q) : q < b / (4 * c) := by
    obtain ⟨e, he, hB, hq⟩ := hq
    have ce := Rat.not_lt.mp (fun lt => hB (g.1 e lt))
    have := h.2 _ hq
    rw [Rat.lt_div_iff (by grind)]
    rcases Rat.le_total (a := 0) (b := q) with hn | hn
    · have := Rat.mul_le_mul_of_nonneg_left ce hn
      grind
    · by_cases heq : q = 0
      · simpa only [heq, Rat.zero_mul] using this
      · have := Rat.mul_lt_mul_of_pos_right (Rat.lt_of_le_of_ne hn heq) hc
        grind
  refine ⟨?_, lo, hi⟩
  constructor
  · exact ⟨a / (4 * d) - 1, lo _ (by grind)⟩
  · exact ⟨b / (4 * c), fun hq => Rat.lt_irrefl (hi _ hq)⟩
  · rintro p q hpq ⟨e, he, hB, hq⟩
    exact ⟨e, he, hB, hA.down _ _ (Rat.mul_lt_mul_of_pos_right hpq (by grind)) hq⟩
  · rintro p ⟨e, he, hB, hp⟩
    obtain ⟨r, hpr, hr⟩ := hA.rounded _ hp
    refine ⟨r / (4 * e), (Rat.lt_div_iff (by grind)).mpr hpr, e, he, hB, ?_⟩
    rw [Rat.div_mul_cancel (by grind)]
    exact hr

/-- The quotient used by `gammaEnclosure`, evaluated at z = θ/2 by taking
the limits of the two series separately. -/
def gammaValue (z : Rat) : Rat → Prop :=
  quarterRatio (limit fun n => evenPartialSum sinMinusCosTerm n z)
    (limit fun n => evenPartialSum sincTerm n z)

/-- The bounds computed by `gammaEnclosure` contain the ratio of the two
limiting cuts, including at z = 0. The premises are the oracle's domain and
sign checks and the two alternating-tail theorems at the selected radius. -/
theorem gamma_limit {z R : Rat} {N : Nat} (hz : 0 ≤ z) (hr : z ^ 2 ≤ R)
    (hN : 4 ≤ N) (even : N % 2 = 0)
    (hA : EvenTail sinMinusCosTerm R) (hB : EvenTail sincTerm R)
    (ha : 0 ≤ evenPartialSum sinMinusCosTerm N z) (hb : 0 < evenPartialSum sincTerm N z) :
    let a := evenPartialSum sinMinusCosTerm N z
    let b := evenPartialSum sincTerm N z
    Cut (gammaValue z) ∧ Encloses (a / (4 * (b + sincTerm N * z ^ (2 * N))))
      ((a + sinMinusCosTerm N * z ^ (2 * N)) / (4 * b)) (gammaValue z) := by
  have A := hA.enclosure hz hr hN even
    (factorial_limit 3 (fun n => 2 * n + 2) (by intro n; omega) z)
  have B := hB.enclosure hz hr hN even
    (factorial_limit 1 (fun _ => 1) (by intro n; omega) z)
  exact ratio_bounds A.1 A.2 B.2 ha hb

/-- Both bounds coincide at the removable singularity. -/
theorem gamma_zero : gammaValue 0 = (fun q => q < 1/12) := by
  have h := gamma_limit (z := 0) (R := 9) (N := 4) (by decide +kernel)
    (by decide +kernel) (by decide) (by decide)
    (factorial_tail 3 (fun n => 2 * n + 2) (by intro n; omega))
    (factorial_tail 1 (fun _ => 1) (by intro n; omega)) (by decide +kernel) (by decide +kernel)
  have exact_bounds : Encloses (1/12) (1/12) (gammaValue 0) := by
    have lo : evenPartialSum sinMinusCosTerm 4 0 /
        (4 * (evenPartialSum sincTerm 4 0 + sincTerm 4 * 0 ^ (2 * 4))) = 1/12 := by
      decide +kernel
    have hi : (evenPartialSum sinMinusCosTerm 4 0 + sinMinusCosTerm 4 * 0 ^ (2 * 4)) /
        (4 * evenPartialSum sincTerm 4 0) = 1/12 := by decide +kernel
    simpa only [lo, hi] using h.2
  funext q
  exact propext ⟨exact_bounds.2 q, exact_bounds.1 q⟩

end Liebe.Series
