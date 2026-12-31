import LiebeProofs.Diff.CauchyProduct
import LiebeProofs.Diff.Trigonometry

/-! # Convergence of the inverse SO(3) Jacobian coefficient

At z = θ/2, z² ≤ 3, the nonconstant terms of sinc z have total absolute
mass at most 2/3. The identity defining γ thus bounds its absolute partial
sums. The Cauchy product theorem identifies the limit with the quotient
used by the oracle, including at zero. -/

namespace Liebe.Series

theorem terms_half (f : PS) (θ : Rat) :
    terms (half f) θ = terms f (θ / 2) := by
  have powers (n : Nat) : (θ / 2) ^ n = θ ^ n / 2 ^ n := by
    induction n with
    | zero => simp; decide +kernel
    | succ n ih =>
      rw [Rat.pow_succ, ih, Rat.pow_succ, Rat.pow_succ (2 : Rat)]
      simp only [Rat.div_def, Rat.inv_mul_rev]
      grind
  funext n
  rw [terms, terms, half, powers]
  simp only [Rat.div_def]
  grind

theorem partial_even (f : PS) (θ : Rat) (n : Nat) :
    sumTo (terms (evenSeries f) θ) (2 * n) = evenPartialSum f n θ := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [show 2 * (n + 1) = 2 * n + 1 + 1 by omega, sumTo_next, sumTo_next _ (2 * n), ih]
    simp [terms, evenSeries_even, evenSeries_odd, evenPartialSum, List.range_succ, Rat.add_zero]

/-- The two half-angle series have a common factorial denominator after
multiplication of the numerator coefficient by 2n+3. -/
private theorem sinc_pair (n : Nat) :
    ((2 * n + 3 : Nat) : Rat) * sinMinusCosTerm n = sincTerm n ∧
    (((2 * n + 3) * (2 * n + 2) : Nat) : Rat) * sincTerm (n + 1) = -sincTerm n := by
  have p := inv_factorial_succ (2 * n + 2)
  have q := inv_factorial_succ (2 * n + 1)
  have h : (((2 * n + 3) * (2 * n + 2) : Nat) : Rat) * (1 / factorial (2 * n + 3)) =
      1 / (factorial (2 * n + 1) : Rat) := by
    rw [Rat.natCast_mul, Rat.mul_comm (↑(2 * n + 3 : Nat)), Rat.mul_assoc, p, q]
  simp only [sincTerm, sinMinusCosTerm, factorialTerm, altSign_succ,
    show 2 * (n + 1) + 1 = 2 * n + 3 by omega, Rat.natCast_mul, Rat.natCast_ofNat,
    Rat.div_def] at h ⊢
  grind

private def numerator (z : Rat) := terms (evenSeries sinMinusCosTerm) z
private def denominator (z : Rat) := terms (evenSeries sincTerm) z

private theorem denominator_one (z : Rat) : denominator z 0 = 1 := by
  simp [denominator, terms]
  decide +kernel

private theorem numerator_term (z : Rat) (i : Nat) :
    3 * (numerator z i).abs ≤ (denominator z i).abs := by
  obtain ⟨n, rfl | rfl⟩ : ∃ n, i = 2 * n ∨ i = 2 * n + 1 := ⟨i / 2, by omega⟩
  · have h : 3 ≤ ((2 * n + 3 : Nat) : Rat) := Rat.natCast_le_natCast.mpr (show 3 ≤ 2 * n + 3 by omega)
    simp only [numerator, denominator, terms, evenSeries_even, ← (sinc_pair n).1,
      Rat.mul_assoc, abs_mul, Rat.abs_of_nonneg Rat.natCast_nonneg]
    exact Rat.mul_le_mul_of_nonneg_right h (Rat.mul_nonneg Rat.abs_nonneg Rat.abs_nonneg)
  · simp [numerator, denominator, terms, evenSeries_odd]

private theorem square_nonneg (z : Rat) : 0 ≤ z ^ 2 := by
  have := Rat.mul_nonneg (Rat.abs_nonneg (x := z)) (Rat.abs_nonneg (x := z))
  unfold Rat.abs at this
  split at this <;> grind

private theorem denominator_step {z : Rat} (hz : z ^ 2 ≤ 3) (i : Nat) (hi : 1 ≤ i) :
    4 * (denominator z (i + 2)).abs ≤ (denominator z i).abs := by
  obtain ⟨n, rfl | rfl⟩ : ∃ n, i = 2 * n ∨ i = 2 * n + 1 := ⟨i / 2, by omega⟩
  · let d := (2 * n + 3) * (2 * n + 2)
    have hd : 12 ≤ (d : Rat) :=
      Rat.natCast_le_natCast.mpr (Nat.mul_le_mul (by omega : 3 ≤ 2 * n + 3) (by omega : 4 ≤ 2 * n + 2))
    have h : (d : Rat) * denominator z (2 * n + 2) = -(denominator z (2 * n)) * z ^ 2 := by
      simp only [denominator, terms, show 2 * n + 2 = 2 * (n + 1) by omega, evenSeries_even]
      rw [← Rat.mul_assoc, (sinc_pair n).2, show 2 * (n + 1) = 2 * n + 2 by omega,
        Rat.pow_succ, Rat.pow_succ]
      grind
    have he := congrArg Rat.abs h
    rw [abs_mul, abs_mul, Rat.abs_neg, Rat.abs_of_nonneg Rat.natCast_nonneg,
      Rat.abs_of_nonneg (square_nonneg z)] at he
    have := Rat.mul_le_mul_of_nonneg_right hd (Rat.abs_nonneg (x := denominator z (2 * n + 2)))
    have := Rat.mul_le_mul_of_nonneg_left hz (Rat.abs_nonneg (x := denominator z (2 * n)))
    grind
  · simp [denominator, terms, show 2 * n + 1 + 2 = 2 * (n + 1) + 1 by omega, evenSeries_odd]

/-- The first correction is at most 1/2 and subsequent even terms
contract by a factor of at least four. -/
private theorem denominator_mass {z : Rat} (hz : z ^ 2 ≤ 3) (n : Nat) :
    mass (denominator z) n ≤ 5/3 := by
  let b := denominator z
  have bound (k : Nat) :
      3 * mass b (k + 1) + 4 * ((b (k + 1)).abs + (b (k + 2)).abs) ≤ 5 := by
    induction k with
    | zero =>
      have hb : b 0 = 1 := denominator_one z
      have h₁ : b 1 = 0 := by simp [b, denominator, terms, evenSeries]
      have h₂ : b 2 = -(1/6) * z ^ 2 := by
        apply congrArg (fun r : Rat => r * z ^ 2)
        decide +kernel
      have := square_nonneg z
      rw [mass, sumTo_next, show sumTo (fun i => (b i).abs) 0 = 0 from rfl,
        hb, h₁, h₂, Rat.abs_zero, Rat.abs_of_nonneg (by decide : (0 : Rat) ≤ 1)]
      have := abs_le.mpr (show -(1/2) ≤ -(1/6) * z ^ 2 ∧ -(1/6) * z ^ 2 ≤ 1/2 by grind)
      grind
    | succ k ih =>
      have h : 4 * (b (k + 3)).abs ≤ (b (k + 1)).abs := denominator_step hz _ (by omega)
      unfold mass at *
      rw [sumTo_next]
      grind
  have := bound n
  have := mass_le b (Nat.le_succ n)
  have := Rat.abs_nonneg (x := b (n + 1))
  have := Rat.abs_nonneg (x := b (n + 2))
  change mass b n ≤ _
  grind

private theorem numerator_mass {z : Rat} (hz : z ^ 2 ≤ 3) (n : Nat) :
    mass (numerator z) n ≤ 5/9 := by
  have h : 3 * mass (numerator z) n ≤ mass (denominator z) n := by
    unfold mass
    rw [← sumTo_scale]
    exact sumTo_le fun i _ => numerator_term z i
  have := denominator_mass hz n
  grind

private theorem division_mass {u v w : PS} (h : smul 4 (mul u v) = w) (hv : v 0 = 1)
    (n : Nat) :
    4 * mass u (n + 1) ≤ mass w (n + 1) + 4 * mass (mul u (fun i => v (i + 1))) n := by
  let t := mul u (fun i => v (i + 1))
  have step (i : Nat) : 4 * (u (i + 1)).abs ≤ (w (i + 1)).abs + 4 * (t i).abs := by
    have e := congrFun h (i + 1)
    rw [smul, mul_last, hv] at e
    have eq : 4 * u (i + 1) = w (i + 1) + -(4 * t i) := by unfold t; grind
    have ht := abs_add_le (w (i + 1)) (-(4 * t i))
    rwa [← eq, Rat.abs_neg, abs_mul, abs_mul, Rat.abs_of_nonneg (by decide : (0 : Rat) ≤ 4)] at ht
  have e := congrFun h 0
  rw [smul, mul_const, hv, Rat.mul_one] at e
  have h₀ := congrArg Rat.abs e
  rw [abs_mul, Rat.abs_of_nonneg (by decide : (0 : Rat) ≤ 4)] at h₀
  induction n with
  | zero =>
    change 4 * (0 + (u 0).abs) ≤ (0 + (w 0).abs) + 4 * 0
    grind
  | succ n ih =>
    have := step n
    unfold mass at *
    rw [sumTo_next, sumTo_next _ (n + 1), sumTo_next (fun i => (t i).abs) n]
    unfold t at *
    grind

private theorem gamma_terms (θ : Rat) :
    smul 4 (mul (terms gamma θ) (denominator (θ / 2))) = numerator (θ / 2) := by
  unfold numerator denominator
  rw [← terms_half, ← terms_half, ← terms_mul, ← gamma_enclosure]
  funext n
  simp only [smul, terms]
  grind

/-- The uniform bound 5/12 is obtained by dividing 5/9 by 4(1 − 2/3). -/
theorem gamma_mass {θ : Rat} (hθ : (θ / 2) ^ 2 ≤ 3) (n : Nat) :
    mass (terms gamma θ) n ≤ 5/12 := by
  induction n with
  | zero => exact (by decide +kernel : (0 : Rat) ≤ 5/12)
  | succ n ih =>
    let b := denominator (θ / 2)
    let t (i : Nat) := b (i + 1)
    have hb : mass t n ≤ 2/3 := by
      have h : mass b (n + 1) ≤ 5/3 := denominator_mass hθ _
      have e : b 0 = 1 := denominator_one _
      unfold mass at *
      rw [sumTo_head, e, Rat.abs_of_nonneg (by decide : (0 : Rat) ≤ 1)] at h
      unfold t
      grind
    have h := mass_mul (terms gamma θ) t n
    have := Rat.mul_le_mul_of_nonneg_right ih (mass_nonneg t n)
    have := division_mass (gamma_terms θ) (denominator_one _) n
    have := numerator_mass hθ (n + 1)
    unfold t b at *
    grind

theorem gamma_absolute {θ : Rat} (hθ : (θ / 2) ^ 2 ≤ 3) :
    Absolute (terms gamma θ) := ⟨5/12, gamma_mass hθ⟩

private theorem first_term {f : PS} {n : Nat} (hn : 1 ≤ n) :
    (sumTo f n - f 0).abs ≤ mass f n - (f 0).abs := by
  simpa only [show sumTo f 1 = f 0 by rw [sumTo_next]; exact Rat.zero_add _,
    show mass f 1 = (f 0).abs by rw [mass, sumTo_next]; exact Rat.zero_add _] using mass_mono f hn

private theorem numerator_pos {z : Rat} (hz : z ^ 2 ≤ 3) (n : Nat) (hn : 1 ≤ n) :
    0 ≤ sumTo (numerator z) n := by
  have h := (abs_le.mp (first_term (f := numerator z) hn)).1
  have e : numerator z 0 = 1/3 := by simp [numerator, terms]; decide +kernel
  rw [e, Rat.abs_of_nonneg (by decide +kernel : (0 : Rat) ≤ 1/3)] at h
  have := numerator_mass hz n
  grind

private theorem denominator_bounds {z : Rat} (hz : z ^ 2 ≤ 3) (n : Nat) (hn : 1 ≤ n) :
    1/3 ≤ sumTo (denominator z) n ∧ sumTo (denominator z) n ≤ 2 := by
  have h := abs_le.mp (first_term (f := denominator z) hn)
  rw [denominator_one, Rat.abs_of_nonneg (by decide : (0 : Rat) ≤ 1)] at h
  have := denominator_mass hz n
  grind

/-- A positive tolerance on b small enough to preserve a strict margin δ
in a comparison with 4qb. -/
private theorem tolerance {q δ : Rat} (hq : 0 ≤ q) (hd : 0 < δ) :
    ∃ ε : Rat, 0 < ε ∧ 8 * q * ε ≤ δ := by
  have pos : 0 < 8 * q + 1 := by grind
  let ε := δ / (8 * q + 1)
  have hε : 0 < ε := Rat.mul_pos hd (Rat.inv_pos.mpr pos)
  have := @Rat.div_mul_cancel δ (8 * q + 1) (Rat.ne_of_gt pos)
  exact ⟨ε, hε, by unfold ε at *; grind⟩

/-- Identify the quotient of cuts from the equality of the product limits.
The bounds are the uniform estimates for the sinc denominator above. -/
private theorem limit_division {a b g : PS} (hc : Cauchy b)
    (ha : ∀ n, 1 ≤ n → 0 ≤ a n) (hb : ∀ n, 1 ≤ n → 1/3 ≤ b n ∧ b n ≤ 2)
    (hp : limit a = limit (fun n => 4 * (g n * b n))) :
    limit g = quarterRatio (limit a) (limit b) := by
  have upper (d : Rat) (N : Nat) (h : ∀ n, N ≤ n → b n ≤ d) : ¬ limit b d := by
    rintro ⟨r, M, hr, hm⟩
    have := h (N + M) (by omega)
    have := hm (N + M) (by omega)
    grind
  funext q
  apply propext
  by_cases hq : 0 ≤ q
  · constructor
    · rintro ⟨r, N, hr, hn⟩
      obtain ⟨ε, he, small⟩ := tolerance hq (show 0 < r - q by grind)
      obtain ⟨M, hm⟩ := hc ε he
      let d := b (M + 1) + ε
      have hd : 0 < d := by have := hb (M + 1) (by omega); unfold d; grind
      refine ⟨d, hd, upper d M (fun n h => hm n _ h (by omega)), ?_⟩
      rw [hp]
      refine ⟨q * (4 * d) + (r - q)/3, N + M + 1, by grind, ?_⟩
      intro n hN
      have := Rat.mul_le_mul_of_nonneg_left (hm (M + 1) n (by omega) (by omega)) hq
      have := Rat.mul_le_mul_of_nonneg_left (hb n (by omega)).1 (show 0 ≤ r - q by grind)
      have := Rat.mul_le_mul_of_nonneg_right (hn n (by omega))
        (show 0 ≤ b n by have := hb n (by omega); grind)
      unfold d
      grind
    · rintro ⟨d, _, hd, hq'⟩
      rw [hp] at hq'
      obtain ⟨r, N, hr, hn⟩ := hq'
      let δ := r - q * (4 * d)
      have pos : 0 < δ := by unfold δ; grind
      obtain ⟨ε, he, small⟩ := tolerance hq pos
      obtain ⟨M, hm⟩ := hc ε he
      refine ⟨q + δ / 16, N + M + 1, by grind, ?_⟩
      intro n hN
      have bn : b n ≤ d + ε := by
        apply Rat.not_lt.mp
        intro h
        refine hd ⟨b n - ε, M, by grind, ?_⟩
        intro i hi
        have := hm n i (by omega) hi
        grind
      have := Rat.mul_le_mul_of_nonneg_left bn hq
      have := Rat.mul_le_mul_of_nonneg_left (hb n (by omega)).2 (Rat.le_of_lt pos)
      have := hn n (by omega)
      apply Rat.le_of_mul_le_mul_right _ (show 0 < b n by have := hb n (by omega); grind)
      unfold δ at *
      grind
  · have neg := Rat.not_le.mp hq
    constructor
    · intro _
      exact ⟨2, by decide, upper _ 1 (fun n h => (hb n h).2), 0, 1, by grind, ha⟩
    · intro _
      have h : limit a q := ⟨0, 1, neg, ha⟩
      rw [hp] at h
      obtain ⟨r, N, hr, hn⟩ := h
      refine ⟨3 * q / 4, N + 1, by grind, ?_⟩
      intro n hN
      have := hn n (by omega)
      have := Rat.mul_le_mul_of_nonneg_left (hb n (by omega)).1 (Rat.neg_le_neg (Rat.le_of_lt neg))
      apply Rat.le_of_mul_le_mul_right _ (show 0 < b n by have := hb n (by omega); grind)
      grind

private theorem even_limit {t : PS} {z : Rat} (h : Absolute (terms (evenSeries t) z)) :
    limit (sumTo (terms (evenSeries t) z)) = limit (fun n => evenPartialSum t n z) := by
  simpa only [partial_even] using (h.cauchy.reindex (k := fun n => 2 * n) (by intro n; omega)).limit_eq

/-- The exact power series used to justify the Rust Taylor polynomial
converges to the oracle's ratio for every rational θ with θ² ≤ 12. -/
theorem gamma_series_limit {θ : Rat} (hθ : θ ^ 2 ≤ 12) :
    TendsTo (fun n => partialSum gamma n θ) (gammaValue (θ / 2)) := by
  have hz : (θ / 2) ^ 2 ≤ 3 := by grind
  have ha : Absolute (numerator (θ / 2)) := ⟨5/9, numerator_mass hz⟩
  have hb : Absolute (denominator (θ / 2)) := ⟨5/3, denominator_mass hz⟩
  have hg := gamma_absolute hz
  have hp := ((hg.mul hb).2.scale 4).limit_eq
  have heq : (fun n => 4 * sumTo (mul (terms gamma θ) (denominator (θ / 2))) n) =
      sumTo (numerator (θ / 2)) := by
    rw [← gamma_terms]
    exact funext fun n => (sumTo_scale 4 _ n).symm
  rw [heq] at hp
  have h := limit_division hb.cauchy (numerator_pos hz) (denominator_bounds hz) hp
  unfold numerator denominator at h
  rw [gammaValue, ← even_limit ha, ← even_limit hb, ← h]
  exact hg.cauchy.tendsTo

end Liebe.Series
