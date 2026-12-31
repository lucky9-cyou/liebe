import LiebeProofs.Diff.Series

/-! # Coefficients of the oracle series at arbitrary order

The polynomial checks in `Series` test fixed lists of literals. Here both sides are
infinite formal series, using the same coefficient functions and Cauchy product.
The identities also account for vanishing low-degree terms before division by x. -/

namespace Liebe.Series

private theorem fold_add (f : Nat → Rat) (xs : List Nat) (a : Rat) :
    xs.foldl (fun s i => s + f i) a = a + xs.foldl (fun s i => s + f i) 0 := by
  induction xs generalizing a with
  | nil => simp [Rat.add_zero]
  | cons i xs ih =>
    simp only [List.foldl_cons]
    rw [ih (a + f i), ih (0 + f i)]
    grind

theorem mul_head (f g : PS) (n : Nat) :
    mul f g (n + 1) = f 0 * g (n + 1) + mul (fun i => f (i + 1)) g n := by
  unfold mul
  rw [List.range_succ_eq_map, List.foldl_cons, List.foldl_map]
  simp only [Nat.sub_zero, Nat.succ_sub_succ_eq_sub, Rat.zero_add]
  rw [fold_add]

theorem fold_eq {f g : Rat → Nat → Rat} {xs : List Nat}
    (h : ∀ s i, i ∈ xs → f s i = g s i) (a : Rat) : xs.foldl f a = xs.foldl g a := by
  induction xs generalizing a with
  | nil => rfl
  | cons i xs ih =>
    rw [List.foldl_cons, List.foldl_cons, h a i (by simp)]
    exact ih (fun s j hj => h s j (by simp [hj])) _

theorem mul_last (f g : PS) (n : Nat) :
    mul f g (n + 1) = mul f (fun i => g (i + 1)) n + f (n + 1) * g 0 := by
  unfold mul
  rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, Nat.sub_self]
  congr 1
  apply fold_eq
  intro s i hi
  rw [List.mem_range] at hi
  rw [show n + 1 - i = n - i + 1 by omega]

theorem mul_const (f g : PS) : mul f g 0 = f 0 * g 0 := by
  simp [mul, Rat.zero_add]

theorem mul_comm (f g : PS) : mul f g = mul g f := by
  funext n
  induction n generalizing f with
  | zero => rw [mul_const, mul_const, Rat.mul_comm]
  | succ n ih => rw [mul_head, mul_last g, ih]; grind

theorem one_mul (f : PS) : mul one f = f := by
  rw [mul_comm]
  funext n
  induction n generalizing f with
  | zero => simp [mul_const, one]
  | succ n ih => rw [mul_head, ih]; simp [one, Rat.zero_add]

theorem x_mul (f : PS) : mul x f = shiftUp 1 f := by
  funext n
  cases n with
  | zero => simp [mul_const, x, shiftUp]
  | succ n =>
    rw [mul_head, show (fun i => x (i + 1)) = one by funext i; simp [x, one], one_mul]
    simp [shiftUp, x, Rat.zero_add]

theorem altSign_succ (n : Nat) : altSign (n + 1) = -altSign n := by
  unfold altSign
  split <;> split <;> first | omega | decide

private theorem parity (k : Nat) : ∃ n, k = 2 * n ∨ k = 2 * n + 1 := by
  exact ⟨k / 2, by omega⟩

private theorem sin_odd (n : Nat) :
    sin (2 * n + 1) = altSign n * (1 / (factorial (2 * n + 1) : Rat)) := by
  unfold sin altSign
  rw [ite_eq_left (by omega : (2 * n + 1) % 2 = 1)]
  split <;> split <;> first | omega | grind

private theorem sin_even (n : Nat) : sin (2 * n) = 0 := by
  exact ite_eq_right (by omega)

private theorem cos_even (n : Nat) :
    cos (2 * n) = altSign n * (1 / (factorial (2 * n) : Rat)) := by
  unfold cos altSign
  rw [ite_eq_left (by omega : (2 * n) % 2 = 0)]
  split <;> split <;> first | omega | grind

private theorem cos_odd (n : Nat) : cos (2 * n + 1) = 0 := by
  exact ite_eq_right (by omega)

theorem evenSeries_even (t : PS) (n : Nat) : evenSeries t (2 * n) = t n := by
  simp [evenSeries]

theorem evenSeries_odd (t : PS) (n : Nat) : evenSeries t (2 * n + 1) = 0 := by
  exact ite_eq_right (by omega)

theorem sinc_series_all : shiftDown 1 sin = evenSeries sincTerm := by
  funext k
  obtain ⟨n, rfl | rfl⟩ := parity k
  · rw [evenSeries_even, shiftDown, sin_odd]
    rfl
  · rw [evenSeries_odd, shiftDown, show 2 * n + 1 + 1 = 2 * (n + 1) by omega, sin_even]

theorem atan_series_all : shiftDown 1 atan = evenSeries atanOverRTerm := by
  funext k
  obtain ⟨n, rfl | rfl⟩ := parity k
  · rw [evenSeries_even, shiftDown, atan, ite_eq_left (by omega)]
    unfold atanOverRTerm altSign
    split <;> split <;> first | omega | grind
  · rw [evenSeries_odd, shiftDown, atan, ite_eq_right (by omega)]

theorem exp_m1_over_x_series_all : shiftDown 1 (sub exp one) = expM1OverXTerm := by
  funext n
  simp [shiftDown, sub, exp, one, expM1OverXTerm]
  grind

theorem one_minus_cos_series_all :
    shiftDown 2 (sub one cos) = evenSeries oneMinusCosTerm := by
  funext k
  simp only [shiftDown, sub, one, Nat.succ_ne_zero, ↓reduceIte]
  obtain ⟨n, rfl | rfl⟩ := parity k
  · rw [evenSeries_even, show 2 * n + 2 = 2 * (n + 1) by omega, cos_even, altSign_succ,
      show 2 * (n + 1) = 2 * n + 2 by omega]
    simp [oneMinusCosTerm, factorialTerm, Rat.neg_mul]
    grind
  · rw [evenSeries_odd, show 2 * n + 1 + 2 = 2 * (n + 1) + 1 by omega, cos_odd]
    grind

theorem theta_minus_sin_series_all :
    shiftDown 3 (sub x sin) = evenSeries thetaMinusSinTerm := by
  funext k
  simp only [shiftDown, sub, x, ite_eq_right (by omega : k + 3 ≠ 1)]
  obtain ⟨n, rfl | rfl⟩ := parity k
  · rw [evenSeries_even, show 2 * n + 3 = 2 * (n + 1) + 1 by omega, sin_odd, altSign_succ,
      show 2 * (n + 1) + 1 = 2 * n + 3 by omega]
    simp [thetaMinusSinTerm, factorialTerm, Rat.neg_mul]
    grind
  · rw [evenSeries_odd, show 2 * n + 1 + 3 = 2 * (n + 2) by omega, sin_even]
    grind

theorem inv_factorial_succ (n : Nat) :
    ((n + 1 : Nat) : Rat) * (1 / (factorial (n + 1) : Rat)) = 1 / (factorial n : Rat) := by
  have h := Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.natCast_pos.mpr (Nat.succ_pos n)))
  simp only [factorial, Rat.natCast_mul, Rat.div_def, Rat.inv_mul_rev]
  grind

theorem sin_next (k : Nat) : ((k + 1 : Nat) : Rat) * sin (k + 1) = cos k := by
  obtain ⟨n, rfl | rfl⟩ := parity k
  · rw [sin_odd, cos_even]
    have := inv_factorial_succ (2 * n)
    grind
  · rw [cos_odd, show 2 * n + 1 + 1 = 2 * (n + 1) by omega, sin_even]
    grind

theorem cos_next (k : Nat) : ((k + 1 : Nat) : Rat) * cos (k + 1) = -sin k := by
  obtain ⟨n, rfl | rfl⟩ := parity k
  · rw [sin_even, cos_odd]; grind
  · rw [sin_odd, show 2 * n + 1 + 1 = 2 * (n + 1) by omega, cos_even, altSign_succ,
      show 2 * (n + 1) = 2 * n + 1 + 1 by omega]
    have := inv_factorial_succ (2 * n + 1)
    grind

private theorem sin_three (k : Nat) : sin (k + 3) = -evenSeries thetaMinusSinTerm k := by
  have h := congrFun theta_minus_sin_series_all k
  simp [shiftDown, sub, x] at h
  grind

private theorem cos_four (k : Nat) : cos (k + 4) = evenSeries se3C3Term k := by
  obtain ⟨n, rfl | rfl⟩ := parity k
  · rw [evenSeries_even, show 2 * n + 4 = 2 * (n + 2) by omega, cos_even,
      altSign_succ, altSign_succ, show 2 * (n + 2) = 2 * n + 4 by omega]
    simp [se3C3Term, factorialTerm, Rat.neg_neg]
  · rw [evenSeries_odd, show 2 * n + 1 + 4 = 2 * (n + 2) + 1 by omega, cos_odd]

private theorem sin_five (k : Nat) :
    sin (k + 5) = evenSeries (factorialTerm 5 (fun _ => 1)) k := by
  obtain ⟨n, rfl | rfl⟩ := parity k
  · rw [evenSeries_even, show 2 * n + 5 = 2 * (n + 2) + 1 by omega, sin_odd,
      altSign_succ, altSign_succ, show 2 * (n + 2) + 1 = 2 * n + 5 by omega]
    simp [factorialTerm, Rat.neg_neg]
  · rw [evenSeries_odd, show 2 * n + 1 + 5 = 2 * (n + 3) by omega, sin_even]

private theorem weighted (s k : Nat) :
    evenSeries (factorialTerm s (fun n => 2 * n + 2)) k =
      ((k : Rat) + 2) * evenSeries (factorialTerm s (fun _ => 1)) k := by
  obtain ⟨n, rfl | rfl⟩ := parity k
  · rw [evenSeries_even, evenSeries_even]
    simp only [factorialTerm, Rat.div_def, Rat.natCast_add, Rat.natCast_ofNat]
    grind
  · rw [evenSeries_odd, evenSeries_odd]; grind

theorem sin_minus_cos_series_all :
    shiftDown 3 (sub sin (mul x cos)) = evenSeries sinMinusCosTerm := by
  rw [x_mul]
  funext k
  rw [sinMinusCosTerm, weighted]
  change sin (k + 3) - shiftUp 1 cos (k + 3) =
    ((k : Rat) + 2) * evenSeries thetaMinusSinTerm k
  simp [shiftUp]
  have := sin_next (k + 2)
  have := sin_three k
  grind

theorem se3_c3_series_all :
    shiftDown 4 (smul (1/2) (add (mul x x) (smul 2 (sub cos one)))) =
      evenSeries se3C3Term := by
  rw [x_mul]
  funext k
  simp [shiftDown, smul, add, sub, shiftUp, x, one, cos_four]
  grind

theorem se3_c4_series_all :
    shiftDown 5 (smul (1/2) (sub (add (smul 2 x) (mul x cos)) (smul 3 sin))) =
      evenSeries se3C4Term := by
  rw [x_mul]
  funext k
  have h : evenSeries se3C4Term k =
      ((k : Rat) + 2) / 2 * evenSeries (factorialTerm 5 (fun _ => 1)) k := by
    obtain ⟨n, rfl | rfl⟩ := parity k
    · rw [evenSeries_even, evenSeries_even]
      simp only [se3C4Term, factorialTerm, Rat.div_def, Rat.natCast_add, Rat.natCast_mul,
        Rat.natCast_ofNat]
      grind
    · rw [evenSeries_odd, evenSeries_odd]; grind
  rw [h, ← sin_five]
  simp [shiftDown, smul, add, sub, shiftUp, x]
  have := sin_next (k + 4)
  grind

private theorem restore {f g : PS} {m : Nat} (hi : shiftDown m f = g)
    (lo : ∀ i, i < m → f i = 0) : f = shiftUp m g := by
  rw [← hi]
  funext i
  unfold shiftUp shiftDown
  split
  · exact lo i ‹_›
  · rw [Nat.sub_add_cancel (by omega)]

theorem se3_radial_all :
    let xs := shiftUp 1 sin
    let xc := shiftUp 1 cos
    let versine := sub one cos
    sub (smul 2 versine) xs = shiftUp 4 (evenSeries (se3RadialTerm 1)) ∧
    sub (add (smul 2 x) xc) (smul 3 sin) = shiftUp 5 (evenSeries (se3RadialTerm 2)) ∧
    sub (add (shiftUp 2 one) xs) (smul 4 versine) =
      shiftUp 6 (evenSeries (se3RadialTerm 3)) := by
  dsimp only
  refine ⟨restore ?_ ?_, restore ?_ ?_, restore ?_ ?_⟩
  · funext k
    rw [se3RadialTerm, weighted]
    change _ = ((k : Rat) + 2) * evenSeries se3C3Term k
    rw [← cos_four]
    simp [shiftDown, smul, sub, one, shiftUp]
    have := cos_next (k + 3)
    grind
  · intro i hi
    match i with
    | 0 | 1 | 2 | 3 => decide +kernel
    | _ + 4 => omega
  · funext k
    rw [se3RadialTerm, weighted]
    change _ = ((k : Rat) + 2) * evenSeries (factorialTerm 5 (fun _ => 1)) k
    rw [← sin_five]
    simp [shiftDown, smul, sub, add, x, shiftUp]
    have := sin_next (k + 4)
    grind
  · intro i hi
    match i with
    | 0 | 1 | 2 | 3 | 4 => decide +kernel
    | _ + 5 => omega
  · funext k
    rw [se3RadialTerm, weighted]
    have h : cos (k + 6) = -evenSeries (factorialTerm 6 (fun _ => 1)) k := by
      obtain ⟨n, rfl | rfl⟩ := parity k
      · rw [evenSeries_even, show 2 * n + 6 = 2 * (n + 3) by omega, cos_even, altSign_succ,
          altSign_succ, altSign_succ, show 2 * (n + 3) = 2 * n + 6 by omega]
        simp [factorialTerm, Rat.neg_mul, Rat.neg_neg]
      · rw [evenSeries_odd, show 2 * n + 1 + 6 = 2 * (n + 3) + 1 by omega, cos_odd]
        grind
    simp [shiftDown, smul, sub, add, one, shiftUp]
    have := cos_next (k + 5)
    grind
  · intro i hi
    match i with
    | 0 | 1 | 2 | 3 | 4 | 5 => decide +kernel
    | _ + 6 => omega

theorem sinc_numerator : sin = shiftUp 1 (evenSeries sincTerm) := by
  apply restore sinc_series_all
  intro i hi
  rw [show i = 0 by omega]
  decide +kernel

theorem one_minus_cos_numerator :
    sub one cos = shiftUp 2 (evenSeries oneMinusCosTerm) := by
  apply restore one_minus_cos_series_all
  intro i hi
  match i with
  | 0 | 1 => decide +kernel
  | _ + 2 => omega

theorem theta_minus_sin_numerator :
    sub x sin = shiftUp 3 (evenSeries thetaMinusSinTerm) := by
  apply restore theta_minus_sin_series_all
  intro i hi
  match i with
  | 0 | 1 | 2 => decide +kernel
  | _ + 3 => omega

theorem sin_minus_cos_numerator :
    sub sin (mul x cos) = shiftUp 3 (evenSeries sinMinusCosTerm) := by
  apply restore sin_minus_cos_series_all
  intro i hi
  match i with
  | 0 | 1 | 2 => decide +kernel
  | _ + 3 => omega

theorem se3_c3_numerator :
    smul (1/2) (add (mul x x) (smul 2 (sub cos one))) = shiftUp 4 (evenSeries se3C3Term) := by
  apply restore se3_c3_series_all
  intro i hi
  match i with
  | 0 | 1 | 2 | 3 => decide +kernel
  | _ + 4 => omega

theorem se3_c4_numerator :
    smul (1/2) (sub (add (smul 2 x) (mul x cos)) (smul 3 sin)) =
      shiftUp 5 (evenSeries se3C4Term) := by
  apply restore se3_c4_series_all
  intro i hi
  match i with
  | 0 | 1 | 2 | 3 | 4 => decide +kernel
  | _ + 5 => omega

theorem even_power (θ : Rat) (i : Nat) : (θ ^ 2) ^ i = θ ^ (2 * i) := by
  induction i with
  | zero => simp
  | succ i ih =>
    rw [Rat.pow_succ, ih, show 2 * (i + 1) = 2 * i + 2 by omega, Rat.pow_succ, Rat.pow_succ]
    grind

theorem even_partial_sq (t : PS) (θ : Rat) (n : Nat) :
    partialSum t n (θ ^ 2) = evenPartialSum t n θ := by
  simp only [partialSum, evenPartialSum, even_power]

end Liebe.Series
