import LiebeProofs.Diff.Coefficients

/-! # Half-angle identities and the inverse SO(3) Jacobian

All equalities here are in the formal variable θ. Differentiate the Cauchy product
coefficientwise, then identify sin(θ/2)², sin(θ/2) cos(θ/2) and cos(θ/2)² by their
initial values and recurrences. The quotient defining γ has a unit denominator
after removing the zero at θ = 0. -/

namespace Liebe.Series

theorem mul_scale (c : Rat) (f g : PS) : mul (smul c f) g = smul c (mul f g) := by
  funext n
  induction n generalizing f with
  | zero => simp only [mul_const, smul]; grind
  | succ n ih =>
    rw [mul_head]
    change c * f 0 * g (n + 1) + mul (smul c (fun i => f (i + 1))) g n =
      c * mul f g (n + 1)
    rw [ih, mul_head f]
    unfold smul
    grind

theorem mul_scale_right (c : Rat) (f g : PS) : mul f (smul c g) = smul c (mul f g) := by
  rw [mul_comm, mul_scale, mul_comm]

theorem mul_add (f g h : PS) : mul (add f g) h = add (mul f h) (mul g h) := by
  funext n
  induction n generalizing f g with
  | zero => simp only [mul_const, add]; grind
  | succ n ih =>
    rw [mul_head]
    change (f 0 + g 0) * h (n + 1) +
      mul (add (fun i => f (i + 1)) (fun i => g (i + 1))) h n =
        mul f h (n + 1) + mul g h (n + 1)
    rw [ih, mul_head f, mul_head g]
    unfold add
    grind

theorem mul_sub (f g h : PS) : mul (sub f g) h = sub (mul f h) (mul g h) := by
  have neg (a b : PS) : sub a b = add a (smul (-1) b) := by
    funext i
    simp only [sub, add, smul]
    grind
  rw [neg, mul_add, mul_scale, neg]

theorem mul_assoc (f g h : PS) : mul (mul f g) h = mul f (mul g h) := by
  funext n
  induction n generalizing f with
  | zero => simp only [mul_const]; grind
  | succ n ih =>
    have step : (fun i => mul f g (i + 1)) =
        add (smul (f 0) (fun i => g (i + 1))) (mul (fun i => f (i + 1)) g) :=
      funext (mul_head f g)
    rw [mul_head, mul_const, step, mul_add, mul_scale, mul_head f, mul_head g]
    simp only [add, smul, ih]
    grind

theorem shift_mul (m : Nat) (f g : PS) : mul (shiftUp m f) g = shiftUp m (mul f g) := by
  induction m with
  | zero =>
    have base (u : PS) : shiftUp 0 u = u := by funext i; simp [shiftUp]
    rw [base, base]
  | succ m ih =>
    have step (u : PS) : shiftUp (m + 1) u = mul x (shiftUp m u) := by
      rw [x_mul]
      funext i
      cases i <;> simp [shiftUp]
    rw [step, mul_assoc, ih, step]

theorem mul_shift (m : Nat) (f g : PS) : mul f (shiftUp m g) = shiftUp m (mul f g) := by
  rw [mul_comm, shift_mul, mul_comm]

/-- Multiplication by the degree. This is θ times the formal derivative. -/
private def degree (f : PS) : PS := fun k => (k : Rat) * f k

private theorem degree_mul (f g : PS) : degree (mul f g) =
    add (mul (degree f) g) (mul f (degree g)) := by
  funext n
  have sum (m : Nat) (hm : m ≤ n + 1) :
      (n : Rat) * (List.range m).foldl (fun s i => s + f i * g (n - i)) 0 =
        (List.range m).foldl (fun s i => s + degree f i * g (n - i)) 0 +
        (List.range m).foldl (fun s i => s + f i * degree g (n - i)) 0 := by
    induction m with
    | zero => simp [Rat.zero_add]
    | succ m ih =>
      simp only [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      have cast : (m : Rat) + ((n - m : Nat) : Rat) = n := by
        rw [← Rat.natCast_add, Nat.add_sub_of_le (by omega)]
      have prev := ih (by omega)
      unfold degree at *
      grind
  exact sum (n + 1) (Nat.le_refl _)

/-- Formal derivative, with respect to θ, of a coefficient function. -/
def deriv (f : PS) : PS := fun n => ((n + 1 : Nat) : Rat) * f (n + 1)

theorem deriv_mul (f g : PS) : deriv (mul f g) =
    add (mul (deriv f) g) (mul f (deriv g)) := by
  have d (u : PS) : degree u = shiftUp 1 (deriv u) := by
    funext n
    cases n <;> simp [degree, shiftUp, deriv]
  have h := degree_mul f g
  rw [d, d, d, shift_mul, mul_shift] at h
  funext n
  have := congrFun h (n + 1)
  simpa [shiftUp, add] using this

private theorem deriv_half_sin : deriv (half sin) = smul (1/2) (half cos) := by
  funext n
  simp only [deriv, half, smul, Rat.pow_succ, Rat.div_def, Rat.inv_mul_rev]
  have := sin_next n
  grind

private theorem deriv_half_cos : deriv (half cos) = smul (-(1/2)) (half sin) := by
  funext n
  simp only [deriv, half, smul, Rat.pow_succ, Rat.div_def, Rat.inv_mul_rev]
  have := cos_next n
  grind

private theorem cancel_succ (n : Nat) {a b : Rat}
    (h : ((n + 1 : Nat) : Rat) * a = ((n + 1 : Nat) : Rat) * b) : a = b := by
  have := Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.natCast_pos.mpr (Nat.succ_pos n)))
  grind

/-- The three products at degree n + 1 are determined by the products at degree n. -/
private theorem half_products (n : Nat) :
    let s := half sin
    let c := half cos
    mul s s n + mul c c n = one n ∧
    2 * mul s s n = one n - cos n ∧
    2 * mul s c n = sin n := by
  let s := half sin
  let c := half cos
  induction n with
  | zero => decide +kernel
  | succ n ih =>
    have hss := deriv_mul s s
    have hsc := deriv_mul s c
    have hcc := deriv_mul c c
    rw [deriv_half_sin, mul_scale, mul_scale_right, mul_comm c s] at hss
    rw [deriv_half_sin, deriv_half_cos, mul_scale, mul_scale_right] at hsc
    rw [deriv_half_cos, mul_scale, mul_scale_right, mul_comm c s] at hcc
    have ss := congrFun hss n
    have sc := congrFun hsc n
    have cc := congrFun hcc n
    have ds := sin_next n
    have dc := cos_next n
    have o : one (n + 1) = 0 := by simp [one]
    simp only [s, c, deriv, smul, add] at ss sc cc ih ⊢
    refine ⟨cancel_succ n ?_, cancel_succ n ?_, cancel_succ n ?_⟩ <;> grind

theorem half_circle :
    add (mul (half sin) (half sin)) (mul (half cos) (half cos)) = one :=
  funext fun n => (half_products n).1

theorem half_versine :
    smul 2 (mul (half sin) (half sin)) = sub one cos :=
  funext fun n => (half_products n).2.1

theorem double_sin : smul 2 (mul (half sin) (half cos)) = sin :=
  funext fun n => (half_products n).2.2

/-- Divide by a series whose constant coefficient is 1. The nth coefficient uses
only coefficients at lower indices, including when the numerator has a constant term. -/
private def quotient (f g : PS) : Nat → Rat
  | 0 => f 0
  | n + 1 => f (n + 1) - mul
      (fun i => if _ : i ≤ n then quotient f g i else 0) (fun i => g (i + 1)) n
termination_by n => n

private theorem quotient_mul (f g : PS) (h : g 0 = 1) : mul (quotient f g) g = f := by
  funext n
  cases n with
  | zero => rw [mul_const, h, quotient, Rat.mul_one]
  | succ n =>
    have step : mul (fun i => if _ : i ≤ n then quotient f g i else 0)
        (fun i => g (i + 1)) n = mul (quotient f g) (fun i => g (i + 1)) n := by
      apply fold_eq
      intro s i hi
      rw [List.mem_range] at hi
      simp [show i ≤ n by omega]
    rw [mul_last, h, Rat.mul_one, quotient, step]
    grind

/-- γ(θ) computed by formal division with z = θ/2, including the removable
singularity at zero. The denominator sinc z has constant term 1. -/
def gamma : PS :=
  quotient (smul (1/4) (half (evenSeries sinMinusCosTerm))) (half (evenSeries sincTerm))

/-- The exact identity used in `gammaEnclosure` at every order. -/
theorem gamma_enclosure :
    smul 4 (mul gamma (half (evenSeries sincTerm))) = half (evenSeries sinMinusCosTerm) := by
  unfold gamma
  rw [quotient_mul _ _ (by decide +kernel)]
  funext n
  simp only [smul]
  grind

/-- The formal quotient has no odd coefficients. -/
theorem gamma_odd (n : Nat) : gamma (2 * n + 1) = 0 := by
  induction n using Nat.strongRecOn with
  | ind n ih =>
    let g := half (evenSeries sincTerm)
    have zero : mul gamma (fun i => g (i + 1)) (2 * n) = 0 := by
      have left : (List.range (2 * n + 1)).foldl (fun s _ => s) (0 : Rat) = 0 := by
        induction List.range (2 * n + 1) with
        | nil => rfl
        | cons _ _ h => exact h
      refine Eq.trans (fold_eq ?_ _) left
      intro s i hi
      rw [List.mem_range] at hi
      obtain ⟨j, rfl | rfl⟩ : ∃ j, i = 2 * j ∨ i = 2 * j + 1 := ⟨i / 2, by omega⟩
      · simp only [g, half, show 2 * n - 2 * j = 2 * (n - j) by omega, evenSeries_odd,
          Rat.div_def, Rat.zero_mul, Rat.mul_zero, Rat.add_zero]
      · rw [ih j (by omega), Rat.zero_mul, Rat.add_zero]
    have h := congrFun gamma_enclosure (2 * n + 1)
    have const : half (evenSeries sincTerm) 0 = 1 := by decide +kernel
    rw [smul, mul_last, zero, const, half, evenSeries_odd, Rat.div_def] at h
    grind

theorem gamma_leading : agreeTo 7 gamma (evenPoly jlInvGammaCoeffs) := by
  decide +kernel

private theorem half_sinc :
    half sin = shiftUp 1 (smul (1/2) (half (evenSeries sincTerm))) := by
  rw [sinc_numerator]
  funext n
  cases n <;> simp [shiftUp, smul, half, Rat.pow_succ, Rat.div_def, Rat.inv_mul_rev]
  grind

/-- `1 − cos θ = 2 sin²(θ/2)` and `sin θ = 2 sin(θ/2) cos(θ/2)`, with
the numerators replaced by the oracle's explicit factorial coefficients. -/
theorem jacobian_half_angles :
    shiftUp 2 (evenSeries oneMinusCosTerm) = smul 2 (mul (half sin) (half sin)) ∧
    shiftUp 3 (evenSeries thetaMinusSinTerm) =
      sub x (smul 2 (mul (half sin) (half cos))) := by
  rw [half_versine, double_sin, one_minus_cos_numerator, theta_minus_sin_numerator]
  exact ⟨rfl, rfl⟩

/-- The all-orders version of `half_angle_form`. -/
theorem half_angle_form_all :
    evenSeries oneMinusCosTerm = smul (1/2)
      (mul (half (evenSeries sincTerm)) (half (evenSeries sincTerm))) := by
  have h := jacobian_half_angles.1
  rw [half_sinc, shift_mul, mul_shift, mul_scale, mul_scale_right] at h
  funext n
  have := congrFun h (n + 2)
  simp [smul, shiftUp] at this ⊢
  grind

/-- `θ² γ sin(θ/2) = sin(θ/2) − (θ/2) cos(θ/2)`. No inverse of θ or
sin(θ/2) is needed to check it as an identity of formal series. -/
theorem gamma_relation :
    shiftUp 2 (mul gamma (half sin)) =
      sub (half sin) (mul (smul (1/2) x) (half cos)) := by
  rw [mul_scale, x_mul]
  funext i
  match i with
  | 0 | 1 | 2 => decide +kernel
  | n + 3 =>
    have h := congrFun sin_minus_cos_numerator (n + 3)
    rw [x_mul] at h
    simp [sub, shiftUp] at h
    have e := congrFun gamma_enclosure n
    rw [half_sinc, mul_shift, mul_scale_right, ← half_sinc]
    simp [shiftUp, smul, half, sub, Rat.pow_succ, Rat.div_def, Rat.inv_mul_rev] at e ⊢
    grind

/-- The defining relation determines every coefficient. Strip off θ³ and
cancel sinc(θ/2) by its formal reciprocal, whose existence follows from its
constant coefficient 1. -/
theorem gamma_unique (g : PS) (h : shiftUp 2 (mul g (half sin)) =
    sub (half sin) (mul (smul (1/2) x) (half cos))) : g = gamma := by
  let s := half (evenSeries sincTerm)
  have eq : mul g s = mul gamma s := by
    have e := h.trans gamma_relation.symm
    rw [half_sinc, mul_shift, mul_scale_right, mul_shift, mul_scale_right] at e
    funext n
    have := congrFun e (n + 3)
    simp [shiftUp, smul, s] at this ⊢
    grind
  have inv : mul s (quotient one s) = one := by
    rw [mul_comm]
    exact quotient_mul _ _ (by decide +kernel)
  have cancel (f : PS) : mul (mul f s) (quotient one s) = f := by
    rw [mul_assoc, inv, mul_comm, one_mul]
  rw [← cancel g, eq, cancel]

private def p : PS := sub one (shiftUp 2 gamma)
private def q : PS := sub one (shiftUp 2 (evenSeries thetaMinusSinTerm))

private theorem p_sin :
    mul p (half sin) = smul (1/2) (shiftUp 1 (half cos)) := by
  rw [p, mul_sub, one_mul, shift_mul, gamma_relation, mul_scale, x_mul]
  funext n
  simp only [sub]
  grind

private theorem sin_as_q : sin = shiftUp 1 q := by
  have h := theta_minus_sin_numerator
  funext n
  have := congrFun h n
  simp only [sub, shiftUp, x] at this
  simp only [q, sub, shiftUp, one]
  match n with
  | 0 | 1 | 2 => decide +kernel
  | n + 3 => simp at this ⊢; grind

private theorem p_q : mul p q = mul (half cos) (half cos) := by
  have h := congrArg (mul p) double_sin
  rw [mul_scale_right, ← mul_assoc, p_sin, mul_scale, shift_mul, sin_as_q, mul_shift] at h
  funext n
  have := congrFun h (n + 1)
  simp [shiftUp, smul] at this
  grind

private theorem p_a : mul p (evenSeries oneMinusCosTerm) = smul (1/2) q := by
  have h := congrArg (mul p) jacobian_half_angles.1
  rw [mul_shift, mul_scale_right, ← mul_assoc, p_sin, mul_scale, shift_mul, mul_comm (half cos)] at h
  have d := double_sin.trans sin_as_q
  funext n
  have h₁ := congrFun h (n + 2)
  have h₂ := congrFun d (n + 1)
  simp [shiftUp, smul] at h₁ h₂ ⊢
  grind

/-- The coefficient of K in `So3Jacobian.product_form` vanishes at every order
for the factorial sums and the quotient above. -/
theorem inverse_coefficient_k :
    let a := evenSeries oneMinusCosTerm
    let b := evenSeries thetaMinusSinTerm
    sub (sub a (smul (1/2) one))
      (shiftUp 2 (sub (mul a gamma) (smul (1/2) b))) = (fun _ => 0) := by
  have h := p_a
  rw [p, mul_sub, one_mul, shift_mul, mul_comm gamma] at h
  funext n
  have := congrFun h n
  simp only [q, sub, smul, shiftUp] at this ⊢
  split <;> grind

/-- The coefficient of K² in `So3Jacobian.product_form` vanishes at every order.
The zero-angle case needs no separate inverse witness. -/
theorem inverse_coefficient_k2 :
    let a := evenSeries oneMinusCosTerm
    let b := evenSeries thetaMinusSinTerm
    sub (sub (add b gamma) (smul (1/2) a))
      (shiftUp 2 (mul b gamma)) = (fun _ => 0) := by
  have h := p_q
  rw [q, mul_comm, mul_sub, one_mul, shift_mul, mul_comm, p, mul_sub, one_mul,
    shift_mul, mul_comm gamma] at h
  funext n
  have h₁ := congrFun h (n + 2)
  have h₂ := congrFun half_circle (n + 2)
  have h₃ := congrFun jacobian_half_angles.1 (n + 2)
  simp [sub, smul, add, shiftUp] at h₁ h₂ h₃ ⊢
  grind

end Liebe.Series
