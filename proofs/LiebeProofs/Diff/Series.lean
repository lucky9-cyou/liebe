/-! # Tier 2: small-angle series coefficients (design doc §3.4, `series.rs`)

Every removable-singularity coefficient in `liebe_core::series` switches to a truncated Taylor
polynomial near zero. This file recomputes those polynomials from first principles with exact
rational power series and checks them against the literals used in `series.rs` and in the
design doc. Power series are coefficient functions `Nat → Rat`. Finite coefficient comparisons
use kernel evaluation (`decide +kernel`). The tail bounds below use induction on the number
of additional terms.

`γ(θ) = (1 − (θ/2) cot(θ/2))/θ²` has no elementary coefficient formula (its coefficients are
Bernoulli numbers), so it is checked through its defining relation
`θ² γ(θ) sin(θ/2) = sin(θ/2) − (θ/2) cos(θ/2)`. -/

namespace Liebe.Series

/-- A formal power series by its coefficients. -/
abbrev PS := Nat → Rat

def factorial : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * factorial n

/-- `sin x`. -/
def sin : PS := fun k => if k % 2 = 1 then (if k % 4 = 1 then 1 else -1) / (factorial k : Rat) else 0

/-- `cos x`. -/
def cos : PS := fun k => if k % 2 = 0 then (if k % 4 = 0 then 1 else -1) / (factorial k : Rat) else 0

/-- `atan x`. -/
def atan : PS := fun k => if k % 2 = 1 then (if k % 4 = 1 then 1 else -1) / (k : Rat) else 0

/-- `eˣ`. -/
def exp : PS := fun k => 1 / (factorial k : Rat)

def mul (f g : PS) : PS := fun k => (List.range (k + 1)).foldl (fun acc i => acc + f i * g (k - i)) 0

def add (f g : PS) : PS := fun k => f k + g k

def sub (f g : PS) : PS := fun k => f k - g k

def smul (c : Rat) (f : PS) : PS := fun k => c * f k

/-- `f(x/2)`. -/
def half (f : PS) : PS := fun k => f k / (2 ^ k : Rat)

/-- `xⁿ f(x)`. -/
def shiftUp (n : Nat) (f : PS) : PS := fun k => if k < n then 0 else f (k - n)

/-- `f(x)/xⁿ`, for `f` vanishing to order `n`. -/
def shiftDown (n : Nat) (f : PS) : PS := fun k => f (k + n)

def one : PS := fun k => if k = 0 then 1 else 0

def x : PS := fun k => if k = 1 then 1 else 0

/-- The polynomial `Σ cⱼ x²ʲ` (`series.rs` evaluates Horner in `θ²`). -/
def evenPoly (c : List Rat) : PS := fun k => if k % 2 = 0 then c.getD (k / 2) 0 else 0

/-- The polynomial `Σ cⱼ xʲ`. -/
def poly (c : List Rat) : PS := fun k => c.getD k 0

/-! ## The truncations used by `series.rs`

Named so that the theorems below and the oracle (`Oracle.lean`) refer to the same lists. -/

/-- `sin θ / θ` in `θ²` (`series::sinc`). -/
def sincCoeffs : List Rat := [1, -1/6, 1/120]

/-- `(1 − cos θ)/θ²` in `θ²` (design doc §3.4). -/
def oneMinusCosCoeffs : List Rat := [1/2, -1/24, 1/720]

/-- `(θ − sin θ)/θ³` in `θ²` (`series::theta_minus_sin_over_cube`). -/
def thetaMinusSinCoeffs : List Rat := [1/6, -1/120, 1/5040, -1/362880]

/-- `γ(θ)` in `θ²` (`series::jl_inv_gamma`). -/
def jlInvGammaCoeffs : List Rat := [1/12, 1/720, 1/30240, 1/1209600]

/-- `atan(r)/r` in `r²` (`series::atan2_over_y`). -/
def atanOverRCoeffs : List Rat := [1, -1/3, 1/5]

/-- `(eˣ − 1)/x` in `x` (`series::exp_m1_over_x`). -/
def expM1OverXCoeffs : List Rat := [1, 1/2, 1/6, 1/24]

/-- Horner evaluation of `Σ cⱼ xʲ`, the order `series.rs` uses. -/
def horner (c : List Rat) (x : Rat) : Rat := c.foldr (fun cⱼ acc => cⱼ + x * acc) 0

/-- `f` and `g` agree through `xⁿ`. -/
def agreeTo (n : Nat) (f g : PS) : Bool := (List.range (n + 1)).all fun k => f k == g k

/-- `sin θ / θ ≈ 1 − θ²/6 + θ⁴/120` (`series::sinc`, design doc §3.4). -/
theorem sinc : agreeTo 5 (shiftDown 1 sin) (evenPoly sincCoeffs) := by decide +kernel

/-- `(1 − cos θ)/θ² ≈ 1/2 − θ²/24 + θ⁴/720` (design doc §3.4). -/
theorem one_minus_cos_over_sq :
    agreeTo 5 (shiftDown 2 (sub one cos)) (evenPoly oneMinusCosCoeffs) := by decide +kernel

/-- `series::one_minus_cos_over_sq` computes `½ sinc²(θ/2)`; it equals `(1 − cos θ)/θ²` as a
power series (checked through `θ¹⁰`), i.e. `1 − cos θ = 2 sin²(θ/2)`. -/
theorem half_angle_form :
    agreeTo 10 (shiftDown 2 (sub one cos))
      (smul (1/2) (mul (half (shiftDown 1 sin)) (half (shiftDown 1 sin)))) := by
  decide +kernel

/-- `(θ − sin θ)/θ³ ≈ 1/6 − θ²/120 + θ⁴/5040 − θ⁶/362880` (`series::theta_minus_sin_over_cube`). -/
theorem theta_minus_sin_over_cube :
    agreeTo 7 (shiftDown 3 (sub x sin)) (evenPoly thetaMinusSinCoeffs) := by
  decide +kernel

/-- `γ(θ) ≈ 1/12 + θ²/720 + θ⁴/30240 + θ⁶/1209600` (`series::jl_inv_gamma`, design doc §3.4):
`θ² γ sin(θ/2) = sin(θ/2) − (θ/2) cos(θ/2)` holds through `θ¹⁰`, the order the truncation
allows (`θ² · O(θ⁸) · θ`). -/
theorem jl_inv_gamma :
    let γ := evenPoly jlInvGammaCoeffs
    agreeTo 10 (shiftUp 2 (mul γ (half sin))) (sub (half sin) (mul (smul (1/2) x) (half cos))) := by
  decide +kernel

/-- The first two omitted coefficients of γ, used in the Rust remainder regression. -/
theorem jl_inv_gamma_next_terms :
    let γ := evenPoly (jlInvGammaCoeffs ++ [1/47900160, 691/1307674368000])
    agreeTo 14 (shiftUp 2 (mul γ (half sin))) (sub (half sin) (mul (smul (1/2) x) (half cos))) := by
  decide +kernel

/-- `atan(r)/r ≈ 1 − r²/3 + r⁴/5` (`series::atan2_over_y`, with `r = y/x`). -/
theorem atan_over_r :
    agreeTo 5 (shiftDown 1 atan) (evenPoly atanOverRCoeffs) := by
  decide +kernel

/-- `(eˣ − 1)/x ≈ 1 + x/2 + x²/6 + x³/24` (`series::exp_m1_over_x`, design doc §3.4). -/
theorem exp_m1_over_x : agreeTo 3 (shiftDown 1 (sub exp one)) (poly expM1OverXCoeffs) := by
  decide +kernel


/-! ## Full series of the coefficients that `series.rs` sums or evaluates in closed form

Each closed form below is checked, coefficient by coefficient, against a power series given by
an explicit term formula. The oracle evaluates these term formulas to high order at dyadic
arguments (with a stated tail bound), so its values are the true functions, not truncations;
`series.rs` must reproduce them in both of its branches. Agreement is checked through `x²⁰`,
and through `x²²` for the twelve-term radial derivatives. -/

/-- `(−1)ⁿ` as a rational. -/
def altSign (n : Nat) : Rat := if n % 2 = 0 then 1 else -1

/-- An even power series `Σ tₙ x²ⁿ` from its term formula. -/
def evenSeries (t : Nat → Rat) : PS := fun k => if k % 2 = 0 then t (k / 2) else 0

/-- `(−1)ⁿ w(n)/(2n+s)!`, with the common growth test in `factorial_tail`. -/
def factorialTerm (s : Nat) (w : Nat → Nat) (n : Nat) : Rat :=
  altSign n * ((w n : Rat) / factorial (2 * n + s))

/-- `sin θ / θ = Σ (−1)ⁿ θ²ⁿ/(2n + 1)!`. -/
def sincTerm := factorialTerm 1 (fun _ => 1)

/-- `(1 − cos θ)/θ² = Σ (−1)ⁿ θ²ⁿ/(2n + 2)!`. -/
def oneMinusCosTerm := factorialTerm 2 (fun _ => 1)

/-- `atan(r)/r = Σ (−1)ⁿ r²ⁿ/(2n + 1)` for `|r| < 1`. -/
def atanOverRTerm (n : Nat) : Rat := altSign n * (1 / (2 * n + 1 : Nat))

/-- `(θ − sin θ)/θ³ = Σ (−1)ⁿ θ²ⁿ/(2n + 3)!`. -/
def thetaMinusSinTerm := factorialTerm 3 (fun _ => 1)

/-- `(sin u − u cos u)/u³ = Σ (−1)ⁿ (2n + 2) u²ⁿ/(2n + 3)!` (`series::sin_minus_cos_over_cube`). -/
def sinMinusCosTerm := factorialTerm 3 (fun n => 2 * n + 2)

/-- Barfoot's `c₃ = (θ² + 2 cos θ − 2)/(2θ⁴) = Σ (−1)ⁿ θ²ⁿ/(2n + 4)!` (`series::se3_q`). -/
def se3C3Term := factorialTerm 4 (fun _ => 1)

/-- Barfoot's `c₄ = (2θ − 3 sin θ + θ cos θ)/(2θ⁵) = Σ (−1)ⁿ (n + 1) θ²ⁿ/(2n + 5)!`. -/
def se3C4Term := factorialTerm 5 (fun n => n + 1)

/-- Coefficients of `−cⱼ′(θ)/θ`. Using the negative gives the positive first term
required by the alternating enclosure in the oracle. -/
def se3RadialTerm (j : Nat) := factorialTerm (j + 3) (fun n => 2 * n + 2)

/-- The derivative divided by θ sends the coefficient of θ²ⁿ⁺² to 2(n+1) times
that coefficient at θ²ⁿ. This holds at every order, including the limit at zero. -/
theorem se3_radial_term (j n : Nat) :
    -se3RadialTerm j n = ((2 * n + 2 : Nat) : Rat) * factorialTerm (j + 1) (fun _ => 1) (n + 1) := by
  have flip : altSign (n + 1) = -altSign n := by
    unfold altSign
    split <;> split <;> first | omega | decide
  unfold se3RadialTerm factorialTerm
  rw [flip, show 2 * (n + 1) + (j + 1) = 2 * n + (j + 3) by omega]
  simp only [Rat.natCast_ofNat, Rat.div_def]
  grind

/-- Numerators of the three closed forms after clearing θ⁴, θ⁵, θ⁶. -/
theorem se3_radial_closed :
    let xs := shiftUp 1 sin
    let xc := shiftUp 1 cos
    let versine := sub one cos
    agreeTo 26 (sub (smul 2 versine) xs) (shiftUp 4 (evenSeries (se3RadialTerm 1))) ∧
    agreeTo 27 (sub (add (smul 2 x) xc) (smul 3 sin))
      (shiftUp 5 (evenSeries (se3RadialTerm 2))) ∧
    agreeTo 28 (sub (add (shiftUp 2 one) xs) (smul 4 versine))
      (shiftUp 6 (evenSeries (se3RadialTerm 3))) := by
  decide +kernel

theorem sinc_series : agreeTo 20 (shiftDown 1 sin) (evenSeries sincTerm) := by decide +kernel

theorem one_minus_cos_series :
    agreeTo 20 (shiftDown 2 (sub one cos)) (evenSeries oneMinusCosTerm) := by decide +kernel

theorem atan_series :
    agreeTo 20 (shiftDown 1 atan) (evenSeries atanOverRTerm) := by
  decide +kernel

/-- `(eˣ − 1)/x = Σ xⁿ/(n + 1)!`. -/
def expM1OverXTerm (n : Nat) : Rat := 1 / (factorial (n + 1) : Rat)

theorem theta_minus_sin_series :
    agreeTo 20 (shiftDown 3 (sub x sin)) (evenSeries thetaMinusSinTerm) := by decide +kernel

theorem sin_minus_cos_series :
    agreeTo 20 (shiftDown 3 (sub sin (mul x cos))) (evenSeries sinMinusCosTerm) := by
  decide +kernel

theorem se3_c3_series :
    agreeTo 20 (shiftDown 4 (smul (1/2) (add (mul x x) (smul 2 (sub cos one)))))
      (evenSeries se3C3Term) := by
  decide +kernel

theorem se3_c4_series :
    agreeTo 20 (shiftDown 5 (smul (1/2) (sub (add (smul 2 x) (mul x cos)) (smul 3 sin))))
      (evenSeries se3C4Term) := by
  decide +kernel

theorem exp_m1_over_x_series : agreeTo 20 (shiftDown 1 (sub exp one)) expM1OverXTerm := by
  decide +kernel

/-- `series::sin_minus_cos_over_cube` below its switch: `1/3 − u²/30 + u⁴/840 − u⁶/45360`. -/
def sinMinusCosCoeffs : List Rat := [1/3, -1/30, 1/840, -1/45360]

theorem sin_minus_cos_over_cube :
    agreeTo 7 (evenSeries sinMinusCosTerm) (evenPoly sinMinusCosCoeffs) := by decide +kernel

/-- The other truncations are the leading terms of the same series. -/
theorem truncations_are_leading_terms :
    agreeTo 7 (evenSeries thetaMinusSinTerm) (evenPoly thetaMinusSinCoeffs) ∧
    agreeTo 3 expM1OverXTerm (poly expM1OverXCoeffs) := by decide +kernel

/-- `Σ_{n<N} tₙ x²ⁿ`, the partial sum the oracle evaluates. -/
def evenPartialSum (t : Nat → Rat) (N : Nat) (x : Rat) : Rat :=
  (List.range N).foldl (fun acc n => acc + t n * x ^ (2 * n)) 0

/-- `Σ_{n<N} tₙ xⁿ`. -/
def partialSum (t : Nat → Rat) (N : Nat) (x : Rat) : Rat :=
  (List.range N).foldl (fun acc n => acc + t n * x ^ n) 0

/-! ## Rational bounds on the tails used by the oracle

The estimates apply to every finite continuation of a partial sum, hence also to its
limit whenever the series converges. No real analysis or floating-point model is used. -/

private theorem factorial_pos (n : Nat) : 0 < factorial n := by
  induction n with
  | zero => decide
  | succ n ih => exact Nat.mul_pos (Nat.succ_pos n) ih

private theorem factorial_step (k : Nat) (hk : 8 ≤ k) :
    80 * factorial k ≤ factorial (k + 2) := by
  rw [factorial, factorial, ← Nat.mul_assoc]
  exact Nat.mul_le_mul_right _ (Nat.le_trans (by decide : 80 ≤ 10 * 9)
    (Nat.mul_le_mul (by omega) (by omega)))

private theorem term_step {a b d e c : Nat} {u r : Rat} (hw : (b : Rat) * r ≤ (a : Rat) * c)
    (hd : c * d ≤ e) (hu : 0 ≤ u) (h₁ : 0 < d) (h₂ : 0 < e) :
    (b : Rat) / e * (u * r) ≤ (a : Rat) / d * u := by
  have hdiv := @Rat.div_mul_cancel a d (Rat.ne_of_gt (Rat.natCast_pos.mpr h₁))
  have hdiv' := @Rat.div_mul_cancel b e (Rat.ne_of_gt (Rat.natCast_pos.mpr h₂))
  have hnonneg : 0 ≤ (a : Rat) / d := by
    apply Rat.le_of_mul_le_mul_right _ (Rat.natCast_pos.mpr h₁)
    rw [Rat.zero_mul, hdiv]
    exact Rat.natCast_nonneg
  have hden := Rat.mul_le_mul_of_nonneg_left (Rat.natCast_le_natCast.mpr hd) hnonneg
  rw [Rat.natCast_mul, Rat.mul_comm (c : Rat) _, ← Rat.mul_assoc, hdiv] at hden
  apply Rat.le_of_mul_le_mul_right _ (Rat.natCast_pos.mpr h₂)
  calc
    _ = (b : Rat) * r * u := by grind
    _ ≤ _ := Rat.mul_le_mul_of_nonneg_right (Rat.le_trans hw hden) hu
    _ = _ := by grind

private theorem alternating_tail {S a : Nat → Rat} {N : Nat}
    (step : ∀ n, S (n + 1) = S n + altSign n * a n)
    (nonneg : ∀ n, 0 ≤ a n)
    (decreasing : ∀ n, N ≤ n → a (n + 1) ≤ a n)
    {n : Nat} (hn : N ≤ n) (k : Nat) :
    0 ≤ altSign n * (S (n + k) - S n) ∧ altSign n * (S (n + k) - S n) ≤ a n := by
  induction k generalizing n with
  | zero => have := nonneg n; grind
  | succ k ih =>
    have hdec := decreasing n hn
    have hstep := step n
    have hnext := ih (n := n + 1) (by omega)
    rw [show n + (k + 1) = n + 1 + k by omega]
    have flip : altSign (n + 1) = -altSign n := by
      unfold altSign
      split <;> split <;> first | omega | decide
    rw [flip] at hnext
    rw [hstep] at hnext
    unfold altSign at *
    split <;> rename_i hn' <;> simp [hn', Rat.neg_mul] at hnext ⊢ <;> grind

/-- Every longer partial sum lies between the current sum and the next one. -/
def EvenTail (t : Nat → Rat) (radiusSq : Rat) : Prop :=
  ∀ (x : Rat) (N k : Nat), 0 ≤ x → x ^ 2 ≤ radiusSq → 4 ≤ N →
    let correction := altSign N * (evenPartialSum t (N + k) x - evenPartialSum t N x)
    0 ≤ correction ∧ correction ≤ altSign N * (t N * x ^ (2 * N))

private theorem even_tail {w d : Nat → Nat} {c : Nat} (R : Rat)
    (positive : ∀ n, 0 < d n)
    (hw : ∀ n, (w (n + 1) : Rat) * R ≤ (w n : Rat) * c)
    (hd : ∀ n, 4 ≤ n → c * d n ≤ d (n + 1)) :
    EvenTail (fun n => altSign n * ((w n : Rat) / d n)) R := by
  intro x N k hx hr hN
  let a (n : Nat) := (w n : Rat) / d n * x ^ (2 * n)
  let S (n : Nat) := evenPartialSum (fun i => altSign i * ((w i : Rat) / d i)) n x
  have step (n : Nat) : S (n + 1) = S n + altSign n * a n := by
    simp [S, evenPartialSum, List.range_succ, Rat.mul_assoc, a]
  have nonneg (n : Nat) : 0 ≤ a n := by
    apply Rat.mul_nonneg _ (Rat.pow_nonneg hx)
    apply Rat.le_of_mul_le_mul_right _ (Rat.natCast_pos.mpr (positive n))
    rw [Rat.zero_mul, Rat.div_mul_cancel (Rat.ne_of_gt (Rat.natCast_pos.mpr (positive n)))]
    exact Rat.natCast_nonneg
  have decreasing (n : Nat) (hn : 4 ≤ n) : a (n + 1) ≤ a n := by
    have hweight := Rat.le_trans (Rat.mul_le_mul_of_nonneg_left hr Rat.natCast_nonneg) (hw n)
    have hpow : x ^ (2 * (n + 1)) = x ^ (2 * n) * x ^ 2 := by
      rw [show 2 * (n + 1) = 2 * n + 2 by omega, Rat.pow_succ, Rat.pow_succ]
      grind
    unfold a
    rw [hpow]
    exact term_step hweight (hd n hn) (Rat.pow_nonneg hx) (positive _) (positive _)
  have h := alternating_tail step nonneg decreasing hN k
  have sign : altSign N * (altSign N * ((w N : Rat) / d N) * x ^ (2 * N)) = a N := by
    unfold a altSign
    split <;> grind
  exact ⟨h.1, sign.symm ▸ h.2⟩

/-- At n ≥ 4 the factorial grows by at least 9·10. For x² ≤ 40, including a
full rotation, the numerator grows by at most 2·40. -/
theorem factorial_tail_full (s : Nat) (w : Nat → Nat) (growth : ∀ n, w (n + 1) ≤ 2 * w n) :
    EvenTail (factorialTerm s w) 40 := by
  apply even_tail (c := 80) 40 (fun _ => factorial_pos _)
  · intro n
    have h : w (n + 1) * 40 ≤ w n * 80 := by have := growth n; omega
    simpa only [Rat.natCast_mul, Rat.natCast_ofNat] using Rat.natCast_le_natCast.mpr h
  · intro n hn
    rw [show 2 * (n + 1) + s = 2 * n + s + 2 by omega]
    exact factorial_step _ (by omega)

/-- The restriction to [0, 3] used by the cancelling coefficients. -/
theorem factorial_tail (s : Nat) (w : Nat → Nat) (growth : ∀ n, w (n + 1) ≤ 2 * w n) :
    EvenTail (factorialTerm s w) 9 := by
  intro x N k hx hr
  exact factorial_tail_full s w growth x N k hx (Rat.le_trans hr (by decide : (9 : Rat) ≤ 40))

/-- The arctangent term ratio on [0, 1] is x²(2n+1)/(2n+3) ≤ 1. -/
theorem atan_tail : EvenTail atanOverRTerm 1 := by
  exact even_tail (w := fun _ => 1) (d := fun n => 2 * n + 1) (c := 1) 1
    (fun _ => Nat.succ_pos _) (fun _ => Rat.le_refl) (by intro n _; simp; omega)

/-- The absolute exponential tail contracts at least by half for |x| ≤ 1.
Apply this to |x| for either sign of the argument. -/
theorem exp_term_ratio (x : Rat) (n : Nat) (hx : 0 ≤ x) (hx₁ : x ≤ 1) :
    2 * (expM1OverXTerm (n + 1) * x ^ (n + 1)) ≤ expM1OverXTerm n * x ^ n := by
  have hd : 2 * factorial (n + 1) ≤ factorial (n + 1 + 1) := by
    rw [factorial]
    exact Nat.mul_le_mul_right _ (by omega)
  have hw : ((1 : Nat) : Rat) * (2 * x) ≤ ((1 : Nat) : Rat) * ((2 : Nat) : Rat) := by grind
  have h := term_step hw hd (Rat.pow_nonneg (n := n) hx) (factorial_pos _) (factorial_pos _)
  simp only [Rat.natCast_ofNat] at h
  rw [Rat.pow_succ]
  unfold expM1OverXTerm
  grind

/-- Any finite continuation of the exponential sum is within two next-term magnitudes. -/
theorem exp_tail (x : Rat) (N k : Nat) (hx : x.abs ≤ 1) :
    let error := partialSum expM1OverXTerm (N + k) x - partialSum expM1OverXTerm N x
    let radius := 2 * (expM1OverXTerm N * x.abs ^ N)
    (-radius) ≤ error ∧ error ≤ radius := by
  have positive (n : Nat) : 0 ≤ expM1OverXTerm n * x.abs ^ n := by
    apply Rat.mul_nonneg _ (Rat.pow_nonneg Rat.abs_nonneg)
    apply Rat.le_of_mul_le_mul_right _ (Rat.natCast_pos.mpr (factorial_pos (n + 1)))
    rw [Rat.zero_mul, expM1OverXTerm,
      Rat.div_mul_cancel (Rat.ne_of_gt (Rat.natCast_pos.mpr (factorial_pos _)))]
    decide
  have sign (n : Nat) : x ^ n = x.abs ^ n ∨ x ^ n = -(x.abs ^ n) := by
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Rat.pow_succ, Rat.pow_succ]
      rcases Rat.le_total (a := 0) (b := x) with h | h
      · rw [Rat.abs_of_nonneg h] at *
        grind
      · rw [Rat.abs_of_nonpos h] at *
        grind
  induction k generalizing N with
  | zero => have := positive N; grind
  | succ k ih =>
    have hnext := ih (N + 1)
    have hratio := exp_term_ratio x.abs N Rat.abs_nonneg hx
    have hstep : partialSum expM1OverXTerm (N + 1) x =
        partialSum expM1OverXTerm N x + expM1OverXTerm N * x ^ N := by
      simp [partialSum, List.range_succ]
    rw [show N + (k + 1) = N + 1 + k by omega]
    have := positive N
    rcases sign N with h | h <;> rw [h] at hstep <;> rw [hstep] at hnext <;> grind

end Liebe.Series
