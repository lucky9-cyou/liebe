/-! # Tier 2: small-angle series coefficients (design doc §3.4, `series.rs`)

Every removable-singularity coefficient in `liebe_core::series` switches to a truncated Taylor
polynomial near zero. This file recomputes those polynomials from first principles with exact
rational power series and checks them against the literals used in `series.rs` and in the
design doc. Power series are coefficient functions `Nat → Rat`; each claim compares finitely
many coefficients and is closed by kernel evaluation (`decide +kernel`), so nothing here is
trusted beyond the Lean kernel.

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

/-- `atan(r)/r ≈ 1 − r²/3 + r⁴/5` (`series::atan2_over_y`, with `r = y/x`). -/
theorem atan_over_r :
    let atan : PS := fun k => if k % 2 = 1 then (if k % 4 = 1 then 1 else -1) / (k : Rat) else 0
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
past every truncation `series.rs` uses (the longest, `se3_q`, stops at `x¹⁴`). -/

/-- `(−1)ⁿ` as a rational. -/
def altSign (n : Nat) : Rat := if n % 2 = 0 then 1 else -1

/-- An even power series `Σ tₙ x²ⁿ` from its term formula. -/
def evenSeries (t : Nat → Rat) : PS := fun k => if k % 2 = 0 then t (k / 2) else 0

/-- `(θ − sin θ)/θ³ = Σ (−1)ⁿ θ²ⁿ/(2n + 3)!`. -/
def thetaMinusSinTerm (n : Nat) : Rat := altSign n / (factorial (2 * n + 3) : Rat)

/-- `(sin u − u cos u)/u³ = Σ (−1)ⁿ (2n + 2) u²ⁿ/(2n + 3)!` (`series::sin_minus_cos_over_cube`). -/
def sinMinusCosTerm (n : Nat) : Rat :=
  altSign n * ((2 * n + 2 : Nat) : Rat) / (factorial (2 * n + 3) : Rat)

/-- Barfoot's `c₃ = (θ² + 2 cos θ − 2)/(2θ⁴) = Σ (−1)ⁿ θ²ⁿ/(2n + 4)!` (`series::se3_q`). -/
def se3C3Term (n : Nat) : Rat := altSign n / (factorial (2 * n + 4) : Rat)

/-- Barfoot's `c₄ = (2θ − 3 sin θ + θ cos θ)/(2θ⁵) = Σ (−1)ⁿ (n + 1) θ²ⁿ/(2n + 5)!`. -/
def se3C4Term (n : Nat) : Rat :=
  altSign n * ((n + 1 : Nat) : Rat) / (factorial (2 * n + 5) : Rat)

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

end Liebe.Series
