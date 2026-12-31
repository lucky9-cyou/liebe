import LiebeProofs.Se23

/-! # Finite homogeneous matrix exponentials

With N positive powers, the linear block of the exponential of [[A,v],[0,0]]
is I + A W and the last column is Wv, where W contains N terms of the
integrated series. The proof compares direct matrix multiplication with
the three coefficients in `Exp.wCoeffs` at every order.

For similarities, the separate rotation and scale come from the series
for K and σI. Their product contains extra terms of total degree above N.
`linear_block` proves equality through total degree N. The oracle also
compares the separately truncated product to the joint series numerically. -/

namespace Liebe.Exp

open Lie Jacobian

/-- X^(n+1) for a generator with zero bottom row. -/
def positivePower {α : Type} [Lean.Grind.CommRing α] (X : Gen α) : Nat → Gen α
  | 0 => X
  | n + 1 =>
    let Y := positivePower X n
    ⟨X.A.mul Y.A, X.A.app Y.b⟩

/-- The first three rows of I + X + ⋯ + X^N/N!. The bottom row stays [0,0,0,1]. -/
def genExp (X : Gen Rat) : Nat → Gen Rat
  | 0 => ⟨M3.one, V3.zero⟩
  | n + 1 =>
    let Y := genExp X n
    let P := positivePower X n
    let c := Series.exp (n + 1)
    ⟨Y.A.add (P.A.smul c), Y.b.add (P.b.smul c)⟩

private theorem power_left (ω : V3 Rat) (σ : Rat) (n : Nat) :
    diagonalPower ω σ (n + 1) =
      ((M3.skew ω).add (M3.smul σ M3.one)).mul (diagonalPower ω σ n) := by
  induction n with
  | zero =>
    rw [diagonalPower_succ]
    simp only [diagonalPower, kpow, KPoly.toM3]
    lin_ring
  | succ n ih =>
    rw [diagonalPower_succ, ih, M3.mul_assoc, ← diagonalPower_succ, ih]

/-- The (n+1)st power has columns A^(n+1) and A^n v where A = σI + K. -/
theorem power_blocks (ζ : Tangent Rat) (n : Nat) :
    positivePower ζ.gen n =
      ⟨ζ.gen.A.mul (diagonalPower ζ.ω ζ.σ n), (diagonalPower ζ.ω ζ.σ n).app ζ.v⟩ := by
  induction n with
  | zero =>
    simp only [positivePower, Tangent.gen, diagonalPower, kpow, KPoly.toM3, Gen.mk.injEq]
    constructor <;> lin_ring
  | succ n ih =>
    rw [positivePower, ih, power_left, M3.app_mul]
    rfl

/-- W is `Exp.wCoeffs` converted to a matrix via `Jacobian.diagonal`. -/
theorem genExp_blocks (ζ : Tangent Rat) (N : Nat) :
    let W := diagonal ζ.ω ζ.σ N
    genExp ζ.gen N = ⟨M3.one.add (ζ.gen.A.mul W), W.app ζ.v⟩ := by
  induction N with
  | zero =>
    change Gen.mk M3.one V3.zero =
      ⟨M3.one.add (ζ.gen.A.mul ((KPoly.mk 0 0 0).toM3 ζ.ω)),
        ((KPoly.mk 0 0 0).toM3 ζ.ω).app ζ.v⟩
    simp only [KPoly.toM3, Gen.mk.injEq]
    constructor <;> lin_ring
  | succ n ih =>
    simp only [genExp, ih, power_blocks, diagonal_succ, Series.exp, Gen.mk.injEq]
    constructor <;> lin_ring

/-- I + K J with J = W(0,ω), through degree N. -/
def rotation (ω : V3 Rat) (N : Nat) : M3 Rat :=
  M3.one.add ((M3.skew ω).mul (diagonal ω 0 N))

/-- The SE(3) exponential has rotation I + K J and translation Jv. -/
theorem rigid_exp (ω v : V3 Rat) (N : Nat) :
    genExp ⟨M3.skew ω, v⟩ N = ⟨rotation ω N, (diagonal ω 0 N).app v⟩ := by
  have h := genExp_blocks ⟨v, ω, 0⟩ N
  have hk : (M3.skew ω).add (M3.smul 0 M3.one) = M3.skew ω := by lin_ring
  simpa only [Tangent.gen, hk, rotation] using h

/-- A pure dilation has the scalar exponential series on the diagonal. -/
theorem scale_exp (σ : Rat) (N : Nat) :
    genExp ⟨M3.one.smul σ, V3.zero⟩ N =
      ⟨M3.one.smul (Series.partialSum Series.exp (N + 1) σ), V3.zero⟩ := by
  have power (n : Nat) : positivePower ⟨M3.one.smul σ, V3.zero⟩ n =
      ⟨M3.one.smul (σ ^ (n + 1)), V3.zero⟩ := by
    induction n with
    | zero => rw [Rat.pow_one]; rfl
    | succ n ih =>
      rw [positivePower, ih, Rat.pow_succ]
      simp only [Gen.mk.injEq]
      constructor <;> lin_ring
  induction N with
  | zero =>
    have one : Series.partialSum Series.exp 1 σ = 1 := by
      simp [Series.partialSum, List.range_succ, Series.exp, Series.factorial]
      decide +kernel
    rw [one, genExp]
    simp only [Gen.mk.injEq]
    exact ⟨by lin_ring, trivial⟩
  | succ n ih =>
    have step : Series.partialSum Series.exp (n + 1 + 1) σ =
        Series.partialSum Series.exp (n + 1) σ + Series.exp (n + 1) * σ ^ (n + 1) := by
      simp [Series.partialSum, List.range_succ]
    rw [genExp, ih, power, step]
    simp only [Gen.mk.injEq]
    constructor <;> lin_ring

/-- The three separately truncated components used by the Sim(3) oracle. -/
def sim3 (ζ : Tangent Rat) (N : Nat) : Sim3 Rat :=
  ⟨rotation ζ.ω N, (diagonal ζ.ω ζ.σ N).app ζ.v, Series.partialSum Series.exp (N + 1) ζ.σ⟩

/-- Translation uses the full generator. Rotation and scale use its two linear summands. -/
theorem sim3_exp (ζ : Tangent Rat) (N : Nat) :
    let g := sim3 ζ N
    let W := diagonal ζ.ω ζ.σ N
    genExp ζ.gen N = ⟨M3.one.add (ζ.gen.A.mul W), g.t⟩ ∧
    genExp ⟨M3.skew ζ.ω, V3.zero⟩ N = ⟨g.R, V3.zero⟩ ∧
    genExp ⟨M3.one.smul ζ.σ, V3.zero⟩ N = ⟨M3.one.smul g.s, V3.zero⟩ := by
  refine ⟨genExp_blocks ζ N, ?_, scale_exp ζ.σ N⟩
  rw [rigid_exp]
  exact congrArg (Gen.mk _) (by lin_ring)

/-! ## Product by total degree -/

private theorem factorial_pos (n : Nat) : 0 < Series.factorial n := by
  induction n with
  | zero => decide
  | succ n ih => exact Nat.mul_pos (Nat.succ_pos n) ih

private theorem exp_weight (n : Nat) : Series.exp n * (Series.factorial n : Rat) = 1 :=
  Rat.div_mul_cancel (Rat.ne_of_gt (Rat.natCast_pos.mpr (factorial_pos _)))

/-- Every coefficient of the exponential series is nonnegative. -/
theorem weight_nonneg (n : Nat) : 0 ≤ Series.exp n := by
  apply Rat.le_of_mul_le_mul_right _ (Rat.natCast_pos.mpr (factorial_pos n))
  rw [Rat.zero_mul, exp_weight]
  decide

/-- Multiplying by the degree shifts the factorial weight down by one. -/
theorem weight_step (n : Nat) : Series.exp (n + 1) * (↑(n + 1 : Nat) : Rat) = Series.exp n := by
  have h := exp_weight (n + 1)
  rw [Series.factorial, Rat.natCast_mul] at h
  have := exp_weight n
  grind

/-- Σ_{j=0}^n f(i+j,n−j). Taking i = 0 gives the Cauchy product at degree n. -/
def convolution (f : Nat → Nat → M3 Rat) (i : Nat) : Nat → M3 Rat
  | 0 => f i 0
  | n + 1 => (f i (n + 1)).add (convolution f (i + 1) n)

/-- Multiply the diagonal sum by its total degree and split it between
the two factors. Starting at i > 0 leaves one boundary term. -/
private theorem convolution_step (f : Nat → Nat → M3 Rat) (K : M3 Rat) (σ : Rat)
    (hs : ∀ i j, (f (i + 1) j).smul (↑(i + 1 : Nat) : Rat) = (f i j).smul σ)
    (hr : ∀ i j, (f i (j + 1)).smul (↑(j + 1 : Nat) : Rat) = K.mul (f i j)) (i n : Nat) :
    (convolution f i (n + 1)).smul (↑(i + n + 1 : Nat) : Rat) =
      ((f i (n + 1)).smul (i : Rat)).add ((K.add (M3.one.smul σ)).mul (convolution f i n)) := by
  induction n generalizing i with
  | zero =>
    have s := hs i 0
    have r := hr i 0
    simp only [convolution, Rat.natCast_add, Rat.natCast_ofNat, M3.mul, M3.smul, M3.add,
      M3.one, M3.mk.injEq] at s r ⊢
    grind
  | succ n ih =>
    have s := hs i (n + 1)
    have r := hr i (n + 1)
    have h := ih (i + 1)
    rw [convolution, convolution.eq_2 f i n]
    simp only [Rat.natCast_add, Rat.natCast_ofNat, M3.mul, M3.smul, M3.add, M3.one,
      M3.mk.injEq] at s r h ⊢
    grind

private theorem cancel_smul {X Y : M3 Rat} (c : Rat) (hc : c ≠ 0) (h : X.smul c = Y.smul c) :
    X = Y := by
  have := Rat.inv_mul_cancel c hc
  calc
    X = (X.smul c).smul c⁻¹ := by lin_ring
    _ = (Y.smul c).smul c⁻¹ := by rw [h]
    _ = Y := by lin_ring

/-- The term σ^i K^j / (i! j!) of the product of the scale and rotation series. -/
def scaleRotationTerm (ω : V3 Rat) (σ : Rat) (i j : Nat) : M3 Rat :=
  (diagonalPower ω 0 j).smul (Series.exp i * σ ^ i * Series.exp j)

/-- At every total degree n, the Cauchy product of the two series equals
(σI + K)^n / n!, including all mixed powers. -/
theorem scale_rotation (ω : V3 Rat) (σ : Rat) (n : Nat) :
    convolution (scaleRotationTerm ω σ) 0 n = (diagonalPower ω σ n).smul (Series.exp n) := by
  let f := scaleRotationTerm ω σ
  have hs (i j : Nat) : (f (i + 1) j).smul (↑(i + 1 : Nat) : Rat) = (f i j).smul σ := by
    have := weight_step i
    simp only [f, scaleRotationTerm, Rat.pow_succ]
    lin_ring
  have hr (i j : Nat) : (f i (j + 1)).smul (↑(j + 1 : Nat) : Rat) = (M3.skew ω).mul (f i j) := by
    have := weight_step j
    simp only [f, scaleRotationTerm, power_left]
    lin_ring
  induction n with
  | zero =>
    have h : Series.exp 0 = 1 := by decide +kernel
    simp only [convolution, scaleRotationTerm, h, diagonalPower, kpow, Rat.pow_zero]
    lin_ring
  | succ n ih =>
    have h := convolution_step f (M3.skew ω) σ hs hr 0 n
    simp only [Nat.zero_add, f, ih, Rat.natCast_ofNat] at h
    have hw := weight_step n
    apply cancel_smul (↑(n + 1 : Nat) : Rat) (Rat.ne_of_gt (Rat.natCast_pos.mpr (Nat.succ_pos _)))
    rw [h, power_left]
    lin_ring

/-- The linear block of the joint exponential agrees with the terms of sR
through total degree N. -/
theorem linear_block (ζ : Tangent Rat) (N : Nat) :
    (genExp ζ.gen N).A = (List.range (N + 1)).foldl
      (fun t n => t.add (convolution (scaleRotationTerm ζ.ω ζ.σ) 0 n)) M3.zero := by
  induction N with
  | zero =>
    have h : Series.exp 0 = 1 := by decide +kernel
    simp only [genExp, List.range_succ, List.range_zero, List.foldl_append, List.foldl_nil,
      List.foldl_cons, scale_rotation, diagonalPower, kpow, KPoly.toM3, h]
    lin_ring
  | succ n ih =>
    rw [List.range_succ, List.foldl_append, ← ih, genExp, power_blocks]
    simp only [List.foldl_cons, List.foldl_nil, scale_rotation, power_left, Tangent.gen]

/-! ## Extended poses -/

/-- The two vector columns of SE₂(3) share the same integrated rotation J. -/
def se23 (ξ : Se23.Tangent Rat) (N : Nat) : M3 Rat × V3 Rat × V3 Rat :=
  let J := diagonal ξ.ω 0 N
  (rotation ξ.ω N, J.app ξ.v, J.app ξ.p)

private def se23Power (ξ : Se23.Tangent Rat) : Nat → M3 Rat × V3 Rat × V3 Rat
  | 0 => (M3.skew ξ.ω, ξ.v, ξ.p)
  | n + 1 =>
    let (A, v, p) := se23Power ξ n
    let K := M3.skew ξ.ω
    (K.mul A, K.app v, K.app p)

/-- Direct 5 × 5 series. Only the first three rows change from the identity. -/
def se23Series (ξ : Se23.Tangent Rat) : Nat → M3 Rat × V3 Rat × V3 Rat
  | 0 => (M3.one, V3.zero, V3.zero)
  | n + 1 =>
    let (R, v, p) := se23Series ξ n
    let (A, u, w) := se23Power ξ n
    let c := Series.exp (n + 1)
    (R.add (A.smul c), v.add (u.smul c), p.add (w.smul c))

/-- Keep the rotation and one vector column of the extended pose. -/
def projectColumn (position : Bool) (rows : M3 Rat × V3 Rat × V3 Rat) : Gen Rat :=
  ⟨rows.1, if position then rows.2.2 else rows.2.1⟩

/-- Both bottom rows of the generator vanish, so projecting onto either
vector column commutes with taking powers and summing them. -/
theorem se23_project (ξ : Se23.Tangent Rat) (N : Nat) (position : Bool) :
    let X : Gen Rat := ⟨M3.skew ξ.ω, if position then ξ.p else ξ.v⟩
    projectColumn position (se23Series ξ N) = genExp X N := by
  intro X
  have power (n : Nat) : projectColumn position (se23Power ξ n) = positivePower X n := by
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [positivePower, ← ih, se23Power]
      cases position <;> rfl
  induction N with
  | zero => cases position <;> rfl
  | succ n ih =>
    rw [genExp, ← ih, ← power, se23Series]
    cases position <;> rfl

/-- The degree-N matrix exponential is (I + KJ, Jv, Jp) including at N = 0. -/
theorem se23_exp (ξ : Se23.Tangent Rat) (N : Nat) :
    se23Series ξ N = se23 ξ N := by
  have hv := se23_project ξ N false
  have hp := se23_project ξ N true
  simp only [projectColumn, Bool.false_eq_true, ↓reduceIte, rigid_exp, Gen.mk.injEq] at hv hp
  exact Prod.ext hv.1 (Prod.ext hv.2 hp.2)

end Liebe.Exp
