import LiebeProofs.Jacobian
import LiebeProofs.Diff.Trigonometry
import LiebeProofs.Diff.Limits

/-! # The SO(3) block of the oracle's finite Jacobian

For K = [ω]×, pair the terms K²ⁿ⁺¹ and K²ⁿ⁺². The two scalar sums are exactly
the truncations of `Series.oneMinusCosTerm` and `Series.thetaMinusSinTerm`.
The identities `Series.jacobian_half_angles` and `Series.gamma_relation` give
their half-angle relations and that of the inverse at every formal order. -/

namespace Liebe.Jacobian

open Lie Exp Series

/-- Each pair contributes the same scalar power, once to K and once to K². -/
private theorem skew_powers (r : Rat) (n : Nat) :
    kpow r 0 (2 * n + 1) = ⟨0, altSign n * r ^ n, 0⟩ ∧
    kpow r 0 (2 * n + 2) = ⟨0, 0, altSign n * r ^ n⟩ := by
  induction n with
  | zero =>
    simp [kpow, KPoly.mul, altSign]
    grind
  | succ n ih =>
    rw [show 2 * (n + 1) = 2 * n + 2 by omega]
    have odd : kpow r 0 (2 * n + 2 + 1) = ⟨0, altSign (n + 1) * r ^ (n + 1), 0⟩ := by
      rw [kpow, ih.2, altSign_succ, Rat.pow_succ]
      simp only [KPoly.mul, KPoly.mk.injEq]
      grind
    refine ⟨odd, ?_⟩
    rw [kpow, odd]
    simp only [KPoly.mul, KPoly.mk.injEq]
    grind

private theorem w_next (r : Rat) (n : Nat) :
    let k := kpow r 0 n
    let w := 1 / (factorial (n + 1) : Rat)
    let s := wCoeffs 0 r n
    wCoeffs 0 r (n + 1) = (s.1 + w * k.p, s.2.1 + w * k.q, s.2.2 + w * k.r) := by
  simp [wCoeffs, List.range_succ]

private theorem partial_next (t : PS) (r : Rat) (n : Nat) :
    partialSum t (n + 1) r = partialSum t n r + t n * r ^ n := by
  simp [partialSum, List.range_succ]

/-- For n + 1 terms, K gets ⌈n/2⌉ coefficients and K² gets ⌊n/2⌋. -/
theorem rotation_coefficients (r : Rat) (n : Nat) :
    wCoeffs 0 r (n + 1) = (1, partialSum oneMinusCosTerm ((n + 1) / 2) r,
      partialSum thetaMinusSinTerm (n / 2) r) := by
  induction n with
  | zero =>
    change (0 + 1 / (factorial 1 : Rat) * 1, 0 + 1 / (factorial 1 : Rat) * 0,
      0 + 1 / (factorial 1 : Rat) * 0) = ((1 : Rat), (0 : Rat), (0 : Rat))
    decide +kernel
  | succ n ih =>
    rw [w_next, ih]
    obtain ⟨i, rfl | rfl⟩ : ∃ i, n = 2 * i ∨ n = 2 * i + 1 := ⟨n / 2, by omega⟩
    · rw [(skew_powers r i).1, show (2 * i + 1) / 2 = i by omega,
        show (2 * i + 1 + 1) / 2 = i + 1 by omega, show 2 * i / 2 = i by omega,
        partial_next]
      simp only [oneMinusCosTerm, factorialTerm, Rat.natCast_ofNat, Prod.mk.injEq]
      grind
    · rw [(skew_powers r i).2, show (2 * i + 1) / 2 = i by omega,
        show (2 * i + 1 + 1) / 2 = i + 1 by omega,
        show (2 * i + 1 + 1 + 1) / 2 = i + 1 by omega, partial_next thetaMinusSinTerm]
      simp only [thetaMinusSinTerm, factorialTerm, Rat.natCast_ofNat, Prod.mk.injEq]
      grind

/-- The `I + a K + b K²` form of `So3Jacobian.product_form`, with no need for
a rational square root of ω · ω. -/
theorem rotation_diagonal (ω : V3 Rat) (n : Nat) :
    let a := partialSum oneMinusCosTerm ((n + 1) / 2) (So3Jacobian.sq ω)
    let b := partialSum thetaMinusSinTerm (n / 2) (So3Jacobian.sq ω)
    let k := M3.skew ω
    diagonal ω 0 (n + 1) = M3.one.add ((k.smul a).add ((k.mul k).smul b)) := by
  simp only [diagonal, rotation_coefficients, KPoly.toM3]
  lin_ring

/-- Exact finite angular action of `jlApply` for any Sim(3) tangents. This includes
an unpaired final term, either sign of ω, and the zero rotation. -/
theorem jlApply_rotation (ζ η : Tangent Rat) (n : Nat) :
    let a := partialSum oneMinusCosTerm ((n + 1) / 2) (So3Jacobian.sq ζ.ω)
    let b := partialSum thetaMinusSinTerm (n / 2) (So3Jacobian.sq ζ.ω)
    let k := M3.skew ζ.ω
    (jlApply (n + 1) ζ η).ω = (M3.one.add ((k.smul a).add ((k.mul k).smul b))).app η.ω := by
  obtain ⟨Q, c, h⟩ := jlApply_blocks ζ n
  rw [h]
  simp only [blocks, rotation_diagonal]

/-- At rational θ these are exactly the oracle's even partial sums. -/
theorem jlApply_even (ζ η : Tangent Rat) (θ : Rat) (h : θ ^ 2 = So3Jacobian.sq ζ.ω) (n : Nat) :
    let a := evenPartialSum oneMinusCosTerm ((n + 1) / 2) θ
    let b := evenPartialSum thetaMinusSinTerm (n / 2) θ
    let k := M3.skew ζ.ω
    (jlApply (n + 1) ζ η).ω = (M3.one.add ((k.smul a).add ((k.mul k).smul b))).app η.ω := by
  rw [jlApply_rotation, ← h, even_partial_sq, even_partial_sq]

private theorem squared_nonneg (ω : V3 Rat) : 0 ≤ So3Jacobian.sq ω := by
  have square (x : Rat) : 0 ≤ x * x := by
    rcases Rat.le_total (a := 0) (b := x) with h | h
    · exact Rat.mul_nonneg h h
    · have := Rat.mul_nonneg (Rat.neg_le_neg h) (Rat.neg_le_neg h)
      grind
  exact Rat.add_nonneg (Rat.add_nonneg (square _) (square _)) (square _)

private theorem scale_cauchy {u : Nat → Rat} (h : Cauchy u) (a : Rat) (k : Nat) :
    Cauchy (fun n => a * u ((n + k) / 2)) := by
  intro ε hε
  by_cases ha : a = 0
  · subst a
    exact ⟨0, by intros; grind⟩
  have pos := Rat.abs_pos_iff.mpr ha
  obtain ⟨N, hN⟩ := h (ε / a.abs) (Rat.mul_pos hε (Rat.inv_pos.mpr pos))
  refine ⟨2 * N, ?_⟩
  intro i j hi hj
  have bound := Rat.mul_le_mul_of_nonneg_left
    (hN ((i + k) / 2) ((j + k) / 2) (by omega) (by omega)) (Rat.abs_nonneg (x := a))
  have rev := Rat.mul_le_mul_of_nonneg_left
    (hN ((j + k) / 2) ((i + k) / 2) (by omega) (by omega)) (Rat.abs_nonneg (x := a))
  have := @Rat.div_mul_cancel ε a.abs (Rat.ne_of_gt pos)
  rcases Rat.le_total (a := 0) (b := a) with hn | hn
  · rw [Rat.abs_of_nonneg hn] at *
    grind
  · rw [Rat.abs_of_nonpos hn] at *
    grind

private theorem affine_limit {u v : Nat → Rat} (hu : Cauchy u) (hv : Cauchy v)
    (c a b : Rat) :
    let w := fun n => c + a * u ((n + 1) / 2) + b * v (n / 2)
    TendsTo w (limit w) := by
  apply Cauchy.tendsTo
  intro ε hε
  obtain ⟨N, hN⟩ := scale_cauchy hu a 1 (ε / 2) (by grind)
  obtain ⟨M, hM⟩ := scale_cauchy hv b 0 (ε / 2) (by grind)
  refine ⟨N + M, ?_⟩
  intro i j hi hj
  have := hN i j (by omega) (by omega)
  have := hM i j (by omega) (by omega)
  grind

/-- Convergence of all three coordinates, for any rational ω. The limiting
action uses the same two scalar series as the finite block. -/
theorem jlApply_rotation_limit (ζ η : Tangent Rat) :
    let u := fun n => (jlApply (n + 1) ζ η).ω
    TendsTo (fun n => (u n).x) (limit (fun n => (u n).x)) ∧
    TendsTo (fun n => (u n).y) (limit (fun n => (u n).y)) ∧
    TendsTo (fun n => (u n).z) (limit (fun n => (u n).z)) := by
  let k := M3.skew ζ.ω
  let r := So3Jacobian.sq ζ.ω
  have h (n : Nat) : (jlApply (n + 1) ζ η).ω =
      (η.ω.add ((k.app η.ω).smul (partialSum oneMinusCosTerm ((n + 1) / 2) r))).add
        (((k.mul k).app η.ω).smul (partialSum thetaMinusSinTerm (n / 2) r)) := by
    rw [jlApply_rotation]
    simp only [k, r]
    lin_ring
  have a := factorial_cauchy 2 (fun _ => 1) (by intro n; omega) r (squared_nonneg _)
  have b := factorial_cauchy 3 (fun _ => 1) (by intro n; omega) r (squared_nonneg _)
  have coord (c d e : Rat) :
      let w := fun n => c + partialSum oneMinusCosTerm ((n + 1) / 2) r * d +
        partialSum thetaMinusSinTerm (n / 2) r * e
      TendsTo w (limit w) := by
    simpa only [oneMinusCosTerm, thetaMinusSinTerm, Rat.mul_comm d, Rat.mul_comm e] using
      affine_limit a b c d e
  simp only [h, V3.add, V3.smul]
  exact ⟨coord _ _ _, coord _ _ _, coord _ _ _⟩

end Liebe.Jacobian
