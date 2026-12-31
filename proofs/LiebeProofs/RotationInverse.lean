import LiebeProofs.RotationSeries
import LiebeProofs.Diff.GammaLimit

/-! # The inverse series undoes the angular action of jlApply in the limit

Use the two formal cancellations in `Trigonometry`. Evaluating a product of
partial sums introduces terms of high total degree, while multiplying by θ²
shifts the truncation by two places. Both effects tend to zero. -/

namespace Liebe.Series

/-- Absolute convergence of the even factorial series at every rational θ. -/
theorem factorial_absolute (s : Nat) (w : Nat → Nat) (growth : ∀ n, w (n + 1) ≤ 2 * w n)
    (θ : Rat) : Absolute (terms (evenSeries (factorialTerm s w)) θ) := by
  let u := terms (evenSeries (factorialTerm s w)) θ
  let a (n : Nat) := (w n : Rat) / factorial (2 * n + s) * (θ ^ 2) ^ n
  have pos (n : Nat) : 0 ≤ a n := Rat.mul_nonneg (weight_pos _ _) (Rat.pow_nonneg (square_nonneg θ))
  have step (n : Nat) : mass u (2 * (n + 1)) = mass u (2 * n) + a n := by
    have even : u (2 * n) = altSign n * a n := by
      simp only [u, a, terms, evenSeries_even, factorialTerm, even_power, Rat.mul_assoc]
    have odd : u (2 * n + 1) = 0 := by simp [u, terms, evenSeries_odd]
    rw [show 2 * (n + 1) = 2 * n + 1 + 1 by omega, mass, sumTo_next, sumTo_next, even, odd,
      Rat.abs_zero, Rat.add_zero, abs_mul, Rat.abs_of_nonneg (pos n)]
    unfold altSign
    split <;> simp [Rat.abs_neg, Rat.abs_of_nonneg (by decide : (0 : Rat) ≤ 1)]
  obtain ⟨N, hN⟩ := arch (θ ^ 2)
  let m := N + 1
  let C := mass u (2 * m) + 2 * a m
  have bound (k : Nat) : mass u (2 * (m + k)) + 2 * a (m + k) ≤ C := by
    induction k with
    | zero => exact Rat.le_refl
    | succ k ih =>
      have ratio : 2 * a (m + k + 1) ≤ a (m + k) :=
        factorial_ratio s w growth _ (square_nonneg θ) _ (by omega)
          (Rat.le_trans (Rat.le_of_lt hN) (Rat.natCast_le_natCast.mpr (by omega)))
      rw [← Nat.add_assoc, step]
      grind
  refine ⟨C, ?_⟩
  intro n
  have := bound n
  have := pos (m + n)
  have := mass_le u (show n ≤ 2 * (m + n) by omega)
  change mass u n ≤ C
  grind

private theorem Equivalent.sub {u v f g : PS} (h : Equivalent u v) (k : Equivalent f g) :
    Equivalent (fun n => u n - f n) (fun n => v n - g n) := by
  simpa only [Rat.neg_mul, Rat.one_mul, Rat.sub_eq_add_neg] using h.add (k.scale (-1))

private theorem Equivalent.mul_bounded {u v w : PS} (h : Equivalent u v)
    (hw : ∀ n, (w n).abs ≤ 1) : Equivalent (fun n => u n * w n) (fun n => v n * w n) := by
  intro ε he
  obtain ⟨N, hn⟩ := h ε he
  refine ⟨N, ?_⟩
  intro n hN
  rw [show u n * w n - v n * w n = (u n - v n) * w n by grind, abs_mul]
  have := Rat.mul_le_mul_of_nonneg_left (hw n) (Rat.abs_nonneg (x := u n - v n))
  have := hn n hN
  grind

private def eval (θ : Rat) (f : PS) : PS := sumTo (terms f θ)

private theorem eval_sub (θ : Rat) (f g : PS) (n : Nat) :
    eval θ (sub f g) n = eval θ f n - eval θ g n := by
  unfold eval
  rw [← sumTo_sub]
  apply fold_eq
  intro a i _
  unfold terms sub
  grind

private theorem eval_add (θ : Rat) (f g : PS) (n : Nat) :
    eval θ (add f g) n = eval θ f n + eval θ g n := by
  induction n with
  | zero => exact (Rat.zero_add _).symm
  | succ n ih =>
    unfold eval at *
    rw [sumTo_next, ih, sumTo_next (terms f θ), sumTo_next (terms g θ)]
    unfold terms add
    grind

private theorem eval_scale (θ c : Rat) (f : PS) (n : Nat) :
    eval θ (smul c f) n = c * eval θ f n := by
  unfold eval
  rw [← sumTo_scale]
  apply fold_eq
  intro a i _
  simp only [terms, smul, Rat.mul_assoc]

private theorem eval_shift (θ : Rat) (f : PS) (n : Nat) :
    eval θ (shiftUp 2 f) (n + 2) = θ ^ 2 * eval θ f n := by
  unfold eval
  rw [sumTo_head, sumTo_head, ← sumTo_scale]
  simp [terms, shiftUp, Rat.zero_add]
  apply fold_eq
  intro a i _
  simp [Rat.pow_succ]
  grind

private theorem eval_one (θ : Rat) (n : Nat) : eval θ one (n + 1) = 1 := by
  induction n with
  | zero => simp [eval, sumTo, terms, one, Rat.zero_add]
  | succ n ih =>
    unfold eval at *
    rw [sumTo_next, ih]
    simp [terms, one, Rat.add_zero]

private theorem eval_zero (θ : Rat) (n : Nat) : eval θ (fun _ => 0) n = 0 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold eval at *
    rw [sumTo_next, ih]
    simp [terms, Rat.add_zero]

private theorem eval_even (θ : Rat) (f : PS) (n : Nat) :
    eval θ (evenSeries f) n = evenPartialSum f ((n + 1) / 2) θ := by
  unfold eval
  obtain ⟨i, rfl | rfl⟩ : ∃ i, n = 2 * i ∨ n = 2 * i + 1 := ⟨n / 2, by omega⟩
  · rw [partial_even, show (2 * i + 1) / 2 = i by omega]
  · rw [show (2 * i + 1 + 1) / 2 = i + 1 by omega, ← partial_even,
      show 2 * (i + 1) = 2 * i + 1 + 1 by omega, sumTo_next _ (2 * i + 1)]
    simp [terms, evenSeries_odd, Rat.add_zero]

/-- The two scalar residuals in `So3Jacobian.product_form` tend to zero.
The indices count n + 2 terms in the Jacobian and n terms in γ. -/
theorem inverse_residuals {θ : Rat} (hθ : θ ^ 2 ≤ 12) :
    let a := fun n => evenPartialSum oneMinusCosTerm ((n + 2) / 2) θ
    let b := fun n => evenPartialSum thetaMinusSinTerm ((n + 1) / 2) θ
    let g := fun n => partialSum gamma n θ
    Equivalent (fun n => a n - 1/2 - θ ^ 2 * (a n * g n - b n * (1/2))) (fun _ => 0) ∧
    Equivalent (fun n => b n + g n - a n * (1/2) - θ ^ 2 * (b n * g n)) (fun _ => 0) := by
  let a := evenSeries oneMinusCosTerm
  let b := evenSeries thetaMinusSinTerm
  have ha : Absolute (terms a θ) := factorial_absolute 2 (fun _ => 1) (by intro n; omega) θ
  have hb : Absolute (terms b θ) := factorial_absolute 3 (fun _ => 1) (by intro n; omega) θ
  have hz : (θ / 2) ^ 2 ≤ 3 := by grind
  have hg := gamma_absolute hz
  have gb (n : Nat) : (eval θ gamma n).abs ≤ 1 :=
    Rat.le_trans (sumTo_abs_le _ _) (Rat.le_trans (gamma_mass hz n) (by decide +kernel))
  have a₁ : Equivalent (eval θ a) (fun n => eval θ a (n + 1)) :=
    ha.cauchy.reindex (by intro n; omega)
  have a₂ : Equivalent (eval θ a) (fun n => eval θ a (n + 2)) :=
    ha.cauchy.reindex (by intro n; omega)
  have b₂ : Equivalent (eval θ b) (fun n => eval θ b (n + 2)) :=
    hb.cauchy.reindex (by intro n; omega)
  have g₂ : Equivalent (eval θ gamma) (fun n => eval θ gamma (n + 2)) :=
    hg.cauchy.reindex (by intro n; omega)
  have ag : Equivalent (eval θ (mul a gamma))
      (fun n => eval θ a (n + 1) * eval θ gamma n) :=
    (cauchy_product ha hg).2.trans (a₁.mul_bounded gb)
  have bg : Equivalent (eval θ (mul b gamma)) (fun n => eval θ b n * eval θ gamma n) :=
    (cauchy_product hb hg).2
  have k (n : Nat) : eval θ a (n + 2) - 1/2 -
      θ ^ 2 * (eval θ (mul a gamma) n - (1/2) * eval θ b n) = 0 := by
    have h := congrArg (fun f => eval θ f (n + 2)) inverse_coefficient_k
    simpa only [eval_sub, eval_scale, eval_shift, eval_one, eval_zero, Rat.mul_one, a, b] using h
  have k₂ (n : Nat) : eval θ b (n + 2) + eval θ gamma (n + 2) -
      (1/2) * eval θ a (n + 2) - θ ^ 2 * eval θ (mul b gamma) n = 0 := by
    have h := congrArg (fun f => eval θ f (n + 2)) inverse_coefficient_k2
    simpa only [eval_sub, eval_add, eval_scale, eval_shift, eval_zero, a, b] using h
  have a₁₂ := a₁.symm.trans a₂
  constructor
  · have h := a₁₂.sub (ag.symm.scale (θ ^ 2))
    intro ε he
    obtain ⟨N, hn⟩ := h ε he
    refine ⟨N, ?_⟩
    intro n hN
    have eq := k n
    have hp := abs_le.mp (hn n hN)
    unfold a b at eq
    unfold a at hp
    simp only [eval_even] at eq hp
    change (_ - θ ^ 2 * (_ * eval θ gamma n - _) - 0).abs ≤ ε
    exact abs_le.mpr (by grind)
  · have h := ((b₂.add g₂).sub (a₁₂.scale (1/2))).sub (bg.symm.scale (θ ^ 2))
    intro ε he
    obtain ⟨N, hn⟩ := h ε he
    refine ⟨N, ?_⟩
    intro n hN
    have eq := k₂ n
    have hp := abs_le.mp (hn n hN)
    unfold a b at eq hp
    simp only [eval_even] at eq hp
    change (_ + eval θ gamma n - _ - θ ^ 2 * (_ * eval θ gamma n) - 0).abs ≤ ε
    exact abs_le.mpr (by grind)

theorem Equivalent.tendsTo_const {u : PS} {c : Rat} (h : Equivalent u (fun _ => c)) :
    TendsTo u (fun q => q < c) := by
  constructor
  · exact ⟨⟨c - 1, by grind⟩, ⟨c, fun h => Rat.lt_irrefl h⟩,
      fun p q hp hq => by grind, fun p hp => ⟨(c + p)/2, by grind, by grind⟩⟩
  · intro ε he
    obtain ⟨N, hn⟩ := h ε he
    refine ⟨N, ?_⟩
    intro n hN
    have := abs_le.mp (hn n hN)
    exact ⟨fun q hq => by grind, fun q hq => by grind⟩

end Liebe.Series

namespace Liebe.Jacobian

open Lie Series

/-- An n-term approximation of the inverse angular block. -/
def rotationInverse (ω : V3 Rat) (θ : Rat) (n : Nat) : M3 Rat :=
  let k := M3.skew ω
  M3.one.add ((k.smul (-(1/2))).add ((k.mul k).smul (partialSum gamma n θ)))

/-- Coordinatewise convergence to a rational vector. -/
def VectorLimit (u : Nat → V3 Rat) (v : V3 Rat) : Prop :=
  TendsTo (fun n => (u n).x) (fun q => q < v.x) ∧
  TendsTo (fun n => (u n).y) (fun q => q < v.y) ∧
  TendsTo (fun n => (u n).z) (fun q => q < v.z)

private theorem affine_vector_limit {p q : PS} (hp : Equivalent p (fun _ => 0))
    (hq : Equivalent q (fun _ => 0)) (v a b : V3 Rat) :
    VectorLimit (fun n => v.add ((a.smul (p n)).add (b.smul (q n)))) v := by
  have coord (x y z : Rat) :
      TendsTo (fun n => x + (p n * y + q n * z)) (fun r => r < x) := by
    apply Equivalent.tendsTo_const
    intro ε he
    obtain ⟨N, hn⟩ := ((hp.scale y).add (hq.scale z)) ε he
    refine ⟨N, ?_⟩
    intro n hN
    have := abs_le.mp (hn n hN)
    exact abs_le.mpr (by grind)
  exact ⟨coord _ _ _, coord _ _ _, coord _ _ _⟩

private theorem commute (ω : V3 Rat) (a b g : Rat) :
    let k := M3.skew ω
    let j := M3.one.add ((k.smul a).add ((k.mul k).smul b))
    let i := M3.one.add ((k.smul (-(1/2))).add ((k.mul k).smul g))
    j.mul i = i.mul j := by
  dsimp only
  lin_ring

/-- For rational θ with θ² = ω·ω ≤ 12, the inverse coefficient tends to the
oracle's quotient. Composing the truncated angular blocks in either order
converges to the identity on every rational input, including θ = 0. -/
theorem jlApply_rotation_inverse (ζ η : Tangent Rat) (θ : Rat)
    (h : θ ^ 2 = So3Jacobian.sq ζ.ω) (hθ : θ ^ 2 ≤ 12) :
    let i := rotationInverse ζ.ω θ
    TendsTo (fun n => partialSum gamma n θ) (gammaValue (θ / 2)) ∧
    VectorLimit (fun n => (jlApply (n + 2) ζ {η with ω := (i n).app η.ω}).ω) η.ω ∧
    VectorLimit (fun n => (i n).app (jlApply (n + 2) ζ η).ω) η.ω := by
  let i := rotationInverse ζ.ω θ
  let a (n : Nat) := evenPartialSum oneMinusCosTerm ((n + 2) / 2) θ
  let b (n : Nat) := evenPartialSum thetaMinusSinTerm ((n + 1) / 2) θ
  let g (n : Nat) := partialSum gamma n θ
  let p (n : Nat) := a n - 1/2 - θ ^ 2 * (a n * g n - b n * (1/2))
  let q (n : Nat) := b n + g n - a n * (1/2) - θ ^ 2 * (b n * g n)
  let k := M3.skew ζ.ω
  let j (n : Nat) := M3.one.add ((k.smul (a n)).add ((k.mul k).smul (b n)))
  have block (n : Nat) (ξ : Tangent Rat) : (jlApply (n + 2) ζ ξ).ω = (j n).app ξ.ω :=
    jlApply_even ζ ξ θ h (n + 1)
  have order (n : Nat) : (i n).mul (j n) = (j n).mul (i n) := (commute ζ.ω _ _ _).symm
  have product (n : Nat) : ((j n).mul (i n)).app η.ω =
      η.ω.add (((k.app η.ω).smul (p n)).add (((k.mul k).app η.ω).smul (q n))) := by
    have eq := So3Jacobian.product_form ζ.ω (a n) (b n) (1/2) (g n)
    rw [← h] at eq
    change (j n).mul (i n) = M3.one.add ((k.smul (p n)).add ((k.mul k).smul (q n))) at eq
    rw [eq]
    lin_ring
  obtain ⟨hp, hq⟩ := inverse_residuals hθ
  have ht := affine_vector_limit (p := p) (q := q) hp hq η.ω (k.app η.ω) ((k.mul k).app η.ω)
  refine ⟨gamma_series_limit hθ, ?_, ?_⟩
  · simp only [block, ← M3.app_mul]
    exact (funext product).symm ▸ ht
  · simp only [block, ← M3.app_mul]
    change VectorLimit (fun n => ((i n).mul (j n)).app η.ω) η.ω
    simp only [order, product]
    exact ht

end Liebe.Jacobian
