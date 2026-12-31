import LiebeProofs.Pga.Algebra

/-! # Tier 1: plane-based PGA `R(3,0,1)` (design doc §3.1–3.3)

Every theorem is a polynomial identity over an arbitrary commutative ring, possibly under
polynomial hypotheses, discharged by `grind`'s ring solver after unfolding to components.
The generated product table (`Pga/Algebra.lean`) is not trusted: `gp_assoc`, the generator
rules and the basis words below pin it to `R(3,0,1)` with the storage basis of
`docs/decisions.md`. -/

namespace Liebe.Pga.MV

variable {α : Type} [Lean.Grind.CommRing α]

@[simp] theorem mul_def (a b : MV α) : a * b = gp a b := rfl
@[simp] theorem add_def (a b : MV α) : a + b = add a b := rfl
@[simp] theorem sub_def (a b : MV α) : a - b = sub a b := rfl
@[simp] theorem neg_def (a : MV α) : -a = neg a := rfl
@[simp] theorem smul_def (k : α) (a : MV α) : k * a = smul k a := rfl

/-! ## Geometric objects in storage order -/

/-- Scalar `k`. -/
def scalar (k : α) : MV α := { (0 : MV α) with s := k }

/-- Plane `ax + by + cz + d = 0`, stored `[e0, e1, e2, e3] = [d, a, b, c]`. -/
def plane (d a b c : α) : MV α := { (0 : MV α) with e0 := d, e1 := a, e2 := b, e3 := c }

/-- Line with direction `[e23, e31, e12]` and moment `[e01, e02, e03]`. -/
def line (d₁ d₂ d₃ m₁ m₂ m₃ : α) : MV α :=
  { (0 : MV α) with e23 := d₁, e31 := d₂, e12 := d₃, e01 := m₁, e02 := m₂, e03 := m₃ }

/-- Homogeneous point `(x, y, z, w)`, stored `[e032, e013, e021, e123]`. -/
def point (x y z w : α) : MV α :=
  { (0 : MV α) with e032 := x, e013 := y, e021 := z, e123 := w }

/-- Motor with rotor lane `p1 = [s, e23, e31, e12]` and ideal lane `p2 = [e0123, e01, e02, e03]`. -/
def motor (s e23 e31 e12 e0123 e01 e02 e03 : α) : MV α :=
  { (0 : MV α) with s, e23, e31, e12, e0123, e01, e02, e03 }

/-- Rotor of the quaternion `(w, x, y, z)`: `p1 = [w, −x, −y, −z]` (`docs/decisions.md`). -/
def rotor (w x y z : α) : MV α := motor w (-x) (-y) (-z) 0 0 0 0

/-- Translator with ideal lane `[0, u₁, u₂, u₃]`; it translates by `t = −2u`. -/
def translator (u₁ u₂ u₃ : α) : MV α := motor 1 0 0 0 0 u₁ u₂ u₃

/-- Inverse complement `x⁻⋆ = (−1)^{k(4−k)} x⋆`: negates odd grades of the complement. -/
def lcomp (a : MV α) : MV α := involute (rcomp a)

/-- Regressive product (join) `a ∨ b = (a⁻⋆ ∧ b⁻⋆)⋆`. -/
def join (a b : MV α) : MV α := rcomp (wedge (lcomp a) (lcomp b))

/-- Even sandwich `M X M̃`. -/
def sandwich (m x : MV α) : MV α := m * x * reverse m

/-- Odd sandwich by a plane, `R X̂ R` (design doc §3.1 as corrected by the audit, P0-1). -/
def reflect (r x : MV α) : MV α := r * involute x * r

/-- Unfolds every multivector operation to components and closes each with the ring solver. -/
macro "mv_ring" : tactic =>
  `(tactic| (ext <;>
    simp only [zero_def, zero, mul_def, add_def, sub_def, neg_def, smul_def, gp, add, sub, neg, smul, wedge,
      reverse, involute, rcomp, lcomp, join, sandwich, reflect, scalar, plane, line, point,
      motor, rotor, translator, s', e0', e1', e2', e3', e23', e31', e12', e01', e02', e03',
      e032', e013', e021', e123', e0123'] <;>
    grind))

/-! ## The algebra is `R(3,0,1)` -/

/-- The geometric product is associative. -/
theorem gp_assoc (a b c : MV α) : a * b * c = a * (b * c) := by mv_ring

/-- Metric: `e0² = 0`, `e1² = e2² = e3² = 1`. -/
theorem generators_square :
    e0' * e0' = (0 : MV α) ∧ e1' * e1' = scalar (1 : α) ∧ e2' * e2' = scalar (1 : α) ∧
      e3' * e3' = scalar (1 : α) := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;> mv_ring

/-- Distinct generators anticommute. -/
theorem generators_anticommute :
    e0' * e1' = -(e1' * e0' : MV α) ∧ e0' * e2' = -(e2' * e0' : MV α) ∧
      e0' * e3' = -(e3' * e0' : MV α) ∧ e1' * e2' = -(e2' * e1' : MV α) ∧
      e1' * e3' = -(e3' * e1' : MV α) ∧ e2' * e3' = -(e3' * e2' : MV α) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> mv_ring

/-- Each storage basis element is the product of its generator word (`docs/decisions.md`). -/
theorem basis_words :
    (e23' : MV α) = e2' * e3' ∧ (e31' : MV α) = e3' * e1' ∧ (e12' : MV α) = e1' * e2' ∧
      (e01' : MV α) = e0' * e1' ∧ (e02' : MV α) = e0' * e2' ∧ (e03' : MV α) = e0' * e3' ∧
      (e032' : MV α) = e0' * e3' * e2' ∧ (e013' : MV α) = e0' * e1' * e3' ∧
      (e021' : MV α) = e0' * e2' * e1' ∧ (e123' : MV α) = e1' * e2' * e3' ∧
      (e0123' : MV α) = e0' * e1' * e2' * e3' := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> mv_ring

/-- The pseudoscalar is null: `I² = 0`. -/
theorem pseudoscalar_sq : (e0123' : MV α) * e0123' = 0 := by mv_ring

/-! ## Duality (§3.1) -/

/-- The right-complement table: `x ∧ x⋆ = e0123` on every basis element. -/
theorem wedge_rcomp_basis :
    wedge (s' : MV α) (rcomp s') = e0123' ∧ wedge (e0' : MV α) (rcomp e0') = e0123' ∧
      wedge (e1' : MV α) (rcomp e1') = e0123' ∧ wedge (e2' : MV α) (rcomp e2') = e0123' ∧
      wedge (e3' : MV α) (rcomp e3') = e0123' ∧ wedge (e23' : MV α) (rcomp e23') = e0123' ∧
      wedge (e31' : MV α) (rcomp e31') = e0123' ∧ wedge (e12' : MV α) (rcomp e12') = e0123' ∧
      wedge (e01' : MV α) (rcomp e01') = e0123' ∧ wedge (e02' : MV α) (rcomp e02') = e0123' ∧
      wedge (e03' : MV α) (rcomp e03') = e0123' ∧
      wedge (e032' : MV α) (rcomp e032') = e0123' ∧
      wedge (e013' : MV α) (rcomp e013') = e0123' ∧
      wedge (e021' : MV α) (rcomp e021') = e0123' ∧
      wedge (e123' : MV α) (rcomp e123') = e0123' ∧
      wedge (e0123' : MV α) (rcomp e0123') = e0123' := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> mv_ring

/-- The complement of the design doc's table: `e0⋆ = e123`, `e1⋆ = e032`, `e01⋆ = e23`, …. -/
theorem rcomp_table :
    rcomp (e0' : MV α) = e123' ∧ rcomp (e1' : MV α) = e032' ∧ rcomp (e2' : MV α) = e013' ∧
      rcomp (e3' : MV α) = e021' ∧ rcomp (e01' : MV α) = e23' ∧
      rcomp (e02' : MV α) = e31' ∧ rcomp (e03' : MV α) = e12' := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> mv_ring

/-- `x⁻⋆` inverts `x⋆` on both sides, so the odd-grade sign of §3.1 is right. -/
theorem lcomp_rcomp (a : MV α) : lcomp (rcomp a) = a ∧ rcomp (lcomp a) = a := by
  constructor <;> mv_ring

/-! ## Incidence: meet and join (§3.1) -/

/-- Two planes meet in the line with direction `n₁ × n₂` and moment `d₁ n₂ − d₂ n₁`. -/
theorem meet_planes (d a b c d' a' b' c' : α) :
    wedge (plane d a b c) (plane d' a' b' c') =
      line (b * c' - c * b') (c * a' - a * c') (a * b' - b * a')
        (d * a' - d' * a) (d * b' - d' * b) (d * c' - d' * c) := by
  mv_ring

/-- A line through `(x, y, z)` with direction `n` meets the plane `n · p = n · x` at that point,
weighted by `‖n‖²` (line–plane meet gives the incident point). -/
theorem meet_line_plane (x y z n₁ n₂ n₃ : α) :
    wedge (line n₁ n₂ n₃ (y * n₃ - z * n₂) (z * n₁ - x * n₃) (x * n₂ - y * n₁))
        (plane (-(n₁ * x + n₂ * y + n₃ * z)) n₁ n₂ n₃) =
      point ((n₁ * n₁ + n₂ * n₂ + n₃ * n₃) * x) ((n₁ * n₁ + n₂ * n₂ + n₃ * n₃) * y)
        ((n₁ * n₁ + n₂ * n₂ + n₃ * n₃) * z) (n₁ * n₁ + n₂ * n₂ + n₃ * n₃) := by
  mv_ring

/-- Two Euclidean points `p, q` join in the line with direction `q − p` and moment `p × q`. -/
theorem join_points (x y z x' y' z' : α) :
    join (point x y z 1) (point x' y' z' 1) =
      line (x' - x) (y' - y) (z' - z) (y * z' - z * y') (z * x' - x * z') (x * y' - y * x') := by
  mv_ring

/-- A joined line satisfies the Plücker condition `d · m = 0` (§3.1, audit P1-2). -/
theorem join_points_plucker (x y z x' y' z' : α) :
    (x' - x) * (y * z' - z * y') + (y' - y) * (z * x' - x * z') +
      (z' - z) * (x * y' - y * x') = 0 := by
  grind

/-! ## Motors (§3.2) -/

/-- `M M̃ = n₁² + 2β e0123` with `n₁² = s² + e23² + e31² + e12²` and
`β = s e0123 − e23 e01 − e31 e02 − e12 e03`. The design doc's `β` is right, but the
pseudoscalar coefficient of `M M̃` is `2β`, not `β`. -/
theorem motor_mul_reverse (s e23 e31 e12 e0123 e01 e02 e03 : α) :
    let m := motor s e23 e31 e12 e0123 e01 e02 e03
    m * reverse m =
      { (0 : MV α) with
        s := s * s + e23 * e23 + e31 * e31 + e12 * e12
        e0123 := 2 * (s * e0123 - e23 * e01 - e31 * e02 - e12 * e03) } := by
  mv_ring

/-- `M · e0123` moves the rotor lane into the ideal lane as `[s, −e23, −e31, −e12]`. -/
theorem motor_mul_pseudoscalar (s e23 e31 e12 e0123 e01 e02 e03 : α) :
    motor s e23 e31 e12 e0123 e01 e02 e03 * e0123' = motor 0 0 0 0 s (-e23) (-e31) (-e12) := by
  mv_ring

/-- The closed-form normalization of §3.2: with `r = n₁⁻¹` and `α = β r²`,
`p1' = r p1`, `p2' = r (p2 − α [s, −e23, −e31, −e12])`. `r` is passed in so that the
definition stays a ring expression; `Motor::normalized` computes it as `1/√n₁²`. -/
def normalized (s e23 e31 e12 e0123 e01 e02 e03 r : α) : MV α :=
  let β := s * e0123 - e23 * e01 - e31 * e02 - e12 * e03
  let a := β * (r * r)
  motor (r * s) (r * e23) (r * e31) (r * e12)
    (r * (e0123 - a * s)) (r * (e01 + a * e23)) (r * (e02 + a * e31)) (r * (e03 + a * e12))

/-- `normalized` is an exact unit motor whenever `r² n₁² = 1`. -/
theorem motor_normalize (s e23 e31 e12 e0123 e01 e02 e03 r : α)
    (hr : r * r * (s * s + e23 * e23 + e31 * e31 + e12 * e12) = 1) :
    let m := normalized s e23 e31 e12 e0123 e01 e02 e03 r
    m * reverse m = scalar (1 : α) := by
  simp only [normalized]; mv_ring

/-- The normalization is the product `M · n₁⁻¹ (1 − (β / n₁²) e0123)`. -/
theorem motor_normalize_factor (s e23 e31 e12 e0123 e01 e02 e03 r : α) :
    let β := s * e0123 - e23 * e01 - e31 * e02 - e12 * e03
    let a := β * (r * r)
    motor s e23 e31 e12 e0123 e01 e02 e03 * smul r (scalar (1 : α) - smul a e0123') =
      normalized s e23 e31 e12 e0123 e01 e02 e03 r := by
  simp only [normalized]; mv_ring

/-- Reversion is an anti-automorphism, so sandwiches compose: `(AB) X (AB)~ = A (B X B̃) Ã`. -/
theorem reverse_mul (a b : MV α) : reverse (a * b) = reverse b * reverse a := by mv_ring

theorem sandwich_mul (a b x : MV α) : sandwich (a * b) x = sandwich a (sandwich b x) := by
  simp only [sandwich, reverse_mul, gp_assoc]

/-- The rotor of the Hamilton quaternion `(w, x, y, z)` rotates points by the quaternion's
rotation matrix, so `(w, x, y, z) = (s, −e23, −e31, −e12)` is the right correspondence.
Unnormalized: everything is scaled by `n² = w² + x² + y² + z²`. -/
theorem rotor_point (w x y z px py pz pw : α) :
    sandwich (rotor w x y z) (point px py pz pw) =
      point
        ((w * w + x * x - y * y - z * z) * px + 2 * (x * y - w * z) * py +
          2 * (x * z + w * y) * pz)
        (2 * (x * y + w * z) * px + (w * w - x * x + y * y - z * z) * py +
          2 * (y * z - w * x) * pz)
        (2 * (x * z - w * y) * px + 2 * (y * z + w * x) * py +
          (w * w - x * x - y * y + z * z) * pz)
        ((w * w + x * x + y * y + z * z) * pw) := by
  mv_ring

/-- The translator with ideal lane `u` moves points by `t = −2u`; equivalently
`exp(−½ v·e0i) = 1 − ½ v·e0i` translates by `+v`, matching `ξ = [v; ω] ↔ B = −½(v·e0i + ω·e_jk)`. -/
theorem translator_point (u₁ u₂ u₃ px py pz pw : α) :
    sandwich (translator u₁ u₂ u₃) (point px py pz pw) =
      point (px - 2 * u₁ * pw) (py - 2 * u₂ * pw) (pz - 2 * u₃ * pw) pw := by
  mv_ring

/-- The translator is a unit motor. -/
theorem translator_unit (u₁ u₂ u₃ : α) :
    translator u₁ u₂ u₃ * reverse (translator u₁ u₂ u₃) = scalar (1 : α) := by
  mv_ring

/-- Translation is recovered from `M = T R` as `t = −2 ⟨M R̃⟩_{e0i}` for a unit rotor. -/
theorem translation_of_motor (u₁ u₂ u₃ w x y z : α) (h : w * w + x * x + y * y + z * z = 1) :
    translator u₁ u₂ u₃ * rotor w x y z * reverse (rotor w x y z) = translator u₁ u₂ u₃ := by
  mv_ring

/-- An even sandwich preserves the meet: `M (a ∧ b) M̃ = (M a M̃) ∧ (M b M̃)` for planes,
for any unit motor `M = T R`. -/
theorem sandwich_meet_planes (u₁ u₂ u₃ w x y z d a b c d' a' b' c' : α)
    (h : w * w + x * x + y * y + z * z = 1) :
    let m := translator u₁ u₂ u₃ * rotor w x y z
    sandwich m (wedge (plane d a b c) (plane d' a' b' c')) =
      wedge (sandwich m (plane d a b c)) (sandwich m (plane d' a' b' c')) := by
  mv_ring

/-! ## Reflections (§3.1, audit P0-1) -/

/-- Reflecting a point in the plane `z = 0` with `R X̂ R` mirrors it, and flips its weight:
`(x, y, z, w) ↦ (−x, −y, z, −w) ≅ (x, y, −z, w)`. Code must not assume `w > 0` afterwards.
The general plane is `reflect_point_general`. -/
theorem reflect_point (x y z w : α) :
    reflect (plane 0 0 0 1) (point x y z w) = point (-x) (-y) z (-w) := by
  mv_ring

/-- Reflecting a point in any plane `n · p + d = 0` with `R X̂ R` gives the Householder mirror
image `‖n‖² x − 2 (n · x + d w) n` of its Euclidean part with weight `‖n‖² w`, all negated:
the weight flips to `−‖n‖² w`. Dividing by `R² = ‖n‖²` gives `R X̂ R⁻¹`. -/
theorem reflect_point_general (d a b c x y z w : α) :
    let n2 := a * a + b * b + c * c
    let k := 2 * (a * x + b * y + c * z + d * w)
    reflect (plane d a b c) (point x y z w) =
      point (-(n2 * x - k * a)) (-(n2 * y - k * b)) (-(n2 * z - k * c)) (-(n2 * w)) := by
  mv_ring

/-- A reflection negates joins: `‖n‖² f(P ∨ Q) = −(f P ∨ f Q)` with `f = R X̂ R`, so the
normalized reflection `f/‖n‖²` satisfies `f(P ∨ Q) = −(f P ∨ f Q)`. Meets are preserved
(`reflect_meet_planes`); joins are not. -/
theorem reflect_join_points (d a b c x y z w x' y' z' w' : α) :
    let r := plane d a b c
    (a * a + b * b + c * c) * reflect r (join (point x y z w) (point x' y' z' w')) =
      -(join (reflect r (point x y z w)) (reflect r (point x' y' z' w'))) := by
  mv_ring

/-- The odd sandwich `R X̂ R` is an outermorphism on planes (scaled by `R² = ‖n‖²`). -/
theorem reflect_meet_planes (rd ra rb rc d a b c d' a' b' c' : α) :
    let r := plane rd ra rb rc
    (ra * ra + rb * rb + rc * rc) * reflect r (wedge (plane d a b c) (plane d' a' b' c')) =
      wedge (reflect r (plane d a b c)) (reflect r (plane d' a' b' c')) := by
  mv_ring

/-- Hence lines reflect with a **positive** sign, `L ↦ R L R`, while planes and points take
`−R X R`. The design doc's uniform `−R X R⁻¹` is wrong on lines. -/
theorem reflect_line (rd ra rb rc d₁ d₂ d₃ m₁ m₂ m₃ : α) :
    reflect (plane rd ra rb rc) (line d₁ d₂ d₃ m₁ m₂ m₃) =
      plane rd ra rb rc * line d₁ d₂ d₃ m₁ m₂ m₃ * plane rd ra rb rc := by
  mv_ring

/-! ## Similarity scaling (§3.3, audit P0-3) -/

/-- Scaling points by `s` scales the joined line's moment by `s` relative to its direction:
`(d, m) ↦ (d, s m)`, up to the homogeneous factor `s`. -/
theorem join_scaled_points (k x y z x' y' z' : α) :
    join (point (k * x) (k * y) (k * z) 1) (point (k * x') (k * y') (k * z') 1) =
      k * line (x' - x) (y' - y) (z' - z)
        (k * (y * z' - z * y')) (k * (z * x' - x * z')) (k * (x * y' - y * x')) := by
  mv_ring

/-- Scaling points by `s` maps the plane `[d, a, b, c]` to `[s d, a, b, c]`: a scaled point
lies on the scaled plane iff the original point lies on the original plane. -/
theorem scaled_plane_incidence (k d a b c x y z : α) :
    wedge (point (k * x) (k * y) (k * z) 1) (plane (k * d) a b c) =
      k * wedge (point x y z 1) (plane d a b c) := by
  mv_ring

end Liebe.Pga.MV
