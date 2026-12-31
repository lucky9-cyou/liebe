import LiebeProofs.LieSim3

/-! # Tier 2: `Rot6D` and `Rot9D` (design doc §3.5)

## `Rot6D`
Gram–Schmidt `b₁ = a₁/‖a₁‖`, `u₂ = a₂ − (b₁·a₂) b₁`, `b₂ = u₂/‖u₂‖`, `b₃ = b₁ × b₂`.
Norms enter as witnesses `n` with `n² ‖x‖² = 1`, so nondegeneracy is a hypothesis and every
step is a ring identity. `rot6d_derivative` lifts the two witnesses along any direction
with `ε² = 0`. `rot6d_vjp` proves that the Rust pullback is adjoint to this first-order map.
The oracle uses positive inverse norms. Floating-point guards and fallback directions are
outside these identities.

## `Rot9D`
`M = U Σ Vᵀ`, `d = sign det(UVᵀ)`, `R = U diag(1, 1, d) Vᵀ`, so `M = R S` with
`S = V Σ̃ Vᵀ`, `Σ̃ = diag(σ₁, σ₂, dσ₃)`. The design doc's backward pass:
`K = ½(RᵀG − GᵀR)`, `Ω_{ij} = 2(VᵀKV)_{ij}/(σ̃ᵢ + σ̃ⱼ)` solves `Σ̃Ω + ΩΣ̃ = 2VᵀKV`, and
`∂L/∂M = R V Ω Vᵀ`. Proven here:

* `sylvester`: the componentwise solution solves the Sylvester equation (any skew right side);
* `polar_derivative`: for any `dM`, `dR = R W` with `W = V W' Vᵀ`,
  `W'_{ij} = (Vᵀ(RᵀdM − dMᵀR)V)_{ij}/(σ̃ᵢ + σ̃ⱼ)`, together with `dS = RᵀdM − W S`, satisfies
  `dM = dR S + R dS` with `W` skew and `dS` symmetric — the first-order polar decomposition,
  so `dR` is the derivative of `R`;
* `vjp`: `⟨G, dR⟩ = ⟨R V Ω Vᵀ, dM⟩` for every `dM`, i.e. the design doc's gradient is exact.

Divisions by `σ̃ᵢ + σ̃ⱼ` are witnesses `wᵢⱼ` with `(σ̃ᵢ + σ̃ⱼ) wᵢⱼ = 1` (the cut locus
`σ̃ᵢ + σ̃ⱼ = 0` is exactly where they cannot exist). -/

namespace Liebe.Rot

open Liebe.Lie

variable {α : Type} [Lean.Grind.CommRing α]

/-- Frobenius inner product `⟨A, B⟩ = Σ Aᵢⱼ Bᵢⱼ`. -/
def M3.inner (a b : M3 α) : α :=
  a.a₁₁ * b.a₁₁ + a.a₁₂ * b.a₁₂ + a.a₁₃ * b.a₁₃ + a.a₂₁ * b.a₂₁ + a.a₂₂ * b.a₂₂ +
  a.a₂₃ * b.a₂₃ + a.a₃₁ * b.a₃₁ + a.a₃₂ * b.a₃₂ + a.a₃₃ * b.a₃₃

/-! ## `Rot6D` -/

/-- `u · v`. -/
def dot (u v : V3 α) : α := u.x * v.x + u.y * v.y + u.z * v.z

/-- The Gram–Schmidt frame of `(a₁, a₂)`, given inverse norms `n₁ = 1/‖a₁‖`, `n₂ = 1/‖u₂‖`. -/
structure Frame (α : Type) where
  b₁ : V3 α
  b₂ : V3 α
  b₃ : V3 α

/-- `u₂ = a₂ − (b₁ · a₂) b₁`. -/
def residual (b₁ a₂ : V3 α) : V3 α := a₂.sub (b₁.smul (dot b₁ a₂))

def gramSchmidt (a₁ a₂ : V3 α) (n₁ n₂ : α) : Frame α :=
  let b₁ := a₁.smul n₁
  let b₂ := (residual b₁ a₂).smul n₂
  ⟨b₁, b₂, b₁.cross b₂⟩

/-- `R = [b₁, b₂, b₃]` (columns). -/
def Frame.matrix (f : Frame α) : M3 α :=
  ⟨f.b₁.x, f.b₂.x, f.b₃.x, f.b₁.y, f.b₂.y, f.b₃.y, f.b₁.z, f.b₂.z, f.b₃.z⟩

/-- `det [b₁, b₂, b₃] = b₃ · (b₁ × b₂)`. -/
def Frame.det (f : Frame α) : α := dot f.b₃ (f.b₁.cross f.b₂)

/-- Lagrange: `‖u × v‖² = ‖u‖²‖v‖² − (u · v)²`. -/
theorem lagrange (u v : V3 α) : dot (u.cross v) (u.cross v) = dot u u * dot v v - dot u v * dot u v := by
  simp only [dot, V3.cross]; grind

theorem cross_orth (u v : V3 α) : dot u (u.cross v) = 0 ∧ dot v (u.cross v) = 0 := by
  simp only [dot, V3.cross]; constructor <;> grind

/-- `Rot6D` produces a rotation: the frame is orthonormal and `det R = 1`, provided `a₁ ≠ 0`
and `a₂ ∦ a₁` (witnessed by `n₁² ‖a₁‖² = 1` and `n₂² ‖u₂‖² = 1`). -/
theorem rot6d_orthonormal (a₁ a₂ : V3 α) (n₁ n₂ : α) (h₁ : n₁ * n₁ * dot a₁ a₁ = 1)
    (h₂ : n₂ * n₂ * dot (residual (a₁.smul n₁) a₂) (residual (a₁.smul n₁) a₂) = 1) :
    let f := gramSchmidt a₁ a₂ n₁ n₂
    dot f.b₁ f.b₁ = 1 ∧ dot f.b₂ f.b₂ = 1 ∧ dot f.b₃ f.b₃ = 1 ∧
    dot f.b₁ f.b₂ = 0 ∧ dot f.b₁ f.b₃ = 0 ∧ dot f.b₂ f.b₃ = 0 ∧ f.det = 1 := by
  intro f
  have e₁ : dot f.b₁ f.b₁ = 1 := by
    simp only [f, gramSchmidt, dot, V3.smul] at h₁ ⊢; grind
  have e₂ : dot f.b₂ f.b₂ = 1 := by
    simp only [f, gramSchmidt, dot, V3.smul] at h₂ ⊢; grind
  have e₁₂ : dot f.b₁ f.b₂ = 0 := by
    have : dot f.b₁ f.b₂ = n₂ * (dot f.b₁ a₂ - dot f.b₁ a₂ * dot f.b₁ f.b₁) := by
      simp only [f, gramSchmidt, residual, dot, V3.smul, V3.sub]; grind
    rw [this, e₁]; grind
  have e₃ : dot f.b₃ f.b₃ = 1 := by
    have := lagrange f.b₁ f.b₂
    simp only [f, gramSchmidt] at this e₁ e₂ e₁₂ ⊢
    rw [this, e₁, e₂, e₁₂]; grind
  have ⟨o₁, o₂⟩ := cross_orth f.b₁ f.b₂
  refine ⟨e₁, e₂, e₃, e₁₂, o₁, o₂, ?_⟩
  exact e₃

/-! ### First-order Gram–Schmidt -/

/-- In exact arithmetic the second projection used by Rust leaves the residual unchanged.
This also applies to the perturbed unit vector in `rot6d_derivative`. -/
theorem residual_twice (b a : V3 α) (hb : dot b b = 1) :
    residual b (residual b a) = residual b a := by
  have along : dot b (residual b a) = dot b a - dot b b * dot b a := by
    simp only [residual, dot, V3.sub, V3.smul]; grind
  rw [hb] at along
  rw [residual, along]
  lin_ring

/-- `db = n(I − bbᵀ) dx` for `b = nx`, `n = 1/‖x‖`. -/
def normalizedDerivative (b : V3 α) (n : α) (dx : V3 α) : V3 α :=
  (residual b dx).smul n

/-- Lifting `x` to `x + ε dx` lifts the inverse norm to `n − ε n²(b · dx)`.
The lifted witness still normalizes the perturbed vector. -/
theorem normalization_derivative (x dx : V3 α) (n ε : α) (h : n * n * dot x x = 1)
    (hε : ε * ε = 0) :
    let b := x.smul n
    let x' := x.add (dx.smul ε)
    let n' := n - ε * (n * n * dot b dx)
    n' * n' * dot x' x' = 1 ∧ x'.smul n' = b.add ((normalizedDerivative b n dx).smul ε) := by
  intro b x' n'
  have unit : dot b b = 1 := by
    simp only [b, dot, V3.smul] at h ⊢; grind
  have tangent : dot b (normalizedDerivative b n dx) = 0 := by
    have : dot b (normalizedDerivative b n dx) = n * (dot b dx - dot b b * dot b dx) := by
      simp only [normalizedDerivative, residual, dot, V3.smul, V3.sub]; grind
    rw [this, unit]; grind
  have lift : x'.smul n' = b.add ((normalizedDerivative b n dx).smul ε) := by
    simp only [x', n', b, normalizedDerivative, residual]; lin_ring
  refine ⟨?_, lift⟩
  have norm : n' * n' * dot x' x' = dot (x'.smul n') (x'.smul n') := by
    simp only [dot, V3.smul]; grind
  have expand (v dv : V3 α) :
      dot (v.add (dv.smul ε)) (v.add (dv.smul ε)) = dot v v + 2 * ε * dot v dv := by
    simp only [dot, V3.add, V3.smul]; grind
  rw [norm, lift, expand, unit, tangent]; grind

/-- `du = da − db (b · a) − b (db · a + b · da)` for `u = (I − bbᵀ) a`. -/
def residualDerivative (b a db da : V3 α) : V3 α :=
  (da.sub (db.smul (dot b a))).sub (b.smul (dot db a + dot b da))

private theorem perturb_residual (b a db da : V3 α) (ε : α) (hε : ε * ε = 0) :
    residual (b.add (db.smul ε)) (a.add (da.smul ε)) =
      (residual b a).add ((residualDerivative b a db da).smul ε) := by
  simp only [residual, residualDerivative, dot]; lin_ring

/-- `dR = [db₁, db₂, db₁ × b₂ + b₁ × db₂]` for the input direction `[da₁; da₂]`. -/
def gramSchmidtDerivative (a₁ a₂ : V3 α) (n₁ n₂ : α) (da₁ da₂ : V3 α) : Frame α :=
  let f := gramSchmidt a₁ a₂ n₁ n₂
  let db₁ := normalizedDerivative f.b₁ n₁ da₁
  let du₂ := residualDerivative f.b₁ a₂ db₁ da₂
  let db₂ := normalizedDerivative f.b₂ n₂ du₂
  ⟨db₁, db₂, (db₁.cross f.b₂).add (f.b₁.cross db₂)⟩

/-- Over the dual numbers (`ε² = 0`), the two inverse norms lift to witnesses for the
perturbed input and `gramSchmidt` gives `R + ε dR`. Both norms must be invertible. -/
theorem rot6d_derivative (a₁ a₂ : V3 α) (n₁ n₂ : α) (da₁ da₂ : V3 α) (ε : α)
    (h₁ : n₁ * n₁ * dot a₁ a₁ = 1)
    (h₂ : n₂ * n₂ * dot (residual (a₁.smul n₁) a₂) (residual (a₁.smul n₁) a₂) = 1)
    (hε : ε * ε = 0) :
    let f := gramSchmidt a₁ a₂ n₁ n₂
    let df := gramSchmidtDerivative a₁ a₂ n₁ n₂ da₁ da₂
    let a₁' := a₁.add (da₁.smul ε)
    let a₂' := a₂.add (da₂.smul ε)
    let du₂ := residualDerivative f.b₁ a₂ df.b₁ da₂
    let n₁' := n₁ - ε * (n₁ * n₁ * dot f.b₁ da₁)
    let n₂' := n₂ - ε * (n₂ * n₂ * dot f.b₂ du₂)
    let u₂' := residual (a₁'.smul n₁') a₂'
    n₁' * n₁' * dot a₁' a₁' = 1 ∧ n₂' * n₂' * dot u₂' u₂' = 1 ∧
    (gramSchmidt a₁' a₂' n₁' n₂').matrix = f.matrix.add (df.matrix.smul ε) := by
  intro f df a₁' a₂' du₂ n₁' n₂' u₂'
  let u₂ := residual f.b₁ a₂
  have ⟨unit₁, lift₁⟩ := normalization_derivative a₁ da₁ n₁ ε h₁ hε
  have ⟨unit₂, lift₂⟩ := normalization_derivative u₂ du₂ n₂ ε h₂ hε
  have liftU : u₂' = u₂.add (du₂.smul ε) := by
    unfold u₂'
    erw [lift₁]
    exact perturb_residual f.b₁ a₂ df.b₁ da₂ ε hε
  refine ⟨unit₁, ?_, ?_⟩
  · rw [liftU]
    exact unit₂
  · unfold u₂' at liftU
    dsimp only [gramSchmidt]
    erw [liftU, lift₁, lift₂]
    simp only [u₂, du₂, Frame.matrix, f, df, gramSchmidtDerivative, gramSchmidt]
    lin_ring

/-! ### The `Rot6D` pullback -/

/-- `[∂L/∂a₁; ∂L/∂a₂]` for the upstream columns `G = [g₁, g₂, g₃]`. -/
def gramSchmidtGradient (a₁ a₂ : V3 α) (n₁ n₂ : α) (g : Frame α) : V3 α × V3 α :=
  let f := gramSchmidt a₁ a₂ n₁ n₂
  let gb₂ := g.b₂.add (g.b₃.cross f.b₁)
  let gu₂ := normalizedDerivative f.b₂ n₂ gb₂
  let along := dot f.b₁ gu₂
  let ga₂ := gu₂.sub (f.b₁.smul along)
  let gb₁ := ((g.b₁.add (f.b₂.cross g.b₃)).sub (a₂.smul along)).sub (gu₂.smul (dot f.b₁ a₂))
  (normalizedDerivative f.b₁ n₁ gb₁, ga₂)

private theorem cross_pullback (g : Frame α) (b₁ b₂ db₁ db₂ : V3 α) :
    M3.inner g.matrix (Frame.matrix ⟨db₁, db₂, (db₁.cross b₂).add (b₁.cross db₂)⟩) =
      dot (g.b₁.add (b₂.cross g.b₃)) db₁ + dot (g.b₂.add (g.b₃.cross b₁)) db₂ := by
  simp only [Frame.matrix, M3.inner, dot, V3.cross, V3.add]; grind

private theorem normalized_self_adjoint (b : V3 α) (n : α) (g dx : V3 α) :
    dot g (normalizedDerivative b n dx) = dot (normalizedDerivative b n g) dx := by
  simp only [normalizedDerivative, residual, dot, V3.smul, V3.sub]; grind

private theorem residual_pullback (b a db da gb gu : V3 α) :
    dot gb db + dot gu (residualDerivative b a db da) =
      dot ((gb.sub (a.smul (dot b gu))).sub (gu.smul (dot b a))) db + dot (residual b gu) da := by
  simp only [residualDerivative, residual, dot, V3.smul, V3.sub]; grind

/-- `⟨G, dR⟩ = ga₁ · da₁ + ga₂ · da₂` in every input direction. This adjoint identity
is polynomial. The two norm witnesses in `rot6d_derivative` make `dR` the derivative. -/
theorem rot6d_vjp (a₁ a₂ : V3 α) (n₁ n₂ : α) (g : Frame α) (da₁ da₂ : V3 α) :
    let df := gramSchmidtDerivative a₁ a₂ n₁ n₂ da₁ da₂
    let ga := gramSchmidtGradient a₁ a₂ n₁ n₂ g
    M3.inner g.matrix df.matrix = dot ga.1 da₁ + dot ga.2 da₂ := by
  dsimp only [gramSchmidtDerivative, gramSchmidtGradient]
  rw [cross_pullback, normalized_self_adjoint _ n₂, residual_pullback, normalized_self_adjoint]
  rfl

/-! ## `Rot9D` -/

namespace M3

def sub (a b : M3 α) : M3 α :=
  ⟨a.a₁₁ - b.a₁₁, a.a₁₂ - b.a₁₂, a.a₁₃ - b.a₁₃, a.a₂₁ - b.a₂₁, a.a₂₂ - b.a₂₂, a.a₂₃ - b.a₂₃,
   a.a₃₁ - b.a₃₁, a.a₃₂ - b.a₃₂, a.a₃₃ - b.a₃₃⟩

def neg (a : M3 α) : M3 α :=
  ⟨-a.a₁₁, -a.a₁₂, -a.a₁₃, -a.a₂₁, -a.a₂₂, -a.a₂₃, -a.a₃₁, -a.a₃₂, -a.a₃₃⟩

/-- `diag(σ₁, σ₂, σ₃)`. -/
def diag (s₁ s₂ s₃ : α) : M3 α := ⟨s₁, 0, 0, 0, s₂, 0, 0, 0, s₃⟩

/-- The skew matrix with upper triangle `(x₁₂, x₁₃, x₂₃)`. -/
def skewOf (x₁₂ x₁₃ x₂₃ : α) : M3 α := ⟨0, x₁₂, x₁₃, -x₁₂, 0, x₂₃, -x₁₃, -x₂₃, 0⟩

/-- The componentwise solution `Xᵢⱼ = Cᵢⱼ wᵢⱼ` of `Σ̃X + XΣ̃ = C` for skew `C`. -/
def solve (c : M3 α) (w₁₂ w₁₃ w₂₃ : α) : M3 α :=
  skewOf (c.a₁₂ * w₁₂) (c.a₁₃ * w₁₃) (c.a₂₃ * w₂₃)

end M3

/-- Unfolds the matrix operations of this file and of `LieSim3` to components. -/
macro "mat_ring" : tactic =>
  `(tactic| (try ext) <;>
    (try simp only [M3.sub, M3.neg, M3.diag, M3.skewOf, M3.inner, M3.solve, Lie.M3.add,
      Lie.M3.mul, Lie.M3.transpose, Lie.M3.one, Lie.M3.smul, Lie.M3.zero]) <;>
    grind)

/-- Witnesses `(σ̃ᵢ + σ̃ⱼ) wᵢⱼ = 1` for the three off-diagonal pairs. -/
structure Gaps (s₁ s₂ s₃ w₁₂ w₁₃ w₂₃ : α) : Prop where
  h₁₂ : (s₁ + s₂) * w₁₂ = 1
  h₁₃ : (s₁ + s₃) * w₁₃ = 1
  h₂₃ : (s₂ + s₃) * w₂₃ = 1

/-- The Sylvester equation `Σ̃X + XΣ̃ = C` is solved by `Xᵢⱼ = Cᵢⱼ/(σ̃ᵢ + σ̃ⱼ)` for skew `C`
(design doc §3.5 with `C = 2VᵀKV`). Skew includes a zero diagonal, which `Cᵀ = −C` alone
does not give in characteristic 2. -/
theorem sylvester (c₁₂ c₁₃ c₂₃ s₁ s₂ s₃ w₁₂ w₁₃ w₂₃ : α) (g : Gaps s₁ s₂ s₃ w₁₂ w₁₃ w₂₃) :
    let c := M3.skewOf c₁₂ c₁₃ c₂₃
    let σ := M3.diag s₁ s₂ s₃
    let x := M3.solve c w₁₂ w₁₃ w₂₃
    Lie.M3.add (σ.mul x) (x.mul σ) = c := by
  obtain ⟨h₁₂, h₁₃, h₂₃⟩ := g
  intro c σ x
  ext <;> simp only [c, σ, x, M3.diag, M3.solve, M3.skewOf, Lie.M3.add, Lie.M3.mul] <;> grind

/-- `A − Aᵀ` is skew with zero diagonal, so `sylvester` applies to `Vᵀ(RᵀdM − dMᵀR)V`
and to `2VᵀKV = G'' − G''ᵀ`. -/
theorem sub_transpose_skew (a : M3 α) :
    M3.sub a a.transpose = M3.skewOf (a.a₁₂ - a.a₂₁) (a.a₁₃ - a.a₃₁) (a.a₂₃ - a.a₃₂) := by
  mat_ring

theorem inner_mul_left (a b c : M3 α) : M3.inner (a.mul b) c = M3.inner b (a.transpose.mul c) := by
  mat_ring

theorem inner_mul_right (a b c : M3 α) :
    M3.inner (a.mul b) c = M3.inner a (c.mul b.transpose) := by
  mat_ring

theorem transpose_mul (a b : M3 α) : (a.mul b).transpose = b.transpose.mul a.transpose := by
  mat_ring

/-- The core of the VJP in the `V` basis: for any `B` and `G'`,
`⟨G', solve(B − Bᵀ)⟩ = ⟨solve(G' − G'ᵀ), B⟩`. -/
theorem vjp_core (b g : M3 α) (w₁₂ w₁₃ w₂₃ : α) :
    M3.inner g (M3.solve (M3.sub b b.transpose) w₁₂ w₁₃ w₂₃) =
      M3.inner (M3.solve (M3.sub g g.transpose) w₁₂ w₁₃ w₂₃) b := by
  mat_ring

/-- The Rot9D backward pass is exact: with `W' = solve(Vᵀ(RᵀdM − dMᵀR)V)`,
`dR = R V W' Vᵀ` and `Ω = solve(2VᵀKV) = solve(G'' − G''ᵀ)` for `G'' = VᵀRᵀGV`
(so `2K = RᵀG − GᵀR`), `⟨G, dR⟩ = ⟨R V Ω Vᵀ, dM⟩`. No orthogonality is needed for this
identity; it is needed for `dR` to be the derivative (`polar_derivative`). -/
theorem vjp (r v g dm : M3 α) (w₁₂ w₁₃ w₂₃ : α) :
    let a' := v.transpose.mul ((M3.sub (r.transpose.mul dm) (dm.transpose.mul r)).mul v)
    let dR := r.mul (v.mul ((M3.solve a' w₁₂ w₁₃ w₂₃).mul v.transpose))
    let g'' := v.transpose.mul ((r.transpose.mul g).mul v)
    let ω := M3.solve (M3.sub g'' g''.transpose) w₁₂ w₁₃ w₂₃
    M3.inner g dR = M3.inner (r.mul (v.mul (ω.mul v.transpose))) dm := by
  intro a' dR g'' ω
  -- Both sides reduce to `vjp_core` with `B = VᵀRᵀdM V`.
  have ha' : a' = M3.sub (v.transpose.mul ((r.transpose.mul dm).mul v))
      (v.transpose.mul ((r.transpose.mul dm).mul v)).transpose := by
    simp only [a']; mat_ring
  have lhs : M3.inner g dR = M3.inner g'' (M3.solve a' w₁₂ w₁₃ w₂₃) := by
    simp only [dR, g'']
    rw [inner_mul_left, inner_mul_right, inner_mul_left]
    mat_ring
  have rhs : M3.inner (r.mul (v.mul (ω.mul v.transpose))) dm =
      M3.inner ω (v.transpose.mul ((r.transpose.mul dm).mul v)) := by
    rw [inner_mul_left, inner_mul_left, inner_mul_right]
    mat_ring
  rw [lhs, rhs, ha', vjp_core]

/-- The design doc's gradient `∂L/∂M = R V Ω Vᵀ` with `Ω = solve(G'' − G''ᵀ)`,
`G'' = VᵀRᵀGV`: the right-hand side of `vjp`, named so the oracle evaluates exactly it. -/
def gradient (r v g : M3 α) (w₁₂ w₁₃ w₂₃ : α) : M3 α :=
  let g'' := v.transpose.mul ((r.transpose.mul g).mul v)
  r.mul (v.mul ((M3.solve (M3.sub g'' g''.transpose) w₁₂ w₁₃ w₂₃).mul v.transpose))

/-- `vjp` stated with `gradient`: `⟨G, dR⟩ = ⟨gradient, dM⟩` for every `dM`. -/
theorem vjp_gradient (r v g dm : M3 α) (w₁₂ w₁₃ w₂₃ : α) :
    let a' := v.transpose.mul ((M3.sub (r.transpose.mul dm) (dm.transpose.mul r)).mul v)
    let dR := r.mul (v.mul ((M3.solve a' w₁₂ w₁₃ w₂₃).mul v.transpose))
    M3.inner g dR = M3.inner (gradient r v g w₁₂ w₁₃ w₂₃) dm :=
  vjp r v g dm w₁₂ w₁₃ w₂₃

/-! ### `dR` is the derivative of the polar factor -/

theorem mul_one' (a : M3 α) : a.mul Lie.M3.one = a := by mat_ring

theorem one_mul' (a : M3 α) : Lie.M3.one.mul a = a := by mat_ring

/-- `(V X Vᵀ)(V Y Vᵀ) = V (X (VᵀV) Y) Vᵀ`. -/
theorem conj_mul_conj (v x y : M3 α) :
    (v.mul (x.mul v.transpose)).mul (v.mul (y.mul v.transpose)) =
      v.mul (((x.mul (v.transpose.mul v)).mul y).mul v.transpose) := by
  mat_ring

theorem conj_add (v x y : M3 α) :
    Lie.M3.add (v.mul (x.mul v.transpose)) (v.mul (y.mul v.transpose)) =
      v.mul ((Lie.M3.add x y).mul v.transpose) := by
  mat_ring

/-- `V (Vᵀ A V) Vᵀ = (V Vᵀ) A (V Vᵀ)`. -/
theorem conj_unconj (v a : M3 α) :
    v.mul ((v.transpose.mul (a.mul v)).mul v.transpose) =
      (v.mul v.transpose).mul (a.mul (v.mul v.transpose)) := by
  mat_ring

theorem conj_transpose (v x : M3 α) :
    (v.mul (x.mul v.transpose)).transpose = v.mul (x.transpose.mul v.transpose) := by
  mat_ring

theorem skewOf_transpose (x y z : α) : (M3.skewOf x y z).transpose = M3.neg (M3.skewOf x y z) := by
  mat_ring

theorem conj_neg (v x : M3 α) : v.mul ((M3.neg x).mul v.transpose) = M3.neg (v.mul (x.mul v.transpose)) := by
  mat_ring

theorem diag_transpose (s₁ s₂ s₃ : α) : (M3.diag s₁ s₂ s₃).transpose = M3.diag s₁ s₂ s₃ := by
  mat_ring

/-- The closing linear step, with the atoms `X = WS`, `Y = SW`: from `X + Y = B − Bᵀ`,
`Bᵀ − (−Y) = B − X`. -/
theorem symmetric_of_sum (b x y : M3 α) (h : Lie.M3.add x y = M3.sub b b.transpose) :
    M3.sub b.transpose (M3.neg y) = M3.sub b x := by
  obtain ⟨_, _, _, _, _, _, _, _, _⟩ := b
  obtain ⟨_, _, _, _, _, _, _, _, _⟩ := x
  obtain ⟨_, _, _, _, _, _, _, _, _⟩ := y
  simp only [Lie.M3.add, M3.sub, Lie.M3.transpose, M3.neg, Lie.M3.mk.injEq] at h ⊢
  grind

/-- For `M = R S` with `R ∈ O(3)`, `S = V Σ̃ Vᵀ`, `V ∈ O(3)` and gaps `σ̃ᵢ + σ̃ⱼ` invertible,
`dR = R W` with `W = V solve(Vᵀ(RᵀdM − dMᵀR)V) Vᵀ` and `dS = RᵀdM − W S` give
`dM = dR S + R dS` with `W` skew (so `dR` is tangent to `O(3)` at `R`) and `dS` symmetric
(so it is tangent to the symmetric factor). The polar decomposition's derivative is unique,
so this `dR` is `∂R/∂M · dM` — the map whose adjoint `vjp` computes. -/
theorem polar_derivative (r v dm : M3 α) (s₁ s₂ s₃ w₁₂ w₁₃ w₂₃ : α)
    (g : Gaps s₁ s₂ s₃ w₁₂ w₁₃ w₂₃) (hr : r.mul r.transpose = Lie.M3.one)
    (hv : v.transpose.mul v = Lie.M3.one) (hv' : v.mul v.transpose = Lie.M3.one) :
    let σ := M3.diag s₁ s₂ s₃
    let s := v.mul (σ.mul v.transpose)
    let b := r.transpose.mul dm
    let a' := v.transpose.mul ((M3.sub b b.transpose).mul v)
    let w := v.mul ((M3.solve a' w₁₂ w₁₃ w₂₃).mul v.transpose)
    let ds := M3.sub b (w.mul s)
    dm = Lie.M3.add ((r.mul w).mul s) (r.mul ds) ∧ w.transpose = M3.neg w ∧
      ds.transpose = ds := by
  intro σ s b a' w ds
  -- `a'` is skew with zero diagonal, so `sylvester` applies.
  have ha' : a' = M3.skewOf a'.a₁₂ a'.a₁₃ a'.a₂₃ := by
    simp only [a', b]; mat_ring
  have hsolve : M3.solve a' w₁₂ w₁₃ w₂₃ =
      M3.skewOf (a'.a₁₂ * w₁₂) (a'.a₁₃ * w₁₃) (a'.a₂₃ * w₂₃) := rfl
  refine ⟨?_, ?_, ?_⟩
  · -- `dR S + R dS = R (W S) + R (RᵀdM − W S) = R Rᵀ dM`.
    have : Lie.M3.add ((r.mul w).mul s) (r.mul ds) = (r.mul r.transpose).mul dm := by
      simp only [ds, b]; mat_ring
    rw [this, hr, one_mul']
  · simp only [w]
    rw [conj_transpose, hsolve, skewOf_transpose, conj_neg]
  · -- `W S + S W = V (W'Σ̃ + Σ̃W') Vᵀ = V a' Vᵀ = RᵀdM − dMᵀR`.
    have hsum : Lie.M3.add (w.mul s) (s.mul w) = M3.sub b b.transpose := by
      have hsyl := sylvester a'.a₁₂ a'.a₁₃ a'.a₂₃ s₁ s₂ s₃ w₁₂ w₁₃ w₂₃ g
      simp only at hsyl
      rw [← ha'] at hsyl
      simp only [w, s]
      rw [conj_mul_conj, conj_mul_conj, hv, mul_one', mul_one', conj_add]
      have hcomm : Lie.M3.add ((M3.solve a' w₁₂ w₁₃ w₂₃).mul σ) (σ.mul (M3.solve a' w₁₂ w₁₃ w₂₃)) =
          Lie.M3.add (σ.mul (M3.solve a' w₁₂ w₁₃ w₂₃)) ((M3.solve a' w₁₂ w₁₃ w₂₃).mul σ) := by
        mat_ring
      rw [hcomm, hsyl]
      simp only [a']
      rw [conj_unconj, hv', one_mul', mul_one']
    have hst : s.transpose = s := by
      simp only [s]; rw [conj_transpose, diag_transpose]
    have hwt : w.transpose = M3.neg w := by
      simp only [w]; rw [conj_transpose, hsolve, skewOf_transpose, conj_neg]
    have : ds.transpose = M3.sub b.transpose (M3.neg (s.mul w)) := by
      have e : ds.transpose = M3.sub b.transpose (s.transpose.mul w.transpose) := by
        simp only [ds]; mat_ring
      rw [e, hst, hwt]; mat_ring
    rw [this, symmetric_of_sum b (w.mul s) (s.mul w) hsum]

end Liebe.Rot
