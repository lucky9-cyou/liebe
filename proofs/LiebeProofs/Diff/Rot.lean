import LiebeProofs.LieSim3

/-! # Tier 2: `Rot6D` and `Rot9D` (design doc §3.5)

## `Rot6D`
Gram–Schmidt `b₁ = a₁/‖a₁‖`, `u₂ = a₂ − (b₁·a₂) b₁`, `b₂ = u₂/‖u₂‖`, `b₃ = b₁ × b₂`.
Norms enter as witnesses `n` with `n² ‖x‖² = 1`, so nondegeneracy is a hypothesis and every
step is a ring identity.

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

/-- Frobenius inner product `⟨A, B⟩ = Σ Aᵢⱼ Bᵢⱼ`. -/
def inner (a b : M3 α) : α :=
  a.a₁₁ * b.a₁₁ + a.a₁₂ * b.a₁₂ + a.a₁₃ * b.a₁₃ + a.a₂₁ * b.a₂₁ + a.a₂₂ * b.a₂₂ +
  a.a₂₃ * b.a₂₃ + a.a₃₁ * b.a₃₁ + a.a₃₂ * b.a₃₂ + a.a₃₃ * b.a₃₃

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
