/-! # Tier 1: `Sim(3)` and `SE(3)` group laws and adjoints (design doc §3.3–3.4)

Conventions from `docs/decisions.md`: `Sim3 = (R, t, s)` acts by `p ↦ s R p + t`; tangents are
ordered translation, rotation, log-scale (`se3: [v; ω]`, `sim3: [v; ω; σ]`); adjoints satisfy
`g ξ^ g⁻¹ = (Ad_g ξ)^`. Rotations enter as matrices with hypotheses `RᵀR = I`, `cof R = R`
(orthogonal with `det R = 1`), so every theorem is a ring identity under ring hypotheses. -/

namespace Liebe.Lie

/-- A 3-vector. -/
@[ext] structure V3 (α : Type) where
  x : α
  y : α
  z : α

/-- A row-major 3 × 3 matrix. -/
@[ext] structure M3 (α : Type) where
  a₁₁ : α
  a₁₂ : α
  a₁₃ : α
  a₂₁ : α
  a₂₂ : α
  a₂₃ : α
  a₃₁ : α
  a₃₂ : α
  a₃₃ : α

variable {α : Type} [Lean.Grind.CommRing α]

namespace V3

def add (u v : V3 α) : V3 α := ⟨u.x + v.x, u.y + v.y, u.z + v.z⟩
def sub (u v : V3 α) : V3 α := ⟨u.x - v.x, u.y - v.y, u.z - v.z⟩
def neg (u : V3 α) : V3 α := ⟨-u.x, -u.y, -u.z⟩
def smul (k : α) (u : V3 α) : V3 α := ⟨k * u.x, k * u.y, k * u.z⟩
def zero : V3 α := ⟨0, 0, 0⟩

/-- `u × v`. -/
def cross (u v : V3 α) : V3 α :=
  ⟨u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x⟩

end V3

namespace M3

def mul (a b : M3 α) : M3 α :=
  ⟨a.a₁₁ * b.a₁₁ + a.a₁₂ * b.a₂₁ + a.a₁₃ * b.a₃₁, a.a₁₁ * b.a₁₂ + a.a₁₂ * b.a₂₂ + a.a₁₃ * b.a₃₂,
    a.a₁₁ * b.a₁₃ + a.a₁₂ * b.a₂₃ + a.a₁₃ * b.a₃₃,
   a.a₂₁ * b.a₁₁ + a.a₂₂ * b.a₂₁ + a.a₂₃ * b.a₃₁, a.a₂₁ * b.a₁₂ + a.a₂₂ * b.a₂₂ + a.a₂₃ * b.a₃₂,
    a.a₂₁ * b.a₁₃ + a.a₂₂ * b.a₂₃ + a.a₂₃ * b.a₃₃,
   a.a₃₁ * b.a₁₁ + a.a₃₂ * b.a₂₁ + a.a₃₃ * b.a₃₁, a.a₃₁ * b.a₁₂ + a.a₃₂ * b.a₂₂ + a.a₃₃ * b.a₃₂,
    a.a₃₁ * b.a₁₃ + a.a₃₂ * b.a₂₃ + a.a₃₃ * b.a₃₃⟩

/-- `A v`. -/
def app (a : M3 α) (v : V3 α) : V3 α :=
  ⟨a.a₁₁ * v.x + a.a₁₂ * v.y + a.a₁₃ * v.z, a.a₂₁ * v.x + a.a₂₂ * v.y + a.a₂₃ * v.z,
   a.a₃₁ * v.x + a.a₃₂ * v.y + a.a₃₃ * v.z⟩

def add (a b : M3 α) : M3 α :=
  ⟨a.a₁₁ + b.a₁₁, a.a₁₂ + b.a₁₂, a.a₁₃ + b.a₁₃, a.a₂₁ + b.a₂₁, a.a₂₂ + b.a₂₂, a.a₂₃ + b.a₂₃,
   a.a₃₁ + b.a₃₁, a.a₃₂ + b.a₃₂, a.a₃₃ + b.a₃₃⟩

def smul (k : α) (a : M3 α) : M3 α :=
  ⟨k * a.a₁₁, k * a.a₁₂, k * a.a₁₃, k * a.a₂₁, k * a.a₂₂, k * a.a₂₃, k * a.a₃₁, k * a.a₃₂,
   k * a.a₃₃⟩

def transpose (a : M3 α) : M3 α :=
  ⟨a.a₁₁, a.a₂₁, a.a₃₁, a.a₁₂, a.a₂₂, a.a₃₂, a.a₁₃, a.a₂₃, a.a₃₃⟩

def one : M3 α := ⟨1, 0, 0, 0, 1, 0, 0, 0, 1⟩

def zero : M3 α := ⟨0, 0, 0, 0, 0, 0, 0, 0, 0⟩

/-- `[t]×`, with `[t]× v = t × v`. -/
def skew (t : V3 α) : M3 α := ⟨0, -t.z, t.y, t.z, 0, -t.x, -t.y, t.x, 0⟩

/-- Cofactor matrix `det(A) A⁻ᵀ`; equals `A` exactly when `A ∈ SO(3)` (given `AᵀA = I`). -/
def cof (a : M3 α) : M3 α :=
  ⟨a.a₂₂ * a.a₃₃ - a.a₂₃ * a.a₃₂, a.a₂₃ * a.a₃₁ - a.a₂₁ * a.a₃₃, a.a₂₁ * a.a₃₂ - a.a₂₂ * a.a₃₁,
   a.a₁₃ * a.a₃₂ - a.a₁₂ * a.a₃₃, a.a₁₁ * a.a₃₃ - a.a₁₃ * a.a₃₁, a.a₁₂ * a.a₃₁ - a.a₁₁ * a.a₃₂,
   a.a₁₂ * a.a₂₃ - a.a₁₃ * a.a₂₂, a.a₁₃ * a.a₂₁ - a.a₁₁ * a.a₂₃, a.a₁₁ * a.a₂₂ - a.a₁₂ * a.a₂₁⟩

end M3

/-- Unfolds vector/matrix operations to components and closes each with the ring solver. -/
macro "lin_ring" : tactic =>
  `(tactic| (try ext) <;>
    (try simp only [V3.add, V3.sub, V3.neg, V3.smul, V3.zero, V3.cross, M3.mul, M3.app, M3.add,
      M3.smul, M3.transpose, M3.one, M3.zero, M3.skew, M3.cof]) <;>
    grind)

/-! ## Linear-algebra facts used below -/

theorem M3.mul_assoc (a b c : M3 α) : (a.mul b).mul c = a.mul (b.mul c) := by lin_ring

theorem M3.app_mul (a b : M3 α) (v : V3 α) : (a.mul b).app v = a.app (b.app v) := by lin_ring

theorem M3.app_add (a : M3 α) (u v : V3 α) : a.app (u.add v) = (a.app u).add (a.app v) := by
  lin_ring

theorem M3.app_smul (a : M3 α) (k : α) (v : V3 α) : a.app (v.smul k) = (a.app v).smul k := by
  lin_ring

theorem M3.one_app (v : V3 α) : (M3.one : M3 α).app v = v := by lin_ring

/-- `R [t]× Rᵀ = [cof(R) t]×` for every matrix — the polynomial form of `R [t]× Rᵀ = [R t]×`. -/
theorem M3.skew_conj (r : M3 α) (t : V3 α) :
    (r.mul (M3.skew t)).mul r.transpose = M3.skew (r.cof.app t) := by
  lin_ring

/-- For a rotation, `R [t]× = [R t]× R`. -/
theorem M3.mul_skew {r : M3 α} (hr : r.transpose.mul r = M3.one) (hc : r.cof = r) (t : V3 α) :
    r.mul (M3.skew t) = (M3.skew (r.app t)).mul r := by
  have h := M3.skew_conj r t
  rw [hc] at h
  calc r.mul (M3.skew t) = (r.mul (M3.skew t)).mul (r.transpose.mul r) := by
        rw [hr]; lin_ring
    _ = (M3.skew (r.app t)).mul r := by rw [← M3.mul_assoc, h]

/-! ## `Sim(3)` (§3.3) -/

/-- A similarity `(R, t, s)`. -/
@[ext] structure Sim3 (α : Type) where
  R : M3 α
  t : V3 α
  s : α

namespace Sim3

/-- `p ↦ s R p + t`: scale first, then the rigid motion (audit P0-3). -/
def act (g : Sim3 α) (p : V3 α) : V3 α := ((g.R.app p).smul g.s).add g.t

/-- `(R₁, t₁, s₁)(R₂, t₂, s₂) = (R₁R₂, s₁R₁t₂ + t₁, s₁s₂)`. -/
def mul (g h : Sim3 α) : Sim3 α := ⟨g.R.mul h.R, ((g.R.app h.t).smul g.s).add g.t, g.s * h.s⟩

def one : Sim3 α := ⟨M3.one, V3.zero, 1⟩

/-- `(R, t, s)⁻¹ = (Rᵀ, −s⁻¹ Rᵀ t, s⁻¹)`, with `sInv` a witness of `s s⁻¹ = 1`. -/
def inv (g : Sim3 α) (sInv : α) : Sim3 α := ⟨g.R.transpose, (g.R.transpose.app g.t).smul (-sInv), sInv⟩

/-- The action is a homomorphism: `(g h) · p = g · (h · p)`. -/
theorem act_mul (g h : Sim3 α) (p : V3 α) : (g.mul h).act p = g.act (h.act p) := by
  cases g; cases h; simp only [act, mul]; lin_ring

/-- Composition is associative. -/
theorem mul_assoc (f g h : Sim3 α) : (f.mul g).mul h = f.mul (g.mul h) := by
  ext <;> (try simp only [Sim3.mul]) <;> lin_ring

/-- The identity acts trivially. -/
theorem one_act (p : V3 α) : (one : Sim3 α).act p = p := by
  simp only [Sim3.act, Sim3.one]; lin_ring

/-- `g⁻¹ g = 1` for an orthogonal `R` and `s s⁻¹ = 1`. -/
theorem inv_mul (g : Sim3 α) (sInv : α) (hr : g.R.transpose.mul g.R = M3.one)
    (hs : g.s * sInv = 1) : (g.inv sInv).mul g = one := by
  obtain ⟨R, t, s⟩ := g
  simp only [inv, mul, one, Sim3.mk.injEq] at *
  refine ⟨hr, ?_, by grind⟩
  lin_ring

/-- `g g⁻¹ = 1` for an orthogonal `R` and `s s⁻¹ = 1`. -/
theorem mul_inv (g : Sim3 α) (sInv : α) (hr : g.R.mul g.R.transpose = M3.one)
    (hs : g.s * sInv = 1) : g.mul (g.inv sInv) = one := by
  obtain ⟨R, t, s⟩ := g
  simp only [inv, mul, one, Sim3.mk.injEq] at *
  refine ⟨hr, ?_, by grind⟩
  have h : R.app (R.transpose.app t) = t := by rw [← M3.app_mul, hr, M3.one_app]
  rw [M3.app_smul, h]
  lin_ring

/-- With `s = 1`, `Sim(3)` composition restricts to `SE(3)` composition `(R₁R₂, R₁t₂ + t₁)`. -/
theorem mul_unit_scale (R₁ R₂ : M3 α) (t₁ t₂ : V3 α) :
    (Sim3.mk R₁ t₁ 1).mul (Sim3.mk R₂ t₂ 1) = ⟨R₁.mul R₂, (R₁.app t₂).add t₁, 1⟩ := by
  ext <;> (try simp only [Sim3.mul]) <;> lin_ring

end Sim3

/-! ## Adjoints (§3.4) -/

/-- The infinitesimal generator `[[A, b], [0, 0]]` of a 4 × 4 homogeneous matrix:
`se3: A = [ω]×, b = v`; `sim3: A = [ω]× + σI, b = v`. -/
structure Gen (α : Type) where
  A : M3 α
  b : V3 α

/-- Conjugation `g X g⁻¹` of a generator by `g = [[sR, t], [0, 1]]`, with `g⁻¹ = [[s⁻¹Rᵀ, …]]`:
`A ↦ s R A s⁻¹ Rᵀ`, `b ↦ s R b − (s R A s⁻¹ Rᵀ) t`. -/
def conj (R : M3 α) (t : V3 α) (s sInv : α) (X : Gen α) : Gen α :=
  let A' := ((R.mul X.A).mul R.transpose).smul (s * sInv)
  ⟨A', ((R.app X.b).smul s).sub (A'.app t)⟩

/-- `SE(3)` adjoint on `ξ = [v; ω]`: `Ad = [[R, [t]× R], [0, R]]`, i.e.
`v ↦ R v + t × (R ω)`, `ω ↦ R ω`. -/
theorem se3_adjoint (R : M3 α) (t v ω : V3 α) (hc : R.cof = R) :
    conj R t 1 1 ⟨M3.skew ω, v⟩ =
      ⟨M3.skew (R.app ω), (R.app v).add ((M3.skew t).app (R.app ω))⟩ := by
  have h := M3.skew_conj R ω
  rw [hc] at h
  simp only [conj, Gen.mk.injEq]
  constructor
  · rw [h]; lin_ring
  · rw [h]; lin_ring

/-- `Sim(3)` adjoint on `ζ = [v; ω; σ]`:
`Ad = [[sR, [t]× R, −t], [0, R, 0], [0, 0, 1]]`, i.e.
`v ↦ s R v + t × (R ω) − σ t`, `ω ↦ R ω`, `σ ↦ σ`. The design doc does not state it. -/
theorem sim3_adjoint (R : M3 α) (t v ω : V3 α) (s sInv σ : α)
    (hrr : R.mul R.transpose = M3.one) (hc : R.cof = R) (hs : s * sInv = 1) :
    conj R t s sInv ⟨M3.add (M3.skew ω) (M3.smul σ M3.one), v⟩ =
      ⟨M3.add (M3.skew (R.app ω)) (M3.smul σ M3.one),
        (((R.app v).smul s).add ((M3.skew t).app (R.app ω))).sub (t.smul σ)⟩ := by
  have h := M3.skew_conj R ω
  rw [hc] at h
  have hdist : (R.mul (M3.add (M3.skew ω) (M3.smul σ M3.one))).mul R.transpose =
      M3.add ((R.mul (M3.skew ω)).mul R.transpose) (M3.smul σ (R.mul R.transpose)) := by
    lin_ring
  simp only [conj, Gen.mk.injEq]
  rw [hdist, h, hrr]
  constructor <;> (revert hs; lin_ring)

/-- `Ad` is a homomorphism on `SE(3)`: the top-right block of `Ad(g₁) Ad(g₂)` equals that of
`Ad(g₁ g₂)`, `[R₁ t₂ + t₁]× R₁R₂ = R₁ [t₂]× R₂ + [t₁]× R₁ R₂`. -/
theorem se3_adjoint_mul (R₁ R₂ : M3 α) (t₁ t₂ : V3 α) (hr : R₁.transpose.mul R₁ = M3.one)
    (hc : R₁.cof = R₁) :
    (M3.skew ((R₁.app t₂).add t₁)).mul (R₁.mul R₂) =
      M3.add ((R₁.mul (M3.skew t₂)).mul R₂) ((M3.skew t₁).mul (R₁.mul R₂)) := by
  rw [M3.mul_skew hr hc t₂]
  lin_ring

end Liebe.Lie
