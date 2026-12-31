import LiebeProofs.Diff.Rot

/-! # Two revolute joints in space

Both link frames have their origins on the corresponding joint axes. The axes need not
be parallel or intersect. Gravity is fixed in the base frame. We evaluate each wrench
against a test twist, so transmitting a wrench by Xᵀ amounts to moving the test twist
by X. No external wrenches or floating base are included. -/

namespace Liebe.Multibody

open Lie

variable {α : Type} [Lean.Grind.CommRing α]

/-- A spatial motion [v, ω] in link coordinates. -/
@[ext] structure Motion (α : Type) where
  v : V3 α
  ω : V3 α

instance : Add (Motion α) := ⟨fun x y => ⟨x.v.add y.v, x.ω.add y.ω⟩⟩
instance : Zero (Motion α) := ⟨⟨V3.zero, V3.zero⟩⟩

private theorem add_v (x y : Motion α) : (x + y).v = x.v.add y.v := rfl
private theorem add_ω (x y : Motion α) : (x + y).ω = x.ω.add y.ω := rfl

def Motion.smul (k : α) (x : Motion α) : Motion α := ⟨x.v.smul k, x.ω.smul k⟩
local infixr:73 " • " => Motion.smul

/-- The se(3) bracket [x,y]. -/
def bracket (x y : Motion α) : Motion α :=
  ⟨(x.ω.cross y.v).add (x.v.cross y.ω), x.ω.cross y.ω⟩

/-- R and p place the child link in its parent frame. -/
structure Placement (α : Type) where
  R : M3 α
  p : V3 α

/-- X = Ad(T⁻¹) maps parent motion into the child frame. -/
def Placement.pull (t : Placement α) (x : Motion α) : Motion α :=
  ⟨t.R.transpose.app (x.v.sub (t.p.cross x.ω)), t.R.transpose.app x.ω⟩

/-- The mass, centre of mass and principal moments in a frame with principal axes. -/
structure Inertia (α : Type) where
  mass : α
  center : V3 α
  moments : V3 α

/-- xᵀ G y, evaluated at the centre of mass. -/
def Inertia.form (g : Inertia α) (x y : Motion α) : α :=
  let linear (u : Motion α) := u.v.add (u.ω.cross g.center)
  g.mass * Rot.dot (linear x) (linear y) + g.moments.x * x.ω.x * y.ω.x +
    g.moments.y * x.ω.y * y.ω.y + g.moments.z * x.ω.z * y.ω.z

/-- The same bilinear form uses the compact spatial inertia about the link origin,
with first moment h = mc and rotational block Iₒ = I꜀ − m[c]×². -/
theorem Inertia.form_momentum (g : Inertia α) (x y : Motion α) :
    let h := g.center.smul g.mass
    let Iω := V3.mk (g.moments.x * y.ω.x) (g.moments.y * y.ω.y) (g.moments.z * y.ω.z)
    let force := (y.v.smul g.mass).add (y.ω.cross h)
    let torque := (Iω.sub (h.cross (g.center.cross y.ω))).add (h.cross y.v)
    g.form x y = Rot.dot x.v force + Rot.dot x.ω torque := by
  simp only [form, Rot.dot, V3.add, V3.smul, V3.cross, V3.sub]
  grind

/-- xᵀ(−adᵀᵥ G v) = [x,v]ᵀ G v. -/
def Inertia.bias (g : Inertia α) (v x : Motion α) : α :=
  g.form (bracket x v) v

/-- xᵀ F for F = G a − adᵀᵥ G v. -/
def Inertia.force (g : Inertia α) (v a x : Motion α) : α :=
  g.form x a + g.bias v x

private theorem pull_add (t : Placement α) (x y : Motion α) :
    t.pull (x + y) = t.pull x + t.pull y := by
  apply Motion.ext <;> simp only [Placement.pull, add_v, add_ω]
    <;> lin_ring

private theorem pull_smul (t : Placement α) (k : α) (x : Motion α) :
    t.pull (k • x) = k • t.pull x := by
  simp only [Placement.pull, Motion.smul]
  lin_ring

private theorem form_symm (g : Inertia α) (x y : Motion α) : g.form x y = g.form y x := by
  simp only [Inertia.form, Rot.dot, V3.add, V3.cross]
  grind

private theorem form_add (g : Inertia α) (x y z : Motion α) :
    g.form x (y + z) = g.form x y + g.form x z := by
  simp only [Inertia.form, Rot.dot, add_v, add_ω, V3.add, V3.cross]
  grind

private theorem form_smul (g : Inertia α) (x : Motion α) (k : α) (y : Motion α) :
    g.form x (k • y) = k * g.form x y := by
  simp only [Inertia.form, Rot.dot, Motion.smul, V3.smul, V3.add, V3.cross]
  grind

private theorem form_add_left (g : Inertia α) (x y z : Motion α) :
    g.form (x + y) z = g.form x z + g.form y z := by
  rw [form_symm, form_add, form_symm g z x, form_symm g z y]

private theorem form_smul_left (g : Inertia α) (k : α) (x y : Motion α) :
    g.form (k • x) y = k * g.form x y := by
  rw [form_symm, form_smul, form_symm g y x]

/-- Fixed-base serial chain at the two given joint placements. -/
structure Chain (α : Type) where
  I₁ : Inertia α
  I₂ : Inertia α
  axis₁ : V3 α
  axis₂ : V3 α
  T₁ : Placement α
  T₂ : Placement α
  gravity : V3 α

namespace Chain

def s₁ (m : Chain α) : Motion α := ⟨V3.zero, m.axis₁⟩
def s₂ (m : Chain α) : Motion α := ⟨V3.zero, m.axis₂⟩
def t (m : Chain α) : Motion α := m.T₂.pull m.s₁
def root (m : Chain α) : Motion α := ⟨m.gravity.neg, V3.zero⟩

/-- The root-to-leaf motion pass, shared by RNEA and ABA. -/
structure Pass (α : Type) where
  v₁ : Motion α
  v₂ : Motion α
  c₂ : Motion α

def pass (m : Chain α) (qd : α × α) : Pass α :=
  let v₁ := qd.1 • m.s₁
  let v₂ := m.T₂.pull v₁ + qd.2 • m.s₂
  ⟨v₁, v₂, bracket v₂ (qd.2 • m.s₂)⟩

/-- Recursive Newton–Euler with joint torques (s₁ᵀ F₁ + (X₂ s₁)ᵀ F₂, s₂ᵀ F₂). -/
def rnea (m : Chain α) (qd qdd : α × α) : α × α :=
  let v := m.pass qd
  let a₁ := m.T₁.pull m.root + qdd.1 • m.s₁
  let a₂ := m.T₂.pull a₁ + v.c₂ + qdd.2 • m.s₂
  (m.I₁.force v.v₁ a₁ m.s₁ + m.I₂.force v.v₂ a₂ m.t, m.I₂.force v.v₂ a₂ m.s₂)

/-- Symmetric joint-space inertia. -/
structure Mass (α : Type) where
  m₁₁ : α
  m₁₂ : α
  m₂₂ : α

def Mass.app (M : Mass α) (x : α × α) : α × α :=
  (M.m₁₁ * x.1 + M.m₁₂ * x.2, M.m₁₂ * x.1 + M.m₂₂ * x.2)

/-- CRBA projects G₁ + X₂ᵀ G₂ X₂ onto s₁ and transmits G₂ s₂ to joint 1. -/
def crba (m : Chain α) : Mass α :=
  ⟨m.I₁.form m.s₁ m.s₁ + m.I₂.form m.t m.t, m.I₂.form m.t m.s₂, m.I₂.form m.s₂ m.s₂⟩

/-- q̇ᵀ M q̇ equals twice the sum of the kinetic energies of the links. -/
theorem crba_kinetic_energy (m : Chain α) (qd : α × α) :
    let v := m.pass qd
    let p := m.crba.app qd
    qd.1 * p.1 + qd.2 * p.2 = m.I₁.form v.v₁ v.v₁ + m.I₂.form v.v₂ v.v₂ := by
  simp only [pass, crba, Mass.app, pull_smul, form_add, form_add_left, form_smul,
    form_smul_left, t, form_symm m.I₂ m.s₂ (m.T₂.pull m.s₁)]
  grind

/-- M(q) q̈ = τ(q,q̇,q̈) − τ(q,q̇,0) for every pair of accelerations. -/
theorem rnea_crba (m : Chain α) (qd qdd : α × α) :
    let τ := m.rnea qd qdd
    let h := m.rnea qd (0, 0)
    m.crba.app qdd = (τ.1 - h.1, τ.2 - h.2) := by
  simp only [rnea, crba, Mass.app, Inertia.force, pull_add, pull_smul, form_add,
    form_smul, t, form_symm m.I₂ m.s₂ (m.T₂.pull m.s₁), Prod.mk.injEq]
  constructor <;> grind

/-- ABA condenses the leaf inertia to G₂ − U₂ U₂ᵀ/D₂. Its bias contains both
the velocity product c₂ and the residual torque u₂. The final pass starts
at the prescribed base acceleration. inv holds witnesses for 1/D₁ and 1/D₂. -/
def aba (m : Chain α) (qd τ inv : α × α) : α × α :=
  let v := m.pass qd
  let U₂ := m.I₂.form m.s₂
  let condensed (x y : Motion α) := m.I₂.form x y - U₂ x * inv.2 * U₂ y
  let u₂ := τ.2 - m.I₂.bias v.v₂ m.s₂
  let transmitted := m.I₂.bias v.v₂ m.t + condensed m.t v.c₂ + U₂ m.t * inv.2 * u₂
  let u₁ := τ.1 - (m.I₁.bias v.v₁ m.s₁ + transmitted)
  let a := m.T₁.pull m.root
  let qdd₁ := (u₁ - m.I₁.form m.s₁ a - condensed m.t (m.T₂.pull a)) * inv.1
  let a₁ := a + qdd₁ • m.s₁
  (qdd₁, (u₂ - U₂ (m.T₂.pull a₁ + v.c₂)) * inv.2)

/-- Eliminate coordinate 2, then back substitute. -/
def Mass.solve (M : Mass α) (b inv : α × α) : α × α :=
  let x₁ := (b.1 - M.m₁₂ * inv.2 * b.2) * inv.1
  (x₁, (b.2 - M.m₁₂ * x₁) * inv.2)

/-- The articulated inertia and bias produce exactly the joint-space Schur solve. -/
theorem aba_eliminate (m : Chain α) (qd τ inv : α × α) :
    let h := m.rnea qd (0, 0)
    m.aba qd τ inv = m.crba.solve (τ.1 - h.1, τ.2 - h.2) inv := by
  simp only [aba, rnea, crba, Mass.solve, Inertia.force, pull_add, pull_smul, form_add,
    form_smul, t, form_symm m.I₂ m.s₂ (m.T₂.pull m.s₁), Prod.mk.injEq]
  constructor <;> grind

/-- Both pivots must be units, including the root pivot after condensation. -/
def Mass.pivots (M : Mass α) (inv : α × α) : Prop :=
  M.m₂₂ * inv.2 = 1 ∧ (M.m₁₁ - M.m₁₂ * inv.2 * M.m₁₂) * inv.1 = 1

/-- With reciprocal pivots, ABA recovers the accelerations supplied to RNEA. -/
theorem aba_rnea (m : Chain α) (qd qdd inv : α × α) (h : m.crba.pivots inv) :
    m.aba qd (m.rnea qd qdd) inv = qdd := by
  rw [aba_eliminate, ← rnea_crba]
  obtain ⟨h₂, h₁⟩ := h
  apply Prod.ext <;> simp only [Mass.solve, Mass.app] <;> grind

/-- The same witnesses suffice for an arbitrary prescribed torque. -/
theorem rnea_aba (m : Chain α) (qd τ inv : α × α) (h : m.crba.pivots inv) :
    m.rnea qd (m.aba qd τ inv) = τ := by
  have e := m.rnea_crba qd (m.aba qd τ inv)
  obtain ⟨h₂, h₁⟩ := h
  rw [aba_eliminate] at e ⊢
  simp only [Mass.solve, Mass.app, Prod.mk.injEq] at e ⊢
  apply Prod.ext <;> grind

end Chain

/-! ## Directional derivative of inverse dynamics

Right increments R(I + ε δq [axis]×) describe joint perturbations with ε² = 0.
The origin stays on the joint axis, hence p does not change. -/

def Placement.turn (T : Placement α) (axis : V3 α) (angle : α) : Placement α :=
  ⟨T.R.mul (M3.one.add ((M3.skew axis).smul angle)), T.p⟩

private theorem turn_pull (T : Placement α) (axis : V3 α) (x : Motion α) (ε dq : α) :
    (T.turn axis (ε * dq)).pull x =
      T.pull x + ε • (dq • bracket (T.pull x) ⟨V3.zero, axis⟩) := by
  apply Motion.ext <;>
    simp only [Placement.pull, Placement.turn, bracket, add_v, add_ω, Motion.smul] <;> lin_ring

private theorem turn_pull_derivative (T : Placement α) (axis : V3 α) (x dx : Motion α)
    (dq ε : α) (hε : ε * ε = 0) :
    (T.turn axis (ε * dq)).pull (x + ε • dx) =
      T.pull x + ε • (T.pull dx + dq • bracket (T.pull x) ⟨V3.zero, axis⟩) := by
  rw [pull_add, pull_smul, turn_pull, turn_pull]
  apply Motion.ext <;> simp only [add_v, add_ω, Motion.smul] <;> lin_ring

private theorem perturb_smul (a da ε : α) (x : Motion α) :
    (a + ε * da) • x = a • x + ε • (da • x) := by
  apply Motion.ext <;> simp only [add_v, add_ω, Motion.smul] <;> lin_ring

private theorem perturb_add (x y dx dy : Motion α) (ε : α) :
    (x + ε • dx) + (y + ε • dy) = (x + y) + ε • (dx + dy) := by
  apply Motion.ext <;> simp only [add_v, add_ω, Motion.smul] <;> lin_ring

private theorem perturb_bracket (x y dx dy : Motion α) (ε : α) (hε : ε * ε = 0) :
    bracket (x + ε • dx) (y + ε • dy) =
      bracket x y + ε • (bracket dx y + bracket x dy) := by
  apply Motion.ext <;> simp only [bracket, add_v, add_ω, Motion.smul] <;> lin_ring

/-- xᵀ B δv from the velocity response in the Rust subtree recursion. -/
def Inertia.velocityResponse (g : Inertia α) (v dv x : Motion α) : α :=
  g.form (bracket x v) dv - g.form x (bracket v dv) + g.form (bracket x dv) v

/-- xᵀ δF = xᵀ(G δb + B δv) at fixed x, with δb = δa + [v,δv]. -/
def Inertia.forceDerivative (g : Inertia α) (v dv da x : Motion α) : α :=
  g.form x (da + bracket v dv) + g.velocityResponse v dv x

private theorem perturb_force (g : Inertia α) (v a x dv da dx : Motion α) (ε : α)
    (hε : ε * ε = 0) :
    g.force (v + ε • dv) (a + ε • da) (x + ε • dx) =
      g.force v a x + ε * (g.forceDerivative v dv da x + g.force v a dx) := by
  rw [Inertia.force, Inertia.bias, perturb_bracket _ _ _ _ ε hε]
  simp only [Inertia.force, Inertia.forceDerivative, Inertia.velocityResponse, Inertia.bias,
    form_add, form_smul, form_add_left, form_smul_left]
  grind

private theorem perturb_force_fixed (g : Inertia α) (v a x dv da : Motion α) (ε : α)
    (hε : ε * ε = 0) :
    g.force (v + ε • dv) (a + ε • da) x =
      g.force v a x + ε * g.forceDerivative v dv da x := by
  have split : bracket x (v + ε • dv) = bracket x v + ε • bracket x dv := by
    apply Motion.ext <;> simp only [bracket, add_v, add_ω, Motion.smul] <;> lin_ring
  simp only [Inertia.force, Inertia.forceDerivative, Inertia.velocityResponse, Inertia.bias,
    split, form_add, form_smul, form_add_left, form_smul_left]
  grind

namespace Chain

def perturb (m : Chain α) (dq : α × α) (ε : α) : Chain α :=
  { m with T₁ := m.T₁.turn m.axis₁ (ε * dq.1), T₂ := m.T₂.turn m.axis₂ (ε * dq.2) }

/-- Directional derivative of RNEA for simultaneous changes in position, velocity and
acceleration. The parent projection moves with the leaf, contributing δ(X₂ s₁)ᵀ F₂. -/
def derivative (m : Chain α) (qd qdd dq dqd dqdd : α × α) : α × α :=
  let v := m.pass qd
  let a₁ := m.T₁.pull m.root + qdd.1 • m.s₁
  let a₂ := m.T₂.pull a₁ + v.c₂ + qdd.2 • m.s₂
  let dv₁ := dqd.1 • m.s₁
  let dv₂ := m.T₂.pull dv₁ + dq.2 • bracket (m.T₂.pull v.v₁) m.s₂ + dqd.2 • m.s₂
  let dc₂ := bracket dv₂ (qd.2 • m.s₂) + bracket v.v₂ (dqd.2 • m.s₂)
  let da₁ := dq.1 • bracket (m.T₁.pull m.root) m.s₁ + dqdd.1 • m.s₁
  let da₂ := m.T₂.pull da₁ + dq.2 • bracket (m.T₂.pull a₁) m.s₂ + dc₂ + dqdd.2 • m.s₂
  let dt := dq.2 • bracket m.t m.s₂
  let dF₁ := m.I₁.forceDerivative v.v₁ dv₁ da₁
  let dF₂ := m.I₂.forceDerivative v.v₂ dv₂ da₂
  (dF₁ m.s₁ + dF₂ m.t + m.I₂.force v.v₂ a₂ dt, dF₂ m.s₂)

def shift (x dx : α × α) (ε : α) : α × α :=
  (x.1 + ε * dx.1, x.2 + ε * dx.2)

/-- Over the dual numbers, the ε coefficient of the actual RNEA recursion is δτ. -/
theorem rnea_derivative (m : Chain α) (qd qdd dq dqd dqdd : α × α) (ε : α)
    (hε : ε * ε = 0) :
    (m.perturb dq ε).rnea (shift qd dqd ε) (shift qdd dqdd ε) =
      shift (m.rnea qd qdd) (m.derivative qd qdd dq dqd dqdd) ε := by
  simp only [rnea, derivative, pass, perturb, root, s₁, s₂, t, shift, perturb_smul,
    turn_pull, turn_pull_derivative _ _ _ _ _ ε hε, perturb_add,
    perturb_bracket _ _ _ _ ε hε, perturb_force _ _ _ _ _ _ _ ε hε, Prod.mk.injEq]
  simp only [perturb_force_fixed _ _ _ _ _ _ ε hε]
  constructor <;> grind

private theorem zero_smul (x : Motion α) : (0 : α) • x = 0 := by
  simp only [Motion.smul, OfNat.ofNat, Zero.zero]
  lin_ring

private theorem zero_add (x : Motion α) : (0 : Motion α) + x = x := by
  apply Motion.ext <;> simp only [add_v, add_ω, OfNat.ofNat, Zero.zero] <;> lin_ring

private theorem add_zero (x : Motion α) : x + 0 = x := by
  apply Motion.ext <;> simp only [add_v, add_ω, OfNat.ofNat, Zero.zero] <;> lin_ring

private theorem zero_bracket (x : Motion α) : bracket 0 x = 0 := by
  simp only [bracket, OfNat.ofNat, Zero.zero]
  lin_ring

private theorem bracket_zero (x : Motion α) : bracket x 0 = 0 := by
  simp only [bracket, OfNat.ofNat, Zero.zero]
  lin_ring

private theorem form_zero (g : Inertia α) (x : Motion α) : g.form x 0 = 0 := by
  have h := form_smul g x 0 x
  rw [zero_smul] at h
  grind

private theorem zero_form (g : Inertia α) (x : Motion α) : g.form 0 x = 0 := by
  rw [form_symm, form_zero]

/-- The acceleration block of the directional derivative equals CRBA. -/
theorem derivative_qdd (m : Chain α) (qd qdd dqdd : α × α) :
    m.derivative qd qdd (0, 0) (0, 0) dqdd = m.crba.app dqdd := by
  have h : m.T₂.pull 0 = 0 := by
    have e := pull_smul m.T₂ 0 m.s₁
    rwa [zero_smul, zero_smul] at e
  simp only [derivative, crba, Mass.app, Inertia.forceDerivative,
    Inertia.velocityResponse, Inertia.force, Inertia.bias,
    zero_smul, h, zero_add, add_zero, zero_bracket, bracket_zero, form_zero, zero_form,
    pull_smul, form_add, form_smul, t, form_symm m.I₂ m.s₂ (m.T₂.pull m.s₁), Prod.mk.injEq]
  constructor <;> grind

end Chain
end Liebe.Multibody
