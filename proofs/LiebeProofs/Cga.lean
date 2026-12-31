import LiebeProofs.Cga.Assoc

/-! # 3D conformal geometric algebra `R(4,1)` on the null basis (roadmap: `liebe_core::cga`)

As for PGA, the generated product table (`Cga/Algebra.lean`) is not trusted: `gp_assoc`, the
bilinear form on the generators and the basis words below pin it to `R(4,1)` with the storage
basis of `docs/decisions.md`. Every theorem is a polynomial identity over an arbitrary
commutative ring, possibly under polynomial hypotheses, closed by `grind`'s ring solver. -/

namespace Liebe.Cga.MV

variable {α : Type} [Lean.Grind.CommRing α]

-- Unfolding nested products builds large terms before `simp` prunes the zero products.
set_option maxHeartbeats 20000000
set_option linter.unusedSimpArgs false

@[simp] theorem mul_def (a b : MV α) : a * b = gp a b := rfl
@[simp] theorem add_def (a b : MV α) : a + b = add a b := rfl
@[simp] theorem sub_def (a b : MV α) : a - b = sub a b := rfl
@[simp] theorem neg_def (a : MV α) : -a = neg a := rfl
@[simp] theorem smul_def (k : α) (a : MV α) : k * a = smul k a := rfl

/-! ## Geometric objects in storage order -/

/-- Scalar `k`. -/
def scalar (k : α) : MV α := { (0 : MV α) with s := k }

/-- Grade-1 element `[e1, e2, e3, e0, ei]`. -/
def vector (x y z o i : α) : MV α := { (0 : MV α) with e1 := x, e2 := y, e3 := z, e0 := o, ei := i }

/-- The point `x + h ei + e0`; it is the conformal point of `x` when `2h = ‖x‖²`. -/
def point (x y z h : α) : MV α := vector x y z 1 h

/-- Translator `1 + u·e_ki`; it translates by `t = −2u`. -/
def translator (u₁ u₂ u₃ : α) : MV α := { scalar (1 : α) with e1i := u₁, e2i := u₂, e3i := u₃ }

/-- Dilator `c + s e0i`; for `c² − s² = 1` it scales by `(c + s)²`. -/
def dilator (c s : α) : MV α := { scalar c with e0i := s }

/-- Even sandwich `V X Ṽ`. -/
def sandwich (v x : MV α) : MV α := v * x * reverse v

/-- `x I⁻¹ = −x I`: the IPNS form of an OPNS object (`I = e1 e2 e3 e0 ei`, `I² = −1`). -/
def dual (x : MV α) : MV α := -(x * e1230i')

/-- `x I`: the OPNS form of an IPNS object. -/
def undual (x : MV α) : MV α := x * e1230i'

/-- The outer product of the null generators, `e0 ∧ ei = e0 ei + 1`. -/
def nullPair : MV α := e0' * ei' + scalar 1

/-- Unfolds every multivector operation to components and closes each with the ring solver. -/
macro "cga_ring" : tactic =>
  `(tactic| (ext <;>
    simp only [zero_def, zero, mul_def, add_def, sub_def, neg_def, smul_def, gp, add, sub, neg,
      smul, wedge, reverse, involute, scalar, vector, point, translator, dilator, sandwich,
      nullPair, dual, undual, zero_mul', mul_zero', add_zero', zero_add', sub_zero', neg_zero', s', e1', e2', e3', e0', ei', e23', e31', e12', e1i', e2i', e3i', e01', e02', e03',
      e0i', e123', e23i', e31i', e12i', e023', e031', e012', e10i', e20i', e30i', e0123', e123i',
      e230i', e310i', e120i', e1230i'] <;>
    grind))

/-! ## The algebra is `R(4,1)` on the null basis -/

/-- The geometric product is associative (one basis component at a time, `Cga/Assoc.lean`). -/
theorem gp_assoc (a b c : MV α) : a * b * c = a * (b * c) := gp_assoc_split a b c

/-- The form: `e1² = e2² = e3² = 1` and `e0² = ei² = 0`. -/
theorem generators_square :
    e1' * e1' = scalar (1 : α) ∧ e2' * e2' = scalar (1 : α) ∧ e3' * e3' = scalar (1 : α) ∧
      e0' * e0' = (0 : MV α) ∧ ei' * ei' = (0 : MV α) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> cga_ring

/-- `e0 · ei = −1`: `e0 ei + ei e0 = −2`. -/
theorem null_generators : e0' * ei' + ei' * e0' = scalar (-2 : α) := by cga_ring

/-- Orthogonal generators anticommute. -/
theorem generators_anticommute :
    e1' * e2' = -(e2' * e1' : MV α) ∧ e1' * e3' = -(e3' * e1' : MV α) ∧
      e2' * e3' = -(e3' * e2' : MV α) ∧ e1' * e0' = -(e0' * e1' : MV α) ∧
      e2' * e0' = -(e0' * e2' : MV α) ∧ e3' * e0' = -(e0' * e3' : MV α) ∧
      e1' * ei' = -(ei' * e1' : MV α) ∧ e2' * ei' = -(ei' * e2' : MV α) ∧
      e3' * ei' = -(ei' * e3' : MV α) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> cga_ring

/-- Each storage element is the outer product of its generator word (`docs/decisions.md`):
a product of orthogonal generators, with `e0 ∧ ei = e0 ei + 1` where both appear. -/
theorem basis_words :
    (e23' : MV α) = e2' * e3' ∧ (e31' : MV α) = e3' * e1' ∧ (e12' : MV α) = e1' * e2' ∧
      (e1i' : MV α) = e1' * ei' ∧ (e2i' : MV α) = e2' * ei' ∧ (e3i' : MV α) = e3' * ei' ∧
      (e01' : MV α) = e0' * e1' ∧ (e02' : MV α) = e0' * e2' ∧ (e03' : MV α) = e0' * e3' ∧
      (e0i' : MV α) = nullPair ∧ (e123' : MV α) = e1' * e2' * e3' ∧
      (e23i' : MV α) = e2' * e3' * ei' ∧ (e31i' : MV α) = e3' * e1' * ei' ∧
      (e12i' : MV α) = e1' * e2' * ei' ∧ (e023' : MV α) = e0' * e2' * e3' ∧
      (e031' : MV α) = e0' * e3' * e1' ∧ (e012' : MV α) = e0' * e1' * e2' ∧
      (e10i' : MV α) = e1' * nullPair ∧ (e20i' : MV α) = e2' * nullPair ∧
      (e30i' : MV α) = e3' * nullPair ∧ (e0123' : MV α) = e0' * e1' * e2' * e3' ∧
      (e123i' : MV α) = e1' * e2' * e3' * ei' ∧ (e230i' : MV α) = e2' * e3' * nullPair ∧
      (e310i' : MV α) = e3' * e1' * nullPair ∧ (e120i' : MV α) = e1' * e2' * nullPair ∧
      (e1230i' : MV α) = e1' * e2' * e3' * nullPair := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    ?_, ?_, ?_, ?_, ?_⟩ <;> cga_ring

/-- The pseudoscalar squares to `−1`. -/
theorem pseudoscalar_sq : (e1230i' : MV α) * e1230i' = scalar (-1 : α) := by cga_ring

/-- `dual` and `undual` are inverse to each other. -/
theorem undual_dual (a : MV α) : undual (dual a) = a ∧ dual (undual a) = a := by
  constructor <;> cga_ring

/-! ## Points and versors -/

/-- The conformal point is null. -/
theorem point_null (x y z h : α) (hh : 2 * h = x * x + y * y + z * z) :
    point x y z h * point x y z h = 0 := by cga_ring

/-- `2 X · Y = −‖x − y‖²`: the scalar part of `X Y + Y X` is minus the squared distance. -/
theorem point_inner (x y z h x' y' z' h' : α) (hh : 2 * h = x * x + y * y + z * z)
    (hh' : 2 * h' = x' * x' + y' * y' + z' * z') :
    (point x y z h * point x' y' z' h' + point x' y' z' h' * point x y z h).s =
      -((x - x') * (x - x') + (y - y') * (y - y') + (z - z') * (z - z')) := by
  simp only [mul_def, add_def, gp, add, point, vector, zero_def, zero]
  grind

/-- The translator `1 + u·e_ki` moves the point `x` to `x − 2u`. -/
theorem translator_point (u₁ u₂ u₃ x y z h : α) :
    sandwich (translator u₁ u₂ u₃) (point x y z h) =
      point (x - 2 * u₁) (y - 2 * u₂) (z - 2 * u₃)
        (h - 2 * (u₁ * x + u₂ * y + u₃ * z) + 2 * (u₁ * u₁ + u₂ * u₂ + u₃ * u₃)) := by cga_ring

/-- A dilator with `c² − s² = 1` scales by `k = (c + s)²` about the origin: the point `x` goes
to `x` with weight `(c − s)²` and `ei` part `(c + s)² h`, i.e. the point `k x` of weight `1/k`. -/
theorem dilator_point (c s x y z h : α) (hcs : c * c - s * s = 1) :
    sandwich (dilator c s) (point x y z h) = vector x y z ((c - s) * (c - s)) ((c + s) * (c + s) * h) := by
  cga_ring

/-- Reversion is an anti-automorphism. -/
theorem reverse_mul (a b : MV α) : reverse (a * b) = reverse b * reverse a := by cga_ring

/-- Sandwiches compose: `(V W) X (V W)~ = V (W X W̃) Ṽ`. -/
theorem sandwich_mul (v w x : MV α) : sandwich (v * w) x = sandwich v (sandwich w x) := by
  simp only [sandwich, reverse_mul, gp_assoc]

end Liebe.Cga.MV
