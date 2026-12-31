import LiebeProofs.Diff.Spline
import LiebeProofs.Diff.SplineJacobian
import LiebeProofs.Jacobian

/-! # Evaluating the spline identities on homogeneous matrices

Both poses and their generators live in the same rational matrix ring. The bottom
right entry is free so the ring is closed under addition, subtraction and products.
A dual number over this ring carries one control-point perturbation through the
same time-derivative recursion as an unperturbed pose. -/

namespace Liebe.Spline

open Lean.Grind Lie

/-- The homogeneous matrix `[[A, b], [0, w]]`. -/
@[ext] structure Hom where
  A : M3 Rat
  b : V3 Rat
  w : Rat

namespace Hom

def scale (k : Rat) (a : Hom) : Hom := ⟨a.A.smul k, a.b.smul k, k * a.w⟩

def scalar (k : Rat) : Hom := ⟨M3.one.smul k, V3.zero, k⟩

instance : Add Hom := ⟨fun a b => ⟨a.A.add b.A, a.b.add b.b, a.w + b.w⟩⟩
instance : Mul Hom := ⟨fun a b =>
  ⟨a.A.mul b.A, (a.A.app b.b).add (a.b.smul b.w), a.w * b.w⟩⟩
instance : Neg Hom := ⟨scale (-1)⟩
instance : Sub Hom := ⟨fun a b => a + -b⟩
instance : NatCast Hom := ⟨fun n => scalar n⟩
instance : IntCast Hom := ⟨fun n => scalar n⟩
instance (n : Nat) : OfNat Hom n := ⟨Nat.cast n⟩
instance : SMul Nat Hom := ⟨fun n a => Nat.cast n * a⟩
instance : SMul Int Hom := ⟨fun n a => Int.cast n * a⟩
instance : HPow Hom Nat Hom := ⟨fun a n => Nat.rec 1 (fun _ p => p * a) n⟩

private theorem add_def (a b : Hom) : a + b = ⟨a.A.add b.A, a.b.add b.b, a.w + b.w⟩ := rfl
private theorem mul_def (a b : Hom) : a * b =
    ⟨a.A.mul b.A, (a.A.app b.b).add (a.b.smul b.w), a.w * b.w⟩ := rfl
private theorem neg_def (a : Hom) : -a = scale (-1) a := rfl
private theorem ofNat_def (n : Nat) : OfNat.ofNat (α := Hom) n = scalar n := rfl
private theorem int_def (n : Int) : Int.cast (R := Hom) n = scalar n := rfl

local macro "hom_ring" : tactic =>
  `(tactic| (intros; ext <;>
    simp only [add_def, mul_def, neg_def, ofNat_def, int_def, scale, scalar] <;>
    lin_ring))

instance : Ring Hom where
  add_zero := by hom_ring
  add_comm := by hom_ring
  add_assoc := by hom_ring
  mul_assoc := by hom_ring
  mul_one := by hom_ring
  one_mul := by hom_ring
  left_distrib := by hom_ring
  right_distrib := by hom_ring
  zero_mul := by hom_ring
  mul_zero := by hom_ring
  pow_zero := by intros; rfl
  pow_succ := by intros; rfl
  ofNat_succ := by hom_ring
  neg_add_cancel := by hom_ring
  sub_eq_add_neg := by intros; rfl
  intCast_neg := by hom_ring
  neg_zsmul := by
    intros i a
    change Int.cast (-i) * a = -(Int.cast i * a)
    hom_ring

/-- A generator in the homogeneous representation. -/
def hat (ξ : Jacobian.Tangent Rat) : Hom := ⟨ξ.gen.A, ξ.gen.b, 0⟩

def vee (x : Hom) : Jacobian.Tangent Rat :=
  ⟨x.b, ⟨x.A.a₃₂, x.A.a₁₃, x.A.a₂₁⟩, x.A.a₁₁⟩

theorem vee_hat (ξ : Jacobian.Tangent Rat) : (hat ξ).vee = ξ := by
  simp only [vee, hat, Jacobian.Tangent.gen]
  lin_ring

theorem hat_ad (ξ η : Jacobian.Tangent Rat) : hat (Jacobian.ad ξ η) = Jet.ad (hat ξ) (hat η) := by
  simp only [hat, Jacobian.ad_is_bracket, Jacobian.bracket, Jet.ad, Ring.sub_eq_add_neg]
  hom_ring

private def term (x : Hom) (s : Hom × Hom) (k : Nat) : Hom × Hom :=
  (s.1 + s.2.scale (1 / (Series.factorial k : Rat)), s.2 * x)

/-- Exponential through `k < N`, keeping the current power for the next term. -/
def expSeries (x : Hom) (N : Nat) : Hom := ((List.range N).foldl (term x) (0, 1)).1

theorem expSeries_sum (x : Hom) (N : Nat) :
    expSeries x N = (List.range N).foldl
      (fun a k => a + (x ^ k).scale (1 / (Series.factorial k : Rat))) 0 := by
  have power (k : Nat) : ((List.range k).foldl (term x) (0, 1)).2 = x ^ k := by
    induction k with
    | zero => rfl
    | succ k ih => simp only [List.range_succ, List.foldl_append, List.foldl_cons,
        List.foldl_nil, term, ih, Semiring.pow_succ]
  unfold expSeries
  induction N with
  | zero => rfl
  | succ n ih => simp only [List.range_succ, List.foldl_append, List.foldl_cons,
      List.foldl_nil, term, power, ih]

end Hom
end Liebe.Spline

namespace Liebe.SplineJacobian.Dual

open Lean.Grind

variable {M : Type}

@[ext] theorem ext {a b : Dual M} (v : a.v = b.v) (d : a.d = b.d) : a = b := by
  cases a; cases b; simp_all

attribute [local instance 100] Semiring.natCast Ring.intCast

variable [Ring M]

instance : Add (Dual M) := ⟨fun a b => ⟨a.v + b.v, a.d + b.d⟩⟩
instance : Mul (Dual M) := ⟨mul⟩
instance : Neg (Dual M) := ⟨fun a => ⟨-a.v, -a.d⟩⟩
instance : Sub (Dual M) := ⟨fun a b => a + -b⟩
instance : NatCast (Dual M) := ⟨fun n => ⟨Nat.cast n, 0⟩⟩
instance : IntCast (Dual M) := ⟨fun n => ⟨Int.cast n, 0⟩⟩
instance (n : Nat) : OfNat (Dual M) n := ⟨Nat.cast n⟩
instance : SMul Nat (Dual M) := ⟨fun n a => Nat.cast n * a⟩
instance : SMul Int (Dual M) := ⟨fun n a => Int.cast n * a⟩
instance : HPow (Dual M) Nat (Dual M) := ⟨fun a n => Nat.rec 1 (fun _ p => p * a) n⟩

private theorem add_def (a b : Dual M) : a + b = ⟨a.v + b.v, a.d + b.d⟩ := rfl
private theorem mul_def (a b : Dual M) : a * b = Dual.mul a b := rfl
private theorem neg_def (a : Dual M) : -a = ⟨-a.v, -a.d⟩ := rfl
private theorem ofNat_def (n : Nat) : OfNat.ofNat (α := Dual M) n = ⟨Nat.cast n, 0⟩ := rfl
private theorem int_def (n : Int) : Int.cast (R := Dual M) n = ⟨Int.cast n, 0⟩ := rfl

local macro "dual_ring" : tactic =>
  `(tactic| (intros; ext <;>
    simp only [add_def, mul_def, mul, neg_def, ofNat_def, int_def,
      Semiring.natCast_zero, Semiring.natCast_one, Semiring.natCast_succ, Ring.intCast_neg] <;> grind))

instance : Ring (Dual M) where
  add_zero := by dual_ring
  add_comm := by dual_ring
  add_assoc := by dual_ring
  mul_assoc := by dual_ring
  mul_one := by dual_ring
  one_mul := by dual_ring
  left_distrib := by dual_ring
  right_distrib := by dual_ring
  zero_mul := by dual_ring
  mul_zero := by dual_ring
  pow_zero := by intros; rfl
  pow_succ := by intros; rfl
  ofNat_succ := by dual_ring
  neg_add_cancel := by dual_ring
  sub_eq_add_neg := by intros; rfl
  intCast_neg := by dual_ring
  intCast_ofNat := by
    intro n
    change Dual.mk (Int.cast (n : Int)) (0 : M) = ⟨Nat.cast n, 0⟩
    rw [Ring.intCast_natCast]
  zsmul_natCast_eq_nsmul := by
    intros n a
    change Dual.mk (Int.cast (n : Int)) (0 : M) * a = Dual.mk (Nat.cast n) 0 * a
    rw [Ring.intCast_natCast]
  neg_zsmul := by
    intros i a
    change Int.cast (-i) * a = -(Int.cast i * a)
    dual_ring

/-- The inverse of `a(1 + εr)` is `(1 − εr) a⁻¹`. -/
def inversePerturb (ai r : M) : Dual M := ⟨ai, -(r * ai)⟩

theorem inverse_perturb (a ai r : M) (hl : ai * a = 1) (hr : a * ai = 1) :
    inversePerturb ai r * perturb a r = 1 ∧ perturb a r * inversePerturb ai r = 1 := by
  have h : ai * (a * r) = r := by rw [← Semiring.mul_assoc, hl, Semiring.one_mul]
  constructor <;> ext <;>
    simp only [mul_def, mul, inversePerturb, perturb, ofNat_def, Semiring.natCast_one,
      hl, hr, h, Semiring.mul_assoc, Ring.neg_mul, Ring.mul_neg] <;> grind

end Liebe.SplineJacobian.Dual
