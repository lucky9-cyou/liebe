import LiebeProofs.Diff.Jet

/-! # Body drift on a closed-chain link

At constant joint rates, the second-order jet of a path from root to link gives
`J̇_b q̇`. The body columns include the entire suffix down to the fixed home pose.
`Tree::kinematics_with` visits descendants before their parents, so a new column
brackets the velocity already accumulated on its **right**. -/

namespace Liebe.Ik.Closed

open Lean.Grind Liebe.Jet

variable {M : Type} [Ring M]

/-- A value of a moving frame and its two-sided inverse at the expansion point. -/
structure Frame (M : Type) [Ring M] where
  motion : Jet M
  inv : M
  left : inv * motion.v = 1
  right : motion.v * inv = 1

/-- A joint at constant rate, with `a = exp(q S)` and `η = q̇ S`. -/
structure Joint (M : Type) [Ring M] where
  a : M
  inv : M
  η : M
  left : inv * a = 1
  right : a * inv = 1

/-- `T = A U` with the joint on the left of the suffix. -/
def Joint.prepend (j : Joint M) (u : Frame M) : Frame M where
  motion := mul (expFactor j.a j.η 0) u.motion
  inv := u.inv * j.inv
  left := by
    simp only [mul, expFactor]
    rw [Semiring.mul_assoc, ← Semiring.mul_assoc j.inv, j.left, Semiring.one_mul, u.left]
  right := by
    simp only [mul, expFactor]
    rw [Semiring.mul_assoc, ← Semiring.mul_assoc u.motion.v, u.right, Semiring.one_mul, j.right]

/-- The joint's contribution `Vᵢ = J_b,i q̇ᵢ = Ad_{U⁻¹} ηᵢ`. -/
def Joint.twist (j : Joint M) (u : Frame M) : M := u.inv * (j.η * u.motion.v)

/-- Link::new adds `[Vᵢ, Σ_{j>i} Vⱼ]` before accumulating `Vᵢ`. -/
def step (v : M) (state : M × M) : M × M :=
  (state.1 + v, state.2 + ad v state.1)

/-- The body velocity and its derivative. -/
def Frame.body (u : Frame M) : M × M :=
  (velocity u.motion u.inv, acceleration u.motion u.inv)

/-- Prepending a joint advances the two jet derivatives by one descendant-first step. -/
theorem prepend_body (j : Joint M) (u : Frame M) :
    (j.prepend u).body = step (j.twist u) u.body := by
  have cancelA (x : M) : j.inv * (j.a * x) = x := by
    rw [← Semiring.mul_assoc, j.left, Semiring.one_mul]
  have cancelU (x : M) : u.motion.v * (u.inv * x) = x := by
    rw [← Semiring.mul_assoc, u.right, Semiring.one_mul]
  simp only [Frame.body, Joint.prepend, step, Joint.twist, velocity, acceleration, ad, Prod.mk.injEq]
  have twice (x : M) : 2 * x = x + x := by grind
  constructor <;> nc_ring [twice, cancelA, cancelU]

/-- Ordered product of exponentials with the home frame at the end. -/
def path (home : Frame M) : List (Joint M) → Frame M
  | [] => home
  | j :: js => j.prepend (path home js)

/-- Body columns multiplied by their rates, in root-to-link order. -/
def twists (home : Frame M) : List (Joint M) → List M
  | [] => []
  | j :: js => j.twist (path home js) :: twists home js

/-- `Σ_{i<j} [Vᵢ, Vⱼ]`, enumerating each pair once. -/
def pairs : List M → M
  | [] => 0
  | v :: vs => (vs.map (ad v)).foldr (· + ·) 0 + pairs vs

private theorem distribute (v : M) (vs : List M) :
    (vs.map (ad v)).foldr (· + ·) 0 = ad v (vs.foldr (· + ·) 0) := by
  induction vs with
  | nil => simp only [List.map_nil, List.foldr_nil, ad]; nc_ring
  | cons w ws ih =>
    simp only [List.map_cons, List.foldr_cons, ih, ad]
    nc_ring

/-- Arbitrary finite path. Its jet gives the single-pass Rust accumulator and the
explicit pair sum, including the empty path and the single-joint case. -/
theorem body_drift (home : Frame M) (base : M) (fixed : home.motion = const base)
    (js : List (Joint M)) :
    let vs := twists home js
    (path home js).body = vs.foldr step (0, 0) ∧
    vs.foldr step (0, 0) = (vs.foldr (· + ·) 0, pairs vs) := by
  induction js with
  | nil =>
    simp only [twists, path, List.foldr_nil, pairs, Frame.body, fixed, velocity, acceleration,
      const, Prod.mk.injEq]
    grind
  | cons j js ih =>
    obtain ⟨jet, sum⟩ := ih
    simp only [twists, path, List.foldr_cons, prepend_body, jet, pairs, distribute]
    refine ⟨trivial, ?_⟩
    rw [sum]
    simp only [step, Prod.mk.injEq]
    constructor <;> grind

end Liebe.Ik.Closed
