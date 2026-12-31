import LiebeProofs.Diff.SplineJacobian

/-! # Algebra of the least-squares and rotation solvers

Finite sums use the actual dimensions, including arbitrary numbers of variables, constraints,
edges and lifted columns. `Dual` carries a first variation and `Jet` a first and second
variation. The hypotheses concern exact arithmetic. No convergence or rounding is modeled. -/

namespace Liebe.Solver

open Lean.Grind Liebe.SplineJacobian Liebe.Jet

variable {α : Type} [Field α] {n m p : Nat}

/-- Sum over the coordinates of a vector. -/
def total (f : Fin n → α) : α := (List.ofFn f).sum

private theorem total_succ (f : Fin (n + 1) → α) :
    total f = f 0 + total (fun i : Fin n => f i.succ) := by
  simp only [total, List.ofFn_succ, List.sum_cons]

private theorem total_zero : total (fun _ : Fin n => (0 : α)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [total_succ, ih]; grind

private theorem total_add (x y : Fin n → α) :
    total (fun i => x i + y i) = total x + total y := by
  induction n with
  | zero => change (0 : α) = 0 + 0; grind
  | succ n ih => simp only [total_succ, ih]; grind

private theorem total_sub (x y : Fin n → α) :
    total (fun i => x i - y i) = total x - total y := by
  induction n with
  | zero => change (0 : α) = 0 - 0; grind
  | succ n ih => simp only [total_succ, ih]; grind

private theorem total_mul (x : Fin n → α) (a : α) :
    total (fun i => x i * a) = total x * a := by
  induction n with
  | zero => change (0 : α) = 0 * a; grind
  | succ n ih => simp only [total_succ, ih]; grind

private theorem total_scale (a : α) (x : Fin n → α) :
    total (fun i => a * x i) = a * total x := by
  induction n with
  | zero => change (0 : α) = a * 0; grind
  | succ n ih => simp only [total_succ, ih]; grind

private theorem total_swap (f : Fin n → Fin m → α) :
    total (fun i => total (f i)) = total (fun j => total (fun i => f i j)) := by
  induction n with
  | zero => simp only [total, List.ofFn_zero, List.sum_nil]; exact total_zero.symm
  | succ n ih => simp only [total_succ, total_add, ih]

private theorem total_pick (i : Fin n) (x : Fin n → α) :
    total (fun j => if j = i then x j else 0) = x i := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih =>
    rw [total_succ]
    cases i using Fin.cases with
    | zero => simp [Fin.succ_ne_zero, total_zero]; grind
    | succ i => simp [ih]; grind

/-- Euclidean inner product. -/
def dot (x y : Fin n → α) : α := total (fun i => x i * y i)

section Nonnegative

variable [LE α] [LT α] [Std.IsLinearOrder α] [Std.LawfulOrderLT α] [OrderedRing α]

private theorem total_nonneg (x : Fin n → α) (h : ∀ i, 0 ≤ x i) : 0 ≤ total x := by
  induction n with
  | zero => change (0 : α) ≤ 0; grind
  | succ n ih =>
    rw [total_succ]
    have := ih (fun i => x i.succ) (fun i => h i.succ)
    have := h 0
    grind

private theorem dot_nonneg (x : Fin n → α) : 0 ≤ dot x x := by
  apply total_nonneg
  intro i
  have := OrderedRing.sq_nonneg (a := x i)
  grind

end Nonnegative

/-! ## Levenberg–Marquardt (`lm.rs`) -/

/-- The undamped local model with `b = −∇F`. -/
def model (cost : α) (H : Fin n → Fin n → α) (b δ : Fin n → α) : α :=
  cost - dot b δ + dot δ (fun i => dot (H i) δ) / 2

/-- The reduction used in the gain ratio. `d` already includes the damping coefficient. -/
def predicted (b d δ : Fin n → α) : α :=
  (1 / 2) * total (fun i => δ i * (b i + d i * δ i))

/-- For any exact solution of `(H + diag d) δ = b`, the two model reductions agree. -/
theorem lm_predicted [IsCharP α 0] (cost : α) (H : Fin n → Fin n → α) (b d δ : Fin n → α)
    (solve : ∀ i, dot (H i) δ + d i * δ i = b i) :
    model cost H b (fun _ => 0) - model cost H b δ = predicted b d δ := by
  have eq : (fun i => δ i * (b i + d i * δ i)) =
      (fun i => 2 * (b i * δ i) - δ i * dot (H i) δ) := by
    funext i
    have := solve i
    grind
  simp only [model, predicted, dot, Semiring.mul_zero, total_zero,
    eq, total_sub, total_scale]
  grind

section Ordered

variable [LE α] [LT α] [Std.IsLinearOrder α] [Std.LawfulOrderLT α] [OrderedRing α]
  [DecidableLT α]

/-- The successful-step factor in Nielsen's update. -/
def nielsen (gain : α) : α :=
  let shrink := 1 - (2 * gain - 1) ^ 3
  if shrink < 1 / 3 then 1 / 3 else shrink

/-- The floor applies for every gain ratio. -/
theorem nielsen_lower (gain : α) : 1 / 3 ≤ nielsen gain := by
  unfold nielsen
  grind

/-- The two branches agree at the actual switch, where `(2ϱ − 1)³ = 2/3`. -/
theorem nielsen_join (gain : α) (h : (2 * gain - 1) ^ 3 = 2 / 3) :
    nielsen gain = 1 - (2 * gain - 1) ^ 3 ∧ nielsen gain = 1 / 3 := by
  unfold nielsen
  grind

/-- Stronger than continuity at `ϱ = 1`. The factor is constant on a two-sided
neighborhood since `(7/8)³ = 343/512 > 2/3`. -/
theorem nielsen_near_one (gain : α) (h : 15 / 16 ≤ gain) : nielsen gain = 1 / 3 := by
  let x := 2 * gain - 1
  have hx : 7 ≤ 8 * x := by grind
  have hx₂ : 49 ≤ 64 * x * x := by
    have := OrderedRing.mul_le_mul_of_nonneg_right hx (show 0 ≤ 8 * x by grind)
    grind
  have hx₃ : 343 ≤ 512 * x ^ 3 := by
    have := OrderedRing.mul_le_mul_of_nonneg_right hx₂ (show 0 ≤ 8 * x by grind)
    grind
  unfold nielsen
  grind

/-- A quantitative continuity bound across the switch and throughout the
successful-step domain. Clipping can only reduce the variation of the cubic. -/
theorem nielsen_variation (x y : α) (hx : 0 ≤ x) (hxy : x ≤ y) :
    0 ≤ nielsen x - nielsen y ∧ nielsen x - nielsen y ≤ 6 * (y - x) := by
  have unit (t : α) (ht : x ≤ t) (ht' : t ≤ 1) :
      0 ≤ nielsen x - nielsen t ∧ nielsen x - nielsen t ≤ 6 * (t - x) := by
    let u := 2 * x - 1
    let v := 2 * t - 1
    have sq (a : α) (ha : -1 ≤ a) (ha' : a ≤ 1) : a ^ 2 ≤ 1 := by
      have := OrderedRing.mul_nonneg (show 0 ≤ 1 - a by grind) (show 0 ≤ 1 + a by grind)
      grind
    have hu := sq u (by grind) (by grind)
    have hv := sq v (by grind) (by grind)
    clear sq
    have low := OrderedRing.sq_nonneg (a := u + v)
    have high := OrderedRing.sq_nonneg (a := u - v)
    have factor : 0 ≤ u ^ 2 + u * v + v ^ 2 ∧ u ^ 2 + u * v + v ^ 2 ≤ 3 := by
      have := OrderedRing.sq_nonneg (a := u)
      have := OrderedRing.sq_nonneg (a := v)
      grind
    have hd : 0 ≤ v - u := by grind
    have cubic : 0 ≤ v ^ 3 - u ^ 3 ∧ v ^ 3 - u ^ 3 ≤ (v - u) * 3 := by
      rw [show v ^ 3 - u ^ 3 = (v - u) * (u ^ 2 + u * v + v ^ 2) by grind]
      exact ⟨OrderedRing.mul_nonneg hd factor.1,
        OrderedRing.mul_le_mul_of_nonneg_left factor.2 hd⟩
    have clip (a b d : α) (h : 0 ≤ b - a ∧ b - a ≤ d) :
        let f := fun z : α => if 1 - z < 1 / 3 then 1 / 3 else 1 - z
        0 ≤ f a - f b ∧ f a - f b ≤ d := by dsimp only; split <;> split <;> grind
    rw [show 6 * (t - x) = (v - u) * 3 by grind]
    exact clip _ _ _ cubic
  by_cases hy : y ≤ 1
  · exact unit y hxy hy
  have := nielsen_near_one y (by grind)
  by_cases h : x ≤ 1
  · have := unit 1 h (by grind)
    have := nielsen_near_one (α := α) 1 (by grind)
    grind
  · have := nielsen_near_one x (by grind)
    grind

end Ordered

/-! ## Augmented Lagrangian (`problem.rs`, `alm.rs`) -/

/-- Squared norm over the dual numbers. -/
def squaredNorm (r : Fin m → Dual α) : Dual α :=
  ⟨total (fun i => ((r i).mul (r i)).v), total (fun i => ((r i).mul (r i)).d)⟩

/-- The shifted term in the inner objective. Multipliers and penalty are held fixed. -/
def penalty (μ : α) (lam : Fin m → α) (c : Fin m → Dual α) : Dual α :=
  (Dual.mk (μ / 2) 0).mul (squaredNorm fun i => ⟨(c i).v + lam i / μ, (c i).d⟩)

/-- The partial derivative for every column of the constraint Jacobian is the
corresponding component of `Jᵀ(λ + μc)`. -/
theorem alm_gradient [IsCharP α 0] (μ : α) (hμ : μ ≠ 0) (lam c : Fin m → α)
    (J : Fin m → Fin n → α) (k : Fin n) :
    (penalty μ lam (fun i => ⟨c i, J i k⟩)).d =
      total (fun i => J i k * (lam i + μ * c i)) := by
  simp only [penalty, squaredNorm, Dual.mul, Semiring.zero_mul, AddCommMonoid.zero_add]
  rw [← total_scale]
  apply congrArg total
  funext i
  grind

/-! ## Robust kernels (`loss.rs`) -/

/-- The three kernels on the squared norm. -/
inductive Loss (α : Type) where
  | squared
  | huber (k : α)
  | cauchy (k : α)

namespace Loss

/-- Outer Huber branch with a square-root witness. -/
def outer (k : α) (root : Dual α) : Dual α :=
  let t := (Dual.mk (2 * k) 0).mul root
  ⟨t.v - k * k, t.d⟩

/-- Dual argument of `log` in the Cauchy kernel. -/
def argument (k : α) (s : Dual α) : Dual α :=
  ⟨1 + s.v / (k * k), s.d / (k * k)⟩

variable [LE α]

/-- Evaluate `ρ` using the selected square root and the lifted logarithm. -/
def rho [DecidableLE α] (loss : Loss α) (s root : Dual α) (log : Dual α → Dual α) : Dual α :=
  match loss with
  | squared => s
  | huber k => if s.v ≤ k * k then s else outer k root
  | cauchy k => (Dual.mk (k * k) 0).mul (log (argument k s))

/-- The weight used to assemble `JᵀJ` and `−Jᵀr`. -/
def weight [DecidableLE α] (loss : Loss α) (s root : α) : α :=
  match loss with
  | squared => 1
  | huber k => if s ≤ k * k then 1 else k / root
  | cauchy k => 1 / (1 + s / (k * k))

variable [LT α] [Std.IsLinearOrder α] [Std.LawfulOrderLT α] [OrderedRing α]

/-- Positive scales. Only outer Huber needs `root² = s` over the dual numbers. -/
def Valid (loss : Loss α) (s root : Dual α) : Prop :=
  match loss with
  | squared => True
  | huber k => 0 < k ∧ (k * k < s.v → root.mul root = s ∧ 0 < root.v)
  | cauchy k => 0 < k

/-- Value and first variation agree at the Huber join for the positive root. -/
theorem huber_join (k : α) (s root : Dual α) (hk : 0 < k) (hr : 0 < root.v)
    (hs : root.mul root = s) (hj : s.v = k * k) : outer k root = s := by
  have value : root.v = k := by
    have h := congrArg Dual.v hs
    simp only [Dual.mul] at h
    have := Field.mul_inv_cancel (show root.v + k ≠ 0 by grind)
    grind
  rw [← hs]
  simp only [outer, Dual.mul, Dual.mk.injEq]
  grind

/-- `dρ = weight · ds`. The analytic rule for the logarithm is the only
transcendental hypothesis. The Huber derivative follows from `root² = s`. -/
theorem rho_derivative [DecidableLE α] (loss : Loss α) (s root : Dual α) (log : Dual α → Dual α)
    (hs : 0 ≤ s.v) (hv : loss.Valid s root)
    (hlog : ∀ t, 0 < t.v → (log t).d * t.v = t.d) :
    (loss.rho s root log).d = loss.weight s.v root.v * s.d := by
  cases loss with
  | squared => simp only [rho, weight, Semiring.one_mul]
  | huber k =>
    simp only [Valid] at hv
    simp only [rho, weight]
    split
    · grind
    · obtain ⟨hr, hp⟩ := hv.2 (by grind)
      have := congrArg Dual.d hr
      simp only [outer, Dual.mul] at this ⊢
      grind
  | cauchy k =>
    simp only [Valid] at hv
    have := OrderedRing.mul_nonneg hs (OrderedRing.sq_nonneg (a := k⁻¹))
    have eq : s.v / (k * k) = s.v * (k⁻¹) ^ 2 := by grind
    have h := hlog (argument k s) (by simp only [argument]; grind)
    simp only [rho, weight, argument, Dual.mul] at h ⊢
    grind

/-- `d(½ρ(‖r‖²)) = weight · rᵀdr` for the residual variation of one factor. -/
theorem irls_gradient [DecidableLE α] (loss : Loss α) (r : Fin m → Dual α) (root : Dual α)
    (log : Dual α → Dual α) (hv : loss.Valid (squaredNorm r) root)
    (hlog : ∀ t, 0 < t.v → (log t).d * t.v = t.d) :
    (loss.rho (squaredNorm r) root log).d / 2 =
      loss.weight (squaredNorm r).v root.v * dot (fun i => (r i).v) (fun i => (r i).d) := by
  have norm : (squaredNorm r).d = 2 * dot (fun i => (r i).v) (fun i => (r i).d) := by
    rw [dot, ← total_scale]
    apply congrArg total
    funext i
    simp only [Dual.mul]
    grind
  rw [rho_derivative _ _ _ _ (dot_nonneg (fun i => (r i).v)) hv hlog, norm]
  grind

end Loss

/-! ## Shonan (`global/graph.rs`, `global/lifted.rs`, `global/trust_region.rs`)

The storage convention is `Zᵢ = Rᵢᵀ` at rank three. At any rank, the lifted matrix
consists of `n` blocks of three rows each. -/

namespace Shonan

/-- One node's three rows. -/
abbrev Block (α : Type) (p : Nat) := Fin 3 → Fin p → α

/-- The `3n × p` matrix seen by the connection Laplacian. -/
abbrev Lifted (α : Type) (n p : Nat) := Fin n → Block α p

/-- The `3 × 3` identity. -/
def identity : Block α 3 := fun a b => if a = b then 1 else 0

/-- Transpose of a square block. -/
def transpose (M : Block α 3) : Block α 3 := fun a b => M b a

/-- Pointwise subtraction. -/
def sub (X Y : Block α p) : Block α p := fun a c => X a c - Y a c

/-- Scalar multiplication. -/
def scale (k : α) (X : Block α p) : Block α p := fun a c => k * X a c

/-- Left multiplication by a `3 × 3` block. -/
def mul (M : Block α 3) (X : Block α p) : Block α p :=
  fun a c => total (fun b => M a b * X b c)

/-- The block product `XYᵀ`. -/
def gram (X Y : Block α p) : Block α 3 := fun a b => dot (X a) (Y b)

/-- Frobenius product on a single block. -/
def fro (X Y : Block α p) : α := total (fun a => dot (X a) (Y a))

/-- `tr(XᵀY)`, summed over the nodes. -/
def inner (X Y : Lifted α n p) : α := total (fun i => fro (X i) (Y i))

private theorem fro_swap (X Y : Block α p) : fro X Y = fro Y X := by
  simp only [fro, dot, CommSemiring.mul_comm]

private theorem transpose_gram (X Y : Block α p) : transpose (gram X Y) = gram Y X := by
  funext a b
  simp only [transpose, gram, dot, CommSemiring.mul_comm]

private theorem fro_transpose (M N : Block α 3) : fro (transpose M) (transpose N) = fro M N := by
  exact total_swap (fun a b => M b a * N b a)

private theorem fro_sub (X Y Z : Block α p) : fro X (sub Y Z) = fro X Y - fro X Z := by
  have distrib (x y z : α) : x * (y - z) = x * y - x * z := by grind
  simp only [fro, dot, sub, distrib, total_sub]

private theorem sub_fro (X Y Z : Block α p) : fro (sub X Y) Z = fro X Z - fro Y Z := by
  rw [fro_swap, fro_sub, fro_swap Z X, fro_swap Z Y]

private theorem fro_scale (X Y : Block α p) (k : α) : fro X (scale k Y) = k * fro X Y := by
  have commute (x y : α) : x * (k * y) = k * (x * y) := by grind
  simp only [fro, dot, scale, commute, total_scale]

private theorem fro_mul (X Y : Block α p) (M : Block α 3) :
    fro X (mul M Y) = fro (gram X Y) M := by
  apply congrArg total
  funext a
  simp only [gram, dot, mul, ← total_scale, ← total_mul]
  rw [total_swap]
  apply congrArg total
  funext b
  apply congrArg total
  funext c
  grind

private theorem fro_adjoint (M : Block α 3) (X Y : Block α p) :
    fro (mul (transpose M) X) Y = fro X (mul M Y) := by
  rw [fro_swap, fro_mul, fro_mul, ← transpose_gram, fro_transpose]

private theorem mul_assoc (M N : Block α 3) (X : Block α p) :
    mul M (mul N X) = mul (mul M N) X := by
  funext a c
  simp only [mul, ← total_scale, ← total_mul, Semiring.mul_assoc]
  rw [total_swap]

private theorem identity_mul (X : Block α p) : mul identity X = X := by
  funext a c
  refine Eq.trans ?_ (total_pick a (fun b => X b c))
  apply congrArg total
  funext b
  simp only [identity]
  grind

private theorem mul_identity (M : Block α 3) : mul M identity = M := by
  funext a c
  refine Eq.trans ?_ (total_pick c (fun b => M a b))
  apply congrArg total
  funext b
  simp only [identity]
  grind

private theorem gram_mul (M : Block α 3) (X Y : Block α p) :
    gram (mul M X) Y = mul M (gram X Y) := by
  funext a b
  simp only [gram, dot, mul, ← total_mul, ← total_scale, Semiring.mul_assoc]
  rw [total_swap]

/-- Directed edge. The cost identity only requires `R̃R̃ᵀ = I`. -/
structure Edge (α : Type) [Field α] (n : Nat) where
  i : Fin n
  j : Fin n
  rotation : Block α 3
  weight : α
  orthogonal : mul rotation (transpose rotation) = identity

/-- The transposed chordal residual `R̃ᵀ Zᵢ − Zⱼ`. -/
def residual (e : Edge α n) (Z : Lifted α n p) : Block α p :=
  sub (mul (transpose e.rotation) (Z e.i)) (Z e.j)

/-- Insert a block at one node. -/
private def scatter (i : Fin n) (B : Block α p) : Lifted α n p :=
  fun j => if j = i then B else fun _ _ => 0

/-- `LZ` by accumulating the two rows of every edge. The diagonal blocks each
get `κI`, the off-diagonals `−κR̃` and `−κR̃ᵀ`. -/
def laplace (Z : Lifted α n p) : List (Edge α n) → Lifted α n p
  | [] => fun _ _ _ => 0
  | e :: es =>
    let fromRow := scale e.weight (sub (Z e.i) (mul e.rotation (Z e.j)))
    let toRow := scale e.weight (sub (Z e.j) (mul (transpose e.rotation) (Z e.i)))
    fun i a c => scatter e.i fromRow i a c + scatter e.j toRow i a c + laplace Z es i a c

/-- Linearity justifies applying the fixed Laplacian separately to the value
and both variations in `costJet`. -/
theorem laplace_linear (es : List (Edge α n)) (X Y : Lifted α n p) (k : α) :
    laplace (fun i a c => X i a c + k * Y i a c) es =
      fun i a c => laplace X es i a c + k * laplace Y es i a c := by
  have linear (M : Block α 3) (U V : Block α p) :
      mul M (fun a c => U a c + k * V a c) =
        fun a c => mul M U a c + k * mul M V a c := by
    have eq (x y z : α) : x * (y + k * z) = x * y + k * (x * z) := by grind
    funext a c
    simp only [mul, eq, total_add, total_scale]
  induction es with
  | nil => funext i a c; simp only [laplace]; grind
  | cons e es ih =>
    funext i a c
    simp only [laplace, ih, scatter]
    split <;> split <;> (try simp only [scale, sub, linear]) <;> grind

private theorem inner_add (X Y Z : Lifted α n p) :
    inner X (fun i a c => Y i a c + Z i a c) = inner X Y + inner X Z := by
  simp only [inner, fro, dot, Semiring.left_distrib, total_add]

private theorem inner_zero (X : Lifted α n p) : inner X (fun _ _ _ => 0) = 0 := by
  simp only [inner, fro, dot, Semiring.mul_zero, total_zero]

private theorem inner_scatter (X : Lifted α n p) (i : Fin n) (B : Block α p) :
    inner X (scatter i B) = fro (X i) B := by
  refine Eq.trans ?_ (total_pick i (fun j => fro (X j) B))
  apply congrArg total
  funext j
  by_cases h : j = i
  · simp only [scatter, h, ↓reduceIte]
  · simp only [scatter, h, ↓reduceIte, fro, dot, Semiring.mul_zero, total_zero]

private theorem edge_pairing (e : Edge α n) (es : List (Edge α n)) (X Y : Lifted α n p) :
    inner X (laplace Y (e :: es)) =
      e.weight * fro (residual e X) (residual e Y) + inner X (laplace Y es) := by
  simp only [laplace, inner_add, inner_scatter, fro_scale, residual]
  rw [sub_fro, fro_adjoint]
  have distrib (M : Block α 3) (U V : Block α p) :
      mul M (sub U V) = sub (mul M U) (mul M V) := by
    have eq (x y z : α) : x * (y - z) = x * y - x * z := by grind
    funext a c
    simp only [mul, sub, eq, total_sub]
  rw [distrib, mul_assoc, e.orthogonal, identity_mul]
  simp only [fro_sub]
  grind

/-- Symmetry of the assembled connection Laplacian, including repeated edges. -/
theorem laplace_symmetric (es : List (Edge α n)) (X Y : Lifted α n p) :
    inner X (laplace Y es) = inner Y (laplace X es) := by
  induction es with
  | nil => simp only [laplace, inner_zero]
  | cons e es ih => rw [edge_pairing, edge_pairing, ih, fro_swap]

/-- RotationGraph's cost on `Rᵢ`, before lifting. -/
def chordal (R : Fin n → Block α 3) (es : List (Edge α n)) : α :=
  (es.map fun e =>
    let d := sub (mul (R e.i) e.rotation) (R e.j)
    e.weight * fro d d).sum

/-- `tr(ZᵀLZ) = Σ κ‖Rᵢ R̃ − Rⱼ‖²` with the stored blocks `Zᵢ = Rᵢᵀ`. -/
theorem trace_cost (R : Fin n → Block α 3) (es : List (Edge α n)) :
    let Z := fun i => transpose (R i)
    inner Z (laplace Z es) = chordal R es := by
  intro Z
  induction es with
  | nil => exact inner_zero Z
  | cons e es ih =>
    have eq : residual e Z = transpose (sub (mul (R e.i) e.rotation) (R e.j)) := by
      funext a b
      simp only [residual, Z, transpose, mul, sub, CommSemiring.mul_comm]
    rw [edge_pairing, eq, fro_transpose, ih]
    simp only [chordal, List.map_cons, List.sum_cons]

/-! ### Multipliers and the certificate -/

/-- Symmetric part of a square block. -/
def sym (M : Block α 3) : Block α 3 := fun a b => (1 / 2) * (M a b + M b a)

/-- Block-diagonal multipliers `Λᵢ = sym((LZ)ᵢ Zᵢᵀ)`. -/
def multipliers (es : List (Edge α n)) (Z : Lifted α n p) : Fin n → Block α 3 :=
  fun i => sym (gram (laplace Z es i) (Z i))

/-- Action of the certificate matrix `S = L − Λ`. -/
def certificate (es : List (Edge α n)) (Λ : Fin n → Block α 3) (X : Lifted α n p) :
    Lifted α n p :=
  fun i => sub (laplace X es i) (mul (Λ i) (X i))

private theorem laplace_exact (Z : Lifted α n p) (es : List (Edge α n))
    (exactEdges : ∀ e ∈ es, mul (transpose e.rotation) (Z e.i) = Z e.j) :
    laplace Z es = fun _ _ _ => 0 := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    have hj := exactEdges e (by simp)
    have hi : mul e.rotation (Z e.j) = Z e.i := by
      rw [← hj, mul_assoc, e.orthogonal, identity_mul]
    rw [laplace, ih (fun f hf => exactEdges f (by simp [hf])), hi, hj]
    funext i a c
    simp only [scatter]
    split <;> split <;> (try simp only [scale, sub]) <;> grind

private theorem certificate_of_exact (Z : Lifted α n p) (es : List (Edge α n))
    (exactEdges : ∀ e ∈ es, mul (transpose e.rotation) (Z e.i) = Z e.j) (X : Lifted α n m) :
    certificate es (multipliers es Z) X = laplace X es := by
  funext i a c
  simp only [certificate, multipliers, laplace_exact Z es exactEdges, sub, mul, sym,
    gram, dot, Semiring.zero_mul, total_zero, AddCommMonoid.zero_add, Semiring.mul_zero]
  grind

/-- With every measurement exact, `LZ` vanishes, hence so does `(L − Λ)Z`
for the multipliers computed from that same `Z`. -/
theorem certificate_exact (Z : Lifted α n p) (es : List (Edge α n))
    (exactEdges : ∀ e ∈ es, mul (transpose e.rotation) (Z e.i) = Z e.j) :
    certificate es (multipliers es Z) Z = fun _ _ _ => 0 := by
  rw [certificate_of_exact Z es exactEdges, laplace_exact Z es exactEdges]

/-- With exact measurements and nonnegative weights, the unshifted certificate
is positive semidefinite on test matrices of any rank. -/
theorem certificate_exact_psd [LE α] [LT α] [Std.IsLinearOrder α] [Std.LawfulOrderLT α]
    [OrderedRing α] (Z : Lifted α n p) (es : List (Edge α n))
    (exactEdges : ∀ e ∈ es, mul (transpose e.rotation) (Z e.i) = Z e.j)
    (weights : ∀ e ∈ es, 0 ≤ e.weight) (X : Lifted α n m) :
    0 ≤ inner X (certificate es (multipliers es Z) X) := by
  rw [certificate_of_exact Z es exactEdges]
  clear exactEdges
  induction es with
  | nil => rw [laplace, inner_zero]; grind
  | cons e es ih =>
    have tail := ih (fun f hf => weights f (by simp [hf]))
    have norm : 0 ≤ fro (residual e X) (residual e X) :=
      total_nonneg _ (fun _ => dot_nonneg _)
    have := OrderedRing.mul_nonneg (weights e (by simp)) norm
    rw [edge_pairing]
    grind

/-! ### Stiefel geometry and Hessian -/

/-- Orthonormal rows at each node. -/
def Stiefel (Z : Lifted α n p) : Prop := ∀ i, gram (Z i) (Z i) = identity

/-- `ξᵢ Zᵢᵀ + Zᵢ ξᵢᵀ = 0` at each node. -/
def Tangent (Z ξ : Lifted α n p) : Prop := ∀ i, sym (gram (ξ i) (Z i)) = fun _ _ => 0

/-- Orthogonal projection onto the tangent space. -/
def project (Z V : Lifted α n p) : Lifted α n p :=
  fun i => sub (V i) (mul (sym (gram (V i) (Z i))) (Z i))

/-- `P_Z(2 S ξ)` in the original cost units, before division by `κ_max`. -/
def hessian (es : List (Edge α n)) (Z ξ : Lifted α n p) : Lifted α n p :=
  project Z (fun i => scale 2 (certificate es (multipliers es Z) ξ i))

/-- Projection enforces the linearized constraint. -/
theorem project_tangent [IsCharP α 0] (Z V : Lifted α n p) (hz : Stiefel Z) :
    Tangent Z (project Z V) := by
  have sub_gram (X Y W : Block α p) :
      gram (sub X Y) W = sub (gram X W) (gram Y W) := by
    have eq (x y z : α) : (x - y) * z = x * z - y * z := by grind
    funext a b
    simp only [gram, dot, sub, eq, total_sub]
  intro i
  rw [project, sub_gram, gram_mul, hz i, mul_identity]
  funext a b
  simp only [sym, sub]
  grind

private theorem fro_sym (M N : Block α 3) : fro M (sym N) = fro (sym M) N := by
  have expand (A B : Block α 3) :
      fro A (sym B) = (1 / 2) * (fro A B + fro A (transpose B)) := by
    change fro A (scale (1 / 2) (fun a b => B a b + B b a)) = _
    rw [fro_scale]
    simp only [fro, dot, transpose, Semiring.left_distrib, total_add]
  have trans : fro M (transpose N) = fro (transpose M) N :=
    (fro_transpose M (transpose N)).symm
  rw [fro_swap (sym M), expand, expand, trans, fro_swap N M, fro_swap N (transpose M)]

/-- Pairing against a tangent vector discards the normal component. -/
theorem inner_project (Z ξ V : Lifted α n p) (ht : Tangent Z ξ) :
    inner ξ (project Z V) = inner ξ V := by
  apply congrArg total
  funext i
  rw [project, fro_sub, fro_mul, fro_sym, ht i]
  simp only [fro, dot, Semiring.zero_mul, total_zero]
  grind

/-- Normal acceleration `Aᵢ = −ξᵢ ξᵢᵀ Zᵢ` for the second-order model. -/
def normalAcceleration (Z ξ : Lifted α n p) : Lifted α n p :=
  fun i => mul (scale (-1) (gram (ξ i) (ξ i))) (Z i)

/-- Add jets component by component. -/
private def sumJet (f : Fin m → Jet α) : Jet α :=
  ⟨total (fun i => (f i).v), total (fun i => (f i).d), total (fun i => (f i).dd)⟩

/-- One entry of the constraint product `Zᵢ(t) Zᵢ(t)ᵀ`. -/
def constraintJet (Z ξ A : Lifted α n p) (i : Fin n) (a b : Fin 3) : Jet α :=
  sumJet fun c =>
    Jet.mul ⟨Z i a c, ξ i a c, A i a c⟩ ⟨Z i b c, ξ i b c, A i b c⟩

/-- The chosen acceleration preserves all row constraints through second order. -/
theorem stiefel_jet [IsCharP α 0] (Z ξ : Lifted α n p) (hz : Stiefel Z) (ht : Tangent Z ξ)
    (i : Fin n) (a b : Fin 3) :
    constraintJet Z ξ (normalAcceleration Z ξ) i a b = Jet.const (identity a b) := by
  let A := normalAcceleration Z ξ
  have accel : gram (A i) (Z i) = scale (-1) (gram (ξ i) (ξ i)) := by
    unfold A
    rw [normalAcceleration, gram_mul, hz, mul_identity]
  ext
  · exact congrFun (congrFun (hz i) a) b
  · simp only [constraintJet, sumJet, Jet.mul, Jet.const, total_add]
    change gram (ξ i) (Z i) a b + gram (Z i) (ξ i) a b = 0
    have tangent := congrFun (congrFun (ht i) a) b
    rw [← transpose_gram (ξ i)]
    simp only [sym, transpose] at tangent ⊢
    grind
  · simp only [constraintJet, sumJet, Jet.mul, Jet.const, total_add, total_scale]
    change gram (A i) (Z i) a b + 2 * gram (ξ i) (ξ i) a b + gram (Z i) (A i) a b = 0
    rw [← transpose_gram (A i), accel]
    have symmetric := congrFun (congrFun (transpose_gram (ξ i) (ξ i)) a) b
    simp only [transpose, scale] at symmetric ⊢
    grind

/-- The jet of `tr(ZᵀLZ)`. The fixed linear operator `L` acts coefficientwise. -/
def costJet (es : List (Edge α n)) (Z ξ A : Lifted α n p) : Jet α :=
  sumJet fun i => sumJet fun a => sumJet fun c =>
    Jet.mul ⟨Z i a c, ξ i a c, A i a c⟩
      ⟨laplace Z es i a c, laplace ξ es i a c, laplace A es i a c⟩

/-- The first variation pairs the projected gradient with the tangent. -/
theorem first_variation (es : List (Edge α n)) (Z ξ A : Lifted α n p) (ht : Tangent Z ξ) :
    (costJet es Z ξ A).d = inner ξ (project Z (fun i => scale 2 (laplace Z es i))) := by
  rw [inner_project Z ξ _ ht]
  simp only [costJet, sumJet, Jet.mul, total_add]
  change inner ξ (laplace Z es) + inner Z (laplace ξ es) = _
  rw [laplace_symmetric es Z]
  simp only [inner, fro_scale, total_scale]
  grind

private theorem acceleration_term [IsCharP α 0] (es : List (Edge α n)) (Z ξ : Lifted α n p)
    (i : Fin n) :
    fro (normalAcceleration Z ξ i) (laplace Z es i) =
      (-1) * fro (ξ i) (mul (multipliers es Z i) (ξ i)) := by
  have symmetric : sym (gram (ξ i) (ξ i)) = gram (ξ i) (ξ i) := by
    funext a b
    have := congrFun (congrFun (transpose_gram (ξ i) (ξ i)) a) b
    simp only [sym, transpose] at this ⊢
    grind
  rw [fro_swap, normalAcceleration, fro_mul, fro_scale, multipliers, fro_mul,
    fro_sym, symmetric, fro_swap]

/-- The second variation on the feasible jet of `stiefel_jet` is exactly
`⟨ξ, P_Z(2 (L − Λ) ξ)⟩`. This also holds away from critical points. -/
theorem second_variation [IsCharP α 0] (es : List (Edge α n)) (Z ξ : Lifted α n p)
    (ht : Tangent Z ξ) :
    (costJet es Z ξ (normalAcceleration Z ξ)).dd = inner ξ (hessian es Z ξ) := by
  let A := normalAcceleration Z ξ
  simp only [costJet, sumJet, Jet.mul, total_add, total_scale]
  change inner A (laplace Z es) + 2 * inner ξ (laplace ξ es) + inner Z (laplace A es) = _
  rw [laplace_symmetric es Z, hessian, inner_project Z ξ _ ht]
  simp only [A, inner, certificate, acceleration_term, fro_scale, fro_sub, total_scale,
    total_sub]
  grind

/-! ### What a shifted certificate guarantees -/

/-- Trace of one square block. -/
def trace (M : Block α 3) : α := total (fun a => M a a)

private theorem fro_identity (M : Block α 3) : fro identity M = trace M := by
  apply congrArg total
  funext a
  refine Eq.trans ?_ (total_pick a (M a))
  apply congrArg total
  funext b
  simp only [identity]
  grind

attribute [local instance] Semiring.natCast

private theorem total_const (x : α) : total (fun _ : Fin n => x) = (n : α) * x := by
  induction n with
  | zero => change (0 : α) = (↑(0 : Nat) : α) * x; grind
  | succ n ih => rw [total_succ, ih, Semiring.natCast_succ]; grind

private theorem norm_stiefel (Y : Lifted α n p) (hy : Stiefel Y) :
    inner Y Y = 3 * (n : α) := by
  have eq : (fun i => fro (Y i) (Y i)) = (fun _ => (3 : α)) := by
    funext i
    change trace (gram (Y i) (Y i)) = 3
    rw [hy i]
    simp only [trace, identity, ↓reduceIte, total_const]
    grind
  rw [inner, eq, total_const]
  grind

/-- The sum of the multiplier traces is the lifted objective at the proposed solution. -/
theorem multiplier_trace [IsCharP α 0] (es : List (Edge α n)) (Z : Lifted α n p) :
    total (fun i => trace (multipliers es Z i)) = inner Z (laplace Z es) := by
  apply congrArg total
  funext i
  rw [fro_swap]
  apply congrArg total
  funext a
  simp only [multipliers, sym, gram]
  grind

/-- If the shifted matrix is positive semidefinite, every feasible competitor
of rank `m` has cost at least `tr Λ − 3nη`. The factorization test is external. -/
theorem certificate_bound [LE α] [LT α] [Std.IsLinearOrder α] [Std.LawfulOrderLT α]
    [OrderedRing α] (es : List (Edge α n)) (Z : Lifted α n p) (η : α)
    (psd : ∀ X : Lifted α n m, 0 ≤ inner X (fun i a c =>
      certificate es (multipliers es Z) X i a c + η * X i a c))
    (Y : Lifted α n m) (hy : Stiefel Y) :
    inner Z (laplace Z es) - 3 * (n : α) * η ≤ inner Y (laplace Y es) := by
  let Λ := multipliers es Z
  unfold Stiefel at hy
  have subtract : inner Y (certificate es Λ Y) =
      inner Y (laplace Y es) - total (fun i => trace (Λ i)) := by
    simp only [inner, certificate, fro_sub, fro_mul, hy, fro_identity, total_sub]
  have h := psd Y
  rw [inner_add, subtract] at h
  unfold Λ at h
  rw [multiplier_trace] at h
  have shift : inner Y (fun i a c => η * Y i a c) = η * inner Y Y := by
    change inner Y (fun i => scale η (Y i)) = _
    simp only [inner, fro_scale, total_scale]
  rw [shift, norm_stiefel Y hy] at h
  grind

end Shonan
end Liebe.Solver
