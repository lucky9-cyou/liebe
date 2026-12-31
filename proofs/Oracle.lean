import LiebeProofs

/-! # `lake exe oracle`: golden fixtures from the proven definitions

Every output below is computed by evaluating, at `Rat`, the very definitions the theorems in
`LiebeProofs` are stated about (`MV.gp`, `MV.wedge`, `MV.join`, `MV.sandwich`, `MV.reflect`,
`MV.normalized`, `MV.motorInverse`, `MV.twistBivector`, `Pga.Quaternion.product`,
`Pga.Quaternion.rotationMatrix`, `Pga.halfTurnLog`, `Lie.Sim3.mul`/`act`/`inv`, `Lie.conj`,
`Basis.cumulative`, `Rot.gramSchmidt`, `Rot.gradient`, `Direction.angular`/`differential`,
`Proximity.contact`/`gradient`, `Series.*Coeffs` and `Series.*Term`,
`Exp.wCoeffs`/`Exp.kpow`, `Exp.expSeries`, `Exp.sim3`, `Exp.se23`, `Jacobian.jlApply`,
`Jacobian.ad`, `Se23.jlApply`, `Se23.ad`, `Se23.adjoint`, and for CGA
`Cga.MV.gp`/`wedge`/`sandwich`/`dual`/`undual`). Arithmetic is exact. Inputs are deterministic
(a fixed-seed LCG) and dyadic wherever the theorems allow, so they are exactly representable
in `f64`. Both precisions replay the fixtures in the core and spline tests.

Output: `fixtures/<category>.json`. Each number is `["p/q", "d.ddd…e±x"]`: the exact rational
and its value rounded half-up to 40 significant digits, which `str::parse::<f64>` rounds
correctly. Arrays use the storage orders of `docs/decisions.md`; full multivectors use the
field order of `Pga.MV`. -/

open Liebe

namespace Oracle

/-! ## Exact numbers as JSON -/

def digitCount (n : Nat) : Nat := (toString n).length

/-- `r` rounded half-up to `sig` significant digits, as `d.ddd…e±x`. -/
def decimal (r : Rat) (sig : Nat := 40) : String :=
  if r == 0 then "0" else
  let sign := if r < 0 then "-" else ""
  let p : Nat := r.num.natAbs
  let q : Nat := r.den
  -- `10^e ≤ p/q < 10^(e+1)` with `e ∈ {e₀ − 1, e₀}`.
  let e₀ : Int := (digitCount p : Int) - (digitCount q : Int)
  let atLeast (e : Int) : Bool := if e ≥ 0 then p ≥ q * 10 ^ e.toNat else p * 10 ^ (-e).toNat ≥ q
  let e := if atLeast e₀ then e₀ else e₀ - 1
  let k : Int := (sig : Int) - 1 - e
  let (num, den) := if k ≥ 0 then (p * 10 ^ k.toNat, q) else (p, q * 10 ^ (-k).toNat)
  let m := (2 * num + den) / (2 * den)
  let (m, e) := if m ≥ 10 ^ sig then (m / 10, e + 1) else (m, e)
  let ds := toString m
  s!"{sign}{ds.take 1}.{ds.drop 1}e{e}"

def number (r : Rat) : String := s!"[\"{r.num}/{r.den}\", \"{decimal r}\"]"

def array (xs : List Rat) : String := "[" ++ ", ".intercalate (xs.map number) ++ "]"

/-- One test case: named input and output arrays, plus runtime sanity checks of the oracle
itself (expected grades, theorem hypotheses), which must all hold. -/
structure Case where
  name : String
  inputs : List (String × List Rat)
  outputs : List (String × List Rat)
  checks : List (String × Bool) := []

def fields (kvs : List (String × List Rat)) : String :=
  ", ".intercalate (kvs.map fun (k, v) => s!"\"{k}\": {array v}")

def Case.json (c : Case) : String :=
  s!"    \{\"name\": \"{c.name}\",\n     \"in\": \{{fields c.inputs}},\n     \"out\": \{{fields c.outputs}}}"

def fixture (category description : String) (cases : List Case) : String :=
  s!"\{\"category\": \"{category}\",\n \"description\": \"{description}\",\n \"cases\": [\n" ++
    ",\n".intercalate (cases.map Case.json) ++ "\n]}\n"

/-! ## Deterministic inputs -/

abbrev Gen := StateM Nat

/-- A 31-bit draw from a 64-bit LCG (Knuth's MMIX constants). -/
def draw : Gen Nat := modifyGet fun s =>
  let s' := (s * 6364136223846793005 + 1442695040888963407) % 2 ^ 64
  (s' / 2 ^ 33, s')

/-- A dyadic `k/4` with `k ∈ [−12, 12]`. -/
def dyadic : Gen Rat := do
  let n ← draw
  return ((n % 25 : Nat) : Rat) / 4 - 3

def dyadics (n : Nat) : Gen (List Rat) := (List.range n).mapM fun _ => dyadic

/-- A nonzero dyadic. -/
partial def nonzeroDyadic : Gen Rat := do
  let x ← dyadic
  if x == 0 then nonzeroDyadic else return x

def choose {β : Type} [Inhabited β] (xs : List β) : Gen β := do
  let n ← draw
  return xs[n % xs.length]!

def signed (x : Rat) : Gen Rat := do
  let n ← draw
  return if n % 2 == 0 then x else -x

/-- Integer quaternions with integer norm, `(w, x, y, z, n)`: their unit quaternion `q/n` and
rotation matrix are exact rationals. -/
def pythagoreanQuaternions : List (List Rat × Rat) :=
  [([1, 2, 2, 4], 5), ([2, 3, 6, 0], 7), ([1, 4, 8, 0], 9), ([2, 4, 5, 6], 9),
   ([1, 2, 4, 10], 11), ([2, 5, 14, 0], 15), ([4, 4, 7, 0], 9), ([0, 3, 4, 12], 13)]

/-- A random signed permutation of a Pythagorean quaternion, with its norm. -/
def integerQuaternion : Gen (List Rat × Rat) := do
  let (q, n) ← choose pythagoreanQuaternions
  let k ← draw
  let rotated := (q.drop (k % 4)) ++ (q.take (k % 4))
  let q ← rotated.mapM signed
  return (q, n)

/-! ## PGA helpers in storage order -/

open Pga.MV in
def mvList (a : Pga.MV Rat) : List Rat :=
  [a.s, a.e0, a.e1, a.e2, a.e3, a.e23, a.e31, a.e12, a.e01, a.e02, a.e03, a.e032, a.e013, a.e021,
   a.e123, a.e0123]

def mvOf (l : List Rat) : Pga.MV Rat :=
  ⟨l[0]!, l[1]!, l[2]!, l[3]!, l[4]!, l[5]!, l[6]!, l[7]!, l[8]!, l[9]!, l[10]!, l[11]!, l[12]!,
   l[13]!, l[14]!, l[15]!⟩

def planeOf (l : List Rat) : Pga.MV Rat := Pga.MV.plane l[0]! l[1]! l[2]! l[3]!
def lineOf (l : List Rat) : Pga.MV Rat := Pga.MV.line l[0]! l[1]! l[2]! l[3]! l[4]! l[5]!
def pointOf (l : List Rat) : Pga.MV Rat := Pga.MV.point l[0]! l[1]! l[2]! l[3]!
def motorOf (l : List Rat) : Pga.MV Rat :=
  Pga.MV.motor l[0]! l[1]! l[2]! l[3]! l[4]! l[5]! l[6]! l[7]!

def planeList (a : Pga.MV Rat) : List Rat := [a.e0, a.e1, a.e2, a.e3]
def lineList (a : Pga.MV Rat) : List Rat := [a.e23, a.e31, a.e12, a.e01, a.e02, a.e03]
def pointList (a : Pga.MV Rat) : List Rat := [a.e032, a.e013, a.e021, a.e123]
def motorList (a : Pga.MV Rat) : List Rat := [a.s, a.e23, a.e31, a.e12, a.e0123, a.e01, a.e02, a.e03]

/-- `a` has no components outside `keep` (by `mvList` index). -/
def onlyIn (keep : List Nat) (a : Pga.MV Rat) : Bool :=
  ((mvList a).zipIdx.all fun (x, i) => keep.contains i || x == 0)

def planeIdx : List Nat := [1, 2, 3, 4]
def lineIdx : List Nat := [5, 6, 7, 8, 9, 10]
def pointIdx : List Nat := [11, 12, 13, 14]
def evenIdx : List Nat := [0, 5, 6, 7, 8, 9, 10, 15]
def pseudoIdx : List Nat := [15]

/-- A simple line: the join of two dyadic points. -/
def randomLine : Gen (List Rat) := do
  let p ← dyadics 3
  let q ← dyadics 3
  return lineList (Pga.MV.join (Pga.MV.point p[0]! p[1]! p[2]! 1) (Pga.MV.point q[0]! q[1]! q[2]! 1))

def randomPoint : Gen (List Rat) := do
  let v ← dyadics 3
  let w ← choose ([1, 1, 1/2, 2, 0, -1] : List Rat)
  return v ++ [w]

/-! ## Rotation matrices through the proven rotor action (`rotor_point`) -/

/-- Hamilton coordinates in the order [w,x,y,z]. -/
def quaternionOf (q : List Rat) : Pga.Quaternion Rat := ⟨q[0]!, ⟨q[1]!, q[2]!, q[3]!⟩⟩

/-- The normalized rotor action of `Pga.Quaternion.rotation_action`. -/
def rotationMatrix (q : List Rat) : Lie.M3 Rat :=
  let a := quaternionOf q
  a.rotationMatrix (1 / a.normSq)

def m3List (a : Lie.M3 Rat) : List Rat :=
  [a.a₁₁, a.a₁₂, a.a₁₃, a.a₂₁, a.a₂₂, a.a₂₃, a.a₃₁, a.a₃₂, a.a₃₃]

def m3Of (l : List Rat) : Lie.M3 Rat :=
  ⟨l[0]!, l[1]!, l[2]!, l[3]!, l[4]!, l[5]!, l[6]!, l[7]!, l[8]!⟩

def v3List (v : Lie.V3 Rat) : List Rat := [v.x, v.y, v.z]
def v3Of (l : List Rat) : Lie.V3 Rat := ⟨l[0]!, l[1]!, l[2]!⟩

def isOrthogonal (r : Lie.M3 Rat) : Bool :=
  m3List (r.transpose.mul r) == m3List Lie.M3.one && m3List r.cof == m3List r

/-! ## Categories -/

/-- Full 16-component products of random dyadic multivectors. -/
def pgaProducts : Gen (List Case) := (List.range 24).mapM fun i => do
  let a ← dyadics 16
  let b ← dyadics 16
  let (x, y) := (mvOf a, mvOf b)
  return {
    name := s!"products/{i}"
    inputs := [("a", a), ("b", b)]
    outputs := [("gp", mvList (x * y)), ("wedge", mvList (Pga.MV.wedge x y)),
      ("join", mvList (Pga.MV.join x y)), ("reverse", mvList (Pga.MV.reverse x)),
      ("involute", mvList (Pga.MV.involute x)), ("rcomp", mvList (Pga.MV.rcomp x))] }

/-- Meet, join and dual on planes, lines and points. -/
def pgaIncidence : Gen (List Case) := (List.range 24).mapM fun i => do
  let p ← dyadics 4
  let q ← dyadics 4
  let l ← randomLine
  let k ← randomLine
  let x ← randomPoint
  let y ← randomPoint
  let (P, Q, L, K, X, Y) := (planeOf p, planeOf q, lineOf l, lineOf k, pointOf x, pointOf y)
  let pq := Pga.MV.wedge P Q
  let pl := Pga.MV.wedge P L
  let lp := Pga.MV.wedge L P
  let px := Pga.MV.wedge P X
  let xp := Pga.MV.wedge X P
  let lk := Pga.MV.wedge L K
  let xy := Pga.MV.join X Y
  let xl := Pga.MV.join X L
  let lx := Pga.MV.join L X
  return {
    name := s!"incidence/{i}"
    inputs := [("plane_p", p), ("plane_q", q), ("line_l", l), ("line_k", k), ("point_x", x),
      ("point_y", y)]
    outputs := [("p_meet_q", lineList pq), ("p_meet_l", pointList pl), ("l_meet_p", pointList lp),
      ("p_meet_x", [px.e0123]), ("x_meet_p", [xp.e0123]), ("l_meet_k", [lk.e0123]),
      ("x_join_y", lineList xy), ("x_join_l", planeList xl), ("l_join_x", planeList lx),
      ("dual_p", pointList (Pga.MV.rcomp P)), ("dual_x", planeList (Pga.MV.rcomp X)),
      ("dual_l", lineList (Pga.MV.rcomp L))]
    checks := [("p∧q is a line", onlyIn lineIdx pq), ("p∧l is a point", onlyIn pointIdx pl),
      ("l∧p is a point", onlyIn pointIdx lp), ("p∧x is a pseudoscalar", onlyIn pseudoIdx px),
      ("x∧p is a pseudoscalar", onlyIn pseudoIdx xp), ("l∧k is a pseudoscalar", onlyIn pseudoIdx lk),
      ("x∨y is a line", onlyIn lineIdx xy), ("x∨l is a plane", onlyIn planeIdx xl),
      ("l∨x is a plane", onlyIn planeIdx lx)] }

/-- Motor products, Study residuals, inverses and normalization. -/
def pgaMotor : Gen (List Case) := (List.range 24).mapM fun i => do
  let a ← dyadics 8
  let b ← dyadics 8
  let p ← dyadics 4
  let q ← dyadics 4
  let (M, N) := (motorOf a, motorOf b)
  let mn := M * N
  let mm := M * Pga.MV.reverse M
  let n2 := mm.s
  let inv := Pga.MV.motorInverse M (1 / n2)
  let pq := planeOf p * planeOf q
  -- Normalization needs `r = 1/n₁` rational: take the rotor lane from a Pythagorean quaternion.
  let (rq, n) ← integerQuaternion
  let ideal ← dyadics 4
  let raw := rq ++ ideal
  let unit := Pga.MV.normalized raw[0]! raw[1]! raw[2]! raw[3]! raw[4]! raw[5]! raw[6]! raw[7]! (1 / n)
  -- A rigid motion `T(u) R(q/n)` with `t = −2u`.
  let t ← dyadics 3
  let rigid := Pga.MV.translator (-t[0]! / 2) (-t[1]! / 2) (-t[2]! / 2) *
    Pga.MV.rotor (rq[0]! / n) (rq[1]! / n) (rq[2]! / n) (rq[3]! / n)
  return {
    name := s!"motor/{i}"
    inputs := [("m", a), ("n", b), ("plane_p", p), ("plane_q", q), ("raw", raw),
      ("quaternion", rq.map (· / n)), ("translation", t)]
    outputs := [("m_times_n", motorList mn), ("reverse_m", motorList (Pga.MV.reverse M)),
      ("study_m", [mm.s - 1, mm.e0123 / 2]), ("inverse_m", motorList inv),
      ("p_times_q", motorList pq), ("normalized_raw", motorList unit),
      ("rigid", motorList rigid)]
    checks := [("m n is even", onlyIn evenIdx mn), ("p q is even", onlyIn evenIdx pq),
      ("nonzero rotor norm", n2 != 0),
      ("m m⁻¹ = 1", mvList (M * inv) == mvList (Pga.MV.scalar 1)),
      ("m⁻¹ m = 1", mvList (inv * M) == mvList (Pga.MV.scalar 1)),
      ("normalized is unit", mvList (unit * Pga.MV.reverse unit) == mvList (Pga.MV.scalar 1)),
      ("rigid is unit", mvList (rigid * Pga.MV.reverse rigid) == mvList (Pga.MV.scalar 1))] }

/-- The even sandwich `M X M̃` of general (non-unit) motors on every object type. -/
def pgaSandwich : Gen (List Case) := (List.range 24).mapM fun i => do
  let m ← dyadics 8
  let p ← dyadics 4
  let x ← randomPoint
  let l ← randomLine
  let b ← dyadics 6
  let M := motorOf m
  let sp := Pga.MV.sandwich M (planeOf p)
  let sx := Pga.MV.sandwich M (pointOf x)
  let sl := Pga.MV.sandwich M (lineOf l)
  let sb := Pga.MV.sandwich M (lineOf b)
  return {
    name := s!"sandwich/{i}"
    inputs := [("m", m), ("plane", p), ("point", x), ("line", l), ("bivector", b)]
    outputs := [("plane", planeList sp), ("point", pointList sx), ("line", lineList sl),
      ("bivector", lineList sb)]
    checks := [("planes stay planes", onlyIn planeIdx sp), ("points stay points", onlyIn pointIdx sx),
      ("lines stay lines", onlyIn lineIdx sl), ("bivectors stay bivectors", onlyIn lineIdx sb)] }

/-- Reflections `R X̂ R⁻¹ = R X̂ R / ‖N‖²`, including the join sign flip. -/
def pgaReflect : Gen (List Case) := (List.range 24).mapM fun i => do
  let r ← dyadics 4
  let n2 := r[1]! * r[1]! + r[2]! * r[2]! + r[3]! * r[3]!
  let r := if n2 == 0 then [r[0]!, 1, r[2]!, r[3]!] else r
  let n2 := r[1]! * r[1]! + r[2]! * r[2]! + r[3]! * r[3]!
  let R := planeOf r
  let reflect (x : Pga.MV Rat) := Pga.MV.smul (1 / n2) (Pga.MV.reflect R x)
  let p ← dyadics 4
  let x ← randomPoint
  let y ← randomPoint
  let l ← randomLine
  let (X, Y) := (pointOf x, pointOf y)
  let joinOfReflections := Pga.MV.join (reflect X) (reflect Y)
  let reflectionOfJoin := reflect (Pga.MV.join X Y)
  return {
    name := s!"reflect/{i}"
    inputs := [("mirror", r), ("plane", p), ("point_x", x), ("point_y", y), ("line", l)]
    outputs := [("plane", planeList (reflect (planeOf p))), ("point_x", pointList (reflect X)),
      ("line", lineList (reflect (lineOf l))), ("reflected_join", lineList reflectionOfJoin),
      ("join_of_reflections", lineList joinOfReflections)]
    checks := [("reflected points keep −w", (pointList (reflect X))[3]! == -x[3]!),
      ("joins are negated", lineList reflectionOfJoin == (lineList joinOfReflections).map (-·))] }

/-- Unit quaternions: rotation matrices, Hamilton products and the action on vectors. -/
def so3 : Gen (List Case) := (List.range 24).mapM fun i => do
  let (a, n) ← integerQuaternion
  let (b, k) ← integerQuaternion
  let v ← dyadics 3
  let ab := (quaternionOf a).product (quaternionOf b)
  let product := (ab.w :: v3List ab.u).map (· / (n * k))
  let r := rotationMatrix a
  return {
    name := s!"so3/{i}"
    inputs := [("a", a), ("b", b), ("vector", v)]
    outputs := [("a_unit", a.map (· / n)), ("a_matrix", m3List r), ("a_times_b", product),
      ("a_times_b_matrix", m3List (rotationMatrix product)), ("a_times_vector", v3List (r.app (v3Of v)))]
    checks := [("input norms", (quaternionOf a).normSq == n * n && (quaternionOf b).normSq == k * k),
      ("product is unit", (quaternionOf product).normSq == 1), ("R(a) ∈ SO(3)", isOrthogonal r),
      ("R(ab) = R(a) R(b)", m3List (rotationMatrix product) == m3List (r.mul (rotationMatrix b)))] }

/-- `Sim(3)` composition, action and inverse (`Lie.Sim3`). -/
def sim3 : Gen (List Case) := (List.range 24).mapM fun i => do
  let (qa, _) ← integerQuaternion
  let (qb, _) ← integerQuaternion
  let ta ← dyadics 3
  let tb ← dyadics 3
  let sa ← choose ([1/4, 1/2, 3/4, 1, 3/2, 2, 3] : List Rat)
  let sb ← choose ([1/4, 1/2, 3/4, 1, 3/2, 2, 3] : List Rat)
  let p ← dyadics 3
  let g : Lie.Sim3 Rat := ⟨rotationMatrix qa, v3Of ta, sa⟩
  let h : Lie.Sim3 Rat := ⟨rotationMatrix qb, v3Of tb, sb⟩
  let gh := g.mul h
  let gi := g.inv (1 / sa)
  return {
    name := s!"sim3/{i}"
    inputs := [("a_quaternion", qa), ("a_translation", ta), ("a_scale", [sa]),
      ("b_quaternion", qb), ("b_translation", tb), ("b_scale", [sb]), ("point", p)]
    outputs := [("ab_rotation", m3List gh.R), ("ab_translation", v3List gh.t), ("ab_scale", [gh.s]),
      ("a_point", v3List (g.act (v3Of p))), ("a_inverse_rotation", m3List gi.R),
      ("a_inverse_translation", v3List gi.t), ("a_inverse_scale", [gi.s])]
    checks := [("a⁻¹ a = 1", let e := gi.mul g; m3List e.R == m3List Lie.M3.one &&
        v3List e.t == [0, 0, 0] && e.s == 1)] }

/-- Adjoint matrices from the conjugation `Lie.conj` on basis tangents. Columns are
`Ad eₖ` in the tangent order `[v; ω; σ]`. -/
def adjointColumn (R : Lie.M3 Rat) (t : Lie.V3 Rat) (s : Rat) (e : List Rat) :
    List Rat × Bool :=
  let v := v3Of (e.take 3)
  let ω := v3Of ((e.drop 3).take 3)
  let σ := e.getD 6 0
  let X : Lie.Gen Rat := ⟨Lie.M3.add (Lie.M3.skew ω) (Lie.M3.smul σ Lie.M3.one), v⟩
  let Y := Lie.conj R t s (1 / s) X
  let a := Y.A
  -- `A' = [ω']× + σ' I`: equal diagonal, antisymmetric off-diagonal.
  let shaped := a.a₁₁ == a.a₂₂ && a.a₂₂ == a.a₃₃ && a.a₁₂ == -a.a₂₁ && a.a₁₃ == -a.a₃₁ &&
    a.a₂₃ == -a.a₃₂
  (v3List Y.b ++ [a.a₃₂, a.a₁₃, a.a₂₁] ++ (if e.length == 7 then [a.a₁₁] else []), shaped)

def transposeRows (cols : List (List Rat)) : List Rat :=
  (List.range cols.length).flatMap fun i => cols.map fun c => c[i]!

def basisVector (n k : Nat) : List Rat := (List.range n).map fun i => if i == k then 1 else 0

def adjoint : Gen (List Case) := (List.range 16).mapM fun i => do
  let (q, _) ← integerQuaternion
  let t ← dyadics 3
  let s ← choose ([1/2, 3/4, 3/2, 2] : List Rat)
  let R := rotationMatrix q
  let se3 := (List.range 6).map fun k => adjointColumn R (v3Of t) 1 (basisVector 6 k)
  let sim3 := (List.range 7).map fun k => adjointColumn R (v3Of t) s (basisVector 7 k)
  return {
    name := s!"adjoint/{i}"
    inputs := [("quaternion", q), ("translation", t), ("scale", [s])]
    outputs := [("se3", transposeRows (se3.map (·.1))), ("sim3", transposeRows (sim3.map (·.1)))]
    checks := [("se3 generators keep shape", se3.all (·.2)),
      ("sim3 generators keep shape", sim3.all (·.2)),
      ("se3 has no σ", se3.all fun c => (c.1.drop 3).length == 3)] }

/-- The cumulative basis `B̃₁..₃(u)` and its first two `u`-derivatives (`Basis.jet`). -/
def splineBasis : List Case :=
  let us : List Rat := [0, 1/16, 1/8, 1/4, 3/8, 1/2, 5/8, 3/4, 7/8, 15/16, 1, 1/3, 2/3]
  us.zipIdx.map fun (u, i) =>
    let jets := [1, 2, 3].map fun (j : Fin 4) => Basis.jet (Basis.cumulative j) u
    { name := s!"basis/{i}"
      inputs := [("u", [u])]
      outputs := [("value", jets.map (·.1)), ("du", jets.map (·.2.1)), ("du2", jets.map (·.2.2))] }

/-- Exact rational square root, if `r` is a square. -/
def ratSqrt? (r : Rat) : Option Rat :=
  if r < 0 then none else
  let p := r.num.natAbs
  let q := r.den
  let (sp, sq) := (Nat.sqrt p, Nat.sqrt q)
  if sp * sp == p && sq * sq == q then some ((sp : Rat) / (sq : Rat)) else none

/-- Integer vectors with integer norm, each with a perpendicular partner of integer norm. -/
def orthogonalPairs : List (List Rat × List Rat) :=
  [([2, 3, 6], [3, -6, 2]), ([2, 3, 6], [6, 2, -3]), ([1, 4, 8], [4, 7, -4]),
   ([2, 6, 9], [6, 7, -6]), ([4, 4, 7], [1, -8, 4]), ([3, 4, 12], [4, -3, 0])]

/-- `Rot6D` Gram–Schmidt and `⟨G, dR⟩` along all six input basis directions.
The fixture evaluates the forward derivative independently of the reverse pass.
The squared ratio `‖a₂‖²/‖u₂‖²` is rational even when `‖a₂‖` is irrational. -/
private def rot6dCase (i : Nat) (a p : List Rat) (α β : Rat) : Case :=
  let a₁ := v3Of a
  let a₂ := (a₁.smul α).add ((v3Of p).smul β)
  let n₁ := 1 / (ratSqrt? (Rot.dot a₁ a₁)).get!
  let u₂ := Rot.residual (a₁.smul n₁) a₂
  let n₂ := 1 / (ratSqrt? (Rot.dot u₂ u₂)).get!
  let f := Rot.gramSchmidt a₁ a₂ n₁ n₂
  -- Seed G separately to keep the original 24 input pairs unchanged.
  let columns := ((dyadics 9).run i).1
  let g : Rot.Frame Rat := ⟨v3Of columns, v3Of (columns.drop 3), v3Of (columns.drop 6)⟩
  let gradient := (List.range 6).map fun k =>
    let e := basisVector 6 k
    let df := Rot.gramSchmidtDerivative a₁ a₂ n₁ n₂ (v3Of e) (v3Of (e.drop 3))
    Rot.M3.inner g.matrix df.matrix
  let (ga₁, ga₂) := Rot.gramSchmidtGradient a₁ a₂ n₁ n₂ g
  { name := s!"rot6d/{i}"
    inputs := [("a1", a), ("a2", v3List a₂), ("grad", m3List g.matrix)]
    outputs := [("matrix", m3List f.matrix), ("gradient", gradient),
      ("condition_sq", [n₂ * n₂ * Rot.dot a₂ a₂])]
    checks := [("hypothesis h₁", n₁ * n₁ * Rot.dot a₁ a₁ == 1),
      ("hypothesis h₂", n₂ * n₂ * Rot.dot u₂ u₂ == 1), ("det = 1", f.det == 1),
      ("positive inverse norms", n₁ > 0 && n₂ > 0),
      ("forward and reverse derivatives", gradient == v3List ga₁ ++ v3List ga₂)] }

def rot6d : Gen (List Case) := (List.range 24).mapM fun i => do
  let (a, p) ← choose orthogonalPairs
  let flip ← signed 1
  let a := a.map (flip * ·)
  let α ← dyadic
  let β ← nonzeroDyadic
  return rot6dCase i a p α β

/-- Both signs of a nearly cancelled orthogonal component. Choosing the same plane for
both columns keeps their components exact even in binary32. -/
def rot6dNear : List Case :=
  let offsets : List Rat := [1/2^8, -1/2^8, 1/2^12, -1/2^12, 1/2^16, -1/2^16]
  offsets.zipIdx.map fun (β, i) => rot6dCase (24 + i) [3, 4, 0] [-4, 3, 0] 1 β

/-- `Rot9D`: `M = R V Σ̃ Vᵀ` with exact rotations, the projection `R` and the gradient
`Rot.gradient` for a dyadic upstream gradient `G`. -/
def rot9d : Gen (List Case) := (List.range 16).mapM fun i => do
  let (qr, _) ← integerQuaternion
  let (qv, _) ← integerQuaternion
  let σ ← choose ([[4, 2, 1], [3, 2, 1/2], [5/2, 3/2, 1], [2, 1, 1/4]] : List (List Rat))
  let d ← choose ([1, -1] : List Rat)
  let sigmas := [σ[0]!, σ[1]!, d * σ[2]!]
  let g ← dyadics 9
  let R := rotationMatrix qr
  let V := rotationMatrix qv
  let diagonal := Rot.M3.diag sigmas[0]! sigmas[1]! sigmas[2]!
  let M := R.mul (V.mul (diagonal.mul V.transpose))
  let w (i j : Nat) := 1 / (sigmas[i]! + sigmas[j]!)
  let grad := Rot.gradient R V (m3Of g) (w 0 1) (w 0 2) (w 1 2)
  return {
    name := s!"rot9d/{i}"
    inputs := [("matrix", m3List M), ("grad", g), ("signed_singular_values", sigmas)]
    outputs := [("rotation", m3List R), ("gradient", m3List grad)]
    checks := [("R ∈ SO(3)", isOrthogonal R), ("V ∈ SO(3)", isOrthogonal V)] }

/-- Two sides of the negative-determinant cut. The smallest singular direction swaps
between the last two axes, so the nearest rotation changes by π. With G supported on
that plane only its Sylvester weight varies. Multiply the VJP by the effective divisor
to compare both precisions with the same exact numerator, even inside the clamp. -/
def rot9dCut : List Case :=
  let gaps : List Rat := [1/2^10, 1/2^11, 1/2^12, 1/2^25, 1/2^26, 1/2^27, 1/2^30]
  let spectra := [2, 1/2].flatMap fun (s₁ : Rat) => gaps.flatMap fun gap =>
    [true, false].map fun swap => (s₁, gap, swap)
  spectra.zipIdx.map fun ((s₁, gap, swap), i) =>
    let s₂ : Rat := 1/2^8
    let s₃ := gap - s₂
    let R := if swap then Rot.M3.diag 1 (-1) (-1) else Lie.M3.one
    let V := if swap then rotationMatrix [0, 0, 1, 1] else Lie.M3.one
    let M := R.mul (V.mul ((Rot.M3.diag s₁ s₂ s₃).mul V.transpose))
    let G := R.mul (Rot.M3.skewOf 0 0 1)
    let gradient := Rot.gradient R V G (1 / (s₁ + s₂)) (1 / (s₁ + s₃)) (1 / gap)
    let numerator := gradient.smul gap
    -- sqrt(2⁻²³) to 80 binary places by integer square root. sqrt(2⁻⁵²) is exact.
    let floor32 := (Nat.sqrt (2^137) : Rat) / 2^80 * max s₁ 1
    let floor64 := max s₁ 1 / 2^26
    { name := s!"rot9d_cut/{i}"
      inputs := [("matrix", m3List M), ("grad", m3List G),
        ("divisor_f32", [max gap floor32]), ("divisor_f64", [max gap floor64])]
      outputs := [("rotation", m3List R), ("scaled_gradient", m3List numerator)]
      checks := [("ordered singular values", s₁ > s₂ && s₂ > -s₃ && s₃ < 0),
        ("R ∈ SO(3)", isOrthogonal R), ("V ∈ SO(3)", isOrthogonal V),
        ("single skew component", m3List numerator == m3List (G.smul 2))] }

/-! ## Truncated polynomials and rigorous remainder bounds

The endpoints enclose every longer partial sum by `Series.EvenTail` or `Series.exp_tail`.
These series converge on the checked domains, so the same bound holds in the limit.
The reference is evaluated independently of the coefficients used for Horner evaluation. -/

private structure Enclosure where
  lower : Rat
  upper : Rat
  valid : Bool

/-- With even N the first omitted term is nonnegative. The proof covers the entire tail. -/
private def evenEnclosure (t : Nat → Rat) (x : Rat) (N : Nat := 10) (radiusSq : Rat := 40)
    (_tail : Series.EvenTail t radiusSq := by apply Series.factorial_tail_full; intro n; omega) :
    Enclosure :=
  let lower := Series.evenPartialSum t N x
  ⟨lower, lower + t N * x ^ (2 * N), 0 ≤ x && x ^ 2 ≤ radiusSq && 4 ≤ N && N % 2 == 0⟩

/-- At z = θ/2, γ(θ) = ((sin z − z cos z)/z³) / (4 sinc z), including the limit at zero.
The alternating series in both factors enclose the quotient even though γ has a positive tail. -/
private def gammaEnclosure (θ : Rat) (N : Nat := 10) : Enclosure :=
  let a := evenEnclosure Series.sinMinusCosTerm (θ.abs / 2) N
  let b := evenEnclosure Series.sincTerm (θ.abs / 2) N
  ⟨a.lower / (4 * b.upper), a.upper / (4 * b.lower),
    a.valid && b.valid && 0 ≤ a.lower && 0 < b.lower⟩

/-- For either sign of x, the remaining exponential terms sum to at most twice the first
omitted magnitude by `Series.exp_tail`. -/
private def expEnclosure (x : Rat) : Enclosure :=
  let N := 10
  let sum := Series.partialSum Series.expM1OverXTerm N x
  let radius := 2 * (Series.expM1OverXTerm N * x.abs ^ N)
  ⟨sum - radius, sum + radius, x.abs ≤ 1⟩

/-- The polynomial and a candidate error budget independent of its evaluated value.
Check the budget against both endpoints before reporting the tighter error. -/
private structure Polynomial where
  value : Rat
  budget : Rat

private def Polynomial.error (p : Polynomial) (ref : Enclosure) : Rat :=
  max (p.value - ref.lower) (ref.upper - p.value)

private def sincPolynomial (x : Rat) : Polynomial :=
  ⟨Series.horner Series.sincCoeffs (x * x), (Series.sincTerm 3).abs * x ^ 6⟩

/-- Squaring the half-angle sinc multiplies its error by (p + sinc)/2 ≤ 1. -/
private def coscPolynomial (x : Rat) : Polynomial :=
  let p := sincPolynomial (x / 2)
  ⟨p.value * p.value / 2, p.budget⟩

/-- Allow the first positive correction and twice the next one
(`Series.jl_inv_gamma_next_terms`). The enclosure checks this estimate at each sample. -/
private def gammaPolynomial (x : Rat) : Polynomial :=
  ⟨Series.horner Series.jlInvGammaCoeffs (x * x),
    x ^ 8 / 47900160 + 2 * 691 * x ^ 10 / 1307674368000⟩

private def atanPolynomial (y x : Rat) : Polynomial :=
  let r := y / x
  ⟨Series.horner Series.atanOverRCoeffs (r * r) / x, (Series.atanOverRTerm 3).abs * r ^ 6 / x⟩

private def seriesCase (name : String) (inputs : List (String × List Rat)) (p : Polynomial)
    (ref : Enclosure) : Case :=
  let bound := p.error ref
  { name, inputs, outputs := [("value", [p.value]), ("reference", [ref.lower]), ("bound", [bound])],
    checks := [("tail hypotheses", ref.valid && ref.lower ≤ ref.upper),
      ("polynomial error fits the omitted terms", bound ≤ p.budget),
      ("reference width is far below f64", ref.upper - ref.lower < 1 / 10 ^ 40)] }

/-- At zero the truncation is exact. Even a drift smaller than one ulp must fail. -/
example : !(seriesCase "sinc/0" [("x", [0])] { sincPolynomial 0 with value := 1 + 1/10^18 }
    (evenEnclosure Series.sincTerm 0)).checks.all (·.2) := by decide +kernel

def series : List Case :=
  let low : List Rat := [0, 1/2^20, 3/2^18, 1/2^16, 5/2^17, 1/2^14]
  let high : List Rat := [0, 1/2^12, 1/2^8, 3/2^7, 1/2^5, 1/2^4]
  -- The largest f32 below the f64 low switch is exact in both replays.
  let boundary : Rat := 13743895 / 2^37
  (low.zipIdx.map fun (θ, i) =>
    seriesCase s!"sinc/{i}" [("x", [θ])] (sincPolynomial θ)
      (evenEnclosure Series.sincTerm θ)) ++
  (low.zipIdx.map fun (θ, i) =>
    seriesCase s!"one_minus_cos_over_sq/{i}" [("x", [θ])] (coscPolynomial θ)
      (evenEnclosure Series.oneMinusCosTerm θ)) ++
  (high.zipIdx.map fun (θ, i) =>
    seriesCase s!"theta_minus_sin_over_cube/{i}" [("x", [θ])]
      ⟨Series.horner Series.thetaMinusSinCoeffs (θ * θ), Series.thetaMinusSinTerm 4 * θ ^ 8⟩
      (evenEnclosure Series.thetaMinusSinTerm θ)) ++
  (high.zipIdx.map fun (θ, i) =>
    seriesCase s!"jl_inv_gamma/{i}" [("x", [θ])] (gammaPolynomial θ) (gammaEnclosure θ)) ++
  ((low.drop 1).zipIdx.map fun (y, i) =>
    let x : Rat := 3/4
    let r := y / x
    let a := evenEnclosure Series.atanOverRTerm r 10 1 Series.atan_tail
    seriesCase s!"atan2_over_y/{i}" [("y", [y]), ("x", [x])] (atanPolynomial y x)
      ⟨a.lower / x, a.upper / x, a.valid && 0 < x⟩) ++
  ((low ++ [boundary] ++ (low.drop 1).map (-·)).zipIdx.map fun (x, i) =>
    seriesCase s!"exp_m1_over_x/{i}" [("x", [x])]
      ⟨Series.horner Series.expM1OverXCoeffs x, 2 * Series.expM1OverXTerm 4 * x ^ 4⟩
      (expEnclosure x))

/-! ## True values of the coefficient functions in both `series.rs` branches

`bound` encloses the tail after the high-order reference sum. For each precision, `truncation`
is a bound for the polynomial error and zero in closed form.
The rounding multiplier `condition` is one in the polynomial branch and
`Σ |terms| / |Σ terms|` for the closed-form numerator. -/

def absQ (r : Rat) : Rat := if r < 0 then -r else r

/-- Terms of an even series past which a partial sum is exact to far below `f64`. -/
def fullTerms : Nat := 40

/-- `Σ_{k<N} f k xᵏ` for a coefficient function. -/
def psEval (f : Series.PS) (x : Rat) (N : Nat := 2 * fullTerms + 1) : Rat :=
  Series.partialSum f N x

def sinQ (x : Rat) : Rat := psEval Series.sin x
def cosQ (x : Rat) : Rat := psEval Series.cos x
def expQ (x : Rat) : Rat := psEval Series.exp x

/-- Each precision pays either for truncation or for cancellation in the closed form. -/
private def fullCase (name : String) (inputs : List (String × List Rat)) (ref : Enclosure)
    (series64 series32 : Bool) (truncation condition : Rat) (checks : List (String × Bool))
    (negate : Bool := false) : Case :=
  let bound := ref.upper - ref.lower
  let budget (small : Bool) := if small then (truncation, 1) else (0, condition)
  let (trunc64, κ64) := budget series64
  let (trunc32, κ32) := budget series32
  let value := if negate then -ref.lower else ref.lower
  { name, inputs,
    outputs := [("value", [value]), ("bound", [bound]), ("truncation", [trunc64]),
      ("condition", [κ64]), ("truncation_f32", [trunc32]), ("condition_f32", [κ32])],
    checks := checks ++ [("tail hypotheses", ref.valid), ("nested switches", !series64 || series32),
      ("condition numbers", 1 ≤ κ32 && κ32 ≤ κ64),
      ("bound is far below f64", 0 ≤ bound && bound < 1 / 10 ^ 40)] }

/-- High-order reference and the distinct series or closed-form budgets of the two replays. -/
def evenCase (name : String) (t : Nat → Rat) (x : Rat) (switch64 switch32 : Rat)
    (rustTerms : Nat) (closedTerms : List Rat)
    (tail : Series.EvenTail t 9 := by apply Series.factorial_tail; intro n; omega)
    (negate : Bool := false) : Case :=
  let ref := evenEnclosure t x fullTerms 9 tail
  let polynomial := Series.evenPartialSum t rustTerms x
  let omitted := t rustTerms * x ^ (2 * rustTerms)
  let numerator := closedTerms.foldl (· + ·) 0
  let condition := (closedTerms.map absQ).foldl (· + ·) 0 / absQ numerator
  fullCase name [("x", [x])] ref (x < switch64) (x < switch32) omitted condition
    [("polynomial length", 4 ≤ rustTerms && rustTerms % 2 == 0),
      ("first omitted term encloses the reference",
        polynomial ≤ ref.lower && ref.upper ≤ polynomial + omitted),
      ("nonzero closed numerator", x < switch64 || numerator != 0)] negate

/-- atan r on [0, 1/2]. Bound the omitted term in atan(r)/r by r^16
for r ≤ 2⁻²⁰ and r^160 elsewhere. -/
private def atanSmall (r : Rat) : Enclosure :=
  let n := if r ≤ 1/2^20 then 8 else 80
  let a := evenEnclosure Series.atanOverRTerm r n 1 Series.atan_tail
  ⟨r * a.lower, r * a.upper, a.valid && r ≤ 1/2⟩

/-- Machin's formula, retaining the interval for division near the negative x-axis. -/
private def piBounds : Enclosure :=
  let a := atanSmall (1/5)
  let b := atanSmall (1/239)
  ⟨16 * a.lower - 4 * b.upper, 16 * a.upper - 4 * b.lower, a.valid && b.valid⟩

/-- π/k − α for positive k. Subtraction reverses the endpoints of α. -/
private def complement (k : Rat) (α : Enclosure) : Enclosure :=
  ⟨piBounds.lower / k - α.upper, piBounds.upper / k - α.lower, piBounds.valid && α.valid && k > 0⟩

/-- Reduce to the first octant, then use atan r = π/4 − atan ((1−r)/(1+r))
when r > 1/2. At y = 0 only the positive x-axis has a finite limit. -/
private def atan2Enclosure (y x : Rat) : Enclosure :=
  if y == 0 then ⟨1/x, 1/x, x > 0⟩ else
  let r := min x.abs y / max x.abs y
  let α := if r ≤ 1/2 then atanSmall r else complement 4 (atanSmall ((1 - r) / (1 + r)))
  let β := if x.abs < y then complement 2 α else α
  let θ := if x < 0 then complement 1 β else β
  ⟨θ.lower / y, θ.upper / y, θ.valid && 0 < y⟩

/-- Exact binary thresholds, flanked by the closest f32 numbers on either side.
The f64 equality cases are rounded to f32 well inside its polynomial branch. -/
private def low64 : Rat := 7378697629483821 / 2^66
private def low32 : Rat := 10737418 / 2^30
private def high64 : Rat := 3602879701896397 / 2^55

private def lowBoundary : List Rat :=
  [13743895 / 2^37, low64, 13743896 / 2^37, low32 - 1/2^30, low32, low32 + 1/2^30]

private def highBoundary : List Rat :=
  [13421772 / 2^27, high64, 13421773 / 2^27, 1/2 - 1/2^25, 1/2, 1/2 + 1/2^24]

/-- The f32 polynomial range includes the f64 range. Evaluate the polynomial
only inside it, in particular never evaluating y/x for x = 0. -/
private def rotationCase (name : String) (inputs : List (String × List Rat)) (ref : Enclosure)
    (series64 series32 : Bool) (polynomial : Unit → Polynomial) (condition : Rat := 1) : Case :=
  let (truncation, checks) := if series32 then
      let p := polynomial ()
      (p.error ref, [("polynomial error fits the omitted terms", decide (p.error ref ≤ p.budget))])
    else (0, [])
  fullCase name inputs ref series64 series32 truncation condition checks

/-- Include the last f32 below π and 2π. The latter approaches a pole of γ. -/
private def rotationCoefficients : List Case :=
  let large : List Rat := [-1/4, 1, 6588397/2^21, 6588397/2^20]
  let sinc := (lowBoundary ++ large).zipIdx.map fun (x, i) =>
    rotationCase s!"sinc/{i}" [("x", [x])] (evenEnclosure Series.sincTerm x.abs fullTerms)
      (x.abs < low64) (x.abs < low32) (fun _ => sincPolynomial x)
  let doubled : List Rat := lowBoundary.map (2 * ·)
  let cosc := (doubled ++ large).zipIdx.map fun (x, i) =>
    rotationCase s!"one_minus_cos_over_sq/{i}" [("x", [x])]
      (evenEnclosure Series.oneMinusCosTerm x.abs fullTerms)
      (x.abs / 2 < low64) (x.abs / 2 < low32) (fun _ => coscPolynomial x)
  let gamma := (highBoundary ++ large).zipIdx.map fun (x, i) =>
    let ref := gammaEnclosure x fullTerms
    -- q = 1 − z cot z, hence κ = (1 + |z cot z|) / |q|.
    let q := x * x * ref.lower
    rotationCase s!"jl_inv_gamma/{i}" [("x", [x])] ref
      (x.abs < high64) (x.abs < 1/2) (fun _ => gammaPolynomial x) ((1 + (1 - q).abs) / q.abs)
  let boundary := lowBoundary.map fun r => (2 * r, (2 : Rat))
  let points : List (Rat × Rat) :=
    [(0, 2), (1, 2), (3/4, 1), (1, 1), (2, 1), (1, 0), (2, -1), (1, -1),
     (1/4, -1), (1/2^126, -1), (1/2^126, 1)]
  let atan := (boundary ++ points).zipIdx.map fun ((y, x), i) =>
    rotationCase s!"atan2_over_y/{i}" [("y", [y]), ("x", [x])] (atan2Enclosure y x)
      (y < low64 * x) (y < low32 * x) (fun _ => atanPolynomial y x)
  sinc ++ cosc ++ gamma ++ atan

def seriesFull : List Case :=
  let small : List Rat := [0, 1/2^20, 1/2^12, 1/2^8, 3/2^7, 1/16, 3/32]
  let large : List Rat := [1/8, 1/4, 1/2, 3/4, 1, 3/2, 2, 5/2, 3]
  -- Adjacent f32 values around 0.1 and the neighbors of 0.5, exact in both precisions.
  let boundary : List Rat := [13421772/2^27, 13421773/2^27, 1/2 - 1/2^25, 1/2 + 1/2^24]
  let all := small ++ large ++ boundary
  let thetaMinusSin := all.zipIdx.map fun (θ, i) =>
    evenCase s!"theta_minus_sin_over_cube/{i}" Series.thetaMinusSinTerm θ (1/10) (1/2) 4
      [θ, -sinQ θ]
  let sinMinusCos := all.zipIdx.map fun (u, i) =>
    evenCase s!"sin_minus_cos_over_cube/{i}" Series.sinMinusCosTerm u (1/10) (1/2) 4
      [sinQ u, -u * cosQ u]
  -- `se3_q` sums eight terms of `c₃` and `c₄` while `θ² < 1` for both precisions.
  let qs : List Rat := [0, 1/2^12, 1/16, 1/4, 1/2, 3/4, 15/16, 1, 9/8, 3/2, 2, 5/2, 3,
    1 - 1/2^24, 1 + 1/2^23]
  let c3 := qs.zipIdx.map fun (θ, i) =>
    evenCase s!"se3_c3/{i}" Series.se3C3Term θ 1 1 8 [θ * θ, 2 * cosQ θ, -2]
  let c4 := qs.zipIdx.map fun (θ, i) =>
    evenCase s!"se3_c4/{i}" Series.se3C4Term θ 1 1 8 [2 * θ, -3 * sinQ θ, θ * cosQ θ]
  -- The three radial derivatives switch at 2. Both neighbors are exact in f32.
  let radial : List Rat := [0, 1/2^20, 1/4, 1, 3/2, 2 - 1/2^23, 2, 2 + 1/2^22, 5/2, 3]
  let derivatives := radial.zipIdx.flatMap fun (θ, i) =>
    let s := sinQ θ
    let c := cosQ θ
    [evenCase s!"se3_d1/{i}" (Series.se3RadialTerm 1) θ 2 2 12 [θ * s, 2 * c, -2] (negate := true),
     evenCase s!"se3_d2/{i}" (Series.se3RadialTerm 2) θ 2 2 12 [3 * s, -θ * c, -2 * θ] (negate := true),
     evenCase s!"se3_d3/{i}" (Series.se3RadialTerm 3) θ 2 2 12 [4, -4 * c, -θ * s, -θ * θ] (negate := true)]
  thetaMinusSin ++ sinMinusCos ++ c3 ++ c4 ++ derivatives ++ rotationCoefficients

/-- `W(σ, θ)`: `A`, `B`, `C` from `Exp.wCoeffs`, with per-coefficient truncation and condition
for the branch `series::sim3_w` takes (`|z|² < 1`: a 20-term sum of the same series;
otherwise the closed forms in `θ`, `sinc θ`, `(1 − cos θ)/θ²` and `e^σ`). -/
def sim3W : List Case :=
  let points : List (Rat × Rat) :=
    [(0, 0), (1/4, 0), (0, 1/4), (1/8, 1/2), (-1/2, 1/2), (3/4, 1/2), (-3/4, 1/4),
     (1/2^20, 1/2^20), (-1/2^10, 3/4), (1, 0), (0, 1), (1, 1/2), (-1, 1), (2, 1), (1/2, 2),
     (-2, 3), (3, 1/2), (-3, 2), (1/4, 3)]
  let N := 120
  points.zipIdx.map fun ((σ, θ), i) =>
    let θ2 := θ * θ
    let (a, b, c) := Exp.wCoeffs σ θ2 N
    let term (n : Nat) : Rat × Rat × Rat :=
      let k := Exp.kpow θ2 σ n
      let w := 1 / (Series.factorial (n + 1) : Rat)
      (absQ (w * k.p), absQ (w * k.q), absQ (w * k.r))
    -- A majorant of the coefficient magnitudes: with `M = max(|σ|, θ, 1)`, the recurrence of
    -- `KPoly.mul` by `(σ, 1, 0)` gives `|pₙ| ≤ Mⁿ`, `|qₙ₊₁| ≤ |pₙ| + M|qₙ| + M²|rₙ|` and
    -- `|rₙ₊₁| ≤ |qₙ| + M|rₙ|`; its terms over `(n + 1)!` shrink by at least half from `N` on,
    -- so twice the term at `N` bounds the tail of all three sums.
    let M := [absQ σ, θ, 1].foldl max 0
    let majorant : Nat → Rat × Rat × Rat := fun n =>
      (List.range n).foldl (fun (m : Rat × Rat × Rat) k =>
        (M ^ (k + 1), M ^ k + M * m.2.1 + M * M * m.2.2, m.2.1 + M * m.2.2)) (1, 0, 0)
    let size (n : Nat) := let (x, y, z) := majorant n; (x + y + z) / (Series.factorial (n + 1) : Rat)
    let tailBound := 2 * size N
    let tail : Rat × Rat × Rat := (tailBound, tailBound, tailBound)
    let decreasing := (List.range 4).all fun j => 2 * size (N + j + 1) ≤ size (N + j)
    let inside := σ * σ + θ2 < 1
    -- Rust: `A = exp_m1_over_x(σ)`, a closed form with `κ ≈ 1` (or its 4-term series).
    let (b20, c20) := let (_, b20, c20) := Exp.wCoeffs σ θ2 21; (b20, c20)
    let sumAbs (f : Rat × Rat × Rat → Rat) (n : Nat) := (List.range n).foldl (fun s k => s + f (term k)) 0
    let s := expQ σ
    let sinc := if θ == 0 then 1 else sinQ θ / θ
    let cosc := if θ == 0 then 1/2 else (1 - cosQ θ) / θ2
    let z2 := σ * σ + θ2
    let ratio (num v : Rat) := if v == 0 then 1 else num / absQ v
    let (κb, κc, tb, tc) := if inside
      then (ratio (sumAbs (·.2.1) 21) b, ratio (sumAbs (·.2.2) 21) c, absQ (b - b20), absQ (c - c20))
      else (ratio ((absQ σ * (s * absQ sinc + absQ a) + s * θ2 * absQ cosc) / z2) b,
            ratio ((s * absQ σ * absQ cosc + absQ a + s * absQ sinc) / z2) c, 0, 0)
    { name := s!"sim3_w/{i}", inputs := [("sigma", [σ]), ("theta", [θ])],
      outputs := [("abc", [a, b, c]), ("bound", [tail.1, tail.2.1, tail.2.2]),
        ("truncation", [0, tb, tc]), ("condition", [1, κb, κc])],
      checks := [("tail decreases", decreasing),
        ("bound is far below f64", tail.1 + tail.2.1 + tail.2.2 < 1 / 10 ^ 40)] }

/-- The motor exponential of a twist `ξ = [v; ω]`, `B = −½ (v·e0i + ω·e_jk)`, as the series
`Exp.expSeries` of the proven geometric product. Rotation angles `‖ω‖ < π`, so the
principal `log` returns the twist. `bound` is `2‖B‖₁ᴺ/N!`: the geometric product is
submultiplicative in the `ℓ¹` norm of blade coefficients. -/
def motorExp : Gen (List Case) := (List.range 24).mapM fun i => do
  let v ← dyadics 3
  let ω ← dyadics 3
  -- Scale `ω` to `‖ω‖∞ ≤ 3/4` (angle ≤ 1.3 < π); a few cases are pure translations or tiny.
  let scale : Rat := if i % 6 == 0 then 0 else if i % 6 == 1 then 1 / 2 ^ 20 else 1 / 4
  let ω := ω.map (· * scale)
  let xi := v ++ ω
  let B := Pga.MV.twistBivector (v3Of v) (v3Of ω) (1 / 2)
  let N := 80
  let m := Exp.expSeries B N
  let l1 := (mvList B).foldl (fun s x => s + absQ x) 0
  let bound := 2 * l1 ^ N / (Series.factorial N : Rat)
  let unit := m * Pga.MV.reverse m
  return {
    name := s!"motor_exp/{i}"
    inputs := [("twist", xi)]
    outputs := [("motor", motorList m), ("bound", [bound])]
    checks := [("motor is even", onlyIn evenIdx m), ("tail ratio ≤ ½", 2 * l1 ≤ (N + 1 : Nat)),
      ("bound is far below f64", bound < 1 / 10 ^ 40),
      ("exp is a rigid motion", absQ (unit.s - 1) < 1 / 10 ^ 40 && absQ unit.e0123 < 1 / 10 ^ 40)] }

/-! ## Rotations near and at the half turn

`nearPiRotations` extends `motor_exp` to rotation angles just below `π` (down to `π − 1.5e-7`),
where `log`'s `atan2` and the `sinc` division are closest to their singular behaviour.
`halfTurn` covers the exact half turn `w = 0`, where `log`'s tie-break picks the axis sign: a
Pythagorean quaternion `(0, x, y, z)/n` with a dyadic translation `t`. Its logarithm has
`ω = π â` with `â = ±(x, y, z)/n` signed so its first nonzero component is positive
(`docs/decisions.md`), and, from `v = V(ω)⁻¹ t` with `γ(π) = 1/π²`,
`v = â (â · t) − (π/2) â × t`. `π` comes from Machin's formula summed far past `f64`; the
oracle checks that the proven exponential series maps the twist back to `±` the motor. -/

/-- The lower Machin bound for π rounded down to a multiple of
`2^{−160}` so that the series below stay cheap; the total error is below `10^{−48}`. -/
def piQ : Rat :=
  let scale : Nat := 2 ^ 160
  ((piBounds.lower * scale).floor : Rat) / scale

/-- Meridians a = sin θ e + cos θ z. A rational half-angle gives exact bearings
and an independent angle from the alternating atan series, reflected about π/2.
The task at the identity has `da = ω × a`. For look-at both angular signs
reverse, while translation contributes the bearing differential divided by range. -/
private def directionCase (i : Nat) (r : Rat) (obtuse : Bool) (e : Lie.V3 Rat) : Case :=
  let s := 2 * r / (1 + r * r)
  let c := (if obtuse then -1 else 1) * (1 - r * r) / (1 + r * r)
  let a := Direction.bearing e s c
  let chord := a.sub (Direction.north.smul (if obtuse then -1 else 1))
  let ref := evenEnclosure Series.atanOverRTerm r 80 1 Series.atan_tail
  let acute := if r == 1 then piQ / 2 else 2 * r * ref.lower
  let scale : Nat := 2^200
  let θ := (((if obtuse then piQ - acute else acute) * scale).floor : Rat) / scale
  -- At s = 0, k = c gives the identity limit or the chosen meridian slope.
  let k := if s == 0 then c else θ / s
  let distance : Rat := if obtuse then 2 else 1/2
  let xy (v : Lie.V3 Rat) := [v.x, v.y]
  let columns := ["x", "y", "z"].zipIdx.flatMap fun (label, j) =>
    let u := v3Of (basisVector 3 j)
    [("turn_" ++ label, xy (Direction.differential e s c k (u.cross a))),
     ("move_" ++ label, xy ((Direction.differential e s c k u).smul (1 / distance)))]
  { name := s!"direction/{i}"
    inputs := [("bearing", v3List a), ("range", [distance])]
    outputs := ("angle", xy (Direction.angular e θ)) :: columns
    checks := [("unit meridian", e.z == 0 && Rot.dot e e == 1),
      ("unit bearing", Rot.dot a a == 1 && s ≥ 0),
      ("atan tail", ref.valid && (r == 1 || 2 * r * (ref.upper - ref.lower) < 1/10^45)),
      ("angular scale or pole", k * s == θ || (a.z == -1 && e.y == 1 && θ == piQ)),
      ("chord gives the same log", s == 0 ||
        v3List ((Rot.residual Direction.north chord).smul k) == v3List (Direction.sphereLog e θ))] }

def directions : List Case :=
  let meridians : List (Lie.V3 Rat) := [⟨3/5, 4/5, 0⟩, ⟨-4/5, 3/5, 0⟩, ⟨0, 1, 0⟩]
  let sides := [false, true].flatMap fun obtuse =>
    let angles : List Rat := [1/2^54, 1/2^16, 1/8, 1/2]
    [(0, obtuse, ⟨0, 1, 0⟩)] ++ angles.flatMap fun r => meridians.map fun e => (r, obtuse, e)
  let quarter := meridians.map fun e => ((1 : Rat), false, e)
  (sides ++ quarter).zipIdx.map fun ((r, obtuse, e), i) => directionCase i r obtuse e

/-- The fewest terms `N ≥ 2` with `2Mᴺ/(N + shift)! < 10^{−45}` and `2M ≤ N + 1`: past `N` the
terms of `Σ Mⁿ/(n + shift)!` at least halve, so twice the term at `N` bounds the tail. -/
def termsFor (M : Rat) (shift : Nat) : Nat := Id.run do
  let mut n := 2
  while !(2 * M ≤ (n + 1 : Nat) && 2 * M ^ n / (Series.factorial (n + shift) : Rat) < 1 / 10 ^ 45) do
    n := n + 1
  return n

/-- Dyadic rotation vectors with angle just below `π`. -/
def nearPiRotations : List (List Rat) :=
  [[15/8, 5/2, 0], [0, 0, 201/64], [0, 6588397/2097152, 0], [-6588397/2097152, 0, 0],
   [5/2, 0, -15/8], [0, -201/64, 0]]

/-- Axial twists put the half-angle exactly on either switch. Oblique screws
also exercise the coupling between translation and rotation away from π. -/
private def motorRotations : List (List Rat) :=
  (lowBoundary ++ highBoundary).map (fun u => [0, -2 * u, 0]) ++
    [[1/32, -1/16, 1/8], [1, -1, 1], [3/2, -2, 1], [2, 1, -2]]

private def motorExpAt (label : String) (rotations : List (List Rat)) :
    Gen (List Case) := rotations.zipIdx.mapM fun (ω, i) => do
  let v ← dyadics 3
  let xi := v ++ ω
  let B := Pga.MV.twistBivector (v3Of v) (v3Of ω) (1 / 2)
  let l1 := (mvList B).foldl (fun s x => s + absQ x) 0
  let N := termsFor l1 0
  let m := Exp.expSeries B N
  let bound := 2 * l1 ^ N / (Series.factorial N : Rat)
  let unit := m * Pga.MV.reverse m
  return {
    name := s!"motor_exp/{label}_{i}"
    inputs := [("twist", xi)]
    outputs := [("motor", motorList m), ("bound", [bound])]
    checks := [("angle below π", ω.foldl (fun s x => s + x * x) 0 < piQ * piQ),
      ("motor is even", onlyIn evenIdx m), ("tail ratio ≤ ½", 2 * l1 ≤ (N + 1 : Nat)),
      ("bound is far below f64", bound < 1 / 10 ^ 40),
      ("exp is a rigid motion", absQ (unit.s - 1) < 1 / 10 ^ 40 && absQ unit.e0123 < 1 / 10 ^ 40)] }

/-- Pythagorean half turns `(0, x, y, z)` with norm `n`, in both axis orientations. -/
def halfTurnQuaternions : List (List Rat × Rat) :=
  [([0, 3, 4, 12], 13), ([0, -3, 4, 12], 13), ([0, 0, -2, 0], 2), ([0, 0, 0, -1], 1),
   ([0, 2, -3, 6], 7), ([0, -2, 3, -6], 7), ([0, 0, 3, -4], 5), ([0, 0, -3, 4], 5),
   ([0, 1, 4, 8], 9), ([0, -4, -4, 7], 9)]

def halfTurn : Gen (List Case) := halfTurnQuaternions.zipIdx.mapM fun ((q, n), i) => do
  let t ← dyadics 3
  let axis := (quaternionOf q).u.smul (1 / n)
  let a := Pga.canonicalAxis axis
  let R := (Pga.Quaternion.mk 0 a).rotationMatrix 1
  let (v, ω) := Pga.halfTurnLog a (v3Of t) piQ (1 / 2)
  let rigid := Pga.MV.translator (-t[0]! / 2) (-t[1]! / 2) (-t[2]! / 2) *
    Pga.MV.rotor (q[0]! / n) (q[1]! / n) (q[2]! / n) (q[3]! / n)
  let B := Pga.MV.twistBivector v ω (1 / 2)
  let l1 := (mvList B).foldl (fun s x => s + absQ x) 0
  let N := termsFor l1 0
  let m := Exp.expSeries B N
  let close (x y : List Rat) := (x.zip y).all fun (p, r) => absQ (p - r) < 1 / 10 ^ 40
  return {
    name := s!"half_turn/{i}"
    inputs := [("quaternion", q.map (· / n)), ("translation", t)]
    outputs := [("so3_log", v3List ω), ("motor", motorList rigid), ("twist", v3List v ++ v3List ω)]
    checks := [("unit half turn", q[0]! == 0 && So3Jacobian.sq axis == 1),
      ("canonical rotation", m3List R == m3List (rotationMatrix q)),
      ("axis sign", (v3List ω).find? (· != 0) |>.any (· > 0)),
      ("tail ratio ≤ ½", 2 * l1 ≤ (N + 1 : Nat)),
      ("2‖B‖₁ᴺ/N! is far below f64", 2 * l1 ^ N / (Series.factorial N : Rat) < 1 / 10 ^ 40),
      ("exp(twist) = ±motor", close (motorList m) (motorList rigid) ||
        close (motorList m) ((motorList rigid).map (-·)))] }

/-! ## Jacobians: `J_l(ζ) = Σ ad_ζⁿ/(n + 1)!` (`Jacobian.jlApply`)

Each case evaluates the `sim(3)` series on basis tangents and keeps the block of its group
(`so3`: rows and columns `ω`; `se3`: `[v; ω]`; `sim3`: all of `[v; ω; σ]`); `Jacobian`'s
module docs explain why the blocks are the smaller groups' Jacobians. `J_r(ζ) = J_l(−ζ)`.
Inverses are exact rational inverses (Gauss–Jordan) of the summed matrices, checked to give
`J J⁻¹ = I` exactly. With `M = ‖ad_ζ‖∞` and `M ≤ (N + 2)/2`, the tail after `N` terms is at
most `τ = 2 Mᴺ/(N + 1)!`, and the inverses' error at most `2 ‖J⁻¹‖∞² τ`; `bound` is the larger.
`condition` is `‖J‖∞ ‖J⁻¹‖∞`. -/

def tangentList (a : Jacobian.Tangent Rat) : List Rat := v3List a.v ++ v3List a.ω ++ [a.σ]

def tangentOf (l : List Rat) : Jacobian.Tangent Rat :=
  ⟨v3Of (l.take 3), v3Of ((l.drop 3).take 3), l.getD 6 0⟩

/-- Row-major 7 × 7 matrix of a linear map on `[v; ω; σ]`, from its columns. -/
def matrixOf (f : Jacobian.Tangent Rat → Jacobian.Tangent Rat) : List (List Rat) :=
  let cols := (List.range 7).map fun k => tangentList (f (tangentOf (basisVector 7 k)))
  (List.range 7).map fun i => cols.map fun c => c[i]!

def block (m : List (List Rat)) (idx : List Nat) : List (List Rat) :=
  idx.map fun i => idx.map fun j => m[i]![j]!

def normInf (m : List (List Rat)) : Rat :=
  m.foldl (fun acc row => max acc (row.foldl (fun s x => s + absQ x) 0)) 0

def matMul (a b : List (List Rat)) : List (List Rat) :=
  a.map fun row => (List.range (b.headD []).length).map fun j =>
    (row.zip b).foldl (fun s (x, brow) => s + x * brow[j]!) 0

def identity (n : Nat) : List (List Rat) := (List.range n).map (basisVector n)

/-- Exact Gauss–Jordan inverse, or `none` if singular. -/
def inverse (m : List (List Rat)) : Option (List (List Rat)) := Id.run do
  let n := m.length
  let mut a : Array (Array Rat) :=
    (m.zipIdx.map fun (row, i) => (row ++ basisVector n i).toArray).toArray
  for k in [0:n] do
    let mut p := n
    for r in [k:n] do
      if p == n && a[r]![k]! != 0 then p := r
    if p == n then return none
    let pivotRow := a[p]!
    a := (a.set! p a[k]!).set! k pivotRow
    let piv := a[k]![k]!
    a := a.set! k (a[k]!.map (· / piv))
    for r in [0:n] do
      let f := a[r]![k]!
      if r != k && f != 0 then
        a := a.set! r ((a[r]!.zip a[k]!).map fun (x, y) => x - f * y)
  return some (a.toList.map fun row => row.toList.drop n)

/-- Dyadic rotation vectors across the series switches and up to just below `π`. -/
def jacobianRotations : List (List Rat) :=
  [[0, 0, 0], [1/2^20, 0, 0], [1/2^12, -1/2^13, 1/2^14], [1/32, 1/64, -1/16],
   [1/8, -1/16, 1/16], [1/2, 1/4, -1/4], [1, -1/2, 3/4], [3/2, 1, -1/2], [2, -1, 1],
   [15/8, 5/2, 0], [0, 0, 201/64], [0, 6588397/2097152, 0]]

/-- SO(3) has no translation to vary on a second pass. Straddle the switches of
`sinc(θ/2)` and `γ(θ)` in both precisions, then rotate about oblique axes. -/
def so3JacobianRotations : List (List Rat) :=
  let extra : List (List Rat) :=
    [[0, -13/2^16, 0], [0, -27/2^17, 0], [0, 0, 81/2^12], [0, 0, 83/2^12],
     [-51/2^9, 0, 0], [-103/2^10, 0, 0], [0, -255/2^9, 0], [0, -257/2^9, 0],
     [-5/8, -1/4, 3/8], [-1, 1, -1], [-3/2, -2, 1], [0, -15/8, -5/2]]
  jacobianRotations ++ extra

def jacobianScales : List Rat := [0, 1/2^20, 1/8, -1/2, 1, -3/2, 2, -2]

/-- Exact inverse and error budget for a pair of truncated Jacobian series. -/
def jacobianCase (name : String) (ξ : List Rat) (M : Rat) (N : Nat)
    (jl jr : List (List Rat)) : Case :=
  let jlInv := (inverse jl).getD []
  let jrInv := (inverse jr).getD []
  let τ := 2 * M ^ N / (Series.factorial (N + 1) : Rat)
  let bound := max τ (2 * (max (normInf jlInv) (normInf jrInv)) ^ 2 * τ)
  let d := ξ.length
  { name
    inputs := [("tangent", ξ)]
    outputs := [("jl", jl.flatten), ("jl_inv", jlInv.flatten), ("jr", jr.flatten),
      ("jr_inv", jrInv.flatten), ("condition", [normInf jl * normInf jlInv]),
      ("condition_r", [normInf jr * normInf jrInv]), ("bound", [bound])]
    checks := [("J_l is invertible", jlInv.length == d), ("J_r is invertible", jrInv.length == d),
      ("J_l J_l⁻¹ = I", matMul jl jlInv == identity d),
      ("J_r J_r⁻¹ = I", matMul jr jrInv == identity d),
      ("tail ratio ≤ ½", 2 * M ≤ (N + 2 : Nat)), ("bound is far below f64", bound < 1 / 10 ^ 40)] }

/-- Multiply the homogeneous generator directly and check every entry of the
degree-N sum, together with the norm hypothesis of `Exp.genExp_tail`. -/
def expAgrees (X : Lie.Gen Rat) (M : Rat) (N : Nat) (A : Lie.M3 Rat) (b : Lie.V3 Rat) : Bool :=
  let Y := Exp.genExp X N
  decide (Exp.dominates X M) && m3List Y.A == m3List A && v3List Y.b == v3List b

/-- `Exp.sim3_exp` gives three separate series. The product sR includes
terms beyond degree N, so compare it to the joint truncation numerically.
The two diagonal blocks of the ad series give a second check of W and J. -/
def sim3Exponential (result : Case) (ζ : Jacobian.Tangent Rat) (jl : List (List Rat))
    (M : Rat) (N : Nat) : Case :=
  let g := Exp.sim3 ζ N
  let W := m3Of (block jl [0, 1, 2]).flatten
  let J := m3Of (block jl [3, 4, 5]).flatten
  let K := Lie.M3.skew ζ.ω
  let sR := Lie.M3.one.add (ζ.gen.A.mul W)
  let checks : List (String × Bool) :=
    [("angle below π", So3Jacobian.sq ζ.ω < piQ * piQ), ("positive scale", g.s > 0),
     ("exp tail is far below f64", Exp.expBound M N < 1 / 10 ^ 40),
     ("translation from J_l", v3List g.t == v3List (W.app ζ.v)),
     ("rotation from J_l", m3List g.R == m3List (Lie.M3.one.add (K.mul J))),
     ("joint matrix series", expAgrees ζ.gen M N sR g.t),
     ("rotation series", expAgrees ⟨K, Lie.V3.zero⟩ M N g.R Lie.V3.zero),
     ("scale series", expAgrees ⟨Lie.M3.one.smul ζ.σ, Lie.V3.zero⟩ M N
       (Lie.M3.one.smul g.s) Lie.V3.zero),
     ("sR = I + (σI + K)W", ((m3List (g.R.smul g.s)).zip (m3List sR)).all fun (x, y) =>
       absQ (x - y) < 1 / 10 ^ 40)]
  { result with
    outputs := result.outputs ++ [("rotation", m3List g.R), ("translation", v3List g.t),
      ("scale", [g.s])]
    checks := result.checks ++ checks }

def jacobians : Gen (List Case) := (List.range 72).mapM fun i => do
  let group := i / 24
  let rotations := if group == 0 then so3JacobianRotations else jacobianRotations
  let ω := rotations[i % rotations.length]!
  let v ← dyadics 3
  let v := if group == 0 then [0, 0, 0] else v
  let σ := if group == 2 then jacobianScales[i % 8]! else 0
  let (name, idx) := match group with
    | 0 => ("so3", [3, 4, 5])
    | 1 => ("se3", [0, 1, 2, 3, 4, 5])
    | _ => ("sim3", [0, 1, 2, 3, 4, 5, 6])
  let x := v ++ ω ++ [σ]
  let ζ := tangentOf x
  let ad := matrixOf (Jacobian.ad ζ)
  let M := normInf ad
  let N := termsFor M 1
  let jl := block (matrixOf (Jacobian.jlApply N ζ)) idx
  let jr := block (matrixOf (Jacobian.jlApply N ζ.neg)) idx
  let result := jacobianCase s!"{name}/{i % 24}" (idx.map fun k => x[k]!) M N jl jr
  let result := { result with outputs := result.outputs ++ [("ad", (block ad idx).flatten)] }
  return if group == 2 then sim3Exponential result ζ jl M N else result

/-! ## Cumulative cubic splines on homogeneous matrices -/

namespace SplineSample

open Spline SplineJacobian

def rows (x : Hom) : List (List Rat) :=
  let a := x.A
  [[a.a₁₁, a.a₁₂, a.a₁₃, x.b.x], [a.a₂₁, a.a₂₂, a.a₂₃, x.b.y],
   [a.a₃₁, a.a₃₂, a.a₃₃, x.b.z], [0, 0, 0, x.w]]

def ofRows (m : List (List Rat)) : Hom :=
  let idx := [0, 1, 2]
  ⟨m3Of (block m idx).flatten, v3Of (idx.map fun j => m[j]![3]!), m[3]![3]!⟩

/-- All series use the same infinity-norm tail test as the Jacobian oracle. -/
def exponential (ξ : Jacobian.Tangent Rat) : Hom × Rat :=
  let x := Hom.hat ξ
  let M := normInf (rows x)
  let N := termsFor M 0
  (x.expSeries N, 2 * M ^ N / (Series.factorial N : Rat))

/-- A factor, its time derivatives and the first-order changes with respect to its
two endpoint controls. Columns are in the ambient `[v; ω; σ]` order. -/
structure Factor where
  a : Hom
  ai : Hom
  η : Hom
  η' : Hom
  rate : Rat
  curvature : Rat
  jlInv : List (List Rat)
  jrInv : List (List Rat)
  bJr : List (List Rat)
  bound : Rat
  valid : Bool

def factor (j : Fin 4) (u dt : Rat) (Ω : Jacobian.Tangent Rat) : Factor :=
  let (b, du, du2) := Basis.jet (Basis.cumulative j) u
  let rate := du / dt
  let curvature := du2 / (dt * dt)
  let (a, tail) := exponential (Ω.smul b)
  let ai := ofRows ((inverse (rows a)).getD (identity 4))
  let M := normInf (matrixOf (Jacobian.ad Ω))
  let N := termsFor M 1
  let jl := matrixOf (Jacobian.jlApply N Ω)
  let jr := matrixOf (Jacobian.jlApply N Ω.neg)
  let jlInv := (inverse jl).getD (identity 7)
  let jrInv := (inverse jr).getD (identity 7)
  let bJr := (matrixOf (Jacobian.jlApply N (Ω.smul (-b)))).map fun row => row.map (b * ·)
  let τ := 2 * M ^ N / (Series.factorial (N + 1) : Rat)
  -- Bound individual series and their inverses, before composition. Since 0 ≤ b ≤ 1
  -- the bound for J_r(Ω) also covers b J_r(bΩ). Inversion costs at most 2‖X⁻¹‖²
  -- when the norm of the inverse times the truncation error is below 1/2.
  let k := max (normInf jlInv) (normInf jrInv)
  let h := normInf (rows ai)
  let bound := max (max tail (2 * h * h * tail)) (max τ (2 * k * k * τ))
  let valid := rows (a * ai) == identity 4 && rows (ai * a) == identity 4 &&
    matMul jl jlInv == identity 7 && matMul jr jrInv == identity 7 &&
    0 ≤ b && b ≤ 1 && 2 * k * τ < 1 && 2 * h * tail < 1 && So3Jacobian.sq Ω.ω < piQ * piQ
  ⟨a, ai, Hom.hat (Ω.smul rate), Hom.hat (Ω.smul curvature), rate, curvature,
   jlInv, jrInv, bJr, bound, valid⟩

/-- One column of the three control-point Jacobians. Differentiate the actual
matrix products with dual numbers. Only `dΩ = J_r⁻¹ δ_head − J_l⁻¹ δ_tail` and
`r = b J_r(b Ω) dΩ` require the Jacobians of the exponential. -/
def column (factors : List Factor) (ti : Hom) (control direction : Nat) :
    Hom × Hom × Hom := Id.run do
  let e := Hom.hat (tangentOf (basisVector 7 direction))
  let mut pose := perturb 1 (if control == 0 then e else 0)
  let mut motion : Dual Hom × Dual Hom := (0, 0)
  for (f, j) in factors.zipIdx do
    let dΩ := if control == j then f.jlInv.map (fun row => -row[direction]!)
      else if control == j + 1 then f.jrInv.map (fun row => row[direction]!)
      else List.replicate 7 0
    let r := Hom.hat (tangentOf ((matMul f.bJr (dΩ.map (fun x => [x]))).flatten))
    let d := Hom.hat (tangentOf dΩ)
    let a := perturb f.a r
    pose := pose * a
    motion := Spline.step a (Dual.inversePerturb f.ai r)
      ⟨f.η, d.scale f.rate⟩ ⟨f.η', d.scale f.curvature⟩ motion
  return (ti * pose.d, motion.1.d, motion.2.d)

/-- Quantize only at serialization. Exact inversion produces thousands of digits
per entry. Rounding to a multiple of `2⁻¹⁶⁰` keeps the fixture compact. -/
def rounded (x : Rat) : Rat :=
  let scale : Nat := 2 ^ 160
  (((x * scale + 1/2).floor : Int) : Rat) / scale

def sample (name : String) (idx : List Nat) (u dt : Rat) (base : Jacobian.Tangent Rat)
    (increments : List (Jacobian.Tangent Rat)) : Case :=
  let project (ξ : Jacobian.Tangent Rat) := idx.map fun i => (tangentList ξ)[i]!
  let (t₀, tail) := exponential base
  let factors := ([1, 2, 3] : List (Fin 4)).zipWith (fun j => factor j u dt) increments
  let t := factors.foldl (fun x f => Jet.mul x (Jet.expFactor f.a f.η f.η')) (Jet.const 1)
  let ti := factors.foldl (fun x f => f.ai * x) (1 : Hom)
  let (ξ, ξ') := factors.foldl (fun s f => Spline.step f.a f.ai f.η f.η' s) (0, 0)
  let pose := t₀ * t.v
  let columns := (List.range 4).map fun k => idx.map (column factors ti k)
  let blocks (get : Hom × Hom × Hom → Hom) :=
    columns.flatMap fun cols => transposeRows (cols.map fun c => project (get c).vee)
  let outputs := [("pose", if idx.length == 3 then m3List pose.A else (rows pose).flatten),
    ("velocity", project ξ.vee), ("acceleration", project ξ'.vee),
    ("pose_jacobians", blocks (·.1)), ("velocity_jacobians", blocks (·.2.1)),
    ("acceleration_jacobians", blocks (·.2.2))]
  let bound := factors.foldl (fun b f => max b f.bound) tail
  { name
    inputs := [("base", project base), ("u", [u]), ("step", [dt])] ++
      increments.zipIdx.map (fun (Ω, i) => (s!"omega{i+1}", project Ω))
    outputs := outputs.map (fun (key, xs) => (key, xs.map rounded)) ++ [("bound", [bound])]
    checks := [("three regular factors below π", factors.length == 3 && factors.all (·.valid)),
      ("primitive series and inverse bounds", bound < 1 / 10 ^ 40),
      ("near-π rotation", !name.endsWith "/near_pi" || increments.any fun Ω =>
        (piQ - 1 / 10 ^ 6) ^ 2 < So3Jacobian.sq Ω.ω),
      ("matrix jet velocity", rows (Jet.velocity t ti) == rows ξ),
      ("matrix jet acceleration", rows (Jet.acceleration t ti) == rows ξ'),
      ("serialization error", outputs.all fun (_, xs) => xs.all fun x =>
        absQ (rounded x - x) ≤ 1 / 2 ^ 161)] }

def cases : List Case :=
  let groups := [("so3", [3, 4, 5]), ("se3", List.range 6), ("sim3", List.range 7)]
  groups.flatMap fun (group, idx) =>
    let tangent (v ω : List Rat) (σ : Rat) := tangentOf
      ((if idx.length == 3 then [0, 0, 0] else v) ++ ω ++ [if idx.length == 7 then σ else 0])
    let base := tangent [1/4, -1/8, 1/2] [-1/4, 1/4, 1/8] (1/8)
    let a := tangent [1/8, -3/4, 1/2] [1/4, -3/8, 1/2] (-1/4)
    let c := tangent [-1/2, 1/4, 3/8] [-1/2, 1/8, 1/4] (1/8)
    let inputs : List (String × Rat × Rat × List Rat) :=
      [("start", 0, 1, [0, 0, 0]), ("interior", 3/8, 1/4, [1, 1/4, -3/4]),
       ("near_pi", 1/2, 2, [0, 1647099/2^19, 0]), ("end", 1, 1/2, [1/8, -1/2, 1])]
    inputs.map fun (name, u, dt, ω) =>
      sample s!"{group}/{name}" idx u dt base [a, tangent [3/4, 1/2, -1/4] ω (3/8), c]

end SplineSample

/-! ## Extended poses: full nine-dimensional bracket series and independent vector columns -/

def se23Of (l : List Rat) : Se23.Tangent Rat :=
  ⟨v3Of l, v3Of (l.drop 3), v3Of (l.drop 6)⟩

def se23Matrix (f : Se23.Tangent Rat → Se23.Tangent Rat) : List (List Rat) :=
  let cols := (List.range 9).map fun k =>
    let y := f (se23Of (basisVector 9 k))
    v3List y.v ++ v3List y.p ++ v3List y.ω
  (List.range 9).map fun i => cols.map fun c => c[i]!

/-- `Exp.se23_exp` compares (I + KJ, Jv, Jp) to direct 5 × 5 powers.
Check the tail hypotheses for each projected generator separately. -/
def se23 : Gen (List Case) := jacobianRotations.zipIdx.mapM fun (ω, i) => do
  let v ← dyadics 3
  let p ← dyadics 3
  let (q, _) ← integerQuaternion
  let x := v ++ p ++ ω
  let ξ := se23Of x
  let ad := se23Matrix (Se23.ad ξ)
  let M := normInf ad
  let N := termsFor M 1
  let jl := se23Matrix (Se23.jlApply N ξ)
  let jr := se23Matrix (Se23.jlApply N (se23Of (x.map (-·))))
  let result := jacobianCase s!"se23/{i}" x M N jl jr
  let (R, velocity, position) := Exp.se23 ξ N
  let (R₅, v₅, p₅) := Exp.se23Series ξ N
  let K := Lie.M3.skew ξ.ω
  let adj := se23Matrix (Se23.adjoint (rotationMatrix q) ξ.v ξ.p)
  return { result with
    inputs := result.inputs ++ [("quaternion", q)]
    outputs := result.outputs ++ [("ad", ad.flatten), ("adjoint", adj.flatten),
      ("rotation", m3List R), ("velocity", v3List velocity), ("position", v3List position)]
    checks := result.checks ++
      [("exp tail is far below f64", decide (Exp.expBound M N < 1 / 10 ^ 40)),
       ("velocity generator norm", decide (Exp.dominates ⟨K, ξ.v⟩ M)),
       ("position generator norm", decide (Exp.dominates ⟨K, ξ.p⟩ M)),
       ("rotation series", m3List R₅ == m3List R),
       ("velocity series", v3List v₅ == v3List velocity),
       ("position series", v3List p₅ == v3List position)] }

/-! ## Spatial two-link dynamics on skew z and x axes -/

open Multibody in
def multibody : Gen (List Case) :=
  let rotations : List (Rat × Rat) :=
    [(1, 0), (0, 1), (-1, 0), (0, -1), (3/5, -4/5), (-4/5, 3/5),
     (5/13, 12/13), (-12/13, -5/13), (8/17, -15/17), (-15/17, 8/17),
     (7/25, 24/25), (-24/25, -7/25)]
  rotations.zipIdx.mapM fun ((c₁, s₁), i) => do
    let (c₂, s₂) := rotations[5 * i % rotations.length]!
    let R₁ : Lie.M3 Rat := ⟨c₁, -s₁, 0, s₁, c₁, 0, 0, 0, 1⟩
    let R₂ : Lie.M3 Rat := ⟨1, 0, 0, 0, c₂, -s₂, 0, s₂, c₂⟩
    let I₁ : Inertia Rat := ⟨3/2, ⟨1/2, 1/4, -1/4⟩, ⟨1, 3/4, 1⟩⟩
    let I₂ : Inertia Rat := ⟨2, ⟨3/4, -1/4, 1/2⟩, ⟨1, 3/4, 1/2⟩⟩
    let m : Chain Rat := ⟨I₁, I₂, ⟨0, 0, 1⟩, ⟨1, 0, 0⟩,
      ⟨R₁, Lie.V3.zero⟩, ⟨R₂, ⟨1, 1/2, -1/4⟩⟩, ⟨-1/2, -2, -3/4⟩⟩
    let zero : Rat × Rat := (0, 0)
    let rates := (← dyadic, ← dyadic)
    let qd := if i == 1 then zero else rates
    let qdd := (← dyadic, ← dyadic)
    let applied := (← dyadic, ← dyadic)
    let τ := m.rnea qd qdd
    let M := m.crba
    let mass := [[M.m₁₁, M.m₁₂], [M.m₁₂, M.m₂₂]]
    let massInv := (inverse mass).getD []
    let D₂ := M.m₂₂
    let D₁ := M.m₁₁ - M.m₁₂ * (1 / D₂) * M.m₁₂
    let inv := (1 / D₁, 1 / D₂)
    let acceleration := m.aba qd applied inv
    let pair (x : Rat × Rat) := [x.1, x.2]
    let jacobian (f : Rat × Rat → Rat × Rat) :=
      transposeRows [pair (f (1, 0)), pair (f (0, 1))]
    let dτ := m.derivative qd qdd
    let dqdd := jacobian (dτ zero zero)
    return {
      name := s!"multibody/{i}"
      inputs := [("q1", [c₁, s₁]), ("q2", [c₂, s₂]), ("offset", v3List m.T₂.p),
        ("gravity", v3List m.gravity), ("masses", [I₁.mass, I₂.mass]),
        ("center1", v3List I₁.center), ("center2", v3List I₂.center),
        ("moments1", v3List I₁.moments), ("moments2", v3List I₂.moments),
        ("qd", pair qd), ("qdd", pair qdd), ("applied", pair applied)]
      outputs := [("tau", pair τ), ("bias", pair (m.rnea qd zero)),
        ("mass", mass.flatten), ("acceleration", pair acceleration),
        ("dq", jacobian (fun d => dτ d zero zero)), ("dqd", jacobian (fun d => dτ zero d zero)),
        ("dqdd", dqdd), ("condition", [normInf mass * normInf massInv])]
      checks := [("joint rotations", isOrthogonal R₁ && isOrthogonal R₂),
        ("M M⁻¹ = I", matMul mass massInv == identity 2),
        ("coupled joints", M.m₁₂ != 0), ("positive pivots", D₁ > 0 && D₂ > 0),
        ("pivot witnesses", D₁ * inv.1 == 1 && D₂ * inv.2 == 1),
        ("ABA after RNEA", m.aba qd τ inv == qdd),
        ("RNEA after ABA", m.rnea qd acceleration == applied),
        ("acceleration derivative = CRBA", dqdd == mass.flatten)] }

/-! ## CGA `R(4,1)` (`Cga.MV`, storage order of `docs/decisions.md`) -/

def cgaList (a : Cga.MV Rat) : List Rat :=
  [a.s, a.e1, a.e2, a.e3, a.e0, a.ei, a.e23, a.e31, a.e12, a.e1i, a.e2i, a.e3i, a.e01, a.e02,
   a.e03, a.e0i, a.e123, a.e23i, a.e31i, a.e12i, a.e023, a.e031, a.e012, a.e10i, a.e20i, a.e30i,
   a.e0123, a.e123i, a.e230i, a.e310i, a.e120i, a.e1230i]

def cgaOf (l : List Rat) : Cga.MV Rat :=
  ⟨l[0]!, l[1]!, l[2]!, l[3]!, l[4]!, l[5]!, l[6]!, l[7]!, l[8]!, l[9]!, l[10]!, l[11]!, l[12]!,
   l[13]!, l[14]!, l[15]!, l[16]!, l[17]!, l[18]!, l[19]!, l[20]!, l[21]!, l[22]!, l[23]!, l[24]!,
   l[25]!, l[26]!, l[27]!, l[28]!, l[29]!, l[30]!, l[31]!⟩

/-- Storage indices of each grade, and of the even layout `[s; grade 2; grade 4]`. -/
def cgaGrade : Nat → List Nat
  | 0 => [0]
  | 1 => [1, 2, 3, 4, 5]
  | 2 => [6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
  | 3 => [16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
  | 4 => [26, 27, 28, 29, 30]
  | _ => [31]

def cgaEvenIdx : List Nat := cgaGrade 0 ++ cgaGrade 2 ++ cgaGrade 4

def cgaPart (idx : List Nat) (a : Cga.MV Rat) : List Rat := idx.map fun k => (cgaList a)[k]!

def cgaFrom (idx : List Nat) (xs : List Rat) : Cga.MV Rat :=
  cgaOf ((List.range 32).map fun k => match idx.findIdx? (· == k) with
    | some i => xs[i]!
    | none => 0)

def cgaOnlyIn (idx : List Nat) (a : Cga.MV Rat) : Bool :=
  (List.range 32).all fun k => idx.contains k || (cgaList a)[k]! == 0

/-- A grade-1 element with nonzero `e0`: a sphere in IPNS form. -/
def randomSphere : Gen (List Rat) := do
  let v ← dyadics 3
  let o ← nonzeroDyadic
  let i ← dyadic
  return v ++ [o, i]

/-- The conformal point of a dyadic `x`, `x + ½‖x‖² ei + e0` (exact). -/
def cgaPoint (x : List Rat) : Cga.MV Rat :=
  Cga.MV.point x[0]! x[1]! x[2]! ((x[0]! * x[0]! + x[1]! * x[1]! + x[2]! * x[2]!) / 2)

/-- Even products, reversion, outer products and the joins/duals of the public API. -/
def cgaProducts : Gen (List Case) := (List.range 24).mapM fun i => do
  let v ← dyadics 16
  let w ← dyadics 16
  let a ← randomSphere
  let b ← randomSphere
  let c ← dyadics 10
  let x ← dyadics 3
  let y ← dyadics 3
  let (V, W) := (cgaFrom cgaEvenIdx v, cgaFrom cgaEvenIdx w)
  let (A, B, C) := (cgaFrom (cgaGrade 1) a, cgaFrom (cgaGrade 1) b, cgaFrom (cgaGrade 2) c)
  let (P, Q) := (cgaPoint x, cgaPoint y)
  let vw := V * W
  let ab := Cga.MV.wedge A B
  let ca := Cga.MV.wedge C A
  let pq := Cga.MV.dual (Cga.MV.wedge P Q)
  let dualA := Cga.MV.undual A
  return {
    name := s!"cga_products/{i}"
    inputs := [("v", v), ("w", w), ("sphere_a", a), ("sphere_b", b), ("circle", c), ("x", x),
      ("y", y)]
    outputs := [("v_times_w", cgaPart cgaEvenIdx vw), ("reverse_v", cgaPart cgaEvenIdx (Cga.MV.reverse V)),
      ("a_meet_b", cgaPart (cgaGrade 2) ab), ("circle_meet_a", cgaPart (cgaGrade 3) ca),
      ("point_x", cgaPart (cgaGrade 1) P), ("x_join_y", cgaPart (cgaGrade 3) pq),
      ("dual_a", cgaPart (cgaGrade 4) dualA)]
    checks := [("v w is even", cgaOnlyIn cgaEvenIdx vw), ("a ∧ b is a bivector", cgaOnlyIn (cgaGrade 2) ab),
      ("c ∧ a is a trivector", cgaOnlyIn (cgaGrade 3) ca), ("(p ∧ q) I⁻¹ is a trivector", cgaOnlyIn (cgaGrade 3) pq),
      ("σ I is a quadvector", cgaOnlyIn (cgaGrade 4) dualA),
      ("points are null", cgaList (P * P) == cgaList (0 : Cga.MV Rat))] }

/-- Sandwiches `V X Ṽ` of general even elements, projected to the grade of `X`. -/
def cgaSandwich : Gen (List Case) := (List.range 24).mapM fun i => do
  let v ← dyadics 16
  let s ← randomSphere
  let c ← dyadics 10
  let t ← dyadics 10
  let V := cgaFrom cgaEvenIdx v
  return {
    name := s!"cga_sandwich/{i}"
    inputs := [("v", v), ("sphere", s), ("circle", c), ("pair", t)]
    outputs := [("sphere", cgaPart (cgaGrade 1) (Cga.MV.sandwich V (cgaFrom (cgaGrade 1) s))),
      ("circle", cgaPart (cgaGrade 2) (Cga.MV.sandwich V (cgaFrom (cgaGrade 2) c))),
      ("pair", cgaPart (cgaGrade 3) (Cga.MV.sandwich V (cgaFrom (cgaGrade 3) t)))] }

/-- Dilators `c + s e0i` with `c² − s² = 1` and rational `√k = c + s`: `(c, s, k)`. -/
def rationalDilators : List (Rat × Rat × Rat) :=
  [(5 / 4, 3 / 4, 4), (13 / 12, 5 / 12, 9 / 4), (17 / 15, 8 / 15, 25 / 9), (25 / 24, 7 / 24, 16 / 9)]

/-- Translators, rotors and dilators on conformal points (`translator_point`, `dilator_point`). -/
def cgaGeometry : Gen (List Case) := (List.range 24).mapM fun i => do
  let x ← dyadics 3
  let y ← dyadics 3
  let t ← dyadics 3
  let (q, n) ← integerQuaternion
  let (c, s, k) ← choose rationalDilators
  let P := cgaPoint x
  let T := Cga.MV.translator (-t[0]! / 2) (-t[1]! / 2) (-t[2]! / 2)
  let R : Cga.MV Rat := { Cga.MV.scalar (q[0]! / n) with
    e23 := -q[1]! / n, e31 := -q[2]! / n, e12 := -q[3]! / n }
  let D := Cga.MV.dilator c s
  let similarity := T * R * D
  let xy := (P * cgaPoint y + cgaPoint y * P).s / 2
  return {
    name := s!"cga_geometry/{i}"
    inputs := [("x", x), ("y", y), ("translation", t), ("quaternion", q.map (· / n)), ("scale", [k])]
    outputs := [("translated", cgaPart (cgaGrade 1) (Cga.MV.sandwich T P)),
      ("rotated", cgaPart (cgaGrade 1) (Cga.MV.sandwich R P)),
      ("dilated", cgaPart (cgaGrade 1) (Cga.MV.sandwich D P)),
      ("similarity", cgaPart (cgaGrade 1) (Cga.MV.sandwich similarity P)),
      ("inner_xy", [xy])]
    checks := [("dilator is unit", cgaList (D * Cga.MV.reverse D) == cgaList (Cga.MV.scalar (1 : Rat))),
      ("rotor is unit", cgaList (R * Cga.MV.reverse R) == cgaList (Cga.MV.scalar (1 : Rat))),
      ("√k = c + s", (c + s) * (c + s) == k)] }

/-! ## Signed distance and normal velocity

Choose the closest core points first. The supporting planes certify the minimizing
parameters independently of the Rust closest-segment algorithm. -/

private structure ClosestPair where
  name : String
  normal : Lie.V3 Rat
  gap : Rat
  axisA : Lie.V3 Rat
  axisB : Lie.V3 Rat
  s : Rat
  t : Rat

/-- Construct a segment of the given displacement with witness w at fraction t. -/
private def coreSegment (w axis : Lie.V3 Rat) (t : Rat) : Proximity.Segment Rat :=
  ⟨w.sub (axis.smul t), w.add (axis.smul (1 - t))⟩

private def proximityCase (pair : ClosestPair) : Case :=
  let ⟨name, n, d, u, v, s, t⟩ := pair
  let ca : Lie.V3 Rat := ⟨1/2, -1/2, 1/4⟩
  let cb := ca.add (n.smul d)
  let a := coreSegment ca u s
  let b := coreSegment cb v t
  -- Opposite cyclic permutations give exact nontrivial body frames in both precisions.
  let qa : List Rat := [1/2, 1/2, 1/2, 1/2]
  let qb : List Rat := [1/2, -1/2, -1/2, -1/2]
  let ta : Lie.V3 Rat := ⟨-1, 1/4, 1/2⟩
  let tb : Lie.V3 Rat := ⟨1, -1/2, 3/4⟩
  let ra : Rat := 1/4
  let rb : Rat := 1/2
  let R := rotationMatrix qa
  let S := rotationMatrix qb
  let bodyA (p : Lie.V3 Rat) := R.transpose.app (p.sub ta)
  let bodyB (p : Lie.V3 Rat) := S.transpose.app (p.sub tb)
  let c := Proximity.contact ca cb n d ra rb
  let wrench (g : Lie.V3 Rat × Lie.V3 Rat) := v3List g.1 ++ v3List g.2
  let ga := Proximity.gradient R (bodyA ca) n.neg
  let gb := Proximity.gradient S (bodyB cb) n
  { name := s!"proximity/{name}"
    inputs := [("quaternion_a", qa), ("translation_a", v3List ta), ("radius_a", [ra]),
      ("start_a", v3List (bodyA a.p)), ("end_a", v3List (bodyA a.q)),
      ("quaternion_b", qb), ("translation_b", v3List tb), ("radius_b", [rb]),
      ("start_b", v3List (bodyB b.p)), ("end_b", v3List (bodyB b.q))]
    outputs := [("distance", [c.distance]), ("normal", v3List n),
      ("point_a", v3List c.pointA), ("point_b", v3List c.pointB),
      ("gradient_a", wrench ga), ("gradient_b", wrench gb)]
    checks := [("body rotations", isOrthogonal R && isOrthogonal S),
      ("witness A", 0 ≤ s && s ≤ 1 && v3List (a.point s) == v3List ca),
      ("witness B", 0 ≤ t && t ≤ 1 && v3List (b.point t) == v3List cb),
      ("supporting planes", a.supports ca n.neg && b.supports cb n),
      ("normal gap", 0 ≤ d && Rot.dot n n == 1 &&
        v3List ((b.point t).sub (a.point s)) == v3List (n.smul d)),
      ("surface gap", v3List (c.pointB.sub c.pointA) == v3List (n.smul c.distance)),
      ("same wrench at surface",
        wrench ga == wrench (Proximity.gradient R (bodyA c.pointA) n.neg) &&
        wrench gb == wrench (Proximity.gradient S (bodyB c.pointB) n))] }

def proximity : List Case :=
  let p := Lie.V3.zero
  let x : Lie.V3 Rat := ⟨1, 0, 0⟩
  let y : Lie.V3 Rat := ⟨0, 1, 0⟩
  let z : Lie.V3 Rat := ⟨0, 0, 1⟩
  let n : Lie.V3 Rat := ⟨3/5, 4/5, 0⟩
  let pairs : List ClosestPair := [
    ⟨"spheres", n, 5/4, p, p, 0, 0⟩,
    ⟨"coincident_spheres", x, 0, p, p, 0, 0⟩,
    ⟨"sphere_interior", n, 5/8, p, z, 0, 1/2⟩,
    ⟨"sphere_end", z, 2, p, ⟨0, 1, -1⟩, 0, 1⟩,
    ⟨"start_sphere", z, 2, ⟨2, 1, -1⟩, p, 0, 0⟩,
    ⟨"interior_sphere", z, 1/8, x, p, 3/4, 0⟩,
    ⟨"touch", z, 3/4, x, y, 1/4, 3/4⟩,
    ⟨"skew", n, 5/4, z, ⟨-4, 3, 1⟩, 1/2, 1/4⟩,
    ⟨"crossing", z, 0, x, y, 1/2, 1/2⟩,
    ⟨"interior_start", z, 2, x, ⟨1, 1, 2⟩, 1/4, 0⟩,
    ⟨"interior_end", z, 1/4, x, ⟨1, 1, -2⟩, 1/2, 1⟩,
    ⟨"end_interior", z, 1/2, ⟨1, 0, 1⟩, y, 1, 3/4⟩,
    ⟨"collinear", z, 1/8, z, z, 1, 0⟩,
    ⟨"parallel", z, 1/2, x, x.smul 2, 0, 1/2⟩,
    ⟨"antiparallel", z, 2, x, x.smul (-2), 0, 1/4⟩,
    ⟨"nearly_parallel", z, 1/4, x, ⟨1, 1/2^10, 0⟩, 1/4, 3/4⟩,
    ⟨"nearly_parallel_start", z, 1/4, x, ⟨1, 1/2^12, 0⟩, 0, 1/2⟩]
  pairs.map proximityCase

/-! ## Driver -/

def run (gen : Gen (List Case)) (seed : Nat) : List Case := (gen.run seed).1

def categories : List (String × String × List Case) :=
  [("pga_products", "Full 16-component geometric, outer and regressive products (Pga.MV field order)",
      run pgaProducts 1),
   ("pga_incidence", "Meet, join and dual of planes, lines and points", run pgaIncidence 2),
   ("pga_motor", "Motor products, Study residuals, inverses, normalization and rigid motions",
      run pgaMotor 3),
   ("pga_sandwich", "Even sandwiches M X M̃ of general motors", run pgaSandwich 4),
   ("pga_reflect", "Reflections R X̂ R⁻¹ and the join sign flip", run pgaReflect 5),
   ("so3", "Unit quaternions: matrices, Hamilton products, action", run so3 6),
   ("sim3", "Sim(3) composition, action and inverse", run sim3 7),
   ("adjoint", "SE(3) and Sim(3) adjoint matrices, row-major, tangent order [v; ω; σ]",
      run adjoint 8),
   ("multibody", "Spatial two-link RNEA, CRBA, ABA and torque Jacobians at rational poses",
      run multibody 16),
   ("spline_basis", "Cumulative cubic basis B̃₁..₃ and its u-derivatives", splineBasis),
   ("spline", "Cumulative spline pose, body motion and right control-point Jacobians",
      SplineSample.cases),
   ("rot6d", "Rot6D Gram–Schmidt and exact VJP on inputs with rational norms",
      run rot6d 9 ++ rot6dNear),
   ("rot9d", "Rot9D projection and exact VJP for M = R V Σ̃ Vᵀ", run rot9d 10),
   ("rot9d_cut", "Rot9D projection and scaled VJP on either side of the cut", rot9dCut),
   ("proximity", "Certified sphere and capsule contacts with body gradients", proximity),
   ("direction", "Sphere angles and body derivatives of the axis and look-at tasks", directions),
   ("series", "Truncated small-angle series at dyadic arguments below the f64 switches", series),
   ("series_full", "Rotation and Jacobian coefficients in both series.rs branches",
      seriesFull),
   ("sim3_w", "Sim(3) translation factor W(σ, θ) = A I + B K + C K², both branches", sim3W),
   ("motor_exp", "Motor exponential of twists [v; ω] as the geometric-product series",
      run motorExp 11 ++ run (motorExpAt "near_pi" nearPiRotations) 12 ++
      run (motorExpAt "half_angle" motorRotations) 16),
   ("half_turn", "Exact half turns (w = 0): canonical log axis, motor and twist", run halfTurn 13),
   ("jacobians", "ad, left/right Jacobians Σ ad_ζⁿ/(n+1)! and their inverses, plus Sim(3) exp",
      run jacobians 14),
   ("se23", "SE₂(3) exp, ad, Ad and left/right Jacobians on [v; p; ω]", run se23 15),
   ("cga_products", "CGA R(4,1): even products, reversion, outer products, joins and duals (Cga.MV order)",
      run cgaProducts 12),
   ("cga_sandwich", "CGA sandwiches V X Ṽ of general even elements, projected to the grade of X",
      run cgaSandwich 13),
   ("cga_geometry", "CGA translators, rotors, dilators and similarities on conformal points",
      run cgaGeometry 14)]

end Oracle

open Oracle in
def main (args : List String) : IO UInt32 := do
  let dir := args.headD "fixtures"
  IO.FS.createDirAll dir
  let mut failures := 0
  for (category, description, cases) in categories do
    for c in cases do
      for (what, ok) in c.checks do
        unless ok do
          IO.eprintln s!"oracle check failed: {c.name}: {what}"
          failures := failures + 1
    IO.FS.writeFile s!"{dir}/{category}.json" (fixture category description cases)
    IO.println s!"{category}: {cases.length} cases"
  return if failures == 0 then 0 else 1
