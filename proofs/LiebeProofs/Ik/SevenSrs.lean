import LiebeProofs.Ik.Elimination

/-! # Spherical triples, elbow bends and swivel in `analytic/arm/srs.rs`

Angles enter by their sine and cosine. The sign and reciprocal in `Ball::angles`
stand for `sign(d)` and `1/(1+|d|)`, so the pole formula never divides by the
transverse length. The elbow proof keeps the whole lower link, including the
component along a skew hinge. -/

namespace Liebe.Ik.SevenSrs

open Liebe.Lie Liebe.Rot

variable {α : Type} [Lean.Grind.CommRing α]

/-- `aᵀ R(b,β) c`, using the transverse dot product from `Ball::harmonic`. -/
def harmonic (a b c : V3 α) : Harmonic α :=
  ⟨dot a b * dot b c, dot (b.cross a) (b.cross c), dot a (b.cross c)⟩

/-- The harmonic equals the projection of the full Rodrigues rotation. -/
theorem projection (a b c : V3 α) (β : Turn α) (hb : dot b b = 1) :
    dot a (rotate b c β) = (harmonic a b c).eval β := by
  simp only [rotate, Circle.point, Circle.new, harmonic, Harmonic.eval,
    dot, V3.add, V3.sub, V3.smul, V3.zero, V3.cross] at hb ⊢
  grind

/-- Both outer rotations drop out of the height equation for the middle joint. -/
theorem ball_height (a b c : V3 α) (x y z : Turn α)
    (ha : dot a a = 1) (hb : dot b b = 1) (hc : dot c c = 1) (hx : x.unit) :
    dot a (rotate a (rotate b (rotate c c z) y) x) = (harmonic a b c).eval y := by
  have axis : rotate c c z = c := by
    simp only [rotate, Circle.point, Circle.new, hc]
    lin_ring
  rw [axis, (rotate_invariants _ _ ha _ hx).1, projection _ _ _ _ hb]

/-- `radius² = ‖b × a‖² ‖b × c‖²`, also valid for non-unit link vectors. -/
theorem radius_squared (a b c : V3 α) (hb : dot b b = 1) :
    let h := harmonic a b c
    h.b ^ 2 + h.c ^ 2 = (dot a a - dot b a ^ 2) * (dot c c - dot b c ^ 2) := by
  have triple : (b.cross a).cross (b.cross c) = b.smul (-dot a (b.cross c)) := by
    simp only [dot, V3.cross]
    lin_ring
  have norm (v : V3 α) (s : α) : dot (v.smul s) (v.smul s) = s ^ 2 * dot v v := by
    simp only [dot, V3.smul]
    grind
  have area := lagrange (b.cross a) (b.cross c)
  rw [triple, norm, lagrange, lagrange, hb] at area
  simp only [harmonic]
  grind

/-- Stable expression used for the squared sine numerator of the middle angle. -/
def sineSquared (a b c direction : V3 α) (sign inv : α) : α :=
  let gap := dot a b - sign * dot b c
  let across := a.cross direction
  dot across across * (1 - 2 * sign * (harmonic a b c).a * inv) - gap ^ 2

/-- The pole-safe formula is exactly `radius² − (d − offset)²`, including `d = ±1`. -/
theorem ball_sine_squared (a b c direction : V3 α) (sign inv : α)
    (ha : dot a a = 1) (hb : dot b b = 1) (hc : dot c c = 1)
    (hu : dot direction direction = 1) (hs : sign ^ 2 = 1)
    (hi : (1 + sign * dot a direction) * inv = 1) :
    let h := harmonic a b c
    sineSquared a b c direction sign inv = h.b ^ 2 + h.c ^ 2 - (dot a direction - h.a) ^ 2 := by
  have symmetry : dot b a = dot a b := by simp only [dot]; grind
  dsimp only
  rw [radius_squared _ _ _ hb, symmetry, ha, hc]
  simp only [sineSquared, lagrange, ha, hu, harmonic]
  grind

/-- `‖upper + R(k,q₄) lower‖²` with its constant and harmonic terms separated. -/
theorem reach_squared (upper k lower : V3 α) (q : Turn α) (hk : dot k k = 1)
    (hq : q.unit) (perp : dot upper k = 0) :
    let r := upper.add (rotate k lower q)
    let h := harmonic upper k lower
    dot r r = dot upper upper + dot lower lower + 2 * (h.b * q.c + h.c * q.s) := by
  have expand (u v : V3 α) : dot (u.add v) (u.add v) = dot u u + dot v v + 2 * dot u v := by
    simp only [dot, V3.add]
    grind
  dsimp only
  rw [expand, (rotate_invariants _ _ hk _ hq).2, projection _ _ _ _ hk]
  simp only [harmonic, Harmonic.eval, perp]
  grind

/-- `phase = rotate_onto(k, radius, upper)` in scaled cosine-sine coordinates. -/
def phase (upper k lower : V3 α) (inv : α) : Turn α :=
  let radius := lower.sub (k.smul (dot k lower))
  let x := k.cross radius
  let y := k.cross upper
  ⟨dot x y * inv, dot k (x.cross y) * inv⟩

/-- SP1 returns the phase of the reach harmonic. The scale is `inv = 1/(a b)`. -/
theorem phase_coordinates (upper k lower : V3 α) (inv : α) (hk : dot k k = 1) :
    let h := harmonic upper k lower
    phase upper k lower inv = ⟨h.b * inv, h.c * inv⟩ := by
  simp only [phase, harmonic, Turn.mk.injEq, V3.sub, V3.smul, V3.cross, dot] at hk ⊢
  constructor <;> grind

/-- For elbow radii `a,b`, the phase has unit length. -/
theorem phase_unit (upper k lower : V3 α) (a b inv : α)
    (hk : dot k k = 1) (perp : dot upper k = 0)
    (ha : dot upper upper = a ^ 2) (hb : dot lower lower = b ^ 2 + dot k lower ^ 2)
    (hi : a * b * inv = 1) : (phase upper k lower inv).unit := by
  have zero : dot k upper = 0 := by simp only [dot] at perp ⊢; grind
  have length := radius_squared upper k lower hk
  dsimp only at length
  rw [ha, hb, zero] at length
  rw [phase_coordinates _ _ _ _ hk]
  simp only [Turn.unit]
  grind

/-- For either sign of the half-spread, the factored differences used in
`Elbow::bends` are proportional to its squared sine and cosine. This includes
full extension and folding, with no division by the reach. -/
theorem bend_half_angle (upper k lower : V3 α) (a b inv lo hi distance : α)
    (x : Turn α) (hx : x.unit) (hk : dot k k = 1) (perp : dot upper k = 0)
    (ha : dot upper upper = a ^ 2) (hb : dot lower lower = b ^ 2 + dot k lower ^ 2)
    (hi' : a * b * inv = 1)
    (hlo : lo ^ 2 = (a - b) ^ 2 + dot k lower ^ 2)
    (hhi : hi ^ 2 = (a + b) ^ 2 + dot k lower ^ 2)
    (hd : let q := (phase upper k lower inv).add (x.add x)
          let r := upper.add (rotate k lower q)
          dot r r = distance ^ 2) :
    (hi - distance) * (hi + distance) = 4 * a * b * x.s ^ 2 ∧
    (distance - lo) * (distance + lo) = 4 * a * b * x.c ^ 2 := by
  let p := phase upper k lower inv
  have hp := phase_unit _ _ _ _ _ _ hk perp ha hb hi'
  have shape : dot (upper.add (rotate k lower (p.add (x.add x))))
      (upper.add (rotate k lower (p.add (x.add x)))) =
      a ^ 2 + b ^ 2 + dot k lower ^ 2 + 2 * a * b * (x.c ^ 2 - x.s ^ 2) := by
    have coordinates : (harmonic upper k lower).b = a * b * p.c ∧
        (harmonic upper k lower).c = a * b * p.s := by
      simp only [p, phase_coordinates _ _ _ _ hk]
      grind
    have reach := reach_squared upper k lower (p.add (x.add x)) hk
      (Turn.unit_add hp (Turn.unit_add hx hx)) perp
    dsimp only at reach
    rw [reach, ha, hb, coordinates.1, coordinates.2]
    change p.unit at hp
    simp only [Turn.add, Turn.unit] at hp ⊢
    grind
  dsimp only at hd
  rw [hd] at shape
  unfold Turn.unit at hx
  grind

/-- Transport a transverse unit vector from a pole to the reach direction. -/
def transport (x pole u : V3 α) (inv : α) : V3 α :=
  x.sub ((pole.add u).smul (dot x u * inv))

/-- The hinge reference and both meridian charts use the same shortest arc,
with reciprocal denominator 1/(1 + pole · u). -/
theorem transport_frame (x pole u : V3 α) (inv : α) (hx : dot x x = 1)
    (hp : dot pole pole = 1) (hu : dot u u = 1) (orth : dot x pole = 0)
    (hi : (1 + dot pole u) * inv = 1) :
    let y := transport x pole u inv
    dot y y = 1 ∧ dot u y = 0 := by
  have norm (k : α) :
      let y := x.sub ((pole.add u).smul k)
      dot y y = dot x x - 2 * k * (dot x pole + dot x u) +
        k ^ 2 * (dot pole pole + 2 * dot pole u + dot u u) := by
    simp only [V3.sub, V3.add, V3.smul, dot]
    grind
  have along (k : α) : dot u (x.sub ((pole.add u).smul k)) =
      dot x u - k * (dot pole u + dot u u) := by
    simp only [V3.sub, V3.add, V3.smul, dot]
    grind
  simp only [transport, norm, along, hx, hp, hu, orth]
  constructor <;> grind

/-- Shortest-arc transport of `e₂` from pole `s e₃` to the unit reach `u`. -/
def meridian (u : V3 α) (s inv : α) : V3 α :=
  transport ⟨0, 1, 0⟩ ⟨0, 0, s⟩ u inv

/-- Both admissible charts supply a unit transverse direction. -/
theorem meridian_frame (u : V3 α) (s inv : α) (hu : dot u u = 1)
    (hs : s ^ 2 = 1) (hi : (1 + s * u.z) * inv = 1) :
    let x := meridian u s inv
    dot x x = 1 ∧ dot u x = 0 := by
  exact transport_frame ⟨0, 1, 0⟩ ⟨0, 0, s⟩ u inv (by unfold dot; grind)
    (by unfold dot; grind) hu (by unfold dot; grind) (by unfold dot; grind)

/-- The two coordinates supplied to `atan2` by `psi`, in cosine-sine order. -/
def swivel (u x direction : V3 α) : Turn α :=
  ⟨dot x direction, dot (u.cross x) direction⟩

/-- Rotating the reference direction by the prescribed swivel recovers both
coordinates, with the sign fixed by the right-handed frame `(x,u×x,u)`. -/
theorem swivel_coordinates (u x : V3 α) (ψ : Turn α)
    (hu : dot u u = 1) (hx : dot x x = 1) (orth : dot u x = 0) :
    swivel u x (rotate u x ψ) = ψ := by
  have ox := (cross_orth u x).2
  have norm := lagrange u x
  have linear (v : V3 α) :
      dot v (rotate u x ψ) = dot v x * ψ.c + dot v (u.cross x) * ψ.s := by
    simp only [rotate, Circle.new, Circle.point, orth]
    simp only [V3.add, V3.sub, V3.smul, V3.zero, dot]
    grind
  have reverse : dot (u.cross x) x = 0 := by simp only [dot] at ox ⊢; grind
  rw [swivel, linear, linear, hx, ox, norm, hu, hx, orth, reverse]
  cases ψ
  simp only [Turn.mk.injEq]
  grind

/-- Conversely, the signed coordinates of a unit elbow reference recover
that direction. The argument applies to either transverse fallback. -/
theorem swivel_reconstruct (u x direction : V3 α) (hu : dot u u = 1) (hx : dot x x = 1)
    (hd : dot direction direction = 1) (orth : dot u x = 0) (perp : dot u direction = 0) :
    (swivel u x direction).unit ∧ rotate u x (swivel u x direction) = direction := by
  have transverse : (u.cross x).smul (dot (u.cross x) direction) =
      ((direction.smul (dot u u * dot x x - dot u x ^ 2)).sub
        (x.smul (dot u u * dot x direction - dot u x * dot u direction))).sub
        (u.smul (dot x x * dot u direction - dot u x * dot x direction)) := by
    simp only [dot, V3.cross]
    lin_ring
  rw [hu, hx, orth, perp] at transverse
  have expand : (x.smul (dot x direction)).add
      ((u.cross x).smul (dot (u.cross x) direction)) = direction := by
    rw [transverse]
    lin_ring
  constructor
  · have projected (v w d : V3 α) :
        dot ((v.smul (dot v d)).add (w.smul (dot w d))) d = dot v d ^ 2 + dot w d ^ 2 := by
      simp only [dot, V3.add, V3.smul]
      grind
    simp only [swivel, Turn.unit, ← projected, expand, hd]
  · apply Eq.trans _ expand
    simp only [rotate, Circle.point, Circle.new, orth, swivel]
    lin_ring

end Liebe.Ik.SevenSrs
