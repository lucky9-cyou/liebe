import LiebeProofs.Diff.Rot

/-! # Closest core points for spheres and capsules

A supporting plane at each core certifies global minimality without solving for
the closest segment parameters. For fixed witnesses the signed distance rate
is the relative normal velocity. At a feature change or a coincident pair this
selects a contact convention and does not prove differentiability. -/

namespace Liebe.Proximity

open Lie
open Rot (dot)

variable {α : Type} [Lean.Grind.CommRing α]

structure Segment (α : Type) where
  p : V3 α
  q : V3 α

def Segment.point (a : Segment α) (t : α) : V3 α :=
  (a.p.smul (1 - t)).add (a.q.smul t)

/-- Both endpoints lie on the nonnegative side of the plane through w. -/
def Segment.supports (a : Segment Rat) (w n : V3 Rat) : Bool :=
  0 ≤ dot n (a.p.sub w) && 0 ≤ dot n (a.q.sub w)

theorem support_segment (a : Segment Rat) (w n : V3 Rat) (t : Rat)
    (h : a.supports w n = true) (ht : 0 ≤ t ∧ t ≤ 1) :
    0 ≤ dot n ((a.point t).sub w) := by
  simp only [Segment.supports, Bool.and_eq_true, decide_eq_true_eq] at h
  have affine : dot n ((a.point t).sub w) =
      (1 - t) * dot n (a.p.sub w) + t * dot n (a.q.sub w) := by
    simp only [Segment.point, dot, V3.add, V3.sub, V3.smul]; grind
  rw [affine]
  exact Rat.add_nonneg (Rat.mul_nonneg ((Rat.le_iff_sub_nonneg _ _).mp ht.2) h.1)
    (Rat.mul_nonneg ht.1 h.2)

private theorem norm_nonneg (v : V3 Rat) : 0 ≤ dot v v := by
  have sq (x : Rat) : 0 ≤ x * x := by
    rcases Rat.nonneg_total x with h | h
    · exact Rat.mul_nonneg h h
    · have := Rat.mul_nonneg h h
      grind
  exact Rat.add_nonneg (Rat.add_nonneg (sq v.x) (sq v.y)) (sq v.z)

/-- If witnesses ca, cb with cb − ca = d n support the two cores, every pair of
points on the cores is at least d apart. The oracle checks membership separately. -/
theorem closest_cores (a b : Segment Rat) (ca cb n : V3 Rat) (d s t : Rat)
    (ha : a.supports ca n.neg = true) (hb : b.supports cb n = true)
    (hn : dot n n = 1) (hd : 0 ≤ d) (hgap : cb.sub ca = n.smul d)
    (hs : 0 ≤ s ∧ s ≤ 1) (ht : 0 ≤ t ∧ t ≤ 1) :
    let gap := (b.point t).sub (a.point s)
    d * d ≤ dot gap gap := by
  intro gap
  let δ := gap.sub (cb.sub ca)
  have nonneg : 0 ≤ dot n δ := by
    have projection : dot n δ =
        dot n.neg ((a.point s).sub ca) + dot n ((b.point t).sub cb) := by
      simp only [δ, gap, dot, V3.neg, V3.sub]; grind
    rw [projection]
    exact Rat.add_nonneg (support_segment _ _ _ s ha hs) (support_segment _ _ _ t hb ht)
  have split : gap = (n.smul d).add δ := by
    rw [← hgap]; unfold δ; lin_ring
  have expand : dot gap gap - d * d = (d + d) * dot n δ + dot δ δ := by
    rw [split]
    simp only [V3.add, V3.smul, dot] at hn ⊢
    grind
  rw [Rat.le_iff_sub_nonneg, expand]
  exact Rat.add_nonneg (Rat.mul_nonneg (Rat.add_nonneg hd hd) nonneg) (norm_nonneg δ)

structure Contact (α : Type) where
  distance : α
  pointA : V3 α
  pointB : V3 α

def contact (ca cb n : V3 α) (d ra rb : α) : Contact α :=
  ⟨d - ra - rb, ca.add (n.smul ra), cb.sub (n.smul rb)⟩

/-- Surface witnesses satisfy `p_b − p_a = distance · n` even in penetration. -/
theorem signed_gap (ca cb n : V3 α) (d ra rb : α) (hgap : cb.sub ca = n.smul d) :
    let c := contact ca cb n d ra rb
    c.pointB.sub c.pointA = n.smul c.distance := by
  simp only [contact]
  have step : (cb.sub (n.smul rb)).sub (ca.add (n.smul ra)) =
      (cb.sub ca).sub (n.smul (ra + rb)) := by lin_ring
  rw [step, hgap]; lin_ring

/-- To first order, a core gap d n changing at velocity u has squared length
`d² + 2 ε d (n·u)`. This identifies the distance derivative when d is nonzero. -/
theorem gap_rate (n u : V3 α) (d ε : α) (hn : dot n n = 1) (hε : ε * ε = 0) :
    let gap := (n.smul d).add (u.smul ε)
    dot gap gap = d * d + 2 * ε * d * dot n u := by
  simp only [V3.add, V3.smul, dot] at hn ⊢
  grind

/-- Body wrench at the local core witness y under a world normal n. -/
def gradient (r : M3 α) (y n : V3 α) : V3 α × V3 α :=
  let f := r.transpose.app n
  (f, y.cross f)

/-- The work of the body wrench equals the point's normal velocity. -/
theorem normal_velocity (r : M3 α) (y n v ω : V3 α) :
    let g := gradient r y n
    dot g.1 v + dot g.2 ω = dot n (r.app (v.add (ω.cross y))) := by
  simp only [gradient, dot]; lin_ring

/-- Shifting a core witness along the normal by the radius leaves its wrench unchanged. -/
theorem radius_independent (r : M3 α) (y n : V3 α) (radius : α) :
    gradient r (y.add ((r.transpose.app n).smul radius)) n = gradient r y n := by
  simp only [gradient, Prod.mk.injEq, true_and]
  lin_ring

end Liebe.Proximity
