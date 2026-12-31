//! Compare isolated 6R solutions modulo full turns, in any order.

use liebe::Vector;

type Joints = Vector<f64, 6>;

// General6R distinguishes real endpoints at √ε. Allow the continuation
// tests' 1e−7 rad (about 6.7√ε) for two independent angle reconstructions.
pub(super) const ANGLE_TOLERANCE: f64 = 1e-7;

/// Componentwise principal differences, including pairs straddling ±π.
pub(super) fn angle_gap(a: Joints, b: Joints) -> Joints {
    (a - b).map(|d| d.sin().atan2(d.cos()))
}

/// Each branch must occur once on its own side and have one partner on the other.
pub(super) fn assert_same_branches(
    analytic: &[Joints],
    continuation: impl IntoIterator<Item = Joints>,
    same: impl Fn(Joints, Joints) -> bool,
) {
    let roots: Vec<_> = continuation.into_iter().collect();
    assert_eq!(analytic.len(), roots.len(), "analytic {analytic:?}, continuation {roots:?}");
    for (set, other) in [(analytic, roots.as_slice()), (roots.as_slice(), analytic)] {
        for (i, &q) in set.iter().enumerate() {
            assert!(!set[..i].iter().any(|&p| same(p, q)), "duplicate {q:?} in {set:?}");
            let matches = other.iter().filter(|&&p| same(p, q)).count();
            assert_eq!(matches, 1, "expected one partner for {q:?} in {other:?}");
        }
    }
}
