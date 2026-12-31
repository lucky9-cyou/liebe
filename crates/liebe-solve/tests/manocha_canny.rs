//! Compare parameter homotopy with the complete real solution sets of the
//! [Manocha–Canny eigenvalue method](https://doi.org/10.1109/70.326569).
//!
//! `manocha_canny/generate.py` constructs the 24 × 24 companion over the
//! rationals, isolates its real eigenvalues exactly and recovers every joint
//! from 80-digit eigenpairs. The targets are independent of liebe's FK.

use liebe::kinematics::{Chain, Screw};
use liebe::{LieGroup, Se3, So3, Vec3, Vector};
use liebe_solve::ik::General6R;

type JointVector = Vector<f64, 6>;

fn row<const N: usize>(line: &str) -> Vector<f64, N> {
    let mut fields = line.split_whitespace();
    let vector =
        Vector::from_fn(|_| fields.next().expect("missing field").parse().expect("number"));
    assert_eq!(fields.next(), None);
    vector
}

/// Convert standard DH links `Rz(qᵢ) T(aᵢ,0,dᵢ) Rx(αᵢ)` into space screws.
fn arm(a: JointVector, d: JointVector, tan_half_alpha: JointVector) -> Chain<f64, 6> {
    let mut home = Se3::IDENTITY;
    let screws = core::array::from_fn(|i| {
        let axis = home * Screw::revolute(Vec3::unit(2), Vec3::zeros());
        let twist = So3::from_quaternion([1.0, tan_half_alpha[i], 0.0, 0.0]);
        home = home * Se3::new(twist, Vec3::new(a[i], 0.0, d[i]));
        axis
    });
    Chain::new(screws, home)
}

#[test]
fn general_6r_matches_every_manocha_canny_branch() {
    let mut lines = include_str!("manocha_canny/cases.txt").lines();
    for count in (0..=16).step_by(2) {
        let [a, d, tan_half_alpha] = core::array::from_fn(|_| row(lines.next().expect("DH row")));
        let chain = arm(a, d, tan_half_alpha);
        let position = row(lines.next().expect("position"));
        let rotation = So3::from_quaternion(row(lines.next().expect("quaternion")).0);
        let target = Se3::new(rotation, position);
        let reference: Vec<JointVector> =
            lines.by_ref().take_while(|line| !line.is_empty()).map(row).collect();
        assert_eq!(reference.len(), count);
        assert!(reference.windows(2).all(|pair| pair[0][2] < pair[1][2]));

        // Each simple real eigenvalue tan(q₃/2) labels exactly one branch.
        // Pair in that order so a duplicate cannot stand in for a missing root.
        let solver = General6R::new(&chain).expect("six skew revolute axes");
        let mut solutions: Vec<_> = solver.solve(&target).into_iter().collect();
        assert_eq!(solutions.len(), count, "target {target:?}");
        solutions.sort_by(|a, b| a[2].total_cmp(&b[2]));

        // Allow 64 ε at the pose scale for six links and endpoint polishing.
        // The generator verifies ‖J⁻¹‖_F < 16 at every reference solution.
        let pose_tolerance = 64.0 * f64::EPSILON * (1.0 + position.norm());
        let angle_tolerance = 16.0 * pose_tolerance;
        for (q, expected) in solutions.into_iter().zip(reference) {
            let gap = (q - expected).map(|angle| angle.sin().atan2(angle.cos()));
            assert!(gap.norm() < angle_tolerance, "{q:?} vs {expected:?}");
            for joints in [q, expected] {
                let residual = (target.inverse() * chain.forward(&joints)).log();
                assert!(residual.norm() < pose_tolerance, "{joints:?}: {residual:?}");
            }
        }
    }
    assert_eq!(lines.next(), None);
}
