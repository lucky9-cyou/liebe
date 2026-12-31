//! Independent KKT enumeration and degeneracies of the velocity QP.

use liebe::kinematics::differential::qp::{Equalities, Halfspace, QpError, solve, solve_from};
use liebe::{Mat3, Matrix, Vec3, Vector, assert_close};
use proptest::prelude::*;

// For two starts, budget the linear-row residual of each seven-joint solve.
// |xᵢ| ≤ 0.3 and |aᵢ| ≤ 1 give 1 + |b| + Σ |aᵢ xᵢ| ≤ 1 + 2·7·0.3.
const CORNER_ROUNDOFF: f64 = 2.0 * 64.0 * f64::EPSILON * (1.0 + 2.0 * 7.0 * 0.3);

/// Solve the full saddle system for one candidate face, by pivoted Gaussian elimination.
/// No projection, PSD factorization or multiplier sign test is shared with the solver.
fn stationary(h: Mat3<f64>, g: Vec3<f64>, active: &[Halfspace<f64, 3>]) -> Option<Vec3<f64>> {
    let n = 3 + active.len();
    let mut system = [[0.0; 7]; 6];
    for i in 0..3 {
        system[i][..3].copy_from_slice(&h[i]);
        system[i][n] = -g[i];
    }
    for (k, row) in active.iter().enumerate() {
        let a = row.normal();
        for i in 0..3 {
            system[i][3 + k] = a[i];
            system[3 + k][i] = a[i];
        }
        system[3 + k][n] = row.offset();
    }
    for j in 0..n {
        let pivot =
            (j..n).fold(j, |p, i| if system[i][j].abs() > system[p][j].abs() { i } else { p });
        system.swap(j, pivot);
        // At most six pivots on unit-scale rows, with a division and multiply-add per row.
        if system[j][j].abs() <= 32.0 * f64::EPSILON {
            return None;
        }
        let diagonal = system[j][j];
        for k in j..=n {
            system[j][k] /= diagonal;
        }
        for i in 0..n {
            if i != j {
                let factor = system[i][j];
                for k in j..=n {
                    system[i][k] -= factor * system[j][k];
                }
            }
        }
    }
    Some(Vector::from_fn(|i| system[i][n]))
}

fn vector() -> impl Strategy<Value = Vec3<f64>> {
    proptest::array::uniform3(-1.0..=1.0).prop_map(Vector)
}

proptest! {
    #[test]
    fn active_set_matches_every_face_of_a_bounded_polytope(
        rows in proptest::array::uniform3(vector()),
        rank in 0..=3usize,
        g in vector(),
        center in vector(),
        normals in proptest::array::uniform3(vector()),
        margins in proptest::array::uniform3(0.01..=1.0f64),
        with_equality in any::<bool>(),
    ) {
        let h = rows[..rank].iter().fold(Mat3::zeros(), |h, r| h + r.outer(r));
        let lower = center - Vector([0.5; 3]);
        let upper = center + Vector([0.75; 3]);
        let mut halfspaces = Vec::new();
        for (a, margin) in normals.into_iter().zip(margins) {
            halfspaces.push(Halfspace::new(a, a.dot(&center) + margin));
        }
        let normal = Vector([0.25, -1.0, 0.5]);
        let plane = [Halfspace::new(normal, normal.dot(&center))];
        let equations = if with_equality { &plane[..] } else { &[] };
        let answer = solve(&h, &g, &lower, &upper, &halfspaces, equations)?;
        for i in 0..3 {
            halfspaces.push(Halfspace::new(Vector::unit(i), upper[i]));
            halfspaces.push(Halfspace::new(-Vector::unit(i), -lower[i]));
        }
        // The independent saddle solve has ≤ 6 rows. Use the QP row budget
        // 8(n+1)ε, allowing six bits of loss when faces are nearly parallel.
        // At a feasible point |b| ≤ 4 and Σ |aᵢ xᵢ| ≤ 3·1.75.
        let roundoff = 8.0 * 7.0 * f64::EPSILON * 64.0;
        let tolerance = roundoff * (1.0 + 4.0 + 3.0 * 1.75);
        let feasible = |x: Vec3<f64>| {
            halfspaces.iter().all(|row| row.normal().dot(&x) <= row.offset() + tolerance)
                && equations.iter().all(|row| (row.normal().dot(&x) - row.offset()).abs() <= tolerance)
        };
        let cost = |x: Vec3<f64>| 0.5 * x.dot(&(h * x)) + g.dot(&x);
        prop_assert!(feasible(answer.x()));
        prop_assert!((0..3).all(|i| lower[i] <= answer.x()[i] && answer.x()[i] <= upper[i]));
        let mut best = f64::INFINITY;
        for mask in 0..1_usize << halfspaces.len() {
            if mask.count_ones() as usize + equations.len() > 3 {
                continue;
            }
            let mut active = equations.to_vec();
            for (i, &row) in halfspaces.iter().enumerate() {
                if (mask >> i) & 1 != 0 {
                    active.push(row);
                }
            }
            if let Some(x) = stationary(h, g, &active)
                && feasible(x) && cost(x) < best {
                    best = cost(x);
                }
        }
        // The minimizer need not be unique. Each objective has absolute term
        // sum ≤ ½·3²·3·1.75² + 3·1.75 < 48, including all cross terms.
        assert_close!(cost(answer.x()), best, roundoff * (2.0 * 48.0), "at {:?}", answer.x());
    }
}

#[test]
fn stronger_parallel_rows_replace_previous_active_rows() {
    let rows = [
        Halfspace::new(Vector([-1.0, 0.0]), -1.0),
        Halfspace::new(Vector([0.0, -1.0]), -2.0),
        Halfspace::new(Vector([-3.0, 0.0]), -12.0),
        Halfspace::new(Vector([-1.0, 0.0]), -4.0),
        Halfspace::new(Vector([0.0, 0.0]), 0.0),
    ];
    let solution = solve(
        &Matrix::identity(),
        &Vector::zeros(),
        &Vector([f64::NEG_INFINITY; 2]),
        &Vector([f64::INFINITY; 2]),
        &rows,
        &[],
    )
    .unwrap();
    assert_eq!(solution.x(), Vector([4.0, 2.0]));
    assert_eq!(solution.active_count(), 4);
}

#[test]
fn hierarchical_equalities_compress_repeated_and_dependent_rows() {
    let mut fixed = Equalities::<f64, 3>::new();
    for scale in [1e-200, -1.0, 1e200] {
        fixed.insert(Vector([scale, scale, 0.0]), 3.0 * scale).unwrap();
        fixed.insert(Vector([0.0, scale, scale]), 5.0 * scale).unwrap();
        fixed.insert(Vector([scale, 2.0 * scale, scale]), 8.0 * scale).unwrap();
    }
    assert_eq!(fixed.as_slice().len(), 2);
    assert_eq!(fixed.insert(Vector([1.0, 0.0, -1.0]), 0.0), Err(QpError::Infeasible));
    let solution = solve(
        &Matrix::zeros(),
        &Vector([0.0, 0.0, -1.0]),
        &Vector::zeros(),
        &Vector([5.0, 5.0, 3.0]),
        &[],
        fixed.as_slice(),
    )
    .unwrap();
    // Two orthogonalization passes and back substitution with ‖x‖ = √14 < 4.
    assert_close!((solution.x() - Vector([1.0, 2.0, 3.0])).norm(), 0.0, 16.0 * f64::EPSILON * 4.0);
}

#[test]
fn flat_cost_with_linear_descent_needs_a_blocking_constraint() {
    let h = Matrix([[1.0, 1.0], [1.0, 1.0]]);
    let g = Vector([0.0, -1.0]);
    let lo = Vector([f64::NEG_INFINITY; 2]);
    let hi = Vector([f64::INFINITY; 2]);
    assert_eq!(solve(&h, &g, &lo, &hi, &[], &[]), Err(QpError::Unbounded));
    let answer = solve(&h, &g, &lo, &hi, &[Halfspace::new(Vector([-1.0, 1.0]), 2.0)], &[]).unwrap();
    // One Givens rotation to project the step and one to recover x.
    assert_close!((answer.x() - Vector([-0.75, 1.25])).norm(), 0.0, 12.0 * f64::EPSILON);
}

#[test]
fn conflicting_rows_have_no_solution_even_with_redundancy() {
    let lo = Vector([-2.0; 2]);
    let hi = Vector([2.0; 2]);
    let rows = [
        Halfspace::new(Vector([-1.0, 0.0]), -1.0),
        Halfspace::new(Vector([0.0, -1.0]), -1.0),
        Halfspace::new(Vector([1.0, 1.0]), 1.0),
    ];
    for k in 0..=rows.len() {
        let (inequalities, equalities) = rows.split_at(k);
        assert_eq!(
            solve(
                &Matrix::<f64, 2, 2>::identity(),
                &Vector::zeros(),
                &lo,
                &hi,
                inequalities,
                equalities
            ),
            Err(QpError::Infeasible)
        );
    }
    assert_eq!(
        solve(&Matrix::identity(), &Vector::zeros(), &hi, &lo, &[], &[]),
        Err(QpError::Infeasible)
    );
}

#[test]
fn fixed_bounds_do_not_leave_the_active_set() {
    let h = Matrix::<f32, 3, 3>::identity();
    let g = Vector([2.0, -1.0, 3.0]);
    let lo = Vector([1.0, -2.0, -1.0]);
    let hi = Vector([1.0, 2.0, 1.0]);
    let answer = solve(&h, &g, &lo, &hi, &[], &[]).unwrap();
    assert_eq!(answer.x(), Vector([1.0, 1.0, -1.0]));
    assert_eq!(answer.active_count(), 2);
}

#[test]
fn forty_independent_coordinates_have_their_scalar_minima() {
    let h = Matrix::<f64, 40, 40>::identity();
    let g = Vector::from_fn(|i| i as f64 - 20.0);
    let answer = solve(&h, &g, &Vector([-0.5; 40]), &Vector([0.5; 40]), &[], &[]).unwrap();
    assert_eq!(answer.active_count(), 39);
    assert_eq!(
        answer.x(),
        Vector::from_fn(|i| if i < 20 {
            0.5
        } else if i == 20 {
            0.0
        } else {
            -0.5
        })
    );
}

#[test]
fn diagonal_scaling_preserves_small_positive_curvature() {
    let h = Matrix::diagonal(&Vector([1.0, 1e-200]));
    let answer =
        solve(&h, &Vector([0.0, -1e-200]), &Vector([-2.0; 2]), &Vector([2.0; 2]), &[], &[])
            .unwrap();
    assert_eq!(answer.x(), Vector([0.0, 1.0]));
}

#[test]
fn nonfinite_and_indefinite_inputs_are_reported() {
    let h = Matrix::identity();
    let g = Vector::zeros();
    let lo = Vector([-1.0; 2]);
    let hi = Vector([1.0; 2]);
    let invalid = Vector([0.0, f64::NAN]);
    for result in [
        solve(&h, &invalid, &lo, &hi, &[], &[]),
        solve(&h, &g, &invalid, &hi, &[], &[]),
        solve(&h, &g, &lo, &invalid, &[], &[]),
        solve(&h, &g, &lo, &hi, &[Halfspace::new(invalid, 1.0)], &[]),
        solve(&h, &g, &lo, &hi, &[], &[Halfspace::new(Vector::unit(0), f64::NAN)]),
    ] {
        assert_eq!(result, Err(QpError::NonFinite));
    }
    for invalid in [
        Matrix([[0.0, 1.0], [1.0, 0.0]]),
        Matrix([[0.0, 1e-200], [1e-200, 0.0]]),
        Matrix([[1.0, 0.0], [0.0, -1.0]]),
        Matrix([[1.0, 0.1], [0.0, 1.0]]),
    ] {
        assert_eq!(solve(&invalid, &g, &lo, &lo, &[], &[]), Err(QpError::NonConvex));
    }
}

#[test]
fn even_roundoff_size_bound_violations_are_removed() {
    let lo = Vector([f64::EPSILON, -1.0]);
    let hi = Vector([1.0, -f64::EPSILON]);
    let solution = solve(&Matrix::identity(), &Vector::zeros(), &lo, &hi, &[], &[]).unwrap();
    assert_eq!(solution.x(), Vector([lo[0], hi[1]]));
}

#[test]
fn redundant_bound_on_an_implicitly_fixed_coordinate() {
    let equalities = [
        Halfspace::new(Vector([1.0, 2.0, 3.0]), 0.0),
        Halfspace::new(Vector([2.0, -2.0, -3.0]), 0.0),
    ];
    for sign in [-1.0_f64, 1.0] {
        let solution = solve(
            &Matrix::identity(),
            &(Vector([0.0, -3.0, 2.0]) * sign),
            &Vector([-1.0, -5.0, -5.0]),
            &Vector([0.0, 5.0, 5.0]),
            &[],
            &equalities,
        )
        .unwrap();
        // Two row rotations in three coordinates, ‖x‖ = √13 < 4.
        let error = solution.x() - Vector([0.0, 3.0, -2.0]) * sign;
        assert_close!(error.norm(), 0.0, 12.0 * f64::EPSILON * 4.0);
    }
}

#[test]
fn diagonal_step_on_a_rank_one_face_respects_exact_box_endpoints() {
    let row = Vector([-0.08948979562849739, -0.14413356892794074, 0.49238476836607087]);
    let g = Vector([0.7167892588651175, -0.6426382394384871, 0.17484722848634004]);
    let center = Vector([-0.24437006958569776, -0.21525100242496406, 0.0]);
    let lo = center - Vector([0.5; 3]);
    let hi = center + Vector([0.75; 3]);
    let answer = solve(&row.outer(&row), &g, &lo, &hi, &[], &[]).unwrap();
    assert!((0..3).all(|i| lo[i] <= answer.x()[i] && answer.x()[i] <= hi[i]));
}

fn joint_vector() -> impl Strategy<Value = Vector<f64, 7>> {
    proptest::array::uniform7(-1.0..=1.0).prop_map(Vector)
}

proptest! {
    #[test]
    fn seven_joint_program_attains_a_known_kkt_minimum(
        optimum in joint_vector(),
        rows in proptest::array::uniform7(joint_vector()),
        rank in 0..=7usize,
        contacts in proptest::array::uniform3(joint_vector()),
        plane in joint_vector(),
    ) {
        let h = rows[..rank].iter().fold(Matrix::zeros(), |h, r| h + r.outer(r));
        let lower = optimum - Vector([1.0; 7]);
        let mut upper = optimum + Vector([1.0; 7]);
        upper[0] = optimum[0];
        // Build the linear term backwards from stationarity with positive
        // contact and upper-bound multipliers and an unrestricted equality.
        let contact_force = contacts.into_iter().fold(Vector::zeros(), |x, y| x + y);
        let g = -(h * optimum) + plane - contact_force - Vector::unit(0);
        let equalities = [Halfspace::new(plane, plane.dot(&optimum))];
        let constraints = contacts.map(|a| Halfspace::new(a, a.dot(&optimum)));
        let x = solve(&h, &g, &lower, &upper, &constraints, &equalities)?.x();
        prop_assert!((0..7).all(|i| lower[i] <= x[i] && x[i] <= upper[i]));
        // Seven-coordinate row checks use 8(N+1)ε. Allow one more dot
        // product for x − optimum, with |b| ≤ 7 and Σ |aᵢ xᵢ| ≤ 14.
        let tolerance = 2.0 * 64.0 * f64::EPSILON * (1.0 + 7.0 + 14.0);
        prop_assert!(constraints.iter().all(|row| row.normal().dot(&x) <= row.offset() + tolerance));
        assert_close!(plane.dot(&(x - optimum)), 0.0, tolerance);
        let gap = (x - optimum).dot(&((h * (x + optimum)) * 0.5 + g));
        // Four non-box rows have multipliers of unit magnitude. Both
        // seven-term products round. The bounds |Hᵢⱼ| ≤ 7 and |gᵢ| ≤ 54
        // give |(H(x+x*)/2+g)ᵢ| ≤ 128.
        let evaluation = 32.0 * f64::EPSILON * 7.0 * 128.0;
        assert_close!(gap, 0.0, 4.0 * tolerance + evaluation, "KKT objective gap");
    }
}

#[test]
fn active_f32_bound_is_returned_exactly() {
    let h = Matrix([[1.0 + f32::EPSILON.sqrt()]]);
    let lower = Vector([-0.25]);
    let upper = Vector([0.25]);
    for sign in [-1.0, 1.0] {
        let answer = solve(&h, &Vector([-2.0 * sign]), &lower, &upper, &[], &[]).unwrap();
        assert_eq!(answer.active_count(), 1);
        assert_eq!(answer.x(), Vector([0.25 * sign]));
    }
}

#[test]
fn equality_combination_removes_a_linear_null_direction() {
    let lower = Vector([f64::NEG_INFINITY; 3]);
    let upper = Vector([f64::INFINITY; 3]);
    for (b, c) in [(2.0, 3.0), (0.25, 0.125), (1.1, -3.2), (0.12, 0.52)] {
        let equalities =
            [Halfspace::new(Vector([1.0, b, c]), 0.0), Halfspace::new(Vector([2.0, -b, -c]), 0.0)];
        let solution =
            solve(&Matrix::zeros(), &Vector::unit(0), &lower, &upper, &[], &equalities).unwrap();
        assert_eq!(solution.x()[0], 0.0);
    }
}

#[test]
fn exact_corner_from_six_active_velocity_limits_is_feasible() {
    let h = Matrix::<f64, 7, 7>::identity() * (1.0 + f64::EPSILON.sqrt());
    let g = Vector([0.2, 0.5, -0.3, 1.0, 0.4, -0.2, 0.3]);
    let lo = Vector([-0.3; 7]);
    let hi = Vector([0.3; 7]);
    let equalities = [
        Halfspace::new(
            Vector([
                0.677282842540132,
                -0.12528454890489527,
                0.4750181075342141,
                -0.27928798618022793,
                -0.02262247616595134,
                -0.02185365241930405,
                -0.47006211583632174,
            ]),
            0.09840955735717659,
        ),
        Halfspace::new(
            Vector([
                -0.18584346381843705,
                -0.6285403808540766,
                -0.26608952699968197,
                -0.5458608692963793,
                -0.12191684277456566,
                -0.43175385047423565,
                -0.018877701989845043,
            ]),
            -0.6585221377647037,
        ),
        Halfspace::new(
            Vector([
                0.0058026222764601424,
                -0.5428898978384196,
                0.09009849343733235,
                -0.08127784611151248,
                0.20057981756635668,
                0.7676227755004874,
                0.2470547974225124,
            ]),
            0.19114318767724106,
        ),
    ];
    let previous = Vector([0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.2394707524211753]);
    let warm = solve_from(&h, &g, &lo, &hi, &[], &equalities, &previous).unwrap();
    let cold = solve(&h, &g, &lo, &hi, &[], &equalities).unwrap();
    // Recovering coordinates from six stops can amplify row errors. Allow
    // six bits for this fixed set of normalized Jacobian rows.
    assert_close!((cold.x() - warm.x()).norm(), 0.0, 64.0 * CORNER_ROUNDOFF);
}

proptest! {
    #[test]
    fn feasible_corner_remains_feasible_with_independent_equalities(
        normals in proptest::array::uniform3(joint_vector()),
        g in joint_vector(),
    ) {
        let h = Matrix::identity();
        let lo = Vector([-0.3; 7]);
        let hi = Vector([0.3; 7]);
        let previous = Vector([0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.239]);
        let equalities = normals.map(|a| Halfspace::new(a, a.dot(&previous)));
        let warm = solve_from(&h, &g, &lo, &hi, &[], &equalities, &previous)?;
        let cold = solve(&h, &g, &lo, &hi, &[], &equalities)?;
        // Arbitrary normals can be nearly dependent on active box faces.
        // Budget up to nine bits for the change from row to coordinate error.
        assert_close!((cold.x() - warm.x()).norm(), 0.0, 512.0 * CORNER_ROUNDOFF);
    }
}

#[test]
fn a_sharp_box_corner_completes_the_projection() {
    let h = Matrix::<f64, 7, 7>::identity();
    let lo = Vector([-0.3; 7]);
    let hi = Vector([0.3; 7]);
    let previous = Vector([0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.239]);
    let normals = [
        Vector([
            0.32811682402577763,
            0.708504677429466,
            0.5164953987625517,
            0.0,
            -0.8886468061635375,
            0.9304914877899865,
            0.6010357919760116,
        ]),
        Vector([
            -0.8475229890253758,
            0.4083146038820644,
            -0.6843796845322007,
            -0.7333334958831127,
            -0.20060130696748601,
            -0.9567622512305012,
            0.44772396125564307,
        ]),
        Vector([0.0, 0.637615122895327, 0.0, 0.0, 0.0, 0.0, 0.7868693391203198]),
    ];
    let eq = normals.map(|a| Halfspace::new(a, a.dot(&previous)));
    let warm = solve_from(&h, &Vector::zeros(), &lo, &hi, &[], &eq, &previous).unwrap();
    let cold = solve(&h, &Vector::zeros(), &lo, &hi, &[], &eq).unwrap();
    // A sharp corner from the same three-normal family as the property above.
    assert_close!((cold.x() - warm.x()).norm(), 0.0, 512.0 * CORNER_ROUNDOFF);
}

#[test]
fn warm_start_must_already_be_feasible() {
    let h = Matrix::identity();
    let g = Vector([-1.0_f64, -1.0]);
    let lower = Vector::zeros();
    let upper = Vector([2.0; 2]);
    let constraints = [Halfspace::new(Vector([1.0, 1.0]), 1.0)];
    let solve_at = |x| solve_from(&h, &g, &lower, &upper, &constraints, &[], &x);
    assert_eq!(solve_at(Vector([-1.0, 0.0])), Err(QpError::Infeasible));
    assert_eq!(solve_at(Vector([1.0, 1.0])), Err(QpError::Infeasible));
    assert_eq!(solve_at(Vector([f64::NAN, 0.0])), Err(QpError::NonFinite));
    let answer = solve_at(Vector([0.0, 1.0])).unwrap();
    // Projection onto the unit-offset line uses a single two-axis rotation.
    assert_close!((answer.x() - Vector([0.5, 0.5])).norm(), 0.0, 12.0 * f64::EPSILON);
}

#[test]
fn near_dependent_rows_through_a_known_solution_keep_it_feasible() {
    let point = Vector([-1.0_f64, -1.0]);
    let mut fixed = Equalities::new();
    for row in [Vector([1.0, 0.0]), Vector([1.0, 1e-4])] {
        fixed.insert_through(row, &point).unwrap();
    }
    let answer = solve_from(
        &Matrix::identity(),
        &Vector::zeros(),
        &Vector([-2.0; 2]),
        &Vector([2.0; 2]),
        &[],
        fixed.as_slice(),
        &point,
    )
    .unwrap();
    assert_eq!(answer.x(), point);
    assert_eq!(fixed.insert_through(Vector::unit(0), &Vector::zeros()), Err(QpError::Infeasible));
}

#[test]
fn an_independent_large_cost_does_not_pin_a_weak_coordinate_to_a_bound() {
    let h = Matrix::diagonal(&Vector([1.0, 1e-200]));
    let g = Vector([0.0, -1e-200]);
    let lo = Vector([1.0, 0.5]);
    let hi = Vector([1.0, 2.0]);
    let solution = solve(&h, &g, &lo, &hi, &[], &[]).unwrap();
    assert_eq!(solution.x(), Vector([1.0, 1.0]));
}

#[test]
fn the_largest_finite_upper_bound_still_blocks_an_unbounded_ray() {
    let answer =
        solve(&Matrix::zeros(), &Vector([-1.0]), &Vector::zeros(), &Vector([f64::MAX]), &[], &[])
            .unwrap();
    assert_eq!(answer.x(), Vector([f64::MAX]));
}

#[test]
fn a_dependent_row_cannot_block_motion_along_a_face() {
    // The box projection (1, −1, 1) also satisfies both inequalities. Four
    // rows are tight there although their normals have rank three.
    let g = Vector([-6.0_f64, 1.0, -8.0]);
    let rows = [
        Halfspace::new(Vector([-1.0, 1.0, 1.0]), 0.0),
        Halfspace::new(Vector([-1.0, 0.0, 1.0]), 0.0),
    ];
    let upper = Vector([1.0; 3]);
    let solution = solve(&Matrix::identity(), &g, &-upper, &upper, &rows, &[]).unwrap();
    // Three Givens rotations and the final projection onto the box.
    assert_close!((solution.x() - Vector([1.0, -1.0, 1.0])).norm(), 0.0, 16.0 * f64::EPSILON);
    assert_eq!(solution.active_count(), 4);
}

#[test]
fn a_small_coefficient_on_a_free_variable_can_limit_a_ray() {
    let g = Vector([0.0_f32, -1.0]);
    let upper = Vector([f32::INFINITY; 2]);
    let rows = [Halfspace::new(Vector([1.0, 2e-6]), 1e-4)];
    let fixed = [Halfspace::new(Vector::unit(0), 0.0)];
    let solution = solve(&Matrix::zeros(), &g, &-upper, &upper, &rows, &fixed).unwrap();
    assert_eq!(solution.x(), Vector([0.0, 1e-4 / 2e-6]));
}

#[test]
fn a_nearly_flat_face_does_not_cycle_on_a_weak_velocity_limit() {
    // Rank three in four coordinates. After the upper face y = 1 binds,
    // roundoff in the two strong tasks exceeds the weakest task's gradient.
    let tasks = [
        (Vector([2.0_f64, 0.0, 6.0, 3.0]), 5.0, 1.0),
        (Vector([7.0, 1.0, 2.0, 3.0]), 7.0, 1e-15),
        (Vector([-8.0, 8.0, -8.0, 6.0]), -2.0, 1e-8),
    ];
    assert_feasible_minimum(tasks);
}

#[test]
fn two_weakly_coupled_bounds_cannot_alternate_forever() {
    assert_feasible_minimum([
        (Vector([-1.0, 0.0, 4.0, 0.0, -1.0]), -4.0, 1.0),
        (Vector([-3.0, 3.0, 8.0, 0.0, -1.0]), -6.0, 1e-13),
        (Vector([-5.0, 1.0, -8.0, 1.0, -5.0]), 1.0, 1e-8),
        (Vector([-3.0, 2.0, 4.0, -1.0, -2.0]), -3.0, 1e-13),
    ]);
}

fn assert_feasible_minimum<const N: usize, const M: usize>(tasks: [(Vector<f64, N>, f64, f64); M]) {
    let mut h = Matrix::zeros();
    let mut g = Vector::zeros();
    for (row, target, weight) in tasks {
        h += row.outer(&row) * weight;
        g -= row * (weight * target);
    }
    let upper = Vector([1.0; N]);
    let answer = solve(&h, &g, &-upper, &upper, &[], &[]).unwrap();
    let x = answer.x();
    assert!(x.iter().all(|v| v.abs() <= 1.0));
    let cost = tasks
        .into_iter()
        .map(|(row, target, weight)| weight * (row.dot(&x) - target).powi(2))
        .sum::<f64>();
    // A sum of squares has lower bound zero. Use the formation error of the
    // normal equations as an absolute optimality gap.
    assert_close!(cost, 0.0, (N + 1) as f64 * f64::EPSILON * h.max_abs());
}

#[test]
fn a_weak_positive_pivot_can_release_a_bound() {
    let weight = 128.0 * f64::EPSILON;
    let h = Matrix([[1.0, 1.0], [1.0, 1.0 + weight]]);
    let optimum = Vector([1.5, 0.5]);
    let lower = Vector([0.5, -2.0]);
    let upper = Vector([2.0; 2]);
    let answer = solve(&h, &-(h * optimum), &lower, &upper, &[], &[]).unwrap();
    // Powers of two keep even the weak pivot and its right-hand side exact.
    assert_eq!(answer.x(), optimum);
}

#[test]
fn a_tight_row_recovers_a_singleton_from_nearly_parallel_equations() {
    let delta = 1.0 / 256.0;
    let equations = [
        Halfspace::new(Vector([1.0_f64, 1.0 + delta]), 1.0 + 0.5 * delta),
        Halfspace::new(Vector([1.0, 1.0]), 1.0),
    ];
    let g = Vector([1.0, -1.0]);
    let upper = Vector([1.0; 2]);
    let point = Vector([0.5; 2]);
    let rows = [Halfspace::new(Vector::unit(0), 0.5), Halfspace::new(Vector::unit(1), 0.5)];
    for (bound, constraints) in [(upper, &rows[..]), (point, &[][..])] {
        let answer =
            solve(&Matrix::identity(), &g, &-upper, &bound, constraints, &equations).unwrap();
        assert_eq!(answer.x(), point);
        assert_eq!(answer.active_count(), 2);
    }
}

#[test]
fn a_redundant_equation_at_a_narrow_vertex_still_checks_consistency() {
    let delta = 1.0 / 128.0;
    let solve_at = |x| {
        let equations = [
            Halfspace::new(Vector([1.0_f32, 1.0 + delta]), 1.0 + 0.5 * delta),
            Halfspace::new(Vector([1.0, 1.0]), 1.0),
            Halfspace::new(Vector::unit(0), x),
        ];
        let upper = Vector([1.0; 2]);
        solve(&Matrix::identity(), &Vector::zeros(), &-upper, &upper, &[], &equations)
    };
    assert_eq!(solve_at(0.5).unwrap().x(), Vector([0.5; 2]));
    assert_eq!(solve_at(0.625), Err(QpError::Infeasible));
}

#[test]
fn separate_ill_conditioned_blocks_exchange_independent_rows() {
    let delta = 1.0 / 256.0;
    let equations = [
        Halfspace::new(Vector([1.0_f64, 1.0 + delta, 0.0, 0.0]), 1.0 + 0.5 * delta),
        Halfspace::new(Vector([1.0, 1.0, 0.0, 0.0]), 1.0),
        Halfspace::new(Vector([0.0, 0.0, 1.0, 1.0 + delta]), 1.0 + 0.5 * delta),
        Halfspace::new(Vector([0.0, 0.0, 1.0, 1.0]), 1.0),
    ];
    let point = Vector([0.5; 4]);
    let answer =
        solve(&Matrix::identity(), &Vector::zeros(), &-point, &point, &[], &equations).unwrap();
    assert_eq!(answer.x(), point);
}

#[test]
fn a_fixed_pair_is_stable_when_an_unrelated_coordinate_is_free() {
    let delta = 1.0 / 256.0;
    let equations = [
        Halfspace::new(Vector([1.0_f64, 1.0 + delta, 0.0]), 1.0 + 0.5 * delta),
        Halfspace::new(Vector([1.0, 1.0, 0.0]), 1.0),
    ];
    let upper = Vector([1.0; 3]);
    let mut rows = [
        Halfspace::new(Vector::unit(0), 0.5),
        Halfspace::new(Vector::unit(1), 0.5),
        Halfspace::new(Vector::unit(2), 0.5),
        Halfspace::new(-Vector::unit(2), -0.5),
    ];
    for _ in 0..2 {
        let answer =
            solve(&Matrix::identity(), &Vector::zeros(), &-upper, &upper, &rows, &equations)
                .unwrap();
        assert_eq!(answer.x(), Vector([0.5; 3]));
        rows.reverse();
    }
}

#[test]
fn parallel_rows_at_a_singleton_use_the_tightest_bound_first() {
    let delta = 1.0 / 65536.0;
    let equations = [
        Halfspace::new(Vector([1.0_f64, 1.0 + delta]), 1.0 + 0.5 * delta),
        Halfspace::new(Vector([1.0, 1.0]), 1.0),
    ];
    let upper = Vector([1.0; 2]);
    let rows = [Halfspace::new(Vector::unit(1), 0.5 + 1e-12), Halfspace::new(Vector::unit(1), 0.5)];
    let answer =
        solve(&Matrix::identity(), &Vector::zeros(), &-upper, &upper, &rows, &equations).unwrap();
    assert_eq!(answer.x(), Vector([0.5; 2]));
}

#[test]
fn a_small_free_coefficient_can_project_the_origin_to_a_distant_bound() {
    let g = Vector([0.0_f32, -1.0]);
    let upper = Vector([f32::INFINITY; 2]);
    let rows = [Halfspace::new(Vector([1.0, 2e-6]), -1e-4)];
    let fixed = [Halfspace::new(Vector::unit(0), 0.0)];
    let solution = solve(&Matrix::zeros(), &g, &-upper, &upper, &rows, &fixed).unwrap();
    assert_eq!(solution.x(), Vector([0.0, -1e-4 / 2e-6]));
}

#[test]
fn a_coupled_row_at_a_box_corner_leaves_both_stops_exact() {
    let delta = 1.0 / 256.0;
    let point = Vector([0.5_f64; 2]);
    let equations =
        [Vector([1.0, 1.0 + delta]), Vector([1.0, 1.0])].map(|a| Halfspace::new(a, a.dot(&point)));
    let rows = [Halfspace::new(Vector([1.0, -4.0]), -1.5)];
    let answer =
        solve(&Matrix::identity(), &Vector::zeros(), &-point, &point, &rows, &equations).unwrap();
    assert_eq!(answer.x(), point);
}

#[test]
fn a_redundant_row_can_precede_the_last_independent_equation() {
    let delta = 1.0 / 256.0;
    let equations = [
        Halfspace::new(Vector([1.0_f64, 1.0 + delta, 0.0]), 1.0 + 0.5 * delta),
        Halfspace::new(Vector([1.0, 1.0, 0.0]), 1.0),
        Halfspace::new(Vector::unit(0), 0.5),
        Halfspace::new(Vector::unit(2), 0.5),
    ];
    let upper = Vector([1.0; 3]);
    let answer =
        solve(&Matrix::identity(), &Vector::zeros(), &-upper, &upper, &[], &equations).unwrap();
    assert_eq!(answer.x(), Vector([0.5; 3]));
}

#[test]
fn a_weak_rank_one_update_of_a_gram_matrix_preserves_convexity() {
    fn check<S: liebe::Scalar>() {
        let a = Vector([9.0, 6.0, 3.0].map(S::lit));
        let b = Vector([6.0, 10.0, -1.0].map(S::lit));
        let strong = a.outer(&a);
        let weak = b.outer(&b) * (S::lit(32.0) * S::EPSILON);
        let h = strong + weak;
        // These dyadic entries add exactly, so H is positive semidefinite
        // even when interpreted as a matrix of exact binary inputs.
        assert_eq!(h - strong, weak);
        let upper = Vector([S::ONE; 3]);
        let answer = solve(&h, &Vector::zeros(), &-upper, &upper, &[], &[]).unwrap();
        assert_eq!(answer.x(), Vector::zeros());
    }

    check::<f64>();
    check::<f32>();
}

#[test]
fn a_zero_schur_diagonal_cannot_hide_negative_curvature() {
    let mut h = Matrix([[1.0_f64; 3]; 3]);
    h[1][2] += 128.0 * f64::EPSILON;
    h[2][1] = h[1][2];
    // Along (0, 1, −1) the common rank-one contribution cancels.
    let upper = Vector([1.0; 3]);
    assert_eq!(solve(&h, &Vector::zeros(), &-upper, &upper, &[], &[]), Err(QpError::NonConvex));
}

#[test]
fn weak_couplings_can_jointly_expose_a_negative_eigenvalue() {
    let ones = Vector([1.0_f64; 7]);
    let v = Vector([0.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0]);
    let tolerance = 8.0 * 8.0 * f64::EPSILON;
    // Every remaining diagonal is 0.75τ and each coupling is just 1.25τ.
    // Their common eigenvector v nevertheless has eigenvalue −5.5τ.
    let h = ones.outer(&ones)
        + (Matrix::diagonal(&v.map(f64::abs)) * 2.0 - v.outer(&v) * 1.25) * tolerance;
    assert_eq!(solve(&h, &Vector::zeros(), &-ones, &ones, &[], &[]), Err(QpError::NonConvex));
}

#[test]
fn a_target_in_the_weak_gram_range_has_a_finite_minimum() {
    fn check<S: liebe::Scalar>(weight: S) {
        let a = Vector([9.0, 6.0, 3.0].map(S::lit));
        let b = Vector([6.0, 10.0, -1.0].map(S::lit));
        let h = a.outer(&a) + b.outer(&b) * weight;
        let optimum = Vector([S::ONE, -S::ONE, -S::ONE]);
        let upper = Vector([S::lit(f64::INFINITY); 3]);
        let g = -(h * optimum);
        let answer = solve(&h, &g, &-upper, &upper, &[], &[]).unwrap();
        let delta = answer.x() - optimum;
        // The exact gap is a sum of two squares. Compare with three-term
        // normal-equation roundoff, independent of the null-space component.
        let gap = a.dot(&delta).squared() + weight * b.dot(&delta).squared();
        let tolerance = S::lit(4.0) * S::EPSILON * h.max_abs();
        assert_close!(gap.to_f64(), 0.0, tolerance.to_f64());
    }

    check::<f64>(32.0 * f64::EPSILON);
    check::<f32>(32.0 * f32::EPSILON);
    check::<f64>(1.0 / 128.0);
    check::<f32>(1.0 / 512.0);
}

#[test]
fn a_linear_cost_along_the_gram_kernel_is_unbounded() {
    fn check<S: liebe::Scalar>() {
        let a = Vector([9.0, 6.0, 3.0].map(S::lit));
        let b = Vector([6.0, 10.0, -1.0].map(S::lit));
        let h = a.outer(&a) + b.outer(&b) * (S::lit(32.0) * S::EPSILON);
        let kernel = Vector([-4.0, 3.0, 6.0].map(S::lit));
        assert_eq!(h * kernel, Vector::zeros());
        let upper = Vector([S::lit(f64::INFINITY); 3]);
        for i in 0..3 {
            let g = Vector::unit(i);
            assert_ne!(g.dot(&kernel), S::ZERO);
            assert_eq!(solve(&h, &g, &-upper, &upper, &[], &[]), Err(QpError::Unbounded));
        }
    }

    check::<f64>();
    check::<f32>();
}

#[test]
fn a_free_axis_remains_a_descent_ray_when_other_kernel_directions_are_blocked() {
    let a = Vector([1.0, 2.0, 0.0, 2.0, 0.0]);
    let h = a.outer(&a);
    let g = Vector([-2.25, 4.5, -5.0, 2.5, -1.0]);
    let upper = Vector([f64::INFINITY; 5]);
    let inequalities = [
        Halfspace::new(Vector([1.0, -1.0, 1.0, -1.0, 0.0]), -1.5),
        Halfspace::new(Vector([1.0, 0.0, -1.0, 0.0, 0.0]), 0.0),
        Halfspace::new(Vector([-1.0, -1.0, 0.0, -1.0, 0.0]), 0.75),
        Halfspace::new(Vector([0.0, 0.0, 1.0, 1.0, -1.0]), 0.0),
    ];
    // From any feasible point, +e₅ costs −1 per unit without tightening a row.
    assert_eq!(solve(&h, &g, &-upper, &upper, &inequalities, &[]), Err(QpError::Unbounded));
}

#[test]
fn a_descent_axis_does_not_certify_an_infeasible_program() {
    let g = Vector([0.0, 1.0]);
    let upper = Vector([f64::INFINITY; 2]);
    let inequalities =
        [Halfspace::new(Vector::unit(0), -1.0), Halfspace::new(-Vector::unit(0), 0.0)];
    assert_eq!(
        solve(&Matrix::zeros(), &g, &-upper, &upper, &inequalities, &[]),
        Err(QpError::Infeasible)
    );
}

#[test]
fn two_tight_bounds_count_once_and_each_tight_halfspace_counts_separately() {
    let lower = Vector([0.0_f64]);
    let upper = Vector([f64::EPSILON]);
    let rows = [Halfspace::new(Vector::unit(0), 0.0); 2];
    let answer = solve(&Matrix::identity(), &Vector::zeros(), &lower, &upper, &rows, &[]).unwrap();
    assert_eq!(answer.active_count(), 3);
}

#[test]
fn a_tangential_limit_cannot_stop_an_oblique_ray() {
    let a = Vector([1.0, 0.0, 1.0]);
    let h = a.outer(&a);
    let g = Vector([-3.75, 7.0, -5.75]);
    let upper = Vector([f64::INFINITY; 3]);
    let inequalities = [
        Halfspace::new(Vector([1.0, -1.0, 1.0]), 1.25),
        Halfspace::new(Vector::unit(1), -0.5),
        Halfspace::new(Vector([1.0, -1.0, -1.0]), 0.25),
    ];
    // (0, −½, ¼) + t (−1, 0, 1) is feasible for t ≥ 0 and costs −2 per unit.
    for scale in [1.0, 1e-200, 1e200] {
        let rows =
            inequalities.map(|row| Halfspace::new(row.normal() * scale, row.offset() * scale));
        assert_eq!(
            solve(&(h * scale), &(g * scale), &-upper, &upper, &rows, &[]),
            Err(QpError::Unbounded)
        );
    }
}

#[test]
fn a_small_component_of_an_oblique_ray_can_hit_a_bound() {
    let a = Vector([1.0, 1.0, -1.0]);
    let h = a.outer(&a);
    let upper = Vector([f64::INFINITY; 3]);
    for p in 44..=52 {
        let delta = 2.0_f64.powi(-p);
        let g = Vector([0.0, -delta * delta, 0.0]);
        let fixed = [Halfspace::new(Vector([1.0, 1.0 + delta, 1.0]), 0.0)];
        // Every kernel direction on this plane has d_z = −δ d_y / 2.
        // Negative cost slope therefore requires moving towards the lower stop.
        let mut lower = -upper;
        lower[2] = -0.5 * delta;
        let answer = solve(&h, &g, &lower, &upper, &[], &fixed).unwrap();
        assert_eq!(answer.x()[2], lower[2]);
    }
}

#[test]
fn a_bound_on_one_kernel_direction_leaves_another_oblique_descent() {
    let a = Vector([1.0, -1.0, -1.0, -3.0]);
    let h = a.outer(&a);
    let g = Vector([0.0, 2.0, 2.0, 3.0]);
    let upper = Vector([f64::INFINITY; 4]);
    let mut lower = -upper;
    lower[3] = -1.0;
    let inequalities = [Halfspace::new(Vector([-1.0, 1.0, -1.0, 3.0]), 0.0)];
    // From the origin, (1, −2, 0, 1) stays on the plane and costs −1 per unit.
    assert_eq!(solve(&h, &g, &lower, &upper, &inequalities, &[]), Err(QpError::Unbounded));
}
