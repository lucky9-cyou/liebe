# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Before 1.0, a minor version bump may contain breaking changes.

## [Unreleased]

### Added

- Lean bounds the tail of each `sim3_w` coefficient for every finite continuation, including at zero rotation. The oracle checks the contraction hypothesis on all 19 inputs.
- CI checks the transitive axiom dependencies of Lean theorems and rejects project axioms.
- Exact checks cover the conditioning assumptions of near-half-turn similarity fixtures and the bit budgets for exact single-precision PGA and CGA comparisons.
- Lean two-link spatial dynamics fixtures exercise inverse and forward dynamics, the composite mass matrix and inverse dynamics derivatives.
- Lean spline matrices provide independent values, body velocities, accelerations and control Jacobians for replay in both precisions.
- Lean contact fixtures check signed distance, witness geometry and pose derivatives in both precisions.
- Replay SO(3) exp and log directly and compare 6D and 9D rotations close to degenerate inputs in both precisions.
- The rational oracle exercises closed trigonometric branches, negative-x atan2 and intermediate motor half angles. Series checks use independent enclosures.
- Lean relates the similarity and extended-pose oracle to matrix exponentials and formalizes the rotation, half-turn and twist conventions used by the fixtures.
- Lean connects both angular Jacobian inverse compositions to the identity in the rational series limit when θ² = ω·ω ≤ 12.
- Lean proves convergence of the inverse-Jacobian coefficient γ for rational θ with θ² ≤ 12, using a Cauchy product and nonvanishing denominator.
- Lean verifies coefficient identities at every order, constructs limits of rational sequences and relates the angular Jacobian series to its trigonometric coefficients.
- Lean identities for LM model reduction, Nielsen updates, augmented gradients, robust losses and the exact-measurement Shonan certificate, with independent Rust checks.
- Lean IK identities and rational examples cover polynomial roots, SP5/SP6 contacts, a skew seven-axis arm and the ordered brackets of closed-chain drift.
- New `differential_ik`, `seven_srs` and `inekf` examples demonstrate task priority, swivel selection and invariant filtering. The rotation example uses the public operations throughout.
- Python regressions check all plane and line coefficients, reject a zero quaternion in rotation comparisons and cover negative strides.
- Compare weighted Karcher means against a Newton solve on the unit quaternion sphere.
- An independent matrix exponential reference checks the coupled rigid-body RK-MK4 step with an off-center spring.
- Paired NEES checks compare the invariant and ordinary filters with identical measurements across multiple seeds.
- An independent reference checks lower-priority optimality in hierarchical IK in addition to preserving higher priorities.
- `liebe_core::numeric::Distance` and `assert_close!` share componentwise comparisons between crates, including borrowed temporaries and nonfinite input tests.
- CI runs `cargo test -p liebe-solve --no-default-features`. Frozen reference bits check the actual serial and parallel multistart paths.
- Two scalar pin regressions check ALM's five-iteration budget and signed multiplier against the analytic solution.
- `So3::normalized` and `Sim3::normalized` restore a unit rotor. Python exposes `so3.normalize` and `sim3.normalize`. Coefficient order remains `[w, x, y, z]`.
- Use `linalg::Cholesky` and `linalg::PivotedLdlt` for fixed-size systems. Filtering, kinematics and dynamics share these factorizations.
- Use `Mat3::solve` and `Mat3::try_inverse` for scaled three-dimensional systems. Both report numerical singularity through `None`.
- Add `Vector::concat`, `to_column`, `Matrix::set_column`, `Vec3::any_perpendicular` and scalar rounding and ordering. Custom `Tangent` implementations now supply `Coordinates`, `coordinates` and `from_coordinates`.
- `linalg::compensated_dot` exposes fixed-size compensated products for residuals with cancellation, including a worked example and range limits.
- Python `liebe.ik` solves weighted or constrained IK on chains and trees with joint intervals, priors, clearance, analytic seeds, general 6R solutions and multistart diagnostics.
- Python `liebe.fit` fits Lie group and split SE(3) trajectories to asynchronous pose, position, velocity and inertial samples with robust losses and smoothing.
- Python `liebe.kinematics` exposes chains, trees, Jacobians, damped IK, the six geometric subproblems and analytic six- and seven-axis models.
- Python `liebe.spline` evaluates cumulative Lie group and split SE(3) splines in the control dtype with batched values and derivatives.
- Python `liebe.frames.FrameTree` stores named transforms, updates edges and transforms point batches between connected frames. IDs are tree-local integers and poses use float64.
- Optional `nalgebra` and `glam` features add checked conversions for all four Lie groups and allocation-free vector and matrix conversions. Quaternion storage order is handled explicitly.
- Optional `serde` support preserves fixed-size geometry and static frame names without allocation. Encoding and decoding validate invariants. Rigid poses enforce the absolute Study tolerance. Raw PGA motors preserve finite nonzero coefficients. Generic framed payloads use their own codecs.
- The optional `mjcf` feature imports fixed-base trees with compound hinge and slide joints, reference poses, limits and explicit inertias. Unsupported default classes and geometry-derived inertia return a model error.
- The optional `urdf` feature imports fixed-base robot trees with named frames, joint limits and inertias. Fixed links contribute their inertia to the nearest moving body or base. Geometry is skipped.
- The invariant filter accepts leg kinematics with encoder noise. `Stance` tracks one unknown stationary contact through touchdown and lift-off, including its cross-covariance with the base.
- `Pinhole` and `Reprojection` support radial and tangential distortion, typed camera poses, analytic derivatives and joint fitting of poses, points and intrinsics.
- `HandEye` initializes AX=XB and AX=YB from synchronized measurements. It reports degenerate inputs and refines either equation with an analytic `HandEyeFactor` and Levenberg–Marquardt.
- The optional `clarabel` feature adds `ik::global::GlobalIk` for serial chains with finite joint limits. It brackets the minimum weighted chordal pose distance and can replay the bounds without rerunning the cone solver.
- `global::SeSync` solves weighted SE(3) pose graphs and reports a verifiable dual lower bound and cost gap. It shares a scale-aware negative-curvature search with Shonan.
- The multibody tests replay 541 reference components generated by Pinocchio 3.9.0 on a branched tree with local loads. The comparison covers both precisions and both base models, including fixed-base RNEA derivatives.
- `GeneralizedAlpha` integrates fixed and floating trees with time-dependent feedback loads and adjustable high-frequency damping. Failed steps preserve the last accepted state.
- `FloatingBase` adds one moving body shared by all roots, body Jacobians, mass matrices, inverse and forward dynamics, centroidal momentum and energy. The forward solve checks numerical rank in linear time.
- `SevenOffset` solves seven-axis arms with an offset wrist at a prescribed seventh joint angle. It supports strict joint limits and returns representative solutions at singularities.
- The 6R analytic solvers now handle skew elbows with a spherical wrist through SP5 and offset wrists after three parallel axes through SP6. The PUMA and UR shortcuts remain available.
- Lean now proves the nondegenerate `Rot6D` directional derivative and pullback. The original proof covered the forward frame. Rust checks six gradient components per case in both precisions.
- Lean verifies the weighted sum for every finite Jacobian truncation, both extended-pose projections and block inverse identities given the diagonal inverses.
- `ReusableLinearSolver::factorize` lets the dense, sparse and faer backends solve multiple right-hand sides from one factorization. Sparse solvers reject mismatched patterns, and faer rejects non-finite shifted diagonals.
- `General6R` now has an independent Manocha–Canny regression suite covering nine arms and every even real solution count from zero to sixteen.
- The Lean oracle checks `ad` for SO(3), SE(3) and Sim(3), plus both Sim(3) exponential and logarithm maps in isolation. Twelve repeated SO(3) inputs now exercise additional axes and branch boundaries.
- Fixed-base RNEA now computes joint torques and their position, velocity and acceleration Jacobians. The allocation-free method also supports external link wrenches.
- The README includes a tested tool-to-plane example, a frame mismatch caught at compile time and comparisons against nalgebra and glam.
- The guide now includes 13 tested Rust examples. The reference documents cover the new solvers, numerical conventions and reproducible performance measurements.
- `estimation::InEkf` propagates a bias-corrected IMU and accepts absolute position fixes using a fixed-size, right-invariant covariance on `Se23`.
- `Se23` represents attitude, velocity and position with tangent order `[v; p; ω]`. Lean checks the two SE(3) projections and adjoint. Twelve new rational fixtures cover the extended pose in both precisions.
- `ik::closed` assembles constrained mechanisms from ball joints, rods and welds. It provides forward and inverse kinematics, projected Jacobians and constrained multibody dynamics.
- `SevenSrs` solves shoulder–elbow–wrist chains at a prescribed arm angle and computes feasible angle intervals under joint limits. Offset wrists and coincident shoulder and wrist centers are outside this solver’s scope.
- `solve_hierarchy` preserves each priority level’s achieved task velocities while solving lower priorities under the same safety limits.
- `kinematics::differential` solves velocity IK with up to 40 joints, per-task diagnostics and hard bounds. Its fixed-size active-set QP works without heap allocation or `std`.
- `Constraint`, `Problem::add_constraint` and `AugmentedLagrangian` enforce equality constraints. IK exposes `constraint` and `solve_constrained` for closed grasps and other exact tasks.
- `Goal::relative` controls the transform between two links. Shared ancestors cancel in the body Jacobian, including two arms on a moving base.
- `Goal::axis`, `look_at`, `on_line` and `on_plane` constrain selected degrees of freedom. Angular residuals measure the projected cross product in radians, including an explicit turn at opposite directions.

### Changed

- Refreshed rotation, batch, sparse solver and controller benchmarks. The UR5 tables compare serial and four-thread multistart on identical targets and seeds.
- The proof guide distinguishes formal series identities, convergence hypotheses and finite replay budgets for reflections, splines and two-link dynamics.
- Parry conversions now state their result type. `to_parry` → `parry_pose`, `from_parry` → `vec3_from_parry` and `pose_from_parry` → `se3_from_parry`.
- Guide and crate examples use `assert_close!` with the IK translation tolerance or a rounding budget in units of machine epsilon.
- `GoalResidual.translation`, `rotation` and `distance` → read-only methods. Python keeps its attributes. Test the sign of distances for overlapping spheres.
- Lean replay coverage now identifies the API as well as the case, precision and field. Only successful comparisons can register a result. CI mutates replay data to check the gate.
- The spline tests now diagnose stale unused-code expectations in the shared fixture loader.
- Document numerical thresholds for homotopy, arm recovery, Shonan, DLS and inertia validation. Clarify Python naming and docs.rs configuration.
- `Eigenpair.value`, `vector` and `residual` → read-only methods. The vector is borrowed and the result is marked `must_use`.
- `LmSummary` and `AlmSummary` fields → same-named read-only methods. Python attributes are unchanged.
- Core geometry and series tests track their numerical budgets. Separate extended-pose inverse, identity, velocity and position properties.
- Motion, model and spline tests give scale and truncation budgets for dynamics, finite differences and interpolation.
- Analytic IK tests derive separate angle and pose error budgets and check precise structure errors on seven-axis chains.
- Python tests use explicit precision and scale budgets, including arrays crossing the documented parallel threshold.
- Closed-loop tests compare accelerations with a reduced Lagrangian and reactions with independent pin forces and moments.
- Kinematics, proximity and active-set tests now record error budgets in terms of precision, problem scale and arithmetic depth.
- Time seeded and multistart IK in a Criterion bench. Correctness tests check the success of each seeded target independently.
- Pass `qp::Halfspace::new(a, b)` to `solve`, `solve_from` and `DifferentialIk::inequalities`. Equalities use the boundary of each halfspace.
- `DifferentialIk::solve_hierarchy` accepts an array of levels and returns a velocity and `Report`. Bounded motion uses separate lower and upper stopping speeds.
- `IkSolution` exposes `q()`, `summary()` and `residuals()` by reference. `into_q()` moves out the joint vector. Python properties are unchanged.
- `AlmOptions.penalty_growth` configures the increase in penalty between outer iterations in Rust and Python. It defaults to ten.
- `Tree::set_limits` returns a checked result. Tree kinematics now visits each body column and reads the corresponding joint position in one callback.
- IK solves share an immutable tree and compute the position and derivative of each reflected coordinate together.
- `ClosedDynamics::forward_dynamics` takes a mutable receiver for workspace reuse. Fixed-size constrained steps no longer allocate after construction.
- Read `ShonanSolution`, `Level` and `Certificate` through same-named accessors. Rotations and levels are borrowed slices.
- `SevenSrs` and `SevenOffset` joint solutions `[S; 7]` → `Vector<S, 7>`. `feasible_psi` now returns `Intervals` of `Interval` values and hides storage capacity.
- The generated conformal algebra kernel now passes the same Clippy rules as handwritten code.
- Scalar constants now specify Sim3 translation and Jacobian series lengths without relying on storage size.
- `Vec3Batch::rotate(&r)` → `rotate(r)` and `transform(&m)` → `transform(m)`. All coordinate batches use the same collection logic.
- Multibody kinematics, momentum and acceleration share one placement composition and articulated inertia transform.
- Split spline linearizations share a single first-control index between their angular and translational parts.
- Spline samples, weights, segment times and linearizations, `Centroidal` and `Step` fields → same-named accessors. `Knots::midpoints` yields local quadrature coordinates.
- `MeanReport` and `Svd3` fields → same-named accessors to preserve iteration and factorization consistency.
- Closure projection now distinguishes redundant directions from a singular choice of actuators. Weld validation reads the pose directly.
- `Equation` and `ConstrainedAcceleration` fields → `residual()`, `jacobian()`, `acceleration()` and `reaction()`.
- `Kinematics`, `IkReport` and `Contact` fields → same-named accessors. Build contacts through `Contact::try_new`, which checks finite witnesses and a unit normal.
- `Rot6D(v)` → `Rot6D::from_vector(v)`, `Rot9D(m)` → `Rot9D::from_matrix(&m)` and `.0` → `input()`. Use `InverseDepth::new` or `try_from_point` and read `bearing()` and `rho()`.
- `Framed` and `DynTransform` fields → `frame()`, `dst()`, `src()`, `get()` and `into_inner()`. `FrameTree::tag` checks dynamic indices within one tree.
- Reference tests now name the operation and precision they verify and share the same maximum-distance assertion.
- Python `pga.rotation` → `pga.quaternion`, `pga.exp(twist=…)` → `xi=…` and line argument `line` → `plucker`. Native and public keyword names match.
- `ClosedChain::forward` and `forward_with` → `assemble` and `assemble_with`. Pass driven joints by array value. `Response` → `ConstrainedAcceleration`.
- Differential `Linearization` → `TaskLinearization`, `Loads::wrench` → `load` and `Goal.look_at(target_point=…)` → `target=…`.
- Rust and Python `IkSolution.errors` → `residuals`, `worst_error` → `worst_residual`, differential `task_errors` → `task_residuals` and fit `Pose::error` → `unweighted_residual`.
- Batch `Transform` → `Affine` with named linear and translation components. `Lanes::lt` and `Lanes::eq` → `less_than` and `equals`.
- `DynTransform::try_apply` → `try_mul`. Disconnection errors now list the destination before the source.
- `Plane::from_parts` → `from_normal`, `Point::from_parts` → `from_homogeneous`, `Screw::from_parts` → `new`. For raw motors use `Motor::from_array` in place of `Motor::from_parts`.
- Analytic arms and General6R use `Screw::revolute_axis`. Regression tests reject scaled axes and nonzero pitch.
- The `rayon` feature controls both multistart and homotopy. Disable it to run all start paths serially.
- The Se₂(3) adjoint test uses the shared central difference operator. Higher-order checks retain their specialized stencils.
- `kinematics::task` shares pose, orientation and position residuals and point Jacobians across differential IK, contact and optimization.
- Scalar and batched motor actions now use one quaternion hemisphere rule and one translation formula.
- Share coordinate conversions between splines and fitting. Zero-iteration mean estimates now report an infinite last step.
- Analytic IK regression tests now match periodic joint solutions one to one.
- The optional `clarabel` feature now uses a private SOCP kernel adapted from Clarabel.rs 0.11.1. It uses structured QR for nearly parallel joints and needs no external solver crate. The independent bound verifier is unchanged.
- Imported models index joint names for binary search. Duplicate-name diagnostics now run after import and joint IDs keep their original order.
- Shonan and `RotationGraph::refine` reuse a graph preconditioner and normalize trust-region arithmetic by edge weight. Complete `ShonanOptions` literals need `precondition` (true by default). `Level.inner_iterations` reports the work per rank.
- `So3Batch::exp` now uses explicit SIMD chunks with scalar trigonometric functions. Throughput improved by 1.19–1.39× on the measured workloads with bitwise agreement.
- The rotation benchmarks isolate stack copies in native Jacobian timings. Both input conventions are available to reproduce the difference without changing the math kernels.
- `SparseLdlt` now orders blocks by minimum scalar degree. `SparseLdlt::natural_order()` keeps insertion order. Assembly, damping and solutions stay in the original coordinates.
- CI now checks freshly generated fixtures against the complete directory and reports missing Rust comparisons by precision, category, case and output field.
- The SIMD build lets the compiler choose vector width for `Vec3Batch::transform_each`. This improves native throughput on Zen 5 while keeping scalar rounding.
- `IkProblem` now supports parallel multistart through the default `rayon` feature. Disabling default features retains serial execution. Start elements must be `Send` and distance queries must be `Send + Sync`.

### Fixed

- Seven-axis IK searches for representable interior turns when the nearest equivalent joint angle misses the phase budget. Regress widening the first-joint interval.
- Correct the look-at derivative near antipodal directions. Lean direction fixtures check the axis and look-at tasks. Separate f32 and f64 tests check the sphere logarithm near and at antipodes.
- Projection handles a subnormal slide coefficient on a very short rod. Test the exact tangent projector against zero and unit blocks.
- DLS applies relative tolerances without requiring the unscaled target or joint norm to fit. Regress zero and subnormal tolerances at large finite coordinates.
- Scale extreme Lanczos starts before normalization. Regression tests check unit vectors, Ritz values and residuals over the full exponent range.
- LM tests accepted and undamped step lengths with a scaled norm. Regression cases cover underflow and overflow in both precisions.
- `linalg::scaled_norm` handles replayable iterators. Velocity IK now scales an entire residual group once, retaining tiny components across tasks and levels.
- `valid_joint_limits` now rejects `[+∞,+∞]` and `[−∞,−∞]` consistently. Regression tests cover one-sided bounds, fixed joints and failed updates.
- `SplitSegment::weighted_position([S; 4])` → `position`, `linear_velocity`, `linear_acceleration` with `&Weights`, or `weighted_position(Vector<S, 4>)` for arbitrary coefficients. Derivative weights expand on demand. Static paths stay still in IMU fitting.
- CGA joins and meets share the compensated PGA line construction. Regress cancellation in both coordinate conventions.
- Build line coordinates from compensated minors in Rust and Python so nearly collinear points and directions survive validation. Clarify Study normalization.
- DLS and `So3::angle` preserve tiny and large representable errors. Test convergence and progress at zero tolerance through Rust and Python.
- Closed-chain projections retain rotation constraints shared by very short rods. Tests cover coupled slides and subnormal angular differences.
- Recheck small LM steps at rank-deficient optima without declaring a damped step stationary.
- Wrench transforms use the rotated force in the moment arm term. Tests include a distant origin and half-turns.
- A tiny damped LM step no longer suffices for convergence when a stiff residual masks motion along an equality constraint.
- Rot6D and Rot9D preserve orientation at subnormal and near-maximum input scales. The gradient cap keeps its original units.
- `Mat3` solves and inverses retain representable subnormal components across extreme row scales and strong cancellation.
- `Vector::normalized` and screw constructors preserve finite directions whose squared norms overflow or underflow.
- PGA points retain extreme homogeneous weights during conversion. Handle `PointError::Unrepresentable` when converting a point that cannot fit the CGA representation.
- Capsule queries retain short segments under common translations. Regressions cover missed penetration, tiny separation normals and large finite lengths.
- IK reports preserve unweighted pose and partial-goal distances at extreme scales, including tiny weld gaps.
- A short rod no longer suppresses an independent constraint on a longer rod. Projection tests include mixed prismatic and rotary joints.
- Parry contacts remain valid after long rotation products. A repeated-rotation regression checks both the normal and the separation.
- A diagonal recession ray no longer produces an enormous finite minimizer. Tiny genuine slopes remain active.
- Very large plane offsets and subnormal look-at targets retain finite distances and translation Jacobians when the final result fits.
- LGVI preserves small angular impulses on bodies with subnormal inertia, even if one component of the applied torque cannot be rescaled.
- Registration and means accept finite weights whose sum would overflow. Convergence reports keep representable step lengths for very large translations.
- ALM computes its curvature ratio without overflowing either trace. A 32-variable regression keeps a finite penalty near the upper scalar limit.
- Hierarchical least squares no longer reports an unbounded direction when cancelling rows leave a rounding residual.
- `Mat3::solve` and Sim3 inverse blocks retain small minors near rank one. Regressions include gaps just above the determinant threshold.
- General6R now returns the documented positive representative of an exact half-turn.
- General6R keeps its start paths and fold solutions when a chain is expressed in different length units.
- Sim3 inverse Jacobians near a full turn and rigid bodies at extreme scales use the shared three-dimensional solver. A failed LGVI Newton solve retains its input state.
- `S2::boxminus` returns a half-turn for oblique antipodes and retains the approach direction at subnormal offsets.
- Complex reciprocals, division and pivot selection now preserve finite solutions even when squaring magnitudes would overflow or underflow.
- An additional pair of phase detours restores a missing General6R start path in a seeded arm regression.
- General6R retries unresolved paths on the reversed chain and removes duplicate splits near a triple root.
- Single-precision General6R chains track complex paths in double precision and return checked single-precision angles.
- General6R separates resolvable real roots near a simple fold and avoids splitting an unresolved double root.
- ALM scales its initial penalty with the ratio of objective to constraint curvature. Stiff-goal regressions cover fixed columns, robust losses and Python IK.
- An equality-only first solve checks closure directly at dead center. Four-bar tests cover the singular position and nearby configurations.
- Closed-chain assembly accepts solver options and measures position closure in local mechanism units. Regressions span ten orders of magnitude in linkage scale.
- Subnormal covariance tests cover indefinite priors, rank-two innovations and equal-noise updates whose exact gain is one half.
- Position and foot-contact updates reject rank lost to roundoff, including cancellation after frame transport. Regressions verify unchanged state on rejection.
- SRS swivel intervals retain isolated points under locked shoulder, elbow or wrist limits. The fixed cut capacity increases from 114 to 170.
- `So3::from_axis_angle` and SRS swivel queries avoid angle-squared overflow. Tests include extreme axes and large finite joint angles.
- Straight SRS elbows no longer produce pairs of nearly identical roots. Tests retain distinct bends in narrow joint intervals.
- For SRS arms with axial offsets, recompute saved swivel angles. Parallel transport removes a half-turn discontinuity and a duplicate feasible interval near folding.
- Rank-deficient Gram objectives no longer fail as nonconvex after cancellation during pivoting. Check suspect rays before advancing.
- Avoid intermediate overflow and cancellation in camera projections and their Jacobians.
- Screen nearly parallel wrist axes by their physical separation and verify analytic poses on the input chain.
- Recover SP1 and SP2 angles for short radii near an axis.
- DLS checks convergence inside the joint limits and recovers from singular undamped steps.
- Retain feasible IK seeds in wide or one-sided joint ranges, including bounds close to the scalar limit.
- Keep small-circle intersections and reject spurious SP6 roots when the two rotations act at very different scales.
- Python rejects complex and object inputs before real conversion, including hidden imaginary NaNs. Torch rejects non-floating tensors and oversized frame IDs raise `ValueError`.
- Splines validate the largest acceleration weight and recognize rounded knots. Smoothness quadrature uses local segment coordinates so large timestamps preserve the cost.
- Cauchy and Huber losses remain finite over wider scales. Regression tests cover weights, subnormal costs and large but representable sums through Rust and Python.
- Hand–eye and robot–world calibration keep small residuals at large offsets, scale translation equations and detect numerically unresolved lever arms. Tests cover weak rotation and extreme translations.
- SE-Sync and Shonan check the returned poses with a numerical gap budget. Regressions cover large shared translations, small weighted residuals, weak anchors and projection back to rotations.
- URDF and MJCF trees retain joint geometry in link frames. Tests cover large origins, short fixed mounts, compound joints, reference angles and long chains.
- Potential energy distinguishes a zero projection from underflow. Regressions include exactly cancelling forces and a small component across mixed scales.
- ABA and generalized-alpha retain accelerations under common mass and load scaling. Tests reproduce the artificial residual inertia of coaxial sliders.
- Fixed and floating trees project each link onto gravity separately. Large transverse coordinates no longer erase a small potential or turn a finite energy into NaN.
- `Sim3` matrix and adjoint conversion avoid overflow from a one-ulp rotation overshoot. Half-turn tests cover maximum finite scales, including glam round trips.
- Motor inversion and normalization share the compensated Study check. Cancellation and quaternion boundary regressions cover both precisions and serialization.
- CGA sphere radii, point powers and distances retain representable results at extreme weights. Regressions cover overflow, subnormals and exact cancellation.
- The QP solver handles numerically feasible singletons at ill-conditioned intersections. Regressions cover row permutations, coupled box faces and opposite inequalities.
- Differential IK reserves braking distance under acceleration limits and allows inward recovery outside a joint interval. Tests cover long f32 and f64 trajectories and conflicting hard limits.
- `series::se3_q_derivatives` avoids cancellation in inertial propagation. New checks cover the switch, very large angles and the last subnormal coefficient in both scalar and SIMD paths.
- `Vector` gains `max_abs`, `is_finite` and `scaled_norm`. NaN propagation tests cover geometry, projection, damping, matrix assembly, eigensolvers and path tracking.
- `General6R` retries singular start systems with a different generic complex target. The lost-path regression recovers 48 regular starts and all ten known joint configurations.
- `estimation::try_covariance` and the filters accept roundoff in transformed priors and noise matrices. Regressions retain rejection of inconsistent or indefinite inputs.
- `SevenSrs` uses a regular reference near the south pole and selects the chart from the same target for forward and inverse queries. Recompute stored swivel angles across the chart boundary.
- Undamped semidefinite QPs avoid repeated releases at zero step length. Regressions cover single and alternating blockers and a weak positive pivot.
- The fixed-size QP solver now handles redundant active bounds at a vertex. Regressions cover a three-dimensional corner, coupled arm velocities and a nearly dependent bound on a free coordinate.
- `Se3::try_from_motor` preserves small violations of the Study condition when large translation terms cancel. The absolute acceptance thresholds are unchanged.
- Sparse matrix assembly now respects scalar offsets inside variables and supports blocks spanning variable boundaries. The scaling guide compares natural and minimum-degree ordering.
- The 3×3 SVD handles subnormal column products without introducing NaNs into the resolved singular values.
- CGA positions, centers, distances, radii and point powers remain finite for representable geometry with subnormal homogeneous weights.
- The oracle now bounds the small-angle remainders and derives the f32 error budget from the actual series branch. Twelve additional samples cover branch boundaries. CI rejects duplicate inputs for the same operation.
- The symmetric eigensolver preserves tiny diagonal entries even when another entry is hundreds of decimal orders larger.
- CGA point construction checks the null condition without letting overflow or underflow admit invalid homogeneous coordinates.
- Both precisions now replay all 26 Lean fixture categories. Earlier f32 tests missed PGA products, CGA, the spline basis and 14 fields elsewhere. CGA products use exact comparisons, while rotation and dilation use measured rounding budgets.
- The Jacobi eigensolver resolves small couplings between nearly equal diagonal entries, including matrices at very large and very small scales.
- Reusing a mass matrix buffer now clears structural zeros between separate branches of a multibody tree.
- The General6R start-table generator now refines regular endpoints against Cartesian direction equations when the original projection is ill-conditioned. The stored table and runtime IK API are unchanged.
- A non-finite real or imaginary part can no longer appear as a small complex residual during homotopy tracking.
- Python type stubs now accept the same keyword arguments as the native NumPy functions.
- Levenberg–Marquardt no longer reports convergence on its first rejected step when a large constant cost hides an incorrect Jacobian.
- The SE(3) Jacobian property now includes half turns and runs at 10,000 cases without exhausting the default rejection budget.

## [0.1.0] - 2026-12-31

First release. The workspace has three crates and a Python package. Each crate
boundary corresponds to a runtime environment:

| Crate | Environment | Features |
| :--- | :--- | :--- |
| `liebe-core` | `no_std`, no allocator, zero dependencies | `std` (default, implies `alloc`), `alloc`, `libm`, `simd`, `cga` (default) |
| `liebe` | `no_std` + `alloc`; re-exports `liebe-core` at its root | `std` (default), `libm`, `simd`, `cga` (default) |
| `liebe-solve` | `std` | `faer`, `parry` |

### Added


- Core geometry and rotation types have runnable examples. The Rust guide in the README runs as a doctest. Crate documentation now lists each feature, checked input and panic condition.
- `Rot6D` and `Rot9D` are available at the roots of `liebe_core` and `liebe`.
- The shared `liebe_core::numeric::central_difference` computes Jacobians in local coordinates. `check::max_jacobian_error` now propagates NaN.
- `So3::try_from_quaternion`, `Se3::try_from_motor` and `Sim3::try_new` return `None` for invalid inputs. Quaternion normalization accepts finite nonzero values across the scalar range.
- Checked spline queries: `CubicSpline::try_evaluate`/`try_sample`, `SplitSe3Spline::try_evaluate`/`try_sample` and `Knots::try_locate` return `None` outside the domain or for NaN in every build. The plain queries keep their debug-panic / release-clamp behaviour, now documented in one place in the `spline` module docs.
- `IkProblem::solve_with(q0, &mut LevenbergMarquardt<_, L>)` runs IK on any linear-solver backend (e.g. `SparseLdlt`, `FaerCholesky` for large trees); `solve` keeps the dense default.
- MIT license (`LICENSE`, `license = "MIT"` in every crate and the Python package).
- Python `liebe.se3`: SE(3) as `[..., 7] = [w, x, y, z, tx, ty, tz]` with exp/log on `[v; ω]` twists, compose, inverse, action, 4×4 and motor conversions, adjoint and left/right Jacobians; `liebe.torch.se3_exp`/`se3_log` with gradcheck-verified backward passes.
- `kinematics::analytic`: IK-Geo subproblems SP5 (`rotate_three_onto`) and SP6 (`rotate_pairs_into_planes`), and `real_roots` for quartics by root isolation with safeguarded Newton (accurate on repeated roots).
- `liebe_solve::ik::AnalyticSeeds`: multistart seeds from the closed-form solvers; on UR5 with ±3 rad limits it reaches 200/200 targets at 0.09 ms vs 199/200 at 1.17 ms with 16 random starts.
- `Sim3` implements `LieJacobian<7>`: closed-form-structured left/right Jacobians and inverses, evaluated by scaling and squaring so they stay accurate for all `(σ, θ)`.
- `liebe-core`: `Scalar::MIN_POSITIVE` and `Scalar::MAX`.
- `liebe::dynamics`: rigid-body integrators on `SO(3) × ℝ³` behind one `Integrator` trait — `Lgvi` (Lee–Leok–McClamroch Lie-group variational integrator, second order; spatial angular momentum and symmetry momentum maps conserved to round-off, energy error bounded), `RkMk4` (fourth-order Runge–Kutta–Munthe-Kaas) and `CrouchGrossman3`; configuration-dependent `Loads` (torque in the body frame, force in the world frame). About 70 ns per LGVI step.
- `liebe_solve::global`: certifiably correct rotation averaging. `RotationGraph` with chordal initialization (preconditioned CG on the connection Laplacian) and local refinement; `Shonan` runs the Riemannian staircase over `St(3, p)ⁿ` with a trust region, certifies optimality by an `LDLᵀ` of `S + ηI` (`Certificate`), escapes non-global critical points along the Lanczos eigenvector of `λ_min(S) < 0`, and rounds back to `SO(3)`. On 30 random problems started from the identity, local methods were trapped in 19 (chordal trust region) and 30 (geodesic LM) cases; Shonan certified all 30. A 10,000-rotation small-world graph certifies at rank 3 in about 7 s with `faer`.
- `liebe_core::align`: weighted Kabsch (`Alignment::rotation`), rigid Umeyama (`rigid` → `Se3`) and similarity Umeyama (`similarity` → `Sim3`) from paired point slices, with reflections excluded and degenerate (coincident or collinear) inputs reported as `AlignError`; the weighted group barycenter `mean` on any `LieGroup` (the Karcher mean on `SO(3)`, left-equivariant on every group) and its closed-form initializer `chordal_mean`. No allocation, no_std.
- Lean: reflections are proven for arbitrary planes (`reflect_point_general`) and the join sign flip `f(P ∨ Q) = −(f P ∨ f Q)` is now a theorem (`reflect_join_points`); `Jacobian.lean` defines `ad` as the `sim(3)` bracket and `J_l = Σ ad_ζⁿ/(n + 1)!`.
- Lean oracle: Jacobian fixtures for `So3`, `Se3` and `Sim3` (72 cases), rotations just below π and exact half turns (16 cases), and an `f32` replay of every category (`tests/oracle_f32.rs`).
- `liebe::dynamics::multibody`: articulated-body dynamics on a PoE `Tree` — `SpatialInertia` (ten-parameter form, `g * inertia`, `momentum`, 6×6 view), and `Multibody` with inverse dynamics (RNEA), the mass matrix (CRBA), forward dynamics (ABA), bias and gravity torques, and centroidal momentum `h_G = A_G(q) q̇` with the composite rigid-body inertia; allocation-free `_into` variants on a `Workspace`.
- `liebe_solve::homotopy`: polynomial homotopy continuation. Systems are written once over a `Ring` and differentiated by forward-mode `Jet`s; `LinearProduct` start systems (total-degree or multihomogeneous) with all solutions by small linear solves; `StraightLine` (gamma trick) and `ParameterPath` homotopies; a `Tracker` with RK4 predictor, Newton corrector, adaptive steps and a Cauchy endgame that tells singular endpoints from paths to infinity.
- `liebe_solve::ik::General6R`: every inverse kinematics solution (up to 16) of an arm of six revolute joints in general position, by a parameter homotopy from a stored generic member in multiprojective coordinates; 48 paths per query, re-routed when a path fails or two collide, each solution verified against forward kinematics.
- `liebe_core::cga` (feature `cga`, on by default; forwarded by `liebe`): 3D conformal geometric algebra `R(4,1)` on the null basis. Points, spheres (real and imaginary), planes, circles, lines, point pairs and OPNS spheres; `^` intersects, `&` joins through points, `!` dualizes; `cga::Motor` (translators, rotors), `cga::Similarity` (plus dilators) and general `cga::Versor` sandwiches; sphere inversion; point-pair, circle and sphere read-back; `cga::Local` for precision far from the origin. Explicit bridges: `From` for planes, lines and motors with PGA, `TryFrom<pga::Point>` (ideal points have no embedding), `Se3 → cga::Motor`, `Sim3 ↔ cga::Similarity`. CGA types are never re-exported at the crate root.
- Lean: `R(4,1)` product table pinned by associativity, the bilinear form, the basis words and `I² = −1`; conformal points, translators and dilators proven; `cga_products`, `cga_sandwich` and `cga_geometry` oracle fixtures (72 cases) replayed bit-exactly by `tests/cga_oracle.rs`.
- `kinematics::proximity`: signed distances between spheres and capsules with world-frame witnesses (`Contact`), and the `DistanceQuery` trait through which any collision library can plug in. `Contact::gradient` differentiates the distance for both poses, so queries supply no derivatives.
- `liebe_solve::ik`: `Goal::separation` / `IkProblem::separation` keep two bodies (links, or `Anchor::World` for fixed obstacles) at least a margin apart with the hinge residual `max(0, margin − d)`; `GoalResidual::distance` reports the clearance.
- `liebe-solve` feature `parry`: `ParryPair` adapts `parry3d-f64` (pinned `=0.31.1`) shapes to `DistanceQuery`, with hand-written pose conversion (`to_parry`, `pose_from_parry`; glam's `[x, y, z, w]` vs liebe's `[w, x, y, z]`).

#### `liebe-core`

- **Scalar and small linear algebra.** A `Scalar` trait sealed to `f32` and `f64`, backed by `std` or `libm`. Without either feature the crate stops at a `compile_error!`. Fixed-size `Vector` and `Matrix` types with operators that read like the formulas.
- **Removable singularities.** `series` holds every removable-singularity coefficient: `sinc`, `(1 − cos θ)/θ²`, `(θ − sin θ)/θ³`, `γ(θ)`, Barfoot's `Q` coefficients and Sim(3)'s `W(σ, θ)`. Each coefficient switches between its closed form and a series at a threshold graded by how much the closed form cancels, so call sites never branch on the angle.
- **Plane-based PGA `R(3,0,1)`.**
  - Types: `Plane`, `Line` (which enforces the Plücker condition), `Point`, `Bivector` and `Motor`.
  - Operators: `^` for meet, `&` for join, `!` for duality.
  - Motor exp/log on the principal branch, the sandwich product on every object, and reflections that follow the Lean-proven sign rules.
  - Closed-form Study normalization.
- **Lie groups.** `So3` (unit quaternions), `Se3` (unit motors) and `Sim3`, implementing `LieGroup`, `LieJacobian` and `LieAlgebra`.
  - Tangent order is `[v; ω; σ]` and perturbations are applied on the right.
  - Closed-form `J_l`, `J_r` and their inverses, including Barfoot's `Q` for SE(3).
  - `log` stays accurate through θ = π. Sim(3) `exp`/`log` covers scales from 1e-6 to 1e6.
- **Rotation representations for learning.** `Rot6D` (Gram–Schmidt) and `Rot9D` (SVD projection onto SO(3)), each with an analytic VJP. `Svd3` is a 3×3 one-sided Jacobi SVD.
- **Typed coordinate frames.** `frames` declares frames with `frames!` and provides `In<F, X>` and `Transform<Dst, Src, G>`. Composing in the wrong order or mixing frames fails to compile, and the types add no runtime cost. With `alloc`, a runtime `FrameTree` is also available.
- **Batch kernels.** `batch` (needs `alloc`) provides structure-of-arrays kernels for SO(3) exp/log/compose, rotating points and transforming them by motors. The `simd` feature adds nightly `portable_simd` lanes. Element-wise results are bit-identical to the scalar types.

#### `liebe`

- **Splines.** `spline` provides cumulative cubic B-splines on any Lie group: pose, body velocity and acceleration, plus analytic Jacobians with respect to the control points and the motion. `SplitSe3Spline` pairs an SO(3) spline with an R³ spline and returns IMU specific force.
- **Kinematics.** `kinematics` covers product-of-exponentials chains and trees, space and body Jacobians computed in one sweep, damped least-squares IK with damping scaled per unit, and manipulability.
- **Analytic IK.** `kinematics::analytic` implements the Paden–Kahan subproblems SP1–SP4 and closed-form solvers for spherical-wrist and UR-family 6R arms, returning up to eight solutions.
- **Examples.** Runnable examples for rotations, PGA geometry, frames, splines and similarity alignment.

#### `liebe-solve`

- **Levenberg–Marquardt on manifolds.**
  - Supported manifolds: every Lie group, Euclidean vectors, `S2`, `PositiveScalar` and `InverseDepth`.
  - Variables are stored per type and addressed by typed `VarId<M>` keys. Jacobian blocks have their shapes checked at compile time.
  - Robust kernels: Huber and Cauchy.
  - Includes a central-difference Jacobian checker.
- **Linear solvers.** Normal equations are assembled block-sparse. Backends are `DenseLdlt`, a dependency-free `SparseLdlt`, and `FaerCholesky` behind the `faer` feature; `FaerCholesky` uses AMD ordering and caches its symbolic factorization.
- **Spline fitting.** `fit` provides `SplineFitter` for So3, Se3 and Sim3, fitting asynchronous pose and velocity observations with smoothness priors. `SplitSe3Fitter` adds gyroscope and accelerometer factors.
- **Optimization-based IK.** `ik` supports pose, position and orientation goals on chains and trees, rest priors, joint limits through reflecting charts, robust losses and multistart.

#### Python (`bindings/liebe-py`)

- **Package.** An abi3 wheel for CPython ≥ 3.10, providing `liebe.so3`, `liebe.se3`, `liebe.sim3`, `liebe.rot` and `liebe.pga`. The kernels are batched over NumPy arrays, broadcast, support both float32 and float64, and release the GIL.
- **PyTorch.** `liebe.torch` wraps Rot6D, Rot9D and SO(3) exp/log as autograd functions whose backward passes are the analytic Rust VJPs. All of them pass `gradcheck`.

#### Verification

- **Lean 4 proofs.** `proofs/` checks the PGA product table, duality, meet/join, the Study condition, the Sim(3) and SE(3) adjoints, the spline basis and derivative recursion, the control-point Jacobians, `J_l J_l⁻¹ = I`, and the Rot6D/Rot9D VJPs. It uses no axioms and no Mathlib.
- **Lean oracle.** `lake exe oracle` evaluates the proven definitions in exact rational arithmetic and writes golden fixtures. The Rust tests replay every case to within a few ulp, and CI fails if the fixtures go stale.
- **Differential tests.** Results are checked against nalgebra and glam, using branch-stressing angles and scales.

### Changed

- Reference tests now live with `liebe-core` and share exact glam and nalgebra versions with the benchmarks. The Lean generators in `proofs/gen` replace the legacy PGA scripts.
- Python `rot.matrix_to_rot6d` → `rot.rot6d_from_matrix`, `pga.transform_*` → `pga.act_*`, `sim3.from_parts` / `se3.from_parts` → `new`, `pga.from_rotation_translation` → `pga.motor_new`, PyTorch `so3_exp` / `so3_log` → `so3_exp_matrix` / `so3_log_matrix`. NumPy SO(3) operations and `se3.act` use Rust batch kernels. `se3.act` now follows PGA rounding. Strided input and extreme quaternion scales are handled explicitly.
- `Options` / `Summary` / `Termination` → `LmOptions` / `LmSummary` / `LmTermination`. `ik::{Loss, Options}` → `liebe_solve::{Loss, LmOptions}`, root-level fitters → `liebe_solve::fit`. `sparsity` → `pattern`, `GoalError` → `GoalResidual`, `IkProblem::target` → `pose`, `PositiveScalar::get` → `value`, `S2::get` → `direction`. `LinearSolver::factorizations` now includes dense solves. The solver uses `liebe` for all core types.
- `CubicSpline::on` and `SplitSe3Spline::on` → `new(knots, …)`. `Knot` → `SegmentTime`, `count` → `point_count` and `segment_count`. `jacobians` → `pose_jacobians`, motion blocks → `velocity_jacobians` / `acceleration_jacobians`, `SplitLinearization.rotation` → `rotation_jacobians`. Split `velocity`, `acceleration`, `proper_acceleration`, `rotation()` → `linear_velocity`, `linear_acceleration`, `specific_force`, `attitude()`. Typed tracks and fitters preserve source and destination frames. Added `So3Spline`, `Se3Spline`, `Sim3Spline`, and `SplitSegment`.
- `Chain::tree` → `to_tree`, `Tree::add` → `Result<JointId, TreeError>`, `JointId.0` → `index()`, `Screw.0` → `twist()`, `screw.transported(&g)` → `g * screw`. `Structure` → `StructureError`, `IkReport.converged` → `converged()`. `damping_translation`, `damping_rotation`, `tolerance_translation`, `tolerance_rotation`, `tolerance_step` → `translation_damping`, `rotation_damping`, `translation_tolerance`, `rotation_tolerance`, `step_tolerance`. `Tree::kinematics` shares body Jacobians with IK. `FramedChain` checks tip and base frames. In dynamics `Wrench` → `ExternalLoad`, `Spatial` → `Twist` or `Wrench`, `SpatialInertia::matrix` → `to_matrix`, `inertia.transported(&g)` → `g * inertia`.
- `Transform<Src, Dst, G>` → `Transform<Dst, Src, G>` and `FrameTree::transform(src, dst)` → `transform(dst, src)`. `FrameId.0` → `index()`. `frames::{Point, Plane, Line, Vec3}` → `In<F, X>`. `Twist<F, D>` → distinct typed motion and force vectors. `Transform::ad` → `transport`. Separate `Twist` and `Wrench` with `power` and Jacobian transpose actions. A typed transform is now a `Manifold` with a source-frame tangent.
- `DynTransform::try_then` → `next.try_mul(previous)`. `Scalar::{tan, sinh, cosh}` and `Matrix::trace` → removed (no uses in the workspace).
- `series` and quaternion kernels share their scalar and SIMD formulas through `Lanes`. `no_std` builds on FMA targets use ordinary multiply-add to avoid a recursive call.
- Ignoring a returned PGA, pose or batch value now produces an `unused_must_use` warning.
- `Sim3::project_se3()` → `Sim3::rigid_part()` to drop scale.
- `So3::matrix()` and `Se3::matrix()` → `to_matrix()`. Added `Se3::from_matrix`, `Sim3::to_matrix` and Python `sim3.to_matrix`.
- Public PGA storage fields → `from_array()` / `to_array()` and typed accessors. `Line::try_from_array` checks incidence. `Plane`, `Point` and `Motor` no longer implement `Default`.
- `Motor::canonical(self)` and `align_hemisphere(self, …)` → shared `&self` receivers.
- PGA `Point::direction(x, y, z)` → `Point::ideal(x, y, z)` for a point of weight zero.
- PGA `Line::from_plucker` → `Line::try_from_plucker`. The orthogonality check now handles extreme scales and rejects non-finite inputs.
- The `[S; 6]` input and output of `Bivector::from_twist` and `twist` → `Vector<S, 6>` in `[v; ω]` order.
- `Motor::rotation()` → `Motor::quaternion()` for the Hamilton components `[w, x, y, z]`.
- `Motor::from_rotation_translation(q, t)` → `Motor::new(rotation, translation)` with a typed `So3`.
- `Se3::from_rotation_translation(r, t)` → `Se3::new(r, t)`. Both `Se3` and `Sim3` offer `from_rotation` and `from_translation`.
- `LieGroup::identity()`, `Motor::identity()` and `Transform::identity()` → the associated constant `IDENTITY`.
- Rust `liebe_solve::{Manifold, Tangent}` → `liebe_core::{Manifold, Tangent}`. Import `Manifold` for `boxplus` and `boxminus` on concrete groups. Implement it before implementing `LieGroup`.
- Python `liebe.torch.se3_log` backward inverts the pose in closed form (`[[Rᵀ, −Rᵀp], [0, 1]]`) instead of a general `torch.linalg.inv`.
- `liebe_solve::ik::Goal` as a `Copy` value → `Clone` with shared distance queries. Builders are now ordinary functions.
- Faster exponentials and SE(3) log: `sin`/`cos` are fused through `series::sinc_cos` and `Motor::log` reads sine and cosine off the motor (f64 `So3::exp` 18.3 → 15.8 ns, `Se3::exp` 49 → 39 ns, `Se3::log` 50 → 25 ns). Results may differ by up to 1 ulp.

### Fixed

- NumPy rotation kernels now reject zero and non-finite quaternions with `ValueError`. `se3.new` and `sim3.new` pack raw components. Kernels normalize quaternions when applying rotations.
- The default solver `Pattern` now describes the empty graph. Its dimension and first offset are both zero.
- Lean oracle generation now includes the Jacobian, half-turn and CGA cases together. The merged case list previously failed to compile.
- `Scalar::sin_cos` is compiled once and never inlined, so every caller (scalar, batch, Python, rayon or serial) gets bit-identical results; LLVM fused `sin`/`cos` into `sincos` at some call sites but not others, and the two differ by up to 1 ulp.
- `liebe-solve`: a `VarId` used with a different `Problem` now panics ("VarId used with a different problem") instead of silently reading the variable at the same position. Clones of a problem's `Values` accept its ids.
- `Chain::to_tree` keeps the chain's joint limits: `Tree` joints now carry limits (`Tree::set_limits`, `Tree::limits`) and `IkProblem::new(&tree)` enforces them. Previously an IK problem built from `chain.tree()` ignored the limits. `Chain<S, 0>` is now a compile-time error instead of an underflow in `end_effector`.
- `Mat3::svd` (and so `Rot9D`) works for any representable `‖M‖`. Its squared column norms overflowed or underflowed at extreme scales (f32 `‖M‖ ≳ 1e19`), which skipped the Jacobi rotations and returned wrong singular values; `M` is now pre-scaled by an exact power of two.
- `Sim3::log` and `Sim3::left_jacobian_inv` stay accurate at large log-scales (f32 up to σ ≈ 88, f64 up to σ ≈ 709). Cramer's rule on `W` overflowed `det W ~ e^{3σ}/σ³` and `sim3_w`'s closed form overflowed `σ·e^σ`, both turning the translation into NaN.
- `Sim3::left_jacobian`/`left_jacobian_inv` no longer hang on a non-finite twist (the halving loop never terminated); they return a non-finite matrix.
- `Matrix::max_abs` returns NaN when an entry is NaN; it used to skip NaN entries and report a finite maximum.
- Sim3 spline fitting used central-difference Jacobians that broke near θ = π (error ~4e5); it now uses the analytic Jacobians.
- The joint-limit chart could round a joint past its upper limit (about 1% of intervals); NaN no longer turns into a bound.
- `solve_multistart` no longer keeps a NaN first start, and `worst_error` reports NaN instead of hiding it.
- `Chain::with_limits` and `IkProblem::limit` validate limits in release builds as well.
- `liebe-solve`: Levenberg–Marquardt no longer reports a NaN gradient or cost as
  converged. It now stops with the new non-converged `LmTermination::NonFinite`.
- `liebe-solve`: `LmTermination::StepTolerance` is only reached after an accepted
  step. A run where every step is rejected used to stop as "converged" once the
  growing damping had shrunk the step; it now ends with `NoProgress`.
- `liebe-solve`: `PositiveScalar ⊞` clamps to the normal range of its own scalar
  type instead of the `f32` range, so `f64` values outside `[1e-38, 3e38]` survive
  a zero step. A NaN step now stays NaN instead of becoming the lower bound.
- `liebe-solve`: `S2 ⊞` returns NaN on a non-finite step instead of panicking, so
  one bad linear solve no longer aborts the whole optimization.
- `liebe-solve`: the default LM tolerances and damping bounds depend on the scalar
  type. With `f32`, the old `f64` values could never be met, and `λ·D` could
  overflow. The `f64` defaults are unchanged.
- `liebe-solve`: `Problem::add_robust_factor` panics on a Huber or Cauchy scale
  that is not positive and finite (new `Loss::is_valid`). Previously `Cauchy(0)`
  turned into NaN and `Huber(k < 0)` into a negative cost mid-solve.
- `liebe-solve`: `LmOptions::initial_lambda = 0` (pure Gauss–Newton start) no longer
  gets stuck. The damping update `λ ← λν` left λ at zero after a rejected step,
  so the solve ran until `MaxIterations`.
- `liebe-solve`: a solve that reaches the minimum, where round-off rejects every further step, now ends with `CostTolerance` (converged) instead of `NoProgress`. Only the first rejection after an accepted step can signal this, so a wrong Jacobian still ends with `NoProgress`.
- `Rot6D` is now scale-invariant: the `‖a₁‖ > ε` guard was absolute, so tiny columns (e.g. `1e-8` in `f32`) were replaced by `e₁`, and huge ones overflowed. Its VJP is exact wherever the map is smooth (it used to clamp `‖u‖` at `ε` while the forward pass did not) and zero on the degenerate fallback branches.
- `Mat3::svd` returns a right-handed `U` whenever `σ₃` is null, as documented; it used to read the sign of `−0.0` or rounding noise and could come out left-handed for rank-deficient matrices. `Rot9D` was unaffected.
- `IkOptions::default()` is reachable in `f32` and at any length scale: the `1e-9` tolerances (below one `f32` ulp at 1 m) are now `max(1e-9, 16 ε)`, and the translation and step tolerances are relative to `max(1, ‖t*‖)` and `max(1, ‖q‖)`.
- DLS IK stops unconverged on a non-finite step instead of taking it as a full step (`.min(1)` ignored NaN), and `Chain::clamp` keeps NaN joints NaN instead of snapping them onto a limit.
- In release builds, splines evaluated at a NaN time return NaN instead of the pose at the first knot (`Knots::locate` used NaN-ignoring `max`/`min`).

[Unreleased]: https://github.com/lucky9-cyou/liebe/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/lucky9-cyou/liebe/releases/tag/v0.1.0
