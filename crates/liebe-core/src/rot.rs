//! Continuous ML rotation representations with analytic VJPs (design doc §3.5).
//!
//! - `Rot6D`: `[a1x, a1y, a1z, a2x, a2y, a2z]` = first two columns of `R`, Gram–Schmidt.
//! - `Rot9D`: row-major 3x3 `M`, projected to `SO(3)` via SVD with det correction.
