//! Replay of the Lean oracle's golden fixtures (`proofs/fixtures`, written by `lake exe oracle`).
//!
//! Each fixture case evaluates, at exact rationals, the definitions that `proofs/` proves
//! theorems about. Every number arrives as `["p/q", "decimal"]`; the decimal carries 40
//! significant digits, so `str::parse::<f64>`, which rounds correctly, yields the `f64`
//! nearest the exact value.
//!
//! This module is the one place where Lean's layouts meet Rust's:
//! - typed arrays (planes, lines, points, motors, quaternions, 3×3 and adjoint matrices) are
//!   already in the storage orders of `docs/decisions.md`, so they load straight into the
//!   Rust types;
//! - full multivectors are in `Pga.MV` field order and map to blades through [`LEAN_MV_BLADES`].
//!
//! The spline tests include this module with `#[path]`.

// Spelled out so the module also compiles inside `no_std` crates' unit tests.
use std::borrow::ToOwned;
use std::ops::Mul;
use std::path::Path;
use std::string::String;
use std::vec::Vec;

use liebe_core::linalg::max_abs;
use liebe_core::{Scalar, So3, Vec3};
use serde_json::Value;

/// One fixture file: a category of cases.
pub struct Fixture {
    pub category: String,
    pub cases: Vec<Case>,
}

/// One case: named input and output arrays.
pub struct Case {
    category: String,
    pub name: String,
    inputs: Value,
    outputs: Value,
}

/// Loads `proofs/fixtures/<category>.json`.
pub fn load(category: &str) -> Fixture {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../proofs/fixtures")
        .join(format!("{category}.json"));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{}: {e} (run `lake exe oracle` in proofs/)", path.display()));
    let json: Value = serde_json::from_str(&text).expect("fixture is valid JSON");
    let cases = json["cases"]
        .as_array()
        .expect("fixture has cases")
        .iter()
        .map(|case| Case {
            category: category.to_owned(),
            name: case["name"].as_str().expect("case has a name").to_owned(),
            inputs: case["in"].clone(),
            outputs: case["out"].clone(),
        })
        .collect::<Vec<_>>();
    assert!(!cases.is_empty(), "{category}: no cases");
    assert_eq!(json["category"], category, "mislabelled fixture");
    Fixture { category: category.to_owned(), cases }
}

/// Decimal parsing and spacing at the actual precision of the kernel.
pub trait Precision: Scalar + core::str::FromStr<Err = core::num::ParseFloatError> {
    /// Spacing at the magnitude of this value, widened after subtraction.
    fn spacing(self) -> f64;
}

impl Precision for f64 {
    fn spacing(self) -> f64 {
        ulp(self)
    }
}

impl Precision for f32 {
    fn spacing(self) -> f64 {
        f64::from(ulp_f32(self))
    }
}

fn numbers<S: Precision, const N: usize>(object: &Value, key: &str, case: &str) -> [S; N] {
    let entries = object[key].as_array().unwrap_or_else(|| panic!("{case}: missing array `{key}`"));
    assert_eq!(entries.len(), N, "{case}: wrong length for `{key}`");
    core::array::from_fn(|i| {
        let decimal = entries[i][1].as_str().expect("number is [\"p/q\", \"decimal\"]");
        decimal.parse().unwrap_or_else(|e| panic!("{case}: `{decimal}`: {e}"))
    })
}

impl Case {
    /// Input rounded once from the oracle decimal to the kernel precision.
    ///
    /// # Panics
    /// Fails if the requested array is missing or malformed.
    pub fn input_as<S: Precision, const N: usize>(&self, key: &str) -> [S; N] {
        numbers(&self.inputs, key, &self.name)
    }

    /// The input array `key`, which must have `N` entries.
    pub fn input<const N: usize>(&self, key: &str) -> [f64; N] {
        self.input_as(key)
    }

    /// The exact output array `key`, rounded to `f64`, which must have `N` entries.
    pub fn output<const N: usize>(&self, key: &str) -> [f64; N] {
        numbers(&self.outputs, key, &self.name)
    }

    /// The single input number `key`.
    pub fn input_scalar(&self, key: &str) -> f64 {
        self.input::<1>(key)[0]
    }

    /// The single exact output number `key`.
    pub fn output_scalar(&self, key: &str) -> f64 {
        self.output::<1>(key)[0]
    }

    /// The input array `key` rounded to `f32`.
    pub fn input_f32<const N: usize>(&self, key: &str) -> [f32; N] {
        self.input_as(key)
    }

    /// The exact output array `key` rounded to `f32`.
    pub fn output_f32<const N: usize>(&self, key: &str) -> [f32; N] {
        numbers(&self.outputs, key, &self.name)
    }

    /// The single input number `key`, rounded to `f32`.
    pub fn input_scalar_f32(&self, key: &str) -> f32 {
        self.input_f32::<1>(key)[0]
    }

    /// Compare an API result with a whole output or, for inverse maps, an `in.*` array.
    ///
    /// # Panics
    /// Fails for a missing reference, wrong size or component outside the budget.
    pub fn check<const N: usize>(
        &self,
        api: &str,
        key: &str,
        actual: [impl Precision; N],
        ulps: f64,
    ) {
        let exact = match key.strip_prefix("in.") {
            Some(input) => self.input_as::<_, N>(input),
            None => numbers(&self.outputs, key, &self.name),
        };
        self.compare(api, key, &actual, &exact, ulps);
    }

    /// Compare derivatives with respect to time against derivatives in the knot coordinate.
    ///
    /// # Panics
    /// Fails if any component misses the budget after the exact power-of-two conversion.
    pub fn check_derivative<S: Precision, const N: usize>(
        &self,
        api: &str,
        key: &str,
        actual: [S; N],
        divisor: S,
        ulps: f64,
    ) {
        let exact: [S; N] = numbers(&self.outputs, key, &self.name);
        self.compare(api, key, &actual, &exact.map(|x| x / divisor), ulps);
    }

    /// Compare the coefficients of `W` separately, each on its own scale and budget.
    ///
    /// # Panics
    /// Fails if any coefficient misses its budget.
    pub fn check_w<S: Precision>(&self, actual: [S; 3], ulps: [f64; 3]) {
        let exact: [S; 3] = numbers(&self.outputs, "abc", &self.name);
        for k in 0..3 {
            let api = format!("series::sim3_w.{k}");
            self.compare(&api, "abc", &[actual[k]], &[exact[k]], ulps[k]);
        }
    }

    /// Compare a rotation to the rotor in the reference motor, also on the vector part's scale.
    ///
    /// # Panics
    /// Fails if either comparison misses the budget.
    pub fn check_rotor<S: Precision>(&self, actual: So3<S>, ulps: f64) {
        let [w, yz, zx, xy, ..] = numbers::<S, 8>(&self.outputs, "motor", &self.name);
        let exact = [w, -yz, -zx, -xy];
        let q = actual.quaternion();
        self.compare("So3::exp", "motor", &q, &exact, ulps);
        self.compare("So3::exp(vector)", "motor", &q[1..], &exact[1..], ulps);
    }

    /// Compare the logarithm of either reference quaternion with the angular part of the twist.
    ///
    /// # Panics
    /// Fails if any component misses the budget.
    pub fn check_omega<S: Precision>(&self, api: &str, actual: Vec3<S>, ulps: f64) {
        let twist = self.input_as::<S, 6>("twist");
        self.compare(api, "in.twist", &actual.0, &twist[3..], ulps);
    }

    // Keep the only coverage emission inside the assertion, after the final component.
    fn compare<S: Precision>(&self, api: &str, key: &str, actual: &[S], exact: &[S], ulps: f64) {
        let precision = std::any::type_name::<S>();
        let what = format!("{} {api} `{key}` ({precision})", self.name);
        assert_ulps(actual, exact, ulps, &what);
        if std::env::var_os("LIEBE_ORACLE_COVERAGE").is_some() {
            std::eprintln!(
                "oracle-checked {precision} {} {} {key} {api}",
                self.category,
                self.name
            );
        }
    }
}

/// The spacing of `f64`s at `x`, `ulp(x)`.
pub fn ulp(x: f64) -> f64 {
    let x = x.abs();
    x.next_up() - x
}

/// The spacing of `f32`s at `x`.
pub fn ulp_f32(x: f32) -> f32 {
    let x = x.abs();
    x.next_up() - x
}

/// `|actualᵢ − exactᵢ| ≤ ulps · ulp(max_j |exact_j|)` for every component.
///
/// Cancellation in a sum of products can leave small components with errors on the
/// scale of larger terms. An all-zero array uses `ulp(1)`. Subtract in f64 so an
/// f32 difference is measured without another rounding to the kernel precision.
fn assert_ulps<S: Precision>(actual: &[S], exact: &[S], ulps: f64, what: &str) {
    assert!(!exact.is_empty(), "{what}: empty comparison");
    assert_eq!(actual.len(), exact.len(), "{what}: length");
    let scale = max_abs(exact.iter().copied());
    let unit = if scale == S::ZERO { S::ONE } else { scale }.spacing();
    let budget = ulps * unit;
    assert!(budget.is_finite() && budget >= 0.0, "{what}: negative or non-finite tolerance");
    let errors = actual.iter().zip(exact).map(|(&a, &e)| (a.to_f64() - e.to_f64()).abs());
    if std::env::var_os("LIEBE_ORACLE_REPORT").is_some() {
        let worst = max_abs(errors.clone().map(|err| err / unit));
        eprintln!("oracle: {what}: {worst:.2} ulp (tolerance {ulps})");
    }
    for (i, err) in errors.enumerate() {
        assert!(
            err <= budget,
            "{what}[{i}]: error {err:e} = {:.1} ulp > {ulps} ulp\n  actual = {actual:?}\n  exact  = {exact:?}",
            err / unit,
        );
    }
}

/// `Pga.MV` field order as `(bitmask, sign)` blades, `bit i = eᵢ` in ascending order:
/// e.g. `e31 = −e1e3` and `e032 = −e0e2e3`.
pub const LEAN_MV_BLADES: [(usize, f32); 16] = [
    (0b0000, 1.0),  // s
    (0b0001, 1.0),  // e0
    (0b0010, 1.0),  // e1
    (0b0100, 1.0),  // e2
    (0b1000, 1.0),  // e3
    (0b1100, 1.0),  // e23
    (0b1010, -1.0), // e31
    (0b0110, 1.0),  // e12
    (0b0011, 1.0),  // e01
    (0b0101, 1.0),  // e02
    (0b1001, 1.0),  // e03
    (0b1101, -1.0), // e032
    (0b1011, 1.0),  // e013
    (0b0111, -1.0), // e021
    (0b1110, 1.0),  // e123
    (0b1111, 1.0),  // e0123
];

/// A `Pga.MV`-ordered multivector as blade coefficients indexed by bitmask.
pub fn blades_from_lean<S: Copy + From<f32> + Mul<Output = S>>(lean: [S; 16]) -> [S; 16] {
    let mut blades = [S::from(0.0); 16];
    for (&x, &(blade, sign)) in lean.iter().zip(&LEAN_MV_BLADES) {
        blades[blade] = S::from(sign) * x;
    }
    blades
}

/// Blade coefficients back in `Pga.MV` field order.
pub fn blades_to_lean<S: Copy + From<f32> + Mul<Output = S>>(blades: [S; 16]) -> [S; 16] {
    LEAN_MV_BLADES.map(|(blade, sign)| S::from(sign) * blades[blade])
}
