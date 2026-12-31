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
//! It depends only on `std` and `serde_json`, so other crates can include it with `#[path]`.

// Spelled out so the module also compiles inside `no_std` crates' unit tests.
use std::borrow::ToOwned;
use std::ops::Mul;
use std::path::Path;
use std::string::String;
use std::vec::Vec;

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
    Fixture { category: json["category"].as_str().unwrap_or(category).to_owned(), cases }
}

fn numbers(object: &Value, key: &str, case: &str) -> Vec<f64> {
    object[key]
        .as_array()
        .unwrap_or_else(|| panic!("{case}: missing array `{key}`"))
        .iter()
        .map(|pair| {
            let decimal = pair[1].as_str().expect("number is [\"p/q\", \"decimal\"]");
            decimal.parse::<f64>().unwrap_or_else(|e| panic!("{case}: `{decimal}`: {e}"))
        })
        .collect()
}

/// Like [`numbers`], but rounded straight from the 40-digit decimal to `f32` (one correct
/// rounding, not `f64` then `f32`).
fn numbers_f32(object: &Value, key: &str, case: &str) -> Vec<f32> {
    object[key]
        .as_array()
        .unwrap_or_else(|| panic!("{case}: missing array `{key}`"))
        .iter()
        .map(|pair| {
            let decimal = pair[1].as_str().expect("number is [\"p/q\", \"decimal\"]");
            decimal.parse::<f32>().unwrap_or_else(|e| panic!("{case}: `{decimal}`: {e}"))
        })
        .collect()
}

fn fixed<T, const N: usize>(values: Vec<T>, key: &str, case: &str) -> [T; N] {
    let len = values.len();
    values.try_into().unwrap_or_else(|_| panic!("{case}: `{key}` has {len} entries, expected {N}"))
}

impl Case {
    /// Report a successful comparison, including checks with component-specific tolerances.
    pub fn checked<S>(&self, key: &str) {
        if std::env::var_os("LIEBE_ORACLE_COVERAGE").is_some() {
            std::eprintln!(
                "oracle-checked {} {} {} {key}",
                std::any::type_name::<S>(),
                self.category,
                self.name,
            );
        }
    }

    /// The input array `key`, which must have `N` entries.
    pub fn input<const N: usize>(&self, key: &str) -> [f64; N] {
        fixed(numbers(&self.inputs, key, &self.name), key, &self.name)
    }

    /// The exact output array `key`, rounded to `f64`, which must have `N` entries.
    pub fn output<const N: usize>(&self, key: &str) -> [f64; N] {
        fixed(numbers(&self.outputs, key, &self.name), key, &self.name)
    }

    /// The single input number `key`.
    pub fn input_scalar(&self, key: &str) -> f64 {
        self.input::<1>(key)[0]
    }

    /// The single exact output number `key`.
    pub fn output_scalar(&self, key: &str) -> f64 {
        self.output::<1>(key)[0]
    }

    /// Asserts that `actual` matches the exact output `key` within `ulps` (see [`assert_ulps`]).
    pub fn check<const N: usize>(&self, key: &str, actual: [f64; N], ulps: f64) {
        assert_ulps(&actual, &self.output::<N>(key), ulps, &format!("{} `{key}`", self.name));
        self.checked::<f64>(key);
    }

    /// The input array `key` rounded to `f32`.
    pub fn input_f32<const N: usize>(&self, key: &str) -> [f32; N] {
        fixed(numbers_f32(&self.inputs, key, &self.name), key, &self.name)
    }

    /// The exact output array `key` rounded to `f32`.
    pub fn output_f32<const N: usize>(&self, key: &str) -> [f32; N] {
        fixed(numbers_f32(&self.outputs, key, &self.name), key, &self.name)
    }

    /// The single input number `key`, rounded to `f32`.
    pub fn input_scalar_f32(&self, key: &str) -> f32 {
        self.input_f32::<1>(key)[0]
    }

    /// Asserts that the `f32` `actual` matches the exact output `key` within `ulps` `f32` ulps
    /// (see [`assert_ulps_f32`]).
    pub fn check_f32<const N: usize>(&self, key: &str, actual: [f32; N], ulps: f64) {
        assert_ulps_f32(
            &actual,
            &self.output_f32::<N>(key),
            ulps,
            &format!("{} `{key}` (f32)", self.name),
        );
        self.checked::<f32>(key);
    }
}

/// The spacing of `f64`s at `x`, `ulp(x)`.
pub fn ulp(x: f64) -> f64 {
    let x = x.abs();
    f64::from_bits(x.to_bits() + 1) - x
}

/// Asserts `|actualᵢ − exactᵢ| ≤ ulps · ulp(max_j |exact_j|)` for every component.
///
/// Errors are measured in units of the largest exact component, because that is what the
/// rounding of a sum of products bounds: a component that cancels to almost zero still
/// carries the absolute error of its largest term. `ulps = 0` demands bit-exact results,
/// which polynomial formulas on small dyadic inputs must deliver (every intermediate is
/// representable). An all-zero output is measured in units of `ulp(1)`.
///
/// Set `LIEBE_ORACLE_REPORT=1` (with `--nocapture`) to print the worst error of every check,
/// e.g. to see how much headroom a tolerance has before tightening it.
pub fn assert_ulps(actual: &[f64], exact: &[f64], ulps: f64, what: &str) {
    assert_eq!(actual.len(), exact.len(), "{what}: length");
    let scale = exact.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let unit = ulp(if scale > 0.0 { scale } else { 1.0 });
    if std::env::var_os("LIEBE_ORACLE_REPORT").is_some() {
        let worst = actual.iter().zip(exact).map(|(a, e)| (a - e).abs() / unit).fold(0.0, nan_max);
        eprintln!("oracle: {what}: {worst:.2} ulp (tolerance {ulps})");
    }
    for (i, (&a, &e)) in actual.iter().zip(exact).enumerate() {
        let err = (a - e).abs();
        assert!(
            err <= ulps * unit,
            "{what}[{i}]: |{a:e} − {e:e}| = {err:e} = {:.1} ulp > {ulps} ulp\n  actual = {actual:?}\n  exact  = {exact:?}",
            err / unit,
        );
    }
}

/// The spacing of `f32`s at `x`.
pub fn ulp_f32(x: f32) -> f32 {
    let x = x.abs();
    f32::from_bits(x.to_bits() + 1) - x
}

/// [`assert_ulps`] in `f32` ulps. The exact values arrive rounded to `f32`, which costs at most
/// half an ulp of the comparison.
pub fn assert_ulps_f32(actual: &[f32], exact: &[f32], ulps: f64, what: &str) {
    assert_eq!(actual.len(), exact.len(), "{what}: length");
    let scale = exact.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
    let unit = f64::from(ulp_f32(if scale > 0.0 { scale } else { 1.0 }));
    if std::env::var_os("LIEBE_ORACLE_REPORT").is_some() {
        let worst = actual
            .iter()
            .zip(exact)
            .map(|(&a, &e)| (f64::from(a) - f64::from(e)).abs() / unit)
            .fold(0.0, f64::max);
        eprintln!("oracle: {what}: {worst:.2} ulp (tolerance {ulps})");
    }
    for (i, (&a, &e)) in actual.iter().zip(exact).enumerate() {
        let err = (f64::from(a) - f64::from(e)).abs();
        assert!(
            err <= ulps * unit,
            "{what}[{i}]: |{a:e} − {e:e}| = {err:e} = {:.1} ulp > {ulps} ulp\n  actual = {actual:?}\n  exact  = {exact:?}",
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

/// `max(m, x)` that keeps NaN, so a NaN replay error fails instead of being skipped. Local
/// rather than shared: this file is also `#[path]`-included outside `tests/common`.
fn nan_max(m: f64, x: f64) -> f64 {
    if x.is_nan() || x > m { x } else { m }
}
