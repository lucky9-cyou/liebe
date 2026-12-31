//! Linear-product start systems: every equation a product of random affine factors.

use std::vec::Vec;

use liebe_core::Scalar;

use super::dense::solve_in_place;
use super::{Complex, Ring, System};

/// A start system whose `j`-th equation is a product of affine factors `aᵀx_g + b`, each in
/// the variables of one group `g`.
///
/// Matching the multidegree of a target system — its degree in each variable group — the
/// start system has exactly the multihomogeneous Bézout number of solutions, all regular and
/// all found by small linear solves ([`LinearProduct::solutions`]). One group of all
/// variables gives the total-degree homotopy.
#[derive(Clone, Debug)]
pub struct LinearProduct<S, const N: usize> {
    groups: Vec<Vec<usize>>,
    equations: [Vec<Factor<S>>; N],
}

#[derive(Clone, Debug)]
struct Factor<S> {
    group: usize,
    coefficients: Vec<Complex<S>>,
    constant: Complex<S>,
}

impl<S: Scalar, const N: usize> LinearProduct<S, N> {
    /// The total-degree start system for equations of the given degrees: `∏ dⱼ` solutions.
    pub fn total_degree(degrees: [usize; N], seed: u64) -> Self {
        Self::multihomogeneous(&[(0..N).collect()], degrees.map(|d| [d]).as_slice(), seed)
    }

    /// The start system for variable `groups` (a partition of `0..N`) and per-equation
    /// `degrees[j][g]`, the degree of equation `j` in group `g`; coefficients are random
    /// complex numbers drawn from `seed`.
    ///
    /// # Panics
    /// If `groups` is not a partition of `0..N` or `degrees` has the wrong shape.
    pub fn multihomogeneous<const G: usize>(
        groups: &[Vec<usize>; G],
        degrees: &[[usize; G]],
        seed: u64,
    ) -> Self {
        let mut seen = [false; N];
        for &v in groups.iter().flatten() {
            assert!(v < N && !seen[v], "groups must partition the {N} variables");
            seen[v] = true;
        }
        assert!(seen.iter().all(|&s| s), "groups must partition the {N} variables");
        assert_eq!(degrees.len(), N, "one degree row per equation");
        let mut rng = Rng(seed);
        let equations = core::array::from_fn(|j| {
            (0..G)
                .flat_map(|g| core::iter::repeat_n(g, degrees[j][g]))
                .map(|group| Factor {
                    group,
                    coefficients: groups[group].iter().map(|_| rng.complex()).collect(),
                    constant: rng.complex(),
                })
                .collect()
        });
        Self { groups: groups.to_vec(), equations }
    }

    /// All solutions: one per choice of a factor from every equation that leaves each group
    /// with as many factors as it has variables, each a set of small linear solves.
    pub fn solutions(&self) -> Vec<[Complex<S>; N]> {
        let mut chosen = Vec::with_capacity(N);
        let mut load = vec![0; self.groups.len()];
        let mut out = Vec::new();
        self.choose(&mut chosen, &mut load, &mut out);
        out
    }

    fn choose(&self, chosen: &mut Vec<usize>, load: &mut [usize], out: &mut Vec<[Complex<S>; N]>) {
        let j = chosen.len();
        if j == N {
            if let Some(x) = self.solve_choice(chosen) {
                out.push(x);
            }
            return;
        }
        for (k, factor) in self.equations[j].iter().enumerate() {
            let g = factor.group;
            if load[g] < self.groups[g].len() {
                load[g] += 1;
                chosen.push(k);
                self.choose(chosen, load, out);
                chosen.pop();
                load[g] -= 1;
            }
        }
    }

    /// The point where the chosen factors vanish, group by group.
    fn solve_choice(&self, chosen: &[usize]) -> Option<[Complex<S>; N]> {
        let mut x = [Complex::ZERO; N];
        for (g, variables) in self.groups.iter().enumerate() {
            let rows: Vec<&Factor<S>> =
                (0..N).map(|j| &self.equations[j][chosen[j]]).filter(|f| f.group == g).collect();
            let mut a: Vec<Complex<S>> =
                rows.iter().flat_map(|f| f.coefficients.iter().copied()).collect();
            let mut b: Vec<Complex<S>> = rows.iter().map(|f| -f.constant).collect();
            solve_in_place(&mut a, &mut b)?;
            for (&v, value) in variables.iter().zip(b) {
                x[v] = value;
            }
        }
        Some(x)
    }
}

impl<S: Scalar, const N: usize> System<S, N> for LinearProduct<S, N> {
    fn evaluate<T: Ring<S>>(&self, x: &[T; N]) -> [T; N] {
        core::array::from_fn(|j| {
            self.equations[j].iter().fold(T::real(S::ONE), |product, f| {
                let affine = self.groups[f.group]
                    .iter()
                    .zip(&f.coefficients)
                    .fold(T::constant(f.constant), |sum, (&v, &a)| sum + T::constant(a) * x[v]);
                product * affine
            })
        })
    }
}

/// SplitMix64: deterministic random complex coefficients.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rng(pub(crate) u64);

impl Rng {
    pub(crate) const fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[-1, 1)`.
    pub(crate) fn uniform<S: Scalar>(&mut self) -> S {
        S::lit((self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0)
    }

    /// Uniform on the unit circle: a generic complex coefficient of modulus one.
    pub(crate) fn complex<S: Scalar>(&mut self) -> Complex<S> {
        Complex::polar(S::ONE, S::PI * self.uniform())
    }
}
