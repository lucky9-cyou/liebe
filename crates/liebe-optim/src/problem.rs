//! A nonlinear least-squares problem `min ½ Σᵢ ρᵢ(‖rᵢ(x)‖²)` over manifold variables.
//!
//! Factors are type-erased once, at insertion; evaluating one costs a single
//! virtual call. Residuals and Jacobian blocks are written into buffers owned
//! by the solver, so the optimization loop does not allocate.

use std::collections::HashSet;
use std::ops::{Index, IndexMut, Range};

use liebe_core::Scalar;

use crate::factor::{Factor, Jacobians, Keys};
use crate::linear::SymmetricMatrix;
use crate::loss::Loss;
use crate::manifold::Manifold;
use crate::values::{Key, Values, VarId};

/// Variables, factors and robust kernels.
pub struct Problem<S: Scalar> {
    pub(crate) values: Values<S>,
    fixed: HashSet<Key>,
    factors: Vec<Entry<S>>,
    residual_dim: usize,
}

/// One factor with its keys, block layout and slice of the residual buffer.
struct Entry<S> {
    factor: Box<dyn ErasedFactor<S>>,
    keys: Box<[Key]>,
    /// Start of each Jacobian block in the scratch buffer, then the total length.
    offsets: Box<[usize]>,
    residual: Range<usize>,
    loss: Loss<S>,
}

trait ErasedFactor<S> {
    fn residual(&self, x: &Values<S>, out: &mut [S]);
    fn jacobians(&self, x: &Values<S>, keys: &[Key], offsets: &[usize], out: &mut [S]);
}

struct Erased<F, const R: usize>(F);

impl<S: Scalar, F: Factor<S, R>, const R: usize> ErasedFactor<S> for Erased<F, R> {
    #[inline]
    fn residual(&self, x: &Values<S>, out: &mut [S]) {
        out.copy_from_slice(&self.0.residual(x).0);
    }

    #[inline]
    fn jacobians(&self, x: &Values<S>, keys: &[Key], offsets: &[usize], out: &mut [S]) {
        self.0.jacobians(x, &mut Jacobians { keys, offsets, blocks: out });
    }
}

/// Column offset of each free variable in the stacked tangent `δ`.
pub(crate) struct Layout {
    columns: Vec<Vec<Option<usize>>>,
    dim: usize,
}

impl Layout {
    /// Total tangent dimension of the free variables.
    #[inline(always)]
    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    /// Per-bucket columns, as [`Values::retract_all`] expects them.
    #[inline(always)]
    pub(crate) fn columns(&self) -> &[Vec<Option<usize>>] {
        &self.columns
    }

    #[inline(always)]
    fn column(&self, key: Key) -> Option<usize> {
        self.columns[key.bucket][key.slot]
    }
}

impl<S: Scalar> Problem<S> {
    /// An empty problem.
    pub fn new() -> Self {
        Self { values: Values::new(), fixed: HashSet::new(), factors: Vec::new(), residual_dim: 0 }
    }

    /// Adds a variable with initial value `value`.
    pub fn add_variable<M: Manifold<Scalar = S>>(&mut self, value: M) -> VarId<M> {
        self.values.insert(value)
    }

    /// Holds `id` at its current value (e.g. to fix the gauge).
    pub fn fix<M>(&mut self, id: VarId<M>) {
        self.fixed.insert(id.key());
    }

    /// Adds a factor with the squared loss.
    pub fn add_factor<F: Factor<S, R>, const R: usize>(&mut self, factor: F) {
        self.add_robust_factor(factor, Loss::Squared);
    }

    /// Adds a factor with a robust kernel.
    ///
    /// # Panics
    /// If the factor lists a variable twice.
    pub fn add_robust_factor<F: Factor<S, R>, const R: usize>(&mut self, factor: F, loss: Loss<S>) {
        let mut keys = Vec::new();
        factor.keys().for_each_key(|key| keys.push(key));
        let unique: HashSet<_> = keys.iter().collect();
        assert_eq!(unique.len(), keys.len(), "a factor must not list a variable twice");

        let offsets = core::iter::once(0)
            .chain(keys.iter().scan(0, |end, &key| {
                *end += R * self.values.dim(key);
                Some(*end)
            }))
            .collect();
        let residual = self.residual_dim..self.residual_dim + R;
        self.residual_dim = residual.end;
        self.factors.push(Entry {
            factor: Box::new(Erased::<F, R>(factor)),
            keys: keys.into(),
            offsets,
            residual,
            loss,
        });
    }

    /// The current values.
    pub fn values(&self) -> &Values<S> {
        &self.values
    }

    /// The total cost `½ Σᵢ ρᵢ(‖rᵢ‖²)` at the current values.
    pub fn cost(&self) -> S {
        self.evaluate(&self.values, &mut vec![S::ZERO; self.residual_dim])
    }

    /// Stacked residual dimension.
    pub(crate) fn residual_dim(&self) -> usize {
        self.residual_dim
    }

    /// Largest Jacobian block buffer any factor needs.
    pub(crate) fn scratch_len(&self) -> usize {
        self.factors.iter().map(|e| e.offsets[e.offsets.len() - 1]).max().unwrap_or(0)
    }

    pub(crate) fn layout(&self) -> Layout {
        let mut dim = 0;
        let columns = self
            .values
            .buckets()
            .enumerate()
            .map(|(bucket, (len, width))| {
                (0..len)
                    .map(|slot| {
                        (!self.fixed.contains(&Key { bucket, slot })).then(|| {
                            dim += width;
                            dim - width
                        })
                    })
                    .collect()
            })
            .collect();
        Layout { columns, dim }
    }

    /// Writes every residual of `x` into `residuals` and returns the cost.
    pub(crate) fn evaluate(&self, x: &Values<S>, residuals: &mut [S]) -> S {
        let mut cost = S::ZERO;
        for e in &self.factors {
            let r = &mut residuals[e.residual.clone()];
            e.factor.residual(x, r);
            cost += e.loss.rho(dot(r, r));
        }
        S::HALF * cost
    }

    /// Assembles the IRLS normal equations `H = Σ w JᵀJ` and `b = −Σ w Jᵀr` at `x`,
    /// where `residuals` already holds `r(x)` and `w = ρ'(‖r‖²)`.
    pub(crate) fn linearize(
        &self,
        x: &Values<S>,
        residuals: &[S],
        layout: &Layout,
        scratch: &mut [S],
        h: &mut SymmetricMatrix<S>,
        b: &mut [S],
    ) {
        h.fill_zero();
        b.fill(S::ZERO);
        for e in &self.factors {
            let jacobians = &mut scratch[..e.offsets[e.offsets.len() - 1]];
            jacobians.fill(S::ZERO);
            e.factor.jacobians(x, &e.keys, &e.offsets, jacobians);

            let r = &residuals[e.residual.clone()];
            let w = e.loss.weight(dot(r, r));
            let block = |k: usize| &jacobians[e.offsets[k]..e.offsets[k + 1]];

            for (a, &key_a) in e.keys.iter().enumerate() {
                let Some(col_a) = layout.column(key_a) else { continue };
                let ja = block(a);
                accumulate_gradient(ja, r, w, &mut b[col_a..]);
                for (c, &key_c) in e.keys.iter().enumerate().skip(a) {
                    let Some(col_c) = layout.column(key_c) else { continue };
                    accumulate_hessian(ja, block(c), r.len(), w, h, col_a, col_c);
                }
            }
        }
    }
}

impl<S: Scalar> Default for Problem<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: Scalar, M: Manifold<Scalar = S>> Index<VarId<M>> for Problem<S> {
    type Output = M;

    #[inline]
    fn index(&self, id: VarId<M>) -> &M {
        &self.values[id]
    }
}

impl<S: Scalar, M: Manifold<Scalar = S>> IndexMut<VarId<M>> for Problem<S> {
    #[inline]
    fn index_mut(&mut self, id: VarId<M>) -> &mut M {
        &mut self.values[id]
    }
}

/// `b −= w Jᵀ r` for one row-major `m × d` block `J`.
#[inline]
fn accumulate_gradient<S: Scalar>(j: &[S], r: &[S], w: S, b: &mut [S]) {
    let d = j.len() / r.len();
    for (row, &ri) in j.chunks_exact(d).zip(r) {
        for (bk, &jk) in b.iter_mut().zip(row) {
            *bk -= w * jk * ri;
        }
    }
}

/// `H[a, c] += w Jₐᵀ J꜀`, mirrored into `H[c, a]` off the diagonal.
#[inline]
fn accumulate_hessian<S: Scalar>(
    ja: &[S],
    jc: &[S],
    m: usize,
    w: S,
    h: &mut SymmetricMatrix<S>,
    col_a: usize,
    col_c: usize,
) {
    let (da, dc) = (ja.len() / m, jc.len() / m);
    for i in 0..da {
        for j in 0..dc {
            let v = w
                * (0..m).fold(S::ZERO, |acc, row| ja[row * da + i].mul_add(jc[row * dc + j], acc));
            h[(col_a + i, col_c + j)] += v;
            if col_a != col_c {
                h[(col_c + j, col_a + i)] += v;
            }
        }
    }
}

#[inline(always)]
fn dot<S: Scalar>(a: &[S], b: &[S]) -> S {
    a.iter().zip(b).fold(S::ZERO, |acc, (&x, &y)| x.mul_add(y, acc))
}
