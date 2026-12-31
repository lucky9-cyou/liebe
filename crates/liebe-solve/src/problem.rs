//! A nonlinear least-squares problem `min ½ Σᵢ ρᵢ(‖rᵢ(x)‖²)` over manifold variables.
//!
//! Factors are type-erased once, at insertion; evaluating one costs a single
//! virtual call. Residuals and Jacobian blocks are written into buffers owned
//! by the solver, so the optimization loop does not allocate.

use std::collections::HashSet;
use std::ops::{Index, IndexMut, Range};

use liebe::{Manifold, Scalar};

use crate::alm::{Constraint, Penalty};
use crate::factor::{Factor, Jacobians, Keys};
use crate::linear::{Block, NormalMatrix};
use crate::loss::{Loss, total_cost};
use crate::pattern::Pattern;
use crate::scaled::{Arithmetic, Scaled};
use crate::values::{Key, Values, VarId};

/// The role of a residual in the optimization problem.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Term<S> {
    Objective(Loss<S>),
    Equality,
}

/// Variables, robust objectives and equality constraints.
///
/// A variable contributes one block to the normal matrix until it is fixed.
///
/// ```
/// use liebe::{So3, Vec3};
/// use liebe_solve::Problem;
///
/// let mut problem = Problem::new();
/// let attitude = problem.add_variable(So3::<f64>::IDENTITY);
/// let position = problem.add_variable(Vec3::new(1.0, 2.0, 3.0));
/// assert_eq!(problem.pattern().dim(), 6);
/// problem.fix(attitude);
/// assert_eq!(problem.pattern().dim(), 3);
/// assert_eq!(problem[position][2], 3.0);
/// ```
pub struct Problem<S: Scalar> {
    pub(crate) values: Values<S>,
    fixed: HashSet<Key>,
    factors: Vec<Entry<S>>,
    constraints: Vec<Entry<S>>,
    objective_dim: usize,
    constraint_dim: usize,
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

impl<S: Scalar> Entry<S> {
    fn jacobians<'a>(&self, x: &Values<S>, buffer: &'a mut [S]) -> &'a [S] {
        let blocks = &mut buffer[..self.offsets[self.keys.len()]];
        blocks.fill(S::ZERO);
        self.factor.jacobians(x, &self.keys, &self.offsets, blocks);
        blocks
    }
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
///
/// Free variables are numbered as blocks in column order: block `k` starts at
/// `starts[k]`, and `starts` ends with the total dimension.
pub(crate) struct Layout {
    columns: Vec<Vec<Option<usize>>>,
    starts: Vec<usize>,
}

impl Layout {
    /// Total tangent dimension of the free variables.
    #[inline(always)]
    pub(crate) fn dim(&self) -> usize {
        self.starts[self.starts.len() - 1]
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

    /// The block index of the free variable starting at `column`.
    #[inline]
    fn block(&self, column: usize) -> usize {
        self.starts.partition_point(|&start| start < column)
    }

    /// Scalar width of each block.
    fn widths(&self) -> impl Iterator<Item = usize> + '_ {
        self.starts.windows(2).map(|w| w[1] - w[0])
    }
}

/// Buffers for one factor's Jacobian blocks and one block of `JᵀWJ`.
pub(crate) struct Workspace<S> {
    pub(crate) layout: Layout,
    jacobians: Vec<S>,
    product: Vec<S>,
}

impl<S: Scalar> Problem<S> {
    /// An empty problem.
    pub fn new() -> Self {
        Self {
            values: Values::new(),
            fixed: HashSet::new(),
            factors: Vec::new(),
            constraints: Vec::new(),
            objective_dim: 0,
            constraint_dim: 0,
        }
    }

    /// Adds a variable with initial value `value`.
    pub fn add_variable<M: Manifold<Scalar = S>>(&mut self, value: M) -> VarId<M> {
        self.values.insert(value)
    }

    /// Holds `id` at its current value (e.g. to fix the gauge).
    ///
    /// # Panics
    /// If `id` belongs to a different problem.
    pub fn fix<M>(&mut self, id: VarId<M>) {
        self.values.check(id.key());
        self.fixed.insert(id.key());
    }

    /// Imposes `c(x) = 0` in an [`AugmentedLagrangian`](crate::AugmentedLagrangian) solve.
    ///
    /// # Panics
    /// If the residual is empty, a variable is listed twice or it belongs to another problem.
    pub fn add_constraint<C: Constraint<S, R>, const R: usize>(&mut self, constraint: C) {
        self.add_term(constraint.into_factor(), Term::Equality);
    }

    /// Adds a factor with the squared loss.
    ///
    /// # Panics
    /// If the factor lists a variable twice or uses one from another problem.
    pub fn add_factor<F: Factor<S, R>, const R: usize>(&mut self, factor: F) {
        self.add_robust_factor(factor, Loss::Squared);
    }

    /// Adds a factor with a robust kernel.
    ///
    /// # Panics
    /// If the factor lists a variable twice or one from a different problem, or if the loss
    /// scale `k` is not positive and finite (see [`Loss::is_valid`]).
    pub fn add_robust_factor<F: Factor<S, R>, const R: usize>(&mut self, factor: F, loss: Loss<S>) {
        self.add_term(factor, Term::Objective(loss));
    }

    pub(crate) fn add_term<F: Factor<S, R>, const R: usize>(&mut self, factor: F, term: Term<S>) {
        let (entries, dim, loss) = match term {
            Term::Objective(loss) => {
                assert!(loss.is_valid(), "robust loss scale must be positive and finite: {loss:?}");
                (&mut self.factors, &mut self.objective_dim, loss)
            }
            Term::Equality => {
                assert!(R > 0, "a constraint needs at least one residual");
                (&mut self.constraints, &mut self.constraint_dim, Loss::Squared)
            }
        };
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
        let residual = *dim..*dim + R;
        *dim = residual.end;
        entries.push(Entry {
            factor: Box::new(Erased::<F, R>(factor)),
            keys: keys.into(),
            offsets,
            residual,
            loss,
        });
    }

    /// The current values.
    pub const fn values(&self) -> &Values<S> {
        &self.values
    }

    /// The block structure of the normal matrix `H` for the current variables,
    /// fixed variables excluded. Both factors and constraints contribute couplings.
    pub fn pattern(&self) -> Pattern {
        self.pattern_for(&self.layout())
    }

    /// The objective `½ Σᵢ ρᵢ(‖rᵢ‖²)` at the current values, excluding constraints.
    pub fn cost(&self) -> S {
        self.objective(&self.values, &mut vec![S::ZERO; self.objective_dim])
    }

    /// Number of scalar equality constraints.
    pub const fn constraint_dim(&self) -> usize {
        self.constraint_dim
    }

    fn entries(&self) -> impl Iterator<Item = &Entry<S>> {
        self.factors.iter().chain(&self.constraints)
    }

    /// Stacked residual dimension.
    pub(crate) const fn residual_dim(&self) -> usize {
        self.objective_dim + self.constraint_dim
    }

    /// One buffer reused for all factors and constraints.
    fn jacobian_buffer(&self) -> Vec<S> {
        let len = self.entries().map(|e| e.offsets[e.keys.len()]).max().unwrap_or(0);
        vec![S::ZERO; len]
    }

    /// Buffers large enough for every factor's linearization.
    pub(crate) fn workspace(&self) -> Workspace<S> {
        let width = self.values.buckets().map(|(_, width)| width).max();
        Workspace {
            layout: self.layout(),
            jacobians: self.jacobian_buffer(),
            product: vec![S::ZERO; width.unwrap_or(0).pow(2)],
        }
    }

    /// The block structure of `H`: free variables coupled by a shared factor.
    pub(crate) fn pattern_for(&self, layout: &Layout) -> Pattern {
        let mut couplings = Vec::new();
        let mut blocks = Vec::new();
        for e in self.entries() {
            blocks.clear();
            blocks.extend(
                e.keys.iter().filter_map(|&key| layout.column(key)).map(|c| layout.block(c)),
            );
            for (a, &ba) in blocks.iter().enumerate() {
                couplings.extend(blocks[a + 1..].iter().map(|&bc| (ba, bc)));
            }
        }
        Pattern::new(layout.widths(), couplings)
    }

    fn layout(&self) -> Layout {
        let mut dim = 0;
        let mut starts = Vec::new();
        let columns = self
            .values
            .buckets()
            .enumerate()
            .map(|(bucket, (len, width))| {
                (0..len)
                    .map(|slot| {
                        let key = Key { owner: self.values.owner(), bucket, slot };
                        (!self.fixed.contains(&key)).then(|| {
                            starts.push(dim);
                            dim += width;
                            dim - width
                        })
                    })
                    .collect()
            })
            .collect();
        starts.push(dim);
        Layout { columns, starts }
    }

    /// Objective cost and `μ₀ max(1, tr(JᵀWJ) / tr(CᵀC))` over free variables.
    pub(crate) fn initial_cost_and_penalty(&self, floor: S) -> (S, S) {
        let mut residuals = vec![S::ZERO; self.objective_dim];
        let cost = self.objective(&self.values, &mut residuals);
        if self.constraints.is_empty() || self.factors.is_empty() {
            return (cost, floor);
        }

        // The individual diagonal entries can fit while their sum overflows.
        // Keep both traces scaled until after division and multiplication by μ₀.
        let mut buffer = self.jacobian_buffer();
        let zero = Scaled::from(S::ZERO);
        let mut trace = |e: &Entry<S>| {
            let blocks = e.jacobians(&self.values, &mut buffer);
            let mut total = zero;
            for (&key, offset) in e.keys.iter().zip(e.offsets.windows(2)) {
                if self.fixed.contains(&key) {
                    continue;
                }
                for &j in &blocks[offset[0]..offset[1]] {
                    let j = Scaled::from(j);
                    total = total + j * j;
                }
            }
            total
        };
        let objective = self.factors.iter().fold(zero, |sum, e| {
            let r = &residuals[e.residual.clone()];
            sum + Scaled::from(e.loss.weight(dot(r, r))) * trace(e)
        });
        let constraints = self.constraints.iter().fold(zero, |sum, e| sum + trace(e));
        let mu = if !objective.is_finite() || !constraints.is_finite() {
            S::lit(f64::NAN)
        } else if constraints.is_zero() {
            floor
        } else {
            let scaled = (Scaled::from(floor) * (objective / constraints)).value();
            if scaled < floor || scaled > S::MAX { floor } else { scaled }
        };
        (cost, mu)
    }

    /// Stacks `c(x)` in constraint insertion order.
    pub(crate) fn constraints(&self, x: &Values<S>, c: &mut [S]) {
        for e in &self.constraints {
            e.factor.residual(x, &mut c[e.residual.clone()]);
        }
    }

    /// `F(x) + μ/2 ‖c(x) + λ/μ‖²`, with the shifted constraints after the objective residuals.
    pub(crate) fn evaluate(&self, x: &Values<S>, residuals: &mut [S], penalty: &Penalty<S>) -> S {
        let (r, c) = residuals.split_at_mut(self.objective_dim);
        let cost = self.objective(x, r);
        self.constraints(x, c);
        for (ci, &multiplier) in c.iter_mut().zip(&penalty.multipliers) {
            *ci += multiplier / penalty.mu;
        }
        cost + S::HALF * penalty.mu * dot(c, c)
    }

    fn objective(&self, x: &Values<S>, residuals: &mut [S]) -> S {
        total_cost(self.factors.iter().map(|e| {
            let r = &mut residuals[e.residual.clone()];
            e.factor.residual(x, r);
            (e.loss, dot(r, r))
        }))
    }

    /// Assembles the IRLS normal equations `H = Σ w JᵀJ` and `b = −Σ w Jᵀr` at `x`,
    /// where `residuals` already holds `r(x)` and `w = ρ'(‖r‖²)`.
    ///
    /// Each pair of free variables in a factor contributes one block
    /// `w J_loᵀ J_hi`, ordered so that it lies at or above the diagonal.
    pub(crate) fn linearize<H: NormalMatrix<S>>(
        &self,
        residuals: &[S],
        mu: S,
        workspace: &mut Workspace<S>,
        h: &mut H,
        b: &mut [S],
    ) {
        h.fill_zero();
        b.fill(S::ZERO);
        let layout = &workspace.layout;
        let (r, constraints) = residuals.split_at(self.objective_dim);
        let objective = self.factors.iter().map(|e| {
            let r = &r[e.residual.clone()];
            (e, r, e.loss.weight(dot(r, r)))
        });
        let equalities = self.constraints.iter().map(|e| (e, &constraints[e.residual.clone()], mu));
        for (e, r, w) in objective.chain(equalities) {
            let jacobians = e.jacobians(&self.values, &mut workspace.jacobians);

            let block = |k: usize| &jacobians[e.offsets[k]..e.offsets[k + 1]];

            for (a, &key_a) in e.keys.iter().enumerate() {
                let Some(col_a) = layout.column(key_a) else { continue };
                accumulate_gradient(block(a), r, w, &mut b[col_a..]);
                for (c, &key_c) in e.keys.iter().enumerate().skip(a) {
                    let Some(col_c) = layout.column(key_c) else { continue };
                    let ((lo, row), (hi, col)) = if col_a <= col_c {
                        ((a, col_a), (c, col_c))
                    } else {
                        ((c, col_c), (a, col_a))
                    };
                    let (j_lo, j_hi) = (block(lo), block(hi));
                    let cols = j_hi.len() / r.len();
                    let product = &mut workspace.product[..j_lo.len() / r.len() * cols];
                    weighted_gram(j_lo, j_hi, r.len(), w, product);
                    h.add(Block { row, col, cols, values: product });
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

/// `out = w J_loᵀ J_hi` for row-major `m × d_lo` and `m × d_hi` blocks.
#[inline]
fn weighted_gram<S: Scalar>(j_lo: &[S], j_hi: &[S], m: usize, w: S, out: &mut [S]) {
    let (d_lo, d_hi) = (j_lo.len() / m, j_hi.len() / m);
    for i in 0..d_lo {
        for j in 0..d_hi {
            let sum = (0..m)
                .fold(S::ZERO, |acc, row| j_lo[row * d_lo + i].mul_add(j_hi[row * d_hi + j], acc));
            out[i * d_hi + j] = w * sum;
        }
    }
}

#[inline(always)]
fn dot<S: Scalar>(a: &[S], b: &[S]) -> S {
    a.iter().zip(b).fold(S::ZERO, |acc, (&x, &y)| x.mul_add(y, acc))
}
