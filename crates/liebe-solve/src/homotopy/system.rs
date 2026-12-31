//! Polynomial systems and the homotopies between them.

use liebe_core::Scalar;

use super::{Complex, Jet, Ring};

/// A square system `F(x) = 0` of `N` polynomial equations in `N` unknowns, written once over
/// any [`Ring`]; Jacobians come from evaluating it over [`Jet`]s.
pub trait System<S: Scalar, const N: usize> {
    /// `F(x)`.
    fn evaluate<T: Ring<S>>(&self, x: &[T; N]) -> [T; N];
}

/// A family `F(x; p) = 0` of square systems with `P` complex parameters, polynomial in both.
pub trait ParametricSystem<S: Scalar, const N: usize, const P: usize> {
    /// `F(x; p)`.
    fn evaluate<T: Ring<S>>(&self, x: &[T; N], p: &[T; P]) -> [T; N];
}

/// One member `F(·; p)` of a [`ParametricSystem`], as a [`System`].
#[derive(Clone, Copy, Debug)]
pub struct Instance<'a, S, F, const P: usize> {
    family: &'a F,
    parameters: [Complex<S>; P],
}

impl<'a, S: Scalar, F, const P: usize> Instance<'a, S, F, P> {
    /// The member of `family` at `parameters`.
    pub const fn new(family: &'a F, parameters: [Complex<S>; P]) -> Self {
        Self { family, parameters }
    }
}

impl<S: Scalar, const N: usize, const P: usize, F: ParametricSystem<S, N, P>> System<S, N>
    for Instance<'_, S, F, P>
{
    fn evaluate<T: Ring<S>>(&self, x: &[T; N]) -> [T; N] {
        self.family.evaluate(x, &self.parameters.map(T::constant))
    }
}

/// `H(x, t)` with its partial derivatives, at one point of a homotopy.
#[derive(Clone, Copy, Debug)]
pub struct Evaluation<S, const N: usize> {
    /// `H(x, t)`.
    pub value: [Complex<S>; N],
    /// `∂H/∂x`, row-major: `jacobian[i][j] = ∂Hᵢ/∂xⱼ`.
    pub jacobian: [[Complex<S>; N]; N],
    /// `∂H/∂t`.
    pub rate: [Complex<S>; N],
}

/// A homotopy `H(x, t)` from a start system at `t = 0` to a target system at `t = 1`; `t` is
/// complex so endgames can circle `t = 1`.
pub trait Homotopy<S: Scalar, const N: usize> {
    /// `H`, `∂H/∂x` and `∂H/∂t` at `(x, t)`.
    fn evaluate(&self, x: &[Complex<S>; N], t: Complex<S>) -> Evaluation<S, N>;
}

/// `F(x)` and `∂F/∂x` in one forward-mode pass.
pub(crate) fn linearize<S: Scalar, const N: usize>(
    f: impl FnOnce(&[Jet<S, N>; N]) -> [Jet<S, N>; N],
    x: &[Complex<S>; N],
) -> ([Complex<S>; N], [[Complex<S>; N]; N]) {
    let seeded: [Jet<S, N>; N] = core::array::from_fn(|j| Jet::variable(x[j], j));
    let jets = f(&seeded);
    (jets.map(|j| j.value), jets.map(|j| j.partials))
}

/// The straight line `H(x, t) = (1 − t)·γ·G(x) + t·F(x)` from a start system `G` to a target
/// `F`, with the "gamma trick": a generic complex `γ` keeps every path away from the finitely
/// many `t` where `∂H/∂x` is singular, so paths neither cross nor stall before `t = 1`.
#[derive(Clone, Copy, Debug)]
pub struct StraightLine<'a, S, G, F> {
    start: &'a G,
    target: &'a F,
    gamma: Complex<S>,
}

impl<'a, S: Scalar, G, F> StraightLine<'a, S, G, F> {
    /// The homotopy from `start` to `target` with a fixed generic `γ` (angle `2π/φ²` with the
    /// golden ratio `φ`, as irrational as it gets).
    pub fn new(start: &'a G, target: &'a F) -> Self {
        Self::with_gamma(start, target, Complex::polar(S::ONE, S::lit(2.399_963_229_728_653)))
    }

    /// The homotopy with an explicit `γ`.
    pub const fn with_gamma(start: &'a G, target: &'a F, gamma: Complex<S>) -> Self {
        Self { start, target, gamma }
    }
}

impl<S: Scalar, const N: usize, G: System<S, N>, F: System<S, N>> Homotopy<S, N>
    for StraightLine<'_, S, G, F>
{
    fn evaluate(&self, x: &[Complex<S>; N], t: Complex<S>) -> Evaluation<S, N> {
        let (g, dg) = linearize(|x| self.start.evaluate(x), x);
        let (f, df) = linearize(|x| self.target.evaluate(x), x);
        let a = (Complex::ONE - t) * self.gamma;
        Evaluation {
            value: core::array::from_fn(|i| a * g[i] + t * f[i]),
            jacobian: core::array::from_fn(|i| {
                core::array::from_fn(|j| a * dg[i][j] + t * df[i][j])
            }),
            rate: core::array::from_fn(|i| f[i] - self.gamma * g[i]),
        }
    }
}

/// The parameter homotopy `H(x, t) = F(x; p₀ + τ(t)·(p₁ − p₀))`.
///
/// Started from all isolated solutions of a generic member `F(·; p₀)` — found once, by any
/// method — it reaches every isolated solution of `F(·; p₁)`: the path from a random complex
/// `p₀` misses the discriminant (complex codimension one) with probability one. Every query
/// then tracks only the generic solution count, not a Bézout number.
///
/// `τ(t) = γt / (1 + (γ − 1)t)` keeps the ends (`τ(0) = 0`, `τ(1) = 1`) and, for `γ ≠ 1`,
/// bends the route through complex parameters: a path that passed too close to the
/// discriminant can be retried along a nearby route ([`ParameterPath::with_gamma`]).
#[derive(Clone, Copy, Debug)]
pub struct ParameterPath<'a, S, F, const P: usize> {
    family: &'a F,
    from: [Complex<S>; P],
    to: [Complex<S>; P],
    gamma: Complex<S>,
}

impl<'a, S: Scalar, F, const P: usize> ParameterPath<'a, S, F, P> {
    /// The straight homotopy within `family` from parameters `from` to `to`.
    pub const fn new(family: &'a F, from: [Complex<S>; P], to: [Complex<S>; P]) -> Self {
        Self::with_gamma(family, from, to, Complex::ONE)
    }

    /// The homotopy along the route bent by `γ`.
    pub const fn with_gamma(
        family: &'a F,
        from: [Complex<S>; P],
        to: [Complex<S>; P],
        gamma: Complex<S>,
    ) -> Self {
        Self { family, from, to, gamma }
    }
}

impl<S: Scalar, const N: usize, const P: usize, F: ParametricSystem<S, N, P>> Homotopy<S, N>
    for ParameterPath<'_, S, F, P>
{
    fn evaluate(&self, x: &[Complex<S>; N], t: Complex<S>) -> Evaluation<S, N> {
        let denominator = Complex::ONE + (self.gamma - Complex::ONE) * t;
        let tau = self.gamma * t / denominator;
        let rate_of_tau = self.gamma / (denominator * denominator);
        let p: [Complex<S>; P] =
            core::array::from_fn(|k| self.from[k] + tau * (self.to[k] - self.from[k]));
        let (value, jacobian) = linearize(
            |x| {
                let p = p.map(Jet::constant);
                self.family.evaluate(x, &p)
            },
            x,
        );
        // dH/dt = ∂F/∂p · (p₁ − p₀) · dτ/dt: one more pass with a single tangent direction.
        let x = x.map(Jet::<S, 1>::constant);
        let p: [Jet<S, 1>; P] =
            core::array::from_fn(|k| Jet::new(p[k], [(self.to[k] - self.from[k]) * rate_of_tau]));
        let rate = self.family.evaluate(&x, &p).map(|j| j.partials[0]);
        Evaluation { value, jacobian, rate }
    }
}
