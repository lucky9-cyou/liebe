//! Affine outer approximation of a product of exponentials on a joint box.

use core::array;

use liebe::kinematics::Screw;
use liebe::{Matrix, Se3, Vector};

use super::interval::{Interval as I, norm};
use super::{Direction, GlobalIk, GlobalIkError, JointBox};

/// The top three rows of a homogeneous transform or its derivative.
#[derive(Clone, Copy, Debug)]
pub(super) struct Block(Matrix<I, 3, 4>);

impl Block {
    fn new(f: impl Fn(usize, usize) -> I) -> Self {
        Self(Matrix(array::from_fn(|i| array::from_fn(|j| f(i, j)))))
    }

    pub(super) fn pose(pose: Se3<f64>, weight: f64) -> Self {
        let matrix = pose.to_matrix();
        Self::new(|i, j| {
            let x = I::point(matrix[i][j]);
            if j == 3 { x } else { x * I::point(weight) }
        })
    }

    /// `[scale · ω]×` and `scale · v`. Scale before multiplying by a large moment arm.
    fn generator(screw: Screw<f64>, scale: f64) -> Self {
        let k = screw.omega().skew();
        let v = screw.v();
        Self::new(|i, j| I::point(scale) * I::point(if j == 3 { v[i] } else { k[i][j] }))
    }

    /// `[K₃₂, K₁₃, K₂₁]` from a scaled generator.
    fn angular(self) -> impl Iterator<Item = I> + Clone {
        [self.0[2][1], self.0[0][2], self.0[1][0]].into_iter()
    }

    /// `R X + [0 | t] h`, with `h = 1` for poses and `h = 0` for derivatives.
    fn product(self, rhs: Self, h: I) -> Self {
        Self::new(|i, j| {
            let shift = if j == 3 { self.0[i][3] * h } else { I::ZERO };
            (0..3).fold(shift, |sum, k| sum + self.0[i][k] * rhs.0[k][j])
        })
    }

    pub(super) fn norm(self) -> f64 {
        norm(self.0.iter().flatten().copied())
    }

    fn inner(self, y: &Direction) -> I {
        self.0
            .iter()
            .flatten()
            .zip(y.iter().flatten())
            .fold(I::ZERO, |sum, (&x, &y)| sum + x * I::point(y))
    }

    pub(super) fn midpoint(self) -> Direction {
        Matrix::from_fn(|i, j| self.0[i][j].midpoint())
    }
}

/// `A' = cos(θt), B' = A, C' = B`, with zero initial values and `A = t − θ² C`.
///
/// Integrating `|cos| ≤ 1` bounds `|A|, |B|, |C|` by `t, t², t³` on `0 ≤ t ≤ 1`.
/// At unit scale 27 halvings bound the initial truncation in A by 2⁻⁵⁴ |h|.
/// The doubling identities are exact even for translation and need no trig library.
fn integrals(theta_squared: I) -> (I, I, I) {
    const HALVINGS: usize = 27;
    let h = I::point(1.0 / f64::from(1 << HALVINGS));
    let h_squared = h * h;
    let mut c = I::symmetric((h_squared * h).magnitude());
    let mut b = I::symmetric(h_squared.magnitude());
    let mut a = h - theta_squared * c;
    let (one, two) = (I::point(1.0), I::point(2.0));
    for _ in 0..HALVINGS {
        (a, b, c) = (two * a * (one - theta_squared * b), two * a * a, two * (c + a * b));
    }
    (a, b, c)
}

/// `exp(S q) = [I + A K + B K² | u + B K u + C K² u]`, `K = [qω]×`, `u = qv`.
fn motion(screw: Screw<f64>, q: f64) -> Block {
    // Put q in the generator. Integrating to q would form q³ even for a slide.
    let generator = Block::generator(screw, q);
    let theta_squared = generator.angular().fold(I::ZERO, |sum, x| sum + x * x);
    let (a, b, c) = integrals(theta_squared);
    let square = generator.product(generator, I::ZERO);
    let cube = generator.product(square, I::ZERO);
    Block::new(|i, j| {
        if j == 3 {
            generator.0[i][j] + b * square.0[i][j] + c * cube.0[i][j]
        } else {
            I::point(f64::from(i == j)) + a * generator.0[i][j] + b * square.0[i][j]
        }
    })
}

/// `r(c + h ⊙ x) ∈ a + B x + ρ Ball`, for `‖x‖∞ ≤ 1`.
pub(super) struct Envelope<const N: usize> {
    pub(super) a: Block,
    pub(super) b: [Block; N],
    pub(super) radius: f64,
}

impl<const N: usize> GlobalIk<'_, N> {
    pub(super) fn upper_bound(&self, q: Vector<f64, N>) -> Result<f64, GlobalIkError> {
        let mut pose = self.home;
        for i in (0..N).rev() {
            pose = motion(self.chain.screws()[i], q[i]).product(pose, I::point(1.0));
        }
        let upper = self.residual(pose).norm();
        if upper.is_finite() { Ok(upper) } else { Err(GlobalIkError::NonFinite) }
    }

    fn residual(&self, pose: Block) -> Block {
        Block::new(|i, j| pose.0[i][j] - self.goal.0[i][j])
    }

    pub(super) fn envelope(&self, domain: JointBox<N>) -> Result<Envelope<N>, GlobalIkError> {
        let screws = self.chain.screws();
        let centre = domain.centre();
        let h = domain.radii();
        let motions: [Block; N] = array::from_fn(|i| motion(screws[i], centre[i]));
        let mut pose = self.home;
        let mut b = [pose; N];
        let (mut radius, mut tail) = (I::ZERO, I::ZERO);

        for i in (0..N).rev() {
            pose = motions[i].product(pose, I::point(1.0));
            let generator = Block::generator(screws[i], h[i]);
            b[i] = generator.product(pose, I::point(1.0));

            // At joint i, rotating the downstream remainder preserves its norm.
            // The mixed term rotates its linear part by at most hᵢ ‖ωᵢ‖. Along the
            // joint's own orbit the acceleration is ωᵢ × velocity, of constant norm.
            let angle = I::point(norm(generator.angular()));
            let travel = I::point(b[i].norm());
            radius = radius + angle * (tail + I::point(0.5) * travel);
            tail = tail + travel;
        }
        let mut prefix = Block::pose(Se3::IDENTITY, 1.0);
        for i in 0..N {
            b[i] = prefix.product(b[i], I::ZERO);
            prefix = prefix.product(motions[i], I::ZERO);
        }

        let a = self.residual(pose);
        if !radius.finite()
            || !a.norm().is_finite()
            || b.iter().any(|column| !column.norm().is_finite())
        {
            return Err(GlobalIkError::NonFinite);
        }
        Ok(Envelope { a, b, radius: radius.upper })
    }
}

impl<const N: usize> Envelope<N> {
    /// `‖r‖ ≥ (⟨a,y⟩ − Σ |⟨Bᵢ,y⟩|) / ‖y‖ − ρ` by Cauchy–Schwarz.
    pub(super) fn lower_bound(&self, y: &Direction) -> Result<f64, GlobalIkError> {
        // Any direction works. Keep its 1-norm below one to avoid overflow
        // in the support products even at the largest length scales.
        let scale = y.iter().flatten().fold(1.0, |sum, x| sum + x.abs());
        if !scale.is_finite() {
            return Err(GlobalIkError::NonFinite);
        }
        let y = y.map(|x| x / scale);
        let mut support = self.a.inner(&y).lower;
        if !support.is_finite() {
            return Err(GlobalIkError::NonFinite);
        }
        for column in &self.b {
            let penalty = column.inner(&y).magnitude();
            if !penalty.is_finite() {
                return Err(GlobalIkError::NonFinite);
            }
            // Remaining terms can only reduce support, also covering y = 0.
            if support <= penalty {
                return Ok(0.0);
            }
            support = (support - penalty).next_down();
        }
        let length = norm(y.iter().flatten().copied().map(I::point));
        let lower = ((support / length).next_down() - self.radius).next_down();
        if !lower.is_finite() {
            return Err(GlobalIkError::NonFinite);
        }
        Ok(if lower > 0.0 { lower } else { 0.0 })
    }
}
