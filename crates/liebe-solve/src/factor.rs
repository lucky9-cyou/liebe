//! Residual factors and their Jacobian blocks.

use liebe_core::{Manifold, Matrix, Scalar, Tangent, Vector};

use crate::values::{Key, Values, VarId};

/// A residual `r(x) ∈ ℝᴿ` over a few variables.
///
/// Whitening (the square-root information) belongs inside `r`. Jacobians are
/// taken with respect to the right perturbation of each variable,
/// `∂r(x ⊞ δ)/∂δ` at `δ = 0`.
///
/// ```
/// use liebe_core::{LieGroup, LieJacobian, So3, Vector};
/// use liebe_solve::{Factor, Jacobians, Keys, Values, VarId};
///
/// /// `r = log(R̄⁻¹ R)`.
/// struct Prior {
///     rotation: VarId<So3<f64>>,
///     measured: So3<f64>,
/// }
///
/// impl Factor<f64, 3> for Prior {
///     fn keys(&self) -> impl Keys {
///         self.rotation
///     }
///
///     fn residual(&self, x: &Values<f64>) -> Vector<f64, 3> {
///         (self.measured.inverse() * x[self.rotation]).log()
///     }
///
///     /// `∂r/∂δ = J_r⁻¹(r)`.
///     fn jacobians(&self, x: &Values<f64>, j: &mut Jacobians<f64, 3>) {
///         j.set(self.rotation, So3::right_jacobian_inv(self.residual(x)));
///     }
/// }
/// ```
pub trait Factor<S: Scalar, const R: usize>: 'static {
    /// The variables, as a [`VarId`], a tuple of them, or an array.
    fn keys(&self) -> impl Keys;

    /// The residual `r(x)`.
    fn residual(&self, x: &Values<S>) -> Vector<S, R>;

    /// Writes `∂r/∂δ` for each variable into `j`. Blocks left unset are zero.
    fn jacobians(&self, x: &Values<S>, j: &mut Jacobians<'_, S, R>);
}

/// The variables a factor depends on, in Jacobian-block order.
pub trait Keys {
    /// Calls `f` on each key.
    fn for_each_key(self, f: impl FnMut(Key));
}

impl<M> Keys for VarId<M> {
    #[inline]
    fn for_each_key(self, mut f: impl FnMut(Key)) {
        f(self.key());
    }
}

impl<M, const N: usize> Keys for [VarId<M>; N] {
    #[inline]
    fn for_each_key(self, f: impl FnMut(Key)) {
        self.map(VarId::key).into_iter().for_each(f);
    }
}

macro_rules! tuple_keys {
    ($($m:ident)+) => {
        impl<$($m: Keys),+> Keys for ($($m,)+) {
            #[inline]
            #[allow(non_snake_case)]
            fn for_each_key(self, mut f: impl FnMut(Key)) {
                let ($($m,)+) = self;
                $($m.for_each_key(&mut f);)+
            }
        }
    };
}

tuple_keys!(A);
tuple_keys!(A B);
tuple_keys!(A B C);
tuple_keys!(A B C D);
tuple_keys!(A B C D E);
tuple_keys!(A B C D E F);

/// The Jacobian blocks of one factor, stored row-major and back to back.
pub struct Jacobians<'a, S, const R: usize> {
    pub(crate) keys: &'a [Key],
    pub(crate) offsets: &'a [usize],
    pub(crate) blocks: &'a mut [S],
}

impl<S: Scalar, const R: usize> Jacobians<'_, S, R> {
    /// Sets `∂r/∂δ` for the variable `id`, checking its `R × D` shape at compile time.
    ///
    /// A frame tag leaves the number of columns unchanged. A rigid transform needs six.
    ///
    /// ```compile_fail
    /// use liebe::frames::{Transform, frames};
    /// use liebe::Matrix;
    /// use liebe_solve::{Jacobians, VarId};
    /// frames!(World, Camera);
    /// fn wrong(j: &mut Jacobians<f64, 3>, pose: VarId<Transform<World, Camera>>) {
    ///     j.set(pose, Matrix::<f64, 3, 3>::identity());
    /// }
    /// ```
    ///
    /// # Panics
    /// If `id` is not one of the factor's keys.
    #[inline]
    pub fn set<M, const D: usize>(&mut self, id: VarId<M>, block: Matrix<S, R, D>)
    where
        M: Manifold<Scalar = S>,
        M::Tangent: Tangent<Coordinates = Vector<S, D>>,
    {
        const { assert!(M::Tangent::DIM == D) }
        let k =
            self.keys.iter().position(|&key| key == id.key()).expect("not a key of this factor");
        let start = self.offsets[k];
        let (rows, _) = self.blocks[start..start + R * D].as_chunks_mut::<D>();
        rows.copy_from_slice(&block.0);
    }

    /// Adds to `∂r/∂δ` for the variable `id`, for factors that reach one variable along
    /// several paths (the blocks start at zero).
    ///
    /// # Panics
    /// If `id` is not one of the factor's keys.
    #[inline]
    pub(crate) fn add<M, const D: usize>(&mut self, id: VarId<M>, block: Matrix<S, R, D>)
    where
        M: Manifold<Scalar = S>,
        M::Tangent: Tangent<Coordinates = Vector<S, D>>,
    {
        const { assert!(M::Tangent::DIM == D) }
        let k =
            self.keys.iter().position(|&key| key == id.key()).expect("not a key of this factor");
        let start = self.offsets[k];
        let (rows, _) = self.blocks[start..start + R * D].as_chunks_mut::<D>();
        for (row, added) in rows.iter_mut().zip(&block.0) {
            row.iter_mut().zip(added).for_each(|(x, &a)| *x += a);
        }
    }
}
