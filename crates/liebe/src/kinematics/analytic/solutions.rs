//! Fixed-capacity solution sets.

/// Whether a solution satisfies its equation exactly or only in the least-squares sense.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    /// The equation holds (up to rounding).
    Exact,
    /// No exact solution exists; this one minimizes the residual.
    LeastSquares,
}

impl Fit {
    /// `Exact` only if both are.
    #[inline(always)]
    #[must_use]
    pub const fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::Exact, Self::Exact) => Self::Exact,
            _ => Self::LeastSquares,
        }
    }
}

/// Up to `N` solutions of one problem, all with the same [`Fit`], on the stack.
#[derive(Clone, Copy, Debug, PartialEq)]
#[must_use]
pub struct Solutions<T, const N: usize> {
    items: [Option<T>; N],
    len: usize,
    fit: Fit,
}

impl<T: Copy, const N: usize> Solutions<T, N> {
    /// An empty set whose members will have the given fit.
    #[inline(always)]
    pub const fn new(fit: Fit) -> Self {
        Self { items: [None; N], len: 0, fit }
    }

    /// A set with one member.
    ///
    /// # Panics
    /// If the capacity `N` is zero.
    #[inline(always)]
    pub const fn one(value: T, fit: Fit) -> Self {
        let mut solutions = Self::new(fit);
        solutions.push(value);
        solutions
    }

    /// Appends a solution.
    ///
    /// # Panics
    /// If the set already holds `N` solutions.
    #[inline(always)]
    pub const fn push(&mut self, value: T) {
        self.items[self.len] = Some(value);
        self.len += 1;
    }

    /// How well the members satisfy the problem.
    #[inline(always)]
    pub const fn fit(&self) -> Fit {
        self.fit
    }

    /// The number of solutions.
    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// No solutions at all.
    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The `i`-th solution.
    #[inline(always)]
    pub fn get(&self, i: usize) -> Option<T> {
        self.items.get(i).copied().flatten()
    }

    /// The solutions in order.
    #[inline(always)]
    pub fn iter(&self) -> impl Iterator<Item = T> + '_ {
        self.items[..self.len].iter().flatten().copied()
    }
}

impl<T: Copy, const N: usize> IntoIterator for Solutions<T, N> {
    type Item = T;
    type IntoIter = core::iter::Flatten<core::array::IntoIter<Option<T>, N>>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.items.into_iter().flatten()
    }
}
