//! Block sparsity of the normal equations.
//!
//! The structure of `H = JᵀWJ` depends only on which variables share a factor,
//! never on values, so it is computed once per solve from the factor keys and
//! every Levenberg–Marquardt iteration refills the same slots.

/// Which variable blocks of `H` may be nonzero.
///
/// Block `k` spans the scalar columns `start(k)..start(k) + width(k)` and is
/// always coupled to itself. Off-diagonal couplings are kept above the
/// diagonal: [`above(c)`](Self::above) lists, sorted, every block `r < c` that
/// shares a factor with block `c`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pattern {
    /// Scalar start of each block, then the total dimension.
    starts: Vec<usize>,
    above: Vec<Vec<usize>>,
}

impl Default for Pattern {
    fn default() -> Self {
        Self::new([], [])
    }
}

impl Pattern {
    /// The pattern of blocks with the given `widths`, coupled pairwise by
    /// `couplings` (in either order; repeats and self-couplings are harmless).
    ///
    /// # Panics
    /// If a coupling names a block that does not exist.
    pub fn new(
        widths: impl IntoIterator<Item = usize>,
        couplings: impl IntoIterator<Item = (usize, usize)>,
    ) -> Self {
        let starts: Vec<usize> = core::iter::once(0)
            .chain(widths.into_iter().scan(0, |end, width| {
                *end += width;
                Some(*end)
            }))
            .collect();
        let mut above = vec![Vec::new(); starts.len() - 1];
        for (a, b) in couplings {
            let (r, c) = (a.min(b), a.max(b));
            assert!(c < above.len(), "coupling ({a}, {b}) names a missing block");
            if r != c {
                above[c].push(r);
            }
        }
        for rows in &mut above {
            rows.sort_unstable();
            rows.dedup();
        }
        Self { starts, above }
    }

    /// Number of variable blocks.
    #[inline]
    pub const fn blocks(&self) -> usize {
        self.above.len()
    }

    /// Total scalar dimension `n` of `H`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.starts[self.starts.len() - 1]
    }

    /// First scalar column of block `k`.
    ///
    /// # Panics
    /// If `k` exceeds the number of blocks. The final offset equals [`dim()`](Self::dim).
    #[inline]
    pub fn start(&self, k: usize) -> usize {
        self.starts[k]
    }

    /// Scalar width of block `k`.
    ///
    /// # Panics
    /// If `k` is outside the block range.
    #[inline]
    pub fn width(&self, k: usize) -> usize {
        self.starts[k + 1] - self.starts[k]
    }

    /// The blocks `r < c` coupled to block `c`, sorted.
    ///
    /// # Panics
    /// If `c` is outside the block range.
    #[inline]
    pub fn above(&self, c: usize) -> &[usize] {
        &self.above[c]
    }

    /// The block containing scalar column `column`.
    #[inline]
    pub fn block_at(&self, column: usize) -> usize {
        self.starts.partition_point(|&start| start <= column) - 1
    }

    /// Scalar nonzeros of the upper triangle, diagonal included.
    pub fn nnz(&self) -> usize {
        (0..self.blocks())
            .map(|c| {
                let w = self.width(c);
                let coupled: usize = self.above(c).iter().map(|&r| self.width(r)).sum();
                w * coupled + w * (w + 1) / 2
            })
            .sum()
    }
}
