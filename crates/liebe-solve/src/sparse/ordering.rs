//! Symmetric ordering for the native sparse factorization.

use std::collections::BTreeSet;

use liebe::Scalar;

use super::{Pattern, SparseSymmetric};

/// Scalar indices in minimum-degree order, breaking ties by original block index.
///
/// Columns of a dense block have the same closed neighbourhood. Eliminating the
/// first makes that neighbourhood a clique, so the rest can follow in order.
/// Its total width is the scalar degree plus one, even for mixed block sizes.
pub(super) fn minimum_degree(pattern: &Pattern) -> Vec<usize> {
    let mut graph = QuotientGraph::new(pattern);
    let mut queue: BTreeSet<_> =
        graph.width.iter().enumerate().filter_map(|(i, &w)| (w > 0).then_some((w, i))).collect();
    let mut order = Vec::with_capacity(pattern.dim());
    while let Some((w, pivot)) = queue.pop_first() {
        let remaining = pattern.dim() - order.len();
        order.extend(pattern.start(pivot)..pattern.start(pivot + 1));
        if w == remaining {
            // Even the smallest neighbourhood covers the whole remaining graph.
            for (_, i) in queue {
                order.extend(pattern.start(i)..pattern.start(i + 1));
            }
            break;
        }

        let clique = graph.eliminate(pivot);
        for &i in &clique {
            let previous = graph.width[i];
            // Removing a leaf adds no edges. A universal vertex stays universal
            // until the dense tail above, so its links never need updating.
            let next = if clique.len() == 1 || previous == remaining {
                previous - pattern.width(pivot)
            } else {
                w - pattern.width(pivot) + graph.external_width(i, pivot)
            };
            if next != previous {
                graph.width[i] = next;
                queue.remove(&(previous, i));
                queue.insert((next, i));
            }
        }
        if clique.len() > 1 {
            graph.links[pivot] = clique;
        }
    }
    order
}

/// Each eliminated vertex represents the clique on its remaining neighbours.
/// One link to that vertex replaces all pairwise fill edges inside the clique.
struct QuotientGraph<'a> {
    pattern: &'a Pattern,
    /// Active blocks link to blocks and cliques. Cliques list their members.
    links: Vec<Vec<usize>>,
    /// Closed neighbourhood widths, zero for eliminated or empty blocks.
    width: Vec<usize>,
    member: Vec<usize>,
    seen: Vec<usize>,
    stamp: usize,
}

impl<'a> QuotientGraph<'a> {
    fn new(pattern: &'a Pattern) -> Self {
        let n = pattern.blocks();
        let mut links = vec![Vec::new(); n];
        let mut width: Vec<_> = (0..n).map(|i| pattern.width(i)).collect();
        for j in 0..n {
            for &i in pattern.above(j) {
                if pattern.width(i) != 0 && pattern.width(j) != 0 {
                    links[i].push(j);
                    links[j].push(i);
                    width[i] += pattern.width(j);
                    width[j] += pattern.width(i);
                }
            }
        }
        Self { pattern, links, width, member: vec![usize::MAX; n], seen: vec![0; n], stamp: 0 }
    }

    /// Union of direct neighbours and incident cliques, excluding the pivot.
    fn eliminate(&mut self, pivot: usize) -> Vec<usize> {
        let mut clique = Vec::new();
        self.member[pivot] = pivot;
        let mut add = |i: usize| {
            if self.member[i] != pivot {
                self.member[i] = pivot;
                clique.push(i);
            }
        };
        for j in core::mem::take(&mut self.links[pivot]) {
            if self.width[j] == 0 {
                // An incident clique is subsumed by the new one.
                for i in core::mem::take(&mut self.links[j]) {
                    add(i);
                }
            } else {
                add(j);
            }
        }
        self.width[pivot] = 0;
        clique
    }

    /// Total width outside the new clique, counting overlapping neighbours once.
    fn external_width(&mut self, i: usize, pivot: usize) -> usize {
        let mut links = core::mem::take(&mut self.links[i]);
        let mut width = 0;
        self.stamp += 1;
        links.retain(|&j| {
            let nodes = if self.width[j] == 0 {
                self.links[j].as_slice()
            } else {
                core::slice::from_ref(&j)
            };
            let mut outside = false;
            for &k in nodes {
                if self.member[k] != pivot {
                    outside = true;
                    if self.seen[k] != self.stamp {
                        self.seen[k] = self.stamp;
                        width += self.pattern.width(k);
                    }
                }
            }
            outside
        });
        links.push(pivot);
        self.links[i] = links;
        width
    }
}

/// Strict upper triangle of `P H Pᵀ`, as (row, index in the original CSC values).
///
/// Swapping endpoints when a coupling crosses the diagonal also transposes
/// rectangular blocks. No numerical values need to move during a refactorization.
pub(super) fn columns<S: Scalar>(
    h: &SparseSymmetric<S>,
    order: &[usize],
) -> Vec<Vec<(usize, usize)>> {
    let mut position = vec![0; h.dim()];
    for (i, &original) in order.iter().enumerate() {
        position[original] = i;
    }
    let mut columns = vec![Vec::new(); h.dim()];
    for j in 0..h.dim() {
        let col = position[j];
        for p in h.col_ptr[j]..h.diagonal_index(j) {
            let row = position[h.row_idx[p]];
            columns[col.max(row)].push((col.min(row), p));
        }
    }
    columns
}
