//! Heterogeneous variable storage.
//!
//! Variables are bucketed by manifold type: each bucket is a plain `Vec<M>`
//! behind a small object-safe trait. A [`VarId<M>`] stores its bucket and slot
//! directly, so a typed read is an index plus one `TypeId` comparison (the
//! downcast), with no per-variable boxing and no lookup table. Whole-state
//! operations such as retracting every variable dispatch once per bucket, not
//! once per variable.
//!
//! Every handle also records which [`Values`] created it (an id drawn from a
//! global counter), so using a [`VarId`] with another problem panics instead of
//! silently reading whatever variable sits at the same bucket and slot.

use core::any::Any;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use core::ops::{Index, IndexMut};
use core::sync::atomic::{AtomicU32, Ordering};

use liebe_core::Scalar;

use crate::manifold::{Manifold, Tangent};

/// Type-erased handle to a variable: the problem that owns it, its bucket and slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key {
    pub(crate) owner: u32,
    pub(crate) bucket: usize,
    pub(crate) slot: usize,
}

/// Source of [`Values`] identities; clones share their original's, so trial copies inside a
/// solver accept the same handles.
static NEXT_OWNER: AtomicU32 = AtomicU32::new(0);

/// Typed handle to a variable of manifold type `M`.
pub struct VarId<M> {
    key: Key,
    marker: PhantomData<fn() -> M>,
}

impl<M> VarId<M> {
    /// The type-erased handle.
    #[inline(always)]
    pub const fn key(self) -> Key {
        self.key
    }
}

impl<M> Clone for VarId<M> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}

impl<M> Copy for VarId<M> {}

impl<M> PartialEq for VarId<M> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}

impl<M> Eq for VarId<M> {}

impl<M> Hash for VarId<M> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key.hash(state);
    }
}

impl<M> fmt::Debug for VarId<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "VarId({}:{})", self.key.bucket, self.key.slot)
    }
}

/// One bucket of same-typed variables.
pub(crate) trait Bucket<S>: Any {
    /// Tangent dimension of every variable in the bucket.
    fn dim(&self) -> usize;

    /// Number of variables.
    fn len(&self) -> usize;

    fn boxed_clone(&self) -> Box<dyn Bucket<S>>;

    /// `self[i] = src[i] ⊞ δ[cᵢ..]` for free variables (`Some(cᵢ)`), `src[i]` otherwise.
    fn retract_all(&mut self, src: &dyn Bucket<S>, delta: &[S], columns: &[Option<usize>]);

    /// `self[slot] = src[slot] ⊞ δ`.
    fn retract_one(&mut self, src: &dyn Bucket<S>, slot: usize, delta: &[S]);
}

struct Store<M>(Vec<M>);

fn store<M: Manifold>(bucket: &dyn Bucket<M::Scalar>) -> &Store<M> {
    let any: &dyn Any = bucket;
    any.downcast_ref().expect("VarId used with the wrong problem")
}

fn store_mut<M: Manifold>(bucket: &mut dyn Bucket<M::Scalar>) -> &mut Store<M> {
    let any: &mut dyn Any = bucket;
    any.downcast_mut().expect("VarId used with the wrong problem")
}

impl<M: Manifold> Bucket<M::Scalar> for Store<M> {
    #[inline]
    fn dim(&self) -> usize {
        M::Tangent::DIM
    }

    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }

    fn boxed_clone(&self) -> Box<dyn Bucket<M::Scalar>> {
        Box::new(Store(self.0.clone()))
    }

    fn retract_all(
        &mut self,
        src: &dyn Bucket<M::Scalar>,
        delta: &[M::Scalar],
        columns: &[Option<usize>],
    ) {
        let src = store::<M>(src);
        for ((x, x0), column) in self.0.iter_mut().zip(&src.0).zip(columns) {
            *x = match *column {
                Some(c) => x0.boxplus(M::Tangent::from_slice(&delta[c..])),
                None => *x0,
            };
        }
    }

    fn retract_one(&mut self, src: &dyn Bucket<M::Scalar>, slot: usize, delta: &[M::Scalar]) {
        self.0[slot] = store::<M>(src).0[slot].boxplus(M::Tangent::from_slice(delta));
    }
}

/// The values of every variable of a [`Problem`](crate::Problem), read with `values[id]`.
///
/// # Panics
/// Reading or writing with a [`VarId`] created by a different problem panics.
pub struct Values<S> {
    owner: u32,
    buckets: Vec<Box<dyn Bucket<S>>>,
}

impl<S: Scalar> Values<S> {
    pub(crate) fn new() -> Self {
        Self { owner: NEXT_OWNER.fetch_add(1, Ordering::Relaxed), buckets: Vec::new() }
    }

    /// The identity stamped into every handle this storage creates.
    #[inline(always)]
    pub(crate) const fn owner(&self) -> u32 {
        self.owner
    }

    /// Panics unless `key` was created by this storage (or by the original it was cloned from).
    #[inline(always)]
    pub(crate) fn check(&self, key: Key) {
        assert!(key.owner == self.owner, "VarId used with a different problem");
    }

    pub(crate) fn insert<M: Manifold<Scalar = S>>(&mut self, value: M) -> VarId<M> {
        let bucket = match self.buckets.iter().position(|b| (&**b as &dyn Any).is::<Store<M>>()) {
            Some(bucket) => bucket,
            None => {
                self.buckets.push(Box::new(Store::<M>(Vec::new())));
                self.buckets.len() - 1
            }
        };
        let store = store_mut::<M>(&mut *self.buckets[bucket]);
        store.0.push(value);
        VarId {
            key: Key { owner: self.owner, bucket, slot: store.0.len() - 1 },
            marker: PhantomData,
        }
    }

    /// Number of variables.
    pub fn len(&self) -> usize {
        self.buckets.iter().map(|b| b.len()).sum()
    }

    /// Whether there are no variables.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Tangent dimension of the variable at `key`.
    ///
    /// # Panics
    /// If `key` belongs to a different problem.
    pub fn dim(&self, key: Key) -> usize {
        self.check(key);
        self.buckets[key.bucket].dim()
    }

    pub(crate) fn buckets(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.buckets.iter().map(|b| (b.len(), b.dim()))
    }

    /// `self = src ⊞ δ`, one bucket at a time.
    pub(crate) fn retract_all(&mut self, src: &Self, delta: &[S], columns: &[Vec<Option<usize>>]) {
        for ((bucket, src), columns) in self.buckets.iter_mut().zip(&src.buckets).zip(columns) {
            bucket.retract_all(&**src, delta, columns);
        }
    }

    /// `self[key] = src[key] ⊞ δ`.
    pub(crate) fn retract_one(&mut self, src: &Self, key: Key, delta: &[S]) {
        self.buckets[key.bucket].retract_one(&*src.buckets[key.bucket], key.slot, delta);
    }
}

impl<S: Scalar> Clone for Values<S> {
    fn clone(&self) -> Self {
        Self { owner: self.owner, buckets: self.buckets.iter().map(|b| b.boxed_clone()).collect() }
    }
}

impl<S: Scalar, M: Manifold<Scalar = S>> Index<VarId<M>> for Values<S> {
    type Output = M;

    #[inline]
    fn index(&self, id: VarId<M>) -> &M {
        self.check(id.key);
        &store::<M>(&*self.buckets[id.key.bucket]).0[id.key.slot]
    }
}

impl<S: Scalar, M: Manifold<Scalar = S>> IndexMut<VarId<M>> for Values<S> {
    #[inline]
    fn index_mut(&mut self, id: VarId<M>) -> &mut M {
        self.check(id.key);
        &mut store_mut::<M>(&mut *self.buckets[id.key.bucket]).0[id.key.slot]
    }
}
