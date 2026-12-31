//! Runtime SE(3) frames for Python.

use liebe_core::Se3;
use liebe_core::frames::{FrameError, FrameId, FrameTree};
use numpy::{PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::{read_se3, write_se3};

/// Registers the runtime frame tree on the private native module.
///
/// # Errors
/// Propagates errors from Python class registration.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFrameTree>()
}

/// A forest of rigid transforms, indexed in insertion order.
#[pyclass(name = "FrameTree", module = "liebe._liebe._frames")]
struct PyFrameTree {
    tree: FrameTree<Se3<f64>>,
    // FrameId is opaque. Keep the handles issued by the tree for integer lookups.
    ids: Vec<FrameId>,
}

impl PyFrameTree {
    /// Resolves a tree-local index without wrapping negative Python integers.
    fn id(&self, index: isize) -> PyResult<FrameId> {
        usize::try_from(index)
            .ok()
            .and_then(|i| self.ids.get(i).copied())
            .ok_or_else(|| PyValueError::new_err(format!("unknown frame {index}")))
    }
}

#[pymethods]
impl PyFrameTree {
    /// An empty forest.
    #[new]
    const fn new() -> Self {
        Self { tree: FrameTree::new(), ids: Vec::new() }
    }

    /// Number of frames, including roots.
    const fn __len__(&self) -> usize {
        self.ids.len()
    }

    /// Adds an independent root.
    fn add_root(&mut self, name: String) -> usize {
        let root = self.tree.add_root(name);
        self.ids.push(root);
        root.index()
    }

    /// Adds a child with the specified child-to-parent pose.
    ///
    /// # Errors
    /// Rejects unknown parents and invalid poses before insertion.
    fn add(
        &mut self,
        name: String,
        parent: isize,
        parent_from_child: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<usize> {
        let parent = self.id(parent)?;
        let pose = read_se3(&parent_from_child)?;
        let child = self.tree.add(name, parent, pose).map_err(frame_error)?;
        self.ids.push(child);
        Ok(child.index())
    }

    /// Replaces the pose along an existing edge.
    ///
    /// # Errors
    /// Rejects roots, unknown children and invalid poses before mutation.
    fn set(&mut self, child: isize, parent_from_child: PyReadonlyArray1<'_, f64>) -> PyResult<()> {
        let child = self.id(child)?;
        if self.tree.parent(child).map_err(frame_error)?.is_none() {
            return Err(PyValueError::new_err("a root has no parent transform"));
        }
        self.tree.set(child, read_se3(&parent_from_child)?).map_err(frame_error)
    }

    /// Parent index, or `None` for a root.
    ///
    /// # Errors
    /// Rejects unknown frames.
    fn parent(&self, frame: isize) -> PyResult<Option<usize>> {
        Ok(self.tree.parent(self.id(frame)?).map_err(frame_error)?.map(FrameId::index))
    }

    /// Name assigned at insertion.
    ///
    /// # Errors
    /// Rejects unknown frames.
    fn name(&self, frame: isize) -> PyResult<&str> {
        self.tree.name(self.id(frame)?).map_err(frame_error)
    }

    /// First frame with this name, or `None` if absent.
    fn find(&self, name: &str) -> Option<usize> {
        self.tree.find(name).map(FrameId::index)
    }

    /// `dst_from_src = ancestor_from_dst⁻¹ · ancestor_from_src`.
    ///
    /// # Errors
    /// Rejects unknown or disconnected frames.
    fn transform<'py>(
        &self,
        py: Python<'py>,
        dst: isize,
        src: isize,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let pose = self.tree.transform(self.id(dst)?, self.id(src)?).map_err(frame_error)?;
        Ok(write_se3(py, pose.value))
    }
}

/// Keep the frame IDs and the reason for failure in the Python exception.
fn frame_error(error: FrameError) -> PyErr {
    PyValueError::new_err(error.to_string())
}
