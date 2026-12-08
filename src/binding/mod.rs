#[cfg(feature = "python-binding")]
pub mod batch;

#[cfg(feature = "python-binding")]
pub mod distance;

#[cfg(feature = "python-binding")]
pub mod sequence;

#[cfg(feature = "python-binding")]
pub mod err;

#[cfg(feature = "python-binding")]
use numpy::PyArray1;

#[cfg(feature = "python-binding")]
use pyo3::prelude::*;

#[cfg(feature = "python-binding")]
use pyo3_stub_gen_derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

/// Validate the `eps` matching threshold of the LCSS / EDR family.
///
/// NaN silently disables every match (distance degenerates), a negative or
/// infinite threshold is meaningless; reject with ValueError at the boundary.
#[cfg(feature = "python-binding")]
pub(crate) fn check_eps(eps: f64) -> PyResult<()> {
    if !eps.is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "eps must be finite, got {eps}"
        )));
    }
    if eps < 0.0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "eps must be non-negative, got {eps}"
        )));
    }
    Ok(())
}

/// Upper bound on the `f64` payload of the DP matrices one call may allocate:
/// 4 GiB.
///
/// DP kernels allocate the flattened `(n0+1) x (n1+1)` matrices up front; on
/// huge inputs that allocation aborts the process inside the allocator
/// (SIGABRT, not a Python exception). The Python bindings pre-flight against
/// this cap and raise `ValueError` instead. Rust callers keep full control of
/// their memory.
///
/// The bound is deliberately a budget rather than exact accounting: it is
/// meant to keep a single call from aborting the process, not to reserve
/// every transient copy a kernel may build on its way out.
#[cfg(feature = "python-binding")]
pub(crate) const MAX_DP_MATRIX_BYTES: usize = 4 << 30;

/// Reject a call whose peak `f64` DP tables (`rows x cols`, counting every
/// table alive at the peak) would exceed [`MAX_DP_MATRIX_BYTES`].
#[cfg(feature = "python-binding")]
pub(crate) fn check_matrix_allocation(rows: usize, cols: usize) -> PyResult<()> {
    // Saturating arithmetic keeps the check total: an `usize` overflow in the cell
    // count saturates far above the cap, so the comparison still rejects.
    let bytes = rows
        .saturating_mul(cols)
        .saturating_mul(std::mem::size_of::<f64>());
    if bytes > MAX_DP_MATRIX_BYTES {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "DP matrix of {rows} x {cols} f64 would need {} bytes, above the {} \
             byte limit; split the computation or compute distances in chunks",
            bytes, MAX_DP_MATRIX_BYTES
        )));
    }
    Ok(())
}

/// Pre-flight for a DP kernel that keeps a single `(len0+1) x (len1+1)` table
/// alive when `use_full_matrix` is set. Kernels that hold more (see `lcss`)
/// call [`check_matrix_allocation`] with their own peak.
#[cfg(feature = "python-binding")]
pub(crate) fn check_dp_budget(len0: usize, len1: usize, use_full_matrix: bool) -> PyResult<()> {
    if use_full_matrix {
        check_matrix_allocation(len0.saturating_add(1), len1.saturating_add(1))?;
    }
    Ok(())
}

/// Validate an ERP gap point: exactly two finite coordinates. Negative
/// coordinates are legal (they are plain coordinates, e.g. longitudes).
#[cfg(feature = "python-binding")]
pub(crate) fn check_gap_point(g: &[f64]) -> PyResult<()> {
    if g.len() != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "gap point g must have exactly 2 coordinates, got {}",
            g.len()
        )));
    }
    if !g[0].is_finite() || !g[1].is_finite() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "gap point g must be finite, got [{}, {}]",
            g[0], g[1]
        )));
    }
    Ok(())
}

/// Validate the cells of a caller-supplied distance matrix (and the ERP gap
/// distance arrays that accompany it).
///
/// A precomputed matrix bypasses the coordinate scan `TrajectoryCalculator`
/// performs (it never sees coordinates), so before this check the `*_with_matrix`
/// entry points were the only public surface with no non-finite policy at all:
/// the DP kernels reduce with `f64::min` / `f64::max`, which return the *non-NaN*
/// operand, so a `NaN` cell vanished and the call answered with something that
/// looked meaningful (`discret_frechet` and `erp_compat_traj_dist` returned
/// `0.0`, i.e. "identical trajectories"), and a negative cell was clipped to
/// `0.0` rather than reported. Reject hostile cells at the boundary, the same
/// way [`check_eps`] and [`check_gap_point`] reject hostile hyper-parameters.
///
/// The scan is `O(cells)`, against a DP that is `O(cells)` at minimum and
/// allocates `8 * cells` bytes up front, so it is not the cost that matters.
#[cfg(feature = "python-binding")]
pub(crate) fn check_distance_matrix(name: &str, cells: &[f64]) -> PyResult<()> {
    for (idx, &value) in cells.iter().enumerate() {
        if value.is_nan() || value.is_infinite() || value < 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{name} contains an invalid distance at flat index {idx}: {value}. Cells must \
                 be finite and non-negative: a NaN cell is silently skipped by the DP kernels \
                 and a negative one is clipped to zero, so both produce a plausible but wrong \
                 distance instead of an error."
            )));
        }
    }
    Ok(())
}

/// Pre-flight for the *output* buffer of a batch call (`pdist` / `cdist`).
///
/// Every DP entry point already pre-flights its tables, but the batch result
/// was the one allocation left unguarded, and it is the largest one a caller can
/// ask for: `cdist` over two 100 000-trajectory collections is 75 GiB, `pdist`
/// over 200 000 trajectories is 149 GiB. Rust's default allocator error handler
/// aborts, so the failure mode was an uncatchable kill of the user's whole
/// Python session mid-pipeline — exactly what [`check_matrix_allocation`] was
/// written to avoid.
#[cfg(feature = "python-binding")]
pub(crate) fn check_batch_output(what: &str, cells: usize) -> PyResult<()> {
    let bytes = cells.saturating_mul(std::mem::size_of::<f64>());
    if bytes > MAX_DP_MATRIX_BYTES {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{what} of {cells} f64 distances would need {bytes} bytes, above the \
             MAX_DP_MATRIX_BYTES limit of {MAX_DP_MATRIX_BYTES} bytes; split the collection \
             into chunks"
        )));
    }
    Ok(())
}

/// Validate a caller-supplied distance matrix and hand its cells to `f` as a
/// flat C-order slice, without a raw pointer anywhere.
///
/// This is the `shape -> C-order -> data` sequence the seven `*_with_matrix`
/// entry points used to repeat by hand, in the same order:
/// 1. the object must be a 2-D `float64` ndarray (the `downcast` message);
/// 2. `shape.len()` must be 2 (dead for `PyArray2` - `downcast` already rejects
///    another ndim - but kept because it is the message the old code had);
/// 3. the buffer must be in C order, i.e. `ArrayView::as_slice` must be `Some`.
///
/// `as_slice` gates on the very predicate the hand-rolled checks used
/// (`is_standard_layout`), returns the same pointer over the same number of
/// elements, and only ever yields `Option`, so both error messages stay ours.
///
/// The slice is *passed to* `f` rather than returned: ndarray's `as_slice`
/// borrows the view, the view borrows the read-only guard created here, so a
/// returned slice would need a lifetime extension (see `TrajectoryRef`).
///
/// The shorter-looking `PyReadonlyArray::as_slice` is not a substitute: it gates
/// on `is_contiguous()` (C **or** F order) and would silently accept a
/// Fortran-ordered matrix, reading it in memory order and returning a wrong
/// number instead of the `ValueError` this produces.
/// `py_tests/test_c_order_contract.py` is the pin for that difference.
///
/// `#[inline]` keeps codegen equivalent to the straight-line code it replaced.
#[cfg(feature = "python-binding")]
#[inline]
pub(crate) fn with_flat_cells<R>(
    label: &str,
    distance_matrix: &Bound<'_, PyAny>,
    f: impl FnOnce(&[f64], &[usize]) -> PyResult<R>,
) -> PyResult<R> {
    use numpy::{PyArray2, PyArrayMethods, PyUntypedArrayMethods};

    let array = distance_matrix.downcast::<PyArray2<f64>>().map_err(|_| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "{label} must be a 2D numpy array of float64 values"
        ))
    })?;

    let readonly_array = array.readonly();
    let shape = readonly_array.shape();
    if shape.len() != 2 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{label} must be a 2D array, got shape {:?}",
            shape
        )));
    }

    // Borrowing the view into a local is required: `as_slice` borrows it, so
    // calling it straight on the temporary is an E0716.
    let view = readonly_array.as_array();
    let cells = view.as_slice().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!("{label} must be contiguous (C-order)"))
    })?;

    f(cells, shape)
}

/// Python wrapper for the Rust DpResult struct
///
/// This class wraps the Rust DpResult and provides Python-friendly access
/// to the distance and optional matrix.
#[cfg(feature = "python-binding")]
#[gen_stub_pyclass]
#[pyclass(name = "DpResult")]
pub struct PyDpResult {
    /// The inner Rust DpResult
    pub inner: crate::distance::DpResult,
}

#[cfg(feature = "python-binding")]
#[gen_stub_pymethods]
#[pymethods]
impl PyDpResult {
    /// Get the distance value
    #[getter]
    fn distance(&self) -> f64 {
        self.inner.distance
    }

    /// Get the matrix (or None if not computed)
    ///
    /// Returns a numpy array if use_full_matrix was True, otherwise None
    #[getter]
    fn matrix<'py>(&self, py: Python<'py>) -> Option<Py<PyArray1<f64>>> {
        self.inner.matrix.as_ref().map(|m| {
            let array = PyArray1::from_vec(py, m.clone());
            array.unbind()
        })
    }

    /// String representation
    fn __repr__(&self) -> String {
        match &self.inner.matrix {
            Some(_) => format!(
                "DpResult(distance={}, matrix=<numpy array>)",
                self.inner.distance
            ),
            None => format!("DpResult(distance={}, matrix=None)", self.inner.distance),
        }
    }

    /// String representation
    fn __str__(&self) -> String {
        self.__repr__()
    }

    /// Pickle serialization support using __reduce__
    ///
    /// Uses bincode to serialize the entire DpResult::inner as bytes for better performance.
    /// Returns a tuple (callable, args) that pickle can use to reconstruct the object.
    fn __reduce__(&self, py: Python) -> PyResult<(Py<PyAny>, Py<PyAny>, Py<PyAny>)> {
        use pyo3::prelude::*;
        use pyo3::types::{PyBytes, PyTuple};

        // Import the module and get the helper function
        let module = py.import("traj_dist_rs._lib")?;
        let helper_func = module.getattr("__dp_result_from_pickle")?;

        // Serialize the entire DpResult using bincode
        let serialized =
            bincode::encode_to_vec(&self.inner, bincode::config::standard()).map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!("Serialization failed: {}", e))
            })?;

        // Create args tuple containing the serialized bytes
        let bytes_py = PyBytes::new(py, &serialized);
        let args_tuple = PyTuple::new(py, [bytes_py.as_any()])?;

        // Return (helper_func, args, state) where state is None
        Ok((helper_func.unbind(), args_tuple.unbind().into(), py.None()))
    }
}

/// Helper function to create DpResult from pickle data
///
/// Deserializes the DpResult from bincode-encoded bytes.
///
/// Hardening: the bincode configuration carries an allocation limit, so a
/// hostile payload that declares an astronomically large matrix is rejected
/// with `RuntimeError` instead of aborting the process in `with_capacity`;
/// trailing bytes after the value are rejected as well.
#[cfg(feature = "python-binding")]
#[gen_stub_pyfunction]
#[pyfunction]
pub fn __dp_result_from_pickle(
    #[gen_stub(override_type(type_repr = "bytes"))] data: &[u8],
) -> PyResult<PyDpResult> {
    // 1 TiB: far above any legitimate DpResult matrix, far below the
    // declarations a hostile payload uses to trigger an allocation abort.
    let config = bincode::config::standard().with_limit::<{ 1 << 40 }>();
    let (dp_result, consumed) = bincode::decode_from_slice(data, config).map_err(|e| {
        pyo3::exceptions::PyRuntimeError::new_err(format!("Deserialization failed: {}", e))
    })?;
    if consumed != data.len() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
            "Deserialization failed: {} trailing bytes after the encoded DpResult",
            data.len() - consumed
        )));
    }
    Ok(PyDpResult { inner: dp_result })
}
