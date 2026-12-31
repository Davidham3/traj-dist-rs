pub mod batch;

pub mod rowwise;

pub mod distance;

pub mod sequence;

pub mod err;

use err::TrajDistError;
use numpy::{
    Ix2, PyArray, PyArray1, PyArrayMethods, PyReadonlyArray, PyReadonlyArray1, PyUntypedArray,
    PyUntypedArrayMethods, ndarray::Dimension,
};
use pyo3::exceptions::PyTypeError;

use pyo3::prelude::*;

use pyo3_stub_gen_derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

/// Parse a Python-facing distance type string.
pub(crate) fn parse_distance_type(
    s: &str,
) -> PyResult<crate::distance::distance_type::DistanceType> {
    use std::str::FromStr;

    crate::distance::distance_type::DistanceType::from_str(s).map_err(|_| {
        TrajDistError::new_err(format!(
            "Invalid distance type '{s}'. Expected 'euclidean' or 'spherical'"
        ))
    })
}

/// Validate the `eps` matching threshold of the LCSS / EDR family.
///
/// NaN silently disables every match (distance degenerates), a negative or
/// infinite threshold is meaningless; reject with TrajDistError at the boundary.
pub(crate) fn check_eps(eps: f64) -> PyResult<()> {
    if !eps.is_finite() {
        return Err(TrajDistError::new_err(format!(
            "eps must be finite, got {eps}"
        )));
    }
    if eps < 0.0 {
        return Err(TrajDistError::new_err(format!(
            "eps must be non-negative, got {eps}"
        )));
    }
    Ok(())
}

/// Do not let a negative precision turn into PyO3's unsigned-conversion error.
pub(crate) fn parse_precision(precision: i64) -> PyResult<usize> {
    usize::try_from(precision).map_err(|_| {
        TrajDistError::new_err(format!(
            "precision must be between 1 and {}, got {precision}",
            crate::distance::sowd::MAX_PRECISION
        ))
    })
}

/// Upper bound on the `f64` payload of the DP matrices one call may allocate:
/// 4 GiB.
///
/// DP kernels allocate the flattened `(n0+1) x (n1+1)` matrices up front; on
/// huge inputs that allocation aborts the process inside the allocator
/// (SIGABRT, not a Python exception). The Python bindings pre-flight against
/// this cap and raise `TrajDistError` instead. Rust callers keep full control of
/// their memory.
///
/// The bound is deliberately a budget rather than exact accounting: it is
/// meant to keep a single call from aborting the process, not to reserve
/// every transient copy a kernel may build on its way out.
pub(crate) const MAX_DP_MATRIX_BYTES: u64 = 4 * (1 << 30);

/// Reject a call whose peak `f64` DP tables (`rows x cols`, counting every
/// table alive at the peak) would exceed [`MAX_DP_MATRIX_BYTES`].
pub(crate) fn check_matrix_allocation(rows: usize, cols: usize) -> PyResult<()> {
    // Saturating arithmetic keeps the check total: an `usize` overflow in the cell
    // count saturates far above the cap, so the comparison still rejects.
    let bytes = (rows as u64)
        .saturating_mul(cols as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64);
    if bytes > MAX_DP_MATRIX_BYTES {
        return Err(TrajDistError::new_err(format!(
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
pub(crate) fn check_dp_budget(len0: usize, len1: usize, use_full_matrix: bool) -> PyResult<()> {
    if use_full_matrix {
        check_matrix_allocation(len0.saturating_add(1), len1.saturating_add(1))?;
    }
    Ok(())
}

/// Convert the Python sequence's shape; numeric validation belongs to the core.
pub(crate) fn parse_gap_point(g: &[f64]) -> PyResult<[f64; 2]> {
    g.try_into().map_err(|_| {
        TrajDistError::new_err(format!(
            "gap point g must have exactly 2 coordinates, got {}",
            g.len()
        ))
    })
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
pub(crate) fn check_batch_output(what: &str, cells: usize) -> PyResult<()> {
    let bytes = (cells as u64).saturating_mul(std::mem::size_of::<f64>() as u64);
    if bytes > MAX_DP_MATRIX_BYTES {
        return Err(TrajDistError::new_err(format!(
            "{what} of {cells} f64 distances would need {bytes} bytes, above the \
             MAX_DP_MATRIX_BYTES limit of {MAX_DP_MATRIX_BYTES} bytes; split the collection \
             into chunks"
        )));
    }
    Ok(())
}

/// Keep the NumPy read guard alive for the entire lifetime of a native slice.
/// An ndarray with the wrong dtype, shape, or storage is invalid data; a
/// non-ndarray is an ordinary Python argument type error.
fn readonly_f64_array<'py, D: Dimension>(
    label: &str,
    value: &Bound<'py, PyAny>,
) -> PyResult<PyReadonlyArray<'py, f64, D>> {
    aligned_f64_array::<D>(label, value)?
        .try_readonly()
        .map_err(|err| TrajDistError::new_err(format!("cannot borrow {label}: {err}")))
}

fn aligned_f64_array<'py, 'a, D: Dimension>(
    label: &str,
    value: &'a Bound<'py, PyAny>,
) -> PyResult<&'a Bound<'py, PyArray<f64, D>>> {
    let array = value.cast::<PyArray<f64, D>>().map_err(|_| {
        if value.is_instance_of::<PyUntypedArray>() {
            let ndim = D::NDIM.map_or_else(String::new, |n| format!("{n}D "));
            TrajDistError::new_err(format!(
                "{label} must be a {ndim}NumPy array of float64 values"
            ))
        } else {
            PyTypeError::new_err(format!("{label} must be a NumPy array"))
        }
    })?;
    if !array.data().is_aligned() {
        return Err(TrajDistError::new_err(format!(
            "{label} must contain aligned float64 values"
        )));
    }
    Ok(array)
}

fn gap_slice<'a>(label: &str, array: &'a PyReadonlyArray1<'_, f64>) -> PyResult<&'a [f64]> {
    array
        .as_slice()
        .map_err(|_| TrajDistError::new_err(format!("{label} must be contiguous")))
}

/// Borrow C-order cells under their NumPy read guard. An F-order flat slice
/// has the wrong cell order even though its underlying storage is contiguous.
#[inline]
pub(crate) fn with_flat_cells<R>(
    label: &str,
    distance_matrix: &Bound<'_, PyAny>,
    f: impl FnOnce(&[f64], &[usize]) -> PyResult<R>,
) -> PyResult<R> {
    let array = readonly_f64_array::<Ix2>(label, distance_matrix)?;
    if !array.is_c_contiguous() {
        return Err(TrajDistError::new_err(format!(
            "{label} must be contiguous (C-order)"
        )));
    }
    let cells = array
        .as_slice()
        .map_err(|_| TrajDistError::new_err(format!("{label} must be contiguous (C-order)")))?;
    f(cells, array.shape())
}

/// Run a matrix-DP binding: borrow the C-order cost matrix, pre-flight the
/// full DP table, compute with the given kernel, and wrap the result.
pub(crate) fn matrix_dp<'py>(
    distance_matrix: &Bound<'py, PyAny>,
    use_full_matrix: bool,
    compute: impl FnOnce(
        &[f64],
        (usize, usize),
        crate::DpOutput,
    ) -> Result<crate::DpResult, crate::TrajDistError>,
) -> PyResult<PyDpResult> {
    with_flat_cells("distance_matrix", distance_matrix, |cells, shape| {
        let n0 = shape[0];
        let n1 = shape[1];

        // Pre-flight the DP matrix allocation: huge full-matrix requests
        // would abort the process inside the allocator instead of erroring.
        check_dp_budget(n0, n1, use_full_matrix)?;

        let result = compute(cells, (n0, n1), dp_output(use_full_matrix))?;

        Ok(PyDpResult { inner: result })
    })
}

/// Python wrapper for the Rust DpResult struct
///
/// This class wraps the Rust DpResult and provides Python-friendly access
/// to the distance and optional matrix.
#[gen_stub_pyclass]
#[pyclass(name = "DpResult")]
pub struct PyDpResult {
    /// The inner Rust DpResult
    pub inner: crate::distance::DpResult,
}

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
#[gen_stub_pyfunction]
#[pyfunction]
pub fn __dp_result_from_pickle(
    #[gen_stub(override_type(type_repr = "bytes"))] data: &[u8],
) -> PyResult<PyDpResult> {
    // 1 TiB: far above any legitimate DpResult matrix, far below the
    // declarations a hostile payload uses to trigger an allocation abort.
    #[cfg(target_pointer_width = "64")]
    const PICKLE_DECODE_LIMIT: usize = 1 << 40;
    #[cfg(not(target_pointer_width = "64"))]
    const PICKLE_DECODE_LIMIT: usize = usize::MAX;
    let config = bincode::config::standard().with_limit::<PICKLE_DECODE_LIMIT>();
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

/// Translate Python's legacy boolean matrix option to the checked Rust API.
pub(crate) fn dp_output(with_matrix: bool) -> crate::DpOutput {
    if with_matrix {
        crate::DpOutput::WithMatrix
    } else {
        crate::DpOutput::DistanceOnly
    }
}
