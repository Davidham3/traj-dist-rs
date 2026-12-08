use crate::binding::PyDpResult;
use crate::binding::sequence::types::PyTrajectoryType;
use crate::distance::base::TrajectoryCalculator;
use crate::distance::distance_type::DistanceType;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::{define_stub_info_gatherer, derive::gen_stub_pyfunction};
use std::str::FromStr;

/// Compute the EDR (Edit Distance on Real sequence) distance between two trajectories
///
/// EDR is a distance measure for trajectories that allows for gaps in the matching.
/// It uses a threshold `eps` to determine if two points match.
/// The distance is normalized by the maximum length of the two trajectories.
///
/// This is the paper-faithful convention (Chen et al., SIGMOD 2005, Definition 2):
/// the DP base case is `pi[i][0] = i`, `pi[0][j] = j` and points match when the
/// distance is `<= eps`. The original traj-dist library uses a different,
/// zero-initialized convention that makes skipping leading points free and can
/// return smaller values; use `edr_compat_traj_dist` to reproduce it exactly.
///
/// # Arguments
/// * `t1` - First trajectory (list of [longitude, latitude] pairs)
/// * `t2` - Second trajectory (list of [longitude, latitude] pairs)
/// * `dist_type` - Distance type: "euclidean" or "spherical"
/// * `eps` - Epsilon threshold for matching points
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///                        if false (default), return None for the matrix to save space
///
/// # Returns
/// * A `DpResult` object with two properties:
///   - `distance`: EDR distance as f64 (normalized to [0, 1])
///   - `matrix`: flat row-major numpy array of length (n0+1)*(n1+1) if use_full_matrix=True, else None
///
/// # Examples
/// ```python
/// import traj_dist_rs
///
/// t1 = [[0.0, 0.0], [1.0, 1.0]]
/// t2 = [[0.0, 1.0], [1.0, 0.0]]
/// result = traj_dist_rs.edr(t1, t2, "euclidean", eps=0.5)
/// print(result.distance)  # Distance value
/// print(result.matrix)  # None
///
/// result = traj_dist_rs.edr(t1, t2, "euclidean", eps=0.5, use_full_matrix=True)
/// print(result.matrix)  # numpy array
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (t1, t2, dist_type, eps, use_full_matrix=false))]
pub fn edr(
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t1: &Bound<'_, PyAny>,
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t2: &Bound<'_, PyAny>,
    dist_type: String,
    eps: f64,
    use_full_matrix: bool,
) -> PyResult<PyDpResult> {
    // Convert Python objects to PyTrajectoryType
    let traj1 = PyTrajectoryType::try_from(t1)?;
    let traj2 = PyTrajectoryType::try_from(t2)?;

    // Reject NaN / negative / infinite thresholds at the boundary: they
    // silently degenerate the DP instead of erroring.
    crate::binding::check_eps(eps)?;

    // Parse distance type using FromStr from strum
    let distance_type = DistanceType::from_str(&dist_type).map_err(|_| {
        PyValueError::new_err(format!(
            "Invalid distance type '{}'. Expected 'euclidean' or 'spherical'",
            dist_type
        ))
    })?;

    let calculator = TrajectoryCalculator::new(&traj1, &traj2, distance_type);
    // Pre-flight the DP matrix allocation: huge full-matrix requests
    // would abort the process inside the allocator instead of erroring.
    crate::binding::check_dp_budget(
        crate::traits::DistanceCalculator::len_seq1(&calculator),
        crate::traits::DistanceCalculator::len_seq2(&calculator),
        use_full_matrix,
    )?;

    let result = crate::distance::edr::edr(&calculator, eps, use_full_matrix);

    Ok(PyDpResult { inner: result })
}

/// Compute the EDR (Edit Distance on Real sequence) distance using a precomputed distance matrix
///
/// This function allows you to use a precomputed distance matrix instead of computing
/// distances between trajectory points on the fly.
///
/// # Arguments
/// * `distance_matrix` - A 2D numpy array where `matrix[i][j]` is the distance between
///                       point i of trajectory 1 and point j of trajectory 2
/// * `eps` - Epsilon threshold for matching points
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///                        if false (default), return None for the matrix to save space
///
/// # Returns
/// * A `DpResult` object with two properties:
///   - `distance`: EDR distance as f64 (normalized to [0, 1])
///   - `matrix`: flat row-major numpy array of length (n0+1)*(n1+1) if use_full_matrix=True, else None
///
/// # Examples
/// ```python
/// import traj_dist_rs
/// import numpy as np
///
/// dist_matrix = np.array([
///     [1.0, 1.0],
///     [1.0, 1.0],
/// ])
///
/// # Without matrix
/// result = traj_dist_rs.edr_with_matrix(dist_matrix, eps=0.5)
/// print(result.distance)  # Distance value
/// print(result.matrix)  # None
///
/// # With matrix
/// result = traj_dist_rs.edr_with_matrix(dist_matrix, eps=0.5, use_full_matrix=True)
/// print(result.matrix)  # numpy array
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (distance_matrix, eps, use_full_matrix=false))]
pub fn edr_with_matrix<'py>(
    #[gen_stub(override_type(type_repr="numpy.ndarray", imports=("numpy",)))]
    distance_matrix: &Bound<'py, PyAny>,
    eps: f64,
    use_full_matrix: bool,
) -> PyResult<PyDpResult> {
    use numpy::{PyArrayMethods, PyUntypedArrayMethods};

    // Reject NaN / negative / infinite thresholds at the boundary: they
    // silently degenerate the DP instead of erroring.
    crate::binding::check_eps(eps)?;

    // Convert Python object to NumPy array
    let array = distance_matrix
        .downcast::<numpy::PyArray2<f64>>()
        .map_err(|_| {
            PyValueError::new_err("distance_matrix must be a 2D numpy array of float64 values")
        })?;

    let readonly_array = array.readonly();
    let shape = readonly_array.shape();

    if shape.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "distance_matrix must be a 2D array, got shape {:?}",
            shape
        )));
    }

    let n0 = shape[0];
    let n1 = shape[1];

    // Check if array is contiguous (C-order) for zero-copy
    let view = readonly_array.as_array();
    if !view.is_standard_layout() {
        return Err(PyValueError::new_err(
            "distance_matrix must be contiguous (C-order)",
        ));
    }

    // Zero-copy: get raw pointer directly
    let data_ptr = view.as_ptr();
    let distance_matrix_slice = unsafe { std::slice::from_raw_parts(data_ptr, n0 * n1) };

    // Reject hostile cells before the DP runs: this path never sees
    // coordinates, so the kernels' f64::min / f64::max reductions would
    // silently skip a NaN cell and clip a negative one to zero.
    crate::binding::check_distance_matrix("distance_matrix", distance_matrix_slice)?;

    // Create a precomputed distance calculator with flat array (zero-copy)
    let calculator =
        crate::distance::base::PrecomputedDistanceCalculator::new(distance_matrix_slice, n0, n1);

    // Pre-flight the DP matrix allocation: huge full-matrix requests
    // would abort the process inside the allocator instead of erroring.
    crate::binding::check_dp_budget(
        crate::traits::DistanceCalculator::len_seq1(&calculator),
        crate::traits::DistanceCalculator::len_seq2(&calculator),
        use_full_matrix,
    )?;

    // Compute EDR using the calculator
    let result = crate::distance::edr::edr(&calculator, eps, use_full_matrix);

    Ok(PyDpResult { inner: result })
}

/// Compute the traj-dist compatible EDR distance between two trajectories
///
/// Bug-for-bug compatible with the original traj-dist implementation: the DP
/// matrix is zero-initialized (dropping leading points costs nothing) and two
/// points match only when their distance is strictly less than `eps`. Values
/// may be smaller than the paper-faithful `edr` (Chen et al., SIGMOD 2005).
///
/// # Arguments
/// * `t1` - First trajectory (list of [longitude, latitude] pairs)
/// * `t2` - Second trajectory (list of [longitude, latitude] pairs)
/// * `dist_type` - Distance type: "euclidean" or "spherical"
/// * `eps` - Epsilon threshold for matching points
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///                        if false (default), return None for the matrix to save space
///
/// # Returns
/// * A `DpResult` object with two properties:
///   - `distance`: EDR distance as f64 (normalized to [0, 1])
///   - `matrix`: flat row-major numpy array of length (n0+1)*(n1+1) if use_full_matrix=True, else None
///
/// # Examples
/// ```python
/// import traj_dist_rs
///
/// t1 = [[0.0, 0.0], [10.0, 0.0], [11.0, 0.0]]
/// t2 = [[10.0, 0.0], [11.0, 0.0]]
/// result = traj_dist_rs.edr_compat_traj_dist(t1, t2, "euclidean", eps=0.5)
/// print(result.distance)  # 0.0: the leading point is free under this convention
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (t1, t2, dist_type, eps, use_full_matrix=false))]
pub fn edr_compat_traj_dist(
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t1: &Bound<'_, PyAny>,
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t2: &Bound<'_, PyAny>,
    dist_type: String,
    eps: f64,
    use_full_matrix: bool,
) -> PyResult<PyDpResult> {
    // Convert Python objects to PyTrajectoryType
    let traj1 = PyTrajectoryType::try_from(t1)?;
    let traj2 = PyTrajectoryType::try_from(t2)?;

    // Reject NaN / negative / infinite thresholds at the boundary: they
    // silently degenerate the DP instead of erroring.
    crate::binding::check_eps(eps)?;

    // Parse distance type using FromStr from strum
    let distance_type = DistanceType::from_str(&dist_type).map_err(|_| {
        PyValueError::new_err(format!(
            "Invalid distance type '{}'. Expected 'euclidean' or 'spherical'",
            dist_type
        ))
    })?;

    let calculator = TrajectoryCalculator::new(&traj1, &traj2, distance_type);
    // Pre-flight the DP matrix allocation: huge full-matrix requests
    // would abort the process inside the allocator instead of erroring.
    crate::binding::check_dp_budget(
        crate::traits::DistanceCalculator::len_seq1(&calculator),
        crate::traits::DistanceCalculator::len_seq2(&calculator),
        use_full_matrix,
    )?;

    let result = crate::distance::edr::edr_compat_traj_dist(&calculator, eps, use_full_matrix);

    Ok(PyDpResult { inner: result })
}

/// Compute the traj-dist compatible EDR distance using a precomputed distance matrix
///
/// Same traj-dist compatible convention as `edr_compat_traj_dist`, applied to a
/// precomputed distance matrix instead of trajectories.
///
/// # Arguments
/// * `distance_matrix` - A 2D numpy array where `matrix[i][j]` is the distance between
///                       point i of trajectory 1 and point j of trajectory 2
/// * `eps` - Epsilon threshold for matching points
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///                        if false (default), return None for the matrix to save space
///
/// # Returns
/// * A `DpResult` object with two properties:
///   - `distance`: EDR distance as f64 (normalized to [0, 1])
///   - `matrix`: flat row-major numpy array of length (n0+1)*(n1+1) if use_full_matrix=True, else None
#[gen_stub_pyfunction]
#[pyfunction(signature = (distance_matrix, eps, use_full_matrix=false))]
pub fn edr_compat_traj_dist_with_matrix<'py>(
    #[gen_stub(override_type(type_repr="numpy.ndarray", imports=("numpy",)))]
    distance_matrix: &Bound<'py, PyAny>,
    eps: f64,
    use_full_matrix: bool,
) -> PyResult<PyDpResult> {
    use numpy::{PyArrayMethods, PyUntypedArrayMethods};

    // Reject NaN / negative / infinite thresholds at the boundary: they
    // silently degenerate the DP instead of erroring.
    crate::binding::check_eps(eps)?;

    // Convert Python object to NumPy array
    let array = distance_matrix
        .downcast::<numpy::PyArray2<f64>>()
        .map_err(|_| {
            PyValueError::new_err("distance_matrix must be a 2D numpy array of float64 values")
        })?;

    let readonly_array = array.readonly();
    let shape = readonly_array.shape();

    if shape.len() != 2 {
        return Err(PyValueError::new_err(format!(
            "distance_matrix must be a 2D array, got shape {:?}",
            shape
        )));
    }

    let n0 = shape[0];
    let n1 = shape[1];

    // Check if array is contiguous (C-order) for zero-copy
    let view = readonly_array.as_array();
    if !view.is_standard_layout() {
        return Err(PyValueError::new_err(
            "distance_matrix must be contiguous (C-order)",
        ));
    }

    // Zero-copy: get raw pointer directly
    let data_ptr = view.as_ptr();
    let distance_matrix_slice = unsafe { std::slice::from_raw_parts(data_ptr, n0 * n1) };

    // Reject hostile cells before the DP runs: this path never sees
    // coordinates, so the kernels' f64::min / f64::max reductions would
    // silently skip a NaN cell and clip a negative one to zero.
    crate::binding::check_distance_matrix("distance_matrix", distance_matrix_slice)?;

    // Create a precomputed distance calculator with flat array (zero-copy)
    let calculator =
        crate::distance::base::PrecomputedDistanceCalculator::new(distance_matrix_slice, n0, n1);

    // Pre-flight the DP matrix allocation: huge full-matrix requests
    // would abort the process inside the allocator instead of erroring.
    crate::binding::check_dp_budget(
        crate::traits::DistanceCalculator::len_seq1(&calculator),
        crate::traits::DistanceCalculator::len_seq2(&calculator),
        use_full_matrix,
    )?;

    // Compute compat EDR using the calculator
    let result = crate::distance::edr::edr_compat_traj_dist(&calculator, eps, use_full_matrix);

    Ok(PyDpResult { inner: result })
}

define_stub_info_gatherer!(stub_info);
