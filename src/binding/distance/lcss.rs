use crate::CoordSequence;
use crate::binding::PyDpResult;
use crate::binding::sequence::types::PyTrajectoryType;
use pyo3::prelude::*;
use pyo3_stub_gen::{define_stub_info_gatherer, derive::gen_stub_pyfunction};

/// Compute the LCSS (Longest Common Subsequence) distance between two trajectories
///
/// The LCSS distance is calculated as 1 - (length of longest common subsequence) / min(len(t0), len(t1))
/// where two points match when their distance is at most `eps`.
///
/// # Arguments
/// * `t1` - First trajectory (list of [longitude, latitude] pairs)
/// * `t2` - Second trajectory (list of [longitude, latitude] pairs)
/// * `distance_type` - Distance type: "euclidean" or "spherical"
/// * `eps` - Epsilon threshold for matching points
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///                        if false (default), return None for the matrix to save space
///
/// # Returns
/// * A `DpResult` object with two properties:
///   - `distance`: LCSS distance as f64
///   - `matrix`: flat row-major numpy array of length (n0+1)*(n1+1) if use_full_matrix=True, else None
///
/// # Examples
/// ```python
/// import traj_dist_rs
///
/// t1 = [[0.0, 0.0], [1.0, 1.0]]
/// t2 = [[0.0, 1.0], [1.0, 0.0]]
/// result = traj_dist_rs.lcss(t1, t2, eps=0.5, distance_type="euclidean")
/// print(result.distance)  # Distance value
/// print(result.matrix)  # None
///
/// result = traj_dist_rs.lcss(t1, t2, eps=0.5, distance_type="euclidean", use_full_matrix=True)
/// print(result.matrix)  # numpy array
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (t1, t2, eps, *, distance_type, use_full_matrix=false))]
pub fn lcss(
    #[gen_stub(override_type(type_repr="typing.Sequence[typing.Sequence[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t1: &Bound<'_, PyAny>,
    #[gen_stub(override_type(type_repr="typing.Sequence[typing.Sequence[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t2: &Bound<'_, PyAny>,
    eps: f64,
    distance_type: &str,
    use_full_matrix: bool,
) -> PyResult<PyDpResult> {
    // Reject NaN / negative / infinite thresholds at the boundary: they
    // silently degenerate the DP instead of erroring.
    crate::binding::check_eps(eps)?;

    // Parse distance type using FromStr
    let distance_type = crate::binding::parse_distance_type(distance_type)?;

    // Convert Python objects to PyTrajectoryType
    let t1 = PyTrajectoryType::try_from(t1)?;
    let traj1 = t1.view();
    let t2 = PyTrajectoryType::try_from(t2)?;
    let traj2 = t2.view();

    // Pre-flight the DP matrix allocation: huge full-matrix requests would
    // abort the process inside the allocator instead of erroring. LCSS keeps
    // two (n0+1) x (n1+1) tables at its peak - the LCS table and the f64
    // result table converted from it - so it pre-flights double the rows.
    if use_full_matrix {
        crate::binding::check_matrix_allocation(
            traj1.len().saturating_add(1).saturating_mul(2),
            traj2.len().saturating_add(1),
        )?;
    }

    let result = crate::lcss(
        &traj1,
        &traj2,
        eps,
        distance_type,
        crate::binding::dp_output(use_full_matrix),
    )?;

    Ok(PyDpResult { inner: result })
}

/// Compute the LCSS (Longest Common Subsequence) distance using a precomputed distance matrix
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
///   - `distance`: LCSS distance as f64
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
/// result = traj_dist_rs.lcss_with_matrix(dist_matrix, eps=0.5)
/// print(result.distance)  # Distance value
/// print(result.matrix)  # None
///
/// # With matrix
/// result = traj_dist_rs.lcss_with_matrix(dist_matrix, eps=0.5, use_full_matrix=True)
/// print(result.matrix)  # numpy array
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (distance_matrix, eps, use_full_matrix=false))]
pub fn lcss_with_matrix<'py>(
    #[gen_stub(override_type(type_repr="numpy.ndarray", imports=("numpy",)))]
    distance_matrix: &Bound<'py, PyAny>,
    eps: f64,
    use_full_matrix: bool,
) -> PyResult<PyDpResult> {
    // Reject NaN / negative / infinite thresholds at the boundary: they
    // silently degenerate the DP instead of erroring.
    crate::binding::check_eps(eps)?;

    crate::binding::with_flat_cells("distance_matrix", distance_matrix, |cells, shape| {
        let n0 = shape[0];
        let n1 = shape[1];

        // Pre-flight the DP matrix allocation: huge full-matrix requests would
        // abort the process inside the allocator instead of erroring. LCSS keeps
        // two (n0+1) x (n1+1) tables at its peak - the LCS table and the f64
        // result table converted from it - so it pre-flights double the rows.
        if use_full_matrix {
            crate::binding::check_matrix_allocation(
                n0.saturating_add(1).saturating_mul(2),
                n1.saturating_add(1),
            )?;
        }

        let result = crate::lcss_from_cost_matrix(
            cells,
            (n0, n1),
            eps,
            crate::binding::dp_output(use_full_matrix),
        )?;

        Ok(PyDpResult { inner: result })
    })
}

define_stub_info_gatherer!(stub_info);
