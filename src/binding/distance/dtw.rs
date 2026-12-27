use crate::CoordSequence;
use crate::binding::PyDpResult;
use crate::binding::sequence::types::PyTrajectoryType;
use pyo3::prelude::*;
use pyo3_stub_gen::{define_stub_info_gatherer, derive::gen_stub_pyfunction};

/// Compute the DTW (Dynamic Time Warping) distance between two trajectories
///
/// # Arguments
/// * `t1` - First trajectory (list of [longitude, latitude] pairs)
/// * `t2` - Second trajectory (list of [longitude, latitude] pairs)
/// * `distance_type` - Distance type: "euclidean" or "spherical"
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///                        if false (default), return None for the matrix to save space
///
/// # Returns
/// * A `DpResult` object with two properties:
///   - `distance`: DTW distance as f64
///   - `matrix`: flat row-major numpy array of length (n0+1)*(n1+1) if use_full_matrix=True, else None
///
/// # Examples
/// ```python
/// import traj_dist_rs
///
/// t1 = [[0.0, 0.0], [1.0, 1.0]]
/// t2 = [[0.0, 1.0], [1.0, 0.0]]
///
/// # Without matrix
/// result = traj_dist_rs.dtw(t1, t2, distance_type="euclidean")
/// print(result.distance)  # Distance value
/// print(result.matrix)  # None
///
/// # With matrix
/// result = traj_dist_rs.dtw(t1, t2, distance_type="euclidean", True)
/// print(result.distance)  # Distance value
/// print(result.matrix)  # numpy array
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (t1, t2, *, distance_type, use_full_matrix=false))]
pub fn dtw<'py>(
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t1: &Bound<'py, PyAny>,
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t2: &Bound<'py, PyAny>,
    distance_type: &str,
    use_full_matrix: bool,
) -> PyResult<PyDpResult> {
    // Parse distance type using FromStr
    let distance_type = crate::binding::parse_distance_type(distance_type)?;

    // Convert Python objects to PyTrajectoryType
    let t1 = PyTrajectoryType::try_from(t1)?;
    let traj1 = t1.view();
    let t2 = PyTrajectoryType::try_from(t2)?;
    let traj2 = t2.view();

    // Pre-flight the DP matrix allocation: huge full-matrix requests
    // would abort the process inside the allocator instead of erroring.
    crate::binding::check_dp_budget(traj1.len(), traj2.len(), use_full_matrix)?;

    let result = crate::dtw(
        &traj1,
        &traj2,
        distance_type,
        crate::binding::dp_output(use_full_matrix),
    )?;

    Ok(PyDpResult { inner: result })
}

/// Compute the DTW (Dynamic Time Warping) distance using a precomputed distance matrix
///
/// This function allows you to use a precomputed distance matrix instead of computing
/// distances between trajectory points on the fly. This can be useful when:
/// - You need to compute multiple distance measures on the same trajectory pair
/// - You want to reuse the same distance matrix across different computations
/// - You have custom distance calculations that don't fit the standard distance types
///
/// # Arguments
/// * `distance_matrix` - A 2D numpy array where `matrix[i][j]` is the distance between
///                       point i of trajectory 1 and point j of trajectory 2
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///                        if false (default), return None for the matrix to save space
///
/// # Returns
/// * A `DpResult` object with two properties:
///   - `distance`: DTW distance as f64
///   - `matrix`: flat row-major numpy array of length (n0+1)*(n1+1) if use_full_matrix=True, else None
///
/// # Examples
/// ```python
/// import traj_dist_rs
/// import numpy as np
///
/// t1 = [[0.0, 0.0], [1.0, 1.0]]
/// t2 = [[0.0, 1.0], [1.0, 0.0]]
///
/// # Precompute distance matrix
/// dist_matrix = np.array([
///     [1.0, 1.0],  # distance from t1[0] to t2[0], t2[1]
///     [1.0, 1.0],  # distance from t1[1] to t2[0], t2[1]
/// ])
///
/// # Without matrix
/// result = traj_dist_rs.dtw_with_matrix(dist_matrix)
/// print(result.distance)  # Distance value
/// print(result.matrix)  # None
///
/// # With matrix
/// result = traj_dist_rs.dtw_with_matrix(dist_matrix, True)
/// print(result.distance)  # Distance value
/// print(result.matrix)  # numpy array
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (distance_matrix, use_full_matrix=false))]
pub fn dtw_with_matrix<'py>(
    #[gen_stub(override_type(type_repr="numpy.ndarray", imports=("numpy",)))]
    distance_matrix: &Bound<'py, PyAny>,
    use_full_matrix: bool,
) -> PyResult<PyDpResult> {
    crate::binding::with_flat_cells("distance_matrix", distance_matrix, |cells, shape| {
        let n0 = shape[0];
        let n1 = shape[1];

        // Pre-flight the DP matrix allocation: huge full-matrix requests
        // would abort the process inside the allocator instead of erroring.
        crate::binding::check_dp_budget(n0, n1, use_full_matrix)?;

        let result = crate::dtw_from_cost_matrix(
            cells,
            (n0, n1),
            crate::binding::dp_output(use_full_matrix),
        )?;

        Ok(PyDpResult { inner: result })
    })
}

define_stub_info_gatherer!(stub_info);
