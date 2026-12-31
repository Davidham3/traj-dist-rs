use crate::binding::PyDpResult;
use crate::binding::sequence::types::PyTrajectoryType;
use crate::traits::CoordSequence;
use pyo3::prelude::*;
use pyo3_stub_gen::{define_stub_info_gatherer, derive::gen_stub_pyfunction};

/// Compute the ERP (Edit distance with Real Penalty) distance between two trajectories
///
/// This is the **traj-dist compatible** implementation that matches the (buggy) implementation
/// in traj-dist. This version should be used when compatibility with traj-dist is required.
///
/// ERP is a distance measure for trajectories that uses a gap point `g` as a penalty
/// for insertions and deletions. The distance is computed using dynamic programming.
///
/// **Note**: This implementation has a bug in the DP matrix initialization where it uses
/// the total sum of distances to g instead of cumulative sums. This matches the bug in
/// traj-dist's Python implementation.
///
/// # Arguments
/// * `t1` - First trajectory (list of [longitude, latitude] pairs)
/// * `t2` - Second trajectory (list of [longitude, latitude] pairs)
/// * `distance_type` - Distance type: "euclidean" or "spherical"
/// * `g` - Required gap point for penalty (two coordinates)
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///                        if false (default), return None for the matrix to save space
///
/// # Returns
/// * A `DpResult` object with two properties:
///   - `distance`: ERP distance as f64
///   - `matrix`: flat row-major numpy array of length (n0+1)*(n1+1) if use_full_matrix=True, else None
///
/// # Examples
/// ```python
/// import traj_dist_rs
///
/// t1 = [[0.0, 0.0], [1.0, 1.0]]
/// t2 = [[0.0, 1.0], [1.0, 0.0]]
/// result = traj_dist_rs.erp_compat_traj_dist(t1, t2, g=[0.0, 0.0], distance_type="euclidean")
/// print(result.distance)  # Distance value
/// print(result.matrix)  # None
///
/// result = traj_dist_rs.erp_compat_traj_dist(t1, t2, g=[0.0, 0.0], distance_type="euclidean", use_full_matrix=True)
/// print(result.matrix)  # numpy array
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (t1, t2, g, *, distance_type, use_full_matrix=false))]
pub fn erp_compat_traj_dist(
    #[gen_stub(override_type(type_repr="typing.Sequence[typing.Sequence[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t1: &Bound<'_, PyAny>,
    #[gen_stub(override_type(type_repr="typing.Sequence[typing.Sequence[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t2: &Bound<'_, PyAny>,
    g: Vec<f64>,
    distance_type: &str,
    use_full_matrix: bool,
) -> PyResult<PyDpResult> {
    let distance_type = crate::binding::parse_distance_type(distance_type)?;
    let gap_point = crate::binding::parse_gap_point(&g)?;
    crate::distance::validation::gap_point(&gap_point, distance_type)?;

    let t1 = PyTrajectoryType::try_from(t1)?;
    let traj1 = t1.view();
    let t2 = PyTrajectoryType::try_from(t2)?;
    let traj2 = t2.view();

    // Pre-flight the DP matrix allocation: huge full-matrix requests
    // would abort the process inside the allocator instead of erroring.
    crate::binding::check_dp_budget(traj1.len(), traj2.len(), use_full_matrix)?;

    let result = crate::erp_compat_traj_dist(
        &traj1,
        &traj2,
        &gap_point,
        distance_type,
        crate::binding::dp_output(use_full_matrix),
    )?;

    Ok(PyDpResult { inner: result })
}

/// Compute the ERP (Edit distance with Real Penalty) distance between two trajectories
///
/// This is the **standard** ERP implementation with correct cumulative initialization.
/// This version should be used for new applications where correctness is more important
/// than compatibility with traj-dist.
///
/// ERP is a distance measure for trajectories that uses a gap point `g` as a penalty
/// for insertions and deletions. The distance is computed using dynamic programming.
///
/// **Note**: This implementation correctly accumulates distances by index in the DP matrix
/// initialization, unlike the buggy implementation in traj-dist.
///
/// # Arguments
/// * `t1` - First trajectory (list of [longitude, latitude] pairs)
/// * `t2` - Second trajectory (list of [longitude, latitude] pairs)
/// * `distance_type` - Distance type: "euclidean" or "spherical"
/// * `g` - Required gap point for penalty (two coordinates)
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///                        if false (default), return None for the matrix to save space
///
/// # Returns
/// * A `DpResult` object with two properties:
///   - `distance`: ERP distance as f64
///   - `matrix`: flat row-major numpy array of length (n0+1)*(n1+1) if use_full_matrix=True, else None
///
/// # Examples
/// ```python
/// import traj_dist_rs
///
/// t1 = [[0.0, 0.0], [1.0, 1.0]]
/// t2 = [[0.0, 1.0], [1.0, 0.0]]
/// result = traj_dist_rs.erp(t1, t2, g=[0.0, 0.0], distance_type="euclidean")
/// print(result.distance)  # Distance value
/// print(result.matrix)  # None
///
/// result = traj_dist_rs.erp(t1, t2, g=[0.0, 0.0], distance_type="euclidean", use_full_matrix=True)
/// print(result.matrix)  # numpy array
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (t1, t2, g, *, distance_type, use_full_matrix=false))]
pub fn erp(
    #[gen_stub(override_type(type_repr="typing.Sequence[typing.Sequence[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t1: &Bound<'_, PyAny>,
    #[gen_stub(override_type(type_repr="typing.Sequence[typing.Sequence[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t2: &Bound<'_, PyAny>,
    g: Vec<f64>,
    distance_type: &str,
    use_full_matrix: bool,
) -> PyResult<PyDpResult> {
    let distance_type = crate::binding::parse_distance_type(distance_type)?;
    let gap_point = crate::binding::parse_gap_point(&g)?;
    crate::distance::validation::gap_point(&gap_point, distance_type)?;

    let t1 = PyTrajectoryType::try_from(t1)?;
    let traj1 = t1.view();
    let t2 = PyTrajectoryType::try_from(t2)?;
    let traj2 = t2.view();

    // Pre-flight the DP matrix allocation: huge full-matrix requests
    // would abort the process inside the allocator instead of erroring.
    crate::binding::check_dp_budget(traj1.len(), traj2.len(), use_full_matrix)?;

    let result = crate::erp(
        &traj1,
        &traj2,
        &gap_point,
        distance_type,
        crate::binding::dp_output(use_full_matrix),
    )?;

    Ok(PyDpResult { inner: result })
}

/// Compute the ERP (Edit distance with Real Penalty) distance using a precomputed distance matrix
///
/// This is the **traj-dist compatible** implementation that matches the (buggy) implementation
/// in traj-dist. This version should be used when compatibility with traj-dist is required.
///
/// This function allows you to use a precomputed distance matrix and extra distance arrays
/// instead of computing distances on the fly.
///
/// # Arguments
/// * `distance_matrix` - A 2D numpy array where `matrix[i][j]` is the distance between
///                       point i of trajectory 1 and point j of trajectory 2
/// * `first_gap_distances` - A 1D numpy array where `first_gap_distances[i]` is the distance between
///                      point i of trajectory 1 and the gap point g
/// * `second_gap_distances` - A 1D numpy array where `second_gap_distances[j]` is the distance between
///                      point j of trajectory 2 and the gap point g
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///                        if false (default), return None for the matrix to save space
///
/// # Returns
/// * A `DpResult` object with two properties:
///   - `distance`: ERP distance as f64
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
/// first_gap_distances = np.array([1.0, 1.0])
/// second_gap_distances = np.array([1.0, 1.0])
///
/// # Without matrix
/// result = traj_dist_rs.erp_compat_traj_dist_with_matrix(dist_matrix, first_gap_distances, second_gap_distances)
/// print(result.distance)  # Distance value
/// print(result.matrix)  # None
///
/// # With matrix
/// result = traj_dist_rs.erp_compat_traj_dist_with_matrix(dist_matrix, first_gap_distances, second_gap_distances, use_full_matrix=True)
/// print(result.matrix)  # numpy array
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (distance_matrix, first_gap_distances, second_gap_distances, use_full_matrix=false))]
pub fn erp_compat_traj_dist_with_matrix<'py>(
    #[gen_stub(override_type(type_repr="numpy.ndarray", imports=("numpy",)))]
    distance_matrix: &Bound<'py, PyAny>,
    #[gen_stub(override_type(type_repr="numpy.ndarray", imports=("numpy",)))]
    first_gap_distances: &Bound<'py, PyAny>,
    #[gen_stub(override_type(type_repr="numpy.ndarray", imports=("numpy",)))]
    second_gap_distances: &Bound<'py, PyAny>,
    use_full_matrix: bool,
) -> PyResult<PyDpResult> {
    crate::binding::with_flat_cells("distance_matrix", distance_matrix, |cells, shape| {
        let n0 = shape[0];
        let n1 = shape[1];

        let first = crate::binding::readonly_f64_array("first_gap_distances", first_gap_distances)?;
        let second =
            crate::binding::readonly_f64_array("second_gap_distances", second_gap_distances)?;
        let first_slice = crate::binding::gap_slice("first_gap_distances", &first)?;
        let second_slice = crate::binding::gap_slice("second_gap_distances", &second)?;

        // Pre-flight the DP matrix allocation: huge full-matrix requests
        // would abort the process inside the allocator instead of erroring.
        crate::binding::check_dp_budget(n0, n1, use_full_matrix)?;

        let result = crate::erp_compat_traj_dist_from_cost_matrix(
            cells,
            (n0, n1),
            first_slice,
            second_slice,
            crate::binding::dp_output(use_full_matrix),
        )?;

        Ok(PyDpResult { inner: result })
    })
}

/// Compute the ERP (Edit distance with Real Penalty) distance using a precomputed distance matrix
///
/// This is the **standard** ERP implementation with correct cumulative initialization.
/// This version should be used for new applications where correctness is more important
/// than compatibility with traj-dist.
///
/// This function allows you to use a precomputed distance matrix and extra distance arrays
/// instead of computing distances on the fly.
///
/// # Arguments
/// * `distance_matrix` - A 2D numpy array where `matrix[i][j]` is the distance between
///                       point i of trajectory 1 and point j of trajectory 2
/// * `first_gap_distances` - A 1D numpy array where `first_gap_distances[i]` is the distance between
///                      point i of trajectory 1 and the gap point g
/// * `second_gap_distances` - A 1D numpy array where `second_gap_distances[j]` is the distance between
///                      point j of trajectory 2 and the gap point g
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///                        if false (default), return None for the matrix to save space
///
/// # Returns
/// * A `DpResult` object with two properties:
///   - `distance`: ERP distance as f64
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
/// first_gap_distances = np.array([1.0, 1.0])
/// second_gap_distances = np.array([1.0, 1.0])
///
/// # Without matrix
/// result = traj_dist_rs.erp_with_matrix(dist_matrix, first_gap_distances, second_gap_distances)
/// print(result.distance)  # Distance value
/// print(result.matrix)  # None
///
/// # With matrix
/// result = traj_dist_rs.erp_with_matrix(dist_matrix, first_gap_distances, second_gap_distances, use_full_matrix=True)
/// print(result.matrix)  # numpy array
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (distance_matrix, first_gap_distances, second_gap_distances, use_full_matrix=false))]
pub fn erp_with_matrix<'py>(
    #[gen_stub(override_type(type_repr="numpy.ndarray", imports=("numpy",)))]
    distance_matrix: &Bound<'py, PyAny>,
    #[gen_stub(override_type(type_repr="numpy.ndarray", imports=("numpy",)))]
    first_gap_distances: &Bound<'py, PyAny>,
    #[gen_stub(override_type(type_repr="numpy.ndarray", imports=("numpy",)))]
    second_gap_distances: &Bound<'py, PyAny>,
    use_full_matrix: bool,
) -> PyResult<PyDpResult> {
    crate::binding::with_flat_cells("distance_matrix", distance_matrix, |cells, shape| {
        let n0 = shape[0];
        let n1 = shape[1];

        let first = crate::binding::readonly_f64_array("first_gap_distances", first_gap_distances)?;
        let second =
            crate::binding::readonly_f64_array("second_gap_distances", second_gap_distances)?;
        let first_slice = crate::binding::gap_slice("first_gap_distances", &first)?;
        let second_slice = crate::binding::gap_slice("second_gap_distances", &second)?;

        // Pre-flight the DP matrix allocation: huge full-matrix requests
        // would abort the process inside the allocator instead of erroring.
        crate::binding::check_dp_budget(n0, n1, use_full_matrix)?;

        let result = crate::erp_from_cost_matrix(
            cells,
            (n0, n1),
            first_slice,
            second_slice,
            crate::binding::dp_output(use_full_matrix),
        )?;

        Ok(PyDpResult { inner: result })
    })
}

define_stub_info_gatherer!(stub_info);
