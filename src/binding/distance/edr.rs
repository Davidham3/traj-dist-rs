use crate::CoordSequence;
use crate::binding::PyDpResult;
use crate::binding::sequence::types::PyTrajectoryType;
use pyo3::prelude::*;
use pyo3_stub_gen::{define_stub_info_gatherer, derive::gen_stub_pyfunction};

/// Compute the EDR (Edit Distance on Real sequence) distance between two trajectories
///
/// EDR is a distance measure for trajectories that allows for gaps in the matching.
/// Return the raw edit count (Chen et al., SIGMOD 2005, Definitions 1–2).
/// The DP boundaries are `pi[i][0] = i` and `pi[0][j] = j`. In planar mode
/// both axis differences must be at most `eps`; spherical mode compares the
/// great-circle distance in metres to `eps` inclusively.
/// `edr_compat_traj_dist` preserves the original traj-dist convention.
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
///   - `distance`: raw edit count as f64 (equal to the final DP cell)
///   - `matrix`: flat row-major numpy array of length (n0+1)*(n1+1) if use_full_matrix=True, else None
///
/// # Examples
/// ```python
/// import traj_dist_rs
///
/// t1 = [[0.0, 0.0], [1.0, 1.0]]
/// t2 = [[0.0, 1.0], [1.0, 0.0]]
/// result = traj_dist_rs.edr(t1, t2, eps=0.5, distance_type="euclidean")
/// print(result.distance)  # Distance value
/// print(result.matrix)  # None
///
/// result = traj_dist_rs.edr(t1, t2, eps=0.5, distance_type="euclidean", use_full_matrix=True)
/// print(result.matrix)  # numpy array
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (t1, t2, eps, *, distance_type, use_full_matrix=false))]
pub fn edr(
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t1: &Bound<'_, PyAny>,
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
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

    // Pre-flight the DP matrix allocation: huge full-matrix requests
    // would abort the process inside the allocator instead of erroring.
    crate::binding::check_dp_budget(traj1.len(), traj2.len(), use_full_matrix)?;

    let result = crate::edr(
        &traj1,
        &traj2,
        eps,
        distance_type,
        crate::binding::dp_output(use_full_matrix),
    )?;

    Ok(PyDpResult { inner: result })
}

/// Compute the EDR (Edit Distance on Real sequence) distance using a precomputed distance matrix
///
/// Cells at most `eps` match. Use `max(abs(dx), abs(dy))` to reproduce planar
/// coordinate matching, or Haversine distances in metres for spherical matching.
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
///   - `distance`: raw edit count as f64 (equal to the final DP cell)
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
    // Reject NaN / negative / infinite thresholds at the boundary: they
    // silently degenerate the DP instead of erroring.
    crate::binding::check_eps(eps)?;

    crate::binding::with_flat_cells("distance_matrix", distance_matrix, |cells, shape| {
        let n0 = shape[0];
        let n1 = shape[1];

        // Pre-flight the DP matrix allocation: huge full-matrix requests
        // would abort the process inside the allocator instead of erroring.
        crate::binding::check_dp_budget(n0, n1, use_full_matrix)?;

        let result = crate::edr_from_cost_matrix(
            cells,
            (n0, n1),
            eps,
            crate::binding::dp_output(use_full_matrix),
        )?;

        Ok(PyDpResult { inner: result })
    })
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
/// * `distance_type` - Distance type: "euclidean" or "spherical"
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
/// result = traj_dist_rs.edr_compat_traj_dist(t1, t2, eps=0.5, distance_type="euclidean")
/// print(result.distance)  # 0.0: the leading point is free under this convention
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (t1, t2, eps, *, distance_type, use_full_matrix=false))]
pub fn edr_compat_traj_dist(
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t1: &Bound<'_, PyAny>,
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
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

    // Pre-flight the DP matrix allocation: huge full-matrix requests
    // would abort the process inside the allocator instead of erroring.
    crate::binding::check_dp_budget(traj1.len(), traj2.len(), use_full_matrix)?;

    let result = crate::edr_compat_traj_dist(
        &traj1,
        &traj2,
        eps,
        distance_type,
        crate::binding::dp_output(use_full_matrix),
    )?;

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
    // Reject NaN / negative / infinite thresholds at the boundary: they
    // silently degenerate the DP instead of erroring.
    crate::binding::check_eps(eps)?;

    crate::binding::with_flat_cells("distance_matrix", distance_matrix, |cells, shape| {
        let n0 = shape[0];
        let n1 = shape[1];

        // Pre-flight the DP matrix allocation: huge full-matrix requests
        // would abort the process inside the allocator instead of erroring.
        crate::binding::check_dp_budget(n0, n1, use_full_matrix)?;

        let result = crate::edr_compat_traj_dist_from_cost_matrix(
            cells,
            (n0, n1),
            eps,
            crate::binding::dp_output(use_full_matrix),
        )?;

        Ok(PyDpResult { inner: result })
    })
}

define_stub_info_gatherer!(stub_info);
