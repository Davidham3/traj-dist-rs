use crate::binding::PyDpResult;
use crate::binding::sequence::types::PyTrajectoryType;
use crate::distance::distance_type::DistanceType;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::{define_stub_info_gatherer, derive::gen_stub_pyfunction};
use std::str::FromStr;

/// Compute the EDwP (Edit Distance with Projections) distance between two trajectories
///
/// EDwP is designed for trajectories with inconsistent sampling rates. It uses
/// point-to-segment projections to handle different sampling densities.
///
/// # Arguments
/// * `t1` - First trajectory (list of [x, y] or [longitude, latitude] pairs)
/// * `t2` - Second trajectory (list of [x, y] or [longitude, latitude] pairs)
/// * `use_full_matrix` - If true, compute and return the full DP matrix;
///                        if false (default), return None for the matrix to save space
/// * `dist_type` - Distance type: "euclidean" (default) or "spherical".
///                 Spherical runs every kernel — edge lengths, point-to-point
///                 scores and the projection — on great-circle geometry
///
/// # Returns
/// * A `DpResult` object with two properties:
///   - `distance`: EDwP distance as f64
///   - `matrix`: flat row-major numpy array of length n0*n1 if use_full_matrix=True, else None
///
/// # Notes
/// - Trajectories that contribute no segment (a single point, or points that all
///   coincide with their predecessor) return the exact f64::MAX sentinel
///   (1.7976931348623157e+308) with `matrix=None`: the DP scores are normalised by
///   the combined length of both trajectories, which is zero there. This is the
///   same signal SSPD uses for "segment-based measure with no segments". The
///   spherical branch follows the same contract, measured on great-circle edges
///
/// # Examples
/// ```python
/// import traj_dist_rs
///
/// t1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
/// t2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]
///
/// # Without matrix
/// result = traj_dist_rs.edwp(t1, t2, False)
/// print(result.distance)  # Distance value
/// print(result.matrix)  # None
///
/// # With matrix
/// result = traj_dist_rs.edwp(t1, t2, True)
/// print(result.distance)  # Distance value
/// print(result.matrix)  # numpy array
///
/// # Spherical (geographic [lon, lat] input, metres)
/// g1 = [[0.000, 0.000], [0.010, 0.005], [0.020, 0.000]]
/// g2 = [[0.001, 0.001], [0.011, 0.006], [0.021, 0.002]]
/// result = traj_dist_rs.edwp(g1, g2, dist_type="spherical")
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (t1, t2, use_full_matrix=false, dist_type="euclidean"))]
pub fn edwp<'py>(
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t1: &Bound<'py, PyAny>,
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t2: &Bound<'py, PyAny>,
    use_full_matrix: bool,
    dist_type: &str,
) -> PyResult<PyDpResult> {
    let distance_type = DistanceType::from_str(dist_type).map_err(|_| {
        PyValueError::new_err(format!(
            "Invalid distance type '{dist_type}'. Expected 'euclidean' or 'spherical'."
        ))
    })?;

    // Convert Python objects to PyTrajectoryType
    let traj1 = PyTrajectoryType::try_from(t1)?;
    let traj2 = PyTrajectoryType::try_from(t2)?;

    // Pre-flight the EDwP full-matrix allocation: on huge inputs it would
    // abort the process inside the allocator instead of erroring. The kernel
    // keeps four n x m tables alive at once - value, delta and two (f64, f64)
    // edit tables - which is six f64 per cell.
    if use_full_matrix {
        crate::binding::check_matrix_allocation(
            crate::traits::CoordSequence::len(&traj1).saturating_mul(6),
            crate::traits::CoordSequence::len(&traj2),
        )?;
    }

    let result = crate::distance::edwp::edwp_with_distance_type(
        &traj1,
        &traj2,
        use_full_matrix,
        distance_type,
    );

    Ok(PyDpResult { inner: result })
}

define_stub_info_gatherer!(stub_info);
