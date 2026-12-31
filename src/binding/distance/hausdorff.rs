use crate::binding::sequence::types::PyTrajectoryType;
use pyo3::prelude::*;
use pyo3_stub_gen::{define_stub_info_gatherer, derive::gen_stub_pyfunction};

/// Compute the Hausdorff distance between two trajectories
///
/// # Arguments
/// * `t1` - First trajectory (list of [longitude, latitude] pairs)
/// * `t2` - Second trajectory (list of [longitude, latitude] pairs)
/// * `distance_type` - Distance type: "euclidean" or "spherical"
///
/// # Returns
/// * Hausdorff distance as f64
///
/// # Notes
/// - A one-point trajectory is measured as the distance to that point: both
///   distance types return the real point-to-point distance. Unlike Hausdorff,
///   SSPD requires at least two points per side.
///
/// # Examples
/// ```python
/// import traj_dist_rs
///
/// t1 = [[0.0, 0.0], [1.0, 1.0]]
/// t2 = [[0.0, 1.0], [1.0, 0.0]]
/// dist = traj_dist_rs.hausdorff(t1, t2, distance_type="euclidean")
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (t1, t2, *, distance_type))]
pub fn hausdorff(
    #[gen_stub(override_type(type_repr="typing.Sequence[typing.Sequence[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t1: &Bound<'_, PyAny>,
    #[gen_stub(override_type(type_repr="typing.Sequence[typing.Sequence[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t2: &Bound<'_, PyAny>,
    distance_type: &str,
) -> PyResult<f64> {
    // Parse distance type using FromStr
    let distance_type = crate::binding::parse_distance_type(distance_type)?;

    // Convert Python objects to PyTrajectoryType
    let t1 = PyTrajectoryType::try_from(t1)?;
    let traj1 = t1.view();
    let t2 = PyTrajectoryType::try_from(t2)?;
    let traj2 = t2.view();

    // Pre-flight the n x m pairwise matrix materialised by the kernel.
    crate::binding::check_matrix_allocation(
        crate::traits::CoordSequence::len(&traj1).saturating_mul(2),
        crate::traits::CoordSequence::len(&traj2),
    )?;

    // Hausdorff distance requires direct access to trajectory coordinates
    // to compute point-to-segment distances, so we use the CoordSequence version
    Ok(crate::hausdorff(&traj1, &traj2, distance_type)?)
}

define_stub_info_gatherer!(stub_info);
