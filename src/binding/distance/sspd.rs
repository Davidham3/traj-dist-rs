use crate::binding::sequence::types::PyTrajectoryType;
use pyo3::prelude::*;
use pyo3_stub_gen::{define_stub_info_gatherer, derive::gen_stub_pyfunction};

/// Compute the SSPD distance between two trajectories
///
/// The returned value is the mean of the two directional spd-distances,
/// consistently for both "euclidean" and "spherical".
/// Unpatched upstream traj-dist adds the two spherical directional scores
/// instead of averaging them (see bguillouet/traj-dist PR #23). The spherical
/// projection kernels also differ, so the results need not differ by exactly two.
///
/// # Arguments
/// * `t1` - First trajectory (list of [longitude, latitude] pairs)
/// * `t2` - Second trajectory (list of [longitude, latitude] pairs)
/// * `distance_type` - Distance type: "euclidean" or "spherical"
///
/// # Returns
/// * SSPD distance as f64
///
/// # Examples
/// ```python
/// import traj_dist_rs
///
/// t1 = [[0.0, 0.0], [1.0, 1.0]]
/// t2 = [[0.0, 1.0], [1.0, 0.0]]
/// dist = traj_dist_rs.sspd(t1, t2, distance_type="euclidean")
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (t1, t2, *, distance_type))]
pub fn sspd(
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

    // SSPD distance requires direct access to trajectory coordinates
    // to compute point-to-segment distances, so we use the CoordSequence version
    Ok(crate::sspd(&traj1, &traj2, distance_type)?)
}

define_stub_info_gatherer!(stub_info);
