use crate::binding::sequence::types::PyTrajectoryType;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::{define_stub_info_gatherer, derive::gen_stub_pyfunction};

/// Compute the SOWD (Symmetrized One-Way Distance) between two trajectories
///
/// SOWD compares trajectories in a grid representation: both trajectories are
/// rasterized onto a shared geohash-aligned cell lattice at `precision`, each
/// polyline segment is walked cell by cell, and the distance is the mean
/// nearest-cell distance in cell-index space, symmetrized over both directions.
///
/// This mirrors traj-dist's `sowd_grid(t1, t2, type_d="spherical",
/// converted=False, precision=p)` with a cleaner signature and a fixed
/// degenerate-input contract (see below). The result is in **cell-index
/// units**: it is not metres, it depends on `precision` and latitude, and it
/// is not comparable across precisions or with any of the polyline-space
/// measures.
///
/// # Arguments
/// * `t1` - First trajectory (list of [longitude, latitude] pairs)
/// * `t2` - Second trajectory (list of [longitude, latitude] pairs)
/// * `precision` - Geohash precision (1..=12); larger cells = coarser grid
///
/// # Returns
/// * SOWD distance as f64 (cell-index units). Degenerate inputs follow this
///   library's unified policy: any NaN coordinate -> NaN, any infinite
///   coordinate -> Infinity, an empty trajectory -> the maximum float;
///   finite coordinates outside the geohash domain (|lat| > 90 or
///   |lon| > 180) -> NaN.
///
/// # Notes
/// * `pdist` / `cdist` with `Metric.sowd()` rasterize the whole batch onto
///   one shared lattice; this pairwise function builds a lattice from the two
///   trajectories alone, so the same pair can score slightly differently
///   between the two modes (both exist upstream, see the SOWD docs).
/// * Unlike upstream traj-dist, a single-point trajectory is supported and
///   grids to a one-cell path (upstream raises IndexError), and cell paths
///   with consecutive duplicate cells never return infinity (upstream's
///   incremental kernel can).
///
/// # Examples
/// ```python
/// import traj_dist_rs
///
/// t1 = [[0.001, 0.001], [0.02, 0.011], [0.041, 0.001]]
/// t2 = [[0.001, 0.006], [0.02, 0.016], [0.051, 0.006]]
/// dist = traj_dist_rs.sowd(t1, t2, precision=7)
/// ```
#[gen_stub_pyfunction]
#[pyfunction(signature = (t1, t2, precision = 7))]
pub fn sowd(
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t1: &Bound<'_, PyAny>,
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t2: &Bound<'_, PyAny>,
    precision: usize,
) -> PyResult<f64> {
    crate::distance::sowd::check_precision(precision)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let traj1 = PyTrajectoryType::try_from(t1)?;
    let traj2 = PyTrajectoryType::try_from(t2)?;

    Ok(crate::distance::sowd::sowd_grid(&traj1, &traj2, precision))
}

define_stub_info_gatherer!(stub_info);
