use crate::binding::sequence::types::PyTrajectoryType;
use pyo3::prelude::*;
use pyo3_stub_gen::{define_stub_info_gatherer, derive::gen_stub_pyfunction};

/// Compute the exact continuous Frechet distance between two trajectories
///
/// The Frechet distance considers all continuous points along the curve
/// segments (unlike Discrete Frechet which only considers vertices).
/// Intuitively, it is the minimum leash length required for a person and
/// their dog to walk along the two curves without backtracking.
///
/// The implementation computes the exact value by bisecting an exact
/// decision procedure ([`is_frechet_distance_at_most`]: directional
/// Eiter-Mannila free-space propagation) over double-precision `eps` until
/// adjacent doubles meet, returning the accepting end: the smallest double
/// the predicate accepts, within a few ulp (~1e-15 relative, either
/// direction) of the true value — the residual is the predicate's rounding
/// envelope around critical values, not the bisection resolution. The
/// invariants `Frechet <= Discrete Frechet` and monotonicity hold by
/// construction. (Versions before 1.0.0-rc.6 used a simplified kernel that
/// could deviate from the exact value in both directions; e.g. it returned
/// 8.94427190999916 instead of 10.0 for `[[0,0],[10,0]]` vs
/// `[[0,0],[5,10],[10,0]]`.)
///
/// # Arguments
/// * `t1` - First trajectory (list of [x, y] pairs or numpy array)
/// * `t2` - Second trajectory (list of [x, y] pairs or numpy array)
///
/// # Returns
/// * The Frechet distance as a float
///
/// # Notes
/// - Frechet distance only supports Euclidean distance (not spherical distance)
/// - Empty trajectories and non-finite coordinates raise a validation error
/// - A one-point trajectory is measured exactly: its distance to a curve is
///   the farthest distance from that point to the curve
/// - Time complexity O(n*m*log(1/tol)) per distance (~50 decision calls),
///   space O(n*m)
///
/// # Examples
/// ```python
/// import traj_dist_rs
///
/// t1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]]
/// t2 = [[0.0, 0.5], [1.0, 1.5], [2.0, 0.5]]
///
/// distance = traj_dist_rs.frechet(t1, t2)
/// print(f"Frechet distance: {distance}")
/// ```
#[gen_stub_pyfunction]
#[pyfunction]
pub fn frechet(
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t1: &Bound<'_, PyAny>,
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t2: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    let t1 = PyTrajectoryType::try_from(t1)?;
    let traj1 = t1.view();
    let t2 = PyTrajectoryType::try_from(t2)?;
    let traj2 = t2.view();

    Ok(crate::frechet(&traj1, &traj2)?)
}

/// Decide whether the continuous Frechet distance is at most `eps`
///
/// Exact decision procedure (directional Eiter-Mannila reachability over
/// the free-space diagram): a cell is entered through its left/bottom sides
/// and exits through the top/right sides as the shadow of the entry interval
/// inside the convex cell free region. Sound and complete up to floating
/// point rounding, which makes it usable as a certificate for the returned
/// distance: for `d = frechet(t1, t2)` this predicate accepts `d` and
/// rejects any value below the final bisection bracket.
///
/// # Arguments
/// * `t1` - First trajectory (list of [x, y] pairs or numpy array)
/// * `t2` - Second trajectory (list of [x, y] pairs or numpy array)
/// * `eps` - Candidate leash length (non-negative)
///
/// # Returns
/// * `True` if the continuous Frechet distance is <= `eps`, `False` otherwise
///
/// # Examples
/// ```python
/// import traj_dist_rs
///
/// p = [[0.0, 0.0], [10.0, 0.0]]
/// q = [[0.0, 0.0], [5.0, 10.0], [10.0, 0.0]]
/// assert traj_dist_rs.is_frechet_distance_at_most(p, q, 10.0)
/// assert not traj_dist_rs.is_frechet_distance_at_most(p, q, 9.99)
/// ```
#[gen_stub_pyfunction]
#[pyfunction]
pub fn is_frechet_distance_at_most(
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t1: &Bound<'_, PyAny>,
    #[gen_stub(override_type(type_repr="typing.List[typing.List[float]] | numpy.ndarray", imports=("typing", "numpy")))]
    t2: &Bound<'_, PyAny>,
    eps: f64,
) -> PyResult<bool> {
    crate::distance::validation::frechet_threshold(eps)?;
    let t1 = PyTrajectoryType::try_from(t1)?;
    let traj1 = t1.view();
    let t2 = PyTrajectoryType::try_from(t2)?;
    let traj2 = t2.view();
    Ok(crate::is_frechet_distance_at_most(&traj1, &traj2, eps)?)
}

define_stub_info_gatherer!(stub_info);
