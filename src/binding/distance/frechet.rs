use crate::binding::sequence::types::PyTrajectoryType;
use pyo3::exceptions::PyValueError;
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
/// - Empty trajectories return the f64::MAX sentinel (1.7976931348623157e+308),
///   consistently with the other algorithms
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
    let traj1 = PyTrajectoryType::try_from(t1)?;
    let traj2 = PyTrajectoryType::try_from(t2)?;

    Ok(crate::distance::frechet::frechet(&traj1, &traj2))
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
    let traj1 = PyTrajectoryType::try_from(t1)?;
    let traj2 = PyTrajectoryType::try_from(t2)?;
    use crate::traits::CoordSequence;
    // A NaN threshold makes the comparison meaningless: the kernel answers
    // `false` for it, which is indistinguishable from a real "not within eps"
    // and hides the caller's bug. Every other threshold-taking entry point
    // (lcss, edr, Metric::lcss, Metric::edr) rejects a non-finite eps.
    // A negative threshold is different: it is a well-formed question with a
    // well-formed answer (`false`, since distances are non-negative), so it is
    // left alone.
    if eps.is_nan() {
        return Err(PyValueError::new_err(
            "eps must not be NaN: a NaN threshold makes \"is the Fréchet distance at \
             most eps?\" unanswerable, so it is rejected rather than answered with false",
        ));
    }
    if traj1.len() == 0 || traj2.len() == 0 {
        return Err(PyValueError::new_err(
            "is_frechet_distance_at_most requires trajectories with at least 1 point",
        ));
    }
    let (a, b) = if traj1.len() <= traj2.len() {
        (&traj1, &traj2)
    } else {
        (&traj2, &traj1)
    };
    Ok(crate::distance::frechet::is_frechet_distance_at_most(
        a, b, eps,
    ))
}

define_stub_info_gatherer!(stub_info);
