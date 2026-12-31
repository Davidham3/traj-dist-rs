//! # traj-dist-rs
//!
//! `traj-dist-rs` is a high-performance trajectory distance and similarity measurement library implemented in Rust.
//! It provides efficient implementations of various trajectory distance algorithms with both
//! Rust native APIs and Python bindings.
//!
//! ## Overview
//!
//! This crate implements multiple trajectory distance algorithms including:
//!
//! - SSPD (Symmetric Segment-Path Distance)
//! - DTW (Dynamic Time Warping)
//! - Hausdorff Distance
//! - LCSS (Longest Common Subsequence)
//! - EDR (Edit Distance on Real sequence)
//! - ERP (Edit distance with Real Penalty)
//! - Frechet Distance (Continuous) - Euclidean only
//! - Discrete Frechet Distance
//! - EDwP (Edit Distance with Projections) - Euclidean and Spherical
//! - SOWD (Symmetrized One-Way Distance) - Spherical only, geohash cell lattice
//!
//! Trajectory similarity is often measured via trajectory distances such as DTW, LCSS, EDR, ERP, EDwP, Hausdorff, (Discrete) Fréchet, and SSPD.
//!
//! ## Features
//!
//! - High-performance Rust implementations
//! - Support for both Euclidean and Spherical(Haversine / great-circle) distance calculations
//! - Python bindings via PyO3
//! - Compatible with the original `traj-dist` library
//! - Support for various trajectory distance algorithms
//! - Batch computation functions (pdist, cdist) with parallel processing
//! - Zero-copy NumPy array support for Python bindings
//! - Zero-copy struct-of-arrays trajectory input via `SoACoords` (borrowed x/y slices)
//!
//! ## Similarity vs Distance
//!
//! This library computes trajectory **distances**, which can be easily converted to **similarity scores**:
//!
//! - **Similarity = 1 / (1 + distance)**: Commonly used for similarity scoring
//! - **Similarity = exp(-distance / σ)**: Gaussian kernel similarity, where σ controls the sensitivity
//! - **Normalized LCSS and traj-dist-compatible EDR**: These scores are in [0, 1]; standard EDR is a raw edit count.
//!
//! For example, if DTW distance is 2.0:
//! ```rust
//! let distance = 2.0;
//! let similarity = 1.0 / (1.0 + distance);  // similarity = 0.333
//! ```
//!
//! ## Use Cases and Applications
//!
//! This library is useful for various trajectory analysis tasks:
//!
//! - **Trajectory similarity search**: Find similar trajectories from a database via kNN and pdist/cdist
//! - **Nearest neighbor retrieval**: Query by example trajectory
//! - **Trajectory clustering**: Group similar trajectories together
//! - **Map-matching preprocessing**: Match GPS traces to road networks
//! - **Anomaly detection**: Identify unusual trajectory patterns
//! - **Route pattern mining**: Discover common movement patterns
//! - **Mobility data analysis**: Analyze GPS traces and movement data
//! - **Time series similarity**: Treat trajectories as 2D time series
//!
//! ## Glossary and Terminology
//!
//! - **Trajectory similarity / distance / dissimilarity**: Related concepts for measuring how alike two trajectories are
//! - **Sequence alignment**: Matching elements between two sequences (e.g., DTW, LCSS)
//! - **Warping / matching**: Non-linear alignment between sequences (DTW concept)
//! - **Spatiotemporal trajectories / GPS traces**: Trajectories with both spatial (location) and temporal (time) information
//!
//! ## Usage
//!
//! Import the distance API from the crate root. Pair operations accept different
//! coordinate representations on either side. They error on invalid inputs or
//! a non-finite distance instead of returning a numeric sentinel.
//!
//! ```compile_fail
//! use traj_dist_rs::prelude::*;
//! ```
//! ```compile_fail
//! use traj_dist_rs::distance::base::TrajectoryCalculator;
//! ```
//!
//! ```rust
//! use traj_dist_rs::{sspd, DistanceType};
//!
//! let traj1 = vec![[0.0, 0.0], [1.0, 1.0]];
//! let traj2 = vec![[0.0, 1.0], [1.0, 0.0]];
//!
//! let distance = sspd(&traj1, &traj2, DistanceType::Euclidean).unwrap();
//! println!("SSPD distance: {}", distance);
//!
//! // Convert to similarity score
//! let similarity = 1.0 / (1.0 + distance);
//! println!("SSPD similarity: {}", similarity);
//! ```

mod distance;
mod err;
mod traits;

pub use distance::api::{
    discrete_frechet, discrete_frechet_from_cost_matrix, dtw, dtw_from_cost_matrix, edr,
    edr_compat_traj_dist, edr_compat_traj_dist_from_cost_matrix, edr_from_cost_matrix, edwp, erp,
    erp_compat_traj_dist, erp_compat_traj_dist_from_cost_matrix, erp_from_cost_matrix, frechet,
    hausdorff, is_frechet_distance_at_most, lcss, lcss_from_cost_matrix, sowd, sspd,
};
pub use distance::batch::{
    BatchOptions, DistanceAlgorithm, Metric, RowwiseOptions, SowdLatticeScope, cdist, pdist,
    rowwise,
};
pub use distance::distance_type::DistanceType;
pub use distance::scratch::Scratch;
pub use distance::{DpOutput, DpResult};
pub use err::{RowwiseSide, TrajDistError, TrajectoryIssue, TrajectoryLocation};
pub use traits::{AsCoord, CoordSequence, SoACoord, SoACoords};

/// Whether batch `pdist`/`cdist` can actually run in parallel.
///
/// The `parallel` feature is optional; when it is not compiled in, the
/// `parallel` argument of [`pdist`]/[`cdist`] is ignored and computation is
/// sequential. Check this constant instead of guessing from the argument:
///
/// ```
/// use traj_dist_rs::{BatchOptions, DistanceAlgorithm, DistanceType, Metric, PARALLEL_ENABLED, pdist};
///
/// let metric = Metric::new(DistanceAlgorithm::Sspd, DistanceType::Euclidean).unwrap();
/// let trajectories = vec![
///     vec![[0.0, 0.0], [1.0, 1.0]],
///     vec![[0.0, 1.0], [1.0, 0.0]],
/// ];
/// // Passing PARALLEL_ENABLED keeps the request honest: on a build without the
/// // feature the call still works, just sequentially. Branch on the constant to
/// // fall back to your own pool (joblib / rayon) when you really need parallelism.
/// let distances = pdist(&trajectories, &metric, BatchOptions { parallel: PARALLEL_ENABLED, show_progress: false }).unwrap();
/// assert_eq!(distances.len(), 1);
/// ```
pub const PARALLEL_ENABLED: bool = cfg!(feature = "parallel");

#[cfg(feature = "python-binding")]
pub(crate) mod binding;

#[cfg(feature = "python-binding")]
use pyo3::prelude::*;

/// Entry point for `src/bin/stub_gen.rs`.
///
/// The binary is its own crate, so it cannot see `binding` now that the module is
/// `pub(crate)`. This is one hidden bridge instead of exposing the whole binding
/// module: it is not part of the Rust API and is compiled only with `python-binding`.
#[cfg(feature = "python-binding")]
#[doc(hidden)]
pub fn __generate_stubs() -> pyo3_stub_gen::Result<()> {
    let mut info = crate::binding::distance::sspd::stub_info()?;
    crate::binding::err::fix_rowwise_stub_base(&mut info);
    info.generate()?;

    // pyo3-stub-gen indents empty docstring lines. Normalize these on every
    // regeneration so the checked-in stub stays byte-for-byte reproducible.
    let path = info.python_root.join("traj_dist_rs/_lib.pyi");
    let stub = std::fs::read_to_string(&path)?;
    let mut normalized = String::with_capacity(stub.len());
    for line in stub.trim_end().lines() {
        normalized.push_str(line.trim_end());
        normalized.push('\n');
    }
    std::fs::write(path, normalized)?;
    Ok(())
}

/// Trajectory distance calculation library
///
/// `gil_used = false` is a promise to a free-threaded interpreter that this module is
/// safe to import with the GIL switched off, so the GIL stays off and the wheel ships
/// as a supported `cp*t` build. It covers every entry point below, including the
/// batch functions that call `py.detach()`. NumPy guards stay
/// attached while detached workers borrow only the underlying slices. What the
/// promise does not buy is isolation from the caller: a call reads input arrays in
/// place, so writing to them from another thread mid-call changes the answer. That
/// boundary is documented under "Free-threaded Python" in `known_limitations.md`, and
/// `py_tests/test_free_threaded.py` keeps both halves honest.
#[cfg(feature = "python-binding")]
#[pymodule(gil_used = false)]
fn _lib(py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "TrajDistError",
        py.get_type::<crate::binding::err::TrajDistError>(),
    )?;

    crate::binding::err::register_rowwise_error(py, m)?;

    // Register the DpResult class
    m.add_class::<crate::binding::PyDpResult>()?;

    // Register the Metric class for batch computation
    m.add_class::<crate::binding::batch::PyMetric>()?;

    // Register batch computation functions
    m.add_function(wrap_pyfunction!(crate::binding::batch::pdist, m)?)?;
    m.add_function(wrap_pyfunction!(crate::binding::batch::cdist, m)?)?;
    m.add_function(wrap_pyfunction!(crate::binding::rowwise::rowwise, m)?)?;

    // Register distance functions
    m.add_function(wrap_pyfunction!(crate::binding::distance::sspd::sspd, m)?)?;
    m.add_function(wrap_pyfunction!(crate::binding::distance::dtw::dtw, m)?)?;
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::dtw::dtw_with_matrix,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::hausdorff::hausdorff,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(crate::binding::distance::lcss::lcss, m)?)?;
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::lcss::lcss_with_matrix,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(crate::binding::distance::edr::edr, m)?)?;
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::edr::edr_with_matrix,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::edr::edr_compat_traj_dist,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::edr::edr_compat_traj_dist_with_matrix,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::discrete_frechet::discrete_frechet,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::discrete_frechet::discrete_frechet_with_matrix,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::erp::erp_compat_traj_dist,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::erp::erp_compat_traj_dist_with_matrix,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(crate::binding::distance::erp::erp, m)?)?;
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::erp::erp_with_matrix,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(crate::binding::distance::edwp::edwp, m)?)?;
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::frechet::frechet,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::frechet::is_frechet_distance_at_most,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(crate::binding::distance::sowd::sowd, m)?)?;

    // Register helper function for pickle deserialization
    m.add_function(wrap_pyfunction!(
        crate::binding::__dp_result_from_pickle,
        m
    )?)?;

    Ok(())
}
