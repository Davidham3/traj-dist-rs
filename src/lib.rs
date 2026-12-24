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
//! - **Normalized LCSS/EDR**: These algorithms can return normalized scores in [0, 1] range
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
//! ```rust
//! use traj_dist_rs::distance::sspd::sspd;
//! use traj_dist_rs::distance::distance_type::DistanceType;
//!
//! let traj1 = vec![[0.0, 0.0], [1.0, 1.0]];
//! let traj2 = vec![[0.0, 1.0], [1.0, 0.0]];
//!
//! let distance = sspd(&traj1, &traj2, DistanceType::Euclidean);
//! println!("SSPD distance: {}", distance);
//!
//! // Convert to similarity score
//! let similarity = 1.0 / (1.0 + distance);
//! println!("SSPD similarity: {}", similarity);
//! ```

pub mod distance;
pub mod err;
pub mod traits;

// ---------------------------------------------------------------------------
// Root-level re-exports (convenience; see also the `prelude` module)
// ---------------------------------------------------------------------------

pub use distance::DpResult;
pub use distance::base::{DistanceCalculator, PrecomputedDistanceCalculator, TrajectoryCalculator};
pub use distance::batch::{DistanceAlgorithm, Metric, cdist, pdist};
pub use distance::discret_frechet::discret_frechet;
pub use distance::distance_type::DistanceType;
pub use distance::dtw::dtw;
pub use distance::edr::{edr, edr_compat_traj_dist};
pub use distance::edwp::{edwp, edwp_with_distance_type};
pub use distance::erp::{erp_compat_traj_dist, erp_standard};
pub use distance::frechet::{frechet, is_frechet_distance_at_most};
pub use distance::hausdorff::hausdorff;
pub use distance::lcss::lcss;
pub use distance::scratch::Scratch;
pub use distance::sowd::sowd_grid;
pub use distance::sspd::sspd;
pub use err::TrajDistError;
pub use traits::{AsCoord, CoordSequence, SoACoord, SoACoords};

/// Whether batch `pdist`/`cdist` can actually run in parallel.
///
/// The `parallel` feature is optional; when it is not compiled in, the
/// `parallel` argument of [`pdist`]/[`cdist`] is ignored and computation is
/// sequential. Check this constant instead of guessing from the argument:
///
/// ```
/// use traj_dist_rs::{DistanceAlgorithm, DistanceType, Metric, PARALLEL_ENABLED, pdist};
///
/// let metric = Metric::new(DistanceAlgorithm::SSPD, DistanceType::Euclidean).unwrap();
/// let trajectories = vec![
///     vec![[0.0, 0.0], [1.0, 1.0]],
///     vec![[0.0, 1.0], [1.0, 0.0]],
/// ];
/// // Passing PARALLEL_ENABLED keeps the request honest: on a build without the
/// // feature the call still works, just sequentially. Branch on the constant to
/// // fall back to your own pool (joblib / rayon) when you really need parallelism.
/// let distances = pdist(&trajectories, &metric, PARALLEL_ENABLED, false).unwrap();
/// assert_eq!(distances.len(), 1);
/// ```
pub const PARALLEL_ENABLED: bool = cfg!(feature = "parallel");

/// Namespace-friendly re-export of the public API.
///
/// ```
/// use traj_dist_rs::prelude::*;
///
/// let t1 = vec![[0.0, 0.0], [1.0, 1.0]];
/// let t2 = vec![[0.0, 1.0], [1.0, 0.0]];
/// let d = sspd(&t1, &t2, DistanceType::Euclidean);
/// assert!(d > 0.0);
/// ```
pub mod prelude {
    pub use crate::{
        AsCoord, CoordSequence, DistanceAlgorithm, DistanceCalculator, DistanceType, DpResult,
        PARALLEL_ENABLED, PrecomputedDistanceCalculator, Scratch, SoACoord, SoACoords,
        TrajDistError, TrajectoryCalculator, cdist, discret_frechet, dtw, edr,
        edr_compat_traj_dist, edwp, edwp_with_distance_type, erp_compat_traj_dist, erp_standard,
        frechet, hausdorff, is_frechet_distance_at_most, lcss, pdist, sowd_grid, sspd,
    };
}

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
    crate::binding::distance::sspd::stub_info()?.generate()?;
    Ok(())
}

/// Trajectory distance calculation library
///
/// `gil_used = false` is a promise to a free-threaded interpreter that this module is
/// safe to import with the GIL switched off, so the GIL stays off and the wheel ships
/// as a supported `cp*t` build. It covers every entry point below, not only the two
/// batch functions that call `py.detach()`: nothing here mutates a global (the single
/// flag is `AtomicBool`), the only `unsafe impl Send`/`Sync` is the zero-copy
/// trajectory view, and the free-threaded suite is green with the GIL off. What the
/// promise does not buy is isolation from the caller: a call reads input arrays in
/// place, so writing to them from another thread mid-call changes the answer. That
/// boundary is documented under "Free-threaded Python" in `known_limitations.md`, and
/// `py_tests/test_free_threaded.py` keeps both halves honest.
#[cfg(feature = "python-binding")]
#[pymodule(gil_used = false)]
fn _lib(_py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Register the DpResult class
    m.add_class::<crate::binding::PyDpResult>()?;

    // Register the Metric class for batch computation
    m.add_class::<crate::binding::batch::PyMetric>()?;

    // Register batch computation functions
    m.add_function(wrap_pyfunction!(crate::binding::batch::pdist, m)?)?;
    m.add_function(wrap_pyfunction!(crate::binding::batch::cdist, m)?)?;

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
        crate::binding::distance::discret_frechet::discret_frechet,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::discret_frechet::discret_frechet_with_matrix,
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
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::erp::erp_standard,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        crate::binding::distance::erp::erp_standard_with_matrix,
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
