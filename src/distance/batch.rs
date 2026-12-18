//! # Batch Computation Module
//!
//! This module provides batch computation functions for computing distances
//! between multiple trajectories efficiently.
//!
//! ## Functions
//!
//! - `pdist`: Compute pairwise distances between trajectories in a list
//! - `cdist`: Compute distances between two collections of trajectories
//!
//! ## Features
//!
//! - Support for all distance algorithms via `Metric` configuration
//! - Parallel processing with Rayon (optional)
//! - Zero-copy access to NumPy arrays (via Python bindings)
//! - Efficient memory layout
//!
//! ## Architecture
//!
//! This module uses the `Metric` struct which encapsulates the distance algorithm
//! and its parameters. To add a new algorithm:
//! 1. Add a new variant to the `DistanceAlgorithm` enum
/// 2. Add a matching branch in `Metric::distance()` method
/// 3. Add a factory method in the Python binding (`PyMetric`)
use crate::distance::base::TrajectoryCalculator;
pub use crate::distance::distance_type::DistanceType;
use crate::err::TrajDistError;
use crate::traits::{AsCoord, CoordSequence};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "progress")]
use indicatif::{ProgressBar, ProgressStyle};

#[cfg(feature = "progress")]
use std::io::IsTerminal;

#[cfg(feature = "progress")]
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[cfg(feature = "progress")]
use std::sync::Arc;

/// Progress tracker that adapts to the output environment.
///
/// - **TTY (terminal)**: Uses `indicatif::ProgressBar` for interactive progress display.
/// - **Non-TTY (piped/redirected)**: Uses an atomic counter with a monitor thread
///   that prints progress to stderr every 10 seconds.
#[cfg(feature = "progress")]
enum ProgressTracker {
    /// Interactive terminal progress bar (indicatif)
    Terminal(ProgressBar),
    /// Non-TTY logging: atomic counter + monitor thread
    Logging {
        counter: Arc<AtomicU64>,
        total: u64,
        stop_flag: Arc<AtomicBool>,
        monitor_handle: Option<std::thread::JoinHandle<()>>,
    },
}

#[cfg(feature = "progress")]
impl ProgressTracker {
    /// Create a new progress tracker.
    ///
    /// Automatically detects whether stdout is a terminal and chooses the
    /// appropriate progress display mode.
    fn new(total: u64, label: &str) -> Self {
        if std::io::stderr().is_terminal() {
            let progress_bar = ProgressBar::new(total);
            progress_bar.set_style(
                ProgressStyle::with_template(
                    "{msg}  {bar:40.cyan/blue}  {pos}/{len}  [{elapsed_precise}<{eta_precise}, {per_sec}]"
                )
                .expect("hardcoded progress bar template should be valid")
                .progress_chars("█▉▊▋▌▍▎▏  ")
            );
            progress_bar.set_message(label.to_string());
            Self::Terminal(progress_bar)
        } else {
            let counter = Arc::new(AtomicU64::new(0));
            let stop_flag = Arc::new(AtomicBool::new(false));

            let monitor_counter = Arc::clone(&counter);
            let monitor_stop = Arc::clone(&stop_flag);
            let monitor_label = label.to_string();

            let monitor_handle = std::thread::spawn(move || {
                while !monitor_stop.load(Ordering::Relaxed) {
                    std::thread::sleep(std::time::Duration::from_secs(10));
                    if monitor_stop.load(Ordering::Relaxed) {
                        break;
                    }
                    let current = monitor_counter.load(Ordering::Relaxed);
                    let percentage = if total > 0 {
                        (current as f64 / total as f64) * 100.0
                    } else {
                        0.0
                    };
                    eprintln!(
                        "[progress] {}: {}/{} ({:.1}%)",
                        monitor_label, current, total, percentage
                    );
                }
            });

            Self::Logging {
                counter,
                total,
                stop_flag,
                monitor_handle: Some(monitor_handle),
            }
        }
    }

    /// Increment the progress by `delta` units.
    fn inc(&self, delta: u64) {
        match self {
            Self::Terminal(pb) => pb.inc(delta),
            Self::Logging { counter, .. } => {
                counter.fetch_add(delta, Ordering::Relaxed);
            }
        }
    }

    /// Finish the progress tracker.
    ///
    /// For terminal mode, finishes the progress bar.
    /// For logging mode, signals the monitor thread to stop and joins it,
    /// then prints a final completion message.
    fn finish(&mut self) {
        match self {
            Self::Terminal(pb) => pb.finish(),
            Self::Logging {
                counter,
                total,
                stop_flag,
                monitor_handle,
            } => {
                stop_flag.store(true, Ordering::Relaxed);
                if let Some(handle) = monitor_handle.take() {
                    // Unpark the thread in case it's sleeping
                    handle.thread().unpark();
                    let _ = handle.join();
                }
                let final_count = counter.load(Ordering::Relaxed);
                eprintln!("[progress] done: {}/{}", final_count, total);
            }
        }
    }
}

#[cfg(feature = "progress")]
impl Drop for ProgressTracker {
    fn drop(&mut self) {
        // Safety net for panic / early-exit paths: `finish()` is skipped
        // there, and without this the non-TTY monitor thread would keep
        // waking every 10 seconds and printing forever.
        if let Self::Logging {
            stop_flag,
            monitor_handle,
            ..
        } = self
        {
            stop_flag.store(true, Ordering::Relaxed);
            if let Some(handle) = monitor_handle.take() {
                handle.thread().unpark();
                let _ = handle.join();
            }
        }
    }
}

/// A wrapper for optional progress tracking in parallel contexts.
///
/// This is needed because `ProgressTracker` contains a `JoinHandle` which is
/// not `Sync`. In parallel code, we only need the atomic counter or the
/// indicatif `ProgressBar` (which is `Sync`), so this wrapper extracts the
/// sync-safe parts.
///
/// `Sync` is derived, not asserted. The two payload variants borrow `ProgressBar` and
/// `Arc<AtomicU64>`, both already `Sync`, so an `unsafe impl Sync` here would add no
/// checking: it would only hide the day one of them stopped being `Sync`. The derive
/// re-checks the bound on every build that enables both features, which is also when the
/// parallel kernels below actually share this handle across worker threads.
#[cfg(all(feature = "progress", feature = "parallel"))]
enum SyncProgressRef<'a> {
    Terminal(&'a ProgressBar),
    Logging(&'a Arc<AtomicU64>),
    None,
}

#[cfg(all(feature = "progress", feature = "parallel"))]
impl SyncProgressRef<'_> {
    fn inc(&self, delta: u64) {
        match self {
            Self::Terminal(pb) => pb.inc(delta),
            Self::Logging(counter) => {
                counter.fetch_add(delta, Ordering::Relaxed);
            }
            Self::None => {}
        }
    }
}

#[cfg(all(feature = "progress", feature = "parallel"))]
impl ProgressTracker {
    /// Get a sync-safe reference for use in parallel computation.
    fn as_sync_ref(&self) -> SyncProgressRef<'_> {
        match self {
            Self::Terminal(pb) => SyncProgressRef::Terminal(pb),
            Self::Logging { counter, .. } => SyncProgressRef::Logging(counter),
        }
    }
}

/// Warn (once per process, on stderr) when `parallel = true` was requested
/// but this build has no `parallel` feature: the request is silently
/// downgraded to sequential computation. Consumers can check
/// [`crate::PARALLEL_ENABLED`] up front instead.
fn warn_if_parallel_ignored(parallel: bool) {
    #[cfg(not(feature = "parallel"))]
    {
        use std::io::Write;
        use std::sync::atomic::{AtomicBool, Ordering};
        static WARNED: AtomicBool = AtomicBool::new(false);
        if parallel && !WARNED.swap(true, Ordering::Relaxed) {
            let _ = writeln!(
                std::io::stderr(),
                "traj-dist-rs: parallel = true requested but the crate was built \
                 without the `parallel` feature; running sequentially (see \
                 traj_dist_rs::PARALLEL_ENABLED)"
            );
        }
    }
    #[cfg(feature = "parallel")]
    let _ = parallel;
}

/// Algorithms whose kernels are Euclidean-only (no spherical variant).
fn requires_euclidean(algorithm: DistanceAlgorithm) -> bool {
    matches!(
        algorithm,
        DistanceAlgorithm::DiscretFrechet | DistanceAlgorithm::EDwP | DistanceAlgorithm::Frechet
    )
}

/// SOWD grids lon/lat coordinates onto a geohash-aligned lattice, so it is
/// defined for geographic (Spherical) inputs only. Pre-converted integer cell
/// paths are served by [`crate::distance::sowd::sowd_grid_cells`] directly.
fn requires_spherical(algorithm: DistanceAlgorithm) -> bool {
    matches!(algorithm, DistanceAlgorithm::SOWD { .. })
}

/// Distance algorithm with parameters
///
/// This enum combines the algorithm selection with its required parameters,
/// providing type safety and preventing invalid parameter combinations.
///
/// `#[non_exhaustive]`: future releases may add variants, so downstream
/// matches need a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum DistanceAlgorithm {
    /// Symmetric Segment-Path Distance (no parameters)
    SSPD,
    /// Dynamic Time Warping (no parameters)
    DTW,
    /// Hausdorff Distance (no parameters)
    Hausdorff,
    /// Longest Common Subsequence with epsilon threshold
    LCSS { eps: f64 },
    /// Edit Distance on Real sequence with epsilon threshold (paper-faithful:
    /// index base case, `<= eps` matching)
    EDR { eps: f64 },
    /// traj-dist compatible EDR (zero-initialized boundary, strict `<` matching)
    EDRCompatTrajDist { eps: f64 },
    /// Edit distance with Real Penalty and gap point (standard semantics)
    ERP { g: [f64; 2] },
    /// traj-dist compatible ERP (the original library's gap-penalty
    /// normalization; see [`crate::distance::erp::erp_compat_traj_dist`])
    ERPCompatTrajDist { g: [f64; 2] },
    /// Discrete Frechet Distance (no parameters)
    DiscretFrechet,
    /// Edit Distance with Projections (no parameters, Euclidean only)
    EDwP,
    /// Frechet Distance (no parameters, Euclidean only)
    Frechet,
    /// Symmetrized One-Way Distance on a geohash-aligned cell lattice
    /// (Spherical only; see [`crate::distance::sowd`])
    SOWD { precision: usize },
}

impl DistanceAlgorithm {
    /// Short human-readable name (also used by the error messages below).
    fn name(&self) -> &'static str {
        match self {
            Self::SSPD => "SSPD",
            Self::DTW => "DTW",
            Self::Hausdorff => "Hausdorff",
            Self::LCSS { .. } => "LCSS",
            Self::EDR { .. } => "EDR",
            Self::EDRCompatTrajDist { .. } => "EDRCompatTrajDist",
            Self::ERP { .. } => "ERP",
            Self::ERPCompatTrajDist { .. } => "ERPCompatTrajDist",
            Self::DiscretFrechet => "Discret Frechet",
            Self::EDwP => "EDwP",
            Self::Frechet => "Frechet",
            Self::SOWD { .. } => "SOWD",
        }
    }

    /// Validate hyperparameters of the algorithm configuration.
    ///
    /// `eps` (LCSS/EDR family) must be finite and non-negative: a NaN `eps`
    /// silently disables every match and a negative `eps` can never match.
    /// `g` (ERP family) is a coordinate pair: any finite value is legal
    /// (negative longitudes included), NaN/inf is not.
    pub fn validate(&self) -> Result<(), TrajDistError> {
        match *self {
            Self::LCSS { eps } | Self::EDR { eps } | Self::EDRCompatTrajDist { eps } => {
                if !eps.is_finite() {
                    return Err(TrajDistError::InvalidParams(format!(
                        "eps must be finite, got {eps}"
                    )));
                }
                if eps < 0.0 {
                    return Err(TrajDistError::InvalidParams(format!(
                        "eps must be non-negative, got {eps}"
                    )));
                }
                Ok(())
            }
            Self::ERP { g } | Self::ERPCompatTrajDist { g } => {
                if !g[0].is_finite() || !g[1].is_finite() {
                    return Err(TrajDistError::InvalidParams(format!(
                        "gap point g must be finite, got [{}, {}]",
                        g[0], g[1]
                    )));
                }
                Ok(())
            }
            Self::SOWD { precision } => {
                if crate::distance::sowd::check_precision(precision).is_err() {
                    return Err(TrajDistError::InvalidParams(format!(
                        "precision must be between 1 and {}, got {precision}",
                        crate::distance::sowd::MAX_PRECISION
                    )));
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
}

impl std::fmt::Display for DistanceAlgorithm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.name())
    }
}

/// Metric configuration for distance calculations
///
/// This struct wraps a `DistanceAlgorithm` and `DistanceType` to provide
/// distance calculation for batch computation.
///
/// Note: This is different from `TrajectoryCalculator` in `base.rs`, which
/// is used for single trajectory pair computations with precomputed matrices.
///
/// # Example
///
/// ```rust
/// use traj_dist_rs::distance::batch::{Metric, DistanceAlgorithm, DistanceType};
///
/// let metric = Metric::new(
///     DistanceAlgorithm::LCSS { eps: 5.0 },
///     DistanceType::Euclidean,
/// )
/// .unwrap();
///
/// // Invalid combinations and hyperparameters are rejected at construction:
/// assert!(Metric::new(DistanceAlgorithm::Frechet, DistanceType::Spherical).is_err());
/// assert!(Metric::new(DistanceAlgorithm::LCSS { eps: -1.0 }, DistanceType::Euclidean).is_err());
/// ```
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Metric {
    algorithm: DistanceAlgorithm,
    distance_type: DistanceType,
}

impl Metric {
    /// Create a new metric
    ///
    /// # Arguments
    /// - `algorithm`: The distance algorithm to use
    /// - `distance_type`: The distance type (Euclidean or Spherical)
    ///
    /// # Errors
    /// - [`TrajDistError::InvalidParams`] when the algorithm/distance-type
    ///   combination is unsupported (Discrete Frechet, EDwP and continuous
    ///   Fréchet are Euclidean-only) or hyperparameters are invalid
    ///   (`eps` must be finite and non-negative; `g` must be finite).
    pub fn new(
        algorithm: DistanceAlgorithm,
        distance_type: DistanceType,
    ) -> Result<Self, TrajDistError> {
        algorithm.validate()?;
        let metric = Self {
            algorithm,
            distance_type,
        };
        metric.check_supported()?;
        Ok(metric)
    }

    /// Get the algorithm
    pub fn algorithm(&self) -> DistanceAlgorithm {
        self.algorithm
    }

    /// Get the distance type
    pub fn distance_type(&self) -> DistanceType {
        self.distance_type
    }
}

impl std::fmt::Display for Metric {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.algorithm.name(), self.distance_type)
    }
}

impl Metric {
    /// Compute the distance between two trajectories
    ///
    /// # Arguments
    /// - `traj1`: First trajectory
    /// - `traj2`: Second trajectory
    ///
    /// # Returns
    /// The distance value, or [`TrajDistError::InvalidParams`] for an
    /// unsupported algorithm/distance-type combination (checked again here
    /// so this method is safe on its own; [`Metric::new`] rejects the same
    /// combinations at construction time).
    pub fn distance<T: CoordSequence>(&self, traj1: &T, traj2: &T) -> Result<f64, TrajDistError>
    where
        T::Coord: AsCoord,
    {
        self.check_supported()?;
        Ok(self.distance_unchecked(traj1, traj2))
    }

    /// Combination guard shared by [`Metric::new`], [`Metric::distance`] and
    /// the batch entry points.
    fn check_supported(&self) -> Result<(), TrajDistError> {
        if self.distance_type == DistanceType::Spherical && requires_euclidean(self.algorithm) {
            return Err(TrajDistError::InvalidParams(format!(
                "{algo} only supports Euclidean distance",
                algo = self.algorithm
            )));
        }
        if self.distance_type == DistanceType::Euclidean && requires_spherical(self.algorithm) {
            return Err(TrajDistError::InvalidParams(format!(
                "{algo} only supports Spherical distance: it grids lon/lat coordinates onto a \
                 geohash-aligned lattice; for pre-converted integer cell paths call \
                 traj_dist_rs::distance::sowd::sowd_grid_cells directly",
                algo = self.algorithm
            )));
        }
        Ok(())
    }

    /// Hot-path computation assuming the combination is supported.
    fn distance_unchecked<T: CoordSequence>(&self, traj1: &T, traj2: &T) -> f64
    where
        T::Coord: AsCoord,
    {
        match self.algorithm {
            DistanceAlgorithm::SSPD => {
                crate::distance::sspd::sspd(traj1, traj2, self.distance_type)
            }
            DistanceAlgorithm::DTW => {
                let calculator = TrajectoryCalculator::new(traj1, traj2, self.distance_type);
                crate::distance::dtw::dtw(&calculator, false).distance
            }
            DistanceAlgorithm::Hausdorff => {
                crate::distance::hausdorff::hausdorff(traj1, traj2, self.distance_type)
            }
            DistanceAlgorithm::LCSS { eps } => {
                let calculator = TrajectoryCalculator::new(traj1, traj2, self.distance_type);
                crate::distance::lcss::lcss(&calculator, eps, false).distance
            }
            DistanceAlgorithm::EDR { eps } => {
                let calculator = TrajectoryCalculator::new(traj1, traj2, self.distance_type);
                crate::distance::edr::edr(&calculator, eps, false).distance
            }
            DistanceAlgorithm::EDRCompatTrajDist { eps } => {
                let calculator = TrajectoryCalculator::new(traj1, traj2, self.distance_type);
                crate::distance::edr::edr_compat_traj_dist(&calculator, eps, false).distance
            }
            DistanceAlgorithm::ERP { g } => {
                let calculator = TrajectoryCalculator::new(traj1, traj2, self.distance_type);
                crate::distance::erp::erp_standard(&calculator, &g, false).distance
            }
            DistanceAlgorithm::ERPCompatTrajDist { g } => {
                let calculator = TrajectoryCalculator::new(traj1, traj2, self.distance_type);
                crate::distance::erp::erp_compat_traj_dist(&calculator, &g, false).distance
            }
            DistanceAlgorithm::DiscretFrechet => {
                let calculator = TrajectoryCalculator::new(traj1, traj2, self.distance_type);
                crate::distance::discret_frechet::discret_frechet(&calculator, false).distance
            }
            DistanceAlgorithm::EDwP => {
                debug_assert_eq!(self.distance_type, DistanceType::Euclidean);
                crate::distance::edwp::edwp(traj1, traj2, false).distance
            }
            DistanceAlgorithm::Frechet => {
                debug_assert_eq!(self.distance_type, DistanceType::Euclidean);
                crate::distance::frechet::frechet(traj1, traj2)
            }
            DistanceAlgorithm::SOWD { precision } => {
                debug_assert_eq!(self.distance_type, DistanceType::Spherical);
                crate::distance::sowd::sowd_pair_value(traj1, traj2, precision)
            }
        }
    }
}

/// A single SOWD cell path (integer lattice indices), as produced by
/// [`crate::distance::sowd::trajectories_to_grid`].
type CellPath = Vec<[i64; 2]>;
/// Pre-gridded cell paths split per collection, for cdist.
type SowdCellSplit<'a> = (&'a [CellPath], &'a [CellPath]);

/// SOWD batch pre-step: rasterize every trajectory once onto a lattice shared
/// by the whole batch (the upstream `trajectory_set_grid` flow that its
/// `pdist(metric="sowd_grid")` intends but never delivers). Returning `None`
/// — non-finite or out-of-geohash-domain coordinates, a set with no points —
/// degrades to the per-pair [`Metric::distance_unchecked`] path, where the
/// unified degenerate-input policy applies.
///
/// Distances from the shared lattice are comparable across the whole matrix;
/// the per-pair entry point [`crate::distance::sowd::sowd_grid`] builds a
/// lattice from each pair alone and can score the same two trajectories
/// differently (both modes exist upstream, see the SOWD dev notes).
fn sowd_batch_cells<T: CoordSequence>(
    trajs_a: &[T],
    trajs_b: Option<&[T]>,
    metric: &Metric,
) -> Option<Vec<CellPath>> {
    match metric.algorithm() {
        DistanceAlgorithm::SOWD { precision } => {
            let mut refs: Vec<&T> =
                Vec::with_capacity(trajs_a.len() + trajs_b.map_or(0, <[T]>::len));
            refs.extend(trajs_a.iter());
            if let Some(b) = trajs_b {
                refs.extend(b.iter());
            }
            crate::distance::sowd::trajectories_to_grid(&refs, precision).ok()
        }
        _ => None,
    }
}

/// Compute pairwise distances between trajectories
///
/// Returns a compressed distance matrix (1D array) containing
/// distances for all unique pairs (i, j) where i < j.
///
/// # Symmetry Assumption
///
/// This function assumes that the distance metric is **symmetric**, i.e.,
/// `distance(A, B) == distance(B, A)`. All standard distance algorithms
/// in traj-dist-rs (SSPD, DTW, Hausdorff, LCSS, EDR, ERP, Discret Frechet)
/// satisfy this property.
///
/// **Important**: If your distance metric is **asymmetric**, use `cdist` instead
/// to compute the full distance matrix. Using `pdist` with asymmetric distances
/// will only compute half of the distances and may produce incorrect results.
///
/// # Arguments
/// * `trajectories` - Slice of trajectories
/// * `metric` - Metric configuration for distance calculation
/// * `parallel` - Whether to use parallel processing (default: true)
///
/// # Returns
/// * Vector of distances in row-major order of upper triangle
///
/// # Output Format
///
/// For `n` trajectories, the result is a 1D array of length `n * (n - 1) / 2`.
/// The distances are ordered as `d(0,1), d(0,2), ..., d(0,n-1), d(1,2), d(1,3), ..., d(n-2,n-1)`.
///
/// # Performance Notes
///
/// For large datasets (e.g., 10,000 trajectories), the parallel implementation
/// creates an intermediate index vector containing all unique pairs. This can
/// consume significant memory (~50 million tuples ≈ 400MB). For very large
/// datasets, consider processing in smaller batches.
///
/// # Example
///
/// ```rust
/// use traj_dist_rs::distance::batch::{pdist, Metric, DistanceAlgorithm, DistanceType};
///
/// let trajectories = vec![
///     vec![[0.0, 0.0], [1.0, 1.0]],
///     vec![[0.0, 1.0], [1.0, 0.0]],
///     vec![[0.5, 0.5], [1.5, 1.5]],
/// ];
///
/// let metric = Metric::new(
///     DistanceAlgorithm::SSPD,
///     DistanceType::Euclidean
/// ).unwrap();
/// let distances = pdist(&trajectories, &metric, true, false).unwrap();
/// ```
pub fn pdist<T>(
    trajectories: &[T],
    metric: &Metric,
    parallel: bool,
    show_progress: bool,
) -> Result<Vec<f64>, TrajDistError>
where
    T: CoordSequence + Sync,
{
    let n = trajectories.len();
    if n < 2 {
        return Err(TrajDistError::InvalidParams(
            "pdist requires at least 2 trajectories".to_string(),
        ));
    }

    // Fail fast on unsupported algorithm/distance-type combinations
    // (pre-rc.6 this panicked deep inside the pair loop).
    metric.check_supported()?;
    warn_if_parallel_ignored(parallel);

    // SOWD: grid the whole set once; other metrics see None.
    let cells = sowd_batch_cells(trajectories, None, metric);

    #[cfg(feature = "progress")]
    let mut tracker = if show_progress {
        let total = (n * (n - 1) / 2) as u64;
        Some(ProgressTracker::new(total, &format!("pdist [{}]", metric)))
    } else {
        None
    };

    #[cfg(not(feature = "progress"))]
    let _ = show_progress;

    // Use Rayon's global thread pool for parallel processing
    #[cfg(feature = "parallel")]
    let distances = if parallel {
        compute_pdist_parallel(
            trajectories,
            metric,
            cells.as_deref(),
            #[cfg(feature = "progress")]
            &tracker,
        )
    } else {
        compute_pdist_sequential(
            trajectories,
            metric,
            cells.as_deref(),
            #[cfg(feature = "progress")]
            &tracker,
        )
    };

    #[cfg(not(feature = "parallel"))]
    {
        let _ = parallel;
    }

    #[cfg(not(feature = "parallel"))]
    let distances = compute_pdist_sequential(
        trajectories,
        metric,
        cells.as_deref(),
        #[cfg(feature = "progress")]
        &tracker,
    );

    #[cfg(feature = "progress")]
    if let Some(ref mut t) = tracker {
        t.finish();
    }

    Ok(distances)
}

/// Compute pairwise distances sequentially
fn compute_pdist_sequential<T: CoordSequence>(
    trajectories: &[T],
    metric: &Metric,
    cells: Option<&[CellPath]>,
    #[cfg(feature = "progress")] tracker: &Option<ProgressTracker>,
) -> Vec<f64> {
    let n = trajectories.len();
    let mut distances = Vec::with_capacity(n * (n - 1) / 2);

    for i in 0..n {
        for j in (i + 1)..n {
            let dist = match cells {
                Some(c) => crate::distance::sowd::sowd_grid_cells(&c[i], &c[j]),
                None => metric.distance_unchecked(&trajectories[i], &trajectories[j]),
            };
            distances.push(dist);
            #[cfg(feature = "progress")]
            if let Some(t) = tracker {
                t.inc(1);
            }
        }
    }

    distances
}

/// Compute pairwise distances in parallel
///
/// Uses Rayon's global thread pool for efficient parallel execution.
/// Creates an index vector of all unique pairs, then computes distances
/// in parallel.
#[cfg(feature = "parallel")]
fn compute_pdist_parallel<T: CoordSequence + Sync>(
    trajectories: &[T],
    metric: &Metric,
    cells: Option<&[CellPath]>,
    #[cfg(feature = "progress")] tracker: &Option<ProgressTracker>,
) -> Vec<f64> {
    let n = trajectories.len();

    let pairs: Vec<(usize, usize)> = (0..n)
        .flat_map(|i| ((i + 1)..n).map(move |j| (i, j)))
        .collect();

    #[cfg(feature = "progress")]
    let sync_ref = match tracker {
        Some(t) => t.as_sync_ref(),
        None => SyncProgressRef::None,
    };

    #[cfg(feature = "progress")]
    {
        let progress = &sync_ref;
        pairs
            .into_par_iter()
            .map(|(i, j)| {
                let dist = match cells {
                    Some(c) => crate::distance::sowd::sowd_grid_cells(&c[i], &c[j]),
                    None => metric.distance_unchecked(&trajectories[i], &trajectories[j]),
                };
                progress.inc(1);
                dist
            })
            .collect()
    }

    #[cfg(not(feature = "progress"))]
    {
        pairs
            .into_par_iter()
            .map(|(i, j)| match cells {
                Some(c) => crate::distance::sowd::sowd_grid_cells(&c[i], &c[j]),
                None => metric.distance_unchecked(&trajectories[i], &trajectories[j]),
            })
            .collect()
    }
}

/// Compute distances between two trajectory collections
///
/// Returns a full distance matrix (2D array flattened to 1D).
///
/// # When to Use `cdist` vs `pdist`
///
/// - **Use `cdist`** when:
///   - Computing distances between two different trajectory collections
///   - Your distance metric is **asymmetric** (distance(A, B) != distance(B, A))
///   - You need the full distance matrix for both directions
///
/// - **Use `pdist`** when:
///   - Computing distances within a single trajectory collection
///   - Your distance metric is **symmetric** (distance(A, B) == distance(B, A))
///   - You want to save memory by using the compressed distance matrix format
///
/// # Arguments
/// * `trajectories_a` - First collection of trajectories
/// * `trajectories_b` - Second collection of trajectories
/// * `metric` - Metric configuration for distance calculation
/// * `parallel` - Whether to use parallel processing (default: true)
///
/// # Returns
/// * Flattened 2D array of distances with shape (n_a, n_b)
///
/// # Output Format
///
/// For `n_a` trajectories in the first collection and `n_b` trajectories in the second,
/// the result is a 1D array of length `n_a * n_b`. The distance at index `i * n_b + j`
/// represents the distance from `trajectories_a[i]` to `trajectories_b[j]`.
///
/// # Example
///
/// ```rust
/// use traj_dist_rs::distance::batch::{cdist, Metric, DistanceAlgorithm, DistanceType};
///
/// let trajectories_a = vec![
///     vec![[0.0, 0.0], [1.0, 1.0]],
///     vec![[0.0, 1.0], [1.0, 0.0]],
/// ];
/// let trajectories_b = vec![
///     vec![[0.5, 0.5], [1.5, 1.5]],
/// ];
///
/// let metric = Metric::new(
///     DistanceAlgorithm::SSPD,
///     DistanceType::Euclidean
/// ).unwrap();
/// let distances = cdist(&trajectories_a, &trajectories_b, &metric, true, false).unwrap();
/// ```
pub fn cdist<T>(
    trajectories_a: &[T],
    trajectories_b: &[T],
    metric: &Metric,
    parallel: bool,
    show_progress: bool,
) -> Result<Vec<f64>, TrajDistError>
where
    T: CoordSequence + Sync,
{
    let n_a = trajectories_a.len();
    let n_b = trajectories_b.len();

    if n_a == 0 {
        return Err(TrajDistError::InvalidParams(
            "cdist requires at least 1 trajectory in the first collection".to_string(),
        ));
    }

    if n_b == 0 {
        return Err(TrajDistError::InvalidParams(
            "cdist requires at least 1 trajectory in the second collection".to_string(),
        ));
    }

    // Fail fast on unsupported algorithm/distance-type combinations.
    metric.check_supported()?;
    warn_if_parallel_ignored(parallel);

    // SOWD: grid both collections onto one lattice spanning their union;
    // other metrics see None.
    let all_cells = sowd_batch_cells(trajectories_a, Some(trajectories_b), metric);
    let cells = all_cells.as_ref().map(|all| all.split_at(n_a));

    #[cfg(feature = "progress")]
    let mut tracker = if show_progress {
        let total = (n_a * n_b) as u64;
        Some(ProgressTracker::new(total, &format!("cdist [{}]", metric)))
    } else {
        None
    };

    #[cfg(not(feature = "progress"))]
    let _ = show_progress;

    let mut distances = vec![0.0; n_a * n_b];

    // Use Rayon's global thread pool for parallel processing
    #[cfg(feature = "parallel")]
    {
        if parallel {
            compute_cdist_parallel(
                trajectories_a,
                trajectories_b,
                &mut distances,
                metric,
                cells,
                #[cfg(feature = "progress")]
                &tracker,
            );
        } else {
            compute_cdist_sequential(
                trajectories_a,
                trajectories_b,
                &mut distances,
                metric,
                cells,
                #[cfg(feature = "progress")]
                &tracker,
            );
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        let _ = parallel;
        compute_cdist_sequential(
            trajectories_a,
            trajectories_b,
            &mut distances,
            metric,
            cells,
            #[cfg(feature = "progress")]
            &tracker,
        );
    }

    #[cfg(feature = "progress")]
    if let Some(ref mut t) = tracker {
        t.finish();
    }

    Ok(distances)
}

/// Compute cdist distances sequentially
fn compute_cdist_sequential<T: CoordSequence>(
    trajectories_a: &[T],
    trajectories_b: &[T],
    distances: &mut [f64],
    metric: &Metric,
    cells: Option<SowdCellSplit<'_>>,
    #[cfg(feature = "progress")] tracker: &Option<ProgressTracker>,
) {
    let n_b = trajectories_b.len();

    for (i, traj_a) in trajectories_a.iter().enumerate() {
        for (j, traj_b) in trajectories_b.iter().enumerate() {
            let idx = i * n_b + j;
            distances[idx] = match cells {
                Some((ca, cb)) => crate::distance::sowd::sowd_grid_cells(&ca[i], &cb[j]),
                None => metric.distance_unchecked(traj_a, traj_b),
            };
        }
        #[cfg(feature = "progress")]
        if let Some(t) = tracker {
            t.inc(n_b as u64);
        }
    }
}

/// Compute cdist distances in parallel
///
/// Uses Rayon's global thread pool and `par_chunks_mut` for efficient
/// in-place matrix filling. Progress is updated per row (n_b distances).
#[cfg(feature = "parallel")]
fn compute_cdist_parallel<T: CoordSequence + Sync>(
    trajectories_a: &[T],
    trajectories_b: &[T],
    distances: &mut [f64],
    metric: &Metric,
    cells: Option<SowdCellSplit<'_>>,
    #[cfg(feature = "progress")] tracker: &Option<ProgressTracker>,
) {
    let n_b = trajectories_b.len();

    #[cfg(feature = "progress")]
    let sync_ref = match tracker {
        Some(t) => t.as_sync_ref(),
        None => SyncProgressRef::None,
    };

    #[cfg(feature = "progress")]
    {
        let progress = &sync_ref;
        distances
            .par_chunks_mut(n_b)
            .enumerate()
            .for_each(|(i, row)| {
                for (j, dist) in row.iter_mut().enumerate() {
                    *dist = match cells {
                        Some((ca, cb)) => crate::distance::sowd::sowd_grid_cells(&ca[i], &cb[j]),
                        None => metric.distance_unchecked(&trajectories_a[i], &trajectories_b[j]),
                    };
                }
                progress.inc(n_b as u64);
            });
    }

    #[cfg(not(feature = "progress"))]
    {
        distances
            .par_chunks_mut(n_b)
            .enumerate()
            .for_each(|(i, row)| {
                for (j, dist) in row.iter_mut().enumerate() {
                    *dist = match cells {
                        Some((ca, cb)) => crate::distance::sowd::sowd_grid_cells(&ca[i], &cb[j]),
                        None => metric.distance_unchecked(&trajectories_a[i], &trajectories_b[j]),
                    };
                }
            });
    }
}
