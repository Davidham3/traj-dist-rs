//! Pairwise distance (`pdist`) computation.

use super::cells::{CellPath, sowd_batch_cells};
use super::metric::Metric;
#[cfg(feature = "progress")]
use super::progress::ProgressTracker;
#[cfg(all(feature = "progress", feature = "parallel"))]
use super::progress::SyncProgressRef;
use super::progress::warn_if_parallel_ignored;
use crate::err::TrajDistError;
use crate::traits::CoordSequence;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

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
