//! Cross-distance (`cdist`) computation.

use super::cells::{SowdCellSplit, sowd_batch_cells};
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
