//! Cross-collection distances.

use super::{
    BatchOptions, Metric, allocate_output, cells::sowd_batch_cells,
    progress::warn_if_parallel_ignored, validate_entry,
};
use crate::distance::{sowd::sowd_grid_cells, validation};
use crate::{CoordSequence, DpOutput, Scratch, TrajDistError, TrajectoryLocation};

#[cfg(feature = "progress")]
use super::progress::ProgressTracker;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Compute the full cross-collection distance matrix, flattened in row-major order.
/// Both collections must be nonempty. Row `i` contains distances from `first[i]`.
pub fn cdist<T: CoordSequence + Sync>(
    first: &[T],
    second: &[T],
    metric: &Metric,
    options: BatchOptions,
) -> Result<Vec<f64>, TrajDistError> {
    if first.is_empty() || second.is_empty() {
        return Err(TrajDistError::InvalidParams(
            "cdist requires at least one trajectory per collection".into(),
        ));
    }
    let total = cdist_output_len(first.len(), second.len())?;
    let mut max_first = 0;
    let mut max_second = 0;
    for (index, trajectory) in first.iter().enumerate() {
        max_first = max_first.max(validate_entry(
            trajectory,
            metric,
            TrajectoryLocation::CdistFirst { index },
        )?);
    }
    for (index, trajectory) in second.iter().enumerate() {
        max_second = max_second.max(validate_entry(
            trajectory,
            metric,
            TrajectoryLocation::CdistSecond { index },
        )?);
    }
    cdist_validated(
        first,
        second,
        metric,
        options,
        total,
        (max_first, max_second),
    )
}

pub(crate) fn cdist_output_len(rows: usize, cols: usize) -> Result<usize, TrajDistError> {
    validation::output_len(rows.checked_mul(cols))
}

/// Internal execution: callers must check cardinality/output size and validate
/// both collections in order, passing the maximum validated length of each.
pub(crate) fn cdist_validated<T: CoordSequence + Sync>(
    first: &[T],
    second: &[T],
    metric: &Metric,
    options: BatchOptions,
    total: usize,
    max_lengths: (usize, usize),
) -> Result<Vec<f64>, TrajDistError> {
    let width = second.len();
    validation::working_shape(
        max_lengths.0,
        max_lengths.1,
        metric.algorithm(),
        DpOutput::DistanceOnly,
    )?;
    let mut distances = allocate_output(total)?;
    let paths = sowd_batch_cells(first, second, metric)?;
    let cells = paths.as_ref().map(|p| p.split_at(first.len()));
    warn_if_parallel_ignored(options.parallel);

    #[cfg(feature = "progress")]
    let mut tracker = options
        .show_progress
        .then(|| ProgressTracker::new(total as u64, &format!("cdist [{metric}]")));

    let fill_row = |scratch: &mut Scratch, (i, row): (usize, &mut [f64])| {
        for (j, slot) in row.iter_mut().enumerate() {
            *slot = match cells {
                Some((a, b)) => validation::finite(sowd_grid_cells(&a[i], &b[j])),
                None => metric.distance_validated(scratch, &first[i], &second[j]),
            }?;
        }
        Ok::<(), TrajDistError>(())
    };

    #[cfg(feature = "parallel")]
    if options.parallel {
        #[cfg(feature = "progress")]
        let progress = tracker.as_ref().map(ProgressTracker::as_sync_ref);
        distances
            .par_chunks_mut(width)
            .enumerate()
            .try_for_each_init(Scratch::new, |scratch, row| {
                fill_row(scratch, row)?;
                #[cfg(feature = "progress")]
                if let Some(p) = &progress {
                    p.inc(width as u64);
                }
                Ok::<(), TrajDistError>(())
            })?;
        #[cfg(feature = "progress")]
        if let Some(t) = &mut tracker {
            t.finish();
        }
        return Ok(distances);
    }

    let mut scratch = Scratch::new();
    for row in distances.chunks_mut(width).enumerate() {
        fill_row(&mut scratch, row)?;
        #[cfg(feature = "progress")]
        if let Some(t) = &tracker {
            t.inc(width as u64);
        }
    }
    #[cfg(feature = "progress")]
    if let Some(t) = &mut tracker {
        t.finish();
    }
    Ok(distances)
}
