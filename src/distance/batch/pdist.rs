//! Condensed pairwise distances.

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

/// Compute distances for all trajectory pairs `i < j`, in condensed row order.
/// Requires at least two trajectories. Use [`crate::cdist`] when both directions
/// are needed (in particular for asymmetric measures).
pub fn pdist<T: CoordSequence + Sync>(
    trajectories: &[T],
    metric: &Metric,
    options: BatchOptions,
) -> Result<Vec<f64>, TrajDistError> {
    let n = trajectories.len();
    if n < 2 {
        return Err(TrajDistError::InvalidParams(
            "pdist requires at least two trajectories".into(),
        ));
    }
    let total = pdist_output_len(n)?;
    let mut lengths = PdistLengths::default();
    for (index, trajectory) in trajectories.iter().enumerate() {
        lengths.observe(
            index,
            validate_entry(trajectory, metric, TrajectoryLocation::Collection { index })?,
        );
    }
    pdist_validated(trajectories, metric, options, total, lengths)
}

/// Requires at least two trajectories, checked by the caller.
pub(crate) fn pdist_output_len(n: usize) -> Result<usize, TrajDistError> {
    validation::output_len(if n % 2 == 0 {
        (n / 2).checked_mul(n - 1)
    } else {
        n.checked_mul((n - 1) / 2)
    })
}

#[derive(Default)]
pub(crate) struct PdistLengths {
    largest: usize,
    next_largest: usize,
    max_second: usize,
}

impl PdistLengths {
    pub(crate) fn observe(&mut self, index: usize, len: usize) {
        if index > 0 {
            self.max_second = self.max_second.max(len);
        }
        if len >= self.largest {
            self.next_largest = self.largest;
            self.largest = len;
        } else {
            self.next_largest = self.next_largest.max(len);
        }
    }
}

/// Internal execution: callers must check cardinality/output size and validate
/// each trajectory in order, feeding its validated length into `lengths`.
pub(crate) fn pdist_validated<T: CoordSequence + Sync>(
    trajectories: &[T],
    metric: &Metric,
    options: BatchOptions,
    total: usize,
    lengths: PdistLengths,
) -> Result<Vec<f64>, TrajDistError> {
    let n = trajectories.len();
    // The quadratic workspaces are symmetric in storage shape, so their worst
    // case is the two largest distinct entries. Rolling kernels only allocate
    // rows for the right side, which can never be collection index 0.
    let (max_left_len, max_right_len) = match metric.algorithm() {
        crate::DistanceAlgorithm::Sspd
        | crate::DistanceAlgorithm::Hausdorff
        | crate::DistanceAlgorithm::Frechet => (lengths.next_largest, lengths.largest),
        _ => (1, lengths.max_second),
    };
    validation::working_shape(
        max_left_len,
        max_right_len,
        metric.algorithm(),
        DpOutput::DistanceOnly,
    )?;
    let mut distances = allocate_output(total)?;
    let cells = sowd_batch_cells(trajectories, &[], metric)?;
    warn_if_parallel_ignored(options.parallel);

    #[cfg(feature = "progress")]
    let mut tracker = options
        .show_progress
        .then(|| ProgressTracker::new(total as u64, &format!("pdist [{metric}]")));

    let pair = |scratch: &mut Scratch, i: usize, j: usize| match &cells {
        Some(paths) => validation::finite(sowd_grid_cells(&paths[i], &paths[j])),
        None => metric.distance_validated(scratch, &trajectories[i], &trajectories[j]),
    };

    #[cfg(feature = "parallel")]
    if options.parallel {
        let chunk = total
            .div_ceil(rayon::current_num_threads().saturating_mul(4))
            .min(128);
        #[cfg(feature = "progress")]
        let progress = tracker.as_ref().map(ProgressTracker::as_sync_ref);
        distances
            .par_chunks_mut(chunk)
            .enumerate()
            .try_for_each_init(Scratch::new, |scratch, (block, out)| {
                let (mut i, mut j) = find_pair(n, block * chunk);
                for slot in out.iter_mut() {
                    *slot = pair(scratch, i, j)?;
                    j += 1;
                    if j == n {
                        i += 1;
                        j = i + 1;
                    }
                }
                #[cfg(feature = "progress")]
                if let Some(p) = &progress {
                    p.inc(out.len() as u64);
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
    let mut out = distances.iter_mut();
    for i in 0..n {
        for j in i + 1..n {
            *out.next().expect("output matches condensed shape") = pair(&mut scratch, i, j)?;
            #[cfg(feature = "progress")]
            if let Some(t) = &tracker {
                t.inc(1);
            }
        }
    }
    #[cfg(feature = "progress")]
    if let Some(t) = &mut tracker {
        t.finish();
    }
    Ok(distances)
}

/// Map a chunk start to its pair once, with no result-sized index/Result buffer.
#[cfg(feature = "parallel")]
fn find_pair(n: usize, index: usize) -> (usize, usize) {
    // 2 * total fit when the f64 output byte size was checked.
    let row_start = |i| i * (2 * n - i - 1) / 2;
    let (mut lo, mut hi) = (0, n - 1);
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if row_start(mid) <= index {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo, lo + 1 + index - row_start(lo))
}
