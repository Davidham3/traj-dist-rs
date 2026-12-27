//! SOWD cell-lattice preparation shared by batch distance functions.

use crate::distance::sowd::CellPath;
use crate::{CoordSequence, DistanceAlgorithm, Metric, TrajDistError};

/// Rasterize validated trajectories once on a single lattice spanning both
/// collections. Per-pair results can differ from the shared-lattice batch.
pub(super) fn sowd_batch_cells<T: CoordSequence>(
    first: &[T],
    second: &[T],
    metric: &Metric,
) -> Result<Option<Vec<CellPath>>, TrajDistError> {
    match metric.algorithm() {
        DistanceAlgorithm::Sowd { precision } => {
            crate::distance::sowd::trajectories_to_grid(first.iter().chain(second), precision)
                .map(Some)
        }
        _ => Ok(None),
    }
}
