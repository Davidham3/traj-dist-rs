//! SOWD cell-lattice preparation shared by batch distance functions.

use super::metric::{DistanceAlgorithm, Metric};
use crate::traits::CoordSequence;

/// A single SOWD cell path (integer lattice indices), as produced by
/// [`crate::distance::sowd::trajectories_to_grid`].
pub(super) type CellPath = Vec<[i64; 2]>;
/// Pre-gridded cell paths split per collection, for cdist.
pub(super) type SowdCellSplit<'a> = (&'a [CellPath], &'a [CellPath]);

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
pub(super) fn sowd_batch_cells<T: CoordSequence>(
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
