//! SOWD cell-lattice preparation shared by batch distance functions.

use crate::distance::sowd::{
    CellPath, SowdGridError, trajectories_to_grid, trajectories_to_grid_two_sides,
};
use crate::{CoordSequence, DistanceAlgorithm, Metric, SowdLatticeScope, TrajDistError};

fn shared_sowd_precision(metric: &Metric) -> Option<usize> {
    match (metric.algorithm(), metric.sowd_lattice_scope()) {
        (
            DistanceAlgorithm::Sowd { precision },
            Some(SowdLatticeScope::Auto | SowdLatticeScope::Shared),
        ) => Some(precision),
        _ => None,
    }
}

/// Rasterize validated trajectories once on a single lattice spanning both
/// collections when the metric requests a shared lattice.
pub(super) fn sowd_batch_cells<T: CoordSequence>(
    first: &[T],
    second: &[T],
    metric: &Metric,
) -> Result<Option<Vec<CellPath>>, TrajDistError> {
    let Some(precision) = shared_sowd_precision(metric) else {
        return Ok(None);
    };
    trajectories_to_grid(first.iter().chain(second), precision).map(Some)
}

pub(crate) struct SowdRowwisePaths {
    pub(crate) first: Vec<CellPath>,
    pub(crate) second: Vec<CellPath>,
}

/// Prepare both validated sides on one lattice, keeping row locations on errors.
pub(crate) fn sowd_rowwise_cells<A: CoordSequence, B: CoordSequence>(
    first: &[A],
    second: &[B],
    metric: &Metric,
) -> Result<Option<SowdRowwisePaths>, SowdGridError> {
    let Some(precision) = shared_sowd_precision(metric) else {
        return Ok(None);
    };
    let (first, second) = trajectories_to_grid_two_sides(first, second, precision)?;
    Ok(Some(SowdRowwisePaths { first, second }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distance::sowd::sowd_grid_cells;
    use crate::{DistanceType, SowdLatticeScope, sowd};

    #[test]
    fn rowwise_cells_skip_non_sowd_and_per_pair() {
        let first = [[[0.0, 1.0]], [[-1.0, 1.0]]];
        let second = [vec![[1.0, 1.0]], vec![[-1.0, 1.0]]];
        let dtw = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean).unwrap();
        let per_pair = Metric::sowd(1, SowdLatticeScope::PerPair).unwrap();
        assert!(sowd_rowwise_cells(&first, &second, &dtw).unwrap().is_none());
        assert!(
            sowd_rowwise_cells(&first, &second, &per_pair)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn rowwise_cells_use_one_lattice_for_auto_and_shared() {
        let first = [[[0.0, 1.0]], [[-1.0, 1.0]]];
        let second = [vec![[1.0, 1.0]], vec![[-1.0, 1.0]]];
        for scope in [SowdLatticeScope::Auto, SowdLatticeScope::Shared] {
            let metric = Metric::sowd(1, scope).unwrap();
            let paths = sowd_rowwise_cells(&first, &second, &metric)
                .unwrap()
                .unwrap();
            assert_eq!(paths.first.len(), first.len());
            assert_eq!(paths.second.len(), second.len());
            assert_eq!(
                sowd_grid_cells(&paths.first[0], &paths.second[0]).to_bits(),
                1.0_f64.to_bits()
            );
            assert_eq!(
                sowd_grid_cells(&paths.first[1], &paths.second[1]).to_bits(),
                0.0_f64.to_bits()
            );
            assert_eq!(
                sowd(&first[0], &second[0], 1).unwrap().to_bits(),
                0.0_f64.to_bits()
            );
        }
    }
}
