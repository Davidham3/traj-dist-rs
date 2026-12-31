//! Batch computation configuration and shared boundary helpers.

mod cdist;
mod cells;
mod metric;
mod pdist;
mod progress;
mod rowwise;

pub use cdist::cdist;
pub use metric::{DistanceAlgorithm, Metric, SowdLatticeScope};
pub use pdist::pdist;
pub use rowwise::{RowwiseOptions, rowwise};

#[cfg(feature = "python-binding")]
pub(crate) use cdist::{cdist_output_len, cdist_validated};
#[cfg(feature = "python-binding")]
pub(crate) use pdist::{PdistLengths, pdist_output_len, pdist_validated};
#[cfg(feature = "python-binding")]
pub(crate) use rowwise::rowwise_validated;

use super::validation;
use crate::{CoordSequence, TrajDistError, TrajectoryLocation};

/// Batch execution options. By default execution is serial and silent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BatchOptions {
    /// Use Rayon's global thread pool if the `parallel` feature is enabled.
    pub parallel: bool,
    /// Show progress on stderr if the `progress` feature is enabled.
    pub show_progress: bool,
}

fn allocate_output(total: usize) -> Result<Vec<f64>, TrajDistError> {
    let mut result = Vec::new();
    result.try_reserve_exact(total).map_err(|err| {
        TrajDistError::InvalidMatrix(format!("cannot allocate batch result: {err}"))
    })?;
    result.resize(total, 0.0);
    Ok(result)
}

pub(crate) fn validate_entry<T: CoordSequence>(
    trajectory: &T,
    metric: &Metric,
    location: TrajectoryLocation,
) -> Result<usize, TrajDistError> {
    let len = trajectory.len();
    validation::trajectory_size(len, metric.distance_type(), metric.algorithm())?;
    validation::trajectory(
        trajectory,
        location,
        metric.distance_type(),
        metric.algorithm(),
    )?;
    Ok(len)
}
