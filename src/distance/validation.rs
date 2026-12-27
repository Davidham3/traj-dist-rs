//! Validation shared by the checked coordinate, matrix, and batch boundaries.

use crate::{
    AsCoord, CoordSequence, DistanceAlgorithm, DistanceType, DpOutput, DpResult, TrajDistError,
    TrajectoryIssue, TrajectoryLocation,
};

pub(crate) fn epsilon(eps: f64) -> Result<(), TrajDistError> {
    if eps.is_finite() && eps >= 0.0 {
        Ok(())
    } else {
        Err(TrajDistError::InvalidParams(format!(
            "eps must be finite and nonnegative, got {eps}"
        )))
    }
}

pub(crate) fn frechet_threshold(eps: f64) -> Result<(), TrajDistError> {
    if eps.is_nan() {
        Err(TrajDistError::InvalidParams("eps must not be NaN".into()))
    } else {
        Ok(())
    }
}

pub(crate) fn gap_point(g: &impl AsCoord, model: DistanceType) -> Result<(), TrajDistError> {
    let (x, y) = (g.x(), g.y());
    if !x.is_finite() || !y.is_finite() {
        return Err(TrajDistError::InvalidParams(format!(
            "gap point g must be finite, got [{x}, {y}]"
        )));
    }
    if model == DistanceType::Spherical && !(-90.0..=90.0).contains(&y) {
        return Err(TrajDistError::InvalidParams(format!(
            "invalid gap point [{x}, {y}] for {model}"
        )));
    }
    Ok(())
}

pub(crate) fn trajectory<T: CoordSequence>(
    traj: &T,
    location: TrajectoryLocation,
    model: DistanceType,
    algorithm: DistanceAlgorithm,
) -> Result<(), TrajDistError> {
    let error = |issue| TrajDistError::InvalidTrajectory { location, issue };
    let actual = traj.len();
    if actual == 0 {
        return Err(error(TrajectoryIssue::Empty));
    }
    if actual < 2 && matches!(algorithm, DistanceAlgorithm::Sspd | DistanceAlgorithm::Edwp) {
        return Err(error(TrajectoryIssue::TooFewPoints {
            required: 2,
            actual,
        }));
    }
    for index in 0..actual {
        let point = traj.get(index);
        let (x, y) = (point.x(), point.y());
        for value in [x, y] {
            if !value.is_finite() {
                return Err(error(TrajectoryIssue::NonFiniteCoordinate { index, value }));
            }
        }
        if model == DistanceType::Spherical && !(-90.0..=90.0).contains(&y) {
            return Err(error(TrajectoryIssue::LatitudeOutOfRange {
                index,
                value: y,
            }));
        }
        if matches!(algorithm, DistanceAlgorithm::Sowd { .. }) && !(-180.0..=180.0).contains(&x) {
            return Err(error(TrajectoryIssue::LongitudeOutOfRange {
                index,
                value: x,
            }));
        }
    }
    Ok(())
}

pub(crate) fn pair<T: CoordSequence, U: CoordSequence>(
    first: &T,
    second: &U,
    model: DistanceType,
    algorithm: DistanceAlgorithm,
    output: DpOutput,
) -> Result<(), TrajDistError> {
    let (n, m) = (first.len(), second.len());
    trajectory_size(n, model, algorithm)?;
    trajectory_size(m, model, algorithm)?;
    working_shape(n, m, algorithm, output)?;
    trajectory(first, TrajectoryLocation::FirstInput, model, algorithm)?;
    trajectory(second, TrajectoryLocation::SecondInput, model, algorithm)
}

pub(crate) fn trajectory_size(
    n: usize,
    model: DistanceType,
    algorithm: DistanceAlgorithm,
) -> Result<(), TrajDistError> {
    let width = match algorithm {
        DistanceAlgorithm::Frechet => size_of::<[f64; 2]>(),
        DistanceAlgorithm::Sowd { .. } | DistanceAlgorithm::Edwp => size_of::<[f64; 2]>(),
        DistanceAlgorithm::Erp { .. } | DistanceAlgorithm::ErpCompatTrajDist { .. } => {
            size_of::<f64>()
        }
        _ if model == DistanceType::Spherical => size_of::<f64>(),
        // A sequence length must still fit the range of isize, even with no per-vertex buffer.
        _ => 1,
    };
    storage(Some(n), width).map(|_| ())
}

/// Preflight capacity arithmetic (not a physical RAM guarantee).
fn storage(count: Option<usize>, element_size: usize) -> Result<usize, TrajDistError> {
    count
        .filter(|n| *n <= isize::MAX as usize / element_size)
        .ok_or_else(|| {
            TrajDistError::InvalidMatrix("buffer size overflows addressable storage".into())
        })
}

pub(crate) fn output_len(count: Option<usize>) -> Result<usize, TrajDistError> {
    storage(count, size_of::<f64>())
}

pub(crate) fn working_shape(
    n: usize,
    m: usize,
    algorithm: DistanceAlgorithm,
    output: DpOutput,
) -> Result<(), TrajDistError> {
    if n == 0 || m == 0 {
        return Ok(()); // The input boundary reports the empty caller side.
    }
    use DistanceAlgorithm::*;
    match algorithm {
        Sspd | Hausdorff => {
            output_len(n.checked_mul(m))?;
        }
        Frechet if n > 1 && m > 1 => {
            let width = size_of::<Option<(f64, f64)>>();
            storage((n - 1).checked_mul(m), width)?;
            storage(n.checked_mul(m - 1), width)?;
        }
        Frechet | Sowd { .. } => {}
        Edwp if output == DpOutput::WithMatrix => {
            output_len(n.checked_mul(m))?;
            storage(Some(n), size_of::<Vec<f64>>())?;
        }
        Edwp => {
            storage(m.checked_mul(2), size_of::<(f64, f64)>())?;
        }
        _ => {
            let width = m.checked_add(1);
            let rows = if output == DpOutput::WithMatrix {
                n.checked_add(1)
            } else {
                Some(2)
            };
            let count = width
                .zip(rows)
                .and_then(|(width, rows)| width.checked_mul(rows));
            storage(count, size_of::<f64>().max(size_of::<usize>()))?;
        }
    }
    Ok(())
}

pub(crate) fn costs(cells: &[f64], (n, m): (usize, usize)) -> Result<(), TrajDistError> {
    if n == 0 || m == 0 || n.checked_mul(m) != Some(cells.len()) {
        return Err(TrajDistError::InvalidMatrix(format!(
            "shape ({n}, {m}) does not match {} cells or has a zero dimension",
            cells.len()
        )));
    }
    entries(cells)
}

pub(crate) fn gaps(cells: &[f64], len: usize) -> Result<(), TrajDistError> {
    if cells.len() != len {
        return Err(TrajDistError::InvalidMatrix(format!(
            "expected {len} gap distances, got {}",
            cells.len()
        )));
    }
    entries(cells)
}

fn entries(cells: &[f64]) -> Result<(), TrajDistError> {
    for (index, &value) in cells.iter().enumerate() {
        if !value.is_finite() || value < 0.0 {
            return Err(TrajDistError::InvalidMatrixCell { index, value });
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn finite(value: f64) -> Result<f64, TrajDistError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(TrajDistError::NonFiniteResult(value))
    }
}

pub(crate) fn dp(result: DpResult) -> Result<DpResult, TrajDistError> {
    finite(result.distance)?;
    Ok(result)
}
