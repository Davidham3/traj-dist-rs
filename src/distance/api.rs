//! Checked coordinate and precomputed-cost entry points.

use super::{
    base::{PrecomputedDistanceCalculator, TrajectoryCalculator},
    validation,
};
use crate::{
    AsCoord, CoordSequence, DistanceAlgorithm, DistanceType, DpOutput, DpResult, Scratch,
    TrajDistError,
};

macro_rules! scalar_pair {
    ($(#[$doc:meta])* $name:ident, $algorithm:ident, $kernel:path) => {
        $(#[$doc])*
        pub fn $name<T: CoordSequence, U: CoordSequence>(first: &T, second: &U, distance_type: DistanceType) -> Result<f64, TrajDistError> {
            validation::pair(first, second, distance_type, DistanceAlgorithm::$algorithm, DpOutput::DistanceOnly)?;
            validation::finite($kernel(first, second, distance_type, &mut Scratch::new()))
        }
    };
}

scalar_pair!(
    /// Symmetric segment-path distance. Both trajectories require at least two points.
    sspd, Sspd, super::sspd::sspd_with_scratch
);
scalar_pair!(
    /// Symmetric Hausdorff distance between piecewise-linear paths.
    hausdorff, Hausdorff, super::hausdorff::hausdorff_with_scratch
);

/// Continuous Fréchet distance between planar piecewise-linear paths.
///
/// A one-point trajectory is measured by the distance from that point to the
/// farthest vertex of the other trajectory. For longer paths, the implementation
/// bisects a free-space decision predicate and returns the accepting endpoint.
/// The scalar search still squares its trial thresholds; it is not a numerical
/// certificate when that square overflows or underflows.
pub fn frechet<T: CoordSequence, U: CoordSequence>(
    first: &T,
    second: &U,
) -> Result<f64, TrajDistError> {
    validation::pair(
        first,
        second,
        DistanceType::Euclidean,
        DistanceAlgorithm::Frechet,
        DpOutput::DistanceOnly,
    )?;
    validation::finite(super::frechet::frechet_with_scratch(
        first,
        second,
        &mut Scratch::new(),
    ))
}

/// Decide if the continuous planar Fréchet distance is at most `eps`.
/// With valid trajectories, negative thresholds return false and positive infinity returns true.
/// Extreme finite inputs may return [`TrajDistError::UncertainFrechetDecision`]
/// when the available geometric bounds cannot decide them safely.
pub fn is_frechet_distance_at_most<T: CoordSequence, U: CoordSequence>(
    first: &T,
    second: &U,
    eps: f64,
) -> Result<bool, TrajDistError> {
    validation::frechet_threshold(eps)?;
    validation::pair(
        first,
        second,
        DistanceType::Euclidean,
        DistanceAlgorithm::Frechet,
        DpOutput::DistanceOnly,
    )?;
    if eps < 0.0 || eps == f64::INFINITY {
        return Ok(eps == f64::INFINITY);
    }
    super::frechet::decide(first, second, eps)
}

/// Symmetrized One-Way Distance on a shared geohash lattice, in cell-index units.
/// Precision must be in `1..=12`. Batch calls build a lattice from the entire collection,
/// so a batch result need not equal this per-pair result.
pub fn sowd<T: CoordSequence, U: CoordSequence>(
    first: &T,
    second: &U,
    precision: usize,
) -> Result<f64, TrajDistError> {
    super::sowd::check_precision(precision)?;
    validation::pair(
        first,
        second,
        DistanceType::Spherical,
        DistanceAlgorithm::Sowd { precision },
        DpOutput::DistanceOnly,
    )?;
    validation::finite(super::sowd::sowd_pair_value_with_scratch(
        first,
        second,
        precision,
        &mut Scratch::new(),
    )?)
}

/// Edit Distance with Projections. Both trajectories require at least two points.
/// The row-major DP output has shape `(first.len(), second.len())`.
/// If both trajectories are stationary, returns their point distance with no table.
pub fn edwp<T: CoordSequence, U: CoordSequence>(
    first: &T,
    second: &U,
    distance_type: DistanceType,
    output: DpOutput,
) -> Result<DpResult, TrajDistError> {
    validation::pair(
        first,
        second,
        distance_type,
        DistanceAlgorithm::Edwp,
        output,
    )?;
    validation::dp(super::edwp::edwp_with_distance_type(
        first,
        second,
        output.has_matrix(),
        distance_type,
    ))
}

macro_rules! coordinate_and_cost {
    ($(#[$doc:meta])* $name:ident, $from:ident, $algorithm:expr, $kernel:path $(, $eps:ident)?) => {
        $(#[$doc])*
        /// With `WithMatrix`, returns a row-major DP table of shape `(n + 1, m + 1)`.
        pub fn $name<T: CoordSequence, U: CoordSequence>(first: &T, second: &U, $($eps: f64,)? distance_type: DistanceType, output: DpOutput) -> Result<DpResult, TrajDistError> {
            $(validation::epsilon($eps)?;)?
            validation::pair(first, second, distance_type, $algorithm, output)?;
            let calculator = TrajectoryCalculator::new(first, second, distance_type);
            validation::dp($kernel(&calculator, $($eps,)? output.has_matrix()))
        }

        #[doc = concat!("Compute [`", stringify!($name), "`] using borrowed row-major point costs instead of coordinates.")]
        /// The output table, when requested, is DP state of shape `(n + 1, m + 1)`, not the supplied costs.
        pub fn $from(cells: &[f64], shape: (usize, usize), $($eps: f64,)? output: DpOutput) -> Result<DpResult, TrajDistError> {
            $(validation::epsilon($eps)?;)?
            validation::costs(cells, shape)?;
            validation::working_shape(shape.0, shape.1, $algorithm, output)?;
            let calculator = PrecomputedDistanceCalculator::new(cells, shape.0, shape.1);
            validation::dp($kernel(&calculator, $($eps,)? output.has_matrix()))
        }
    };
}

coordinate_and_cost!(
    /// Dynamic Time Warping using Euclidean or great-circle point distances.
    dtw, dtw_from_cost_matrix, DistanceAlgorithm::Dtw, super::dtw::dtw
);
coordinate_and_cost!(
    /// Discrete Fréchet distance using Euclidean or great-circle point distances.
    discrete_frechet, discrete_frechet_from_cost_matrix, DistanceAlgorithm::DiscreteFrechet, super::discrete_frechet::discrete_frechet
);
coordinate_and_cost!(
    /// Normalized Longest Common Subsequence distance (`cost <= eps`). The DP table stores match counts.
    lcss, lcss_from_cost_matrix, DistanceAlgorithm::Lcss { eps }, super::lcss::lcss, eps
);
coordinate_and_cost!(
    /// Raw Edit Distance on Real sequences (equal to the final DP cell).
    /// Both axes must be within `eps` for planar coordinates; spherical uses
    /// Haversine metres. Matrix input matches scalar costs `<= eps`; supply
    /// `max(abs(dx), abs(dy))` cells for planar coordinate equivalence.
    edr, edr_from_cost_matrix, DistanceAlgorithm::Edr { eps }, super::edr::edr, eps
);
coordinate_and_cost!(
    /// traj-dist compatible EDR (strict threshold, zero boundary, normalized result).
    edr_compat_traj_dist, edr_compat_traj_dist_from_cost_matrix,
    DistanceAlgorithm::EdrCompatTrajDist { eps }, super::edr::edr_compat_traj_dist, eps
);

macro_rules! erp_pair {
    ($(#[$doc:meta])* $name:ident, $from:ident, $algorithm:ident, $coordinate:path, $precomputed:path) => {
        $(#[$doc])*
        /// With `WithMatrix`, returns a row-major DP table of shape `(n + 1, m + 1)`.
        pub fn $name<T: CoordSequence, U: CoordSequence, G: AsCoord>(first: &T, second: &U, g: &G, distance_type: DistanceType, output: DpOutput) -> Result<DpResult, TrajDistError> {
            validation::gap_point(g, distance_type)?;
            let algorithm = DistanceAlgorithm::$algorithm { g: [g.x(), g.y()] };
            validation::pair(first, second, distance_type, algorithm, output)?;
            let calculator = TrajectoryCalculator::new(first, second, distance_type);
            validation::dp($coordinate(&calculator, g, output.has_matrix()))
        }

        #[doc = concat!("Compute [`", stringify!($name), "`] using borrowed row-major point costs and per-side gap distances.")]
        /// The output table, when requested, is DP state of shape `(n + 1, m + 1)`, not the supplied costs.
        pub fn $from(cells: &[f64], shape: (usize, usize), first_gap_distances: &[f64], second_gap_distances: &[f64], output: DpOutput) -> Result<DpResult, TrajDistError> {
            validation::costs(cells, shape)?;
            validation::gaps(first_gap_distances, shape.0)?;
            validation::gaps(second_gap_distances, shape.1)?;
            validation::working_shape(shape.0, shape.1, DistanceAlgorithm::$algorithm { g: [0.0, 0.0] }, output)?;
            let calculator = PrecomputedDistanceCalculator::new(cells, shape.0, shape.1);
            validation::dp($precomputed(&calculator, first_gap_distances, second_gap_distances, output.has_matrix()))
        }
    };
}

erp_pair!(
    /// Edit distance with Real Penalty, with cumulative-prefix gap initialization.
    erp, erp_from_cost_matrix, Erp, super::erp::erp_standard, super::erp::erp_standard_with_distances
);
erp_pair!(
    /// traj-dist compatible ERP, with total-sum boundary initialization.
    erp_compat_traj_dist, erp_compat_traj_dist_from_cost_matrix, ErpCompatTrajDist,
    super::erp::erp_compat_traj_dist, super::erp::erp_compat_traj_dist_with_distances
);
