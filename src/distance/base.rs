//! # Base Distance Calculation Module
//!
//! This module provides the foundation for dynamic programming-based distance calculations.
//!
//! ## Core Components
//!
//! - `DistanceCalculator` trait: Interface for DP-based distance algorithms
//! - `TrajectoryCalculator`: Calculator based on trajectory coordinate sequences
//! - `PrecomputedDistanceCalculator`: Calculator based on precomputed distance matrices
//!
//! ## Architecture
//!
//! The `DistanceCalculator` trait is designed for algorithms that need point-to-point
//! distances (e.g., DTW, LCSS, EDR, ERP, Discret Frechet). For algorithms that need
//! point-to-segment distances (e.g., Hausdorff and SSPD), use `CoordSequence` directly.
//!
//! ## Usage
//!
//! For single trajectory pair computations:
//! ```rust
//! use traj_dist_rs::distance::base::TrajectoryCalculator;
//! use traj_dist_rs::distance::distance_type::DistanceType;
//! use traj_dist_rs::distance::dtw::dtw;
//!
//! let traj1 = vec![[0.0, 0.0], [1.0, 1.0]];
//! let traj2 = vec![[0.0, 1.0], [1.0, 0.0]];
//!
//! let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
//! let result = dtw(&calculator, false);
//! ```
//!
//! ## Performance Optimization
//!
//! When using spherical (Haversine) distance, `TrajectoryCalculator` automatically
//! precomputes intermediate values (lat/lon in radians and cos(lat)) for each point,
//! eliminating redundant trigonometric calculations. This can improve spherical
//! distance performance by 50-70%.

use crate::{
    distance::{
        distance_type::DistanceType,
        euclidean::euclidean_distance,
        spherical::{SphericalTrajectoryCache, great_circle_distance_cached},
    },
    traits::{AsCoord, CoordSequence},
};

/// Trait that all distance calculators must implement
///
/// This trait is suitable for algorithms that only need point-to-point distances (e.g., DTW, LCSS, EDR, ERP, Discret Frechet).
/// For algorithms that need to calculate point-to-segment distances (e.g., Hausdorff and SSPD), use CoordSequence directly.
pub trait DistanceCalculator {
    /// Calculate the distance between corresponding elements in two sequences
    fn dis_between(&self, seq_a_idx: usize, seq_b_idx: usize) -> f64;

    /// Calculate the distance between a point in a sequence and an external "anchor" point
    /// seq_id: 0 indicates the first sequence, 1 indicates the second
    fn compute_dis_for_extra_point<C: AsCoord>(
        &self,
        seq_id: usize,
        point_idx: usize,
        anchor: Option<&C>,
    ) -> f64;

    /// Get the length of the first sequence
    fn len_seq1(&self) -> usize;

    /// Get the length of the second sequence
    fn len_seq2(&self) -> usize;

    /// Short-circuit value for degenerate non-finite inputs. When `Some(v)`,
    /// distance computations must return `v` as the distance instead of
    /// running the algorithm: `NaN` when any input coordinate is NaN
    /// (unknown input, unknown result), `f64::INFINITY` when any coordinate
    /// is infinite (unmeasurable geometry). The uniform policy keeps callers
    /// from mistaking algorithm-specific artifacts (0, MAX, saturation
    /// values) for meaningful results. Precomputed-matrix calculators report
    /// `None`: raw coordinates are not visible there.
    fn nonfinite_short_circuit(&self) -> Option<f64> {
        None
    }
}

/// Uniform degenerate-input prologue for DP algorithms that consume a
/// [`DistanceCalculator`].
///
/// Returns the short-circuit [`DpResult`](crate::distance::DpResult) when the
/// calculator reports non-finite input (`NaN` → `NaN`, infinite → `Infinity`)
/// or when either sequence is empty, and `None` when the DP should run. Every
/// calculator-based DP entry point (DTW, LCSS, EDR, ERP, discrete Fréchet)
/// goes through this guard, so the contract lives in one place instead of
/// being copied into each algorithm.
///
/// `empty_value` is the algorithm's "not computable / no similarity" value:
/// `f64::MAX` for the unnormalized measures and `1.0` for the `[0, 1]`-scaled
/// LCSS and EDR.
pub(crate) fn dp_degenerate_guard<D: DistanceCalculator>(
    calculator: &D,
    empty_value: f64,
) -> Option<crate::distance::DpResult> {
    if let Some(v) = calculator.nonfinite_short_circuit() {
        return Some(crate::distance::DpResult::new(v));
    }
    if calculator.len_seq1() == 0 || calculator.len_seq2() == 0 {
        return Some(crate::distance::DpResult::new(empty_value));
    }
    None
}

enum CacheSlot<'a> {
    Owned(SphericalTrajectoryCache),
    Borrowed(&'a SphericalTrajectoryCache),
}

impl CacheSlot<'_> {
    fn get(&self) -> &SphericalTrajectoryCache {
        match self {
            Self::Owned(cache) => cache,
            Self::Borrowed(cache) => cache,
        }
    }
}

/// Distance calculator based on trajectories
pub struct TrajectoryCalculator<'a, T, U>
where
    T: CoordSequence + 'a,
    U: CoordSequence + 'a,
{
    traj1: &'a T,
    traj2: &'a U,
    metric: DistanceType,
    /// Cache for spherical distance calculations (only populated when metric == Spherical)
    cache1: Option<CacheSlot<'a>>,
    cache2: Option<CacheSlot<'a>>,
    /// Pre-scanned non-finite verdict (see
    /// [`DistanceCalculator::nonfinite_short_circuit`])
    nonfinite: NonFiniteVerdict,
}

impl<'a, T, U> TrajectoryCalculator<'a, T, U>
where
    T: CoordSequence + 'a,
    U: CoordSequence + 'a,
{
    /// Create a new trajectory calculator
    ///
    /// For spherical distance, this automatically precomputes intermediate values
    /// (lat/lon in radians and cos(lat)) to optimize subsequent distance calculations.
    pub fn new(traj1: &'a T, traj2: &'a U, metric: DistanceType) -> Self
    where
        T::Coord: AsCoord,
        U::Coord: AsCoord,
    {
        let (cache1, cache2) = match metric {
            DistanceType::Spherical => (
                Some(CacheSlot::Owned(SphericalTrajectoryCache::from_trajectory(
                    traj1,
                ))),
                Some(CacheSlot::Owned(SphericalTrajectoryCache::from_trajectory(
                    traj2,
                ))),
            ),
            DistanceType::Euclidean => (None, None),
        };

        Self {
            traj1,
            traj2,
            metric,
            cache1,
            cache2,
            nonfinite: nonfinite_value(traj1).merge(nonfinite_value(traj2)),
        }
    }

    pub(crate) fn with_caches(
        traj1: &'a T,
        traj2: &'a U,
        metric: DistanceType,
        cache1: Option<&'a SphericalTrajectoryCache>,
        cache2: Option<&'a SphericalTrajectoryCache>,
    ) -> Self
    where
        T::Coord: AsCoord,
        U::Coord: AsCoord,
    {
        let (cache1, cache2) = match (cache1, cache2) {
            (Some(c1), Some(c2)) => (Some(CacheSlot::Borrowed(c1)), Some(CacheSlot::Borrowed(c2))),
            _ => (None, None),
        };
        Self {
            traj1,
            traj2,
            metric,
            cache1,
            cache2,
            nonfinite: nonfinite_value(traj1).merge(nonfinite_value(traj2)),
        }
    }
}

/// Uniform degenerate-input policy for trajectory coordinates: NaN wins
/// over infinity; returns `None` when everything is finite.
pub(crate) fn nonfinite_value<T: CoordSequence>(traj: &T) -> NonFiniteVerdict
where
    T::Coord: AsCoord,
{
    let mut verdict = NonFiniteVerdict::Finite;
    for i in 0..traj.len() {
        let c = traj.get(i);
        let (x, y) = (c.x(), c.y());
        if x.is_nan() || y.is_nan() {
            return NonFiniteVerdict::NotANumber;
        }
        if x.is_infinite() || y.is_infinite() {
            verdict = NonFiniteVerdict::Infinite;
        }
    }
    verdict
}

/// Outcome of scanning trajectory coordinates for non-finite values.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum NonFiniteVerdict {
    /// All coordinates finite
    Finite,
    /// At least one infinite (but no NaN) coordinate
    Infinite,
    /// At least one NaN coordinate (NaN dominates: comparisons are useless)
    NotANumber,
}

impl NonFiniteVerdict {
    /// Combine two scan outcomes, NaN dominating over infinity.
    pub fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::NotANumber, _) | (_, Self::NotANumber) => Self::NotANumber,
            (Self::Infinite, _) | (_, Self::Infinite) => Self::Infinite,
            (Self::Finite, Self::Finite) => Self::Finite,
        }
    }

    /// The uniform short-circuit distance value.
    pub fn short_circuit(self) -> Option<f64> {
        match self {
            Self::Finite => None,
            Self::Infinite => Some(f64::INFINITY),
            Self::NotANumber => Some(f64::NAN),
        }
    }
}

impl<'a, T, U> DistanceCalculator for TrajectoryCalculator<'a, T, U>
where
    T: CoordSequence + 'a,
    U: CoordSequence + 'a,
    T::Coord: AsCoord,
    U::Coord: AsCoord,
{
    fn dis_between(&self, idx1: usize, idx2: usize) -> f64 {
        match self.metric {
            DistanceType::Euclidean => {
                let p1 = self.traj1.get(idx1);
                let p2 = self.traj2.get(idx2);
                euclidean_distance(&p1, &p2)
            }
            DistanceType::Spherical => {
                // Use cached values for optimal performance
                let cache1 = self
                    .cache1
                    .as_ref()
                    .expect("Spherical cache not initialized")
                    .get();
                let cache2 = self
                    .cache2
                    .as_ref()
                    .expect("Spherical cache not initialized")
                    .get();
                great_circle_distance_cached(cache1, idx1, cache2, idx2)
            }
        }
    }

    fn compute_dis_for_extra_point<C: AsCoord>(
        &self,
        seq_id: usize,
        idx: usize,
        anchor: Option<&C>,
    ) -> f64 {
        let anchor = anchor.expect("anchor must not be None");
        match seq_id {
            0 => {
                let p = self.traj1.get(idx);
                self.metric.distance(anchor, &p)
            }
            1 => {
                let p = self.traj2.get(idx);
                self.metric.distance(anchor, &p)
            }
            _ => panic!("Invalid seq_id"),
        }
    }

    fn len_seq1(&self) -> usize {
        self.traj1.len()
    }

    fn len_seq2(&self) -> usize {
        self.traj2.len()
    }

    fn nonfinite_short_circuit(&self) -> Option<f64> {
        self.nonfinite.short_circuit()
    }
}

/// Distance calculator based on precomputed distances
///
/// This calculator uses a flat array representation for zero-copy NumPy integration.
/// The distance matrix is stored as a contiguous 1D array with row-major ordering.
pub struct PrecomputedDistanceCalculator<'a> {
    distance_matrix: &'a [f64],
    seq1_len: usize,
    seq2_len: usize,
    seq1_extra_dists: Option<&'a [f64]>,
    seq2_extra_dists: Option<&'a [f64]>,
}

impl<'a> PrecomputedDistanceCalculator<'a> {
    pub fn new(distance_matrix: &'a [f64], seq1_len: usize, seq2_len: usize) -> Self {
        Self {
            distance_matrix,
            seq1_len,
            seq2_len,
            seq1_extra_dists: None,
            seq2_extra_dists: None,
        }
    }

    pub fn with_extra_distances(
        distance_matrix: &'a [f64],
        seq1_len: usize,
        seq2_len: usize,
        seq1_dists: Option<&'a [f64]>,
        seq2_dists: Option<&'a [f64]>,
    ) -> Self {
        Self {
            distance_matrix,
            seq1_len,
            seq2_len,
            seq1_extra_dists: seq1_dists,
            seq2_extra_dists: seq2_dists,
        }
    }
}

impl<'a> DistanceCalculator for PrecomputedDistanceCalculator<'a> {
    fn dis_between(&self, idx1: usize, idx2: usize) -> f64 {
        // Row-major ordering: index = idx1 * seq2_len + idx2
        self.distance_matrix[idx1 * self.seq2_len + idx2]
    }

    fn compute_dis_for_extra_point<C: AsCoord>(
        &self,
        seq_id: usize,
        point_idx: usize,
        _anchor: Option<&C>,
    ) -> f64 {
        match (seq_id, &self.seq1_extra_dists, &self.seq2_extra_dists) {
            (0, Some(dists), _) => dists[point_idx],
            (1, _, Some(dists)) => dists[point_idx],
            _ => panic!("Extra distance not available for seq_id={}", seq_id),
        }
    }

    fn len_seq1(&self) -> usize {
        self.seq1_len
    }

    fn len_seq2(&self) -> usize {
        self.seq2_len
    }
}
