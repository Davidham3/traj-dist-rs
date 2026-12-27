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
pub(crate) trait DistanceCalculator {
    /// Calculate the distance between corresponding elements in two sequences
    fn dis_between(&self, seq_a_idx: usize, seq_b_idx: usize) -> f64;

    /// Standard EDR interprets precomputed inputs as scalar match costs.
    #[inline]
    fn edr_match(&self, i: usize, j: usize, eps: f64) -> bool {
        self.dis_between(i, j) <= eps
    }

    /// Get the length of the first sequence
    fn len_seq1(&self) -> usize;

    /// Get the length of the second sequence
    fn len_seq2(&self) -> usize;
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
pub(crate) struct TrajectoryCalculator<'a, T, U>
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
        }
    }

    pub(crate) fn first_gap(&self, g: &impl AsCoord, i: usize) -> f64 {
        self.metric.distance(g, &self.traj1.get(i))
    }

    pub(crate) fn second_gap(&self, g: &impl AsCoord, j: usize) -> f64 {
        self.metric.distance(g, &self.traj2.get(j))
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

    #[inline]
    fn edr_match(&self, i: usize, j: usize, eps: f64) -> bool {
        match self.metric {
            DistanceType::Euclidean => {
                let a = self.traj1.get(i);
                let b = self.traj2.get(j);
                (a.x() - b.x()).abs() <= eps && (a.y() - b.y()).abs() <= eps
            }
            DistanceType::Spherical => self.dis_between(i, j) <= eps,
        }
    }

    fn len_seq1(&self) -> usize {
        self.traj1.len()
    }

    fn len_seq2(&self) -> usize {
        self.traj2.len()
    }
}

/// Distance calculator based on precomputed distances
///
/// This calculator uses a flat array representation for zero-copy NumPy integration.
/// The distance matrix is stored as a contiguous 1D array with row-major ordering.
pub(crate) struct PrecomputedDistanceCalculator<'a> {
    distance_matrix: &'a [f64],
    seq1_len: usize,
    seq2_len: usize,
}

impl<'a> PrecomputedDistanceCalculator<'a> {
    pub fn new(distance_matrix: &'a [f64], seq1_len: usize, seq2_len: usize) -> Self {
        Self {
            distance_matrix,
            seq1_len,
            seq2_len,
        }
    }
}

impl<'a> DistanceCalculator for PrecomputedDistanceCalculator<'a> {
    fn dis_between(&self, idx1: usize, idx2: usize) -> f64 {
        // Row-major ordering: index = idx1 * seq2_len + idx2
        self.distance_matrix[idx1 * self.seq2_len + idx2]
    }

    fn len_seq1(&self) -> usize {
        self.seq1_len
    }

    fn len_seq2(&self) -> usize {
        self.seq2_len
    }
}
