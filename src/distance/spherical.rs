//! # Spherical Distance Module
//!
//! This module provides spherical (great-circle) distance calculations for geographic coordinates.
//!
//! ## Functions
//!
//! - `great_circle_distance`: Distance between two geographic points using Haversine formula
//! - `point_to_path`: Minimum distance from a point to a great circle path
//! - `point_to_path_simple`: Simplified version that computes distances internally
//!
//! ## Formula
//!
//! Uses the Haversine formula to calculate distance on a sphere:
//! ```text
//! a = sin²(Δlat/2) + cos(lat₁) × cos(lat₂) × sin²(Δlon/2)
//! c = 2 × atan2(√a, √(1-a))
//! d = R × c
//! ```
//!
//! Where R is Earth's radius (6,378,137 meters).
//!
//! ## Usage
//!
//! ```rust
//! use traj_dist_rs::distance::spherical::great_circle_distance;
//!
//! // New York to London
//! let nyc = [-74.006, 40.7128];
//! let london = [-0.1278, 51.5074];
//! let dist = great_circle_distance(&nyc, &london);
//! // Approximately 5570 km
//! ```
//!
//! ## Coordinate Format
//!
//! Coordinates should be in `[longitude, latitude]` format in degrees.
//! - Longitude: -180 to 180 (positive east, negative west)
//! - Latitude: -90 to 90 (positive north, negative south)
//!
//! ## Performance Optimization
//!
//! For algorithms that compute many distances between points in two trajectories,
//! use `SphericalTrajectoryCache` to precompute intermediate values (lat/lon in radians
//! and cos(lat)). This can reduce trigonometric computations by 50-70%.

use crate::traits::{AsCoord, CoordSequence};

const RAD: f64 = std::f64::consts::PI / 180.0;
const R: f64 = 6378137.0; // Earth radius in meters

/// Clamp a value to `[lo, hi]` before handing it to a transcendental function
/// whose domain is tighter than floating point can represent.
///
/// The Haversine argument, and the arguments of the `asin` / `acos` in the
/// cross-track and along-track formulas, are mathematically bounded, but in
/// double arithmetic they land a fraction of an ulp outside that bound for
/// ordinary coordinates (near-antipodal pairs at `|lat| >= 80` give
/// `a = 1.0000000000000002`). `sqrt` / `asin` / `acos` then return `NaN` for
/// input that is finite and valid.
///
/// Unlike [`f64::min`] / [`f64::max`], and unlike a hand-written
/// `if x < lo { lo } else if x > hi { hi } else { x }` written with `min` /
/// `max`, a `NaN` argument stays `NaN`: the crate-wide policy is that a `NaN`
/// coordinate produces a `NaN` distance, and a clamp must not launder it into a
/// finite one.
#[inline]
fn clamp_domain(x: f64, lo: f64, hi: f64) -> f64 {
    x.clamp(lo, hi)
}

/// Cache for spherical distance calculations on a single trajectory
///
/// Precomputes longitude/latitude in radians and cos(latitude) for each point,
/// eliminating redundant trigonometric calculations in algorithms like
/// DTW, LCSS, EDR, ERP, Hausdorff, and SSPD.
///
/// # Example
///
/// ```rust
/// use traj_dist_rs::distance::spherical::SphericalTrajectoryCache;
///
/// let trajectory = vec![[0.0, 40.0], [1.0, 41.0], [2.0, 42.0]];
/// let cache = SphericalTrajectoryCache::from_trajectory(&trajectory);
/// ```
pub struct SphericalTrajectoryCache {
    /// Longitude in radians
    lng_rad: Vec<f64>,
    /// Latitude in radians
    lat_rad: Vec<f64>,
    /// cos(latitude in radians)
    cos_lat: Vec<f64>,
}

impl SphericalTrajectoryCache {
    pub(crate) fn new() -> Self {
        Self {
            lng_rad: Vec::new(),
            lat_rad: Vec::new(),
            cos_lat: Vec::new(),
        }
    }

    /// Recompute the cached values in place, keeping allocated capacity.
    pub(crate) fn fill_from_trajectory<T: CoordSequence>(&mut self, traj: &T)
    where
        T::Coord: AsCoord,
    {
        let n = traj.len();
        self.lng_rad.clear();
        self.lat_rad.clear();
        self.cos_lat.clear();
        self.lng_rad.reserve(n);
        self.lat_rad.reserve(n);
        self.cos_lat.reserve(n);

        for i in 0..n {
            let p = traj.get(i);
            let lat_r = RAD * p.y();
            self.lng_rad.push(RAD * p.x());
            self.lat_rad.push(lat_r);
            self.cos_lat.push(lat_r.cos());
        }
    }

    pub(crate) fn release_capacity(&mut self) {
        self.lng_rad = Vec::new();
        self.lat_rad = Vec::new();
        self.cos_lat = Vec::new();
    }

    /// Create a new cache from a trajectory
    ///
    /// Precomputes all intermediate values needed for Haversine calculations.
    pub fn from_trajectory<T: CoordSequence>(traj: &T) -> Self
    where
        T::Coord: AsCoord,
    {
        let mut cache = Self::new();
        cache.fill_from_trajectory(traj);
        cache
    }

    /// Get the length of the cached trajectory
    pub fn len(&self) -> usize {
        self.lat_rad.len()
    }

    /// Check if the cached trajectory is empty
    pub fn is_empty(&self) -> bool {
        self.lat_rad.is_empty()
    }
}

/// Compute the great circle distance between two points using precomputed caches
///
/// Uses the Haversine formula with precomputed values for optimal performance.
/// This is significantly faster than `great_circle_distance` when computing
/// many distances between points in the same trajectories.
#[inline]
pub fn great_circle_distance_cached(
    cache1: &SphericalTrajectoryCache,
    i: usize,
    cache2: &SphericalTrajectoryCache,
    j: usize,
) -> f64 {
    let lat1 = cache1.lat_rad[i];
    let lon1 = cache1.lng_rad[i];
    let lat2 = cache2.lat_rad[j];
    let lon2 = cache2.lng_rad[j];

    let dlat = lat2 - lat1;
    let dlon = lon2 - lon1;
    let sin_dlat_half = (dlat * 0.5).sin();
    let sin_dlon_half = (dlon * 0.5).sin();
    let a = sin_dlat_half * sin_dlat_half
        + cache1.cos_lat[i] * cache2.cos_lat[j] * sin_dlon_half * sin_dlon_half;
    let a = clamp_domain(a, 0.0, 1.0);
    let c = 2.0 * a.sqrt().atan2((1.0 - a).sqrt());
    R * c
}

/// Compute the great circle distance between two points
///
/// Uses the Haversine formula to calculate distance on a sphere.
pub fn great_circle_distance<C: AsCoord, D: AsCoord>(p1: &C, p2: &D) -> f64 {
    let lat1: f64 = p1.y();
    let lon1 = p1.x();
    let lat2: f64 = p2.y();
    let lon2 = p2.x();

    let dlat = RAD * (lat2 - lat1);
    let dlon = RAD * (lon2 - lon1);
    let sin_dlat_half = (dlat * 0.5).sin();
    let sin_dlon_half = (dlon * 0.5).sin();
    let cos_lat1 = (RAD * lat1).cos();
    let cos_lat2 = (RAD * lat2).cos();
    let a = sin_dlat_half * sin_dlat_half + cos_lat1 * cos_lat2 * sin_dlon_half * sin_dlon_half;
    let a = clamp_domain(a, 0.0, 1.0);
    let c = 2.0 * a.sqrt().atan2((1.0 - a).sqrt());
    R * c
}

/// Compute the initial bearing from point 1 to point 2
#[cfg(test)]
fn initial_bearing<C: AsCoord>(p1: &C, p2: &C) -> f64 {
    let lat1 = p1.y();
    let lon1 = p1.x();
    let lat2 = p2.y();
    let lon2 = p2.x();

    let dlon = RAD * (lon2 - lon1);
    let y = dlon.sin() * (RAD * lat2).cos();
    let x = (RAD * lat1).cos() * (RAD * lat2).sin()
        - (RAD * lat1).sin() * (RAD * lat2).cos() * dlon.cos();
    y.atan2(x)
}

/// Cross-track distance from point 3 to the great circle path from point 1 to point 2
#[cfg(test)]
fn cross_track_distance<C: AsCoord>(p1: &C, p2: &C, p3: &C, d13: f64) -> f64 {
    let theta13 = initial_bearing(p1, p3);
    let theta12 = initial_bearing(p1, p2);

    clamp_domain((d13 / R).sin() * (theta13 - theta12).sin(), -1.0, 1.0).asin() * R
}

/// Along-track distance from the start point to the closest point on the path
fn along_track_distance(crt: f64, d13: f64) -> f64 {
    clamp_domain((d13 / R).cos() / (crt / R).cos(), -1.0, 1.0).acos() * R
}

/// Point to path distance between point 3 and path from point 1 to point 2
#[cfg(test)]
pub(crate) fn point_to_path<C: AsCoord>(
    p1: &C,
    p2: &C,
    p3: &C,
    d13: f64,
    d23: f64,
    d12: f64,
) -> f64 {
    let crt = cross_track_distance(p1, p2, p3, d13);
    let d1p = along_track_distance(crt, d13);
    let d2p = along_track_distance(crt, d23);

    if d1p > d12 || d2p > d12 {
        d13.min(d23)
    } else {
        crt.abs()
    }
}

/// Point to path distance between point 3 and path from point 1 to point 2 (computes distances internally)
#[cfg(test)]
pub(crate) fn point_to_path_simple<C: AsCoord>(p1: &C, p2: &C, p3: &C) -> f64 {
    let d13 = great_circle_distance(p1, p3);
    let d23 = great_circle_distance(p2, p3);
    let d12 = great_circle_distance(p1, p2);
    point_to_path(p1, p2, p3, d13, d23, d12)
}

/// Spherical counterpart of
/// [`crate::distance::euclidean::project_point_to_segment`], for the spherical
/// EDwP kernel: the foot point of `p3` on the great-circle arc `p1 -> p2`,
/// clamped to the arc like the Euclidean kernel (`t < 0` -> start, `t > 1` ->
/// end). The EDwP DP consumes the foot *point*, not the distance.
///
/// The classification reuses the library's along/cross-track machinery:
/// `d1p > d12 || d2p > d12` is the spherical reading of "the perpendicular
/// foot falls outside the arc" and selects the nearer endpoint. A degenerate
/// (zero-length) arc has no direction and projects to `p3` itself, matching
/// the Euclidean kernel's `l2 == 0` branch.
///
/// Note this projection uses the plain `t < 0 || t > 1` clamp semantics: like
/// the Euclidean EDwP kernel (unlike the point-to-segment kernel behind SSPD
/// and Hausdorff) it carries no 1e-5 snap band.
pub fn project_point_to_segment_spherical<C: AsCoord, D: AsCoord, E: AsCoord>(
    p3: &C,
    p1: &D,
    p2: &E,
) -> [f64; 2] {
    let d13 = great_circle_distance(p1, p3);
    let d23 = great_circle_distance(p2, p3);
    let d12 = great_circle_distance(p1, p2);

    if d12 == 0.0 {
        // Degenerate arc: no direction to project against (matches the
        // Euclidean kernel's l2 == 0 branch, which returns the point itself).
        return [p3.x(), p3.y()];
    }

    let lat1 = p1.y() * RAD;
    let lon1 = p1.x() * RAD;
    let lat3 = p3.y() * RAD;
    let lon3 = p3.x() * RAD;
    let dlon13 = lon3 - lon1;
    let dlon12 = p2.x() * RAD - lon1;

    let theta13 = (dlon13.sin() * lat3.cos())
        .atan2(lat1.cos() * lat3.sin() - lat1.sin() * lat3.cos() * dlon13.cos());
    let theta12 = (dlon12.sin() * (p2.y() * RAD).cos()).atan2(
        lat1.cos() * (p2.y() * RAD).sin() - lat1.sin() * (p2.y() * RAD).cos() * dlon12.cos(),
    );

    let crt = clamp_domain((d13 / R).sin() * (theta13 - theta12).sin(), -1.0, 1.0).asin() * R;
    let d1p = along_track_distance(crt, d13);
    let d2p = along_track_distance(crt, d23);

    if d1p > d12 || d2p > d12 {
        // Foot outside the arc: snap to the nearer endpoint.
        if d13 <= d23 {
            [p1.x(), p1.y()]
        } else {
            [p2.x(), p2.y()]
        }
    } else {
        // Foot inside the arc: advance d1p from p1 along the arc's own bearing
        // p1 -> p2 (standard destination-point formula). Advancing along the
        // p1 -> p3 bearing instead would place the foot on the wrong great
        // circle, closer to the point than the true foot.
        let lat_f = clamp_domain(
            (lat1.sin() * (d1p / R).cos() + lat1.cos() * (d1p / R).sin() * theta12.cos()).asin(),
            -std::f64::consts::FRAC_PI_2,
            std::f64::consts::FRAC_PI_2,
        );
        let lon_f = lon1
            + (theta12.sin() * (d1p / R).sin() * lat1.cos())
                .atan2((d1p / R).cos() - lat1.sin() * lat_f.sin());
        [lon_f / RAD, lat_f / RAD]
    }
}

// ============================================================================
// Cached versions for SSPD and Hausdorff algorithms
// ============================================================================

/// Compute the initial bearing from point 1 to point 2 using cached values
#[inline]
fn initial_bearing_cached(
    cache1: &SphericalTrajectoryCache,
    i: usize,
    cache2: &SphericalTrajectoryCache,
    j: usize,
) -> f64 {
    let lat1 = cache1.lat_rad[i];
    let lon1 = cache1.lng_rad[i];
    let lat2 = cache2.lat_rad[j];
    let lon2 = cache2.lng_rad[j];

    let dlon = lon2 - lon1;
    let y = dlon.sin() * cache2.cos_lat[j];
    let x = cache1.cos_lat[i] * lat2.sin() - lat1.sin() * cache2.cos_lat[j] * dlon.cos();
    y.atan2(x)
}

/// Cross-track distance using cached values
#[inline]
fn cross_track_distance_cached(
    cache1: &SphericalTrajectoryCache,
    i: usize,
    cache2: &SphericalTrajectoryCache,
    j: usize,
    cache3: &SphericalTrajectoryCache,
    k: usize,
    d13: f64,
) -> f64 {
    let theta13 = initial_bearing_cached(cache1, i, cache3, k);
    let theta12 = initial_bearing_cached(cache1, i, cache2, j);

    clamp_domain((d13 / R).sin() * (theta13 - theta12).sin(), -1.0, 1.0).asin() * R
}

/// Point to path distance using cached values
///
/// Computes the distance from point k in cache3 to the path from point i to point j
/// in cache1-cache2. The distances d_ik, d_jk, and d_ij must be precomputed.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn point_to_path_cached(
    cache1: &SphericalTrajectoryCache,
    i: usize,
    cache2: &SphericalTrajectoryCache,
    j: usize,
    cache3: &SphericalTrajectoryCache,
    k: usize,
    d_ik: f64,
    d_jk: f64,
    d_ij: f64,
) -> f64 {
    let crt = cross_track_distance_cached(cache1, i, cache2, j, cache3, k, d_ik);
    let d1p = along_track_distance(crt, d_ik);
    let d2p = along_track_distance(crt, d_jk);

    if d1p > d_ij || d2p > d_ij {
        d_ik.min(d_jk)
    } else {
        crt.abs()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_great_circle_distance() {
        // Distance from New York to London
        let p1: [f64; 2] = [-74.006, 40.7128];
        let p2: [f64; 2] = [-0.1278, 51.5074];
        let dist = great_circle_distance(&p1, &p2);
        // Expected distance is approximately 5570 km
        assert!((dist - 5570000.0).abs() < 10000.0);
    }

    #[test]
    fn test_point_to_path() {
        // Point to path distance test
        let p1: [f64; 2] = [0.0, 0.0];
        let p2: [f64; 2] = [10.0, 0.0];
        let p3: [f64; 2] = [5.0, 1.0];

        let dist = point_to_path_simple(&p1, &p2, &p3);
        // The point (5, 1) should be approximately 111 km from the path (0,0) to (10,0)
        assert!((dist - 111195.0).abs() < 1000.0);
    }

    #[test]
    fn test_spherical_cache_basic() {
        let traj: Vec<[f64; 2]> = vec![[0.0, 40.0], [1.0, 41.0], [2.0, 42.0]];
        let cache = SphericalTrajectoryCache::from_trajectory(&traj);

        assert_eq!(cache.len(), 3);
        assert!(!cache.is_empty());
    }

    #[test]
    fn test_cached_vs_uncached_distance() {
        let traj1: Vec<[f64; 2]> = vec![[-74.006, 40.7128], [-73.9857, 40.7484]];
        let traj2: Vec<[f64; 2]> = vec![[-0.1278, 51.5074], [-0.1676, 51.5552]];

        let cache1 = SphericalTrajectoryCache::from_trajectory(&traj1);
        let cache2 = SphericalTrajectoryCache::from_trajectory(&traj2);

        // Compare cached vs uncached distances
        for (i, p1) in traj1.iter().enumerate() {
            for (j, p2) in traj2.iter().enumerate() {
                let dist_uncached = great_circle_distance(p1, p2);
                let dist_cached = great_circle_distance_cached(&cache1, i, &cache2, j);
                assert!(
                    (dist_uncached - dist_cached).abs() < 1e-6,
                    "Mismatch at ({}, {}): uncached={}, cached={}",
                    i,
                    j,
                    dist_uncached,
                    dist_cached
                );
            }
        }
    }

    #[test]
    fn test_empty_trajectory_cache() {
        let traj: Vec<[f64; 2]> = vec![];
        let cache = SphericalTrajectoryCache::from_trajectory(&traj);

        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    /// The Haversine argument `a` rounds to slightly above 1 for ordinary
    /// coordinates near the antipode, which used to make `sqrt(1 - a)` return
    /// `NaN` and thus the whole distance `NaN`.
    #[test]
    fn test_great_circle_near_antipode_is_not_nan() {
        // Found by a dense sweep over |lat| with delta-lon = 180 degrees:
        // these pairs give a = 1.0000000000000002.
        let pairs: [([f64; 2], [f64; 2]); 4] = [
            ([0.0, -87.5], [180.0, 87.5]),
            ([0.0, 87.5], [180.0, -87.5]),
            ([12.34, -80.0], [-167.66, 80.0]),
            ([-74.006, -88.9], [105.994, 88.9]),
        ];
        let half_circumference = std::f64::consts::PI * R;
        for (p1, p2) in pairs {
            let d = great_circle_distance(&p1, &p2);
            assert!(
                !d.is_nan(),
                "great_circle_distance({p1:?}, {p2:?}) = NaN for finite coordinates"
            );
            assert!(d.is_finite(), "expected a finite distance, got {d}");
            // Near-antipodal pairs are within a few metres of half a
            // great circle; this also rules out a clamp that silently returns 0.
            assert!(
                (d - half_circumference).abs() < 1e5,
                "expected {p1:?} -> {p2:?} to be near {half_circumference}, got {d}"
            );
        }
    }

    /// The cached path must agree with the plain one on the same inputs,
    /// including the clamped ones.
    #[test]
    fn test_near_antipode_cached_matches_uncached() {
        let traj1: Vec<[f64; 2]> = (0..40).map(|k| [0.0, -90.0 + k as f64 * 2.25]).collect();
        let traj2: Vec<[f64; 2]> = traj1.iter().map(|p| [180.0, -p[1]]).collect();
        let cache1 = SphericalTrajectoryCache::from_trajectory(&traj1);
        let cache2 = SphericalTrajectoryCache::from_trajectory(&traj2);

        for (i, p1) in traj1.iter().enumerate() {
            for (j, p2) in traj2.iter().enumerate() {
                let uncached = great_circle_distance(p1, p2);
                let cached = great_circle_distance_cached(&cache1, i, &cache2, j);
                assert!(!uncached.is_nan(), "uncached NaN at ({i}, {j})");
                assert!(!cached.is_nan(), "cached NaN at ({i}, {j})");
                assert!(
                    (uncached - cached).abs() < 1e-6,
                    "Mismatch at ({i}, {j}): uncached={uncached} cached={cached}"
                );
            }
        }
    }

    /// `clamp_domain` must not launder a `NaN` argument into a finite one: the
    /// crate-wide policy is that a `NaN` coordinate yields a `NaN` distance.
    #[test]
    fn test_clamp_domain_preserves_nan() {
        assert!(clamp_domain(f64::NAN, 0.0, 1.0).is_nan());
        assert!(clamp_domain(f64::NAN, -1.0, 1.0).is_nan());
        assert_eq!(clamp_domain(1.0 + f64::EPSILON, 0.0, 1.0), 1.0);
        assert_eq!(clamp_domain(-f64::EPSILON, 0.0, 1.0), 0.0);
        assert_eq!(clamp_domain(0.5, 0.0, 1.0), 0.5);
        assert!(clamp_domain(f64::INFINITY, 0.0, 1.0).is_finite());
    }

    /// A `NaN` coordinate must still produce a `NaN` distance after the clamp,
    /// both through the plain and the cached entry points.
    #[test]
    fn test_nan_coordinate_still_yields_nan_distance() {
        let bad: [f64; 2] = [f64::NAN, 10.0];
        let good: [f64; 2] = [10.0, 20.0];
        assert!(great_circle_distance(&bad, &good).is_nan());
        assert!(great_circle_distance(&good, &bad).is_nan());

        let traj1: Vec<[f64; 2]> = vec![bad, good];
        let traj2: Vec<[f64; 2]> = vec![good, bad];
        let cache1 = SphericalTrajectoryCache::from_trajectory(&traj1);
        let cache2 = SphericalTrajectoryCache::from_trajectory(&traj2);
        assert!(great_circle_distance_cached(&cache1, 0, &cache2, 0).is_nan());
        assert!(great_circle_distance_cached(&cache1, 1, &cache2, 1).is_nan());
    }

    /// Random finite coordinates must never produce `NaN`, whatever the shape:
    /// this is the property the unclamped Haversine broke.
    #[test]
    fn test_no_nan_for_random_finite_coordinates() {
        use rand::Rng;
        let mut rng = rand::thread_rng();
        let mut clamped_hits = 0usize;

        for _ in 0..20_000 {
            // Bias a third of the samples towards the antipodal band where the
            // Haversine argument overflows.
            let (lat1, lat2) = if rng.gen_bool(1.0 / 3.0) {
                let lat = rng.gen_range(80.0..=90.0) * if rng.gen_bool(0.5) { 1.0 } else { -1.0 };
                (lat, -lat)
            } else {
                (rng.gen_range(-90.0..=90.0), rng.gen_range(-90.0..=90.0))
            };
            let lon1: f64 = rng.gen_range(-180.0..=180.0);
            let lon2: f64 = if rng.gen_bool(0.5) {
                lon1 + 180.0
            } else {
                rng.gen_range(-180.0..=180.0)
            };
            let lon2: f64 = ((lon2 + 180.0).rem_euclid(360.0)) - 180.0;

            let p1: [f64; 2] = [lon1, lat1];
            let p2: [f64; 2] = [lon2, lat2];
            let d = great_circle_distance(&p1, &p2);
            assert!(!d.is_nan(), "NaN for finite input {p1:?} -> {p2:?}");
            assert!(d.is_finite(), "non-finite {d} for {p1:?} -> {p2:?}");
            assert!(d >= 0.0, "negative distance {d}");
            assert!(
                d <= std::f64::consts::PI * R + 1.0,
                "{d} exceeds half a great circle"
            );

            // Count how often the clamp actually engaged: it must be rare, but
            // never impossible, otherwise this test would pass without the fix.
            let rad = std::f64::consts::PI / 180.0;
            let dlat = rad * (lat2 - lat1);
            let dlon = rad * (lon2 - lon1);
            let a = (dlat * 0.5).sin().powi(2)
                + (rad * lat1).cos() * (rad * lat2).cos() * (dlon * 0.5).sin().powi(2);
            if a > 1.0 {
                clamped_hits += 1;
            }
        }
        assert!(
            clamped_hits > 0,
            "sample did not exercise the clamp: {clamped_hits} hits"
        );
    }
}
