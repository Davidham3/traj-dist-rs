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
pub struct SphericalTrajectoryCache {
    /// Raw longitude in degrees (preserves sub-ulp differences before scaling)
    lng_deg: Vec<f64>,
    /// Raw latitude in degrees
    lat_deg: Vec<f64>,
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
            lng_deg: Vec::new(),
            lat_deg: Vec::new(),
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
        self.lng_deg.clear();
        self.lat_deg.clear();
        self.lng_rad.clear();
        self.lat_rad.clear();
        self.cos_lat.clear();
        self.lng_deg.reserve(n);
        self.lat_deg.reserve(n);
        self.lng_rad.reserve(n);
        self.lat_rad.reserve(n);
        self.cos_lat.reserve(n);

        for i in 0..n {
            let p = traj.get(i);
            let lon_deg = p.x();
            let lat_deg = p.y();
            let lat_r = RAD * lat_deg;
            self.lng_deg.push(lon_deg);
            self.lat_deg.push(lat_deg);
            self.lng_rad.push(RAD * lon_deg);
            self.lat_rad.push(lat_r);
            self.cos_lat.push(lat_r.cos());
        }
    }

    pub(crate) fn release_capacity(&mut self) {
        self.lng_deg = Vec::new();
        self.lat_deg = Vec::new();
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
    #[cfg(test)]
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
    let lat1 = cache1.lat_deg[i];
    let lon1 = cache1.lng_deg[i];
    let lat2 = cache2.lat_deg[j];
    let lon2 = cache2.lng_deg[j];
    haversine_distance_degrees(lat1, lon1, cache1.cos_lat[i], lat2, lon2, cache2.cos_lat[j])
}

/// Reduce a finite longitude in degrees into `[-180, 180)` using exact
/// periodic adjustments once the remainder is in range. Ordinary longitudes
/// already inside `[-180, 180)` are returned unchanged, preserving adjacent
/// f64 differences; this is only for coordinates whose raw difference cannot
/// be formed without overflowing.
#[inline]
pub(crate) fn normalize_longitude_degrees(x: f64) -> f64 {
    if (-180.0..180.0).contains(&x) {
        return x;
    }
    let x = x % 360.0;
    if x >= 180.0 {
        x - 360.0
    } else if x < -180.0 {
        x + 360.0
    } else {
        x
    }
}

/// Degree-domain longitude difference with a periodic fallback for finite
/// inputs whose subtraction overflows (`-1e308` to `1e308`). Non-finite
/// operands keep the ordinary arithmetic result so NaN/infinity propagation
/// is unchanged.
#[inline]
fn longitude_difference_degrees(lon1: f64, lon2: f64) -> f64 {
    let diff = lon2 - lon1;
    if diff.is_finite() || !lon1.is_finite() || !lon2.is_finite() {
        return diff;
    }
    normalize_longitude_degrees(lon2) - normalize_longitude_degrees(lon1)
}

/// Compute the great circle distance between two raw degree pairs with
/// precomputed cosines. Exact physical aliases (same point, ±180° longitude
/// difference, or either pole at the same latitude) return exact zero, and
/// differences are formed in degrees before scaling so adjacent f64 values do
/// not collapse to the same radian value.
#[inline]
fn haversine_distance_degrees(
    lat1: f64,
    lon1: f64,
    cos_lat1: f64,
    lat2: f64,
    lon2: f64,
    cos_lat2: f64,
) -> f64 {
    if lat1 == lat2 && (lat1.abs() == 90.0 || lon1 == lon2) {
        return 0.0;
    }
    // Only the exact degree-domain alias (±180°) collapses to zero. Do not
    // normalize a rounded difference of 360°: coordinates adjacent to ±180°
    // can subtract to exactly 360.0 in f64 despite denoting distinct points.
    let alias_antimeridian = (lon1 == -180.0 && lon2 == 180.0) || (lon1 == 180.0 && lon2 == -180.0);
    let dlon_deg = if alias_antimeridian {
        0.0
    } else {
        longitude_difference_degrees(lon1, lon2)
    };
    let dlat = RAD * (lat2 - lat1);
    let dlon = RAD * dlon_deg;
    let sin_dlat_half = (dlat * 0.5).sin();
    let sin_dlon_half = (dlon * 0.5).sin();
    let a = sin_dlat_half * sin_dlat_half + cos_lat1 * cos_lat2 * sin_dlon_half * sin_dlon_half;
    if a < f64::MIN_POSITIVE && (dlat != 0.0 || dlon != 0.0) {
        // Squaring tiny half-angle sines can underflow to zero or a subnormal
        // with few significant bits while the separation itself is
        // representable. Compute sqrt(a) via hypot so genuinely moving
        // microscopic paths stay distinguishable.
        let x = (dlat * 0.5).sin();
        let y = (dlon * 0.5).sin() * (cos_lat1 * cos_lat2).max(0.0).sqrt();
        let s = x.hypot(y);
        return R * 2.0 * s.asin();
    }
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
    if lat1 == lat2 && (lat1.abs() == 90.0 || lon1 == lon2) {
        return 0.0;
    }
    haversine_distance_degrees(
        lat1,
        lon1,
        (RAD * lat1).cos(),
        lat2,
        lon2,
        (RAD * lat2).cos(),
    )
}

#[derive(Clone, Copy)]
struct ArcPoint {
    lon: f64,
    lat: f64,
    cos_lat: f64,
}

impl ArcPoint {
    fn from_coord(p: &impl AsCoord) -> Self {
        let lat = p.y() * RAD;
        Self {
            lon: p.x() * RAD,
            lat,
            cos_lat: lat.cos(),
        }
    }

    fn from_cache(cache: &SphericalTrajectoryCache, i: usize) -> Self {
        Self {
            lon: cache.lng_rad[i],
            lat: cache.lat_rad[i],
            cos_lat: cache.cos_lat[i],
        }
    }

    /// East/north components of `other` in the tangent frame at `self`.
    #[inline]
    fn tangent_components(self, sin_lat: f64, other: Self) -> (f64, f64) {
        let (s, c) = ((other.lon - self.lon) * 0.5).sin_cos();
        let east = (2.0 * s * c) * other.cos_lat;
        // Rewrite cos(lat1)*sin(lat2) - sin(lat1)*cos(lat2)*cos(dlon)
        // so a short arc does not subtract nearly equal O(1) terms.
        let north = (other.lat - self.lat).sin() + sin_lat * other.cos_lat * (2.0 * s * s);
        (east, north)
    }

    fn legacy_bearing(self, sin_lat: f64, other: Self) -> f64 {
        let dlon = other.lon - self.lon;
        (dlon.sin() * other.cos_lat)
            .atan2(self.cos_lat * other.lat.sin() - sin_lat * other.cos_lat * dlon.cos())
    }
}

struct ArcFoot {
    along: f64, // radians
    cross: f64, // metres
    east: f64,  // components of the forward unit tangent
    north: f64,
}

/// Locate the closest point on the great circle, returning `None` if it lies
/// outside the arc. The along-track angle is the signed `atan2` of the probe's
/// forward and radial components. Unlike `acos(cos(d13/R)/cos(cross/R))`,
/// this retains the first-order displacement even when both cosines round to 1.
#[inline]
fn arc_foot(
    a: ArcPoint,
    b: ArcPoint,
    p: ArcPoint,
    d13: f64,
    d23: f64,
    d12: f64,
) -> Option<ArcFoot> {
    if d12 == 0.0 {
        // A zero-length arc (including physical aliases) has no direction;
        // callers treat the path as its single endpoint (returning the
        // nearest endpoint distance) rather than projecting onto a bearing.
        return None;
    }
    let sin_lat = a.lat.sin();
    let coincident = a.lat == b.lat && a.lon == b.lon;
    let antipodal = d12 == std::f64::consts::PI * R
        || (a.lat == -b.lat && ((b.lon - a.lon) * 0.5).sin().abs() == 1.0);
    if coincident || antipodal {
        // Keep the previous choice when endpoints are unresolved. Check the
        // half-longitude sine as well: even at exact antipodes, rounding in
        // cos(lat)^2 + sin(lat)^2 can make Haversine return less than πR.
        let bearing = a.legacy_bearing(sin_lat, b);
        let diff = a.legacy_bearing(sin_lat, p) - bearing;
        let cross = clamp_domain((d13 / R).sin() * diff.sin(), -1.0, 1.0).asin() * R;
        let along = |d: f64| clamp_domain((d / R).cos() / (cross / R).cos(), -1.0, 1.0).acos() * R;
        let from_start = along(d13);
        if from_start > d12 || along(d23) > d12 {
            return None;
        }
        let (east, north) = bearing.sin_cos();
        return Some(ArcFoot {
            along: from_start / R,
            cross,
            east,
            north,
        });
    }

    let (east, north) = a.tangent_components(sin_lat, b);
    let norm = east.hypot(north);
    let (east, north) = (east / norm, north / norm);
    let (p_east, p_north) = a.tangent_components(sin_lat, p);
    let forward = p_east * east + p_north * north;
    let radial = (d13 / R).cos();
    let along = forward.atan2(radial);
    if along < 0.0 || along > d12 / R {
        return None;
    }
    let transverse = p_east * north - p_north * east;
    // Use the length of the in-plane projection so the angle still resolves
    // the offset from π/2 when the transverse component rounds to ±1.
    let cross = transverse.atan2(forward.hypot(radial)) * R;
    Some(ArcFoot {
        along,
        cross,
        east,
        north,
    })
}

/// Point to path distance between point 3 and path from point 1 to point 2 (computes distances internally)
#[cfg(test)]
pub(crate) fn point_to_path_simple<C: AsCoord>(p1: &C, p2: &C, p3: &C) -> f64 {
    let d13 = great_circle_distance(p1, p3);
    let d23 = great_circle_distance(p2, p3);
    let d12 = great_circle_distance(p1, p2);
    if d13 == 0.0 || d23 == 0.0 {
        return 0.0;
    }
    if d12 == 0.0 {
        // Degenerate arc: distance to the path is the distance to its point.
        return d13.min(d23);
    }
    arc_foot(
        ArcPoint::from_coord(p1),
        ArcPoint::from_coord(p2),
        ArcPoint::from_coord(p3),
        d13,
        d23,
        d12,
    )
    .map_or_else(|| d13.min(d23), |foot| foot.cross.abs())
}

/// Spherical counterpart of
/// [`crate::distance::euclidean::project_point_to_segment`], for the spherical
/// EDwP kernel: the foot point of `p3` on the great-circle arc `p1 -> p2`,
/// clamped to the arc like the Euclidean kernel (`t < 0` -> start, `t > 1` ->
/// end). The EDwP DP consumes the foot *point*, not the distance.
///
/// An exterior foot selects the nearer endpoint. A degenerate (zero-length)
/// arc has no direction and projects to `p3` itself, matching the Euclidean
/// kernel's `dx == 0 && dy == 0` branch.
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
        // Euclidean kernel's dx == 0 && dy == 0 branch, which returns the
        // point itself rather than keying on the squared length).
        return [p3.x(), p3.y()];
    }

    let a = ArcPoint::from_coord(p1);
    let b = ArcPoint::from_coord(p2);
    let p = ArcPoint::from_coord(p3);
    let Some(foot) = arc_foot(a, b, p, d13, d23, d12) else {
        return if d13 <= d23 {
            [p1.x(), p1.y()]
        } else {
            [p2.x(), p2.y()]
        };
    };

    // Destination-point formula along the arc's own bearing p1 -> p2.
    let (sin_along, cos_along) = foot.along.sin_cos();
    let sin_lat = a.lat.sin();
    let lat_f = clamp_domain(
        sin_lat * cos_along + a.cos_lat * sin_along * foot.north,
        -1.0,
        1.0,
    )
    .asin();
    let lon_f =
        a.lon + (foot.east * sin_along * a.cos_lat).atan2(cos_along - sin_lat * lat_f.sin());
    [lon_f / RAD, lat_f / RAD]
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
    // A shared endpoint is exactly on the arc; reconstructing the cross
    // component can give a small residual after normalizing the tangent.
    if d_ik == 0.0 || d_jk == 0.0 {
        return 0.0;
    }
    if d_ij == 0.0 {
        // A zero-length arc is a single point; do not feed it through the
        // bearing/cosine ratio, which is undefined without a direction.
        return d_ik.min(d_jk);
    }
    arc_foot(
        ArcPoint::from_cache(cache1, i),
        ArcPoint::from_cache(cache2, j),
        ArcPoint::from_cache(cache3, k),
        d_ik,
        d_jk,
        d_ij,
    )
    .map_or_else(|| d_ik.min(d_jk), |foot| foot.cross.abs())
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
    fn spherical_edwp_projector_returns_probe_for_zero_length_edge() {
        let endpoint = [12.0, -34.0];
        let probe = [13.0, -32.0];
        assert_eq!(
            project_point_to_segment_spherical(&probe, &endpoint, &endpoint),
            probe
        );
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

    #[test]
    fn test_huge_finite_longitudes_are_finite_and_cached_matches_uncached() {
        let lons = [
            -1e308,
            -1e300,
            -180.0,
            0.0,
            180.0,
            1e300,
            1e308,
            f64::MAX,
            f64::MIN,
        ];
        let traj: Vec<[f64; 2]> = lons.iter().map(|&lon| [lon, 0.0]).collect();
        let cache = SphericalTrajectoryCache::from_trajectory(&traj);
        let half_circumference = std::f64::consts::PI * R;
        for i in 0..traj.len() {
            for j in 0..traj.len() {
                let uncached = great_circle_distance(&traj[i], &traj[j]);
                let cached = great_circle_distance_cached(&cache, i, &cache, j);
                assert!(
                    uncached.is_finite() && !uncached.is_nan(),
                    "uncached({}, {}) = {uncached}",
                    traj[i][0],
                    traj[j][0]
                );
                assert!(
                    cached.is_finite() && !cached.is_nan(),
                    "cached({}, {}) = {cached}",
                    traj[i][0],
                    traj[j][0]
                );
                assert!(
                    (0.0..=half_circumference + 1.0).contains(&uncached),
                    "distance out of range: {uncached}"
                );
                assert_eq!(uncached.to_bits(), cached.to_bits());
            }
        }
    }

    #[test]
    fn test_subnormal_haversine_argument_stays_accurate() {
        let lon2 = 1e-158;
        let dlon = RAD * lon2;
        let a = (dlon * 0.5).sin().powi(2);
        assert!(
            a > 0.0 && a < f64::MIN_POSITIVE,
            "fixture must produce a subnormal a, got {a:e}"
        );
        let expected = R * dlon;
        for (p1, p2) in [([0.0, 0.0], [lon2, 0.0]), ([0.0, 0.0], [0.0, lon2])] {
            let d = great_circle_distance(&p1, &p2);
            let rel = (d - expected).abs() / expected;
            assert!(
                d > 0.0 && rel < 1e-12,
                "{p1:?} -> {p2:?}: got {d:e}, expected {expected:e}, rel {rel:e}"
            );
        }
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
