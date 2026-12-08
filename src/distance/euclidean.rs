//! # Euclidean Distance Module
//!
//! This module provides Euclidean (Cartesian) distance calculations for 2D coordinates.
//!
//! ## Functions
//!
//! - `euclidean_distance`: Distance between two points
//! - `euclidean_distance_traj`: Pairwise distances between all points in two trajectories
//! - `point_to_segment`: Minimum distance from a point to a line segment
//! - `point_to_trajectory`: Minimum distance from a point to any segment of a trajectory
//!
//! ## Formula
//!
//! Euclidean distance between points (x₁, y₁) and (x₂, y₂):
//! ```text
//! d = √[(x₂-x₁)² + (y₂-y₁)²]
//! ```
//!
//! ## Usage
//!
//! ```rust
//! use traj_dist_rs::distance::euclidean::euclidean_distance;
//!
//! let p1 = [0.0, 0.0];
//! let p2 = [3.0, 4.0];
//! let dist = euclidean_distance(&p1, &p2);
//! assert_eq!(dist, 5.0);
//! ```

use crate::traits::{AsCoord, CoordSequence};

/// Euclidean distance between two points
///
/// Uses the standard Euclidean distance formula: √[(x₂-x₁)² + (y₂-y₁)²]
pub fn euclidean_distance<C: AsCoord, D: AsCoord>(p1: &C, p2: &D) -> f64 {
    let dx = p1.x() - p2.x();
    let dy = p1.y() - p2.y();
    let d2 = dx * dx + dy * dy;
    if d2.is_finite() {
        d2.sqrt()
    } else {
        // Squares overflowed (|delta| > ~1.34e154): `hypot` scales internally
        // and returns the correctly-rounded distance, finite whenever the
        // true value fits in f64 (honest infinity otherwise).
        dx.hypot(dy)
    }
}

/// Projection parameter `t` of `point` onto the segment direction `(dx, dy)`,
/// normalised so that `t == 0` is `seg_start` and `t == 1` is `seg_end`.
///
/// The direct formula `(dot / l2)` overflows to NaN for huge coordinates
/// (both numerator and denominator exceed `f64::MAX`). On that non-finite
/// path only, the ratio is recomputed against the unit direction, which is
/// representable for any finite segment. Ordinary inputs keep the original
/// bit-exact result.
fn projection_parameter<C: AsCoord, D: AsCoord>(
    point: &C,
    seg_start: &D,
    dx: f64,
    dy: f64,
    l2: f64,
) -> f64 {
    let t = ((point.x() - seg_start.x()) * dx + (point.y() - seg_start.y()) * dy) / l2;
    if t.is_finite() {
        return t;
    }
    // `l2` itself overflowed (that is why `t` is non-finite), so the segment
    // length must come from `hypot`, not from `l2.sqrt()`.
    let seg_len = dx.hypot(dy);
    if !seg_len.is_finite() || seg_len == 0.0 {
        return t;
    }
    let ux = dx / seg_len;
    let uy = dy / seg_len;
    ((point.x() - seg_start.x()) * ux + (point.y() - seg_start.y()) * uy) / seg_len
}

/// Compute pairwise Euclidean distances between two trajectories
pub fn euclidean_distance_traj<T: CoordSequence>(t1: &T, t2: &T) -> Vec<f64>
where
    T::Coord: AsCoord,
{
    let l_t1 = t1.len();
    let l_t2 = t2.len();
    let mut mdist = vec![0.0; l_t1 * l_t2];

    for i in 0..l_t1 {
        let coord1 = t1.get(i);
        for j in 0..l_t2 {
            let coord2 = t2.get(j);
            mdist[i * l_t2 + j] = euclidean_distance(&coord1, &coord2);
        }
    }

    mdist
}

/// Point to segment distance
///
/// A `point` that coincides bit-for-bit with one of the segment's endpoints is at
/// distance exactly `0`, and that is stated before any arithmetic. The projection
/// parameter below is `dot / (seg_len * seg_len)`, and for the segment's own end
/// vertex that division rounds to `1.0 - 1 ulp` often enough to take the interior
/// branch, whose perpendicular residual is ~1e-15 of the coordinate scale instead of
/// zero. Without the guard, `sspd(t, t)` and `hausdorff(t, t)` reported a non-zero
/// distance between identical trajectories (96 of 400 random trajectories, measured at
/// coordinate scales from 1e-8 to 1e155). traj-dist has no such guard and still returns
/// that residual, so this is a deliberate divergence; on pairs whose vertices do not
/// coincide exactly the guard cannot change the returned value, and 600 such pairs
/// (2.2M segment evaluations) came out bit-identical with and without it. NaN
/// coordinates never compare equal, so the "NaN dominates" policy is untouched.
pub fn point_to_segment<C: AsCoord>(
    point: &C,
    seg_start: &C,
    seg_end: &C,
    d_start: f64,
    d_end: f64,
    seg_len: f64,
) -> f64 {
    if (point.x() == seg_start.x() && point.y() == seg_start.y())
        || (point.x() == seg_end.x() && point.y() == seg_end.y())
    {
        return 0.0;
    }

    if seg_len == 0.0 {
        return d_start;
    }

    // Project point onto the line segment
    let dx = seg_end.x() - seg_start.x();
    let dy = seg_end.y() - seg_start.y();

    let t = projection_parameter(point, seg_start, dx, dy, seg_len * seg_len);

    if t <= 0.00001 || t >= 1.0 {
        // closest point does not fall within the line segment, take the shorter distance to an endpoint
        d_start.min(d_end)
    } else {
        // Intersecting point is on the line, use the formula
        let proj_x = seg_start.x() + t * dx;
        let proj_y = seg_start.y() + t * dy;
        let dx2 = point.x() - proj_x;
        let dy2 = point.y() - proj_y;
        let d2 = dx2 * dx2 + dy2 * dy2;
        if d2.is_finite() {
            d2.sqrt()
        } else {
            dx2.hypot(dy2)
        }
    }
}

/// Project a point onto a line segment and return the projected point coordinates
///
/// This function projects a point onto a line segment defined by two endpoints.
/// If the projection falls outside the segment, it returns the nearest endpoint.
///
/// # Arguments
///
/// * `point` - The point to project
/// * `seg_start` - The start point of the segment
/// * `seg_end` - The end point of the segment
///
/// # Returns
///
/// A tuple `(x, y)` representing the projected point coordinates
///
/// # Examples
///
/// ```rust
/// use traj_dist_rs::distance::euclidean::project_point_to_segment;
///
/// let point = [0.0, 1.0];
/// let seg_start = [0.0, 0.0];
/// let seg_end = [2.0, 0.0];
///
/// let projected = project_point_to_segment(&point, &seg_start, &seg_end);
/// assert_eq!(projected, (0.0, 0.0)); // Projects onto the segment at x=0
/// ```
pub fn project_point_to_segment<C: AsCoord, D: AsCoord, E: AsCoord>(
    point: &C,
    seg_start: &D,
    seg_end: &E,
) -> (f64, f64) {
    let dx = seg_end.x() - seg_start.x();
    let dy = seg_end.y() - seg_start.y();

    let l2 = dx * dx + dy * dy;

    if l2 == 0.0 {
        // Segment is degenerate (zero length), return the projected point itself
        // This matches the Python _line_map behavior: when l2==0, return p (the point being projected)
        return (point.x(), point.y());
    }

    // Compute projection parameter t (overflow-safe for huge coordinates)
    let t = projection_parameter(point, seg_start, dx, dy, l2);

    if t < 0.0 {
        // Projection falls before the segment, return start point
        (seg_start.x(), seg_start.y())
    } else if t > 1.0 {
        // Projection falls after the segment, return end point
        (seg_end.x(), seg_end.y())
    } else {
        // Projection falls within the segment, compute projected point
        let proj_x = seg_start.x() + t * dx;
        let proj_y = seg_start.y() + t * dy;
        (proj_x, proj_y)
    }
}

/// Point to trajectory distance (minimum distance from point to any segment of trajectory)
pub fn point_to_trajectory<T: CoordSequence>(
    point: &T::Coord,
    trajectory: &T,
    mdist_p: &[f64],
    t_dist: &[f64],
    l_t: usize,
) -> f64
where
    T::Coord: AsCoord,
{
    if l_t == 0 {
        return f64::MAX;
    }

    if l_t == 1 {
        // Single point trajectory: distance is the distance to that point
        return mdist_p[0];
    }

    let mut min_dist = f64::MAX;

    for i in 0..(l_t - 1) {
        let seg_start = trajectory.get(i);
        let seg_end = trajectory.get(i + 1);

        // Use pre-calculated distances
        let d_start = mdist_p[i];
        let d_end = mdist_p[i + 1];
        let seg_len = t_dist[i];

        let d = point_to_segment(point, &seg_start, &seg_end, d_start, d_end, seg_len);
        min_dist = min_dist.min(d);
    }

    min_dist
}

/// Point to trajectory distance (minimum distance from point to any segment of trajectory)
pub fn point_to_trajectory_simple<T: CoordSequence>(trajectory: &T, point: &T::Coord) -> f64
where
    T::Coord: AsCoord,
{
    let l_t = trajectory.len();

    if l_t < 2 {
        return f64::MAX;
    }

    let mut min_dist = f64::MAX;

    for i in 0..(l_t - 1) {
        let p1 = trajectory.get(i);
        let p2 = trajectory.get(i + 1);
        let d_start = euclidean_distance(point, &p1);
        let d_end = euclidean_distance(point, &p2);
        let seg_len = euclidean_distance(&p1, &p2);

        let d = point_to_segment(point, &p1, &p2, d_start, d_end, seg_len);
        min_dist = min_dist.min(d);
    }

    min_dist
}

/// Point to segment distance (simplified version without precomputed parameters)
///
/// Returns the minimum Euclidean distance from a point to a line segment.
/// This is a convenience function that computes all intermediate values internally,
/// unlike `point_to_segment` which requires precomputed distances and segment length.
///
/// Note: Uses threshold `t <= 0.00001` (matching the original traj-dist implementation)
/// to handle floating-point edge cases near segment endpoints.
#[inline]
pub fn point_to_segment_distance<C: AsCoord, D: AsCoord, E: AsCoord>(
    point: &C,
    seg_start: &D,
    seg_end: &E,
) -> f64 {
    let s1x = seg_start.x();
    let s1y = seg_start.y();
    let s2x = seg_end.x();
    let s2y = seg_end.y();

    if s1x == s2x && s1y == s2y {
        return euclidean_distance(point, seg_start);
    }

    let dx = s2x - s1x;
    let dy = s2y - s1y;
    let seg_len_sq = dx * dx + dy * dy;

    let u = projection_parameter(point, seg_start, dx, dy, seg_len_sq);

    if !(0.00001..=1.0).contains(&u) {
        // Closest point does not fall within the segment
        euclidean_distance(point, seg_start).min(euclidean_distance(point, seg_end))
    } else {
        let proj_x = s1x + u * dx;
        let proj_y = s1y + u * dy;
        let dpx = point.x() - proj_x;
        let dpy = point.y() - proj_y;
        let d2 = dpx * dpx + dpy * dpy;
        if d2.is_finite() {
            d2.sqrt()
        } else {
            dpx.hypot(dpy)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_euclidean_distance() {
        let p1: [f64; 2] = [0.0, 0.0];
        let p2: [f64; 2] = [3.0, 4.0];
        let dist = euclidean_distance(&p1, &p2);
        assert!((dist - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_point_to_segment() {
        let point: [f64; 2] = [0.0, 1.0];
        let seg_start: [f64; 2] = [0.0, 0.0];
        let seg_end: [f64; 2] = [2.0, 0.0];
        let d_start = 1.0;
        let d_end = 5.0;
        let seg_len = 2.0;

        let dist = point_to_segment(&point, &seg_start, &seg_end, d_start, d_end, seg_len);
        assert!((dist - 1.0).abs() < 1e-6);
    }
}

#[cfg(test)]
mod overflow_tests {
    use super::*;

    #[test]
    fn huge_coordinates_do_not_produce_nan_or_sentinel() {
        // Distinct points ~1e200 apart: the true distances are ~1e200 and
        // ~1.41e200, representable in f64. The naive squares overflow.
        let s = 1e200;
        let a = [0.0, 0.0];
        let b = [s, 0.0];
        let c = [0.0, s];
        assert!((euclidean_distance(&a, &b) - s).abs() < s * 1e-15);
        let d = euclidean_distance(&a, &c);
        assert!(d.is_finite() && (d - s).abs() < s * 1e-15);
        let d = euclidean_distance(&b, &c);
        assert!(d.is_finite() && (d - s * 2f64.sqrt()).abs() < s * 1e-15);

        // Projection onto a huge segment keeps a point in the middle:
        // distance from (5e199, 1.0) to the x-axis segment is 1.0, not NaN.
        let mid = [5e199, 1.0];
        let d = point_to_segment_distance(&mid, &a, &b);
        assert!(d.is_finite() && (d - 1.0).abs() < 1e-6, "got {d}");

        // Same through the projection helper.
        let proj = project_point_to_segment(&mid, &a, &b);
        assert!((proj.0 - 5e199).abs() < 5e199 * 1e-12 && proj.1 == 0.0);
    }

    #[test]
    fn identical_huge_trajectories_are_zero() {
        // Every vertex of a trajectory lies on the (identical) trajectory, so
        // the point-to-trajectory distance must be 0 at any scale; overflowed
        // squares used to leak NaN / f64::MAX sentinels into the aggregation.
        let s = 1e200;
        let traj = [[0.0, 0.0], [s, 0.0], [s, s]];
        for (i, point) in traj.iter().enumerate() {
            let d = point_to_trajectory_simple(&traj, point);
            assert!(d.is_finite(), "point {i}: got {d}");
            assert!(d < 1e-9 * s, "point {i}: got {d}, expected ~0");
        }
    }

    #[test]
    fn normal_values_stay_bit_exact() {
        let p1: [f64; 2] = [0.1, -0.2];
        let p2: [f64; 2] = [3.7, 4.9];
        assert_eq!(
            euclidean_distance(&p1, &p2),
            ((p2[0] - p1[0]) * (p2[0] - p1[0]) + (p2[1] - p1[1]) * (p2[1] - p1[1])).sqrt()
        );
    }

    #[test]
    fn coincident_endpoint_is_exact_zero() {
        // The kernel's own regression case. `seg_len` comes from `hypot`, so
        // `seg_len * seg_len` is 2.0000000000000004 for a unit 45 degree segment and
        // the endpoint's projection parameter lands on 0.9999999999999998: strictly
        // below 1.0, so the interior branch used to answer 3.1401849173675503e-16 for
        // a point that *is* the segment's end.
        let seg_start: [f64; 2] = [1.0, 1.0];
        let seg_end: [f64; 2] = [2.0, 2.0];
        for point in [seg_start, seg_end] {
            let d = point_to_segment(
                &point,
                &seg_start,
                &seg_end,
                euclidean_distance(&point, &seg_start),
                euclidean_distance(&point, &seg_end),
                euclidean_distance(&seg_start, &seg_end),
            );
            assert_eq!(d, 0.0, "coincident endpoint {point:?} was not exact");
        }
        // A NaN coordinate must not be treated as a coincidence.
        let nan = [f64::NAN, 1.0];
        assert!(
            point_to_segment(
                &nan,
                &seg_start,
                &seg_end,
                euclidean_distance(&nan, &seg_start),
                euclidean_distance(&nan, &seg_end),
                euclidean_distance(&seg_start, &seg_end),
            )
            .is_nan(),
            "the NaN policy must not route through the coincidence guard"
        );
    }

    #[test]
    fn identical_polyline_vertices_are_all_exact_zero() {
        // The shape whose `sspd(t, t)` measured 1.0467283057891835e-16 before the guard.
        let traj: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
        for point in &traj {
            assert_eq!(
                point_to_trajectory_simple(&traj, point),
                0.0,
                "vertex {point:?} of its own trajectory was not exact"
            );
        }
    }
}
