//! # Euclidean Distance Module
//!
//! This module provides Euclidean (Cartesian) distance calculations for 2D coordinates.
//!
//! ## Functions
//!
//! - `euclidean_distance`: Distance between two points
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

use crate::traits::{AsCoord, CoordSequence};

/// Euclidean distance between two points
///
/// Uses the standard Euclidean distance formula: √[(x₂-x₁)² + (y₂-y₁)²]
#[inline]
pub fn euclidean_distance<C: AsCoord, D: AsCoord>(p1: &C, p2: &D) -> f64 {
    let dx = p1.x() - p2.x();
    let dy = p1.y() - p2.y();
    if dx == 0.0 && dy == 0.0 {
        return 0.0;
    }
    let d2 = dx * dx + dy * dy;
    if d2.is_finite() && d2 >= f64::MIN_POSITIVE {
        d2.sqrt()
    } else {
        // Squared lengths overflow for large coordinates and underflow for
        // tiny separations (1e-200 squared is zero). `hypot` scales internally
        // and preserves both regimes.
        dx.hypot(dy)
    }
}

/// Projection parameter `t` of `point` onto the segment direction `(dx, dy)`,
/// normalised so that `t == 0` is `seg_start` and `t == 1` is `seg_end`.
///
/// The direct formula `(dot / l2)` loses `l2` when the squared segment length
/// underflows (subnormal or zero) and overflows to NaN/inf for huge
/// coordinates (both numerator and denominator exceed `f64::MAX`). The fast
/// path is therefore restricted to normal squared lengths. Otherwise finite
/// raw differences are scaled first (preserving huge common offsets and tiny
/// directions); if those differences overflow or their intermediate products
/// stay non-finite, the code falls back to scaling absolute coordinates before
/// subtracting. Ordinary inputs keep the original bit-exact result.
#[inline]
fn projection_parameter<C: AsCoord, D: AsCoord, E: AsCoord>(
    point: &C,
    seg_start: &D,
    seg_end: &E,
    dx: f64,
    dy: f64,
    l2: f64,
) -> f64 {
    let t = ((point.x() - seg_start.x()) * dx + (point.y() - seg_start.y()) * dy) / l2;
    if l2.is_finite() && l2 >= f64::MIN_POSITIVE && t.is_finite() {
        return t;
    }

    let (ax, ay) = (seg_start.x(), seg_start.y());
    let (bx, by) = (seg_end.x(), seg_end.y());
    let (px, py) = (point.x(), point.y());
    if !(ax.is_finite()
        && ay.is_finite()
        && bx.is_finite()
        && by.is_finite()
        && px.is_finite()
        && py.is_finite())
    {
        return t;
    }

    // Prefer the already computed differences when they are finite: scaling
    // absolute endpoints before subtracting loses low bits when both
    // endpoints share a huge common offset, and a huge perpendicular offset
    // can erase a tiny but representable segment direction.
    let p_dx = px - ax;
    let p_dy = py - ay;
    if dx.is_finite() && dy.is_finite() && p_dx.is_finite() && p_dy.is_finite() {
        let seg_scale = dx.abs().max(dy.abs());
        if seg_scale > 0.0 && seg_scale.is_finite() {
            let ux = dx / seg_scale;
            let uy = dy / seg_scale;
            let norm_sq = ux * ux + uy * uy;
            let dot = p_dx * ux + p_dy * uy;
            if dot.is_finite() {
                // Divide by the scale before norm_sq: rebuilding
                // `seg_scale * norm_sq` can overflow even when every input
                // and the resulting parameter are finite.
                let scaled = (dot / seg_scale) / norm_sq;
                if scaled.is_finite() {
                    return scaled;
                }
            }
            let probe_scale = p_dx.abs().max(p_dy.abs());
            if probe_scale > 0.0 && probe_scale.is_finite() {
                let qx = p_dx / probe_scale;
                let qy = p_dy / probe_scale;
                let qdot = qx * ux + qy * uy;
                if qdot == 0.0 {
                    return 0.0;
                }
                let scaled = (probe_scale / seg_scale) * (qdot / norm_sq);
                if !scaled.is_nan() {
                    return scaled;
                }
            }
        }
    }

    // Fallback for endpoint or probe differences that overflowed even though
    // all original coordinates are finite: normalize absolute coordinates
    // before subtracting.
    let seg_scale = ax.abs().max(ay.abs()).max(bx.abs()).max(by.abs());
    let (seg_dx, seg_dy) = if seg_scale > 0.0 {
        (
            bx / seg_scale - ax / seg_scale,
            by / seg_scale - ay / seg_scale,
        )
    } else {
        (0.0, 0.0)
    };
    let norm = seg_dx.hypot(seg_dy);
    if !norm.is_finite() || norm == 0.0 {
        return t;
    }
    let ux = seg_dx / norm;
    let uy = seg_dy / norm;

    // Preserve the direction even when the probe is astronomically larger
    // than the segment: scaling the probe separately keeps its displacement
    // finite, and `probe_scale / seg_scale` restores the original units.
    let probe_scale = ax.abs().max(ay.abs()).max(px.abs()).max(py.abs());
    if probe_scale == 0.0 {
        return 0.0;
    }
    let dot =
        (px / probe_scale - ax / probe_scale) * ux + (py / probe_scale - ay / probe_scale) * uy;
    if dot == 0.0 {
        return 0.0;
    }
    (probe_scale / seg_scale) * (dot / norm)
}

/// Interpolate between `start` and `end` without first forming `end - start`
/// when that difference would overflow. For ordinary finite differences this
/// keeps the original `start + t * (end - start)` bit-exact.
#[inline]
fn interpolate_segment(start: f64, end: f64, t: f64) -> f64 {
    let delta = end - start;
    if delta.is_finite() {
        start + t * delta
    } else {
        // `t` is in [0, 1] on every caller's interior path, and the endpoints
        // have opposite signs, so the convex combination cannot overflow.
        start * (1.0 - t) + end * t
    }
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
#[inline]
pub(crate) fn point_to_segment<C: AsCoord, D: AsCoord>(
    point: &C,
    seg_start: &D,
    seg_end: &D,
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

    let t = projection_parameter(point, seg_start, seg_end, dx, dy, seg_len * seg_len);

    if t <= 0.00001 || t >= 1.0 {
        // closest point does not fall within the line segment, take the shorter distance to an endpoint
        d_start.min(d_end)
    } else {
        // Intersecting point is on the line, use the formula
        let proj_x = interpolate_segment(seg_start.x(), seg_end.x(), t);
        let proj_y = interpolate_segment(seg_start.y(), seg_end.y(), t);
        let dx2 = point.x() - proj_x;
        let dy2 = point.y() - proj_y;
        let d2 = dx2 * dx2 + dy2 * dy2;
        if d2.is_finite() && d2 >= f64::MIN_POSITIVE {
            d2.sqrt()
        } else {
            // Fall back to hypot when the residual squared overflows or
            // underflows (e.g. a nonzero perpendicular offset of 1e-200).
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
pub fn project_point_to_segment<C: AsCoord, D: AsCoord, E: AsCoord>(
    point: &C,
    seg_start: &D,
    seg_end: &E,
) -> (f64, f64) {
    let dx = seg_end.x() - seg_start.x();
    let dy = seg_end.y() - seg_start.y();

    let l2 = dx * dx + dy * dy;

    if dx == 0.0 && dy == 0.0 {
        // Segment is degenerate (zero length), return the projected point itself
        // This matches the Python _line_map behavior: when the segment has no
        // direction, return p (the point being projected). Do not key this on
        // `l2 == 0`: squaring a nonzero tiny segment can underflow to zero.
        return (point.x(), point.y());
    }

    // Compute projection parameter t (stable for tiny and huge coordinates)
    let t = projection_parameter(point, seg_start, seg_end, dx, dy, l2);

    if t < 0.0 {
        // Projection falls before the segment, return start point
        (seg_start.x(), seg_start.y())
    } else if t > 1.0 {
        // Projection falls after the segment, return end point
        (seg_end.x(), seg_end.y())
    } else {
        // Projection falls within the segment, compute projected point
        let proj_x = interpolate_segment(seg_start.x(), seg_end.x(), t);
        let proj_y = interpolate_segment(seg_start.y(), seg_end.y(), t);
        (proj_x, proj_y)
    }
}

/// Point to trajectory distance (minimum distance from point to any segment of trajectory)
#[inline]
pub(crate) fn point_to_trajectory<T: CoordSequence, C: AsCoord>(
    point: &C,
    trajectory: &T,
    mdist_p: &[f64],
    t_dist: &[f64],
    l_t: usize,
) -> f64
where
    T::Coord: AsCoord,
{
    debug_assert!(l_t > 0);

    if l_t == 1 {
        // Single point trajectory: distance is the distance to that point
        return mdist_p[0];
    }

    let mut min_dist = f64::INFINITY;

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
#[cfg(test)]
pub(crate) fn point_to_trajectory_simple<T: CoordSequence>(trajectory: &T, point: &T::Coord) -> f64
where
    T::Coord: AsCoord,
{
    let l_t = trajectory.len();

    if l_t < 2 {
        return f64::MAX;
    }

    let mut min_dist = f64::INFINITY;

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
#[cfg(test)]
pub(crate) fn point_to_segment_distance<C: AsCoord, D: AsCoord, E: AsCoord>(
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

    let u = projection_parameter(point, seg_start, seg_end, dx, dy, seg_len_sq);

    if !(0.00001..=1.0).contains(&u) {
        // Closest point does not fall within the segment
        euclidean_distance(point, seg_start).min(euclidean_distance(point, seg_end))
    } else {
        let proj_x = interpolate_segment(s1x, s2x, u);
        let proj_y = interpolate_segment(s1y, s2y, u);
        let dpx = point.x() - proj_x;
        let dpy = point.y() - proj_y;
        let d2 = dpx * dpx + dpy * dpy;
        if d2.is_finite() && d2 >= f64::MIN_POSITIVE {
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
    fn tiny_interior_offset_is_not_treated_as_zero() {
        // The segment is 2 units long; the point is 1e-200 above its
        // midpoint. Squaring the residual underflows to zero, so the
        // interior branch must fall back to hypot like euclidean_distance.
        let point: [f64; 2] = [0.0, 1e-200];
        let seg_start: [f64; 2] = [-1.0, 0.0];
        let seg_end: [f64; 2] = [1.0, 0.0];
        let d = point_to_segment(
            &point,
            &seg_start,
            &seg_end,
            euclidean_distance(&point, &seg_start),
            euclidean_distance(&point, &seg_end),
            euclidean_distance(&seg_start, &seg_end),
        );
        assert!(d > 0.0 && (d - 1e-200).abs() < 1e-212, "got {d}");
    }

    #[test]
    fn subnormal_squared_length_still_projects_to_the_midpoint() {
        // The squared length is either subnormal or zero here, and the direct
        // numerator also underflows: the fast path must not accept it.
        let a = [0.0, 0.0];
        let b = [2e-162, 0.0];
        let p = [1e-162, 0.0];
        let proj = project_point_to_segment(&p, &a, &b);
        assert_eq!(proj, (1e-162, 0.0));
        assert_eq!(point_to_segment_distance(&p, &a, &b), 0.0);

        let s = 1e-200;
        let a = [0.0, 0.0];
        let b = [2.0 * s, 0.0];
        let p = [s, 0.0];
        assert_eq!(project_point_to_segment(&p, &a, &b), (s, 0.0));
        assert_eq!(point_to_segment_distance(&p, &a, &b), 0.0);
    }

    #[test]
    fn endpoint_difference_overflow_projects_stably() {
        // `1e308 - (-1e308)` overflows to infinity before any squaring, so
        // both `dx` and `seg_len` are non-finite even though the endpoints are
        // finite and the midpoint lies exactly on the segment.
        let a = [-1e308, 0.0];
        let b = [1e308, 0.0];
        let p = [0.0, 0.0];
        assert_eq!(project_point_to_segment(&p, &a, &b), (0.0, 0.0));
        assert_eq!(point_to_segment_distance(&p, &a, &b), 0.0);

        let offset = [0.0, 1e-200];
        let d = point_to_segment_distance(&offset, &a, &b);
        assert_eq!(d, 1e-200);
    }

    #[test]
    fn huge_common_offset_and_small_segment_direction_survive_projection() {
        // Huge common Y offset must not erase a representable tiny X segment.
        for y in [1e200, 8e123] {
            let a = [0.0, y];
            let b = [2e-200, y];
            let p = [1e-200, y];
            let proj = project_point_to_segment(&p, &a, &b);
            assert_eq!(proj, (p[0], y), "y={y}");
            assert_eq!(point_to_segment_distance(&p, &a, &b), 0.0, "y={y}");
            let d = point_to_segment(
                &p,
                &a,
                &b,
                euclidean_distance(&p, &a),
                euclidean_distance(&p, &b),
                euclidean_distance(&a, &b),
            );
            assert_eq!(d, 0.0, "y={y}");
        }
        // Finite raw differences at a huge scale must not be rescaled by
        // absolute endpoint magnitudes before subtraction.
        let a = [1e170, 0.0];
        let b = [1.0000000000000004e170, 0.0];
        let p = [1.0000000000000003e170, 0.0];
        let proj = project_point_to_segment(&p, &a, &b);
        assert_eq!(proj, (p[0], 0.0));
        assert_eq!(point_to_segment_distance(&p, &a, &b), 0.0);
    }

    #[test]
    fn huge_diagonal_midpoint_projects_without_overflowing_denominator() {
        let s = 1.5 * 2.0_f64.powi(1023);
        for (x, y) in [(1e308, 1e308), (s, 0.75 * s)] {
            let a = [0.0, 0.0];
            let b = [x, y];
            let p = [0.5 * x, 0.5 * y];
            let proj = project_point_to_segment(&p, &a, &b);
            assert_eq!(proj, (p[0], p[1]), "segment ({x}, {y})");
            assert_eq!(point_to_segment_distance(&p, &a, &b), 0.0);
            let d = point_to_segment(
                &p,
                &a,
                &b,
                euclidean_distance(&p, &a),
                euclidean_distance(&p, &b),
                euclidean_distance(&a, &b),
            );
            assert_eq!(d, 0.0, "segment ({x}, {y})");
            let t = projection_parameter(&p, &a, &b, x, y, x * x + y * y);
            assert_eq!(t, 0.5, "segment ({x}, {y})");
        }
    }

    #[test]
    fn huge_diagonal_overflowing_dot_still_projects() {
        let s = 1.25 * 2.0_f64.powi(1023);
        let a = [0.0, 0.0];
        let b = [s, s];
        let p = [0.875 * s, 0.875 * s];
        let t = projection_parameter(&p, &a, &b, s, s, s * s + s * s);
        assert_eq!(t, 0.875);
        assert_eq!(project_point_to_segment(&p, &a, &b), (p[0], p[1]));
        assert_eq!(point_to_segment_distance(&p, &a, &b), 0.0);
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
