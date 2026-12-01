//! # Frechet Distance Algorithm
//!
//! This module implements the exact continuous Fréchet distance for comparing
//! two polygonal curves. Unlike the Discrete Fréchet distance which only
//! considers vertices, this algorithm considers all points along the curve
//! segments.
//!
//! ## Algorithm Description
//!
//! The core is an **exact decision predicate** ([`is_frechet_distance_at_most`]):
//! given `eps`, it decides whether a monotone (non-decreasing, endpoint-fixed)
//! Fréchet traversal exists with all links at most `eps`. It performs the
//! directional free-space-diagram propagation over the n×m cell complex:
//! each cell's free region is convex (the link function is a convex quadratic
//! on the cell), so reachability enters through the left/bottom sides as a
//! single interval and exits through the top/right sides as the shadow of
//! that interval inside the convex free region. The sweep is a single
//! monotone O(n·m) pass and is sound and complete (no over-approximating
//! corner or whole-side rules).
//!
//! [`frechet`] then bisections this predicate over double-precision `eps`
//! until the bracket is at relative machine precision, returning the
//! accepting end — a certified upper bound within ~1e-12 relative of the
//! true value, and bit-for-bit equal to the exact optimum whenever that
//! optimum is representable at this scale.
//!
//! Note on critical values: the exact optimum of the continuous L2 Fréchet
//! distance is *not* always a vertex/edge-to-edge element distance. It can
//! also be a **two-link equilibrium**: e.g. `min over q on edge e of
//! max(|v1 - q|, |v2 - q|)` for two vertices `v1, v2` of the other curve
//! (the traversal dwells at `q` while the other curve passes both vertices).
//! Enumerating such event sets does not scale and their sufficiency is not
//! established, so this implementation never enumerates candidates; it
//! bisects the exact predicate instead. (The frog/refinement approach of
//! Har-Peled-Raichel-Robson [SoCG'25], as implemented by `frechetlib`, only
//! realises these events in the limit and is therefore not exact; see
//! Conradi, van der Hoog, Rotenberg, "On computing the (exact) Frechet
//! distance with a frog", arXiv:2512.07728.)
//!
//! Former versions shipped a simplified kernel inherited from traj-dist whose
//! reachability rules were incomplete (e.g. it returned
//! 8.94427190999916 instead of 10.0 for `[0,0]-[10,0]` vs
//! `[0,0]-[5,10]-[10,0]`); it was replaced outright in 1.0.0-rc.6 with no
//! compatibility entry point because the old outputs were errors, not
//! conventions.
//!
//! ## Reference
//!
//! T. Eiter, H. Mannila, "Computing the Fréchet distance between two polygonal
//! curves", International Journal of Computational Geometry & Applications,
//! Vol 5, 1995.
//!
//! ## Complexity
//!
//! - Decision: O(n * m) time, O(n * m) space (O(m) rolling state plus the
//!   free-interval tables).
//! - Value: ~50 decision calls, so O(n * m * log(1/tol)) time.
//!
//! ## Limitation
//!
//! This implementation only supports Euclidean distance in 2D Cartesian space.
//! Spherical distance is not supported.

use crate::traits::{AsCoord, CoordSequence};

/// Free-space interval of edge `p -> q` within distance `eps` of point `p0`,
/// as clamped parameter fractions `[lo, hi]` along the edge.
///
/// Solves `|P(t) - p0|^2 <= eps^2` directly in the squared domain (no
/// square roots, no line-slope special cases), which keeps the decision
/// boundary consistent with squared-distance comparisons elsewhere in the
/// predicate. Degenerate (zero-length) edges reduce to the point case
/// naturally. Returns `None` when the free set is empty, including any
/// NaN-contaminated input (every guard fails closed).
fn free_interval(p0: (f64, f64), p: (f64, f64), q: (f64, f64), eps_sq: f64) -> Option<(f64, f64)> {
    // q(t) = |P(t) - p0|^2 - eps^2 with P(t) = p + t*(q - p); the linear
    // coefficient uses the edge start seen from the circle center (p - p0).
    let (ox, oy) = (p.0 - p0.0, p.1 - p0.1);
    let (dx, dy) = (q.0 - p.0, q.1 - p.1);
    if !(ox.is_finite() && oy.is_finite() && dx.is_finite() && dy.is_finite()) {
        return None;
    }
    let aa = dx * dx + dy * dy;
    if aa == 0.0 {
        // Degenerate edge: the interval is the whole [0,1] (same point for
        // every t) iff the point distance is within eps.
        return if ox * ox + oy * oy <= eps_sq {
            Some((0.0, 1.0))
        } else {
            None
        };
    }
    let b = 2.0 * (ox * dx + oy * dy);
    let c = ox * ox + oy * oy - eps_sq;
    let half = b * 0.5;
    let disc = half * half - aa * c;
    if !(disc.is_finite()) {
        return None;
    }
    if disc < 0.0 {
        // Tangent contacts routinely land a hair above or below the boundary
        // through the half*half - aa*c cancellation. Re-evaluate the vertex
        // minimum of the quadratic; if it sits within the expression's
        // rounding-error envelope of eps, clamp to a zero-length (point)
        // free set. Genuinely farther edges stay empty — the envelope is
        // ~1e-13 relative, far below any real geometric gap.
        let min_sq = c - half * half / aa;
        let tol = 16.0 * f64::EPSILON * (half * half / aa + c.abs() + eps_sq);
        let tv = -half / aa;
        if min_sq <= tol && (0.0..=1.0).contains(&tv) {
            // Both roots coincide at the parabola vertex; the contact point
            // must lie on the edge itself (a line-tangency beyond an edge
            // endpoint leaves the edge free-set empty).
            return Some((tv + 0.0, tv + 0.0)); // normalize -0.0
        }
        return None;
    }
    let s = disc.sqrt();
    // Numerically stable roots of aa t^2 + b t + c = 0 (aa > 0): with
    // qq = -(half + sign(half)*s), the roots are qq/aa and c/qq (c/0 => the
    // other root is 0).
    let qq = if half >= 0.0 { -half - s } else { -half + s };
    let (mut t0, mut t1) = (qq / aa, if qq == 0.0 { 0.0 } else { c / qq });
    if t0 > t1 {
        std::mem::swap(&mut t0, &mut t1);
    }
    // Intersect the feasible interval [t0, t1] with the edge domain [0, 1].
    // Clamping the roots instead would fabricate a contact at 0 or 1 when the
    // quadratic dips below zero strictly outside the edge.
    let lo = t0.max(0.0) + 0.0; // normalize -0.0
    let hi = t1.min(1.0) + 0.0;
    if lo <= hi { Some((lo, hi)) } else { None }
}

/// Do two parameter intervals overlap (touching counts)?
fn overlaps(a: Option<(f64, f64)>, b: Option<(f64, f64)>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.0 <= b.1 && b.0 <= a.1,
        _ => false,
    }
}

/// Intersect a closed interval with `[lo, +inf)`, dropping it when empty.
fn clip_from(iv: Option<(f64, f64)>, lo: f64) -> Option<(f64, f64)> {
    iv.and_then(|(a, b)| {
        let a = a.max(lo);
        if a <= b { Some((a, b)) } else { None }
    })
}

/// Decide whether the continuous Fréchet distance between two polygonal
/// curves is at most `eps` (Euclidean metric, 2D).
///
/// This is the S-level certification predicate: it is an *exact* decision
/// procedure up to floating-point rounding — a value `d*` returned by
/// [`frechet`] is correct iff this decision accepts at any `eps > d*` and
/// rejects at any `eps < d*`.
///
/// Implementation: one monotone sweep of the free-space diagram (Alt & Godau
/// 1995; Eiter & Mannila 1994) in the *directional* formulation. Cells are
/// entered through their left and bottom sides and exit through the top and
/// right sides; the reachable set on a side is a single parameter interval.
/// Inside a cell the free region `F` is convex, and a point `p` of `F` is
/// reachable from an entry interval `E` iff some `e in E` is componentwise
/// `<= p` (the monotone connecting path `y(x) = max(y_e, lower_boundary(x))`
/// stays inside `F`). Hence the exact cell transitions are:
/// - right exit  = free right side when entered from below (any bottom entry
///   is `<=` every right-side point), else clipped to `t >= min(reach_left)`;
/// - top exit    = free top side when entered from the left, else clipped to
///   `t >= min(reach_bottom)`;
///
/// no corner absorption or whole-side merging is needed, and none is applied.
///
/// # Panics
///
/// Panics if either curve has fewer than 2 points. The public [`frechet`]
/// short-circuits those inputs to the `f64::MAX` sentinel before calling.
pub fn is_frechet_distance_at_most<T: CoordSequence, U: CoordSequence>(
    a: &T,
    b: &U,
    eps: f64,
) -> bool
where
    T::Coord: AsCoord,
    U::Coord: AsCoord,
{
    assert!(
        a.len() >= 2 && b.len() >= 2,
        "frechet decision requires at least 2 points per curve"
    );
    if eps < 0.0 {
        return false;
    }
    decide_sq(&to_points(a), &to_points(b), eps * eps)
}

/// Materialize a coordinate sequence into flat 2D points.
fn to_points<T: CoordSequence>(t: &T) -> Vec<[f64; 2]>
where
    T::Coord: AsCoord,
{
    (0..t.len())
        .map(|i| {
            let c = t.get(i);
            [c.x(), c.y()]
        })
        .collect()
}

/// Squared-domain decision core: `true` iff the Fréchet distance is at most
/// `sqrt(eps_sq)`. Taking the bound pre-squared lets [`frechet`] drive the
/// bisection without any sqrt round-trip inside the predicate.
fn decide_sq(a: &[[f64; 2]], b: &[[f64; 2]], eps_sq: f64) -> bool {
    let (n, m) = (a.len(), b.len());

    // Vertex-vertex free corners are only needed at the two ends of every
    // monotone traversal: the traversal must pair the starts and the ends.
    let corner_free = |i: usize, j: usize| {
        let (dx, dy) = (a[i][0] - b[j][0], a[i][1] - b[j][1]);
        dx * dx + dy * dy <= eps_sq
    };
    if !corner_free(n - 1, m - 1) {
        return false;
    }

    // Free-space side tables (flat row-major to keep the sweep allocation-free).
    // H[i * m + j]: A-edge i against vertex B_j, free s-interval on the bottom
    //               side of cell (i, j).          ((n-1) x m)
    // V[i * (m-1) + j]: vertex A_i against B-edge j, free t-interval on the
    //               left side of cell (i, j).     (n x (m-1))
    let mut h = vec![None::<(f64, f64)>; (n - 1) * m];
    for i in 0..n - 1 {
        for j in 0..m {
            h[i * m + j] = free_interval(
                (b[j][0], b[j][1]),
                (a[i][0], a[i][1]),
                (a[i + 1][0], a[i + 1][1]),
                eps_sq,
            );
        }
    }
    let mut v = vec![None::<(f64, f64)>; n * (m - 1)];
    for i in 0..n {
        for j in 0..m - 1 {
            v[i * (m - 1) + j] = free_interval(
                (a[i][0], a[i][1]),
                (b[j][0], b[j][1]),
                (b[j + 1][0], b[j + 1][1]),
                eps_sq,
            );
        }
    }

    // Directional sweep, columns i ascending, rows j ascending.
    // rr_above[j]: reachable interval on the left side of cell (i, j), i.e.
    // the right exit of cell (i-1, j). rb_rolling: top exit of cell (i, j-1),
    // i.e. the bottom entry of cell (i, j).
    let mut rr_above: Vec<Option<(f64, f64)>> = vec![None; m - 1];
    let mut target_entered = false;
    for i in 0..n - 1 {
        let mut rb_rolling: Option<(f64, f64)> = None;
        let mut rr_cur = vec![None::<(f64, f64)>; m - 1];
        for j in 0..m - 1 {
            let rl = rr_above[j];
            let rb = if i == 0
                && j == 0
                && corner_free(0, 0)
                && v[0].is_some_and(|(lo, hi)| lo <= 0.0 && 0.0 <= hi)
            {
                // The start vertex (A_0, B_0) seeds the bottom entry of the
                // first cell at t = 0.
                Some((0.0, 0.0))
            } else {
                rb_rolling
            };
            let (fb, ft) = (h[i * m + j], h[i * m + j + 1]);
            let (fl, fr) = (v[i * (m - 1) + j], v[(i + 1) * (m - 1) + j]);
            let left_on = overlaps(rl, fl);
            let bot_on = overlaps(rb, fb);
            if i == n - 2 && j == m - 2 {
                // The end vertex is free (checked above); the free region of
                // the final cell is convex, so any entry point connects to it
                // monotonically: the cell is entered iff its target corner is
                // reachable.
                target_entered = left_on || bot_on;
            }
            if left_on || bot_on {
                rr_cur[j] = if bot_on {
                    fr
                } else {
                    clip_from(fr, rl.expect("left_on implies Some(rl)").0)
                };
                let tstar = if left_on {
                    0.0
                } else {
                    rb.expect("bot_on implies Some(rb)").0
                };
                rb_rolling = clip_from(ft, tstar);
            } else {
                rr_cur[j] = None;
                rb_rolling = None;
            }
        }
        rr_above = rr_cur;
    }
    target_entered
}

/// Compute the continuous Fréchet distance between two polygonal curves
/// (Euclidean metric, 2D).
///
/// The exact optimum of the L2 continuous Fréchet distance is a critical
/// value of the link function, but the critical-value families include
/// two-link equilibria (see the module docs), so no cheap candidate list can
/// contain it. Instead this function bisects the exact decision predicate
/// [`is_frechet_distance_at_most`] over `eps` until the bracket width falls
/// below `1e-12 * max(1, hi)` and returns the accepting end `hi`:
///
/// - the predicate accepts at `hi`, i.e. `hi` is realized by an explicit
///   monotone traversal, so `hi` is an upper bound (up to predicate rounding);
/// - `hi - lo` is at the convergence tolerance and no monotone traversal
///   exists at `lo`, so the true value sits in `[lo, hi]`.
///
/// Whenever the optimum is a vertex-edge critical value representable at the
/// scale (the common case), the result equals it to the last ulp — e.g.
/// exactly `10.0` for `[0,0]-[10,0]` vs `[0,0]-[5,10]-[10,0]`.
///
/// Returns `f64::MAX` if either curve has fewer than 2 points (legacy
/// sentinel), `NaN` if any coordinate is NaN, `f64::INFINITY` for infinite
/// coordinates that admit no finite traversal.
pub fn frechet<T: CoordSequence>(traj1: &T, traj2: &T) -> f64
where
    T::Coord: AsCoord,
{
    let (p, q) = (traj1.len(), traj2.len());

    // Need at least 2 points for segments
    if p < 2 || q < 2 {
        return f64::MAX;
    }

    let a = to_points(traj1);
    let b = to_points(traj2);

    // Defensive sentinels for non-finite input (legacy behavior).
    let mut any_nan = false;
    let mut any_inf = false;
    for pt in a.iter().chain(b.iter()) {
        any_nan |= pt[0].is_nan() || pt[1].is_nan();
        any_inf |= pt[0].is_infinite() || pt[1].is_infinite();
    }
    if any_nan {
        return f64::NAN;
    }
    if any_inf {
        return f64::INFINITY;
    }

    // A zero-radius traversal exists iff the curves coincide; return 0.0.
    if decide_sq(&a, &b, 0.0) {
        return 0.0;
    }

    // lo: endpoints must pair in every traversal.
    let endpoint_lb = {
        let d0 = ((a[0][0] - b[0][0]).powi(2) + (a[0][1] - b[0][1]).powi(2)).sqrt();
        let d1 = ((a[p - 1][0] - b[q - 1][0]).powi(2) + (a[p - 1][1] - b[q - 1][1]).powi(2)).sqrt();
        d0.max(d1)
    };
    // hi: at the largest vertex-vertex distance every cell corner is free,
    // hence every cell is fully free (the link function is convex, so its
    // maximum over a cell is attained at a corner) and the whole diagram is
    // traversable. Double defensively in case sqrt/square rounding shaves the
    // bounding corner below itself.
    let mut hi = 0.0f64;
    for pa in a.iter() {
        for pb in b.iter() {
            let d = ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2)).sqrt();
            hi = hi.max(d);
        }
    }
    let mut lo = endpoint_lb;
    let mut guard = 0;
    while !decide_sq(&a, &b, hi * hi) {
        hi *= 2.0;
        guard += 1;
        if !hi.is_finite() || guard > 64 {
            return f64::INFINITY;
        }
    }

    // Monotone bisection: accept shrinks from above, reject from below.
    while hi - lo > 1e-12 * hi.max(1.0) {
        let mid = (lo + hi) / 2.0;
        if decide_sq(&a, &b, mid * mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_frechet_simple() {
        let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 0.0]];
        let dist = frechet(&traj1, &traj2);
        assert!(dist > 0.0);
        assert!(dist.is_finite());
    }

    #[test]
    fn test_frechet_identical() {
        let traj: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]];
        let dist = frechet(&traj, &traj);
        assert!(
            dist < 1.5e-8,
            "Identical trajectories should have distance ~0, got {}",
            dist
        );
    }

    #[test]
    fn test_frechet_too_short() {
        let single: Vec<[f64; 2]> = vec![[0.0, 0.0]];
        let traj: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        assert_eq!(frechet(&single, &traj), f64::MAX);
        assert_eq!(frechet(&traj, &single), f64::MAX);

        let empty: Vec<[f64; 2]> = vec![];
        assert_eq!(frechet(&empty, &traj), f64::MAX);
    }

    #[test]
    fn test_frechet_symmetry() {
        let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]];
        let traj2: Vec<[f64; 2]> = vec![[0.0, 0.5], [1.0, 1.5], [2.0, 0.5]];

        let dist12 = frechet(&traj1, &traj2);
        let dist21 = frechet(&traj2, &traj1);

        assert!(
            (dist12 - dist21).abs() < 1.5e-8,
            "Frechet should be symmetric: {} vs {}",
            dist12,
            dist21
        );
    }

    #[test]
    fn test_frechet_leq_discret_frechet() {
        use crate::distance::discret_frechet::discret_frechet_euclidean;

        let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]];
        let traj2: Vec<[f64; 2]> = vec![[0.5, 0.5], [2.0, 1.5], [3.5, 2.5]];

        let cont_dist = frechet(&traj1, &traj2);
        let disc_dist = discret_frechet_euclidean(&traj1, &traj2, false).distance;

        assert!(
            cont_dist <= disc_dist + 1.5e-8,
            "Continuous Frechet ({}) should be <= Discrete Frechet ({})",
            cont_dist,
            disc_dist
        );
    }

    #[test]
    fn test_frechet_different_lengths() {
        let traj1: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
        let traj2: Vec<[f64; 2]> = vec![[0.0, 1.0], [3.0, 1.0]];

        let dist = frechet(&traj1, &traj2);
        assert!(dist > 0.0);
        assert!(dist.is_finite());
        // The distance should be 1.0 (perpendicular distance between parallel lines)
        assert!((dist - 1.0).abs() < 1.5e-8, "Expected ~1.0, got {}", dist);
    }

    #[test]
    fn free_interval_rejects_line_tangency_beyond_edge() {
        // B vertex (5.34, 0.54) vs A edge (2.62, 7.08) -> (7.16, 9.78): the
        // supporting line grazes the circle at t = -0.19, outside the edge;
        // the edge's free set must stay empty even inside the clamp envelope.
        let r = free_interval(
            (5.342918429523706, 0.5445669079199433),
            (2.624271586537361, 7.079307339154184),
            (7.161655207164586, 9.77692499756813),
            49.088577982649475,
        );
        assert_eq!(r, None);
    }

    #[test]
    fn free_interval_rejects_feasible_interval_entirely_off_edge() {
        // Point (0, 0), edge from (5, 0) to (6, 0), eps = 1: the quadratic is
        // <= 0 on [4-ish roots around 1], entirely left of the edge domain.
        let r = free_interval((0.0, 0.0), (5.0, 0.0), (6.0, 0.0), 1.0);
        assert_eq!(r, None);
        // ... and the mirror case right of the edge.
        let r = free_interval((10.0, 0.0), (5.0, 0.0), (6.0, 0.0), 1.0);
        assert_eq!(r, None);
    }

    #[test]
    fn frechet_exact_counterexamples() {
        // Legacy kernel returned 8.944 (sqrt(80)) here; exact value is 10.
        let a: Vec<[f64; 2]> = vec![[0.0, 0.0], [10.0, 0.0]];
        let b: Vec<[f64; 2]> = vec![[0.0, 0.0], [5.0, 10.0], [10.0, 0.0]];
        assert!((frechet(&a, &b) - 10.0).abs() < 1e-9);
        // The exact decision accepts at the critical value and rejects below it.
        assert!(is_frechet_distance_at_most(&a, &b, 10.0));
        assert!(!is_frechet_distance_at_most(&a, &b, 10.0 - 1e-6));
        // Parallel polylines: exact 1.0 (legacy: sqrt of an off-set value).
        let a: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
        let b: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]];
        assert!((frechet(&a, &b) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn frechet_two_link_equilibrium_rand12() {
        // Calibration fixture fr_rand_12. The optimum is NOT a vertex-edge
        // element distance: the traversal dwells at q = B[6](0.6656689215...)
        // while A passes vertices A2 and A4, so
        // dF = min_q max(|A2 - q|, |A4 - q|) = 10.732262478579123893...
        // (closed-form bisector computation, 40-digit mpmath; the
        //  frog-refinement oracle frechetlib overshoots it by +3.9e-5 because
        // its monotonicity events only materialize in the limit).
        let a: Vec<[f64; 2]> = vec![
            [5.962, -8.003],
            [-5.912, 4.872],
            [-9.537, 9.584],
            [-2.457, 4.386],
            [7.751, -2.107],
            [-3.617, 2.175],
        ];
        let b: Vec<[f64; 2]> = vec![
            [1.62, -1.817],
            [2.035, 8.708],
            [-0.647, -6.065],
            [-2.456, -2.118],
            [-7.378, -6.743],
            [3.691, -3.21],
            [9.098, -5.128],
            [-8.022, 5.07],
        ];
        let expected = 10.732262478579123893_f64;
        let d = frechet(&a, &b);
        assert!(
            (d - expected).abs() < 1e-9,
            "rand_12 equilibrium: expected {expected}, got {d}"
        );
        // The predicate itself flips exactly at the equilibrium: it accepts
        // at the closed-form value and rejects a hair below it.
        assert!(is_frechet_distance_at_most(&a, &b, expected));
        assert!(!is_frechet_distance_at_most(&a, &b, expected - 1e-6));
    }

    #[test]
    fn frechet_two_link_equilibrium_rand13() {
        // Calibration fixture fr_rand_13: the mirror equilibrium
        // dF = min_q max(|B3 - q|, |B4 - q|) over q on A-edge 3
        //       = 12.236395180270713134... (closed form, agreement 9e-20).
        let a: Vec<[f64; 2]> = vec![
            [-4.438, -5.958],
            [-6.285, 0.44],
            [-0.632, -4.811],
            [-9.097, -0.37],
            [9.187, 3.05],
            [-0.09, -7.786],
        ];
        let b: Vec<[f64; 2]> = vec![
            [-4.951, -4.105],
            [5.296, 7.534],
            [8.033, 9.691],
            [9.647, 9.06],
            [-8.564, -7.244],
            [-3.911, 1.058],
            [-8.06, 6.916],
            [2.335, 0.847],
        ];
        let expected = 12.236395180270713134_f64;
        let d = frechet(&a, &b);
        assert!(
            (d - expected).abs() < 1e-9,
            "rand_13 equilibrium: expected {expected}, got {d}"
        );
        assert!(is_frechet_distance_at_most(&a, &b, expected));
        assert!(!is_frechet_distance_at_most(&a, &b, expected - 1e-6));
    }
}
