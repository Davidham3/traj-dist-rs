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
//! until adjacent doubles meet, returning the accepting end. The result is
//! the smallest double the predicate accepts, hence within a few ulp
//! (~1e-15 relative, either direction) of the true optimum: the residual
//! uncertainty is the predicate's own rounding envelope around critical
//! values, not the bisection resolution.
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

use crate::distance::scratch::{Scratch, slice_resized};
use crate::traits::{AsCoord, CoordSequence};

/// Free-space interval of edge `p -> q` within distance `eps` of point `p0`,
/// as clamped parameter fractions `[lo, hi]` along the edge.
///
/// Solves `|P(t) - p0|^2 <= eps^2` directly in the squared domain (no
/// square roots, no line-slope special cases), which keeps the decision
/// boundary consistent with squared-distance comparisons elsewhere in the
/// predicate. The quadratic is solved in uniformly scaled coordinates
/// (`o`, `d` and `eps` divided by one power of two): the roots are scaling
/// invariants, power-of-two scaling is exact for normal values, and the
/// scaled magnitudes are O(1), so the discriminant `half^2 - aa*c`
/// (whose true magnitude is ~L^2 * eps^2) cannot overflow for legible
/// inputs — coordinates and `eps` up to ~1e308 all resolve correctly.
/// Degenerate (zero-length) edges reduce to the point case naturally.
/// Returns `None` when the free set is empty, including any NaN-contaminated
/// input (every guard fails closed).
fn free_interval(p0: (f64, f64), p: (f64, f64), q: (f64, f64), eps_sq: f64) -> Option<(f64, f64)> {
    // q(t) = |P(t) - p0|^2 - eps^2 with P(t) = p + t*(q - p); the linear
    // coefficient uses the edge start seen from the circle center (p - p0).
    let (ox, oy) = (p.0 - p0.0, p.1 - p0.1);
    let (dx, dy) = (q.0 - p.0, q.1 - p.1);
    if !(ox.is_finite() && oy.is_finite() && dx.is_finite() && dy.is_finite()) {
        return None;
    }
    if eps_sq == f64::INFINITY {
        // Finite geometry against an infinite leash: the whole edge is free.
        // (NaN eps_sq falls through and poisons the quadratic below, which
        // the discriminant guard then rejects: fail-closed is preserved.)
        return Some((0.0, 1.0));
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
    // Uniform power-of-two scaling: divide o, d by s and eps_sq by s^2 so
    // that the largest magnitude becomes O(1). Roots of aa t^2 + b t + c are
    // invariant under this transformation. s is exact (an exponent shift),
    // so no rounding is introduced for normal-range values; subnormal-scale
    // inputs (exponent field 0) keep the direct path.
    let e = eps_sq.sqrt();
    let max_abs = ox.abs().max(oy.abs()).max(dx.abs()).max(dy.abs()).max(e);
    let (ox, oy, dx, dy, eps_sq) = if max_abs > 0.0 && max_abs.is_finite() {
        let biased = (max_abs.to_bits() >> 52) & 0x7ff;
        if biased == 0 {
            (ox, oy, dx, dy, eps_sq)
        } else {
            let s = f64::from_bits(biased << 52);
            (
                ox / s,
                oy / s,
                dx / s,
                dy / s,
                // Two divisions: each is a power-of-two rescale, whereas
                // s * s would itself overflow for large s.
                eps_sq / s / s,
            )
        }
    } else {
        (ox, oy, dx, dy, eps_sq)
    };
    let aa = dx * dx + dy * dy;
    if aa == 0.0 {
        // The edge vanished at the working scale (length <= ~1e-162 of the
        // eps/offset magnitudes): treat it as the point it is numerically.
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
        // free set. Genuinely farther edges stay empty — the envelope is a
        // few times machine epsilon relative to the working scale.
        let min_sq = c - half * half / aa;
        // Rounding bound of min_sq itself: a few ulps of its two summed
        // magnitudes (the 4x covers the intermediate roundings of half*half,
        // half*half/aa and the subtraction). Anything looser fabricates
        // contacts just below a true critical value: e.g. the exact-10.0
        // counterexample was under-returned at 14 ulp with a 16x envelope.
        let tol = 4.0 * f64::EPSILON * (half * half / aa + c.abs() + eps_sq);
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
/// Edge inputs: negative or NaN `eps` reject; `eps = +infinity` accepts
/// whenever both curves have finite coordinates (every traversal fits).
/// Coordinates beyond ~1e150 magnitudes approach the squared-domain
/// overflow envelope described on [`frechet`].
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
/// Panics if either curve is empty. The public [`frechet`] short-circuits
/// empty inputs to the `f64::MAX` sentinel before calling; one-point curves
/// are decided by the point-vs-curve rule (every curve point within `eps`).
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
        a.len() >= 1 && b.len() >= 1,
        "frechet decision requires at least 1 point per curve"
    );
    if eps < 0.0 {
        return false;
    }
    let mut scratch = Scratch::new();
    let Scratch {
        frechet_a,
        frechet_b,
        frechet_h,
        frechet_v,
        frechet_rr_a,
        frechet_rr_b,
        ..
    } = &mut scratch;
    fill_points_into(a, frechet_a);
    fill_points_into(b, frechet_b);
    let pa = frechet_a.as_slice();
    let pb = frechet_b.as_slice();
    if pa.len() == 1 || pb.len() == 1 {
        return single_point_at_most(pa, pb, eps);
    }
    let (n, m) = (pa.len(), pb.len());
    let h = slice_resized(frechet_h, (n - 1) * m, None);
    let v = slice_resized(frechet_v, n * (m - 1), None);
    let rr_a = slice_resized(frechet_rr_a, m - 1, None);
    let rr_b = slice_resized(frechet_rr_b, m - 1, None);
    decide_sq(pa, pb, eps * eps, h, v, rr_a, rr_b)
}

/// Decision for a degenerate one-point curve: a person standing still at
/// `pt` can dog-walk the whole curve within `eps` iff every curve point is
/// within `eps`. The distance function along an edge is convex, so checking
/// the vertices suffices. Compared with [`frechet`]'s hypot formula (never
/// squaring), this stays exact across the whole f64 range; non-finite
/// coordinates always reject (fail-closed).
fn single_point_at_most(pa: &[[f64; 2]], pb: &[[f64; 2]], eps: f64) -> bool {
    let (pt, curve) = if pa.len() == 1 { (pa, pb) } else { (pb, pa) };
    let (px, py) = (pt[0][0], pt[0][1]);
    curve
        .iter()
        .all(|v| (v[0] - px).hypot(v[1] - py).is_finite() && (v[0] - px).hypot(v[1] - py) <= eps)
}

/// Materialize a coordinate sequence into flat 2D points in reusable storage.
fn fill_points_into<T: CoordSequence>(t: &T, out: &mut Vec<[f64; 2]>)
where
    T::Coord: AsCoord,
{
    out.clear();
    out.reserve(t.len());
    for i in 0..t.len() {
        let c = t.get(i);
        out.push([c.x(), c.y()]);
    }
}

/// Squared-domain decision core: `true` iff the Fréchet distance is at most
/// `sqrt(eps_sq)`. Taking the bound pre-squared lets [`frechet`] drive the
/// bisection without any sqrt round-trip inside the predicate.
fn decide_sq<'a>(
    a: &[[f64; 2]],
    b: &[[f64; 2]],
    eps_sq: f64,
    h: &mut [Option<(f64, f64)>],
    v: &mut [Option<(f64, f64)>],
    mut rr_above: &'a mut [Option<(f64, f64)>],
    mut rr_cur: &'a mut [Option<(f64, f64)>],
) -> bool {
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
    rr_above.fill(None);
    rr_cur.fill(None);
    let mut target_entered = false;
    for i in 0..n - 1 {
        let mut rb_rolling: Option<(f64, f64)> = None;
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
        std::mem::swap(&mut rr_above, &mut rr_cur);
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
/// [`is_frechet_distance_at_most`] over `eps` until adjacent doubles meet
/// and returns the accepting end `hi`:
///
/// - the predicate accepts at `hi`, i.e. `hi` is realized by an explicit
///   monotone traversal, so `hi` is an upper bound (up to predicate rounding);
/// - `lo` starts at the endpoint lower bound `max(d(t1[0], t2[0]),
///   d(t1[last], t2[last]))` and only ever moves to a value the predicate
///   rejected. Note that the *seed* itself is never tested: when the optimum
///   coincides with the endpoint lower bound, the bracket closes against an
///   untested `lo`, so `hi` is the smallest *tested* accepting double rather
///   than provably the smallest accepting double. Measured consequence: for
///   about half of random pairs (measured 99/200), `is_frechet_distance_at_most`
///   also accepts
///   the double immediately below the returned value. The result is still
///   within a few ulp of the true distance either way — the seed is a valid
///   lower bound — but do not read "rejects at `lo`" out of this function.
///
/// Numerical envelope: all predicate arithmetic is scale-normalized, so
/// finite coordinates up to ~1e150 and `eps` up to ~1e154 are resolved
/// exactly (squared-domain arithmetic; `eps` beyond ~1.34e154 squares to
/// infinity and the predicate degrades to always-accept there).
///
/// Returns `f64::MAX` if either curve is empty (legacy sentinel), `NaN` if
/// any coordinate is NaN, `f64::INFINITY` for infinite coordinates that
/// admit no finite traversal. The empty-curve rule takes precedence: an
/// empty curve returns the sentinel without examining the other curve's
/// coordinates, so an empty curve paired with NaN coordinates returns
/// `f64::MAX`, not `NaN`. A one-point curve is measured exactly: the
/// distance to another curve is the farthest distance from that point to
/// the curve (the stationary endpoint must leash all of it).
pub fn frechet<T: CoordSequence>(traj1: &T, traj2: &T) -> f64
where
    T::Coord: AsCoord,
{
    let mut scratch = Scratch::new();
    frechet_with_scratch(traj1, traj2, &mut scratch)
}

pub(crate) fn frechet_with_scratch<T: CoordSequence>(
    traj1: &T,
    traj2: &T,
    scratch: &mut Scratch,
) -> f64
where
    T::Coord: AsCoord,
{
    let (p, q) = (traj1.len(), traj2.len());

    // An empty curve admits no traversal: legacy sentinel.
    if p == 0 || q == 0 {
        return f64::MAX;
    }

    let Scratch {
        frechet_a,
        frechet_b,
        frechet_h,
        frechet_v,
        frechet_rr_a,
        frechet_rr_b,
        ..
    } = scratch;
    fill_points_into(traj1, frechet_a);
    fill_points_into(traj2, frechet_b);
    let a: &[[f64; 2]] = frechet_a.as_slice();
    let b: &[[f64; 2]] = frechet_b.as_slice();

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

    // Degenerate one-point curve: the stationary endpoint must leash the
    // whole other curve, so the distance is the farthest point distance.
    // |p - curve(t)| is convex along each edge, hence vertices suffice.
    if p == 1 || q == 1 {
        let (pt, curve) = if p == 1 { (a, b) } else { (b, a) };
        let (px, py) = (pt[0][0], pt[0][1]);
        let mut farthest = 0.0f64;
        for v in curve.iter() {
            farthest = farthest.max((v[0] - px).hypot(v[1] - py));
        }
        return farthest;
    }

    let h = slice_resized(frechet_h, (p - 1) * q, None);
    let v = slice_resized(frechet_v, p * (q - 1), None);
    let rr_a = slice_resized(frechet_rr_a, q - 1, None);
    let rr_b = slice_resized(frechet_rr_b, q - 1, None);

    // A zero-radius traversal exists iff the curves coincide; return 0.0.
    if decide_sq(a, b, 0.0, &mut *h, &mut *v, &mut *rr_a, &mut *rr_b) {
        return 0.0;
    }

    // lo: endpoints must pair in every traversal.
    let endpoint_lb = {
        let d0 = (a[0][0] - b[0][0]).hypot(a[0][1] - b[0][1]);
        let d1 = (a[p - 1][0] - b[q - 1][0]).hypot(a[p - 1][1] - b[q - 1][1]);
        d0.max(d1)
    };
    // hi: at the largest vertex-vertex distance every cell corner is free,
    // hence every cell is fully free (the link function is convex, so its
    // maximum over a cell is attained at a corner) and the whole diagram is
    // traversable. hypot keeps this finite for coordinate magnitudes up to
    // ~1e308 (squared-difference overflow would fabricate an INFINITY bound).
    let mut hi = 0.0f64;
    for pa in a.iter() {
        for pb in b.iter() {
            let d = (pa[0] - pb[0]).hypot(pa[1] - pb[1]);
            hi = hi.max(d);
        }
    }
    let mut lo = endpoint_lb;
    let mut guard = 0;
    while !decide_sq(a, b, hi * hi, &mut *h, &mut *v, &mut *rr_a, &mut *rr_b) {
        hi *= 2.0;
        guard += 1;
        if !hi.is_finite() || guard > 64 {
            return f64::INFINITY;
        }
    }

    // Monotone bisection: accept shrinks from above, reject from below.
    // Converges to adjacent doubles, so the returned hi sits within a few
    // ulp of the smallest accepting double (mid is (lo + hi) / 2 rounded to
    // an intermediate double and only continues while strictly between).
    loop {
        let mid = lo + (hi - lo) / 2.0;
        if mid <= lo || mid >= hi {
            break;
        }
        if decide_sq(a, b, mid * mid, &mut *h, &mut *v, &mut *rr_a, &mut *rr_b) {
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
        assert_eq!(
            dist, 0.0,
            "Identical trajectories hit the zero-radius shortcut exactly"
        );
    }

    #[test]
    fn test_frechet_too_short() {
        // Empty curves hit the sentinel; one-point curves are exact: the
        // stationary point must leash the farthest vertex of the curve.
        let single: Vec<[f64; 2]> = vec![[0.0, 0.0]];
        let traj: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        assert_eq!(frechet(&single, &traj), (2.0f64).sqrt());
        assert_eq!(frechet(&traj, &single), (2.0f64).sqrt());
        let far: Vec<[f64; 2]> = vec![[0.0, 0.0]];
        assert_eq!(frechet(&single, &far), 0.0);

        let empty: Vec<[f64; 2]> = vec![];
        assert_eq!(frechet(&empty, &traj), f64::MAX);

        // Pinned contract: the empty-curve sentinel takes precedence over the
        // coordinate rules. An empty curve answers f64::MAX without examining
        // the other curve, so empty + NaN (or empty + Inf) is the sentinel,
        // not NaN. Documented in known_limitations.md as a carve-out from the
        // crate-wide "NaN dominates" policy; every other algorithm screens
        // for NaN first and answers NaN for this combination.
        let nan_traj: Vec<[f64; 2]> = vec![[f64::NAN, 1.0], [3.0, 4.0]];
        let inf_traj: Vec<[f64; 2]> = vec![[f64::INFINITY, 1.0], [3.0, 4.0]];
        assert_eq!(frechet(&empty, &nan_traj), f64::MAX);
        assert_eq!(frechet(&nan_traj, &empty), f64::MAX);
        assert_eq!(frechet(&empty, &inf_traj), f64::MAX);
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
    fn predicate_accepts_infinite_and_huge_eps() {
        let a: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 0.0]];
        let b: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        // A finite curve always admits a traversal under an infinite leash;
        // pre-scaling also keeps 1e154-scale eps (whose square is near the
        // f64 overflow edge) on the exact path.
        assert!(is_frechet_distance_at_most(&a, &b, 8.99e153));
        assert!(is_frechet_distance_at_most(&a, &b, 1e154));
        assert!(is_frechet_distance_at_most(&a, &b, f64::INFINITY));
    }

    #[test]
    fn predicate_fails_closed_on_nan_and_negative_eps() {
        let a: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 0.0]];
        let b: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        assert!(!is_frechet_distance_at_most(&a, &b, f64::NAN));
        assert!(!is_frechet_distance_at_most(&a, &b, -1.0));
        // NaN/inf coordinates never accept, not even under an infinite eps.
        let nb: Vec<[f64; 2]> = vec![[0.0, 0.0], [f64::NAN, 1.0]];
        assert!(!is_frechet_distance_at_most(&a, &nb, f64::INFINITY));
        let ib: Vec<[f64; 2]> = vec![[0.0, 0.0], [f64::INFINITY, 1.0]];
        assert!(!is_frechet_distance_at_most(&a, &ib, f64::INFINITY));
    }

    #[test]
    fn predicate_and_value_for_one_point_curves() {
        // Degenerate curve semantics: the stationary point must leash the
        // whole other curve; vertices bound the convex edge distance.
        let pt: Vec<[f64; 2]> = vec![[0.0, 0.0]];
        let curve: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 1.0]];
        assert_eq!(frechet(&pt, &curve), (2.0f64).sqrt());
        assert!(is_frechet_distance_at_most(&pt, &curve, (2.0f64).sqrt()));
        assert!(!is_frechet_distance_at_most(
            &pt,
            &curve,
            (2.0f64).sqrt() - 1e-12
        ));
        assert!(!is_frechet_distance_at_most(&pt, &curve, f64::NAN));
        assert!(is_frechet_distance_at_most(&pt, &curve, f64::INFINITY));
        let pt2: Vec<[f64; 2]> = vec![[3.0, 4.0]];
        assert_eq!(frechet(&pt, &pt2), 5.0);
    }

    #[test]
    fn frechet_huge_coordinates() {
        // True dF = 1.0; before the scale-normalized quadratic the predicate's
        // discriminant overflowed from ~1e78 upward and frechet() returned
        // INFINITY for these finite curves.
        for scale in [1e77_f64, 1e78, 1e100, 1e200] {
            let a: Vec<[f64; 2]> = vec![[0.0, 0.0], [scale, 0.0]];
            let b: Vec<[f64; 2]> = vec![[0.0, 0.0], [scale, 1.0]];
            let d = frechet(&a, &b);
            assert!(
                (d - 1.0).abs() <= 4.0 * f64::EPSILON,
                "scale {}: expected 1.0, got {}",
                scale,
                d
            );
        }
    }

    #[test]
    fn frechet_subunit_relative_precision() {
        // O(1e-13)-scale curves: with the old absolute-floored bisection
        // tolerance the loop never iterated and returned 2e-13 (2x error).
        let a: Vec<[f64; 2]> = vec![[0.0, 0.0], [1e-13, 0.0]];
        let b: Vec<[f64; 2]> = vec![[0.0, 0.0], [2e-13, 0.0]];
        let d = frechet(&a, &b);
        let ulp = 1e-13_f64 * f64::EPSILON;
        assert!(
            (d - 1e-13).abs() <= 8.0 * ulp,
            "expected 1e-13 within 8 ulp, got {}",
            d
        );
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
        // The ulp bisection returns the smallest double the rounding-perturbed
        // predicate accepts, pinning the result within a few ulp (either side).
        let a: Vec<[f64; 2]> = vec![[0.0, 0.0], [10.0, 0.0]];
        let b: Vec<[f64; 2]> = vec![[0.0, 0.0], [5.0, 10.0], [10.0, 0.0]];
        assert!((frechet(&a, &b) - 10.0).abs() <= 1e-13);
        // The exact decision accepts at the critical value and rejects below it.
        assert!(is_frechet_distance_at_most(&a, &b, 10.0));
        assert!(!is_frechet_distance_at_most(&a, &b, 10.0 - 1e-6));
        // Parallel polylines: exact 1.0 (legacy: sqrt of an off-set value).
        let a: Vec<[f64; 2]> = vec![[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]];
        let b: Vec<[f64; 2]> = vec![[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0]];
        assert!((frechet(&a, &b) - 1.0).abs() <= 1e-14);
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
        // The closed-form truth carries more digits than f64 holds on purpose.
        #[allow(clippy::excessive_precision)]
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
        // The closed-form truth carries more digits than f64 holds on purpose.
        #[allow(clippy::excessive_precision)]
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
