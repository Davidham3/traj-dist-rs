//! SOWD (Symmetrized One-Way Distance) implementation.
//!
//! SOWD compares trajectories in a grid/cell representation rather than as
//! polylines, mirroring traj-dist's `sowd_grid`. Coordinates are first
//! rasterized onto a geohash-aligned lattice: every polyline segment is walked
//! cell by cell, producing a *path* of integer cell indices (a cell visited
//! twice contributes twice). The one-way distance `owd_grid(a, b)` is then the
//! average, over every cell occurrence of `a`, of the Euclidean distance in
//! cell-index space to the nearest cell of `b`; SOWD symmetrizes it:
//! `sowd(a, b) = (owd(a, b) + owd(b, a)) / 2`.
//!
//! Units and comparability caveats (inherited from the definition):
//! - the result is in **cell-index units**, not metres;
//! - it depends on `precision` and on latitude and is **not comparable across
//!   precisions**, nor with any of the polyline-space measures;
//! - the lattice is anchored at the geohash cell of the set's bottom-left
//!   extreme; away from that anchor the lattice only approximates the true
//!   per-cell geohash boundaries (same behaviour as traj-dist).
//!
//! Differences from traj-dist, all deliberate and documented in the dev-notes at
//! `../docs/dev-notes/sowd-semantics.md` (traj-dist-dev workspace root):
//! - the distance kernel implements the exact mean-of-min definition; upstream's
//!   incremental fast kernel equals it on every path the rasterizer can produce
//!   but returns `inf` on hand-supplied cell paths with consecutive duplicates;
//! - degenerate inputs follow this library's unified policy instead of upstream's
//!   crashes: any NaN coordinate → `NaN`, any infinite coordinate → `Infinity`,
//!   empty trajectory → `f64::MAX`, a single-point trajectory grills to a
//!   one-cell path instead of raising `IndexError`;
//! - finite coordinates outside the geohash domain (`|lat| > 90` or
//!   `|lon| > 180`) cannot be gridded and yield `NaN` (geohash2 clamps silently);
//! - there is no `converted=None` parameter: conversion is explicit at the call
//!   site (see [`sowd_grid`] vs [`trajectories_to_grid`] + [`sowd_grid_cells`]).

use crate::distance::base::nonfinite_value;
use crate::distance::scratch::Scratch;
use crate::err::TrajDistError;
use crate::traits::{AsCoord, CoordSequence};

/// Maximum geohash precision supported (both `geohash2` and the in-tree codec
/// stop at 12 characters).
pub const MAX_PRECISION: usize = 12;

/// Validate a geohash precision value (1..=12).
pub fn check_precision(precision: usize) -> Result<(), TrajDistError> {
    if (1..=MAX_PRECISION).contains(&precision) {
        Ok(())
    } else {
        Err(TrajDistError::InvalidParams(format!(
            "precision must be between 1 and {MAX_PRECISION}, got {precision}"
        )))
    }
}

/// Geohash-aligned lattice shared by all trajectories of one grid conversion.
///
/// Mirrors `traj_dist.pydist.linecell.trajectory_set_grid`: the boundary arrays
/// start at the bottom-left cell's lower edge but step with the *top-right*
/// cell's half-widths (upstream rebinds the widths after decoding the top-right
/// hash — reproduced here for numerical parity).
#[derive(Debug, Clone)]
pub(crate) struct Lattice {
    lons_all: Vec<f64>,
    lats_all: Vec<f64>,
    /// Half-width of the top-right reference cell.
    dlat: f64,
    dlon: f64,
}

/// Number of elements numpy's `arange(start, stop, step)` would produce
/// (step assumed positive and finite, as the upstream call sites guarantee).
fn arange_len(start: f64, stop: f64, step: f64) -> usize {
    let n = ((stop - start) / step).ceil();
    if !n.is_finite() || n <= 0.0 {
        0
    } else {
        n as usize
    }
}

/// Fill `out` with the same values numpy's `arange(start, stop, step)` produces.
fn arange_into(start: f64, stop: f64, step: f64, out: &mut Vec<f64>) {
    out.clear();
    let n = arange_len(start, stop, step);
    out.reserve(n);
    for k in 0..n {
        out.push(start + step * (k as f64));
    }
}

/// Build a `step`-spaced ascending array identical to numpy `arange`.
#[cfg(test)]
fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let mut out = Vec::new();
    arange_into(start, stop, step, &mut out);
    out
}

/// Last index whose boundary is strictly below `x` (upstream
/// `np.where(arr < x)[0][-1]`); clamps to 0 where upstream would raise
/// `IndexError` (exact outer-edge tie, unreachable for real GPS data).
fn last_lt(arr: &[f64], x: f64) -> usize {
    arr.iter().rposition(|&b| b < x).unwrap_or(0)
}

/// First index whose boundary is strictly above `x` (upstream
/// `np.where(arr > x)[0][0]`); clamps to the last index on an exact tie.
fn first_gt(arr: &[f64], x: f64) -> usize {
    match arr.iter().position(|&b| b > x) {
        Some(i) => i,
        None => arr.len() - 1,
    }
}

/// Boundary value `arr[i]` with out-of-range indices saturating to the array
/// ends (upstream would raise `IndexError` there; the port degrades instead).
fn boundary_at(arr: &[f64], i: usize) -> f64 {
    arr.get(i).copied().unwrap_or(f64::INFINITY)
}

impl Lattice {
    pub(crate) fn new_empty() -> Self {
        Self {
            lons_all: Vec::new(),
            lats_all: Vec::new(),
            dlat: 0.0,
            dlon: 0.0,
        }
    }

    pub(crate) fn release_capacity(&mut self) {
        self.lons_all = Vec::new();
        self.lats_all = Vec::new();
        self.dlat = 0.0;
        self.dlon = 0.0;
    }

    /// Build the shared lattice for a set of trajectories, reproducing the
    /// upstream corner encoding: geohash both joint extrema at `precision`,
    /// take cell centers + half-widths from the decoded corners.
    fn from_trajectories<T: CoordSequence>(
        trajs: &[&T],
        precision: usize,
    ) -> Result<Self, TrajDistError> {
        let mut lattice = Self::new_empty();
        lattice.fill_from_trajectories(trajs, precision)?;
        Ok(lattice)
    }

    /// Recompute the lattice in place, reusing its boundary arrays' capacity.
    pub(crate) fn fill_from_trajectories<T: CoordSequence>(
        &mut self,
        trajs: &[&T],
        precision: usize,
    ) -> Result<(), TrajDistError> {
        let mut min_lon = f64::INFINITY;
        let mut min_lat = f64::INFINITY;
        let mut max_lon = f64::NEG_INFINITY;
        let mut max_lat = f64::NEG_INFINITY;
        for traj in trajs {
            for i in 0..traj.len() {
                let p = traj.get(i);
                let (x, y) = (p.x(), p.y());
                if !x.is_finite() || !y.is_finite() {
                    // Callers short-circuit non-finite inputs before gridding.
                    return Err(TrajDistError::InvalidParams(
                        "non-finite coordinate in trajectory set".to_string(),
                    ));
                }
                min_lon = min_lon.min(x);
                min_lat = min_lat.min(y);
                max_lon = max_lon.max(x);
                max_lat = max_lat.max(y);
            }
        }
        if !min_lon.is_finite() {
            return Err(TrajDistError::InvalidParams(
                "trajectory set contains no points".to_string(),
            ));
        }

        let mut ble_buf = [0u8; 12];
        let ble_len = super::geohash::encode_into(min_lon, min_lat, precision, &mut ble_buf)
            .map_err(|e| {
                TrajDistError::InvalidParams(format!(
                    "coordinate ({min_lon}, {min_lat}) cannot be geohashed at precision {precision}: {e}"
                ))
            })?;
        let mut tre_buf = [0u8; 12];
        let tre_len = super::geohash::encode_into(max_lon, max_lat, precision, &mut tre_buf)
            .map_err(|e| {
                TrajDistError::InvalidParams(format!(
                    "coordinate ({max_lon}, {max_lat}) cannot be geohashed at precision {precision}: {e}"
                ))
            })?;

        let ble_hash =
            std::str::from_utf8(&ble_buf[..ble_len]).expect("geohash base32 alphabet is ASCII");
        let tre_hash =
            std::str::from_utf8(&tre_buf[..tre_len]).expect("geohash base32 alphabet is ASCII");
        let (ble_center, _, _) = super::geohash::decode(ble_hash).map_err(|e| {
            TrajDistError::DataConvertionError(format!("failed to decode bottom-left geohash: {e}"))
        })?;
        let (tre_center, dlon, dlat) = super::geohash::decode(tre_hash).map_err(|e| {
            TrajDistError::DataConvertionError(format!("failed to decode top-right geohash: {e}"))
        })?;

        // Upstream: lats_all/lons_all start at the bottom-left cell's lower edge
        // but step with the top-right cell's widths (Python rebinds dlat/dlon).
        self.dlat = dlat;
        self.dlon = dlon;
        arange_into(
            ble_center.1 - dlat,
            tre_center.1 + 3.0 * dlat,
            2.0 * dlat,
            &mut self.lats_all,
        );
        arange_into(
            ble_center.0 - dlon,
            tre_center.0 + 3.0 * dlon,
            2.0 * dlon,
            &mut self.lons_all,
        );
        Ok(())
    }

    /// Cell index `[x, y]` containing `(x_coord, y_coord)` — the upstream
    /// `(where(lons_all < lon)[-1], where(lats_all < lat)[-1])`.
    fn cell_of(&self, x_coord: f64, y_coord: f64) -> [i64; 2] {
        [
            last_lt(&self.lons_all, x_coord) as i64,
            last_lt(&self.lats_all, y_coord) as i64,
        ]
    }

    /// Rasterize a segment walking the dominant longitude axis
    /// (upstream `linecell_lons_bigger_step`, line-for-line).
    #[cfg(test)]
    fn segment_lons_major(
        &self,
        p_from: (f64, f64),
        p_to: (f64, f64),
        cell_start: [i64; 2],
    ) -> Vec<[i64; 2]> {
        let mut cell = Vec::new();
        self.segment_lons_major_into(p_from, p_to, cell_start, &mut cell);
        cell
    }

    fn segment_lons_major_into(
        &self,
        p_from: (f64, f64),
        p_to: (f64, f64),
        cell_start: [i64; 2],
        cell: &mut Vec<[i64; 2]>,
    ) {
        let (mut a, mut b) = (p_from, p_to);
        let reverse = b.1 < a.1;
        if reverse {
            std::mem::swap(&mut a, &mut b);
        }
        // latitudes: the traversal axis keeps y non-decreasing.
        let lats_a = last_lt(&self.lats_all, a.1);
        let lats_end = first_gt(&self.lats_all, b.1).max(lats_a + 1);
        let nlats = (lats_end - lats_a) as i64 - 1;
        // longitudes: monotone in one direction, recorded as a step sign.
        let (step, ls, le): (i64, usize, usize) = if a.0 < b.0 {
            (
                1,
                last_lt(&self.lons_all, a.0),
                first_gt(&self.lons_all, b.0),
            )
        } else {
            (
                -1,
                last_lt(&self.lons_all, b.0),
                first_gt(&self.lons_all, a.0),
            )
        };
        let le = le.max(ls + 1);
        let nlons = (le - ls) as i64 - 1;

        cell.clear();
        if !reverse {
            cell.push(cell_start);
        } else {
            let sx = if step == 1 {
                cell_start[0] - nlons
            } else {
                cell_start[0] + nlons
            };
            cell.push([sx, cell_start[1] - nlats]);
        }

        // Interior vertical boundaries in traversal order.
        let xs_count = le.saturating_sub(ls + 1);
        let mut idx_lat = 0usize; // index into the upstream lats slice
        for k in 0..xs_count {
            let ix = if step == 1 { ls + 1 + k } else { le - 1 - k };
            let bx = boundary_at(&self.lons_all, ix);
            // Intersection of the segment with the vertical line x = bx
            // (upstream computes it with Shapely; same arithmetic).
            let py = a.1 + (bx - a.0) * (b.1 - a.1) / (b.0 - a.0);
            let lat_next = boundary_at(&self.lats_all, lats_a + idx_lat + 1);
            let last = *cell.last().unwrap();
            if py < lat_next {
                cell.push([last[0] + step, last[1]]);
            } else {
                cell.push([last[0], last[1] + 1]);
                let moved = *cell.last().unwrap();
                cell.push([moved[0] + step, moved[1]]);
                idx_lat += 1;
            }
        }
        if b.1 > boundary_at(&self.lats_all, lats_a + idx_lat + 1) {
            let last = *cell.last().unwrap();
            cell.push([last[0], last[1] + 1]);
        }
        if reverse {
            cell.reverse();
        }
    }

    /// Rasterize a segment walking the dominant latitude axis
    /// (upstream `linecell_lats_bigger_step`, line-for-line).
    #[cfg(test)]
    fn segment_lats_major(
        &self,
        p_from: (f64, f64),
        p_to: (f64, f64),
        cell_start: [i64; 2],
    ) -> Vec<[i64; 2]> {
        let mut cell = Vec::new();
        self.segment_lats_major_into(p_from, p_to, cell_start, &mut cell);
        cell
    }

    fn segment_lats_major_into(
        &self,
        p_from: (f64, f64),
        p_to: (f64, f64),
        cell_start: [i64; 2],
        cell: &mut Vec<[i64; 2]>,
    ) {
        let (mut a, mut b) = (p_from, p_to);
        let reverse = b.0 < a.0;
        if reverse {
            std::mem::swap(&mut a, &mut b);
        }
        // longitudes: after the swap x is always non-decreasing (step +1).
        let ls = last_lt(&self.lons_all, a.0);
        let le = first_gt(&self.lons_all, b.0).max(ls + 1);
        let nlons = (le - ls) as i64 - 1;
        // latitudes: the traversal axis may rise or fall.
        let (step, lats_a, lats_end): (i64, usize, usize) = if a.1 < b.1 {
            (
                1,
                last_lt(&self.lats_all, a.1),
                first_gt(&self.lats_all, b.1),
            )
        } else {
            (
                -1,
                last_lt(&self.lats_all, b.1),
                first_gt(&self.lats_all, a.1),
            )
        };
        let lats_end = lats_end.max(lats_a + 1);
        let nlats = (lats_end - lats_a) as i64 - 1;

        cell.clear();
        if !reverse {
            cell.push(cell_start);
        } else {
            let sy = if step == 1 {
                cell_start[1] - nlats
            } else {
                cell_start[1] + nlats
            };
            cell.push([cell_start[0] - nlons, sy]);
        }

        // Interior horizontal boundaries in traversal order.
        let ys_count = lats_end.saturating_sub(lats_a + 1);
        let mut idx_lon = 0usize; // index into the upstream lons slice
        for k in 0..ys_count {
            let iy = if step == 1 {
                lats_a + 1 + k
            } else {
                lats_end - 1 - k
            };
            let by = boundary_at(&self.lats_all, iy);
            // Intersection of the segment with the horizontal line y = by.
            let px = a.0 + (by - a.1) * (b.0 - a.0) / (b.1 - a.1);
            let lon_next = boundary_at(&self.lons_all, ls + idx_lon + 1);
            let last = *cell.last().unwrap();
            if px < lon_next {
                cell.push([last[0], last[1] + step]);
            } else {
                cell.push([last[0] + 1, last[1]]);
                let moved = *cell.last().unwrap();
                cell.push([moved[0], moved[1] + step]);
                idx_lon += 1;
            }
        }
        if b.0 > boundary_at(&self.lons_all, ls + idx_lon + 1) {
            let last = *cell.last().unwrap();
            cell.push([last[0] + 1, last[1]]);
        }
        if reverse {
            cell.reverse();
        }
    }

    /// Convert one trajectory to its cell path (path order kept, revisits
    /// count; the join cell between segments is deduplicated exactly once, as
    /// upstream does). A single-point trajectory yields its start cell —
    /// upstream raises `IndexError` there instead.
    fn rasterize<T: CoordSequence>(&self, traj: &T) -> Vec<[i64; 2]> {
        let mut cells = Vec::new();
        let mut segment = Vec::new();
        self.rasterize_into(traj, &mut cells, &mut segment);
        cells
    }

    /// Append or fill `cells` with the trajectory's cell path, reusing
    /// `segment` as the per-segment traversal buffer.
    pub(crate) fn rasterize_into<T: CoordSequence>(
        &self,
        traj: &T,
        cells: &mut Vec<[i64; 2]>,
        segment: &mut Vec<[i64; 2]>,
    ) {
        cells.clear();
        let n = traj.len();
        if n == 0 {
            return;
        }
        let p0 = traj.get(0);
        let mut cell_start = self.cell_of(p0.x(), p0.y());
        for seg in 0..n - 1 {
            let s = traj.get(seg);
            let e = traj.get(seg + 1);
            let from = (s.x(), s.y());
            let to = (e.x(), e.y());
            if (from.0 - to.0).abs() / self.dlon > (from.1 - to.1).abs() / self.dlat {
                self.segment_lons_major_into(from, to, cell_start, segment);
            } else {
                self.segment_lats_major_into(from, to, cell_start, segment);
            }
            let last_cell = *segment.last().unwrap();
            let slice = if !cells.is_empty() && segment[0] == *cells.last().unwrap() {
                &segment[1..]
            } else {
                &segment[..]
            };
            cells.extend_from_slice(slice);
            cell_start = last_cell;
        }
        // Upstream excludes the traversal's last cell from the body and
        // re-appends it here when distinct; extending with the full traversal
        // gives the same sequence, so only the single-point trajectory (no
        // segments at all, upstream IndexError) needs the extra push.
        if cells.is_empty() {
            cells.push(cell_start);
        }
    }
}

/// Convert a set of trajectories onto one shared geohash-aligned lattice and
/// return their integer cell paths (the upstream `trajectory_set_grid`
/// equivalent, without the vertex flag column — it never enters the distance).
///
/// All trajectories share a lattice built from the joint extrema of the set —
/// the distances between them are only meaningful within one such call.
/// A per-pair conversion (`sowd_grid`) builds a lattice from the pair alone and
/// can produce different cell indices for the same two trajectories; the two
/// modes mirror upstream's `converted=True` batch flow vs `converted=False`
/// pairwise flow.
///
/// # Errors
///
/// Returns [`TrajDistError::InvalidParams`] when `precision` is outside
/// `1..=12`, when the set is empty, when a coordinate is non-finite, or when a
/// coordinate lies outside the geohash domain (`|lat| > 90` or `|lon| > 180`).
///
/// # Example
///
/// ```rust
/// use traj_dist_rs::distance::sowd::trajectories_to_grid;
///
/// let t1 = vec![[0.001, 0.001], [0.02, 0.011], [0.041, 0.001]];
/// let t2 = vec![[0.001, 0.006], [0.02, 0.016], [0.051, 0.006]];
/// let paths = trajectories_to_grid(&[&t1, &t2], 7).unwrap();
/// assert_eq!(paths[0][0], [0, 0]); // indices relative to the shared lattice
/// assert!(paths[0].len() > 1); // path order, revisits kept
/// ```
pub fn trajectories_to_grid<T: CoordSequence>(
    trajs: &[&T],
    precision: usize,
) -> Result<Vec<Vec<[i64; 2]>>, TrajDistError> {
    check_precision(precision)?;
    if trajs.is_empty() {
        return Err(TrajDistError::InvalidParams(
            "trajectory set is empty".to_string(),
        ));
    }
    let lattice = Lattice::from_trajectories(trajs, precision)?;
    Ok(trajs.iter().map(|t| lattice.rasterize(*t)).collect())
}

/// One-way distance from cell path `from_cells` to cell path `to_cells`:
/// average, over each occurrence of `from_cells`, of the Euclidean distance in
/// cell-index space to the nearest occurrence of `to_cells`.
///
/// If either path is empty the `f64::MAX` sentinel is returned; identical paths
/// give exactly `0.0`.
pub fn owd_grid(from_cells: &[[i64; 2]], to_cells: &[[i64; 2]]) -> f64 {
    if from_cells.is_empty() || to_cells.is_empty() {
        return f64::MAX;
    }
    let mut total = 0.0f64;
    for p in from_cells {
        let mut best = f64::INFINITY;
        for q in to_cells {
            let dx = (p[0] - q[0]) as f64;
            let dy = (p[1] - q[1]) as f64;
            best = best.min(dx.hypot(dy));
        }
        total += best;
    }
    total / from_cells.len() as f64
}

/// Symmetrized one-way distance between two cell paths:
/// `(owd_grid(a, b) + owd_grid(b, a)) / 2`.
pub fn sowd_grid_cells(cells_1: &[[i64; 2]], cells_2: &[[i64; 2]]) -> f64 {
    if cells_1.is_empty() || cells_2.is_empty() {
        return f64::MAX;
    }
    (owd_grid(cells_1, cells_2) + owd_grid(cells_2, cells_1)) / 2.0
}

/// Shared kernel for the pairwise and batch entry points: unified degenerate
/// policy first, then a per-pair lattice, then the exact symmetrized kernel.
pub(crate) fn sowd_pair_value<T: CoordSequence>(t1: &T, t2: &T, precision: usize) -> f64 {
    let mut scratch = Scratch::new();
    sowd_pair_value_with_scratch(t1, t2, precision, &mut scratch)
}

pub(crate) fn sowd_pair_value_with_scratch<T: CoordSequence>(
    t1: &T,
    t2: &T,
    precision: usize,
    scratch: &mut Scratch,
) -> f64 {
    // Uniform degenerate-input policy, evaluated before gridding so that a
    // NaN/Inf coordinate can never reach the geohash encoder.
    if let Some(v) = nonfinite_value(t1)
        .merge(nonfinite_value(t2))
        .short_circuit()
    {
        return v;
    }
    if t1.len() == 0 || t2.len() == 0 {
        return f64::MAX;
    }
    if check_precision(precision).is_err() {
        return f64::MAX;
    }
    let Scratch {
        sowd_lattice,
        sowd_cells_a,
        sowd_cells_b,
        sowd_segment,
        ..
    } = scratch;
    if sowd_lattice
        .fill_from_trajectories(&[t1, t2], precision)
        .is_err()
    {
        // Finite coordinates outside the geohash domain cannot be gridded.
        return f64::NAN;
    }
    sowd_lattice.rasterize_into(t1, sowd_cells_a, sowd_segment);
    sowd_lattice.rasterize_into(t2, sowd_cells_b, sowd_segment);
    sowd_grid_cells(sowd_cells_a, sowd_cells_b)
}

/// SOWD distance between two trajectories, converting them to a shared
/// per-pair cell lattice at `precision` (the upstream pairwise flow:
/// `sowd_grid(t1, t2, type_d="spherical", converted=False, precision=p)`).
///
/// Returns a [`DpResult`](crate::distance::DpResult)-free plain `f64`; the
/// value is in cell-index units (see the module docs). Degenerate inputs follow
/// the library-wide policy: NaN → NaN, infinite → `Infinity`, empty → `f64::MAX`,
/// out-of-geohash-domain finite coordinates → NaN.
///
/// # Example
///
/// ```rust
/// use traj_dist_rs::distance::sowd::sowd_grid;
///
/// let t1 = vec![[0.001, 0.001], [0.02, 0.011], [0.041, 0.001]];
/// let t2 = vec![[0.001, 0.006], [0.02, 0.016], [0.051, 0.006]];
/// let d = sowd_grid(&t1, &t2, 5);
/// assert!(d >= 0.0 || d.is_nan());
/// ```
pub fn sowd_grid<T: CoordSequence>(t1: &T, t2: &T, precision: usize) -> f64 {
    sowd_pair_value(t1, t2, precision)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arange_matches_numpy_length_and_values() {
        // np.arange(0.0, 1.0, 0.3).len() == 4
        let v = arange(0.0, 1.0, 0.3);
        assert_eq!(v.len(), 4);
        assert_eq!(v[3], 0.0 + 0.3 * 3.0);
        // Empty when start >= stop.
        assert_eq!(arange(1.0, 1.0, 0.5).len(), 0);
        assert_eq!(arange(2.0, 1.0, 0.5).len(), 0);
    }

    fn synthetic_lattice() -> Lattice {
        // 3x3 unit cells: boundaries 0..=3, half-widths 0.5.
        Lattice {
            lons_all: vec![0.0, 1.0, 2.0, 3.0],
            lats_all: vec![0.0, 1.0, 2.0, 3.0],
            dlat: 0.5,
            dlon: 0.5,
        }
    }

    #[test]
    fn lons_major_flat_segment() {
        let lat = synthetic_lattice();
        let cells = lat.segment_lons_major((0.1, 0.1), (2.9, 0.9), [0, 0]);
        assert_eq!(cells, vec![[0, 0], [1, 0], [2, 0]]);
    }

    #[test]
    fn lons_major_crossing_one_row() {
        let lat = synthetic_lattice();
        let cells = lat.segment_lons_major((0.1, 0.1), (2.9, 1.9), [0, 0]);
        assert_eq!(cells, vec![[0, 0], [1, 0], [1, 1], [2, 1]]);
    }

    #[test]
    fn lats_major_crossing_one_column() {
        let lat = synthetic_lattice();
        let cells = lat.segment_lats_major((0.1, 0.1), (1.9, 2.9), [0, 0]);
        assert_eq!(cells, vec![[0, 0], [0, 1], [1, 1], [1, 2]]);
    }

    #[test]
    fn rasterized_paths_are_4_connected() {
        let lat = synthetic_lattice();
        let traj = vec![[0.1, 0.1], [2.9, 1.9], [0.4, 2.6], [2.5, 0.5]];
        let cells = lat.rasterize(&traj);
        for w in cells.windows(2) {
            let d = (w[0][0] - w[1][0]).abs() + (w[0][1] - w[1][1]).abs();
            assert_eq!(d, 1, "cells {cells:?} not 4-connected at {w:?}");
        }
    }

    #[test]
    fn single_point_trajectory_grids_to_one_cell() {
        let t = vec![[0.001, 0.001]];
        let other = vec![[0.002, 0.002], [0.05, 0.05]];
        let paths = trajectories_to_grid(&[&t, &other], 5).unwrap();
        assert_eq!(paths[0].len(), 1);
    }

    #[test]
    fn owd_and_sowd_basic_properties() {
        let a = vec![[0, 0], [1, 0], [2, 0]];
        let b = vec![[3, 0], [4, 0]];
        assert_eq!(owd_grid(&a, &a), 0.0);
        assert_eq!(sowd_grid_cells(&a, &a), 0.0);
        assert_eq!(owd_grid(&a, &b), 2.0); // min dists 3, 2, 1 -> mean 2
        assert_eq!(owd_grid(&b, &a), 1.5); // min dists 1, 2 -> mean 1.5
        assert_eq!(sowd_grid_cells(&a, &b), 1.75);
        assert_eq!(sowd_grid_cells(&a, &b), sowd_grid_cells(&b, &a));
        // Sentinels on empty paths.
        assert_eq!(owd_grid(&a, &[]), f64::MAX);
        assert_eq!(sowd_grid_cells(&[], &a), f64::MAX);
    }

    #[test]
    fn exact_brut_fixes_upstream_inf_case() {
        // Upstream's fast kernel returns inf when the query path contains
        // consecutive duplicate cells; the exact definition stays finite.
        let dup = vec![[0, 0], [0, 0], [1, 0]];
        let other = vec![[3, 0], [3, 0], [3, 1]];
        assert_eq!(owd_grid(&dup, &other), 8.0 / 3.0); // 3, 2, 2 over n=3
    }

    #[test]
    fn degenerate_policy() {
        let nan = vec![[f64::NAN, 0.0], [1.0, 1.0]];
        let inf = vec![[f64::INFINITY, 0.0], [1.0, 1.0]];
        let ok = vec![[0.001, 0.001], [1.0, 1.0]];
        let empty: Vec<[f64; 2]> = vec![];
        assert!(sowd_grid(&nan, &ok, 5).is_nan());
        assert!(sowd_grid(&inf, &ok, 5).is_infinite());
        assert_eq!(sowd_grid(&empty, &ok, 5), f64::MAX);
        assert_eq!(sowd_grid(&ok, &ok, 5), 0.0);
    }

    #[test]
    fn out_of_domain_finite_coords_yield_nan() {
        let bad = vec![[0.0, 95.0], [1.0, 95.0]];
        let ok = vec![[0.001, 0.001], [1.0, 1.0]];
        assert!(sowd_grid(&bad, &ok, 5).is_nan());
        // But the direct converter surfaces the reason.
        assert!(trajectories_to_grid(&[&bad, &ok], 5).is_err());
    }

    #[test]
    fn precision_bounds() {
        assert!(check_precision(0).is_err());
        assert!(check_precision(12).is_ok());
        assert!(check_precision(13).is_err());
        let t = vec![[0.001, 0.001], [0.02, 0.011]];
        assert_eq!(sowd_grid(&t, &t, 0), f64::MAX); // invalid precision: unmeasurable
    }
}
