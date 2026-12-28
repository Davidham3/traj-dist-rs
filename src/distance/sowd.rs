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
//! - a singleton trajectory converts to a one-cell path;
//! - invalid coordinates are rejected by the checked boundary. Grid conversion
//!   is internal; all public operations take trajectories.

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

pub(crate) type CellPath = Vec<[i64; 2]>;

fn reserve_path(path: &mut CellPath, more: usize) -> Result<(), TrajDistError> {
    path.try_reserve(more)
        .map_err(|e| TrajDistError::InvalidMatrix(format!("cannot allocate SOWD cell path: {e}")))
}

#[inline]
fn push_cell(path: &mut CellPath, cell: [i64; 2]) -> Result<(), TrajDistError> {
    if path.len() == path.capacity() {
        reserve_path(path, 1)?;
    }
    path.push(cell);
    Ok(())
}

/// Geohash-aligned lattice shared by all trajectories of one grid conversion.
///
/// Mirrors `traj_dist.pydist.linecell.trajectory_set_grid`: the boundary arrays
/// start at the bottom-left cell's lower edge but step with the *top-right*
/// cell's half-widths (upstream rebinds the widths after decoding the top-right
/// hash — reproduced here for numerical parity).
#[derive(Debug, Clone)]
pub(crate) struct Lattice {
    lons_all: Boundaries,
    lats_all: Boundaries,
    /// Half-width of the top-right reference cell.
    dlat: f64,
    dlon: f64,
}

/// Virtual `arange`: keep exactly the original boundary values without
/// allocating an axis with up to 2^30 cells for a wide precision-12 lattice.
#[derive(Debug, Clone, Copy, Default)]
struct Boundaries {
    start: f64,
    step: f64,
    len: usize,
}

impl Boundaries {
    fn new(start: f64, stop: f64, step: f64) -> Self {
        let len = ((stop - start) / step).ceil().max(0.0) as usize;
        Self { start, step, len }
    }

    fn at(&self, i: usize) -> f64 {
        self.start + self.step * (i as f64)
    }

    fn partition_point(&self, mut before: impl FnMut(f64) -> bool) -> usize {
        let mut lo = 0;
        let mut hi = self.len;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if before(self.at(mid)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

fn last_lt(arr: &Boundaries, x: f64) -> usize {
    arr.partition_point(|b| b < x).saturating_sub(1)
}

fn first_gt(arr: &Boundaries, x: f64) -> usize {
    arr.partition_point(|b| b <= x)
        .min(arr.len.saturating_sub(1))
}

fn boundary_at(arr: &Boundaries, i: usize) -> f64 {
    if i < arr.len {
        arr.at(i)
    } else {
        f64::INFINITY
    }
}

#[derive(Clone, Copy)]
struct Extrema {
    min_lon: f64,
    min_lat: f64,
    max_lon: f64,
    max_lat: f64,
}

impl Extrema {
    fn new() -> Self {
        Self {
            min_lon: f64::INFINITY,
            min_lat: f64::INFINITY,
            max_lon: f64::NEG_INFINITY,
            max_lat: f64::NEG_INFINITY,
        }
    }

    #[inline]
    fn observe(&mut self, x: f64, y: f64) {
        self.min_lon = self.min_lon.min(x);
        self.min_lat = self.min_lat.min(y);
        self.max_lon = self.max_lon.max(x);
        self.max_lat = self.max_lat.max(y);
    }
}

impl Lattice {
    pub(crate) fn new_empty() -> Self {
        Self {
            lons_all: Boundaries::default(),
            lats_all: Boundaries::default(),
            dlat: 0.0,
            dlon: 0.0,
        }
    }

    /// Build the shared lattice for a set of trajectories, reproducing the
    /// upstream corner encoding: geohash both joint extrema at `precision`,
    /// take cell centers + half-widths from the decoded corners.
    fn from_trajectories<'a, T: CoordSequence + 'a>(
        trajs: impl IntoIterator<Item = &'a T>,
        precision: usize,
    ) -> Result<Self, TrajDistError> {
        let mut lattice = Self::new_empty();
        lattice.fill_from_trajectories(trajs, precision)?;
        Ok(lattice)
    }

    /// Recompute the lattice in place.
    fn fill_from_trajectories<'a, T: CoordSequence + 'a>(
        &mut self,
        trajs: impl IntoIterator<Item = &'a T>,
        precision: usize,
    ) -> Result<(), TrajDistError> {
        let mut extrema = Extrema::new();
        for traj in trajs {
            for i in 0..traj.len() {
                let p = traj.get(i);
                extrema.observe(p.x(), p.y());
            }
        }
        self.fill_from_extrema(extrema, precision)
    }

    /// Recompute the lattice in place from two independent coordinate
    /// sequence types without boxing or copying their points.
    fn fill_from_two<T: CoordSequence, U: CoordSequence>(
        &mut self,
        t1: &T,
        t2: &U,
        precision: usize,
    ) -> Result<(), TrajDistError> {
        let mut extrema = Extrema::new();
        for i in 0..t1.len() {
            let p = t1.get(i);
            extrema.observe(p.x(), p.y());
        }
        for i in 0..t2.len() {
            let p = t2.get(i);
            extrema.observe(p.x(), p.y());
        }
        self.fill_from_extrema(extrema, precision)
    }

    fn fill_from_extrema(
        &mut self,
        extrema: Extrema,
        precision: usize,
    ) -> Result<(), TrajDistError> {
        let (min_lon, min_lat, max_lon, max_lat) = (
            extrema.min_lon,
            extrema.min_lat,
            extrema.max_lon,
            extrema.max_lat,
        );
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
            TrajDistError::DataConversionError(format!("failed to decode bottom-left geohash: {e}"))
        })?;
        let (tre_center, dlon, dlat) = super::geohash::decode(tre_hash).map_err(|e| {
            TrajDistError::DataConversionError(format!("failed to decode top-right geohash: {e}"))
        })?;

        // Upstream: lats_all/lons_all start at the bottom-left cell's lower edge
        // but step with the top-right cell's widths (Python rebinds dlat/dlon).
        self.dlat = dlat;
        self.dlon = dlon;
        self.lats_all = Boundaries::new(ble_center.1 - dlat, tre_center.1 + 3.0 * dlat, 2.0 * dlat);
        self.lons_all = Boundaries::new(ble_center.0 - dlon, tre_center.0 + 3.0 * dlon, 2.0 * dlon);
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
        self.segment_lons_major_into(p_from, p_to, cell_start, &mut cell)
            .unwrap();
        cell
    }

    fn segment_lons_major_into(
        &self,
        p_from: (f64, f64),
        p_to: (f64, f64),
        cell_start: [i64; 2],
        cell: &mut Vec<[i64; 2]>,
    ) -> Result<(), TrajDistError> {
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

        let xs_count = le.saturating_sub(ls + 1);
        cell.clear();
        // At least one cell per major-axis crossing, plus the first cell.
        // Reserve this lower bound before rasterization; minor-axis steps can
        // grow the buffer fallibly without pessimistically doubling it.
        let min_cells = xs_count.saturating_add(1);
        if cell.capacity() < min_cells {
            reserve_path(cell, min_cells)?;
        }
        if !reverse {
            push_cell(cell, cell_start)?;
        } else {
            let sx = if step == 1 {
                cell_start[0] - nlons
            } else {
                cell_start[0] + nlons
            };
            push_cell(cell, [sx, cell_start[1] - nlats])?;
        }

        // Interior vertical boundaries in traversal order.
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
                push_cell(cell, [last[0] + step, last[1]])?;
            } else {
                push_cell(cell, [last[0], last[1] + 1])?;
                let moved = *cell.last().unwrap();
                push_cell(cell, [moved[0] + step, moved[1]])?;
                idx_lat += 1;
            }
        }
        if b.1 > boundary_at(&self.lats_all, lats_a + idx_lat + 1) {
            let last = *cell.last().unwrap();
            push_cell(cell, [last[0], last[1] + 1])?;
        }
        if reverse {
            cell.reverse();
        }
        Ok(())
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
        self.segment_lats_major_into(p_from, p_to, cell_start, &mut cell)
            .unwrap();
        cell
    }

    fn segment_lats_major_into(
        &self,
        p_from: (f64, f64),
        p_to: (f64, f64),
        cell_start: [i64; 2],
        cell: &mut Vec<[i64; 2]>,
    ) -> Result<(), TrajDistError> {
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

        let ys_count = lats_end.saturating_sub(lats_a + 1);
        cell.clear();
        // At least one cell per major-axis crossing, plus the first cell.
        // Reserve this lower bound before rasterization; minor-axis steps can
        // grow the buffer fallibly without pessimistically doubling it.
        let min_cells = ys_count.saturating_add(1);
        if cell.capacity() < min_cells {
            reserve_path(cell, min_cells)?;
        }
        if !reverse {
            push_cell(cell, cell_start)?;
        } else {
            let sy = if step == 1 {
                cell_start[1] - nlats
            } else {
                cell_start[1] + nlats
            };
            push_cell(cell, [cell_start[0] - nlons, sy])?;
        }

        // Interior horizontal boundaries in traversal order.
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
                push_cell(cell, [last[0], last[1] + step])?;
            } else {
                push_cell(cell, [last[0] + 1, last[1]])?;
                let moved = *cell.last().unwrap();
                push_cell(cell, [moved[0], moved[1] + step])?;
                idx_lon += 1;
            }
        }
        if b.0 > boundary_at(&self.lons_all, ls + idx_lon + 1) {
            let last = *cell.last().unwrap();
            push_cell(cell, [last[0] + 1, last[1]])?;
        }
        if reverse {
            cell.reverse();
        }
        Ok(())
    }

    /// Convert one trajectory to its cell path (path order kept, revisits
    /// count; the join cell between segments is deduplicated exactly once, as
    /// upstream does). A single-point trajectory yields its start cell —
    /// upstream raises `IndexError` there instead.
    #[cfg(test)]
    fn rasterize<T: CoordSequence>(&self, traj: &T) -> Result<CellPath, TrajDistError> {
        let mut cells = Vec::new();
        let mut segment = Vec::new();
        self.rasterize_into(traj, &mut cells, &mut segment)?;
        Ok(cells)
    }

    /// Append or fill `cells` with the trajectory's cell path, reusing
    /// `segment` as the per-segment traversal buffer.
    pub(crate) fn rasterize_into<T: CoordSequence>(
        &self,
        traj: &T,
        cells: &mut Vec<[i64; 2]>,
        segment: &mut Vec<[i64; 2]>,
    ) -> Result<(), TrajDistError> {
        // Each axis must enclose at least one cell. The lookup clamps
        // edge ties, so an empty axis would otherwise look like cell zero.
        if self.lons_all.len < 2 || self.lats_all.len < 2 {
            return Err(TrajDistError::InvalidMatrix(
                "SOWD lattice must enclose at least one cell on each axis".into(),
            ));
        }
        cells.clear();
        let n = traj.len();
        debug_assert!(n > 0);
        let p0 = traj.get(0);
        let mut cell_start = self.cell_of(p0.x(), p0.y());
        for seg in 0..n - 1 {
            let s = traj.get(seg);
            let e = traj.get(seg + 1);
            let from = (s.x(), s.y());
            let to = (e.x(), e.y());
            if (from.0 - to.0).abs() / self.dlon > (from.1 - to.1).abs() / self.dlat {
                self.segment_lons_major_into(from, to, cell_start, segment)?;
            } else {
                self.segment_lats_major_into(from, to, cell_start, segment)?;
            }
            let last_cell = *segment.last().unwrap();
            let slice = if !cells.is_empty() && segment[0] == *cells.last().unwrap() {
                &segment[1..]
            } else {
                &segment[..]
            };
            if cells.capacity() - cells.len() < slice.len() {
                reserve_path(cells, slice.len())?;
            }
            cells.extend_from_slice(slice);
            cell_start = last_cell;
        }
        // Upstream excludes the traversal's last cell from the body and
        // re-appends it here when distinct; extending with the full traversal
        // gives the same sequence, so only the single-point trajectory (no
        // segments at all, upstream IndexError) needs the extra push.
        if cells.is_empty() {
            push_cell(cells, cell_start)?;
        }
        Ok(())
    }
}

/// Rasterize a validated trajectory set onto one shared lattice.
pub(crate) fn trajectories_to_grid<'a, T: CoordSequence + 'a>(
    trajs: impl Iterator<Item = &'a T> + Clone,
    precision: usize,
) -> Result<Vec<CellPath>, TrajDistError> {
    let lattice = Lattice::from_trajectories(trajs.clone(), precision)?;
    let mut paths = Vec::new();
    let mut segment = Vec::new();
    for traj in trajs {
        paths.try_reserve(1).map_err(|e| {
            TrajDistError::InvalidMatrix(format!("cannot allocate SOWD cell path collection: {e}"))
        })?;
        let mut path = Vec::new();
        lattice.rasterize_into(traj, &mut path, &mut segment)?;
        paths.push(path);
    }
    Ok(paths)
}

/// One-way distance from cell path `from_cells` to cell path `to_cells`:
/// average, over each occurrence of `from_cells`, of the Euclidean distance in
/// cell-index space to the nearest occurrence of `to_cells`.
///
fn owd_grid(from_cells: &[[i64; 2]], to_cells: &[[i64; 2]]) -> f64 {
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
pub(crate) fn sowd_grid_cells(cells_1: &[[i64; 2]], cells_2: &[[i64; 2]]) -> f64 {
    (owd_grid(cells_1, cells_2) + owd_grid(cells_2, cells_1)) / 2.0
}

/// Rasterize a validated pair with independent coordinate sequence types.
pub(crate) fn sowd_pair_value_with_scratch<T: CoordSequence, U: CoordSequence>(
    t1: &T,
    t2: &U,
    precision: usize,
    scratch: &mut Scratch,
) -> Result<f64, TrajDistError> {
    let Scratch {
        sowd_lattice,
        sowd_cells_a,
        sowd_cells_b,
        sowd_segment,
        ..
    } = scratch;
    sowd_lattice.fill_from_two(t1, t2, precision)?;
    sowd_lattice.rasterize_into(t1, sowd_cells_a, sowd_segment)?;
    sowd_lattice.rasterize_into(t2, sowd_cells_b, sowd_segment)?;
    Ok(sowd_grid_cells(sowd_cells_a, sowd_cells_b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rasterizer_rejects_an_empty_lattice_axis() {
        for lattice in [
            Lattice {
                lons_all: Boundaries::default(),
                ..synthetic_lattice()
            },
            Lattice {
                lats_all: Boundaries::default(),
                ..synthetic_lattice()
            },
        ] {
            assert!(matches!(
                lattice.rasterize(&[[0.5, 0.5]]),
                Err(TrajDistError::InvalidMatrix(_))
            ));
        }
    }

    #[test]
    fn arange_matches_numpy_length_and_values() {
        // np.Boundaries::new(0.0, 1.0, 0.3).len() == 4
        let v = Boundaries::new(0.0, 1.0, 0.3);
        assert_eq!(v.len, 4);
        assert_eq!(v.at(3), 0.0 + 0.3 * 3.0);
        // Empty when start >= stop.
        assert_eq!(Boundaries::new(1.0, 1.0, 0.5).len, 0);
        assert_eq!(Boundaries::new(2.0, 1.0, 0.5).len, 0);
    }

    fn synthetic_lattice() -> Lattice {
        // 3x3 unit cells: boundaries 0..=3, half-widths 0.5.
        Lattice {
            lons_all: Boundaries::new(0.0, 4.0, 1.0),
            lats_all: Boundaries::new(0.0, 4.0, 1.0),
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
        let cells = lat.rasterize(&traj).unwrap();
        for w in cells.windows(2) {
            let d = (w[0][0] - w[1][0]).abs() + (w[0][1] - w[1][1]).abs();
            assert_eq!(d, 1, "cells {cells:?} not 4-connected at {w:?}");
        }
    }

    #[test]
    fn single_point_trajectory_grids_to_one_cell() {
        let t = vec![[0.001, 0.001]];
        let other = vec![[0.002, 0.002], [0.05, 0.05]];
        let paths = trajectories_to_grid([&t, &other].into_iter(), 5).unwrap();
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
    fn precision_bounds() {
        assert!(check_precision(0).is_err());
        assert!(check_precision(12).is_ok());
        assert!(check_precision(13).is_err());
    }
}

#[cfg(test)]
mod golden;
