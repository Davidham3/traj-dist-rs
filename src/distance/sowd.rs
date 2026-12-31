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

/// Sign of `orient2d(from, corner, to)`:
/// `(corner.x - from.x) * (to.y - from.y) - (corner.y - from.y) * (to.x - from.x)`.
///
/// The common case is decided by a rounded evaluation plus Shewchuk's
/// orientation error bound. When the rounded result is inside that bound (or
/// an operation underflowed/overflowed), the sign is recomputed exactly over
/// the binary values of the inputs, so exact collinear corners and one-ulp
/// near-corner cases are distinguished without an epsilon.
fn orient2d_sign(from: (f64, f64), corner: (f64, f64), to: (f64, f64)) -> Option<i8> {
    if !from.0.is_finite()
        || !from.1.is_finite()
        || !corner.0.is_finite()
        || !corner.1.is_finite()
        || !to.0.is_finite()
        || !to.1.is_finite()
    {
        return None;
    }
    let detleft = (corner.0 - from.0) * (to.1 - from.1);
    let detright = (corner.1 - from.1) * (to.0 - from.0);
    if !detleft.is_finite() || !detright.is_finite() {
        return orient2d_exact_sign(from, corner, to);
    }
    // These bounds are deliberately more conservative than Shewchuk's
    // ccwerrboundA (which uses eps = 2^-53) and include an absolute floor so
    // subnormal products always take the exact path.
    const ERRBOUND: f64 = (3.0 + 16.0 * f64::EPSILON) * f64::EPSILON;
    const ABS_FLOOR: f64 = 16.0 * f64::MIN_POSITIVE;
    let detsum = if detleft > 0.0 {
        if detright <= 0.0 {
            return Some(1);
        }
        detleft + detright
    } else if detleft < 0.0 {
        if detright >= 0.0 {
            return Some(-1);
        }
        -detleft - detright
    } else {
        return orient2d_exact_sign(from, corner, to);
    };
    let det = detleft - detright;
    if det.is_finite() && det.abs() > ERRBOUND * detsum + ABS_FLOOR {
        return Some(if det > 0.0 { 1 } else { -1 });
    }
    orient2d_exact_sign(from, corner, to)
}

/// Maximum limb count needed for the exact orientation determinant of any
/// finite `f64` coordinates: the exponent span of `f64` is 2098 bits, so a
/// coordinate difference needs at most 33 limbs and its product 66 limbs.
const EXACT_LIMBS: usize = 72;

#[derive(Clone, Copy)]
struct ExactInt {
    limbs: [u64; EXACT_LIMBS],
    len: usize,
    neg: bool,
}

impl ExactInt {
    fn zero() -> Self {
        Self {
            limbs: [0; EXACT_LIMBS],
            len: 0,
            neg: false,
        }
    }

    fn normalize(&mut self) {
        while self.len > 0 && self.limbs[self.len - 1] == 0 {
            self.len -= 1;
        }
        if self.len == 0 {
            self.neg = false;
        }
    }

    fn is_zero(&self) -> bool {
        self.len == 0
    }

    /// Exact binary value of a finite `f64`, scaled by `2^-e0`.
    fn from_f64_scaled(x: f64, e0: i32) -> Self {
        let bits = x.to_bits();
        let exp_bits = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (mantissa, exp) = if exp_bits == 0 {
            (frac, -1074)
        } else {
            (frac | (1u64 << 52), exp_bits - 1023 - 52)
        };
        if mantissa == 0 {
            return Self::zero();
        }
        let shift = (exp - e0) as usize;
        let word = shift / 64;
        let bit = shift % 64;
        let mut out = Self::zero();
        debug_assert!(word + 2 <= EXACT_LIMBS);
        out.limbs[word] = mantissa << bit;
        if bit != 0 {
            out.limbs[word + 1] = mantissa >> (64 - bit);
            out.len = word + 2;
        } else {
            out.len = word + 1;
        }
        out.neg = (bits >> 63) != 0;
        out.normalize();
        out
    }

    fn cmp_abs(&self, other: &Self) -> std::cmp::Ordering {
        if self.len != other.len {
            return self.len.cmp(&other.len);
        }
        for i in (0..self.len).rev() {
            match self.limbs[i].cmp(&other.limbs[i]) {
                std::cmp::Ordering::Equal => {}
                order => return order,
            }
        }
        std::cmp::Ordering::Equal
    }

    fn add_abs(&self, other: &Self) -> Self {
        let max_len = self.len.max(other.len);
        let mut out = Self::zero();
        let mut carry = 0u128;
        for i in 0..max_len {
            let a = if i < self.len { self.limbs[i] } else { 0 };
            let b = if i < other.len { other.limbs[i] } else { 0 };
            let sum = a as u128 + b as u128 + carry;
            if i < EXACT_LIMBS {
                out.limbs[i] = sum as u64;
            }
            carry = sum >> 64;
        }
        out.len = max_len;
        if carry != 0 {
            debug_assert!(max_len < EXACT_LIMBS);
            out.limbs[max_len] = carry as u64;
            out.len = max_len + 1;
        }
        out
    }

    fn sub_abs(&self, other: &Self) -> Self {
        debug_assert!(self.cmp_abs(other) != std::cmp::Ordering::Less);
        let mut out = Self::zero();
        let mut borrow = 0u64;
        for i in 0..self.len {
            let a = self.limbs[i];
            let b = if i < other.len { other.limbs[i] } else { 0 };
            let (d1, b1) = a.overflowing_sub(b);
            let (d2, b2) = d1.overflowing_sub(borrow);
            out.limbs[i] = d2;
            borrow = if b1 || b2 { 1 } else { 0 };
        }
        debug_assert_eq!(borrow, 0);
        out.len = self.len;
        out.normalize();
        out
    }

    fn add_signed(&self, other: &Self) -> Self {
        if self.is_zero() {
            return *other;
        }
        if other.is_zero() {
            return *self;
        }
        if self.neg == other.neg {
            let mut out = self.add_abs(other);
            out.neg = self.neg;
            out.normalize();
            return out;
        }
        match self.cmp_abs(other) {
            std::cmp::Ordering::Greater => {
                let mut out = self.sub_abs(other);
                out.neg = self.neg;
                out
            }
            std::cmp::Ordering::Less => {
                let mut out = other.sub_abs(self);
                out.neg = other.neg;
                out
            }
            std::cmp::Ordering::Equal => Self::zero(),
        }
    }

    fn sub_signed(&self, other: &Self) -> Self {
        let mut negated = *other;
        if !negated.is_zero() {
            negated.neg = !negated.neg;
        }
        self.add_signed(&negated)
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = Self::zero();
        for (i, &left) in self.limbs[..self.len].iter().enumerate() {
            let mut carry = 0u128;
            for (j, &right) in other.limbs[..other.len].iter().enumerate() {
                let k = i + j;
                debug_assert!(k < EXACT_LIMBS);
                let cur = out.limbs[k] as u128 + (left as u128) * (right as u128) + carry;
                out.limbs[k] = cur as u64;
                carry = cur >> 64;
            }
            let mut k = i + other.len;
            while carry != 0 {
                debug_assert!(k < EXACT_LIMBS);
                let cur = out.limbs[k] as u128 + carry;
                out.limbs[k] = cur as u64;
                carry = cur >> 64;
                k += 1;
            }
        }
        out.len = (self.len + other.len).min(EXACT_LIMBS);
        out.neg = self.neg != other.neg;
        out.normalize();
        out
    }
}

fn orient2d_exact_sign(from: (f64, f64), corner: (f64, f64), to: (f64, f64)) -> Option<i8> {
    let values = [from.0, from.1, corner.0, corner.1, to.0, to.1];
    for &value in &values {
        if !value.is_finite() {
            return None;
        }
    }
    let mut e0: Option<i32> = None;
    for &value in &values {
        if value == 0.0 {
            continue;
        }
        let bits = value.to_bits();
        let exp_bits = ((bits >> 52) & 0x7ff) as i32;
        let exp = if exp_bits == 0 {
            -1074
        } else {
            exp_bits - 1023 - 52
        };
        e0 = Some(match e0 {
            Some(current) => current.min(exp),
            None => exp,
        });
    }
    let Some(e0) = e0 else {
        return Some(0);
    };
    let fx = ExactInt::from_f64_scaled(from.0, e0);
    let fy = ExactInt::from_f64_scaled(from.1, e0);
    let gx = ExactInt::from_f64_scaled(corner.0, e0);
    let gy = ExactInt::from_f64_scaled(corner.1, e0);
    let tx = ExactInt::from_f64_scaled(to.0, e0);
    let ty = ExactInt::from_f64_scaled(to.1, e0);
    let p = gx.sub_signed(&fx);
    let q = ty.sub_signed(&fy);
    let r = gy.sub_signed(&fy);
    let s = tx.sub_signed(&fx);
    let det = p.mul(&q).sub_signed(&r.mul(&s));
    Some(if det.is_zero() {
        0
    } else if det.neg {
        -1
    } else {
        1
    })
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

    fn observe_trajectory<T: CoordSequence>(&mut self, traj: &T) {
        for i in 0..traj.len() {
            let p = traj.get(i);
            self.observe(p.x(), p.y());
        }
    }
}

impl Lattice {
    pub(crate) fn new_empty() -> Self {
        Self {
            lons_all: Boundaries::default(),
            lats_all: Boundaries::default(),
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
            extrema.observe_trajectory(traj);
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
        extrema.observe_trajectory(t1);
        extrema.observe_trajectory(t2);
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

    /// Rasterize a segment walk (retained test shim; both axes use the same
    /// start/end-cell traversal).
    #[cfg(test)]
    fn segment_lons_major(
        &self,
        p_from: (f64, f64),
        p_to: (f64, f64),
        _cell_start: [i64; 2],
    ) -> Vec<[i64; 2]> {
        let mut cell = Vec::new();
        self.rasterize_segment_into(p_from, p_to, &mut cell)
            .unwrap();
        cell
    }

    /// Rasterize a segment walk (retained test shim; both axes use the same
    /// start/end-cell traversal).
    #[cfg(test)]
    fn segment_lats_major(
        &self,
        p_from: (f64, f64),
        p_to: (f64, f64),
        _cell_start: [i64; 2],
    ) -> Vec<[i64; 2]> {
        let mut cell = Vec::new();
        self.rasterize_segment_into(p_from, p_to, &mut cell)
            .unwrap();
        cell
    }

    /// Walk exactly the cells between `cell_of(from)` and `cell_of(to)`.
    ///
    /// The canonical endpoint order makes the traversal independent of the
    /// argument direction, so reversing a segment reverses its cell path
    /// bit-for-bit. Both axes only move toward the target cell, which makes a
    /// grid-aligned segment stay on its row or column and guarantees
    /// `1 + |dx| + |dy|` 4-connected cells. At a corner the canonical order
    /// advances X before Y for positive slopes and Y before X for negative
    /// slopes; reversing the original direction reverses that order.
    fn rasterize_segment_into(
        &self,
        p_from: (f64, f64),
        p_to: (f64, f64),
        cell: &mut Vec<[i64; 2]>,
    ) -> Result<(), TrajDistError> {
        let (from, to, reversed) = if p_to.0 < p_from.0 || (p_to.0 == p_from.0 && p_to.1 < p_from.1)
        {
            (p_to, p_from, true)
        } else {
            (p_from, p_to, false)
        };
        let start = self.cell_of(from.0, from.1);
        let end = self.cell_of(to.0, to.1);
        let dx = to.0 - from.0;
        let dy = to.1 - from.1;
        let step_x = (end[0] - start[0]).signum();
        let step_y = (end[1] - start[1]).signum();
        let nx = (end[0] - start[0]).unsigned_abs();
        let ny = (end[1] - start[1]).unsigned_abs();
        let nx = usize::try_from(nx).map_err(|_| {
            TrajDistError::InvalidMatrix("SOWD cell path length does not fit in usize".into())
        })?;
        let ny = usize::try_from(ny).map_err(|_| {
            TrajDistError::InvalidMatrix("SOWD cell path length does not fit in usize".into())
        })?;
        let total = nx
            .checked_add(ny)
            .and_then(|steps| steps.checked_add(1))
            .ok_or_else(|| TrajDistError::InvalidMatrix("SOWD cell path length overflow".into()))?;
        cell.clear();
        reserve_path(cell, total)?;
        push_cell(cell, start)?;

        let mut current = start;
        for _ in 0..nx + ny {
            let need_x = current[0] != end[0];
            let need_y = current[1] != end[1];
            let take_x = match (need_x, need_y) {
                (true, false) => true,
                (false, true) => false,
                (true, true) => {
                    let ix = if step_x > 0 {
                        (current[0] + 1) as usize
                    } else {
                        current[0] as usize
                    };
                    let iy = if step_y > 0 {
                        (current[1] + 1) as usize
                    } else {
                        current[1] as usize
                    };
                    let gx = boundary_at(&self.lons_all, ix);
                    let gy = boundary_at(&self.lats_all, iy);
                    let sign = orient2d_sign(from, (gx, gy), to).unwrap_or_else(|| {
                        // Unreachable for finite coordinates; keep the old
                        // total-order fallback if a synthetic lattice ever
                        // produces a non-finite boundary.
                        let lhs = (gx - from.0).abs() * dy.abs();
                        let rhs = (gy - from.1).abs() * dx.abs();
                        match lhs.total_cmp(&rhs) {
                            std::cmp::Ordering::Less => -1,
                            std::cmp::Ordering::Greater => 1,
                            std::cmp::Ordering::Equal => 0,
                        }
                    });
                    // det = (gx - from.x) * dy - (gy - from.y) * dx.
                    // For dy > 0, lhs < rhs iff det < 0; for dy < 0 the
                    // comparison flips. Exact ties keep the canonical order:
                    // X first on positive slopes, Y first on negative slopes.
                    if dy > 0.0 { sign <= 0 } else { sign > 0 }
                }
                (false, false) => break,
            };
            if take_x {
                current[0] += step_x;
            } else {
                current[1] += step_y;
            }
            push_cell(cell, current)?;
        }
        if reversed {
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

    fn check_axes(&self) -> Result<(), TrajDistError> {
        // Each axis must enclose at least one cell. The lookup clamps
        // edge ties, so an empty axis would otherwise look like cell zero.
        if self.lons_all.len < 2 || self.lats_all.len < 2 {
            return Err(TrajDistError::InvalidMatrix(
                "SOWD lattice must enclose at least one cell on each axis".into(),
            ));
        }
        Ok(())
    }

    /// Append or fill `cells` with the trajectory's cell path, reusing
    /// `segment` as the per-segment traversal buffer.
    pub(crate) fn rasterize_into<T: CoordSequence>(
        &self,
        traj: &T,
        cells: &mut CellPath,
        segment: &mut CellPath,
    ) -> Result<(), TrajDistError> {
        self.check_axes()?;
        self.rasterize_with_valid_axes(traj, cells, segment)
    }

    fn rasterize_with_valid_axes<T: CoordSequence>(
        &self,
        traj: &T,
        cells: &mut CellPath,
        segment: &mut CellPath,
    ) -> Result<(), TrajDistError> {
        cells.clear();
        let n = traj.len();
        debug_assert!(n > 0);
        for seg in 0..n - 1 {
            let s = traj.get(seg);
            let e = traj.get(seg + 1);
            let from = (s.x(), s.y());
            let to = (e.x(), e.y());
            if from == to {
                // Consecutive duplicate points have no segment to walk;
                // dispatching them through interpolation would divide by
                // zero when the point lies on an internal lattice boundary.
                continue;
            }
            // Canonical half-open cell membership: each segment derives its
            // own start and end from its endpoints, so a vertex on an internal
            // boundary belongs to the lower cell rather than inheriting a
            // crossing from the previous segment.
            self.rasterize_segment_into(from, to, segment)?;
            let slice = if !cells.is_empty() && segment[0] == *cells.last().unwrap() {
                &segment[1..]
            } else {
                &segment[..]
            };
            if cells.capacity() - cells.len() < slice.len() {
                reserve_path(cells, slice.len())?;
            }
            cells.extend_from_slice(slice);
        }
        // Upstream excludes the traversal's last cell from the body and
        // re-appends it here when distinct; extending with the full traversal
        // gives the same sequence, so only the single-point trajectory (no
        // segments at all, upstream IndexError) needs the extra push.
        if cells.is_empty() {
            let p0 = traj.get(0);
            push_cell(cells, self.cell_of(p0.x(), p0.y()))?;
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

/// A preparation failure for the shared lattice or an individual input path.
#[derive(Debug)]
pub(crate) enum SowdGridError {
    Collection(TrajDistError),
    First { index: usize, source: TrajDistError },
    Second { index: usize, source: TrajDistError },
}

/// Rasterize two validated collections, in input order, onto one shared lattice.
pub(crate) fn trajectories_to_grid_two_sides<A: CoordSequence, B: CoordSequence>(
    first: &[A],
    second: &[B],
    precision: usize,
) -> Result<(Vec<CellPath>, Vec<CellPath>), SowdGridError> {
    let mut extrema = Extrema::new();
    for traj in first {
        extrema.observe_trajectory(traj);
    }
    for traj in second {
        extrema.observe_trajectory(traj);
    }
    let mut lattice = Lattice::new_empty();
    lattice
        .fill_from_extrema(extrema, precision)
        .map_err(SowdGridError::Collection)?;
    lattice.check_axes().map_err(SowdGridError::Collection)?;

    let mut first_paths = Vec::new();
    let mut second_paths = Vec::new();
    for (paths, len) in [
        (&mut first_paths, first.len()),
        (&mut second_paths, second.len()),
    ] {
        paths.try_reserve_exact(len).map_err(|e| {
            SowdGridError::Collection(TrajDistError::InvalidMatrix(format!(
                "cannot allocate SOWD cell path collection: {e}"
            )))
        })?;
    }

    let mut segment = Vec::new();
    rasterize_side(
        &lattice,
        first,
        &mut first_paths,
        &mut segment,
        |index, source| SowdGridError::First { index, source },
    )?;
    rasterize_side(
        &lattice,
        second,
        &mut second_paths,
        &mut segment,
        |index, source| SowdGridError::Second { index, source },
    )?;
    Ok((first_paths, second_paths))
}

fn rasterize_side<T: CoordSequence>(
    lattice: &Lattice,
    trajectories: &[T],
    paths: &mut Vec<CellPath>,
    segment: &mut CellPath,
    locate: impl Fn(usize, TrajDistError) -> SowdGridError,
) -> Result<(), SowdGridError> {
    for (index, trajectory) in trajectories.iter().enumerate() {
        let mut path = Vec::new();
        lattice
            .rasterize_with_valid_axes(trajectory, &mut path, segment)
            .map_err(|source| locate(index, source))?;
        paths.push(path);
    }
    Ok(())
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
            if best == 0.0 {
                break;
            }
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
    fn two_side_paths_match_legacy_shared_paths_in_order() {
        let first = [vec![[0.001, 0.001]], vec![[0.02, 0.011], [0.041, 0.001]]];
        let second = [vec![[0.001, 0.001]], vec![[0.12, 0.11], [-0.08, -0.04]]];
        let legacy = trajectories_to_grid(first.iter().chain(&second), 5).unwrap();
        let (left, right) = trajectories_to_grid_two_sides(&first, &second, 5).unwrap();
        assert_eq!(left, legacy[..first.len()]);
        assert_eq!(right, legacy[first.len()..]);
        assert_eq!(left[0].len(), 1);
        assert_eq!(left[0], right[0]);
    }

    #[test]
    fn two_side_missing_extrema_are_a_collection_error() {
        let empty: [[[f64; 2]; 1]; 0] = [];
        assert!(matches!(
            trajectories_to_grid_two_sides(&empty, &empty, 5),
            Err(SowdGridError::Collection(TrajDistError::InvalidParams(_)))
        ));
    }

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
    fn zero_length_segments_stay_in_start_cell() {
        let lat = synthetic_lattice();
        // y = 1.0 is an internal latitude boundary; a repeated point must not
        // enter the latitude interpolation branch and divide by zero.
        assert_eq!(
            lat.rasterize(&[[0.5, 1.0], [0.5, 1.0]]).unwrap(),
            vec![[0, 0]]
        );
        assert_eq!(
            lat.rasterize(&[[0.1, 0.1], [0.1, 0.1], [2.9, 0.9], [2.9, 0.9]])
                .unwrap(),
            vec![[0, 0], [1, 0], [2, 0]]
        );
    }

    #[test]
    fn collinear_vertex_on_boundary_matches_unsplit_path() {
        let lat = synthetic_lattice();
        let direct = lat.rasterize(&[[0.1, 0.5], [2.9, 0.5]]).unwrap();
        let split = lat
            .rasterize(&[[0.1, 0.5], [1.0, 0.5], [2.9, 0.5]])
            .unwrap();
        assert_eq!(direct, vec![[0, 0], [1, 0], [2, 0]]);
        assert_eq!(split, direct);
        assert_eq!(
            lat.rasterize(&[[2.9, 0.5], [1.0, 0.5], [0.1, 0.5]])
                .unwrap(),
            vec![[2, 0], [1, 0], [0, 0]]
        );
    }

    #[test]
    fn segments_on_internal_grid_lines_do_not_drift_off_axis() {
        let lat = synthetic_lattice();
        // Horizontal line exactly on latitude boundary y = 1.0.
        assert_eq!(
            lat.rasterize(&[[0.1, 1.0], [2.9, 1.0]]).unwrap(),
            vec![[0, 0], [1, 0], [2, 0]]
        );
        assert_eq!(
            lat.rasterize(&[[2.9, 1.0], [0.1, 1.0]]).unwrap(),
            vec![[2, 0], [1, 0], [0, 0]]
        );
        // Vertical line exactly on longitude boundary x = 1.0.
        assert_eq!(
            lat.rasterize(&[[1.0, 0.1], [1.0, 2.9]]).unwrap(),
            vec![[0, 0], [0, 1], [0, 2]]
        );
        assert_eq!(
            lat.rasterize(&[[1.0, 2.9], [1.0, 0.1]]).unwrap(),
            vec![[0, 2], [0, 1], [0, 0]]
        );
    }

    #[test]
    fn single_segment_rasterization_is_reversal_consistent() {
        let lat = synthetic_lattice();
        for points in [
            vec![[0.1, 0.5], [2.9, 0.5]],
            vec![[0.1, 1.0], [2.9, 1.0]],
            vec![[1.0, 0.1], [1.0, 2.9]],
            vec![[0.5, 0.5], [2.5, 2.5]],
            vec![[0.5, 0.5], [1.5, 1.5]],
            vec![[0.5, 0.5], [2.5, 1.0]],
            vec![[0.1, 0.1], [1.0, 2.9]],
        ] {
            let forward = lat.rasterize(&points).unwrap();
            let mut backward = lat
                .rasterize(&[points[1], points[0]].as_slice().to_vec())
                .unwrap();
            backward.reverse();
            assert_eq!(forward, backward, "segment {points:?}");
        }
    }

    #[test]
    fn corner_ties_use_reversible_order_and_match_split_segments() {
        let lat = synthetic_lattice();
        let cases = [
            ([0.5, 0.5], [1.5, 1.5], [[0, 0], [1, 0], [1, 1]]),
            ([1.5, 1.5], [0.5, 0.5], [[1, 1], [1, 0], [0, 0]]),
            ([0.5, 1.5], [1.5, 0.5], [[0, 1], [0, 0], [1, 0]]),
            ([1.5, 0.5], [0.5, 1.5], [[1, 0], [0, 0], [0, 1]]),
        ];
        for (from, to, expected) in cases {
            assert_eq!(lat.rasterize(&[from, to]).unwrap(), expected.to_vec());
        }
        for (from, to) in [([0.5, 1.5], [1.5, 0.5]), ([0.5, 0.5], [1.5, 1.5])] {
            let corner = [(from[0] + to[0]) / 2.0, (from[1] + to[1]) / 2.0];
            let direct = lat.rasterize(&[from, to]).unwrap();
            let split = lat.rasterize(&[from, corner, to]).unwrap();
            assert_eq!(direct, split, "from {from:?} to {to:?} via {corner:?}");
        }
    }

    #[test]
    fn non_binary_collinear_corner_matches_split_path_and_zero_sowd() {
        let direct = vec![[-0.1, -0.3], [0.4, 1.2]];
        let split = vec![[-0.1, -0.3], [0.0, 0.0], [0.4, 1.2]];
        let lattice = Lattice::from_trajectories([&direct, &split], 1).unwrap();
        let direct_path = lattice.rasterize(&direct).unwrap();
        let split_path = lattice.rasterize(&split).unwrap();
        assert_eq!(direct_path, split_path);
        let paths = trajectories_to_grid([&direct, &split].into_iter(), 1).unwrap();
        assert_eq!(sowd_grid_cells(&paths[0], &paths[1]), 0.0);
    }

    #[test]
    fn near_corner_one_ulp_offsets_are_not_ties_in_all_four_directions() {
        let lat = synthetic_lattice();
        let up = |x: f64| {
            assert!(x > 0.0 && x.is_finite());
            f64::from_bits(x.to_bits() + 1)
        };
        let down = |x: f64| {
            assert!(x > 0.0 && x.is_finite());
            f64::from_bits(x.to_bits() - 1)
        };
        let check = |from: [f64; 2],
                     to: [f64; 2],
                     shift_to_y: bool,
                     up_cells: &[[i64; 2]],
                     down_cells: &[[i64; 2]]| {
            let make = |y: f64| {
                if shift_to_y {
                    [from, [to[0], y]]
                } else {
                    [[from[0], y], to]
                }
            };
            let y = if shift_to_y { to[1] } else { from[1] };
            let path_up = lat.rasterize(&make(up(y))).unwrap();
            let path_down = lat.rasterize(&make(down(y))).unwrap();
            assert_eq!(path_up, up_cells, "from {from:?} to {to:?} up");
            assert_eq!(path_down, down_cells, "from {from:?} to {to:?} down");
            assert_ne!(path_up, path_down);
        };
        // Positive slope (NE): +ulp y is above the diagonal and crosses Y first.
        check(
            [0.5, 0.5],
            [1.5, 1.5],
            true,
            &[[0, 0], [0, 1], [1, 1]],
            &[[0, 0], [1, 0], [1, 1]],
        );
        // Positive slope (SW), reversed: the same corner read backwards.
        check(
            [1.5, 1.5],
            [0.5, 0.5],
            false,
            &[[1, 1], [0, 1], [0, 0]],
            &[[1, 1], [1, 0], [0, 0]],
        );
        // Negative slope (SE): +ulp y is above the diagonal and crosses X first.
        check(
            [0.5, 1.5],
            [1.5, 0.5],
            true,
            &[[0, 1], [1, 1], [1, 0]],
            &[[0, 1], [0, 0], [1, 0]],
        );
        // Negative slope (NW), reversed.
        check(
            [1.5, 0.5],
            [0.5, 1.5],
            false,
            &[[1, 0], [1, 1], [0, 1]],
            &[[1, 0], [0, 0], [0, 1]],
        );
    }

    #[test]
    fn decimal_collinear_corner_one_ulp_offsets_change_path() {
        let direct = vec![[-0.1, -0.3], [0.4, 1.2]];
        let split = vec![[-0.1, -0.3], [0.0, 0.0], [0.4, 1.2]];
        let lattice = Lattice::from_trajectories([&direct, &split], 1).unwrap();
        let tie_path = lattice.rasterize(&direct).unwrap();
        assert_eq!(tie_path, lattice.rasterize(&split).unwrap());
        let up = f64::from_bits((1.2f64).to_bits() + 1);
        let down = f64::from_bits((1.2f64).to_bits() - 1);
        let path_up = lattice.rasterize(&[[-0.1, -0.3], [0.4, up]]).unwrap();
        let path_down = lattice.rasterize(&[[-0.1, -0.3], [0.4, down]]).unwrap();
        assert_ne!(path_up, path_down);
        assert_eq!(path_down, tie_path);
        assert_ne!(path_up, tie_path);
        assert_eq!(orient2d_sign((-0.1, -0.3), (0.0, 0.0), (0.4, 1.2)), Some(0));
        assert_eq!(orient2d_sign((-0.1, -0.3), (0.0, 0.0), (0.4, up)), Some(1));
        assert_eq!(
            orient2d_sign((-0.1, -0.3), (0.0, 0.0), (0.4, down)),
            Some(-1)
        );
    }

    #[test]
    fn exact_orientation_handles_extreme_exponents_and_underflow() {
        let tiny = f64::from_bits(1);
        // The product of two minimum subnormals underflows in f64, but the
        // exact determinant is strictly negative.
        assert_eq!(
            orient2d_sign((tiny, 0.0), (0.0, 0.0), (0.0, tiny)),
            Some(-1)
        );
        assert_eq!(
            orient2d_exact_sign((tiny, 0.0), (0.0, 0.0), (0.0, tiny)),
            Some(-1)
        );
        // Opposite-exponent span across the full f64 range.
        assert_eq!(
            orient2d_sign((f64::MAX, tiny), (0.0, 0.0), (tiny, f64::MAX)),
            Some(-1)
        );
        assert_eq!(
            orient2d_sign((f64::NEG_INFINITY, -tiny), (0.0, 0.0), (0.0, 0.0)),
            None
        );
    }

    #[test]
    fn exact_orientation_matches_known_collinear_and_ulp_cases() {
        // Include exact collinear decimal triples and one-ulp perturbations of
        // both signs; the exact fallback must agree with rational arithmetic.
        for &(from, corner, to, expected) in &[
            ((-0.1, -0.3), (0.0, 0.0), (0.4, 1.2), 0),
            (
                (-0.1, -0.3),
                (0.0, 0.0),
                (0.4, f64::from_bits((1.2f64).to_bits() + 1)),
                1,
            ),
            (
                (-0.1, -0.3),
                (0.0, 0.0),
                (0.4, f64::from_bits((1.2f64).to_bits() - 1)),
                -1,
            ),
            ((0.125, 0.125), (0.5, 0.5), (0.875, 0.875), 0),
            (
                (0.125, 0.125),
                (0.5, 0.5),
                (0.875, f64::from_bits((0.875f64).to_bits() + 1)),
                1,
            ),
            (
                (0.125, 0.125),
                (0.5, 0.5),
                (0.875, f64::from_bits((0.875f64).to_bits() - 1)),
                -1,
            ),
        ] {
            assert_eq!(orient2d_sign(from, corner, to), Some(expected));
            assert_eq!(orient2d_exact_sign(from, corner, to), Some(expected));
        }
    }

    #[test]
    fn boundary_endpoints_and_real_revisits_keep_exact_paths() {
        let lat = synthetic_lattice();
        for (from, to, expected) in [
            ([0.5, 0.5], [1.0, 0.5], vec![[0, 0]]),
            ([1.0, 0.5], [1.5, 0.5], vec![[0, 0], [1, 0]]),
            ([1.5, 0.5], [1.0, 0.5], vec![[1, 0], [0, 0]]),
            ([1.0, 0.5], [0.5, 0.5], vec![[0, 0]]),
            ([0.5, 1.0], [2.5, 1.0], vec![[0, 0], [1, 0], [2, 0]]),
            ([1.0, 0.5], [1.0, 2.5], vec![[0, 0], [0, 1], [0, 2]]),
        ] {
            assert_eq!(lat.rasterize(&[from, to]).unwrap(), expected);
        }
        assert_eq!(
            lat.rasterize(&[[0.5, 0.5], [1.5, 0.5], [0.5, 0.5]])
                .unwrap(),
            vec![[0, 0], [1, 0], [0, 0]]
        );
    }

    #[test]
    fn small_grid_segments_satisfy_traversal_invariants() {
        let lat = synthetic_lattice();
        let coords = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0];
        for &ax in &coords {
            for &ay in &coords {
                for &bx in &coords {
                    for &by in &coords {
                        let from = [ax, ay];
                        let to = [bx, by];
                        let path = lat.rasterize(&[from, to]).unwrap();
                        let start = lat.cell_of(ax, ay);
                        let end = lat.cell_of(bx, by);
                        assert_eq!(path.first(), Some(&start), "{from:?} -> {to:?}");
                        assert_eq!(path.last(), Some(&end), "{from:?} -> {to:?}");
                        let nx = (end[0] - start[0]).unsigned_abs() as usize;
                        let ny = (end[1] - start[1]).unsigned_abs() as usize;
                        assert_eq!(path.len(), 1 + nx + ny, "{from:?} -> {to:?}");
                        for cell in &path {
                            assert!((0..=2).contains(&cell[0]) && (0..=2).contains(&cell[1]));
                        }
                        for pair in path.windows(2) {
                            let manhattan = (pair[0][0] - pair[1][0]).unsigned_abs()
                                + (pair[0][1] - pair[1][1]).unsigned_abs();
                            assert_eq!(manhattan, 1, "{from:?} -> {to:?}: {path:?}");
                        }
                        let mut backward = lat.rasterize(&[to, from]).unwrap();
                        backward.reverse();
                        assert_eq!(path, backward, "{from:?} <-> {to:?}");
                        let midpoint = [(ax + bx) / 2.0, (ay + by) / 2.0];
                        assert_eq!(
                            path,
                            lat.rasterize(&[from, midpoint, to]).unwrap(),
                            "{from:?} -> {to:?} split at {midpoint:?}"
                        );
                    }
                }
            }
        }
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
