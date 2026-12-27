//! Reusable intermediate buffers for single-pair `Metric` computation.

use std::cell::Cell;
use std::marker::PhantomData;

use crate::distance::base::TrajectoryCalculator;
use crate::distance::distance_type::DistanceType;
use crate::distance::sowd::Lattice;
use crate::distance::spherical::SphericalTrajectoryCache;
use crate::traits::{AsCoord, CoordSequence};

/// Reusable scratch storage for [`Metric::distance_with_scratch`].
///
/// `Scratch` owns the temporary buffers used by the distance kernels (DP
/// rows, point tables, segment lengths, spherical caches). Pass it to
/// successive calls; buffers grow as needed and keep their high-water
/// capacity, while every call resets the logical contents it needs.
///
/// The caller never clears or sizes `Scratch`; call [`Scratch::shrink`] to
/// release retained capacity (for example at the end of a row loop).
///
/// `Scratch` is `Send` but not `Sync`: keep one per worker thread. [`Metric`]
/// itself stays `Sync` and can be shared freely.
///
/// ```
/// use traj_dist_rs::{DistanceAlgorithm, DistanceType, Metric, Scratch};
///
/// let metric = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean).unwrap();
/// let mut scratch = Scratch::new();
/// let a = vec![[0.0, 0.0], [1.0, 1.0]];
/// let b = vec![[0.0, 1.0], [1.0, 0.0]];
/// assert_eq!(
///     metric.distance_with_scratch(&mut scratch, &a, &b).unwrap(),
///     metric.distance(&a, &b).unwrap()
/// );
/// ```
///
/// ```compile_fail
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<traj_dist_rs::Scratch>();
/// ```
///
/// [`Metric`]: crate::Metric
/// [`Metric::distance_with_scratch`]: crate::Metric::distance_with_scratch
pub struct Scratch {
    pub(crate) dp_rows: Vec<f64>,
    pub(crate) lcss_rows: Vec<usize>,
    pub(crate) gap0: Vec<f64>,
    pub(crate) gap1: Vec<f64>,
    pub(crate) table_a: Vec<f64>,
    pub(crate) table_b: Vec<f64>,
    pub(crate) lengths_a: Vec<f64>,
    pub(crate) lengths_b: Vec<f64>,
    pub(crate) edwp_value: Vec<f64>,
    pub(crate) edwp_delta: Vec<f64>,
    pub(crate) edwp_col_edits: Vec<(f64, f64)>,
    pub(crate) edwp_row_edits: Vec<(f64, f64)>,
    pub(crate) frechet_a: Vec<[f64; 2]>,
    pub(crate) frechet_b: Vec<[f64; 2]>,
    pub(crate) frechet_h: Vec<Option<(f64, f64)>>,
    pub(crate) frechet_v: Vec<Option<(f64, f64)>>,
    pub(crate) frechet_rr_a: Vec<Option<(f64, f64)>>,
    pub(crate) frechet_rr_b: Vec<Option<(f64, f64)>>,
    pub(crate) sowd_lattice: Lattice,
    pub(crate) sowd_cells_a: Vec<[i64; 2]>,
    pub(crate) sowd_cells_b: Vec<[i64; 2]>,
    pub(crate) sowd_segment: Vec<[i64; 2]>,
    pub(crate) cache1: SphericalTrajectoryCache,
    pub(crate) cache2: SphericalTrajectoryCache,
    _not_sync: PhantomData<Cell<()>>,
}

impl Scratch {
    /// Create an empty scratch buffer.
    pub fn new() -> Self {
        Self {
            dp_rows: Vec::new(),
            lcss_rows: Vec::new(),
            gap0: Vec::new(),
            gap1: Vec::new(),
            table_a: Vec::new(),
            table_b: Vec::new(),
            lengths_a: Vec::new(),
            lengths_b: Vec::new(),
            edwp_value: Vec::new(),
            edwp_delta: Vec::new(),
            edwp_col_edits: Vec::new(),
            edwp_row_edits: Vec::new(),
            frechet_a: Vec::new(),
            frechet_b: Vec::new(),
            frechet_h: Vec::new(),
            frechet_v: Vec::new(),
            frechet_rr_a: Vec::new(),
            frechet_rr_b: Vec::new(),
            sowd_lattice: Lattice::new_empty(),
            sowd_cells_a: Vec::new(),
            sowd_cells_b: Vec::new(),
            sowd_segment: Vec::new(),
            cache1: SphericalTrajectoryCache::new(),
            cache2: SphericalTrajectoryCache::new(),
            _not_sync: PhantomData,
        }
    }

    /// Release all retained buffer capacity.
    pub fn shrink(&mut self) {
        self.dp_rows = Vec::new();
        self.lcss_rows = Vec::new();
        self.gap0 = Vec::new();
        self.gap1 = Vec::new();
        self.table_a = Vec::new();
        self.table_b = Vec::new();
        self.lengths_a = Vec::new();
        self.lengths_b = Vec::new();
        self.edwp_value = Vec::new();
        self.edwp_delta = Vec::new();
        self.edwp_col_edits = Vec::new();
        self.edwp_row_edits = Vec::new();
        self.frechet_a = Vec::new();
        self.frechet_b = Vec::new();
        self.frechet_h = Vec::new();
        self.frechet_v = Vec::new();
        self.frechet_rr_a = Vec::new();
        self.frechet_rr_b = Vec::new();
        self.sowd_lattice = Lattice::new_empty();
        self.sowd_cells_a = Vec::new();
        self.sowd_cells_b = Vec::new();
        self.sowd_segment = Vec::new();
        self.cache1.release_capacity();
        self.cache2.release_capacity();
    }
}

impl Default for Scratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Resize `buf` to at least `len` elements and return the active prefix.
pub(crate) fn f64_slice(buf: &mut Vec<f64>, len: usize) -> &mut [f64] {
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
    &mut buf[..len]
}

/// Split two equal-width f64 rows out of `rows`, growing only when needed.
pub(crate) fn f64_rows_pair(rows: &mut Vec<f64>, width: usize) -> (&mut [f64], &mut [f64]) {
    let total = width * 2;
    if rows.len() < total {
        rows.resize(total, 0.0);
    }
    rows[..total].split_at_mut(width)
}

/// Split two equal-width usize rows out of `rows`, growing only when needed.
pub(crate) fn usize_rows_pair(rows: &mut Vec<usize>, width: usize) -> (&mut [usize], &mut [usize]) {
    let total = width * 2;
    if rows.len() < total {
        rows.resize(total, 0);
    }
    rows[..total].split_at_mut(width)
}

/// Generic resize-and-slice helper for scratch vectors whose element type is
/// `Clone`; existing capacity is retained and the active prefix returned.
pub(crate) fn slice_resized<T: Clone>(buf: &mut Vec<T>, len: usize, fill: T) -> &mut [T] {
    if buf.len() < len {
        buf.resize(len, fill);
    }
    &mut buf[..len]
}

/// Generic two-row split helper for scratch vectors of any `Clone` element.
pub(crate) fn rows_pair<T: Clone>(
    rows: &mut Vec<T>,
    width: usize,
    fill: T,
) -> (&mut [T], &mut [T]) {
    let total = width * 2;
    if rows.len() < total {
        rows.resize(total, fill);
    }
    rows[..total].split_at_mut(width)
}

/// Build a `TrajectoryCalculator` using the spherical caches in `Scratch`.
pub(crate) fn trajectory_calculator<'a, T, U>(
    traj1: &'a T,
    traj2: &'a U,
    distance_type: DistanceType,
    cache1: &'a mut SphericalTrajectoryCache,
    cache2: &'a mut SphericalTrajectoryCache,
) -> TrajectoryCalculator<'a, T, U>
where
    T: CoordSequence + 'a,
    U: CoordSequence + 'a,
    T::Coord: AsCoord,
    U::Coord: AsCoord,
{
    let (c1, c2): (
        Option<&'a SphericalTrajectoryCache>,
        Option<&'a SphericalTrajectoryCache>,
    ) = match distance_type {
        DistanceType::Spherical => {
            cache1.fill_from_trajectory(traj1);
            cache2.fill_from_trajectory(traj2);
            (Some(&*cache1), Some(&*cache2))
        }
        DistanceType::Euclidean => (None, None),
    };
    TrajectoryCalculator::with_caches(traj1, traj2, distance_type, c1, c2)
}
