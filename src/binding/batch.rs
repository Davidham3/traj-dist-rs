//! Python bindings for batch computation functions (New elegant design)

use crate::binding::err::TrajDistError;
use crate::binding::sequence::batch::BatchTrajectories;
use crate::distance::batch::{
    PdistLengths, cdist_output_len, cdist_validated, pdist_output_len, pdist_validated,
    validate_entry,
};
use crate::{DistanceAlgorithm, DistanceType, Metric, TrajectoryLocation};
use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::exceptions::PyMemoryError;
use pyo3::prelude::*;
use pyo3_stub_gen::{
    define_stub_info_gatherer, derive::gen_stub_pyclass, derive::gen_stub_pyfunction,
};
use pyo3_stub_gen_derive::gen_stub_pymethods;

// ===================================================================================
// 1. Define a PyClass that holds the complete configuration, but hide its internal construction
// ===================================================================================

/// A metric configuration object for distance calculations.
///
/// This class encapsulates the distance algorithm, its parameters, and the
/// underlying point-to-point distance type (e.g., Euclidean or Spherical).
///
/// Do not instantiate this class directly. Use the provided static factory
/// methods instead (e.g., `Metric.sspd(distance_type="euclidean")`).
#[cfg(feature = "python-binding")]
#[gen_stub_pyclass]
#[pyclass(name = "Metric")]
pub struct PyMetric {
    // Internally holds a pure Rust Metric
    // This field is invisible to Python, forcing users to use factory methods
    pub(super) inner: Metric,
}

#[cfg(feature = "python-binding")]
#[gen_stub_pymethods]
#[pymethods]
impl PyMetric {
    // Hide default constructor, preventing users from calling Metric()
    #[new]
    #[pyo3(signature = ())]
    fn new() -> PyResult<Self> {
        Err(TrajDistError::new_err(
            "Metric objects cannot be created directly. Use a factory method like Metric.sspd(distance_type=\"euclidean\").",
        ))
    }

    // ================== Factory Methods ==================

    /// Symmetric Segment-Path Distance.
    #[staticmethod]
    #[pyo3(signature = (*, distance_type))]
    fn sspd(distance_type: &str) -> PyResult<Self> {
        let calculator = build_calculator(DistanceAlgorithm::Sspd, distance_type)?;
        Ok(Self { inner: calculator })
    }

    /// Dynamic Time Warping.
    #[staticmethod]
    #[pyo3(signature = (*, distance_type))]
    fn dtw(distance_type: &str) -> PyResult<Self> {
        let calculator = build_calculator(DistanceAlgorithm::Dtw, distance_type)?;
        Ok(Self { inner: calculator })
    }

    /// Hausdorff Distance.
    #[staticmethod]
    #[pyo3(signature = (*, distance_type))]
    fn hausdorff(distance_type: &str) -> PyResult<Self> {
        let calculator = build_calculator(DistanceAlgorithm::Hausdorff, distance_type)?;
        Ok(Self { inner: calculator })
    }

    /// Discrete Frechet Distance.
    #[staticmethod]
    #[pyo3(signature = (*, distance_type))]
    fn discrete_frechet(distance_type: &str) -> PyResult<Self> {
        let calculator = build_calculator(DistanceAlgorithm::DiscreteFrechet, distance_type)?;
        Ok(Self { inner: calculator })
    }

    /// Normalized Longest Common Subsequence with inclusive scalar matching.
    #[staticmethod]
    #[pyo3(signature = (eps, *, distance_type))]
    fn lcss(eps: f64, distance_type: &str) -> PyResult<Self> {
        let calculator = build_calculator(DistanceAlgorithm::Lcss { eps }, distance_type)?;
        Ok(Self { inner: calculator })
    }

    /// Raw Edit Distance on Real sequences. Both planar axes must be within
    /// `eps`; spherical mode compares Haversine metres inclusively.
    #[staticmethod]
    #[pyo3(signature = (eps, *, distance_type))]
    fn edr(eps: f64, distance_type: &str) -> PyResult<Self> {
        let calculator = build_calculator(DistanceAlgorithm::Edr { eps }, distance_type)?;
        Ok(Self { inner: calculator })
    }

    /// EDR compatible with the original traj-dist library (zero-initialized
    /// boundary, strict `<` matching; can be smaller than the paper EDR).
    #[staticmethod]
    #[pyo3(signature = (eps, *, distance_type))]
    fn edr_compat_traj_dist(eps: f64, distance_type: &str) -> PyResult<Self> {
        let calculator =
            build_calculator(DistanceAlgorithm::EdrCompatTrajDist { eps }, distance_type)?;
        Ok(Self { inner: calculator })
    }

    /// Edit distance with Real Penalty.
    ///
    /// Pass an explicit two-coordinate gap point `g`, just as for `erp`.
    #[staticmethod]
    #[pyo3(signature = (g, *, distance_type))]
    fn erp(g: Vec<f64>, distance_type: &str) -> PyResult<Self> {
        let g = crate::binding::parse_gap_point(&g)?;
        let algorithm = DistanceAlgorithm::Erp { g };
        let calculator = build_calculator(algorithm, distance_type)?;
        Ok(Self { inner: calculator })
    }

    /// ERP compatible with the original traj-dist library (the original
    /// gap-penalty normalization; can differ from the standard ERP).
    ///
    /// Pass an explicit gap point `g`. Use `[0.0, 0.0]` to match the default of
    /// upstream traj-dist's `erp(g=None)`.
    #[staticmethod]
    #[pyo3(signature = (g, *, distance_type))]
    fn erp_compat_traj_dist(g: Vec<f64>, distance_type: &str) -> PyResult<Self> {
        let g = crate::binding::parse_gap_point(&g)?;
        let algorithm = DistanceAlgorithm::ErpCompatTrajDist { g };
        let calculator = build_calculator(algorithm, distance_type)?;
        Ok(Self { inner: calculator })
    }

    /// Edit Distance with Projections.
    ///
    /// EDwP is designed for trajectories with inconsistent sampling rates.
    /// With `distance_type="spherical"` every kernel of the DP — edge lengths,
    /// point-to-point scores and the point-to-segment projection — runs on
    /// great-circle geometry.
    #[staticmethod]
    #[pyo3(signature = (*, distance_type))]
    fn edwp(distance_type: &str) -> PyResult<Self> {
        let algorithm = DistanceAlgorithm::Edwp;
        let calculator = build_calculator(algorithm, distance_type)?;
        Ok(Self { inner: calculator })
    }

    /// Frechet Distance (continuous).
    ///
    /// Unlike Discrete Frechet, this considers all continuous points along
    /// the curve segments; the value comes from bisecting an exact decision
    /// procedure (see ``frechet`` for the precision contract).
    /// Note: Frechet only supports Euclidean distance (not spherical distance).
    #[staticmethod]
    #[pyo3(signature = ())]
    fn frechet() -> PyResult<Self> {
        let algorithm = DistanceAlgorithm::Frechet;
        let distance_type = DistanceType::Euclidean;
        Ok(Self {
            inner: Metric::new(algorithm, distance_type)?,
        })
    }

    /// SOWD (Symmetrized One-Way Distance) on a geohash-aligned cell lattice.
    ///
    /// `precision` is the geohash precision (1..=12); distances are in
    /// cell-index units, not metres. SOWD grids spherical lon/lat coordinates onto the lattice.
    ///
    /// For `pdist`, `cdist`, and `rowwise`, `lattice_scope="auto"` (the
    /// default) or `"shared"` uses one lattice across the whole batch.
    /// `"per_pair"` uses a separate lattice for each pair, matching the
    /// standalone `sowd` for each result.
    #[staticmethod]
    #[pyo3(signature = (precision = 7, *, lattice_scope = "auto"))]
    fn sowd(
        precision: i64,
        #[gen_stub(override_type(type_repr = "typing.Literal['auto', 'shared', 'per_pair']", imports = ("typing",)))]
        #[pyo3(from_py_with = extract_lattice_scope)]
        lattice_scope: &str,
    ) -> PyResult<Self> {
        use crate::SowdLatticeScope;

        let precision = crate::binding::parse_precision(precision)?;
        let scope = match lattice_scope {
            "auto" => SowdLatticeScope::Auto,
            "shared" => SowdLatticeScope::Shared,
            "per_pair" => SowdLatticeScope::PerPair,
            _ => {
                return Err(TrajDistError::new_err(format!(
                    "Invalid lattice_scope '{lattice_scope}'. Expected 'auto', 'shared', or 'per_pair'"
                )));
            }
        };
        Ok(Self {
            inner: Metric::sowd(precision, scope)?,
        })
    }
}

// Check the Python type before decoding: a str with an unpaired surrogate
// is still a string, so it must follow the unsupported-scope error contract.
fn extract_lattice_scope<'a>(value: &'a Bound<'_, PyAny>) -> PyResult<&'a str> {
    value
        .cast::<pyo3::types::PyString>()?
        .to_str()
        .map_err(|_| {
            TrajDistError::new_err(
                "Invalid lattice_scope. Expected 'auto', 'shared', or 'per_pair'",
            )
        })
}

// Helper function to keep factory method code clean
fn build_calculator(algorithm: DistanceAlgorithm, distance_type: &str) -> PyResult<Metric> {
    let distance_type = crate::binding::parse_distance_type(distance_type)?;
    Ok(Metric::new(algorithm, distance_type)?)
}

// ===================================================================================
// 2. Update pdist and cdist signatures
// ===================================================================================

/// Collect an arbitrary iterable of trajectories into a `Vec` of items.
///
/// Collect once so cardinality and output allocation can be checked before
/// conversion, without requiring the input iterable to be repeatable.
#[cfg(feature = "python-binding")]
pub(super) fn collect_trajectory_items<'py>(
    trajectories: &Bound<'py, PyAny>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let mut items = Vec::new();
    for item in trajectories.try_iter()? {
        if items.len() == items.capacity() {
            items.try_reserve(1).map_err(|err| {
                PyMemoryError::new_err(format!("cannot grow trajectory collection buffer: {err}"))
            })?;
        }
        items.push(item?);
    }
    Ok(items)
}

/// Compute pairwise distances between trajectories
///
/// This function computes the distances between all unique pairs of trajectories
/// in the input list. The result is a compressed distance matrix (1D array)
/// containing distances for all pairs (i, j) where i < j.
///
/// # Symmetry Assumption
///
/// This function assumes that the distance metric is **symmetric**, i.e.,
/// `distance(A, B) == distance(B, A)`. All standard distance algorithms
/// in traj-dist-rs (SSPD, DTW, Hausdorff, LCSS, EDR, ERP, Discrete Fréchet)
/// satisfy this property.
///
/// **Important**: If your distance metric is **asymmetric**, use `cdist` instead
/// to compute the full distance matrix. Using `pdist` with asymmetric distances
/// will only compute half of the distances and may produce incorrect results.
///
/// # Arguments
/// * `trajectories` - List of trajectories, where each trajectory is a 2D numpy array
///                    or list of [x, y] pairs
/// * `metric` - Metric configuration object (e.g., `Metric.sspd(distance_type="euclidean")`)
/// * `parallel` - Whether to use parallel processing (default: True)
/// * `show_progress` - Whether to display a progress bar during computation (default: False).
///                     The progress bar is rendered to stderr so it does not interfere with stdout.
///
/// # Returns
/// * `distances` - 1D numpy array containing distances for all unique pairs
///
/// # Output Format
///
/// For `n` trajectories, the result is a 1D array of length `n * (n - 1) / 2`.
/// The distances are ordered as `d(0,1), d(0,2), ..., d(0,n-1), d(1,2), d(1,3), ..., d(n-2,n-1)`.
///
/// # Examples
/// ```python
/// import traj_dist_rs
/// import numpy as np
///
/// # Create metric configuration
/// metric = traj_dist_rs.Metric.sspd(distance_type="euclidean")
///
/// # Using numpy arrays (zero-copy)
/// trajectories = [
///     np.array([[0.0, 0.0], [1.0, 1.0]]),
///     np.array([[0.0, 1.0], [1.0, 0.0]]),
///     np.array([[0.5, 0.5], [1.5, 1.5]])
/// ]
/// distances = traj_dist_rs.pdist(trajectories, metric=metric)
///
/// # Using lists (will be copied)
/// trajectories = [
///     [[0.0, 0.0], [1.0, 1.0]],
///     [[0.0, 1.0], [1.0, 0.0]],
///     [[0.5, 0.5], [1.5, 1.5]]
/// ]
/// distances = traj_dist_rs.pdist(trajectories, metric=metric)
///
/// # Using LCSS with epsilon parameter
/// metric_lcss = traj_dist_rs.Metric.lcss(eps=5.0, distance_type="euclidean")
/// distances = traj_dist_rs.pdist(trajectories, metric=metric_lcss)
///
/// # With progress bar
/// distances = traj_dist_rs.pdist(trajectories, metric=metric, show_progress=True)
/// ```
#[cfg(feature = "python-binding")]
#[gen_stub_pyfunction]
#[pyfunction(signature = (trajectories, metric, *, parallel=true, show_progress=false))]
pub fn pdist<'py>(
    py: Python<'py>,
    #[gen_stub(override_type(type_repr="typing.Iterable[typing.Sequence[typing.Sequence[float]] | numpy.ndarray]", imports=("typing", "numpy")))]
    trajectories: &Bound<'py, PyAny>,
    metric: &PyMetric,
    parallel: bool,
    show_progress: bool,
) -> PyResult<Py<PyArray1<f64>>> {
    let items = collect_trajectory_items(trajectories)?;

    if items.len() < 2 {
        return Err(TrajDistError::new_err(
            "pdist requires at least 2 trajectories",
        ));
    }

    // Pre-flight the output buffer before converting anything: it is the largest
    // allocation a batch call makes and the only one not guarded by the DP budget,
    // and an allocation failure aborts the process rather than raising.
    let total = pdist_output_len(items.len())?;
    crate::binding::check_batch_output("pdist result", total)?;

    let mut batch = BatchTrajectories::default();
    batch.try_reserve_rows_and_bases(items.len())?;
    let mut lengths = PdistLengths::default();
    for (index, item) in items.iter().enumerate() {
        let trajectory = batch.push(item)?;
        lengths.observe(
            index,
            validate_entry(
                &trajectory,
                &metric.inner,
                TrajectoryLocation::Collection { index },
            )?,
        );
    }
    let trajectories = batch.collect_views(items.len())?;

    // The arena retains the Python guards; detached workers see only slices.
    let metric_inner = metric.inner;
    let distances = py.detach(|| {
        pdist_validated(
            &trajectories,
            &metric_inner,
            crate::BatchOptions {
                parallel,
                show_progress,
            },
            total,
            lengths,
        )
    })?;

    let array = PyArray1::from_vec(py, distances);
    Ok(array.unbind())
}

/// Compute distances between two trajectory collections
///
/// This function computes the distances between all pairs of trajectories
/// from two collections. The result is a full distance matrix (2D array)
/// with shape (n_a, n_b).
///
/// When to Use `cdist` vs `pdist`
///
/// - Use `cdist` when:
/// 1. Computing distances between two different trajectory collections
/// 2. Your distance metric is **asymmetric** (distance(A, B) != distance(B, A))
/// 3. You need the full distance matrix for both directions
///
/// - Use `pdist` when:
/// 1. Computing distances within a single trajectory collection
/// 2. Your distance metric is **symmetric** (distance(A, B) == distance(B, A))
/// 3. You want to save memory by using the compressed distance matrix format
///
/// # Arguments
/// * `trajectories_a` - First collection of trajectories, where each trajectory is a
///                      2D numpy array or list of [x, y] pairs
/// * `trajectories_b` - Second collection of trajectories
/// * `metric` - Metric configuration object (e.g., `Metric.sspd(distance_type="euclidean")`)
/// * `parallel` - Whether to use parallel processing (default: True)
/// * `show_progress` - Whether to display a progress bar during computation (default: False).
///                     The progress bar is rendered to stderr so it does not interfere with stdout.
///
/// # Returns
/// * `distances` - 2D numpy array with shape (len(trajectories_a), len(trajectories_b))
///
/// # Output Format
///
/// For `n_a` trajectories in the first collection and `n_b` trajectories in the second,
/// the result is a 2D array with shape `(n_a, n_b)`. The distance at index `[i, j]`
/// represents the distance from `trajectories_a[i]` to `trajectories_b[j]`.
///
/// # Examples
/// ```python
/// import traj_dist_rs
/// import numpy as np
///
/// # Create metric configuration
/// metric = traj_dist_rs.Metric.sspd(distance_type="euclidean")
///
/// # Using numpy arrays (zero-copy)
/// trajectories_a = [
///     np.array([[0.0, 0.0], [1.0, 1.0]]),
///     np.array([[0.0, 1.0], [1.0, 0.0]])
/// ]
/// trajectories_b = [
///     np.array([[0.5, 0.5], [1.5, 1.5]]),
///     np.array([[0.5, 1.5], [1.5, 0.5]])
/// ]
/// distances = traj_dist_rs.cdist(trajectories_a, trajectories_b, metric=metric)
/// print(distances.shape)  # (2, 2)
///
/// # Using lists (will be copied)
/// trajectories_a = [
///     [[0.0, 0.0], [1.0, 1.0]],
///     [[0.0, 1.0], [1.0, 0.0]]
/// ]
/// trajectories_b = [
///     [[0.5, 0.5], [1.5, 1.5]],
///     [[0.5, 1.5], [1.5, 0.5]]
/// ]
/// distances = traj_dist_rs.cdist(trajectories_a, trajectories_b, metric=metric)
///
/// # Using ERP with gap point parameter
/// metric_erp = traj_dist_rs.Metric.erp(g=[0.0, 1.0], distance_type="euclidean")
/// distances = traj_dist_rs.cdist(trajectories_a, trajectories_b, metric=metric_erp)
///
/// # With progress bar
/// distances = traj_dist_rs.cdist(trajectories_a, trajectories_b, metric=metric, show_progress=True)
/// ```
#[cfg(feature = "python-binding")]
#[gen_stub_pyfunction]
#[pyfunction(signature = (trajectories_a, trajectories_b, metric, *, parallel=true, show_progress=false))]
pub fn cdist<'py>(
    py: Python<'py>,
    #[gen_stub(override_type(type_repr="typing.Iterable[typing.Sequence[typing.Sequence[float]] | numpy.ndarray]", imports=("typing", "numpy")))]
    trajectories_a: &Bound<'py, PyAny>,
    #[gen_stub(override_type(type_repr="typing.Iterable[typing.Sequence[typing.Sequence[float]] | numpy.ndarray]", imports=("typing", "numpy")))]
    trajectories_b: &Bound<'py, PyAny>,
    metric: &PyMetric,
    parallel: bool,
    show_progress: bool,
) -> PyResult<Py<PyArray2<f64>>> {
    let items_a = collect_trajectory_items(trajectories_a)?;
    let items_b = collect_trajectory_items(trajectories_b)?;

    if items_a.is_empty() {
        return Err(TrajDistError::new_err(
            "cdist requires at least 1 trajectory in the first collection",
        ));
    }

    if items_b.is_empty() {
        return Err(TrajDistError::new_err(
            "cdist requires at least 1 trajectory in the second collection",
        ));
    }

    // Pre-flight the output buffer before converting anything (see the note in `pdist`).
    let total = cdist_output_len(items_a.len(), items_b.len())?;
    crate::binding::check_batch_output("cdist result", total)?;

    // One arena for both collections: shared owners need only one guard even
    // when the same backing ndarray supplies rows to both sides of the call.
    let mut batch = BatchTrajectories::default();
    let row_count = items_a
        .len()
        .checked_add(items_b.len())
        .ok_or_else(|| PyMemoryError::new_err("cdist arena row count overflows usize"))?;
    batch.try_reserve_rows_and_bases(row_count)?;
    let mut max_a = 0;
    let mut max_b = 0;
    for (index, item) in items_a.iter().enumerate() {
        let trajectory = batch.push(item)?;
        max_a = max_a.max(validate_entry(
            &trajectory,
            &metric.inner,
            TrajectoryLocation::CdistFirst { index },
        )?);
    }
    for (index, item) in items_b.iter().enumerate() {
        let trajectory = batch.push(item)?;
        max_b = max_b.max(validate_entry(
            &trajectory,
            &metric.inner,
            TrajectoryLocation::CdistSecond { index },
        )?);
    }
    let trajectories = batch.collect_views(row_count)?;
    let (trajectories_a, trajectories_b) = trajectories.split_at(items_a.len());

    let metric_inner = metric.inner;
    let n_a = trajectories_a.len();
    let n_b = trajectories_b.len();
    let distances = py.detach(|| {
        cdist_validated(
            trajectories_a,
            trajectories_b,
            &metric_inner,
            crate::BatchOptions {
                parallel,
                show_progress,
            },
            total,
            (max_a, max_b),
        )
    })?;

    let array = PyArray1::from_vec(py, distances)
        .reshape([n_a, n_b])
        .map_err(|e| TrajDistError::new_err(format!("Failed to create 2D array: {}", e)))?;

    Ok(array.unbind())
}

define_stub_info_gatherer!(stub_info);

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::{exceptions::PyTypeError, ffi::c_str, types::PyDict};

    #[test]
    fn sowd_scope_rejects_unsupported_strings_and_non_strings() {
        Python::initialize();
        Python::attach(|py| {
            let factory = py.get_type::<PyMetric>().getattr("sowd").unwrap();
            let kwargs = PyDict::new(py);
            for source in [c_str!(r"'\ud800'"), c_str!("'unknown'")] {
                kwargs
                    .set_item("lattice_scope", py.eval(source, None, None).unwrap())
                    .unwrap();
                let error = factory.call((), Some(&kwargs)).unwrap_err();
                assert!(
                    error.get_type(py).is(py.get_type::<TrajDistError>()),
                    "{error}"
                );
            }
            kwargs.set_item("lattice_scope", py.None()).unwrap();
            let error = factory.call((), Some(&kwargs)).unwrap_err();
            assert!(
                error.get_type(py).is(py.get_type::<PyTypeError>()),
                "{error}"
            );
        });
    }
}
