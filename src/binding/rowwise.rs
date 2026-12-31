//! Python binding for aligned trajectory pairs.

use super::{
    batch::{PyMetric, collect_trajectory_items},
    check_batch_output,
    err::{TrajDistError, map_rowwise_error, rowwise_conversion_error, rowwise_entry_error},
    sequence::{batch::BatchTrajectories, types::TrajectoryRef},
};
use crate::distance::batch::{rowwise_validated, validate_entry};
use crate::{Metric, RowwiseOptions, RowwiseSide, TrajectoryLocation};
use numpy::PyArray1;
use pyo3::{
    exceptions::{PyMemoryError, PyTypeError},
    prelude::*,
    types::{PyBool, PyInt},
};
use pyo3_stub_gen::derive::gen_stub_pyfunction;

fn parse_chunk_size(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<usize>> {
    let Some(value) = value else {
        return Ok(None);
    };
    if value.is_instance_of::<PyBool>() || !value.is_instance_of::<PyInt>() {
        return Err(PyTypeError::new_err(
            "chunk_size must be an int or None (not bool)",
        ));
    }
    let size = value
        .extract::<usize>()
        .ok()
        .filter(|&size| size > 0)
        .ok_or_else(|| TrajDistError::new_err("chunk_size must be positive and fit in usize"))?;
    Ok(Some(size))
}

fn convert_rowwise<'py>(
    py: Python<'py>,
    first: &[Bound<'py, PyAny>],
    second: &[Bound<'py, PyAny>],
    metric: &Metric,
) -> PyResult<BatchTrajectories<'py>> {
    let mut batch = BatchTrajectories::default();
    let rows = first
        .len()
        .checked_mul(2)
        .ok_or_else(|| PyMemoryError::new_err("rowwise arena row count overflows usize"))?;
    batch.try_reserve_rows_and_bases(rows)?;
    for (row, (a, b)) in first.iter().zip(second).enumerate() {
        for (item, side, location) in [
            (a, RowwiseSide::First, TrajectoryLocation::FirstInput),
            (b, RowwiseSide::Second, TrajectoryLocation::SecondInput),
        ] {
            let view = batch
                .push(item)
                .map_err(|err| rowwise_conversion_error(py, row, side, err))?;
            validate_entry(&view, metric, location)
                .map_err(|err| rowwise_entry_error(py, row, side, err))?;
        }
    }
    Ok(batch)
}

fn aligned_views<'a>(
    batch: &'a BatchTrajectories<'_>,
    n: usize,
) -> PyResult<(Vec<TrajectoryRef<'a>>, Vec<TrajectoryRef<'a>>)> {
    let mut first = Vec::new();
    first.try_reserve_exact(n).map_err(|err| {
        PyMemoryError::new_err(format!(
            "cannot allocate rowwise first-side view table: {err}"
        ))
    })?;
    let mut second = Vec::new();
    second.try_reserve_exact(n).map_err(|err| {
        PyMemoryError::new_err(format!(
            "cannot allocate rowwise second-side view table: {err}"
        ))
    })?;
    for (index, view) in batch.views().enumerate() {
        if index % 2 == 0 {
            first.push(view);
        } else {
            second.push(view);
        }
    }
    Ok((first, second))
}

/// Compute one distance per aligned pair, in row order, as a 1D float64 array.
///
/// Each iterable is consumed once and must yield the same nonzero number of
/// trajectories. Do not pass the same one-shot generator as both arguments.
/// Lists are copied. NumPy arrays are borrowed: do not mutate or resize an
/// input array or its backing storage during the call.
///
/// `chunk_size` is the maximum number of rows per parallel work chunk;
/// `None` selects it automatically and values above the row count are clamped.
/// A supplied value must be a positive Python int that fits in Rust's `usize`,
/// even in serial mode. Booleans and other non-integers are rejected.
/// `show_progress` displays progress on stderr.
///
/// Row-specific failures raise `RowwiseError`. Conversion and validation run
/// in row order, first side before second. If multiple rows fail in parallel
/// computation, any observed failure may be reported. No partial result is returned.
#[gen_stub_pyfunction]
#[pyfunction(signature = (trajectories_a, trajectories_b, metric, *, parallel=true, show_progress=false, chunk_size=None))]
pub fn rowwise<'py>(
    py: Python<'py>,
    #[gen_stub(override_type(type_repr="typing.Iterable[typing.Sequence[typing.Sequence[float]] | numpy.ndarray]", imports=("typing", "numpy")))]
    trajectories_a: &Bound<'py, PyAny>,
    #[gen_stub(override_type(type_repr="typing.Iterable[typing.Sequence[typing.Sequence[float]] | numpy.ndarray]", imports=("typing", "numpy")))]
    trajectories_b: &Bound<'py, PyAny>,
    metric: &PyMetric,
    parallel: bool,
    show_progress: bool,
    #[gen_stub(override_type(type_repr = "int | None"))] chunk_size: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<PyArray1<f64>>> {
    let chunk_size = parse_chunk_size(chunk_size)?;
    let items_a = collect_trajectory_items(trajectories_a)?;
    let items_b = collect_trajectory_items(trajectories_b)?;
    let n = items_a.len();
    if n != items_b.len() {
        return Err(TrajDistError::new_err(format!(
            "rowwise requires the same number of trajectories in each collection (got {n} and {})",
            items_b.len()
        )));
    }
    if n == 0 {
        return Err(TrajDistError::new_err(
            "rowwise requires at least one pair of trajectories",
        ));
    }
    check_batch_output("rowwise result", n)?;

    let metric_inner = metric.inner;
    let batch = convert_rowwise(py, &items_a, &items_b, &metric_inner)?;
    let (first, second) = aligned_views(&batch, n)?;
    let options = RowwiseOptions {
        parallel,
        show_progress,
        chunk_size,
    };

    // Keep the arena and its Python owners/read guards on the attached side.
    let distances = py
        .detach(|| rowwise_validated(&first, &second, &metric_inner, options))
        .map_err(|err| map_rowwise_error(py, err))?;
    Ok(PyArray1::from_vec(py, distances).unbind())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AsCoord, CoordSequence, DistanceAlgorithm, DistanceType};
    use numpy::{PyArray2, PyArray3, PyArrayMethods};
    use pyo3::{ffi::c_str, types::PyList};

    fn owner(py: Python<'_>) -> Bound<'_, PyArray3<f64>> {
        py.eval(
            c_str!("__import__('numpy').arange(16.).reshape(4, 2, 2).copy()"),
            None,
            None,
        )
        .unwrap()
        .cast_into()
        .unwrap()
    }

    fn metric() -> PyMetric {
        PyMetric {
            inner: Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean).unwrap(),
        }
    }

    #[test]
    fn rowwise_arena_covers_both_sides_and_copies_lists() {
        Python::initialize();
        Python::attach(|py| {
            let owner = owner(py);
            let a = owner.get_item(0).unwrap();
            let b = owner.get_item(1).unwrap();
            let unused = owner
                .get_item(3)
                .unwrap()
                .cast_into::<PyArray2<f64>>()
                .unwrap();
            let list = py
                .eval(c_str!("[[20.0, 21.0], [22.0, 23.0]]"), None, None)
                .unwrap();
            let first = [a.clone(), list.clone()];
            let second = [b.clone(), a.clone()];
            let batch = convert_rowwise(py, &first, &second, &metric().inner).unwrap();
            let (left, right) = aligned_views(&batch, 2).unwrap();
            let a_ptr = a.cast::<PyArray2<f64>>().unwrap().data().cast_const();
            let b_ptr = b.cast::<PyArray2<f64>>().unwrap().data().cast_const();
            assert_ne!(a_ptr, b_ptr);
            assert_eq!(left[0].data_ptr_for_test(), a_ptr);
            assert_eq!(right[0].data_ptr_for_test(), b_ptr);
            assert_eq!(right[1].data_ptr_for_test(), a_ptr);
            assert_eq!(batch.covering_guard_count_for_test(), 1);
            assert_eq!(left[1].get(0).x(), 20.0);
            // A write to a disjoint, unpassed row is blocked only by the
            // covering owner guard, not by individual read guards on a/b.
            assert!(unused.try_readwrite().is_err());
            list.get_item(0).unwrap().set_item(0, 99.0).unwrap();
            assert_eq!(left[1].get(0).x(), 20.0);
            drop(batch);
            assert!(owner.try_readwrite().is_ok());

            let first = PyList::new(py, &first).unwrap();
            let second = PyList::new(py, &second).unwrap();
            let result = rowwise(
                py,
                first.as_any(),
                second.as_any(),
                &metric(),
                false,
                false,
                None,
            )
            .unwrap();
            assert_eq!(
                result
                    .bind(py)
                    .try_readonly()
                    .unwrap()
                    .as_slice()
                    .unwrap()
                    .len(),
                2
            );
            assert!(owner.try_readwrite().is_ok());
            assert!(a.cast::<PyArray2<f64>>().unwrap().try_readwrite().is_ok());
            assert!(b.cast::<PyArray2<f64>>().unwrap().try_readwrite().is_ok());
        });
    }

    #[test]
    fn rowwise_releases_numpy_guards_on_conversion_and_validation_errors() {
        Python::initialize();
        Python::attach(|py| {
            let owner = owner(py);
            let row = owner
                .get_item(0)
                .unwrap()
                .cast_into::<PyArray2<f64>>()
                .unwrap();
            let first = PyList::new(py, [row.as_any()]).unwrap();
            for (bad, has_cause) in [
                (py.None().into_bound(py), true),
                (PyList::empty(py).into_any(), false),
            ] {
                let second = PyList::new(py, [bad]).unwrap();
                let err = rowwise(
                    py,
                    first.as_any(),
                    second.as_any(),
                    &metric(),
                    false,
                    false,
                    None,
                )
                .unwrap_err();
                assert!(err.is_instance_of::<super::super::err::RowwiseError>(py));
                assert_eq!(err.cause(py).is_some(), has_cause);
                assert!(owner.try_readwrite().is_ok());
                assert!(row.try_readwrite().is_ok());
            }
        });
    }

    #[test]
    fn rowwise_releases_numpy_guards_when_coordinate_float_raises_base_exception() {
        Python::initialize();
        Python::attach(|py| {
            let owner = owner(py);
            let row = owner
                .get_item(0)
                .unwrap()
                .cast_into::<PyArray2<f64>>()
                .unwrap();
            let first = PyList::new(py, [row.as_any()]).unwrap();
            let bad = py
                .eval(
                    c_str!("type('Boom', (), {'__float__': lambda self: (_ for _ in ()).throw(KeyboardInterrupt())})()"),
                    None,
                    None,
                )
                .unwrap();
            let zero = pyo3::types::PyFloat::new(py, 0.0);
            let point = PyList::new(py, [bad.as_any(), zero.as_any()]).unwrap();
            let trajectory = PyList::new(py, [point.as_any()]).unwrap();
            let second = PyList::new(py, [trajectory.as_any()]).unwrap();

            let err = rowwise(
                py,
                first.as_any(),
                second.as_any(),
                &metric(),
                false,
                false,
                None,
            )
            .unwrap_err();
            assert!(err.is_instance_of::<pyo3::exceptions::PyKeyboardInterrupt>(py));
            assert!(!err.is_instance_of::<super::super::err::RowwiseError>(py));
            assert!(owner.try_readwrite().is_ok());
            assert!(row.try_readwrite().is_ok());
        });
    }

    #[test]
    fn aligned_views_allocation_failure_is_memory_error_and_releases_guard() {
        Python::initialize();
        Python::attach(|py| {
            let owner = owner(py);
            let a = owner.get_item(0).unwrap();
            let b = owner.get_item(1).unwrap();
            let first = [a.clone()];
            let second = [b.clone()];
            let batch = convert_rowwise(py, &first, &second, &metric().inner).unwrap();
            let err = match aligned_views(&batch, usize::MAX) {
                Ok(_) => panic!("oversized view table allocation unexpectedly succeeded"),
                Err(err) => err,
            };
            assert!(err.is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
            assert!(!err.is_instance_of::<super::super::err::RowwiseError>(py));
            drop(batch);
            assert!(owner.try_readwrite().is_ok());
            assert!(a.cast::<PyArray2<f64>>().unwrap().try_readwrite().is_ok());
            assert!(b.cast::<PyArray2<f64>>().unwrap().try_readwrite().is_ok());
        });
    }
}
