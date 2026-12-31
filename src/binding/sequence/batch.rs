use std::{
    collections::{HashMap, hash_map::Entry},
    mem::size_of,
    ops::Range,
};

use numpy::{
    IxDyn, PyArray2, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::{Bound, PyAny, PyResult, exceptions::PyMemoryError, types::PyAnyMethods};

use super::types::{PyTrajectoryType, TrajectoryRef, numpy_trajectory};

enum Row<'py> {
    Base { id: usize, cells: Range<usize> },
    Direct(PyTrajectoryType<'py>),
}

/// Keep one registry guard for all C-order rows of a supported NumPy owner.
/// Otherwise each distinct row would scan the other active guards on the same
/// owner under the rust-numpy registry's mutex. Rows outside this fast path
/// keep their individual guards; only native slices leave the Python thread.
#[derive(Default)]
pub(crate) struct BatchTrajectories<'py> {
    bases: HashMap<usize, PyReadonlyArrayDyn<'py, f64>>,
    rows: Vec<Row<'py>>,
}

impl<'py> BatchTrajectories<'py> {
    pub(crate) fn try_reserve_rows_and_bases(&mut self, additional: usize) -> PyResult<()> {
        self.rows.try_reserve(additional).map_err(|err| {
            PyMemoryError::new_err(format!("cannot allocate trajectory arena rows: {err}"))
        })?;
        // Do not size the owner map from the row count: most batches are made
        // of lists or share a single owner, so reserving one slot per row both
        // wastes memory and can reject a batch that would otherwise fit. The
        // map grows fallibly per distinct owner in `try_group` instead.
        Ok(())
    }

    pub(crate) fn push(&mut self, item: &Bound<'py, PyAny>) -> PyResult<TrajectoryRef<'_>> {
        let row = if item.is_instance_of::<PyUntypedArray>() {
            let array = numpy_trajectory(item)?;
            match self.try_group(array) {
                Some(row) => row,
                None => Row::Direct(PyTrajectoryType::borrow_numpy(array)?),
            }
        } else {
            Row::Direct(PyTrajectoryType::try_from(item)?)
        };
        if self.rows.len() == self.rows.capacity() {
            self.rows.try_reserve(1).map_err(|err| {
                PyMemoryError::new_err(format!("cannot grow trajectory arena rows: {err}"))
            })?;
        }
        self.rows.push(row);
        Ok(self.view(&self.rows[self.rows.len() - 1]))
    }

    pub(crate) fn views(&self) -> impl Iterator<Item = TrajectoryRef<'_>> {
        self.rows.iter().map(|row| self.view(row))
    }

    pub(crate) fn collect_views(&self, count: usize) -> PyResult<Vec<TrajectoryRef<'_>>> {
        let mut views = Vec::new();
        views.try_reserve_exact(count).map_err(|err| {
            PyMemoryError::new_err(format!(
                "cannot allocate batch trajectory view table: {err}"
            ))
        })?;
        views.extend(self.views());
        Ok(views)
    }

    fn view<'a>(&'a self, row: &'a Row<'py>) -> TrajectoryRef<'a> {
        match row {
            Row::Direct(trajectory) => trajectory.view(),
            Row::Base { id, cells } => {
                let storage = self.bases[id]
                    .as_slice()
                    .expect("guard covers a C-order owner");
                TrajectoryRef(&storage[cells.clone()])
            }
        }
    }

    fn try_group(&mut self, array: &Bound<'py, PyArray2<f64>>) -> Option<Row<'py>> {
        if !array.as_any().is_exact_instance_of::<PyUntypedArray>() {
            return None;
        }
        let mut base = array.getattr("base").ok()?;
        // Use the real ndarray descriptor (no subclass override) and follow
        // only ndarray bases. This matches the registry's base identity for
        // the accepted chain, rejecting external buffers and exotic bases.
        loop {
            if !base.is_exact_instance_of::<PyUntypedArray>() {
                return None;
            }
            let parent = base.getattr("base").ok()?;
            if parent.is_none() {
                break;
            }
            base = parent;
        }
        let owner = crate::binding::aligned_f64_array::<IxDyn>("trajectory owner", &base).ok()?;
        // The registry checks both the byte interval and the stride GCD.
        // The item-size stride makes the owner's GCD divide item size. It
        // must also divide the row's GCD, including singleton strides which
        // C-contiguity ignores. Together with the aligned offset and range
        // checks below, any writer conflicting with the row also conflicts
        // with the owner. Otherwise use the row's own registry key.
        let item_size = size_of::<f64>() as isize;
        if !owner.is_c_contiguous()
            || owner.is_empty()
            || !owner.strides().contains(&item_size)
            || array.strides().iter().any(|stride| stride % item_size != 0)
        {
            return None;
        }
        let offset = (array.data() as usize).checked_sub(owner.data() as usize)?;
        if offset % size_of::<f64>() != 0 {
            return None;
        }
        let start = offset / size_of::<f64>();
        let end = start.checked_add(array.shape()[0].checked_mul(2)?)?;
        if end > owner.len() {
            return None;
        }
        let id = base.as_ptr() as usize;
        if !self.bases.contains_key(&id) && self.bases.try_reserve(1).is_err() {
            // Fall back to the row's own (fallible) borrow rather than
            // aborting on an infallible HashMap growth.
            return None;
        }
        if let Entry::Vacant(entry) = self.bases.entry(id) {
            // No parent is not by itself proof of ownership: a C extension
            // can supply an ndarray over foreign storage without setting base.
            if !owner
                .getattr("flags")
                .ok()?
                .getattr("owndata")
                .ok()?
                .is_truthy()
                .ok()?
            {
                return None;
            }
            // A writer elsewhere in the owner can prevent this broader
            // borrow; an individually disjoint row may still be readable.
            entry.insert(owner.try_readonly().ok()?);
        }
        Some(Row::Base {
            id,
            cells: start..end,
        })
    }
}

#[cfg(test)]
impl BatchTrajectories<'_> {
    pub(crate) fn covering_guard_count_for_test(&self) -> usize {
        self.bases.len()
    }
}

#[cfg(test)]
impl TrajectoryRef<'_> {
    pub(crate) fn data_ptr_for_test(&self) -> *const f64 {
        self.0.as_ptr()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use numpy::PyArray3;
    use pyo3::{Python, ffi::c_str, types::PyAnyMethods};

    #[test]
    fn shared_rows_use_one_covering_guard_and_the_original_addresses() {
        Python::initialize();
        Python::attach(|py| {
            // arange owns a flat continuous buffer; reshape and iteration
            // give distinct views (and thus distinct registry keys).
            let data = py
                .eval(
                    c_str!("__import__('numpy').arange(512., dtype='float64').reshape(128, 2, 2)"),
                    None,
                    None,
                )
                .unwrap();
            let items: Vec<_> = data.try_iter().unwrap().map(Result::unwrap).collect();
            let mut batch = BatchTrajectories::default();
            for object in &items {
                let original = object.cast::<PyArray2<f64>>().unwrap();
                let row = batch.push(object).unwrap();
                assert_eq!(row.0.as_ptr(), original.data().cast_const());
            }
            assert_eq!(batch.bases.len(), 1);
            assert_eq!(batch.rows.len(), 128);
            assert!(batch.rows.iter().all(|row| matches!(row, Row::Base { .. })));
            assert!(
                items[96]
                    .cast::<PyArray2<f64>>()
                    .unwrap()
                    .try_readwrite()
                    .is_err()
            );
            assert!(
                data.cast::<PyArray3<f64>>()
                    .unwrap()
                    .try_readwrite()
                    .is_err()
            );
            drop(batch);
            assert!(
                items[96]
                    .cast::<PyArray2<f64>>()
                    .unwrap()
                    .try_readwrite()
                    .is_ok()
            );
        });
    }

    #[test]
    fn view_table_allocation_failure_is_memory_error_and_releases_guard() {
        Python::initialize();
        Python::attach(|py| {
            let owner = py
                .eval(
                    c_str!("__import__('numpy').arange(4., dtype='float64').reshape(2, 2)"),
                    None,
                    None,
                )
                .unwrap();
            let mut batch = BatchTrajectories::default();
            let _ = batch.push(&owner).unwrap();
            let err = match batch.collect_views(usize::MAX) {
                Ok(_) => panic!("oversized batch view table allocation unexpectedly succeeded"),
                Err(err) => err,
            };
            assert!(err.is_instance_of::<pyo3::exceptions::PyMemoryError>(py));
            drop(batch);
            assert!(
                owner
                    .cast::<PyArray2<f64>>()
                    .unwrap()
                    .try_readwrite()
                    .is_ok()
            );
        });
    }

    #[test]
    fn singleton_stride_preserves_the_registered_mixed_dtype_conflict() {
        Python::initialize();
        Python::attach(|py| {
            let fixture = py.eval(
                c_str!("(lambda np: (lambda base: (base, np.ndarray((1, 2), dtype='float64', buffer=base, offset=8, strides=(4, 8)), base.view('int32')[3::2]))(np.zeros(4, dtype='float64')))(__import__('numpy'))"),
                None,
                None,
            ).unwrap();
            let (owner, row, writer) = (
                fixture.get_item(0).unwrap(),
                fixture.get_item(1).unwrap(),
                fixture.get_item(2).unwrap(),
            );
            let owner = owner.cast::<numpy::PyArray1<f64>>().unwrap();
            let row_array = row.cast::<PyArray2<f64>>().unwrap();
            let writer = writer.cast::<numpy::PyArray1<i32>>().unwrap();
            assert!(row_array.is_c_contiguous());
            assert_eq!(row_array.strides(), &[4, 8]);
            assert_eq!(writer.strides(), &[8]);
            assert_eq!(row_array.data() as usize - owner.data() as usize, 8);
            assert_eq!(writer.data() as usize - owner.data() as usize, 12);

            let write_guard = writer.try_readwrite().unwrap();
            assert!(owner.try_readonly().is_ok(), "owner GCD misses this writer");
            assert!(
                row_array.try_readonly().is_err(),
                "row GCD detects this writer"
            );
            let mut batch = BatchTrajectories::default();
            assert!(
                batch.push(&row).is_err(),
                "batch must preserve the row's conflict"
            );

            drop(write_guard);
            let view = batch.push(&row).unwrap();
            assert_eq!(view.0.as_ptr(), row_array.data().cast_const());
            assert!(batch.bases.is_empty());
            assert!(writer.try_readwrite().is_err());
            drop(batch);
            assert!(writer.try_readwrite().is_ok());
        });
    }

    #[test]
    fn per_view_guard_handles_an_external_owner_or_a_disjoint_writer() {
        Python::initialize();
        Python::attach(|py| {
            let external = py.eval(c_str!("__import__('numpy').frombuffer(bytearray(32), dtype='float64').reshape(2, 2)"), None, None).unwrap();
            let different_dtype = py
                .eval(
                    c_str!(
                        "__import__('numpy').zeros(4, dtype='int64').view('float64').reshape(2, 2)"
                    ),
                    None,
                    None,
                )
                .unwrap();
            let data = py
                .eval(c_str!("__import__('numpy').zeros((2, 2, 2))"), None, None)
                .unwrap();
            let (first, second) = (data.get_item(0).unwrap(), data.get_item(1).unwrap());
            let writer = first
                .cast::<PyArray2<f64>>()
                .unwrap()
                .try_readwrite()
                .unwrap();
            let mut batch = BatchTrajectories::default();
            for object in [&external, &different_dtype, &second] {
                let original = object.cast::<PyArray2<f64>>().unwrap();
                let row = batch.push(object).unwrap();
                assert_eq!(row.0.as_ptr(), original.data().cast_const());
                assert!(original.try_readwrite().is_err());
            }
            assert!(batch.bases.is_empty());
            assert!(batch.rows.iter().all(|row| matches!(row, Row::Direct(_))));
            assert!(batch.push(&first).is_err());
            drop(writer);
        });
    }
}
