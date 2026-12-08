use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use std::marker::PhantomData;

use crate::binding::sequence::types::PointRef;
use crate::err::TrajDistError;
use crate::traits::CoordSequence;

/// Holds the underlying data pointer of NumPy array, achieving zero-copy access to the entire trajectory
#[derive(Debug, Clone, Copy)]
pub struct TrajectoryRef<'a> {
    data_ptr: *const f64,
    len: usize,
    _phantom: PhantomData<&'a f64>,
}

// SAFETY: TrajectoryRef only contains a pointer to immutable NumPy array data
// that is guaranteed to be valid for the lifetime 'a. The pointer is never
// dereferenced mutably, so it's safe to share between threads.
unsafe impl<'a> Send for TrajectoryRef<'a> {}
unsafe impl<'a> Sync for TrajectoryRef<'a> {}

impl<'a> TrajectoryRef<'a> {
    pub fn new(array: PyReadonlyArray2<'a, f64>) -> Result<Self, TrajDistError> {
        let shape = array.shape();
        if shape.len() != 2 || shape[1] != 2 {
            return Err(TrajDistError::DataConvertionError(format!(
                "Numpy array must have a shape of (N, 2), but got {:?}",
                shape
            )));
        }
        // Check if array is contiguous
        let view = array.as_array();
        if view.is_standard_layout() {
            Ok(Self {
                data_ptr: view.as_ptr(),
                len: shape[0],
                _phantom: PhantomData,
            })
        } else {
            Err(TrajDistError::DataConvertionError(
                "Numpy array must be contiguous (C-order)".to_string(),
            ))
        }
    }

    /// Rebuild the borrowed slice that `new` took the pointer from.
    ///
    /// # Safety
    ///
    /// `data_ptr` and `len` are only ever written by [`TrajectoryRef::new`], which
    /// takes the pointer from a `PyReadonlyArray2<'a, f64>` it has just checked is
    /// C-order (`is_standard_layout`), so the `len * 2` cells starting there are
    /// that array's own contiguous buffer. `'a` is the Python lifetime the read-only
    /// borrow is registered against - the object cannot be dropped or resized while
    /// it is held - and `PhantomData<&'a f64>` is what makes the borrow checker
    /// apply it to this struct, so the slice cannot outlive the buffer. Nothing
    /// writes through the pointer; the array was borrowed read-only.
    ///
    /// There is no safe way to express this field. The safe accessors
    /// (`PyReadonlyArray::as_array`, `PyReadonlyArray::as_slice`) both tie the view
    /// they hand back to `&self`, so it dies at the end of `new` - returning it is
    /// `E0515` either way. Keeping the guard instead would need a self-referential
    /// struct, and passing a borrowed view through `CoordSequence::Coord =
    /// PointRef<'a>` would mean generalising the trait across the kernels. Storing
    /// the pointer plus `PhantomData` is the price of zero-copy here, which is why
    /// this `unsafe` stays while the ones in the `*_with_matrix` entry points moved
    /// into `crate::binding::with_flat_cells`.
    #[inline(always)]
    fn get_data(&self) -> &'a [f64] {
        // SAFETY: see above; pointer and length both come from a live, C-order,
        // read-only array borrowed for 'a.
        unsafe { std::slice::from_raw_parts(self.data_ptr, self.len * 2) }
    }
}

impl<'a> CoordSequence for TrajectoryRef<'a> {
    type Coord = PointRef<'a>;

    fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    fn get(&self, idx: usize) -> Self::Coord {
        PointRef::new(self.get_data(), idx)
    }
}
