use numpy::{
    Ix2, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::{
    Bound, PyAny, PyErr,
    exceptions::{PyMemoryError, PyTypeError},
    ffi,
    types::{PyAnyMethods, PyList, PySequence, PySequenceMethods},
};

use crate::{
    binding::err::TrajDistError,
    traits::{AsCoord, CoordSequence},
};

/// A point in a borrowed flat trajectory, without copying the coordinates.
#[derive(Clone, Copy)]
pub struct PointRef<'a>(&'a [f64]);

impl AsCoord for PointRef<'_> {
    #[inline(always)]
    fn x(&self) -> f64 {
        self.0[0]
    }

    #[inline(always)]
    fn y(&self) -> f64 {
        self.0[1]
    }
}

/// Only the native slice travels to detached Rayon workers. The caller keeps
/// the NumPy read guard (or the list's owned buffer) alive on its side.
pub struct TrajectoryRef<'a>(pub(super) &'a [f64]);

pub(super) fn numpy_trajectory<'a, 's>(
    seq: &'s Bound<'a, PyAny>,
) -> Result<&'s Bound<'a, PyArray2<f64>>, PyErr> {
    let array = crate::binding::aligned_f64_array::<Ix2>("trajectory", seq)?;
    let shape = array.shape();
    if shape[1] != 2 {
        return Err(TrajDistError::new_err(format!(
            "Numpy array must have a shape of (N, 2), but got {shape:?}"
        )));
    }
    if !array.is_c_contiguous() {
        return Err(TrajDistError::new_err(
            "Numpy array must be contiguous (C-order)",
        ));
    }
    Ok(array)
}

impl<'a> CoordSequence for TrajectoryRef<'a> {
    type Coord = PointRef<'a>;

    fn len(&self) -> usize {
        self.0.len() / 2
    }

    #[inline(always)]
    fn get(&self, idx: usize) -> Self::Coord {
        let index = idx * 2;
        PointRef(&self.0[index..index + 2])
    }
}

pub enum PyTrajectoryType<'a> {
    Numpy(PyReadonlyArray2<'a, f64>),
    Owned(Vec<[f64; 2]>),
}

impl<'a> TryFrom<&Bound<'a, PyAny>> for PyTrajectoryType<'a> {
    type Error = PyErr;

    fn try_from(seq: &Bound<'a, PyAny>) -> Result<Self, Self::Error> {
        if seq.is_instance_of::<PyUntypedArray>() {
            Self::borrow_numpy(numpy_trajectory(seq)?)
        } else if seq.is_instance_of::<PyList>() {
            let declared_len = seq.len()?;
            let mut points: Vec<[f64; 2]> = Vec::new();
            points.try_reserve_exact(declared_len).map_err(|err| {
                PyMemoryError::new_err(format!("cannot allocate trajectory point buffer: {err}"))
            })?;
            for point in seq.try_iter()? {
                let point = point?;
                // Use the same protocol check as PyO3's fixed-array extraction.
                // SAFETY: the live Python object is attached, and a positive
                // PySequence_Check permits the PySequence C-API operations below.
                if unsafe { ffi::PySequence_Check(point.as_ptr()) } == 0 {
                    return Err(PyTypeError::new_err("trajectory point must be a sequence"));
                }
                let point = unsafe { point.cast_unchecked::<PySequence>() };
                let len = point.len()?;
                if len != 2 {
                    return Err(TrajDistError::new_err(format!(
                        "expected a point with exactly 2 coordinates, got {len}"
                    )));
                }
                let coords = [point.get_item(0)?.extract()?, point.get_item(1)?.extract()?];
                if points.len() == points.capacity() {
                    points.try_reserve(1).map_err(|err| {
                        PyMemoryError::new_err(format!(
                            "cannot grow trajectory point buffer: {err}"
                        ))
                    })?;
                }
                points.push(coords);
            }
            Ok(Self::Owned(points))
        } else {
            Err(PyTypeError::new_err(
                "trajectory must be a 2D numpy.ndarray of float64 or a list of XY points",
            ))
        }
    }
}

impl<'a> PyTrajectoryType<'a> {
    pub(super) fn borrow_numpy(array: &Bound<'a, PyArray2<f64>>) -> Result<Self, PyErr> {
        array
            .try_readonly()
            .map(Self::Numpy)
            .map_err(|err| TrajDistError::new_err(format!("cannot borrow trajectory: {err}")))
    }

    pub fn view(&self) -> TrajectoryRef<'_> {
        TrajectoryRef(match self {
            // Conversion checked dtype, shape, alignment and C order. Array
            // metadata and data must not be mutated by the caller mid-call.
            Self::Numpy(array) => array.as_slice().expect("validated C-order trajectory"),
            Self::Owned(points) => points.as_flattened(),
        })
    }
}
