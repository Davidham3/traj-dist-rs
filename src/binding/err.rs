use pyo3::{PyErr, exceptions::PyValueError};

use crate::err::TrajDistError;

impl From<TrajDistError> for PyErr {
    fn from(err: TrajDistError) -> PyErr {
        PyValueError::new_err(err.to_string())
    }
}
