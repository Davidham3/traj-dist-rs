use pyo3::{PyErr, exceptions::PyValueError};

pyo3_stub_gen::create_exception!(
    traj_dist_rs._lib,
    TrajDistError,
    PyValueError,
    "Invalid trajectory-distance inputs or a computation that cannot return a finite distance."
);

impl From<crate::TrajDistError> for PyErr {
    fn from(err: crate::TrajDistError) -> PyErr {
        TrajDistError::new_err(err.to_string())
    }
}
