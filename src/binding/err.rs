use crate::{RowwiseSide, TrajDistError as CoreError};
use pyo3::{
    exceptions::{PyException, PyMemoryError, PyValueError},
    prelude::*,
};
use pyo3_stub_gen::{
    StubInfo, TypeInfo,
    type_info::{MemberInfo, PyMethodsInfo},
};
use std::any::TypeId;

const ROWWISE_PROPERTIES: [(&str, &str); 3] = [
    ("row", "_row"),
    ("side", "_side"),
    ("category", "_category"),
];

pyo3_stub_gen::create_exception!(
    traj_dist_rs._lib,
    TrajDistError,
    PyValueError,
    "Invalid trajectory-distance inputs or a computation that cannot return a finite distance."
);

pyo3_stub_gen::create_exception!(
    traj_dist_rs._lib,
    RowwiseError,
    TrajDistError,
    "A conversion, validation, or computation failure associated with a row."
);

// create_exception! already submits the class. Supply its read-only members
// separately so the generator merges them into that same class by TypeId.
pyo3_stub_gen::inventory::submit! {
    PyMethodsInfo {
        struct_id: TypeId::of::<RowwiseError>,
        attrs: &[],
        getters: &[
            MemberInfo {
                name: ROWWISE_PROPERTIES[0].0,
                r#type: || TypeInfo::builtin("int"),
                doc: "Zero-based index of the failing row.",
                default: None,
                deprecated: None,
            },
            MemberInfo {
                name: ROWWISE_PROPERTIES[1].0,
                r#type: || {
                    TypeInfo::with_module(
                        "typing.Literal['first', 'second', 'pair']",
                        "typing".into(),
                    )
                },
                doc: "The failing side: 'first', 'second', or 'pair'.",
                default: None,
                deprecated: None,
            },
            MemberInfo {
                name: ROWWISE_PROPERTIES[2].0,
                r#type: || {
                    TypeInfo::with_module(
                        "typing.Literal['conversion', 'invalid_trajectory', 'invalid_params', 'invalid_matrix', 'data_conversion', 'non_finite_result', 'other']",
                        "typing".into(),
                    )
                },
                doc: "Machine-readable failure category.",
                default: None,
                deprecated: None,
            },
        ],
        setters: &[],
        methods: &[],
        file: file!(),
        line: line!(),
        column: column!(),
    }
}

pub(crate) fn fix_rowwise_stub_base(info: &mut StubInfo) {
    const MODULE: &str = "traj_dist_rs._lib";
    let class = info
        .modules
        .get_mut(MODULE)
        .and_then(|module| module.class.get_mut(&TypeId::of::<RowwiseError>()))
        .expect("RowwiseError stub metadata was registered by create_exception!");
    // pyo3-stub-gen 0.17 assumes exception bases are builtins, but this base
    // is another class in the same module. Correct the metadata before rendering.
    class.bases = vec![TypeInfo::locally_defined("TrajDistError", MODULE.into())];
}

pub(crate) fn register_rowwise_error(py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    let class = py.get_type::<RowwiseError>();
    let property = py.import("builtins")?.getattr("property")?;
    let attrgetter = py.import("operator")?.getattr("attrgetter")?;
    for (name, backing) in ROWWISE_PROPERTIES {
        let getter = attrgetter.call1((backing,))?;
        class.setattr(name, property.call1((getter,))?)?;
    }
    module.add("RowwiseError", class)
}

fn new_rowwise_error(
    py: Python<'_>,
    row: usize,
    side: RowwiseSide,
    category: &'static str,
    message: impl std::fmt::Display,
) -> PyResult<PyErr> {
    let side = match side {
        RowwiseSide::First => "first",
        RowwiseSide::Second => "second",
        RowwiseSide::Pair => "pair",
    };
    let err = RowwiseError::new_err(format!("Rowwise failure at row {row} ({side}): {message}"));
    let value = err.value(py);
    value.setattr(ROWWISE_PROPERTIES[0].1, row)?;
    value.setattr(ROWWISE_PROPERTIES[1].1, side)?;
    value.setattr(ROWWISE_PROPERTIES[2].1, category)?;
    Ok(err)
}

pub(crate) fn rowwise_conversion_error(
    py: Python<'_>,
    row: usize,
    side: RowwiseSide,
    cause: PyErr,
) -> PyErr {
    // BaseException subclasses (KeyboardInterrupt, SystemExit, GeneratorExit)
    // and MemoryError are control flow/resource failures, not invalid input;
    // surface them unchanged instead of wrapping them in RowwiseError.
    if !cause.is_instance_of::<PyException>(py) || cause.is_instance_of::<PyMemoryError>(py) {
        return cause;
    }
    // Do not call user-defined __str__ on the original exception. Python
    // displays its full details through the explicit cause.
    match new_rowwise_error(py, row, side, "conversion", "trajectory conversion failed") {
        Ok(err) => {
            err.set_cause(py, Some(cause));
            err
        }
        Err(err) => err,
    }
}

pub(crate) fn rowwise_entry_error(
    py: Python<'_>,
    row: usize,
    side: RowwiseSide,
    source: CoreError,
) -> PyErr {
    let category = match source {
        CoreError::InvalidTrajectory { .. } => "invalid_trajectory",
        CoreError::InvalidParams(_) => "invalid_params",
        CoreError::InvalidMatrix(_) | CoreError::InvalidMatrixCell { .. } => "invalid_matrix",
        CoreError::DataConversionError(_) => "data_conversion",
        CoreError::NonFiniteResult(_) => "non_finite_result",
        _ => "other",
    };
    new_rowwise_error(py, row, side, category, source).unwrap_or_else(|err| err)
}

pub(crate) fn map_rowwise_error(py: Python<'_>, err: CoreError) -> PyErr {
    match err {
        CoreError::RowwiseFailure { row, side, source } => {
            rowwise_entry_error(py, row, side, *source)
        }
        err => err.into(),
    }
}

impl From<crate::TrajDistError> for PyErr {
    fn from(err: crate::TrajDistError) -> PyErr {
        TrajDistError::new_err(err.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TrajectoryIssue, TrajectoryLocation};

    fn assert_rowwise_properties(
        py: Python<'_>,
        err: &PyErr,
        row: usize,
        side: &str,
        category: &str,
    ) {
        assert!(err.get_type(py).is(py.get_type::<RowwiseError>()));
        let value = err.value(py);
        assert_eq!(
            value.getattr("row").unwrap().extract::<usize>().unwrap(),
            row
        );
        assert_eq!(
            value.getattr("side").unwrap().extract::<String>().unwrap(),
            side
        );
        assert_eq!(
            value
                .getattr("category")
                .unwrap()
                .extract::<String>()
                .unwrap(),
            category
        );
    }

    #[test]
    fn rowwise_error_mappers_preserve_frozen_categories_and_context() {
        Python::initialize();
        Python::attach(|py| {
            // This is the only test that installs the descriptors. Read the
            // same public properties as Python callers, not the backing fields.
            let module = PyModule::new(py, "test_err").unwrap();
            register_rowwise_error(py, &module).unwrap();

            for (source, category) in [
                (CoreError::InvalidParams("x".into()), "invalid_params"),
                (CoreError::InvalidMatrix("x".into()), "invalid_matrix"),
                (
                    CoreError::InvalidMatrixCell {
                        index: 0,
                        value: f64::NAN,
                    },
                    "invalid_matrix",
                ),
                (
                    CoreError::DataConversionError("x".into()),
                    "data_conversion",
                ),
                (
                    CoreError::NonFiniteResult(f64::INFINITY),
                    "non_finite_result",
                ),
                (
                    CoreError::InvalidTrajectory {
                        location: TrajectoryLocation::SecondInput,
                        issue: TrajectoryIssue::Empty,
                    },
                    "invalid_trajectory",
                ),
                (CoreError::UncertainFrechetDecision, "other"),
            ] {
                let err = rowwise_entry_error(py, 3, RowwiseSide::Second, source);
                assert_rowwise_properties(py, &err, 3, "second", category);
                assert!(err.cause(py).is_none());
            }

            let err = map_rowwise_error(
                py,
                CoreError::RowwiseFailure {
                    row: 7,
                    side: RowwiseSide::Pair,
                    source: Box::new(CoreError::InvalidMatrix("x".into())),
                },
            );
            assert_rowwise_properties(py, &err, 7, "pair", "invalid_matrix");
            assert!(err.cause(py).is_none());

            for err in [
                PyErr::from(CoreError::InvalidParams("x".into())),
                map_rowwise_error(py, CoreError::InvalidParams("x".into())),
            ] {
                assert!(err.get_type(py).is(py.get_type::<TrajDistError>()));
            }

            let cause = PyValueError::new_err("x");
            let original = cause.value(py).clone();
            let err = rowwise_conversion_error(py, 2, RowwiseSide::First, cause);
            assert_rowwise_properties(py, &err, 2, "first", "conversion");
            assert!(err.value(py).getattr("__cause__").unwrap().is(original));
        });
    }

    #[test]
    fn rowwise_conversion_error_propagates_control_flow_and_memory_errors() {
        use pyo3::exceptions::{
            PyGeneratorExit, PyKeyboardInterrupt, PyMemoryError, PyRuntimeError, PySystemExit,
        };

        Python::initialize();
        Python::attach(|py| {
            let module = PyModule::new(py, "test_err_control_flow").unwrap();
            register_rowwise_error(py, &module).unwrap();

            for cause in [
                PyKeyboardInterrupt::new_err("stop"),
                PySystemExit::new_err("exit"),
                PyGeneratorExit::new_err("close"),
                PyMemoryError::new_err("oom"),
            ] {
                let expected = cause.value(py).clone();
                let err = rowwise_conversion_error(py, 4, RowwiseSide::Second, cause);
                assert!(err.value(py).is(&expected));
                assert!(!err.is_instance_of::<RowwiseError>(py));
            }

            let cause = PyRuntimeError::new_err("ordinary");
            let original = cause.value(py).clone();
            let err = rowwise_conversion_error(py, 4, RowwiseSide::Second, cause);
            assert_rowwise_properties(py, &err, 4, "second", "conversion");
            assert!(err.value(py).getattr("__cause__").unwrap().is(original));
        });
    }
}
