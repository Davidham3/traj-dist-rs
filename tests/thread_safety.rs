//! Static thread-safety assertions for the data behind the Python bindings.
//!
//! pyo3 requires every `#[pyclass]` to be `Send` (the interpreter may drop an
//! object on a thread other than the one that created it) and `Sync` (several
//! threads may read it at once). Both bounds are enforced by generated code, so
//! a violation is a compile error rather than a test failure - which also means
//! the guarantee is invisible in the test suite until someone looks for it. This
//! file makes it explicit, because the data behind `DpResult` and `Metric` is
//! exactly what a free-threaded build would share between threads.
//!
//! The two `#[pyclass]` wrappers are newtypes over the types asserted here
//! (`PyDpResult { inner: DpResult }`, `PyMetric { inner: Metric }`), so proving
//! the inner types proves the wrappers without compiling the `python-binding`
//! feature.
//!
//! The assertions are compile-time on purpose. A `#[test]` that only checks a
//! marker trait passes identically when the bound is not being tested, so it
//! cannot be trusted; what is checked here is the type, at compile time, on every
//! `cargo test`.
//!
//! What this does *not* prove: that the Python API behaves correctly under
//! concurrent calls. That is `py_tests/test_free_threaded.py`, which needs an
//! interpreter built with `Py_GIL_DISABLED=1`.

use traj_dist_rs::{DistanceAlgorithm, DistanceType, DpResult, Metric, Scratch, pdist};

fn assert_send_sync<T: Send + Sync>() {}
fn assert_send<T: Send>() {}

#[test]
fn dp_result_backing_storage_is_send_and_sync() {
    assert_send_sync::<DpResult>();
    // The payload rather than the wrapper: a DpResult is one f64 plus an owned
    // matrix, so there is nothing in it for two threads to fight over.
    assert_send_sync::<Option<Vec<f64>>>();
}

#[test]
fn metric_backing_storage_is_send_and_sync() {
    assert_send_sync::<Metric>();
    assert_send_sync::<DistanceAlgorithm>();
    assert_send_sync::<DistanceType>();
}

#[test]
fn scratch_is_send_but_not_shared() {
    assert_send::<Scratch>();
}

#[test]
fn one_metric_serves_threads_each_with_own_scratch() {
    let metric = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean)
        .expect("DTW/Euclidean is a valid combination");
    let a: Vec<[f64; 2]> = (0..12).map(|i| [i as f64 * 0.1, i as f64 * 0.2]).collect();
    let b: Vec<[f64; 2]> = (0..9).map(|i| [i as f64 * 0.15, i as f64 * 0.1]).collect();
    let expected = metric.distance(&a, &b).unwrap();

    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| {
                let mut scratch = Scratch::new();
                for _ in 0..10 {
                    let got = metric.distance_with_scratch(&mut scratch, &a, &b).unwrap();
                    assert_eq!(got.to_bits(), expected.to_bits());
                }
            });
        }
    });
}

#[test]
fn one_metric_can_serve_many_callers_at_once() {
    // `Sync` is what lets a single `Metric` serve concurrent `pdist` calls.
    // Exercise it with real threads: the closures borrow the metric instead of
    // cloning it, so the body only compiles and runs while `Metric: Sync`.
    let metric = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean)
        .expect("DTW/Euclidean is a valid combination");

    let trajectories: Vec<Vec<[f64; 2]>> = (0..8)
        .map(|k| {
            (0..24)
                .map(|i| [k as f64 + 0.1 * i as f64, 0.2 * i as f64])
                .collect()
        })
        .collect();

    let expected = pdist(
        &trajectories,
        &metric,
        traj_dist_rs::BatchOptions::default(),
    )
    .expect("sequential pdist");

    // Scoped threads: they borrow `metric` and `trajectories`, which is the whole
    // point, and `scope` joins them before those borrows can end.
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    pdist(
                        &trajectories,
                        &metric,
                        traj_dist_rs::BatchOptions::default(),
                    )
                    .expect("concurrent pdist")
                })
            })
            .collect();

        for handle in handles {
            let got = handle.join().expect("a worker thread panicked");
            assert_eq!(
                got, expected,
                "one Metric shared across threads must produce the same distances"
            );
        }
    });
}

#[test]
fn hyperparameters_are_frozen_at_construction() {
    // A shared `Metric` cannot be reconfigured through a `&self` method: the
    // epsilon lives in the enum variant, so a read-only borrow is the only kind
    // there is. This is the reason no lock is needed to share one across threads.
    fn eps(metric: &Metric) -> f64 {
        match metric.algorithm() {
            DistanceAlgorithm::Lcss { eps } => eps,
            other => panic!("expected an LCSS metric, got {other:?}"),
        }
    }

    let metric = Metric::new(
        DistanceAlgorithm::Lcss { eps: 5.0 },
        DistanceType::Euclidean,
    )
    .expect("LCSS/Euclidean is a valid combination");

    std::thread::scope(|scope| {
        let readers: Vec<_> = (0..4).map(|_| scope.spawn(|| eps(&metric))).collect();
        for reader in readers {
            assert_eq!(reader.join().expect("a reader thread panicked"), 5.0);
        }
    });
    assert_eq!(eps(&metric), 5.0);
}
