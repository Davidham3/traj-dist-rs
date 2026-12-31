use std::io::IsTerminal;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use traj_dist_rs::{
    DistanceAlgorithm, DistanceType, Metric, RowwiseOptions, RowwiseSide, TrajDistError,
    TrajectoryIssue, TrajectoryLocation, rowwise,
};

type Trajectories = Vec<Vec<[f64; 2]>>;

fn dtw() -> Metric {
    Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean).unwrap()
}

fn ragged_inputs(n: usize, heavy_row: Option<usize>) -> (Trajectories, Trajectories) {
    (0..n)
        .map(|row| {
            let (a, b) = if heavy_row == Some(row) {
                (769, 587)
            } else {
                (1 + row % 9, 1 + (row * 3 + 2) % 11)
            };
            let trajectory = |len, offset| {
                (0..len)
                    .map(|point| {
                        [
                            -122.0 + 0.013 * row as f64 + 0.0003 * point as f64 + offset,
                            37.0 + 0.0007 * (point % 23) as f64,
                        ]
                    })
                    .collect::<Vec<_>>()
            };
            (trajectory(a, 0.0), trajectory(b, 0.002 * (row + 1) as f64))
        })
        .unzip()
}

fn reference(first: &[Vec<[f64; 2]>], second: &[Vec<[f64; 2]>], metric: &Metric) -> Vec<f64> {
    first
        .iter()
        .zip(second)
        .map(|(a, b)| metric.distance(a, b).unwrap())
        .collect()
}

fn assert_same_bits(actual: &[f64], expected: &[f64], context: impl std::fmt::Debug) {
    assert_eq!(actual.len(), expected.len(), "{context:?}");
    for (row, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "{context:?}, row {row}: actual {actual}, expected {expected}"
        );
    }
}

#[test]
fn chunk_sizes_preserve_bits_on_ragged_and_skewed_workloads() {
    for (n, heavy_row) in [(1, None), (2, None), (23, None), (23, Some(7))] {
        let (first, second) = ragged_inputs(n, heavy_row);
        for (algorithm, distance_type) in [
            (DistanceAlgorithm::Dtw, DistanceType::Euclidean),
            (DistanceAlgorithm::Dtw, DistanceType::Spherical),
            (DistanceAlgorithm::DiscreteFrechet, DistanceType::Euclidean),
        ] {
            let metric = Metric::new(algorithm, distance_type).unwrap();
            let expected = reference(&first, &second, &metric);
            let serial = rowwise(&first, &second, &metric, RowwiseOptions::default()).unwrap();
            assert_same_bits(&serial, &expected, (&metric, n, heavy_row));
            for parallel in [false, true] {
                // Seven leaves a two-row tail when n is 23.
                for chunk_size in [None, Some(1), Some(7), Some(n), Some(n + 17)] {
                    let options = RowwiseOptions {
                        parallel,
                        show_progress: false,
                        chunk_size,
                    };
                    let actual = rowwise(&first, &second, &metric, options).unwrap();
                    assert_same_bits(&actual, &serial, (&metric, n, heavy_row, options));
                }
            }
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn auto_chunks_preserve_bits_in_different_rayon_pools() {
    let (first, second) = ragged_inputs(23, Some(7));
    let metric = dtw();
    let serial = rowwise(&first, &second, &metric, RowwiseOptions::default()).unwrap();
    let options = RowwiseOptions {
        parallel: true,
        ..RowwiseOptions::default()
    };
    for threads in [1, 2, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            assert_eq!(rayon::current_num_threads(), threads);
            let actual = rowwise(&first, &second, &metric, options).unwrap();
            assert_same_bits(&actual, &serial, threads);
        });
    }
}

#[test]
fn zero_chunk_is_a_collection_error_before_trajectory_validation() {
    let valid = [[[0.0, 0.0]]];
    let invalid = [[[f64::NAN, 0.0]]];
    let metric = dtw();
    for parallel in [false, true] {
        let options = RowwiseOptions {
            parallel,
            show_progress: false,
            chunk_size: Some(0),
        };
        for first in [&valid, &invalid] {
            let result = rowwise(first, &valid, &metric, options);
            assert!(
                matches!(&result, Err(TrajDistError::InvalidParams(message)) if message.contains("chunk_size")),
                "{options:?}: {result:?}"
            );
        }
    }
}

const CHILD_CASE: &str = "TRAJ_DIST_RS_ROWWISE_CHUNKING_CHILD_CASE";
const CHILD_COMPLETE: &str = "rowwise child assertions passed\n";
const ROWS: usize = 9;
const BAD_ROW: usize = 5;

// This is also discovered by the ordinary test harness; only an exact re-exec
// with CHILD_CASE set runs a scenario. It never starts another subprocess.
#[test]
fn rowwise_child_entrypoint() {
    let Some(case) = std::env::var_os(CHILD_CASE) else {
        return;
    };
    let (mode, parallel) = case
        .to_str()
        .and_then(|case| case.rsplit_once('-'))
        .expect("child scenario is mode-serial or mode-parallel");
    let parallel = match parallel {
        "serial" => false,
        "parallel" => true,
        other => panic!("unknown child execution mode: {other}"),
    };
    assert!(!std::io::stderr().is_terminal());
    let mut first = [[[0.0, 0.0]]; ROWS];
    let mut second = std::array::from_fn::<_, ROWS, _>(|row| [[(row + 1) as f64, 0.0]]);
    let expected = std::array::from_fn::<_, ROWS, _>(|row| (row + 1) as f64);
    let metric = dtw();
    let mut options = RowwiseOptions {
        parallel,
        show_progress: true,
        chunk_size: Some(2),
    };

    match mode {
        "default" => {
            let options = RowwiseOptions::default();
            assert!(!options.parallel);
            assert!(!options.show_progress);
            assert_eq!(options.chunk_size, None);
            let actual = rowwise(&first, &second, &metric, options).unwrap();
            assert_same_bits(&actual, &expected, case);
        }
        "warning" => {
            options.show_progress = false;
            // A clean process makes the once flag deterministic. Two successful
            // calls show that the fallback computes the same ordered result.
            for _ in 0..2 {
                let actual = rowwise(&first, &second, &metric, options).unwrap();
                assert_same_bits(&actual, &expected, &case);
            }
        }
        "success" => {
            let actual = rowwise(&first, &second, &metric, options).unwrap();
            assert_same_bits(&actual, &expected, case);
        }
        "preflight" | "runtime" => {
            // Both finite inputs pass validation, but their distance overflows
            // (see the single-pair fixture in tests/boundary_v2.rs).
            first[BAD_ROW][0][0] = f64::MAX;
            second[BAD_ROW][0][0] = -f64::MAX;
            if mode == "preflight" {
                // A NaN after the overflow row must win if all rows are checked
                // before the first distance is computed.
                second[BAD_ROW + 1][0][0] = f64::NAN;
            }
            let err = rowwise(&first, &second, &metric, options)
                .expect_err("a failed call must not return even a partial array");
            if mode == "preflight" {
                assert!(
                    matches!(&err, TrajDistError::RowwiseFailure { row, side: RowwiseSide::Second, source }
                        if *row == BAD_ROW + 1 && matches!(**source, TrajDistError::InvalidTrajectory {
                            location: TrajectoryLocation::SecondInput,
                            issue: TrajectoryIssue::NonFiniteCoordinate { index: 0, value },
                        } if value.is_nan())),
                    "unexpected preflight failure: {err:?}"
                );
            } else {
                assert!(
                    matches!(&err, TrajDistError::RowwiseFailure { row: BAD_ROW, side: RowwiseSide::Pair, source }
                        if matches!(**source, TrajDistError::NonFiniteResult(_))),
                    "unexpected runtime failure: {err:?}"
                );
            }
        }
        other => panic!("unknown child scenario: {other}"),
    }
    eprint!("{CHILD_COMPLETE}");
}

fn child_stderr(case: &str) -> String {
    let log = tempfile::NamedTempFile::new().unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "rowwise_child_entrypoint", "--nocapture"])
        .env(CHILD_CASE, case)
        .env("RAYON_NUM_THREADS", "4")
        .stdout(Stdio::null())
        .stderr(Stdio::from(log.reopen().unwrap()))
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            child.wait().unwrap();
            let stderr = std::fs::read_to_string(log.path()).unwrap();
            panic!("child {case} timed out; stderr:\n{stderr}");
        }
        thread::sleep(Duration::from_millis(10));
    };
    let stderr = std::fs::read_to_string(log.path()).unwrap();
    assert!(
        status.success(),
        "child {case} exited with {status}; stderr:\n{stderr}"
    );
    // An incorrect --exact filter exits successfully without running any tests.
    stderr
        .strip_suffix(CHILD_COMPLETE)
        .unwrap_or_else(|| {
            panic!("child {case} did not complete its assertions; stderr:\n{stderr}")
        })
        .to_owned()
}

#[test]
fn default_options_are_quiet() {
    let stderr = child_stderr("default-serial");
    assert!(stderr.is_empty(), "default options wrote stderr:\n{stderr}");
}

#[test]
fn parallel_request_warns_once_only_when_parallel_is_disabled() {
    let stderr = child_stderr("warning-parallel");
    if cfg!(feature = "parallel") {
        assert!(
            stderr.is_empty(),
            "parallel wrote unexpected stderr:\n{stderr}"
        );
    } else {
        let lines = stderr.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 1, "fallback stderr:\n{stderr}");
        assert!(
            lines[0].contains("parallel = true requested")
                && lines[0].contains("without the `parallel` feature")
                && lines[0].contains("running sequentially"),
            "unexpected fallback warning:\n{stderr}"
        );
    }
}

#[test]
fn progress_reports_every_row_on_success_or_is_a_noop() {
    for case in ["success-serial", "success-parallel"] {
        let stderr = child_stderr(case);
        let progress = stderr
            .lines()
            .filter(|line| line.starts_with("[progress]"))
            .collect::<Vec<_>>();
        if cfg!(feature = "progress") {
            let done = progress
                .into_iter()
                .filter(|line| line.starts_with("[progress] done:"))
                .collect::<Vec<_>>();
            assert_eq!(
                done,
                [format!("[progress] done: {ROWS}/{ROWS}")],
                "{case} stderr:\n{stderr}"
            );
        } else {
            assert!(progress.is_empty(), "{case} stderr:\n{stderr}");
        }
    }
}

#[test]
fn preflight_nan_wins_without_progress() {
    for case in ["preflight-serial", "preflight-parallel"] {
        let stderr = child_stderr(case);
        assert!(!stderr.contains("[progress]"), "{case} stderr:\n{stderr}");
    }
}

#[test]
fn runtime_pair_failure_does_not_report_completion() {
    for case in ["runtime-serial", "runtime-parallel"] {
        let stderr = child_stderr(case);
        assert!(
            !stderr.contains("[progress] done:"),
            "{case} stderr:\n{stderr}"
        );
        if !cfg!(feature = "progress") {
            assert!(!stderr.contains("[progress]"), "{case} stderr:\n{stderr}");
        }
    }
}
