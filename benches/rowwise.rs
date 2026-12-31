//! End-to-end benchmark using only the public Rust API.
//!
//! Run: `cargo bench --bench rowwise --features parallel`.
//! Smoke run: `ROWWISE_BENCH_QUICK=1 cargo bench --bench rowwise --features parallel`.
//! To archive stdout, pipe it to `tee benchmark_output/rowwise_benchmark.txt`.
//! The `ROWWISE_BENCH_{SMALL_ROWS,LARGE_ROWS,SOWD_ROWS,CHUNK,WARMUPS,SAMPLES}`
//! overrides are optional; stdout records their effective values. Use
//! `RAYON_NUM_THREADS` to control Rayon and `ROWWISE_BENCH_POWER_PROFILE`
//! to record a power profile if it cannot be read from sysfs.

use std::env;
use std::hint::black_box;
use std::time::{Duration, Instant};

use traj_dist_rs::{
    DistanceAlgorithm, DistanceType, Metric, RowwiseOptions, Scratch, SowdLatticeScope, rowwise,
};

struct Config {
    quick: bool,
    small_rows: usize,
    large_rows: usize,
    sowd_rows: usize,
    chunk: usize,
    warmups: usize,
    samples: usize,
}

fn override_usize(key: &str, default: usize, min: usize) -> usize {
    match env::var(key) {
        Err(env::VarError::NotPresent) => default,
        value => value
            .ok()
            .and_then(|raw| raw.parse::<usize>().ok())
            .filter(|&n| n >= min)
            .unwrap_or_else(|| panic!("{key} must be an integer >= {min}")),
    }
}

impl Config {
    fn from_env() -> Self {
        let quick = env::var("ROWWISE_BENCH_QUICK").as_deref() == Ok("1");
        Self {
            quick,
            small_rows: override_usize(
                "ROWWISE_BENCH_SMALL_ROWS",
                if quick { 32 } else { 1000 },
                3,
            ),
            large_rows: override_usize(
                "ROWWISE_BENCH_LARGE_ROWS",
                if quick { 96 } else { 5000 },
                3,
            ),
            sowd_rows: override_usize("ROWWISE_BENCH_SOWD_ROWS", if quick { 16 } else { 128 }, 3),
            chunk: override_usize("ROWWISE_BENCH_CHUNK", 32, 2),
            warmups: override_usize("ROWWISE_BENCH_WARMUPS", 1, 0),
            samples: override_usize("ROWWISE_BENCH_SAMPLES", if quick { 3 } else { 5 }, 1),
        }
    }
}

#[derive(Clone, Copy)]
enum Shape {
    Uniform(usize),
    Ragged,
    Skewed,
    Local,
}

impl Shape {
    fn lengths(self, row: usize, n: usize) -> (usize, usize) {
        match self {
            Self::Uniform(len) => (len, len),
            Self::Ragged => (8 + row % 57, 8 + (row % 57 * 17 + 11) % 57),
            // Cluster the long pairs so larger chunks may concentrate their work.
            Self::Skewed if (n / 4..n / 4 + 4).contains(&row) => (256, 256),
            Self::Skewed => (16, 16),
            Self::Local => (8, 8),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Uniform(_) => "uniform",
            Self::Ragged => "ragged",
            Self::Skewed => "skewed",
            Self::Local => "local",
        }
    }
}

type Tracks = Vec<Vec<[f64; 2]>>;

struct Workload {
    id: &'static str,
    shape: Shape,
    first: Tracks,
    second: Tracks,
}

impl Workload {
    fn new(id: &'static str, shape: Shape, n: usize) -> Self {
        let (first, second) = (0..n)
            .map(|row| {
                let (a, b) = shape.lengths(row, n);
                (
                    trajectory(a, row * 2, matches!(shape, Shape::Local)),
                    trajectory(b, row * 2 + 1, matches!(shape, Shape::Local)),
                )
            })
            .unzip();
        Self {
            id,
            shape,
            first,
            second,
        }
    }

    fn len(&self) -> usize {
        self.first.len()
    }

    fn describe(&self) {
        let lengths = self.first.iter().chain(&self.second).map(Vec::len);
        let min = lengths.clone().min().unwrap();
        let max = lengths.max().unwrap();
        let heavy = if matches!(self.shape, Shape::Skewed) {
            self.first.iter().filter(|track| track.len() == 256).count()
        } else {
            0
        };
        println!(
            "workload\t{}\t{}\t{}\t{min}\t{max}\t{heavy}",
            self.id,
            self.shape.label(),
            self.len()
        );
    }
}

fn trajectory(len: usize, seed: usize, local: bool) -> Vec<[f64; 2]> {
    (0..len)
        .map(|point| {
            let offset = point as f64 * 0.13
                + (seed % 97) as f64 * 0.059
                + ((point * 17 + seed % 11 * 31) % 11) as f64 * 0.017;
            if local {
                // Offset the two local routes by about one precision-5 cell so
                // neither precision collapses to a one-cell zero-distance test.
                let lane = (seed % 2) as f64 * 0.048;
                [-122.42 + lane + offset * 0.013, 37.77 + offset * 0.011]
            } else {
                [-120.0 + offset * 0.4, 30.0 + offset * 0.25]
            }
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Method {
    Native,
    Rowwise {
        parallel: bool,
        chunk: Option<usize>,
    },
}

impl Method {
    const SERIAL: Self = Self::Rowwise {
        parallel: false,
        chunk: None,
    };

    fn run(self, metric: &Metric, first: &[Vec<[f64; 2]>], second: &[Vec<[f64; 2]>]) -> Vec<f64> {
        match self {
            Self::Native => {
                let mut scratch = Scratch::new();
                let mut result = Vec::with_capacity(first.len());
                for (a, b) in first.iter().zip(second) {
                    result.push(
                        metric
                            .distance_with_scratch(&mut scratch, a, b)
                            .unwrap_or_else(|err| {
                                panic!("native {metric} failed at row {}: {err}", result.len())
                            }),
                    );
                }
                result
            }
            Self::Rowwise { parallel, chunk } => rowwise(
                first,
                second,
                metric,
                RowwiseOptions {
                    parallel,
                    chunk_size: chunk,
                    ..RowwiseOptions::default()
                },
            )
            .unwrap_or_else(|err| {
                panic!("rowwise {metric} (parallel={parallel}, chunk={chunk:?}) failed: {err}")
            }),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Native => "native_scratch",
            Self::Rowwise {
                parallel: false, ..
            } => "rowwise_serial",
            Self::Rowwise { parallel: true, .. } => "rowwise_parallel",
        }
    }
}

// Include serial chunk checks even without Rayon; serial mode accepts all four sizes.
fn chunks(n: usize, requested: usize) -> [Option<usize>; 4] {
    [None, Some(1), Some(requested.min(n - 1)), Some(n)]
}

fn equal_bits(label: &str, expected: &[f64], actual: &[f64]) {
    assert_eq!(
        expected.len(),
        actual.len(),
        "precheck failed ({label}): length mismatch"
    );
    for (row, (a, b)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "precheck failed ({label}), row {row}: expected {a}, got {b}"
        );
    }
}

fn precheck(data: &Workload, metric: &Metric, chunk: usize, expected: &[f64], label: &str) {
    for chunk in chunks(data.len(), chunk) {
        let check = |parallel| {
            let result = Method::Rowwise { parallel, chunk }.run(metric, &data.first, &data.second);
            equal_bits(
                &format!(
                    "{metric}/{} {label}: parallel={parallel} chunk={chunk:?}",
                    data.id
                ),
                expected,
                &result,
            );
        };
        check(false);
        #[cfg(feature = "parallel")]
        check(true);
    }
}

const SOWD_SCOPES: [(&str, SowdLatticeScope); 3] = [
    ("auto", SowdLatticeScope::Auto),
    ("shared", SowdLatticeScope::Shared),
    ("per_pair", SowdLatticeScope::PerPair),
];

fn sowd_precheck(data: &Workload, precision: usize, chunk: usize) {
    let shared = Metric::sowd(precision, SowdLatticeScope::Shared).unwrap();
    let per_pair = Metric::sowd(precision, SowdLatticeScope::PerPair).unwrap();
    let shared_values = Method::SERIAL.run(&shared, &data.first, &data.second);
    let per_pair_values: Vec<_> = data
        .first
        .iter()
        .zip(&data.second)
        .enumerate()
        .map(|(row, (a, b))| {
            per_pair.distance(a, b).unwrap_or_else(|err| {
                panic!("precheck failed: scalar SOWD p{precision}, row {row}: {err}")
            })
        })
        .collect();
    for (label, scope) in SOWD_SCOPES {
        let metric = Metric::sowd(precision, scope).unwrap();
        let expected = if scope == SowdLatticeScope::PerPair {
            &per_pair_values
        } else {
            &shared_values
        };
        assert!(
            expected.iter().any(|&distance| distance > 0.0),
            "precheck failed: local SOWD p{precision}/{label} workload has only zero distances"
        );
        precheck(
            data,
            &metric,
            chunk,
            expected,
            &format!("p{precision}/{label}"),
        );
    }
}

fn pinned_sowd_precheck() {
    let first = [[[0.0, 1.0]], [[-1.0, 1.0]]];
    let second = [[[1.0, 1.0]], [[-1.0, 1.0]]];
    let check = |scope| {
        rowwise(
            &first,
            &second,
            &Metric::sowd(1, scope).unwrap(),
            RowwiseOptions::default(),
        )
        .expect("precheck failed: cannot run pinned SOWD lattice fixture")
    };
    let shared = check(SowdLatticeScope::Shared);
    let per_pair = check(SowdLatticeScope::PerPair);
    equal_bits("pinned SOWD Shared", &[1.0, 0.0], &shared);
    equal_bits("pinned SOWD PerPair", &[0.0, 0.0], &per_pair);
    equal_bits(
        "pinned SOWD Auto/Shared",
        &shared,
        &check(SowdLatticeScope::Auto),
    );
}

struct Measurement {
    method: Method,
    samples: Vec<Duration>,
}

impl Measurement {
    fn median(&self) -> Duration {
        let mid = self.samples.len() / 2;
        if self.samples.len() % 2 == 0 {
            self.samples[mid - 1] + (self.samples[mid] - self.samples[mid - 1]) / 2
        } else {
            self.samples[mid]
        }
    }
}

fn time_case(
    data: &Workload,
    metric: &Metric,
    config: &Config,
    precision: &str,
    scope: &str,
    methods: &[Method],
) {
    let mut measurements: Vec<_> = methods
        .iter()
        .map(|&method| Measurement {
            method,
            samples: Vec::with_capacity(config.samples),
        })
        .collect();
    for round in 0..config.warmups + config.samples {
        // Rotate method order so the same path does not always run cold or last.
        for offset in 0..measurements.len() {
            let index = (round + offset) % measurements.len();
            let measurement = &mut measurements[index];
            let start = Instant::now();
            let distances = black_box(measurement.method.run(
                black_box(metric),
                black_box(&data.first),
                black_box(&data.second),
            ));
            let elapsed = start.elapsed();
            drop(distances);
            if round >= config.warmups {
                measurement.samples.push(elapsed);
            }
        }
    }
    for measurement in &mut measurements {
        measurement.samples.sort_unstable();
    }
    let serial = measurements
        .iter()
        .find(|m| {
            matches!(
                m.method,
                Method::Rowwise {
                    parallel: false,
                    ..
                }
            )
        })
        .unwrap()
        .median();
    for measurement in measurements {
        let chunk = match measurement.method {
            Method::Native => "-".to_owned(),
            Method::Rowwise { chunk: None, .. } => "auto".to_owned(),
            Method::Rowwise { chunk: Some(n), .. } => n.to_string(),
        };
        let median = measurement.median();
        let speedup = if matches!(measurement.method, Method::Rowwise { parallel: true, .. }) {
            format!("{:.3}", serial.as_secs_f64() / median.as_secs_f64())
        } else {
            "-".to_owned()
        };
        println!(
            "result\t{}\t{metric}\t{precision}\t{scope}\t{}\t{chunk}\t{}\t{}\t{}\t{}\t{speedup}",
            data.id,
            measurement.method.label(),
            measurement.samples.len(),
            median.as_nanos(),
            measurement.samples[0].as_nanos(),
            measurement.samples.last().unwrap().as_nanos()
        );
    }
}

fn standard_methods(n: usize, chunk: usize) -> Vec<Method> {
    let mut methods = Vec::with_capacity(6);
    methods.extend([Method::Native, Method::SERIAL]);
    #[cfg(feature = "parallel")]
    methods.extend(chunks(n, chunk).map(|chunk| Method::Rowwise {
        parallel: true,
        chunk,
    }));
    #[cfg(not(feature = "parallel"))]
    let _ = (n, chunk);
    methods
}

fn sys_value(path: &str) -> Option<String> {
    std::fs::read_to_string(path)
        .ok()
        .map(|raw| raw.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn meta(key: &str, value: impl std::fmt::Display) {
    let value = value.to_string().replace(['\t', '\n', '\r'], " ");
    println!("meta\t{key}\t{value}");
}

fn provenance(config: &Config) {
    meta("format", "rowwise_benchmark_v1");
    meta("crate_version", env!("CARGO_PKG_VERSION"));
    meta("os", env::consts::OS);
    meta("arch", env::consts::ARCH);
    let host = env::var("HOSTNAME")
        .ok()
        .filter(|host| !host.is_empty())
        .or_else(|| sys_value("/proc/sys/kernel/hostname"));
    meta("host", host.as_deref().unwrap_or("unknown"));
    let cpu = sys_value("/proc/cpuinfo").and_then(|info| {
        info.lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(key, _)| matches!(key.trim(), "model name" | "Hardware"))
            .map(|(_, model)| model.trim().to_owned())
    });
    meta("cpu", cpu.as_deref().unwrap_or("unknown"));
    meta(
        "available_threads",
        std::thread::available_parallelism()
            .map_or_else(|_| "unknown".to_owned(), |n| n.to_string()),
    );
    meta("feature_parallel", cfg!(feature = "parallel"));
    meta("feature_progress", cfg!(feature = "progress"));
    meta("feature_serialize", cfg!(feature = "serialize"));
    meta("feature_python_binding", cfg!(feature = "python-binding"));
    meta(
        "rayon_num_threads_env",
        env::var("RAYON_NUM_THREADS").as_deref().unwrap_or("unset"),
    );
    #[cfg(feature = "parallel")]
    meta("rayon_threads", rayon::current_num_threads());
    #[cfg(not(feature = "parallel"))]
    {
        meta("rayon_threads", "disabled");
        meta(
            "note",
            "parallel timings skipped; rebuild with --features parallel",
        );
    }
    let profile = env::var("ROWWISE_BENCH_POWER_PROFILE")
        .ok()
        .filter(|s| !s.is_empty());
    let platform = sys_value("/sys/firmware/acpi/platform_profile");
    let governor = sys_value("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
    let preference =
        sys_value("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference");
    meta(
        "power_profile",
        profile
            .as_deref()
            .or(platform.as_deref())
            .unwrap_or("unknown"),
    );
    meta(
        "power_profile_source",
        if profile.is_some() {
            "env"
        } else if platform.is_some() {
            "sysfs_platform_profile"
        } else {
            "unknown"
        },
    );
    meta("cpu0_governor", governor.as_deref().unwrap_or("unknown"));
    meta(
        "cpu0_energy_performance_preference",
        preference.as_deref().unwrap_or("unknown"),
    );
    meta("quick", config.quick);
    meta("small_rows", config.small_rows);
    meta("large_rows", config.large_rows);
    meta("sowd_rows", config.sowd_rows);
    meta("requested_intermediate_chunk", config.chunk);
    meta("warmups", config.warmups);
    meta("samples", config.samples);
}

fn main() {
    let started = Instant::now();
    let config = Config::from_env();
    provenance(&config);
    let workloads = [
        Workload::new("uniform_l16_small", Shape::Uniform(16), config.small_rows),
        Workload::new("uniform_l16_large", Shape::Uniform(16), config.large_rows),
        Workload::new("uniform_l64_small", Shape::Uniform(64), config.small_rows),
        Workload::new("uniform_l64_large", Shape::Uniform(64), config.large_rows),
        Workload::new("ragged_large", Shape::Ragged, config.large_rows),
        Workload::new("skewed_large", Shape::Skewed, config.large_rows),
    ];
    let local = Workload::new("sowd_local", Shape::Local, config.sowd_rows);
    let metrics = [DistanceAlgorithm::Dtw, DistanceAlgorithm::DiscreteFrechet].map(|algorithm| {
        [DistanceType::Euclidean, DistanceType::Spherical]
            .map(|model| Metric::new(algorithm, model).unwrap())
    });
    let precisions = [5, 7];

    for data in &workloads {
        for metric in metrics.iter().flatten() {
            let native = Method::Native.run(metric, &data.first, &data.second);
            precheck(
                data,
                metric,
                config.chunk,
                &native,
                "native scratch baseline",
            );
        }
    }
    for precision in precisions {
        sowd_precheck(&local, precision, config.chunk);
    }
    pinned_sowd_precheck();
    println!("precheck\tpassed");

    println!("workload_columns\tid\tshape\trows\tmin_points\tmax_points\theavy_rows");
    for data in workloads.iter().chain([&local]) {
        data.describe();
    }
    println!(
        "result_columns\tworkload\tmetric\tprecision\tscope\tmethod\tchunk\tsamples\tmedian_ns\tmin_ns\tmax_ns\tserial_over_parallel"
    );
    meta(
        "timed_boundary",
        "public distance call(s) through returned output; input generation and output drop excluded",
    );
    println!("section\tdp_end_to_end");
    for data in &workloads {
        let methods = standard_methods(data.len(), config.chunk);
        for metric in metrics.iter().flatten() {
            time_case(data, metric, &config, "-", "-", &methods);
        }
    }

    println!("section\tsowd_end_to_end");
    meta(
        "sowd_note",
        "end-to-end only (includes preparation); Shared and PerPair can produce different distances",
    );
    let sowd_methods = [
        Method::SERIAL,
        #[cfg(feature = "parallel")]
        Method::Rowwise {
            parallel: true,
            chunk: None,
        },
    ];
    for precision in precisions {
        for (label, scope) in SOWD_SCOPES {
            let metric = Metric::sowd(precision, scope).unwrap();
            time_case(
                &local,
                &metric,
                &config,
                &precision.to_string(),
                label,
                &sowd_methods,
            );
        }
    }
    meta("elapsed_ns", started.elapsed().as_nanos());
}
