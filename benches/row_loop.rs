//! Row-loop benchmark: reused `Scratch` versus a fresh `Scratch`/`Metric::distance`
//! per row, for every supported `Metric` variant and distance type.
//!
//! Run with:
//! ```bash
//! cargo bench --bench row_loop
//! ```

use std::hint::black_box;
use std::time::{Duration, Instant};

use traj_dist_rs::{DistanceAlgorithm, DistanceType, Metric, Scratch};

type Row = (Vec<[f64; 2]>, Vec<[f64; 2]>);

fn median(mut values: Vec<Duration>) -> Duration {
    values.sort_unstable();
    values[values.len() / 2]
}

fn bits_equal(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits()
}

fn all_metrics() -> Vec<Metric> {
    let mut metrics = Vec::new();
    for distance_type in [DistanceType::Euclidean, DistanceType::Spherical] {
        let eps = if distance_type == DistanceType::Spherical {
            50_000.0
        } else {
            1.5
        };
        let algorithms = [
            DistanceAlgorithm::Sspd,
            DistanceAlgorithm::Dtw,
            DistanceAlgorithm::Hausdorff,
            DistanceAlgorithm::Lcss { eps },
            DistanceAlgorithm::Edr { eps },
            DistanceAlgorithm::EdrCompatTrajDist { eps },
            DistanceAlgorithm::Erp { g: [0.0, 0.0] },
            DistanceAlgorithm::ErpCompatTrajDist { g: [0.0, 0.0] },
            DistanceAlgorithm::DiscreteFrechet,
            DistanceAlgorithm::Edwp,
        ];
        for algorithm in algorithms {
            metrics.push(Metric::new(algorithm, distance_type).unwrap());
        }
    }
    metrics.push(Metric::new(DistanceAlgorithm::Frechet, DistanceType::Euclidean).unwrap());
    metrics.push(
        Metric::new(
            DistanceAlgorithm::Sowd { precision: 5 },
            DistanceType::Spherical,
        )
        .unwrap(),
    );
    metrics
}

fn trajectory(len: usize, seed: usize, spherical: bool) -> Vec<[f64; 2]> {
    (0..len)
        .map(|i| {
            let a =
                i as f64 * 0.13 + seed as f64 * 0.71 + ((i * 17 + seed * 31) % 11) as f64 * 0.07;
            if spherical {
                [-120.0 + (a % 30.0) * 0.4, 30.0 + ((a * 0.7) % 20.0) * 0.5]
            } else {
                [a, a * 0.37 + seed as f64 * 0.11]
            }
        })
        .collect()
}

fn small_trajectory(len: usize, seed: usize) -> Vec<[f64; 2]> {
    let step = 0.08 / len.max(1) as f64;
    (0..len)
        .map(|i| {
            let a =
                i as f64 * step + seed as f64 * 0.002 + ((i * 7 + seed * 11) % 5) as f64 * 0.0007;
            [0.001 + a % 0.05, 0.001 + (a * 0.6) % 0.04]
        })
        .collect()
}

fn rows_for(metric: &Metric, len: usize, count: usize) -> Vec<Row> {
    let is_sowd = matches!(metric.algorithm(), DistanceAlgorithm::Sowd { .. });
    let spherical = metric.distance_type() == DistanceType::Spherical;
    (0..count)
        .map(|row| {
            let seed_a = row * 2 + 1;
            let seed_b = row * 2 + 2;
            if is_sowd {
                (small_trajectory(len, seed_a), small_trajectory(len, seed_b))
            } else {
                (
                    trajectory(len, seed_a, spherical),
                    trajectory(len, seed_b, spherical),
                )
            }
        })
        .collect()
}

fn run_reused(metric: &Metric, scratch: &mut Scratch, rows: &[Row]) -> f64 {
    let mut sum = 0.0;
    for (a, b) in rows {
        sum += metric.distance_with_scratch(scratch, a, b).unwrap();
    }
    sum
}

fn run_fresh(metric: &Metric, rows: &[Row]) -> f64 {
    let mut sum = 0.0;
    for (a, b) in rows {
        sum += metric.distance(a, b).unwrap();
    }
    sum
}

fn bench_case(metric: &Metric, len: usize, count: usize, scratch: &mut Scratch) {
    let rows = rows_for(metric, len, count);
    let expected = run_reused(metric, scratch, &rows);
    let fresh_expected = run_fresh(metric, &rows);
    assert!(
        bits_equal(expected, fresh_expected),
        "{metric} reused/fresh results disagree: {expected} vs {fresh_expected}"
    );

    let warmup = Duration::from_millis(30);
    let start = Instant::now();
    let mut seed = 0usize;
    while start.elapsed() < warmup {
        black_box(run_reused(metric, scratch, &rows));
        black_box(run_fresh(metric, &rows));
        seed += 1;
    }
    let single = start.elapsed() / (seed.max(1) as u32);
    let reps =
        (Duration::from_millis(400).as_nanos() / single.as_nanos().max(1)).clamp(8, 100) as usize;

    let mut reused_times = Vec::with_capacity(reps);
    let mut fresh_times = Vec::with_capacity(reps);
    let mut ratios = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        black_box(run_reused(metric, scratch, &rows));
        let reused = t.elapsed();

        let t = Instant::now();
        black_box(run_fresh(metric, &rows));
        let fresh = t.elapsed();

        ratios.push(reused.as_secs_f64() / fresh.as_secs_f64());
        reused_times.push(reused);
        fresh_times.push(fresh);
    }
    ratios.sort_by(f64::total_cmp);
    let paired_ratio = ratios[ratios.len() / 2];
    println!(
        "{:<32} {:>6} {:>5} {:>11.2?} {:>11.2?} {:>7.2}x (n={})",
        metric.to_string(),
        len,
        rows.len(),
        median(reused_times),
        median(fresh_times),
        paired_ratio,
        reps
    );
}

fn main() {
    println!(
        "{:<32} {:>6} {:>5} {:>11} {:>11} {:>7}",
        "algorithm/type", "length", "rows", "reused", "fresh", "reused/fresh"
    );
    let mut scratch = Scratch::new();
    for metric in all_metrics() {
        for (len, count) in [(64usize, 64usize), (256, 16)] {
            bench_case(&metric, len, count, &mut scratch);
        }
    }
}
