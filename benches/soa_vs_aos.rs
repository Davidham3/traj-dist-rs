//! Micro-benchmark: borrowed struct-of-arrays (`SoACoords`) vs owned
//! `Vec<[f64; 2]>` (AoS) for the single-pair distance functions.
//!
//! Both representations hold the same generated points, so the only difference
//! is how a point is fetched inside the algorithms. Run with:
//! ```bash
//! cargo bench --bench soa_vs_aos
//! ```

use std::hint::black_box;
use std::time::{Duration, Instant};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use traj_dist_rs::{DistanceType, SoACoords, dtw, hausdorff, sspd};

/// The median of `REPS` alternating AoS / SoA timings for one case.
fn median(mut values: Vec<Duration>) -> Duration {
    values.sort_unstable();
    values[values.len() / 2]
}

fn bench_case(label: &str, n: usize, mut aos: impl FnMut() -> f64, mut soa: impl FnMut() -> f64) {
    // Both representations must agree before anything is timed.
    let expected = aos();
    let got = soa();
    assert_eq!(expected, got, "{label} disagree");
    assert!(expected.is_finite(), "{label} produced {expected}");

    // Warm up, and calibrate to about 400 ms of measured work per variant.
    let warmup = Duration::from_millis(30);
    let start = Instant::now();
    let mut seed = 0usize;
    while start.elapsed() < warmup {
        black_box(if seed % 2 == 0 { aos() } else { soa() });
        seed += 1;
    }
    let single = start.elapsed() / (seed.max(1) as u32);
    let reps =
        (Duration::from_millis(400).as_nanos() / single.as_nanos().max(1)).clamp(8, 100) as usize;

    let (mut aos_times, mut soa_times) = (Vec::with_capacity(reps), Vec::with_capacity(reps));
    // Paired ratios: frequency drift between two samples of one pair is tiny,
    // so the ratio of a pair is far steadier than the ratio of two medians.
    let mut ratios = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t = Instant::now();
        black_box(aos());
        let aos_time = t.elapsed();

        let t = Instant::now();
        black_box(soa());
        let soa_time = t.elapsed();

        ratios.push(soa_time.as_secs_f64() / aos_time.as_secs_f64());
        aos_times.push(aos_time);
        soa_times.push(soa_time);
    }
    let (aos_median, soa_median) = (median(aos_times), median(soa_times));
    ratios.sort_by(f64::total_cmp);
    let paired_ratio = ratios[ratios.len() / 2];
    println!(
        "{label:<32} {n:>5}  {:>10.2?}  {:>10.2?}  {:>6.2}x  (n={})",
        aos_median, soa_median, paired_ratio, reps,
    );
}

fn main() {
    println!(
        "{:<32} {:>5}  {:>10}  {:>10}  {:>6}",
        "algorithm/type", "n", "AoS", "SoA", "SoA/AoS"
    );
    for n in [100usize, 1000] {
        let mut rng = StdRng::seed_from_u64(42);
        let generate = |rng: &mut StdRng| -> Vec<[f64; 2]> {
            (0..n)
                .map(|_| [rng.gen_range(0.0..1000.0), rng.gen_range(-80.0..80.0)])
                .collect()
        };
        let (a, b) = (generate(&mut rng), generate(&mut rng));
        let (ax, ay): (Vec<f64>, Vec<f64>) = (
            a.iter().map(|p| p[0]).collect(),
            a.iter().map(|p| p[1]).collect(),
        );
        let (bx, by): (Vec<f64>, Vec<f64>) = (
            b.iter().map(|p| p[0]).collect(),
            b.iter().map(|p| p[1]).collect(),
        );
        let (sa, sb) = (SoACoords::new(&ax, &ay), SoACoords::new(&bx, &by));

        for dt in [DistanceType::Euclidean, DistanceType::Spherical] {
            let kind = match dt {
                DistanceType::Euclidean => "euclidean",
                DistanceType::Spherical => "spherical",
                _ => unreachable!("bench only selects the two models above"),
            };

            let label = format!("dtw/{kind}");
            bench_case(
                &label,
                n,
                || {
                    dtw(&a, &b, dt, traj_dist_rs::DpOutput::DistanceOnly)
                        .unwrap()
                        .distance
                },
                || {
                    dtw(&sa, &sb, dt, traj_dist_rs::DpOutput::DistanceOnly)
                        .unwrap()
                        .distance
                },
            );

            let label = format!("sspd/{kind}");
            bench_case(
                &label,
                n,
                || sspd(&a, &b, dt).unwrap(),
                || sspd(&sa, &sb, dt).unwrap(),
            );

            let label = format!("hausdorff/{kind}");
            bench_case(
                &label,
                n,
                || hausdorff(&a, &b, dt).unwrap(),
                || hausdorff(&sa, &sb, dt).unwrap(),
            );
        }
    }
}
