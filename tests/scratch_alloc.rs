use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use traj_dist_rs::{
    DistanceAlgorithm, DistanceType, Metric, Scratch, SoACoords, TrajDistError, TrajectoryIssue,
    TrajectoryLocation,
};

struct CountingAlloc;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

fn record_alloc() {
    let _ = ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
}

fn allocation_count() -> usize {
    ALLOCATIONS.with(Cell::get)
}

fn reset_allocation_count() {
    ALLOCATIONS.with(|count| count.set(0));
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_alloc();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_alloc();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

fn assert_bits_eq(actual: f64, expected: f64, context: &str) {
    if actual.is_nan() && expected.is_nan() {
        return;
    }
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{context}: {actual:?} != {expected:?}"
    );
}

fn dp_metrics() -> Vec<Metric> {
    let mut metrics = Vec::new();
    for distance_type in [DistanceType::Euclidean, DistanceType::Spherical] {
        let eps = if distance_type == DistanceType::Spherical {
            50_000.0
        } else {
            1.5
        };
        let algorithms = [
            DistanceAlgorithm::Dtw,
            DistanceAlgorithm::Lcss { eps },
            DistanceAlgorithm::Edr { eps },
            DistanceAlgorithm::EdrCompatTrajDist { eps },
            DistanceAlgorithm::Erp { g: [0.0, 0.0] },
            DistanceAlgorithm::ErpCompatTrajDist { g: [0.0, 0.0] },
            DistanceAlgorithm::DiscreteFrechet,
        ];
        for algorithm in algorithms {
            metrics.push(Metric::new(algorithm, distance_type).unwrap());
        }
    }
    metrics
}

fn sspd_hausdorff_metrics() -> Vec<Metric> {
    let mut metrics = Vec::new();
    for distance_type in [DistanceType::Euclidean, DistanceType::Spherical] {
        for algorithm in [DistanceAlgorithm::Sspd, DistanceAlgorithm::Hausdorff] {
            metrics.push(Metric::new(algorithm, distance_type).unwrap());
        }
    }
    metrics
}

fn remaining_metrics() -> Vec<Metric> {
    vec![
        Metric::new(DistanceAlgorithm::Edwp, DistanceType::Euclidean).unwrap(),
        Metric::new(DistanceAlgorithm::Edwp, DistanceType::Spherical).unwrap(),
        Metric::new(DistanceAlgorithm::Frechet, DistanceType::Euclidean).unwrap(),
        Metric::new(
            DistanceAlgorithm::Sowd { precision: 5 },
            DistanceType::Spherical,
        )
        .unwrap(),
    ]
}

fn all_metrics() -> Vec<Metric> {
    let mut metrics = dp_metrics();
    metrics.extend(sspd_hausdorff_metrics());
    metrics.extend(remaining_metrics());
    metrics
}

fn small_trajectory(len: usize, seed: usize) -> Vec<[f64; 2]> {
    (0..len)
        .map(|i| {
            let a =
                i as f64 * 0.0015 + seed as f64 * 0.002 + ((i * 7 + seed * 11) % 5) as f64 * 0.0007;
            [0.001 + a % 0.05, 0.001 + (a * 0.6) % 0.04]
        })
        .collect()
}

fn metric_trajectory(metric: &Metric, len: usize, seed: usize) -> Vec<[f64; 2]> {
    if matches!(metric.algorithm(), DistanceAlgorithm::Sowd { .. }) {
        small_trajectory(len, seed)
    } else {
        trajectory(len, seed, metric.distance_type() == DistanceType::Spherical)
    }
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

#[test]
fn sspd_hausdorff_do_not_allocate_after_warmup() {
    for metric in sspd_hausdorff_metrics() {
        let spherical = metric.distance_type() == DistanceType::Spherical;
        let warm_a = trajectory(48, 1, spherical);
        let warm_b = trajectory(32, 2, spherical);
        let small_a = trajectory(12, 3, spherical);
        let small_b = trajectory(8, 4, spherical);

        let mut scratch = Scratch::new();
        let expected_warm = metric.distance(&warm_a, &warm_b).unwrap();
        let got_warm = metric
            .distance_with_scratch(&mut scratch, &warm_a, &warm_b)
            .unwrap();
        assert_bits_eq(got_warm, expected_warm, &format!("{metric:?} warmup"));

        let expected_small = metric.distance(&small_a, &small_b).unwrap();
        let _ = allocation_count();
        reset_allocation_count();
        let got_small = metric
            .distance_with_scratch(&mut scratch, &small_a, &small_b)
            .unwrap();
        let allocations = allocation_count();
        assert_eq!(
            allocations, 0,
            "{metric:?} allocated {allocations} times after warm-up"
        );
        assert_bits_eq(got_small, expected_small, &format!("{metric:?} small"));
    }
}

fn assert_zero_alloc_after_warmup(metric: &Metric) {
    let warm_a = metric_trajectory(metric, 48, 1);
    let warm_b = metric_trajectory(metric, 32, 2);
    let small_a = metric_trajectory(metric, 12, 3);
    let small_b = metric_trajectory(metric, 8, 4);

    let mut scratch = Scratch::new();
    let expected_warm = metric.distance(&warm_a, &warm_b).unwrap();
    let got_warm = metric
        .distance_with_scratch(&mut scratch, &warm_a, &warm_b)
        .unwrap();
    assert_bits_eq(got_warm, expected_warm, &format!("{metric:?} warmup"));

    let expected_small = metric.distance(&small_a, &small_b).unwrap();
    let _ = allocation_count();
    reset_allocation_count();
    let got_small = metric
        .distance_with_scratch(&mut scratch, &small_a, &small_b)
        .unwrap();
    let allocations = allocation_count();
    assert_eq!(
        allocations, 0,
        "{metric:?} allocated {allocations} times after warm-up"
    );
    assert_bits_eq(got_small, expected_small, &format!("{metric:?} small"));
}

#[test]
fn remaining_metrics_do_not_allocate_after_warmup() {
    for metric in remaining_metrics() {
        assert_zero_alloc_after_warmup(&metric);
    }
}

#[test]
fn all_metrics_do_not_allocate_after_warmup() {
    for metric in all_metrics() {
        assert_zero_alloc_after_warmup(&metric);
    }
}

#[test]
fn borrowed_dtw_reuses_warmed_scratch_after_an_empty_row() {
    // Unused guards detect accidental validation of the entire backing storage.
    let x = [f64::NAN, 1.0, 2.0, 3.0, f64::NAN];
    let y = [0.0; 5];
    let rows = SoACoords::from_ranges(&x, &y, &[1, 3, 3, 4]);
    let fixed = [[0.0, 0.0]];
    let aos = [[f64::NAN, 0.0], [0.0, 0.0], [1.0, 0.0]];
    let slice = &aos[1..];

    for (model, unit) in [
        (DistanceType::Euclidean, 1.0),
        (DistanceType::Spherical, 6_378_137.0 * 1.0_f64.to_radians()),
    ] {
        let metric = Metric::new(DistanceAlgorithm::Dtw, model).unwrap();
        let mut scratch = Scratch::new();
        let first = metric
            .distance_with_scratch(&mut scratch, &rows[0], &fixed)
            .unwrap();
        assert!((first - 3.0 * unit).abs() <= 1e-12 * unit);
        assert!(matches!(
            metric.distance_with_scratch(&mut scratch, &slice, &rows[1]),
            Err(TrajDistError::InvalidTrajectory {
                location: TrajectoryLocation::SecondInput,
                issue: TrajectoryIssue::Empty,
            })
        ));

        // Only the successful reuse is measured; failure need not be allocation-free.
        reset_allocation_count();
        let last = metric.distance_with_scratch(&mut scratch, &slice, &rows[2]);
        let allocations = allocation_count();
        assert!((last.unwrap() - 5.0 * unit).abs() <= 1e-12 * unit);
        assert_eq!(allocations, 0, "{model:?} allocated after the empty row");
    }
}

#[test]
fn dp_metrics_do_not_allocate_after_warmup() {
    for metric in dp_metrics() {
        let spherical = metric.distance_type() == DistanceType::Spherical;
        let warm_a = trajectory(48, 1, spherical);
        let warm_b = trajectory(32, 2, spherical);
        let small_a = trajectory(12, 3, spherical);
        let small_b = trajectory(8, 4, spherical);

        let mut scratch = Scratch::new();
        let expected_warm = metric.distance(&warm_a, &warm_b).unwrap();
        let got_warm = metric
            .distance_with_scratch(&mut scratch, &warm_a, &warm_b)
            .unwrap();
        assert_bits_eq(got_warm, expected_warm, &format!("{metric:?} warmup"));

        let expected_small = metric.distance(&small_a, &small_b).unwrap();
        let _ = allocation_count();
        reset_allocation_count();
        let got_small = metric
            .distance_with_scratch(&mut scratch, &small_a, &small_b)
            .unwrap();
        let allocations = allocation_count();
        assert_eq!(
            allocations, 0,
            "{metric:?} allocated {allocations} times after warm-up"
        );
        assert_bits_eq(got_small, expected_small, &format!("{metric:?} small"));
    }
}
