use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use traj_dist_rs::{DistanceAlgorithm, DistanceType, Metric, Scratch};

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
            DistanceAlgorithm::DTW,
            DistanceAlgorithm::LCSS { eps },
            DistanceAlgorithm::EDR { eps },
            DistanceAlgorithm::EDRCompatTrajDist { eps },
            DistanceAlgorithm::ERP { g: [0.0, 0.0] },
            DistanceAlgorithm::ERPCompatTrajDist { g: [0.0, 0.0] },
            DistanceAlgorithm::DiscretFrechet,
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
        for algorithm in [DistanceAlgorithm::SSPD, DistanceAlgorithm::Hausdorff] {
            metrics.push(Metric::new(algorithm, distance_type).unwrap());
        }
    }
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
