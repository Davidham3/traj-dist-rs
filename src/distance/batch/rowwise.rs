//! Distances between aligned rows of two trajectory collections.

use super::{
    Metric, allocate_output, cells::sowd_rowwise_cells, progress::warn_if_parallel_ignored,
    validate_entry,
};
use crate::distance::{
    sowd::{SowdGridError, sowd_grid_cells},
    validation,
};
use crate::{CoordSequence, DpOutput, RowwiseSide, Scratch, TrajDistError, TrajectoryLocation};

#[cfg(feature = "progress")]
use super::progress::ProgressTracker;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Rowwise execution options. By default execution is serial and silent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RowwiseOptions {
    /// Use the active Rayon pool if the `parallel` feature is enabled.
    pub parallel: bool,
    /// Show progress on stderr if the `progress` feature is enabled.
    pub show_progress: bool,
    /// Maximum rows per parallel output slice. `None` selects a size based on
    /// the row count and active Rayon pool. Zero is invalid even in serial mode.
    pub chunk_size: Option<usize>,
}

/// Compute one distance per aligned pair, in input row order.
///
/// # Errors
///
/// Unequal collection lengths are rejected before checking for empty collections.
/// Options are checked before trajectories, which are validated in row order,
/// first side before second. Pair-shape checks run after trajectory validation.
/// Row-specific errors carry zero-based row and side information. If multiple
/// rows fail during parallel computation, any observed failure may be returned.
/// No partial output is returned.
pub fn rowwise<A, B>(
    first: &[A],
    second: &[B],
    metric: &Metric,
    options: RowwiseOptions,
) -> Result<Vec<f64>, TrajDistError>
where
    A: CoordSequence + Sync,
    B: CoordSequence + Sync,
{
    check_collection_and_options(first.len(), second.len(), options)?;
    for (row, (a, b)) in first.iter().zip(second).enumerate() {
        validate_entry(a, metric, TrajectoryLocation::FirstInput)
            .map_err(|source| row_failure(row, RowwiseSide::First, source))?;
        validate_entry(b, metric, TrajectoryLocation::SecondInput)
            .map_err(|source| row_failure(row, RowwiseSide::Second, source))?;
    }
    rowwise_validated(first, second, metric, options)
}

/// Execute on trajectories whose sizes and coordinates have already been validated.
pub(crate) fn rowwise_validated<A, B>(
    first: &[A],
    second: &[B],
    metric: &Metric,
    options: RowwiseOptions,
) -> Result<Vec<f64>, TrajDistError>
where
    A: CoordSequence + Sync,
    B: CoordSequence + Sync,
{
    let n = first.len();
    check_collection_and_options(n, second.len(), options)?;
    for (row, (a, b)) in first.iter().zip(second).enumerate() {
        check_rowwise_pair_shape(row, a.len(), b.len(), metric)?;
    }
    let paths = sowd_rowwise_cells(first, second, metric).map_err(map_sowd_grid_error)?;
    let mut distances = allocate_output(n)?;
    warn_if_parallel_ignored(options.parallel);

    #[cfg(feature = "progress")]
    let mut tracker = options
        .show_progress
        .then(|| ProgressTracker::new(n as u64, &format!("rowwise [{metric}]")));

    let fill_row = |scratch: &mut Scratch, row: usize, slot: &mut f64| {
        *slot = match &paths {
            Some(paths) => {
                validation::finite(sowd_grid_cells(&paths.first[row], &paths.second[row]))
            }
            None => metric.distance_validated(scratch, &first[row], &second[row]),
        }
        .map_err(|source| row_failure(row, RowwiseSide::Pair, source))?;
        Ok::<(), TrajDistError>(())
    };

    match options.parallel {
        #[cfg(feature = "parallel")]
        true => {
            let chunk = resolve_chunk_size(n, options.chunk_size, rayon::current_num_threads());
            #[cfg(feature = "progress")]
            let progress = tracker.as_ref().map(ProgressTracker::as_sync_ref);
            distances
                .par_chunks_mut(chunk)
                .enumerate()
                .try_for_each_init(Scratch::new, |scratch, (index, slots)| {
                    let rows = index
                        .checked_mul(chunk)
                        .and_then(|start| start.checked_add(slots.len()).map(|end| start..end))
                        .ok_or_else(|| {
                            TrajDistError::InvalidMatrix("rowwise chunk offset overflow".into())
                        })?;
                    for (row, slot) in rows.zip(slots.iter_mut()) {
                        fill_row(scratch, row, slot)?;
                    }
                    #[cfg(feature = "progress")]
                    if let Some(p) = &progress {
                        p.inc(slots.len() as u64);
                    }
                    Ok::<(), TrajDistError>(())
                })?;
        }
        _ => {
            let mut scratch = Scratch::new();
            for (row, slot) in distances.iter_mut().enumerate() {
                fill_row(&mut scratch, row, slot)?;
                #[cfg(feature = "progress")]
                if let Some(t) = &tracker {
                    t.inc(1);
                }
            }
        }
    }

    #[cfg(feature = "progress")]
    if let Some(t) = &mut tracker {
        t.finish();
    }
    Ok(distances)
}

fn check_collection_and_options(
    n: usize,
    m: usize,
    options: RowwiseOptions,
) -> Result<(), TrajDistError> {
    if n != m {
        return Err(TrajDistError::InvalidParams(format!(
            "rowwise requires the same number of trajectories in each collection (got {n} and {m})"
        )));
    }
    if n == 0 {
        return Err(TrajDistError::InvalidParams(
            "rowwise requires at least one pair of trajectories".into(),
        ));
    }
    if options.chunk_size == Some(0) {
        return Err(TrajDistError::InvalidParams(
            "rowwise chunk_size must be positive".into(),
        ));
    }
    Ok(())
}

#[cfg(any(feature = "parallel", test))]
fn resolve_chunk_size(n: usize, requested: Option<usize>, threads: usize) -> usize {
    match requested {
        Some(k) => k.min(n),
        None => n.div_ceil(threads.max(1).saturating_mul(4)).clamp(1, 128),
    }
}

fn check_rowwise_pair_shape(
    row: usize,
    n: usize,
    m: usize,
    metric: &Metric,
) -> Result<(), TrajDistError> {
    validation::working_shape(n, m, metric.algorithm(), DpOutput::DistanceOnly)
        .map_err(|source| row_failure(row, RowwiseSide::Pair, source))
}

fn map_sowd_grid_error(err: SowdGridError) -> TrajDistError {
    match err {
        SowdGridError::Collection(source) => source,
        SowdGridError::First { index, source } => row_failure(index, RowwiseSide::First, source),
        SowdGridError::Second { index, source } => row_failure(index, RowwiseSide::Second, source),
    }
}

fn row_failure(row: usize, side: RowwiseSide, source: TrajDistError) -> TrajDistError {
    TrajDistError::RowwiseFailure {
        row,
        side,
        source: Box::new(source),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DistanceAlgorithm, DistanceType, SowdLatticeScope, TrajectoryIssue};

    fn euclidean(algorithm: DistanceAlgorithm) -> Metric {
        Metric::new(algorithm, DistanceType::Euclidean).unwrap()
    }

    #[test]
    fn collection_checks_precede_options_and_mismatch_precedes_empty() {
        let empty: [[[f64; 2]; 1]; 0] = [];
        let nonempty = [[[0.0, 0.0]]];
        let metric = euclidean(DistanceAlgorithm::Dtw);
        let options = RowwiseOptions {
            chunk_size: Some(0),
            ..Default::default()
        };
        assert!(matches!(
            rowwise(&empty, &nonempty, &metric, options),
            Err(TrajDistError::InvalidParams(message)) if message.contains("same number")
        ));
        assert!(matches!(
            rowwise(&empty, &empty, &metric, options),
            Err(TrajDistError::InvalidParams(message)) if message.contains("at least one")
        ));
    }

    #[test]
    fn zero_chunk_rejected_before_bad_trajectory_even_in_serial() {
        let bad = [[[f64::NAN, 0.0]]];
        let metric = euclidean(DistanceAlgorithm::Dtw);
        let options = RowwiseOptions {
            chunk_size: Some(0),
            ..Default::default()
        };
        for result in [
            rowwise(&bad, &bad, &metric, options),
            rowwise_validated(&bad, &bad, &metric, options),
        ] {
            assert!(matches!(
                result,
                Err(TrajDistError::InvalidParams(message)) if message.contains("chunk_size")
            ));
        }
    }

    #[test]
    fn chunk_resolution_rounds_up_and_clamps_without_overflow() {
        assert_eq!(resolve_chunk_size(1, None, 8), 1);
        assert_eq!(resolve_chunk_size(17, None, 2), 3);
        assert_eq!(resolve_chunk_size(17, None, 0), 5);
        assert_eq!(resolve_chunk_size(10_000, None, 1), 128);
        assert_eq!(resolve_chunk_size(usize::MAX, None, usize::MAX), 1);
        assert_eq!(resolve_chunk_size(5, Some(9), 2), 5);
        assert_eq!(resolve_chunk_size(5, Some(2), 2), 2);
    }

    #[test]
    fn checks_only_actual_pair_dimensions() {
        // Each asymmetric pair fits addressable f64 storage; the Cartesian
        // product of the two side maxima does not. No sequences are allocated.
        let big = isize::MAX as usize / size_of::<f64>() / 2;
        let metric = euclidean(DistanceAlgorithm::Hausdorff);
        check_rowwise_pair_shape(0, big, 2, &metric).unwrap();
        check_rowwise_pair_shape(1, 2, big, &metric).unwrap();
        assert!(matches!(
            check_rowwise_pair_shape(7, big, big, &metric),
            Err(TrajDistError::RowwiseFailure { row: 7, side: RowwiseSide::Pair, source })
                if matches!(*source, TrajDistError::InvalidMatrix(_))
        ));
    }

    #[test]
    fn sowd_errors_preserve_collection_or_indexed_side_context() {
        let source = || TrajDistError::InvalidMatrix("grid allocation".into());
        assert!(matches!(
            map_sowd_grid_error(SowdGridError::Collection(source())),
            TrajDistError::InvalidMatrix(message) if message == "grid allocation"
        ));
        for (err, expected_row, expected_side) in [
            (
                SowdGridError::First {
                    index: 2,
                    source: source(),
                },
                2,
                RowwiseSide::First,
            ),
            (
                SowdGridError::Second {
                    index: 4,
                    source: source(),
                },
                4,
                RowwiseSide::Second,
            ),
        ] {
            assert!(matches!(
                map_sowd_grid_error(err),
                TrajDistError::RowwiseFailure { row, side, source }
                    if row == expected_row && side == expected_side
                        && matches!(*source, TrajDistError::InvalidMatrix(ref msg) if msg == "grid allocation")
            ));
        }
    }

    #[test]
    fn oversized_trajectory_is_rejected_without_reading_coordinates() {
        struct Oversized;
        impl CoordSequence for Oversized {
            type Coord = [f64; 2];

            fn len(&self) -> usize {
                usize::MAX
            }

            fn get(&self, _: usize) -> Self::Coord {
                panic!("coordinates accessed before trajectory size preflight")
            }
        }

        let metric = euclidean(DistanceAlgorithm::Dtw);
        let normal = [[[0.0, 0.0]]];
        assert!(matches!(
            rowwise(&normal, &[Oversized], &metric, RowwiseOptions::default()),
            Err(TrajDistError::RowwiseFailure { row: 0, side: RowwiseSide::Second, source })
                if matches!(*source, TrajDistError::InvalidMatrix(_))
        ));
    }

    #[test]
    fn trajectory_errors_are_reported_in_row_major_order() {
        let good = [[0.0, 0.0]];
        let bad = [[f64::NAN, 0.0]];
        let metric = euclidean(DistanceAlgorithm::Dtw);
        let options = RowwiseOptions::default();
        for (first, side, location) in [
            (
                [good, bad],
                RowwiseSide::Second,
                TrajectoryLocation::SecondInput,
            ),
            (
                [bad, good],
                RowwiseSide::First,
                TrajectoryLocation::FirstInput,
            ),
        ] {
            assert!(matches!(
                rowwise(&first, &[bad, good], &metric, options),
                Err(TrajDistError::RowwiseFailure { row: 0, side: observed, source })
                    if observed == side && matches!(*source, TrajDistError::InvalidTrajectory {
                        location: observed, issue: TrajectoryIssue::NonFiniteCoordinate { .. }
                    } if observed == location)
            ));
        }
    }

    #[test]
    fn odd_chunk_tail_keeps_row_order() {
        let first = [[[0.0, 0.0]]; 5];
        let second = [1.0, 2.0, 3.0, 4.0, 5.0].map(|x| vec![[x, 0.0]]);
        let metric = euclidean(DistanceAlgorithm::Dtw);
        let options = RowwiseOptions {
            parallel: true,
            chunk_size: Some(2),
            ..Default::default()
        };
        assert_eq!(
            rowwise(&first, &second, &metric, options).unwrap(),
            [1.0, 2.0, 3.0, 4.0, 5.0]
        );
    }

    #[test]
    fn compute_failure_is_pair_error_and_does_not_poison_next_call() {
        let mut first = [[[0.0, 0.0]]; 5];
        let mut second = [[[0.0, 0.0]]; 5];
        first[3][0][0] = f64::MAX;
        second[3][0][0] = -f64::MAX;
        let metric = euclidean(DistanceAlgorithm::Dtw);
        for parallel in [false, true] {
            let options = RowwiseOptions {
                parallel,
                chunk_size: Some(2),
                ..Default::default()
            };
            assert!(matches!(
                rowwise(&first, &second, &metric, options),
                Err(TrajDistError::RowwiseFailure { row: 3, side: RowwiseSide::Pair, source })
                    if matches!(*source, TrajDistError::NonFiniteResult(_))
            ));
            assert_eq!(rowwise(&first, &first, &metric, options).unwrap(), [0.0; 5]);
        }
    }

    #[test]
    fn sowd_scope_controls_shared_vs_per_pair_dispatch() {
        let first = [[[0.0, 1.0]], [[-1.0, 1.0]]];
        let second = [vec![[1.0, 1.0]], vec![[-1.0, 1.0]]];
        for (scope, expected) in [
            (SowdLatticeScope::Auto, [1.0, 0.0]),
            (SowdLatticeScope::Shared, [1.0, 0.0]),
            (SowdLatticeScope::PerPair, [0.0, 0.0]),
        ] {
            let metric = Metric::sowd(1, scope).unwrap();
            assert_eq!(
                rowwise(&first, &second, &metric, RowwiseOptions::default()).unwrap(),
                expected
            );
        }
    }
}

#[cfg(test)]
mod sowd_diagnostic {
    use super::*;
    use crate::SowdLatticeScope;
    use crate::distance::sowd::CellPath;
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::hint::black_box;
    use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering::Relaxed};
    use std::time::Instant;

    struct CountingAllocator;

    #[global_allocator]
    static ALLOCATOR: CountingAllocator = CountingAllocator;
    static COUNTING: AtomicBool = AtomicBool::new(false);
    static LIVE_DELTA: AtomicIsize = AtomicIsize::new(0);
    static PEAK_DELTA: AtomicIsize = AtomicIsize::new(0);

    impl CountingAllocator {
        fn update(delta: isize) {
            if COUNTING.load(Relaxed) {
                // Signed so freeing an allocation from the baseline can put live
                // bytes below the phase's starting value.
                let live = LIVE_DELTA.fetch_add(delta, Relaxed) + delta;
                PEAK_DELTA.fetch_max(live, Relaxed);
            }
        }
    }

    // SAFETY: Forward all requests unchanged to System; accounting neither
    // allocates nor changes the pointer, layout, or return value.
    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            // SAFETY: The caller supplies a valid layout for this request.
            let ptr = unsafe { System.alloc(layout) };
            if !ptr.is_null() {
                Self::update(layout.size() as isize);
            }
            ptr
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            // SAFETY: The caller supplies a valid layout for this request.
            let ptr = unsafe { System.alloc_zeroed(layout) };
            if !ptr.is_null() {
                Self::update(layout.size() as isize);
            }
            ptr
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: The caller supplies the pointer and layout of a live allocation.
            unsafe { System.dealloc(ptr, layout) };
            Self::update(-(layout.size() as isize));
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            // SAFETY: The caller supplies a live allocation and a valid new size.
            let ptr = unsafe { System.realloc(ptr, layout, new_size) };
            if !ptr.is_null() {
                Self::update(new_size as isize - layout.size() as isize);
            }
            ptr
        }
    }

    struct PhaseCounter;

    impl PhaseCounter {
        fn start() -> Self {
            LIVE_DELTA.store(0, Relaxed);
            PEAK_DELTA.store(0, Relaxed);
            COUNTING.store(true, Relaxed);
            Self
        }
    }

    impl Drop for PhaseCounter {
        fn drop(&mut self) {
            COUNTING.store(false, Relaxed);
        }
    }

    #[derive(Clone, Copy)]
    enum Mode {
        Time,
        Memory,
    }

    impl Mode {
        // Returns nanoseconds in Time mode, incremental live bytes in Memory mode.
        fn measure<T>(self, phase: impl FnOnce() -> T) -> (T, u128) {
            match self {
                Self::Time => {
                    let start = Instant::now();
                    let value = phase();
                    (value, start.elapsed().as_nanos())
                }
                Self::Memory => {
                    let counter = PhaseCounter::start();
                    let value = phase();
                    drop(counter);
                    (value, PEAK_DELTA.load(Relaxed) as u128)
                }
            }
        }
    }

    fn retained_side_bytes(paths: &Vec<CellPath>) -> usize {
        paths.capacity() * size_of::<CellPath>()
            + paths
                .iter()
                .map(|path| path.capacity() * size_of::<[i64; 2]>())
                .sum::<usize>()
    }

    fn median(samples: &mut [u128]) -> u128 {
        samples.sort_unstable();
        samples[samples.len() / 2]
    }

    /// Run alone in release with `--ignored --nocapture --test-threads=1`.
    /// Set `ROWWISE_DIAG_MODE=time` or `memory`; optionally set `ROWWISE_DIAG_ROWS`.
    #[test]
    #[ignore = "SOWD phase diagnostic; run alone in release with ROWWISE_DIAG_MODE=time or memory"]
    fn rowwise_sowd_phase_diagnostic() {
        const PRECISION: usize = 5;
        const POINTS: usize = 8;
        const CELL_DEGREES: f64 = 360.0 / 8192.0;
        const TIME_SAMPLES: usize = 11;

        let mode = match std::env::var("ROWWISE_DIAG_MODE").as_deref() {
            Ok("time") => Mode::Time,
            Ok("memory") => Mode::Memory,
            _ => panic!("set ROWWISE_DIAG_MODE=time or memory"),
        };
        let rows = match std::env::var("ROWWISE_DIAG_ROWS") {
            Ok(value) => value.parse::<usize>().expect("invalid ROWWISE_DIAG_ROWS"),
            Err(std::env::VarError::NotPresent) => 192,
            Err(err) => panic!("invalid ROWWISE_DIAG_ROWS: {err}"),
        };
        assert!((3..=4096).contains(&rows), "expected 3..=4096 rows");

        let mut first = Vec::with_capacity(rows);
        let mut second = Vec::with_capacity(rows);
        let mut expected = Vec::with_capacity(rows);
        for row in 0..rows {
            // Precision-five geohashes have equally spaced longitude and latitude
            // edges at multiples of CELL_DEGREES. Place vertices at cell centers.
            // Each pair crosses the same columns along horizontal lines, 0, 1,
            // or 2 cells apart, so every nearest-cell distance is that offset.
            let lat = 850.5 + (row % 7) as f64;
            let offset = (row % 3) as f64;
            let track = |lane: f64| -> [[f64; 2]; POINTS] {
                std::array::from_fn(|col| {
                    let lon = -2775.5 + (row % 5 + 2 * col) as f64;
                    [lon * CELL_DEGREES, lane * CELL_DEGREES]
                })
            };
            first.push(track(lat));
            second.push(track(lat + offset));
            expected.push(offset);
        }
        let shared = Metric::sowd(PRECISION, SowdLatticeScope::Shared).unwrap();
        let auto = Metric::sowd(PRECISION, SowdLatticeScope::Auto).unwrap();
        let per_pair = Metric::sowd(PRECISION, SowdLatticeScope::PerPair).unwrap();
        let options = RowwiseOptions::default();
        for (row, (a, b)) in first.iter().zip(&second).enumerate() {
            validate_entry(a, &shared, TrajectoryLocation::FirstInput).unwrap();
            validate_entry(b, &shared, TrajectoryLocation::SecondInput).unwrap();
            check_rowwise_pair_shape(row, a.len(), b.len(), &shared).unwrap();
        }

        let run = |metric| rowwise_validated(&first, &second, metric, options).unwrap();
        let reference: Vec<_> = first
            .iter()
            .zip(&second)
            .map(|(a, b)| crate::sowd(a, b, PRECISION).unwrap())
            .collect();
        assert_eq!(run(&shared), expected);
        assert_eq!(run(&auto), expected);
        assert_eq!(run(&per_pair), reference);
        assert!(
            sowd_rowwise_cells(&first, &second, &per_pair)
                .unwrap()
                .is_none()
        );

        let phases = || {
            let (prepared, prep) = mode.measure(|| sowd_rowwise_cells(&first, &second, &shared));
            let paths = prepared.unwrap().unwrap();
            let retained = retained_side_bytes(&paths.first) + retained_side_bytes(&paths.second);
            let (values, compute) = mode.measure(|| {
                // Match the serial rowwise path: allocate its output and fill
                // it using the production cell kernel on the retained paths.
                let mut values = allocate_output(rows).unwrap();
                for ((value, a), b) in values.iter_mut().zip(&paths.first).zip(&paths.second) {
                    *value = validation::finite(sowd_grid_cells(a, b)).unwrap();
                }
                values
            });
            assert_eq!(values, expected);
            (retained, prep, compute)
        };
        let (retained, prep, compute) = phases();
        println!("rowwise_sowd rows={rows} points_per_track={POINTS} precision={PRECISION}");
        println!(
            "rowwise_sowd check shared_expected=ok auto_equals_shared=ok per_pair_equals_scalar=ok"
        );
        println!("rowwise_sowd scope=shared_auto retained_path_bytes={retained}");
        match mode {
            Mode::Memory => {
                assert!(prep >= retained as u128);
                assert!(compute >= (rows * size_of::<f64>()) as u128);
                println!(
                    "rowwise_sowd mode=memory scope=shared_auto prep_peak_incremental_bytes={prep} compute_peak_incremental_bytes={compute}"
                );
            }
            Mode::Time => {
                let mut prep = [0; TIME_SAMPLES];
                let mut compute = [0; TIME_SAMPLES];
                let mut shared_total = [0; TIME_SAMPLES];
                let mut per_pair_total = [0; TIME_SAMPLES];
                for i in 0..TIME_SAMPLES {
                    (_, prep[i], compute[i]) = phases();
                    let (values, elapsed) = mode.measure(|| run(&shared));
                    black_box(&values);
                    drop(values);
                    shared_total[i] = elapsed;
                    let (values, elapsed) = mode.measure(|| run(&per_pair));
                    black_box(&values);
                    per_pair_total[i] = elapsed;
                }
                println!(
                    "rowwise_sowd mode=time scope=shared_auto samples={TIME_SAMPLES} prep_median_ns={} compute_median_ns={}",
                    median(&mut prep),
                    median(&mut compute),
                );
                println!(
                    "rowwise_sowd mode=time scope=shared end_to_end_median_ns={}",
                    median(&mut shared_total),
                );
                println!(
                    "rowwise_sowd mode=time scope=per_pair end_to_end_median_ns={} includes=per_pair_lattice+rasterization+distance",
                    median(&mut per_pair_total),
                );
            }
        }
    }
}
