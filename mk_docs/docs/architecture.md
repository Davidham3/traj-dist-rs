# Architecture

## Source layout

- `src/lib.rs` exports the Rust API from the crate root. `src/err.rs` defines the structured errors.
- `src/traits/` defines the XY point and sequence traits and `SoACoords`, a borrowed columnar view.
- `src/distance/` contains geometry, validation, single-pair and cost-matrix entry points, dynamic-programming kernels, private calculators and reusable `Scratch` storage. `src/distance/batch/` implements `Metric`, collection validation, scheduling and SOWD lattice preparation.
- `src/binding/` parses Python inputs, maps errors and wraps the checked core. `python/traj_dist_rs` re-exports the extension and ships generated type stubs.

## Coordinate abstraction

Implement `AsCoord` for XY access and `CoordSequence` for trajectory indexing, or pass built-in arrays, slices and vectors. `SoACoords::new` borrows two same-length `&[f64]` slices; `SoACoords::from_ranges` partitions shared columns with validated offsets without copying individual points. Single-pair APIs and `rowwise` accept different coordinate representations on the two sides; `cdist` uses a single element type. [Known Limitations](known_limitations.md) describes the view and trait preconditions. The library does not own CRS, extraction of geometry, null handling, Z/M interpretation or row-error policy.

## Distance core

Use immutable `Metric` for scalar work and reuse mutable `Scratch` per worker. `Scratch` shares no results across calls; it retains intermediate capacity until `shrink()`. Use named coordinate calls for optional DP tables and `*_from_cost_matrix` for supported measures on borrowed row-major costs. The calculator, geometry cache and grid machinery are private. Callers can supply materialized custom costs, not lazy callbacks.

The core validates configuration before computation. Batch validates each trajectory once before the pair loop and returns no partial output on error. `pdist` writes condensed `i < j` order; `cdist` writes flat row-major order. With `parallel`, disjoint portions of the output are processed by Rayon; the optional `progress` feature renders to stderr. `BatchOptions` defaults to serial and silent. `PARALLEL_ENABLED` reports whether the build supports parallel batch calls.

## Aligned batches with `rowwise`

Import the Rust API from `traj_dist_rs::{rowwise, RowwiseOptions, RowwiseSide, SowdLatticeScope}`. `rowwise(first, second, &metric, options)` accepts two slices whose element types can be distinct (`CoordSequence + Sync` on each side) and returns `Result<Vec<f64>, TrajDistError>`. `RowwiseOptions::default()` sets `parallel=false`, `show_progress=false` and `chunk_size=None`; `BatchOptions` is unchanged.

1. **Serial preflight.** Rust checks for a length mismatch first, then for two empty collections, then for `chunk_size = Some(0)`. Python instead checks `chunk_size` before consuming either iterable. Both validate trajectories in row order, first side before second, before calling `validation::working_shape(..., DpOutput::DistanceOnly)` for **each actual pair**, never the independent maxima of the two collections. This checks addressability and arithmetic, not available memory; SOWD has its own lattice/path checks.
2. **SOWD preparation.** `Auto` and `Shared` compute one lattice over both collections and rasterize both sides before parallel dispatch. Workers then compare the prepared paths. `PerPair` instead uses the validated metric and local `Scratch` to build each pair's lattice. `Metric::sowd(precision, scope)` constructs a spherical metric; `sowd_lattice_scope()` returns `None` for other measures. The scope lives on `Metric`, not in `DistanceAlgorithm::Sowd { precision }`; rebuilding with `Metric::new(metric.algorithm(), metric.distance_type())` selects `Auto` again for SOWD.
3. **Compute.** Allocate one output vector; serial execution reuses one `Scratch`. Parallel execution uses `par_chunks_mut` for disjoint output slices and `try_for_each_init` for job-local `Scratch`. A Rayon job may process several slices using its own scratch. `chunk_size` caps rows per slice at `min(k, n)` for explicit `k > 0`; it is not a worker or task count. With `None`, use `ceil(n / (4 * max(1, threads)))` clamped to `[1, 128]`, with saturating multiplication and the active Rayon pool's thread count. Serial execution (including fallback when `parallel` is disabled) still validates the option but does not use it. Progress counts completed rows after serial preparation.
4. **Errors.** `TrajDistError::RowwiseFailure { row, side, source }` wraps row-specific errors with `RowwiseSide::{First, Second, Pair}` and a boxed source. Collection errors have no fabricated row. Parallel compute may return any observed failure; no partial output is exposed. See the [input and error contract](known_limitations.md#aligned-batches-input-and-error-contract).

## Python bindings

`rowwise(trajectories_a, trajectories_b, metric, *, parallel=True, show_progress=False, chunk_size=None)` returns a 1D `float64` NumPy array in input order. `Metric.sowd(precision=7, *, lattice_scope="auto")` takes `"auto"`, `"shared"` or `"per_pair"`. An explicit `chunk_size` must be a positive Python `int` fitting `usize`; zero, negative and out-of-range integers raise `TrajDistError`, and `bool` and other types raise `TypeError`.

While attached to Python, the binding validates options, collects each finite outer iterable once, and checks cardinality and output size before converting rows. Do not pass the same one-shot iterator as both arguments. The outer iterables are materialized as object references before row conversion, so yielded trajectories and their point objects must stay stable until the call returns; a generator that reuses a mutable buffer must yield independent snapshots. It converts and validates in row order using one arena across both sides: it copies trajectory lists and borrows native-endian, aligned, C-contiguous `float64` arrays of shape `(L, 2)`. The arena keeps Python owners and read guards attached; `py.detach` receives only native views for pair-shape checks, SOWD preparation and computation, without revalidating coordinates. All three batch bindings release the GIL around computation on conventional builds; single-pair bindings hold it. Keep borrowed array data and metadata unchanged throughout the call. `cdist` exposes a two-dimensional NumPy output; DP tables remain flat. See the [Python guide](usage_for_python.ipynb).

`RowwiseError` subclasses `TrajDistError` and exposes read-only `row` (zero-based), `side` (`"first"`, `"second"`, `"pair"`) and `category`. Row conversion/borrow errors use `"conversion"` and chain the original exception as `__cause__` by identity; `__cause__` is standard writable Python exception chaining. Rust `InvalidTrajectory`, `InvalidParams`, `InvalidMatrix`/`InvalidMatrixCell`, `DataConversionError` and `NonFiniteResult` map to `"invalid_trajectory"`, `"invalid_params"`, `"invalid_matrix"`, `"data_conversion"` and `"non_finite_result"`, respectively. `UncertainFrechetDecision` and other unmapped sources use `"other"`. Top-level argument and outer iterator exceptions propagate without row wrapping. `MemoryError` and control-flow `BaseException` subclasses (`KeyboardInterrupt`, `SystemExit`, `GeneratorExit`) raised during coordinate conversion also propagate unchanged rather than being wrapped in `RowwiseError`.

## Feature flags

| Cargo feature | What it enables |
|---|---|
| none (default) | Checked 2D Rust core without Rayon, PyO3 or bincode |
| `serialize` | Existing bincode `Encode`/`Decode` on `DpResult` |
| `parallel` | Rayon batch execution; without it, a requested parallel run warns and runs sequentially |
| `progress` | Batch progress display |
| `python-binding` | Python extension (also enables `progress` and `serialize`); wheels additionally enable `parallel` |

[Algorithm Coverage](algorithm_coverage.md) describes the mathematical behavior; [Upgrading from 1.x](migrating_from_1_x.md) covers the changes to public paths and extension points.
