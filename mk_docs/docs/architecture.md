# Architecture

## Source layout

- `src/lib.rs` exports the Rust API from the crate root. `src/err.rs` defines the structured errors.
- `src/traits/` defines the XY point and sequence traits and `SoACoords`, a borrowed columnar view.
- `src/distance/` contains geometry, validation, single-pair and cost-matrix entry points, dynamic-programming kernels, private calculators and reusable `Scratch` storage. `src/distance/batch/` implements `Metric`, collection validation, scheduling and SOWD lattice preparation.
- `src/binding/` parses Python inputs, maps errors and wraps the checked core. `python/traj_dist_rs` re-exports the extension and ships generated type stubs.

## Coordinate abstraction

Implement `AsCoord` for XY access and `CoordSequence` for trajectory indexing, or pass built-in arrays, slices and vectors. `SoACoords::new` borrows two same-length `&[f64]` slices; `SoACoords::from_ranges` partitions shared columns with validated offsets without copying individual points. Single-pair APIs accept different coordinate representations on the two sides; collection APIs still use a single element type. [Known Limitations](known_limitations.md) describes the view and trait preconditions. The library does not own CRS, extraction of geometry, null handling, Z/M interpretation or row-error policy.

## Distance core

Use immutable `Metric` for scalar work and reuse mutable `Scratch` per worker. `Scratch` shares no results across calls; it retains intermediate capacity until `shrink()`. Use named coordinate calls for optional DP tables and `*_from_cost_matrix` for supported measures on borrowed row-major costs. The calculator, geometry cache and grid machinery are private. Callers can supply materialized custom costs, not lazy callbacks.

The core validates configuration before computation. Batch validates each trajectory once before the pair loop and returns no partial output on error. `pdist` writes condensed `i < j` order; `cdist` writes flat row-major order. With `parallel`, disjoint portions of the output are processed by Rayon; the optional `progress` feature renders to stderr. `BatchOptions` defaults to serial and silent. `PARALLEL_ENABLED` reports whether the build supports parallel batch calls.

## Python bindings

Python borrows supported C-contiguous `float64` arrays; lists are converted to owned Rust data. The bindings check shapes, allocation sizes and Python array borrows. Only the batch `pdist`/`cdist` bindings detach the GIL around computation; single-pair bindings hold it on conventional GIL builds, while a free-threaded build imports with the GIL off by design. Do not mutate borrowed buffers during calls. Python `cdist` exposes a two-dimensional NumPy output; DP tables are still flat. See the [Python guide](usage_for_python.ipynb).

## Feature flags

| Cargo feature | What it enables |
|---|---|
| none (default) | Checked 2D Rust core without Rayon, PyO3 or bincode |
| `serialize` | Existing bincode `Encode`/`Decode` on `DpResult` |
| `parallel` | Rayon batch execution; without it, a requested parallel run warns and runs sequentially |
| `progress` | Batch progress display |
| `python-binding` | Python extension (also enables `progress` and `serialize`); wheels additionally enable `parallel` |

[Algorithm Coverage](algorithm_coverage.md) describes the mathematical behavior; [Upgrading from 1.x](migrating_from_1_x.md) covers the changes to public paths and extension points.
