# Architecture

This page maps the pure-Rust algorithms, the coordinate abstraction, and the
optional Python bindings. The module files behind the public paths are an
implementation detail.

## Source layout

```text
traj-dist-rs/src/
├── lib.rs            # modules, re-exports, prelude, PARALLEL_ENABLED, pyo3 _lib
├── err.rs            # TrajDistError
├── traits/           # mod.rs re-exports; coord.rs AsCoord/CoordSequence + standard impls
│   └── soa.rs        # borrowed SoA views: SoACoord, SoACoords (new, from_ranges)
├── distance/         # pure algorithms, no Python dependency
│   ├── mod.rs        # DpResult + algorithm modules
│   ├── base.rs       # DistanceCalculator, TrajectoryCalculator, PrecomputedDistanceCalculator
│   ├── scratch.rs    # reusable Scratch buffers for Metric::distance_with_scratch
│   ├── geohash.rs    # small in-tree geohash codec used by SOWD
│   ├── distance_type.rs  euclidean.rs  spherical.rs  utils.rs
│   ├── sspd.rs dtw.rs hausdorff.rs lcss.rs edr.rs erp.rs
│   ├── discret_frechet.rs frechet.rs edwp.rs sowd.rs
│   └── batch/        # mod.rs re-exports; pdist.rs / cdist.rs; metric.rs DistanceAlgorithm+Metric
│                     # cells.rs SOWD batch pre-gridding; progress.rs progress + parallel warning
├── binding/          # behind `python-binding`: mod.rs (validation, parse_distance_type),
│                     # err.rs (PyValueError), batch.rs (PyMetric, pdist/cdist),
│                     # distance/ (per-algorithm wrappers), sequence/ (list/NumPy conversion)
└── bin/stub_gen.rs   # generates python/traj_dist_rs/_lib.pyi
```

## Crate root (`lib.rs`)

`lib.rs` declares the public modules (`distance`, `err`, `traits`) plus the
private `binding` module behind `python-binding`. It re-exports the single-pair
entry points, batch API, calculator types, `DpResult`, `DistanceType`,
`TrajDistError`, `AsCoord` / `CoordSequence`, and `SoACoord` / `SoACoords` at the
crate root and in `traj_dist_rs::prelude`.

`PARALLEL_ENABLED` is a `const bool` from `cfg!(feature = "parallel")`. Pass it
as the `parallel` argument of `pdist` / `cdist` so a build without the feature
degrades to sequential computation (a one-time stderr warning is emitted when
`parallel = true` is requested without it). With `python-binding`, `lib.rs`
registers the PyO3 extension module `traj_dist_rs._lib` with
`#[pymodule(gil_used = false)]`, promising a free-threaded interpreter that
import is safe with the GIL off — hence the supported `cp*t` wheels.

## Coordinate abstraction (`traits/`)

Algorithms are generic over `CoordSequence` and read points through
`AsCoord::x()` / `AsCoord::y()`. `coord.rs` implements `AsCoord` for `[f64; 2]`
(lifted through references) and `CoordSequence` for `[T]`, `[T; N]`, `Vec<T>`,
and `&T` where `T: CoordSequence`.

`soa.rs` provides the borrowed struct-of-arrays view for columnar geometry
(Arrow / GeoArrow, and therefore GeoPolars), which keeps line vertices in one
flat `x` and one flat `y` buffer. `SoACoords::new(x, y)` borrows a single line
from two equal-length slices; `SoACoords::from_ranges(x, y, offsets)` returns
a `Vec` of views, where line `i` spans `offsets[i]..offsets[i + 1]`.
Repeated offsets produce empty views. The buffers can have an unused prefix
or suffix, but consecutive ranges cannot skip points between rows. The `Vec`
allocates space for the views, not the coordinates. Each view implements
`CoordSequence` with `SoACoord` as its coordinate type, so every algorithm
and `pdist` / `cdist` accept it directly, including under `parallel`.

## Distance core (`distance/`)

The module has no Python dependency and compiles in a default Rust build. Each
algorithm lives in its own file. `euclidean.rs` and `spherical.rs` hold the
shared point / point-to-segment kernels (spherical is the Haversine /
great-circle kernel, `R = 6378137.0` m); `utils.rs` has cross-algorithm helpers;
`distance_type.rs` defines `DistanceType`.

`base.rs` contains the DP plumbing: `DistanceCalculator` (per-cell distance
interface), `TrajectoryCalculator` (cell distances on demand from two coordinate
sequences), `PrecomputedDistanceCalculator` (caller-supplied distance matrix,
with optional gap-distance vectors for ERP), and the shared degenerate-input
guard (`NaN` dominates, infinities yield `Infinity`).

`batch/` builds on `Metric` (algorithm + hyperparameters) and `DistanceType`:

- `metric.rs`: `DistanceAlgorithm` and `Metric`; `Metric::new` validates
  algorithm/distance-type combinations and hyperparameters up front,
  `Metric::distance` dispatches a single pair, and
  `Metric::distance_with_scratch` threads a caller-owned `Scratch` through the
  same algorithms.
- `scratch.rs`: public `Scratch` (`new`, `shrink`, private buffers) holding
  intermediate DP rows, point tables, segment lengths, spherical caches, and
  EDwP/Fréchet/SOWD temporaries. Buffers grow on demand and retain high-water
  capacity; every call resets logical contents. `Scratch` is `Send` but not
  `Sync` (one per worker thread), while `Metric` stays `Sync`. See the
  [Scratch benchmark](scratch_benchmark.md) for row-loop reuse measurements.
- `cells.rs`: SOWD's batch pre-step, rasterizing the whole batch once onto one
  shared geohash lattice so matrix entries stay comparable.
- `progress.rs`: `indicatif` reporting (terminal bar or periodic non-TTY
  logging) and the "parallel ignored" warning.
- `pdist.rs` / `cdist.rs`: the condensed `n * (n - 1) / 2` vector and the flat
  `n_a * n_b` matrix; both use Rayon's global pool when `parallel` is requested
  and the feature is enabled.
- `mod.rs`: re-exports the public batch surface.

## Python bindings (`binding/`)

Compiled only with `python-binding`, which also enables `progress`, PyO3, NumPy
and the stub generator. `distance/<algorithm>.rs` holds the `#[pyfunction]`
wrappers and `*_with_matrix` entry points; `sequence/` converts Python input
(NumPy arrays become a borrowed `TrajectoryRef`, lists become owned
`[f64; 2]` vectors); `batch.rs` exposes the `Metric` class (factory methods
only) and `pdist` / `cdist`, releasing the GIL around the Rust batch calls;
`err.rs` maps `TrajDistError` to `PyValueError`; and `mod.rs` holds shared
boundary helpers — `eps`, gap point, distance matrix and allocation-budget
validation, `DpResult` / pickle support, and `parse_distance_type`.

## Feature flags

| Feature | Effect |
|---------|--------|
| `serialize` (default) | Enables `bincode::Encode` / `bincode::Decode` for `DpResult`; required by Python pickle support |
| `python-binding` | Compiles `binding/`, enables PyO3 / NumPy / stub generation, implies `progress` and `serialize` |
| `parallel` | Enables Rayon-based `pdist` / `cdist`; sets `PARALLEL_ENABLED` |
| `progress` | Enables `indicatif` progress reporting for batch calls |

With default features the crate enables `serialize`; with
`default-features = false` it is a pure Rust library depending only on
`thiserror`, with sequential batch computation. The `parallel` and
`show_progress` arguments are accepted on every build; without the matching
feature they are ignored. The geohash codec used by SOWD is in-tree, so neither
SOWD nor any other algorithm needs an extra dependency.
