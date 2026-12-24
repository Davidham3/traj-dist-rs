# traj-dist-rs

**High-performance trajectory distance & similarity measures in Rust and Python.**

A high-performance Rust implementation of trajectory distance algorithms with Python bindings, offering significant speed improvements over the original [traj-dist](https://github.com/bguillouet/traj-dist) library.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![Rust Version](https://img.shields.io/badge/rust-1.85%2B-orange)](https://www.rust-lang.org/)

## About

**traj-dist-rs** is a high-performance trajectory distance calculation library written in Rust, providing both native Rust APIs and Python bindings via PyO3. It is based on the original [traj-dist](https://github.com/bguillouet/traj-dist) library with additional algorithms (e.g., EDwP), focusing on performance optimization and modern language features.

### Why traj-dist-rs?

- **Performance**: **~295x faster** than `traj-dist`'s Python implementation and **~24.3x faster** than Cython implementation on average
- **Batch Computation**: Native `pdist` and `cdist` functions with parallel support up to **~60.8x** faster than `traj-dist`
- **Zero Dependencies**: Only requires **numpy >= 1.21** - no heavy dependencies like polars, pyarrow, pandas, or shapely
- **Safety**: Rust's memory safety guarantees eliminate common runtime errors
- **Cross-platform**: Supports Linux, macOS, and Windows with native binaries
- **Dual API**: Use it from Python or Rust with minimal overhead
- **Accuracy**: Euclidean and spherical values match the traj-dist baseline within the correctness-suite tolerance (1.5e-8), except where the baseline itself contradicts the algorithm definition: spherical SSPD intentionally returns the mean (half of the unpatched upstream), `edr()` intentionally follows the paper while `edr_compat_traj_dist()` reproduces traj-dist bit-for-bit, and `frechet()` intentionally returns the exact continuous distance where the traj-dist kernel is an approximation. See [Known limitations](mk_docs/docs/known_limitations.md)

## Performance Overview

![traj-dist-rs benchmark speedup](mk_docs/docs/assets/benchmark_speedup_readme.svg)

**Median benchmark summary**:
- **~295x faster than `traj-dist (Python)`** on average
- **~24.3x faster than `traj-dist (Cython)`** on average
- Parallel batch `pdist` / `cdist` reaches up to **~60.8x speedup** on large inputs

See [performance.md](mk_docs/docs/performance.md) for the full 1.3.0 benchmark report and additional plots; [scratch_benchmark.md](mk_docs/docs/scratch_benchmark.md) covers the reusable `Scratch` row-loop benchmark.

## Features

### Supported Distance Algorithms

| Algorithm | Full Name | Best For |
|-----------|-----------|----------|
| **SSPD** | Symmetric Segment-Path Distance | General similarity, noise tolerance |
| **DTW** | Dynamic Time Warping | Similarity with time warping, flexible alignment |
| **Frechet** | Fréchet Distance (Continuous) | Exact geometric similarity, considers all curve points |
| **Discret Frechet** | Discrete Fréchet Distance | Geometric similarity, path-based matching |
| **Hausdorff** | Hausdorff Distance | Maximum distance, outlier-sensitive similarity |
| **LCSS** | Longest Common Subsequence | Robust similarity with noise tolerance |
| **EDR** | Edit Distance on Real sequence | Similarity with noise and outlier tolerance |
| **ERP** | Edit distance with Real Penalty | Robust similarity with gap handling |
| **EDwP** | Edit Distance with Projections | Inconsistent sampling rates, projection-based matching |
| **SOWD** | Symmetrized One-Way Distance | Grid-space comparison on a geohash lattice, batch trajectory matching |

SOWD is Spherical-only and reports distances in cell-index units. See [Algorithm coverage](mk_docs/docs/algorithm_coverage.md).

### Distance Types

`traj-dist-rs` takes x/y coordinates as supplied. It does not read CRS metadata,
check that two trajectories share a CRS, or reproject coordinates.

- **Euclidean** — planar distance in the input coordinate units. Raw longitude and latitude would be measured in degree space, not in metres.
- **Spherical** — Haversine distance in metres for `[longitude, latitude]` in degrees, using a fixed radius of 6,378,137 m. This is a spherical model, not an ellipsoidal geodesic.

See [Distance models and coordinate assumptions](mk_docs/docs/algorithm_coverage.md#distance-models-and-coordinate-assumptions) for algorithm support and output units.

### Batch Computation

- **`pdist`** - Pairwise distance matrix for trajectory collections (compressed format)
- **`cdist`** - Cross-distance matrix between two trajectory collections
- **Parallel processing** - Automatic parallelization using Rayon for large datasets
- **Progress display** - Built-in progress bar via `show_progress=True` (powered by `indicatif`, rendered to stderr)
- **Metric API** - Type-safe configuration with factory methods

### Additional Features

- Matrix return for DP-based algorithms (DTW, LCSS, EDR, ERP, Discret Frechet, EDwP)
- Zero-copy columnar (struct-of-arrays) input via `SoACoords`: `SoACoords::new(&x, &y)` borrows one line from separate x/y buffers, and `SoACoords::from_ranges(&x, &y, &offsets)` builds one view per line from a shared buffer pair plus an Arrow-style offset array. The views implement `CoordSequence`, so every algorithm and `pdist` / `cdist` accept them directly, including with the `parallel` feature, without copying points into `Vec<[f64; 2]>`
- Reusable `Scratch` buffers for row-at-a-time Rust computation: `Metric::distance_with_scratch(&mut scratch, &t1, &t2)` reuses DP rows, tables, segment lengths and spherical caches across rows; use one `Scratch` per worker thread and call `Scratch::shrink()` when done. See the [Scratch row-loop benchmark](mk_docs/docs/scratch_benchmark.md)
- Precomputed distance matrix support for efficient batch computations
- Zero-copy NumPy array support for optimal performance
- Pickle serialization for `DpResult` objects (compatible with joblib)
- Comprehensive error handling for invalid inputs
- Full Python type hints for better IDE support

### Keywords / Search Terms

Common search terms related to this library:

- **Core concepts**: trajectory similarity, trajectory distance, similarity measures, trajectory analysis
- **Algorithms**: DTW, LCSS, EDR, ERP, Fréchet distance, Hausdorff distance, SSPD, SOWD, EDwP
- **Applications**: trajectory clustering, trajectory similarity search, nearest neighbor retrieval, mobility data analysis, GPS trace analysis
- **Domains**: time series similarity, spatiotemporal data, movement pattern mining, anomaly detection

### Migration from traj-dist

If you used the original `traj-dist` library, most of its surface carries over at a
fraction of the runtime. It is not a drop-in replacement: algorithm coverage,
hyperparameter defaults, return types and degenerate-input signals all differ. The
complete lists are in [Algorithm coverage](mk_docs/docs/algorithm_coverage.md) and
[Known limitations](mk_docs/docs/known_limitations.md); the headline items:

- **SOWD: ported, different surface**: `traj_dist_rs.sowd(t1, t2, precision=7)` covers traj-dist's `sowd_grid(t1, t2, type_d="spherical", converted=False, precision=p)`, and `Metric.sowd(precision=...)` powers `pdist` / `cdist` with one shared lattice per batch. No `converted` parameter, degenerate inputs follow the `NaN` / `Infinity` / `f64::MAX` contract instead of raising `IndexError`. Values match upstream bit-for-bit on the golden corpus
- **Not everywhere**: continuous Fréchet is Euclidean-only (traj-dist restricts it to `euclidean` too). Discrete Fréchet and EDwP accept both distance types here since 1.1.0, where traj-dist is Euclidean-only for the former and has no EDwP at all
- **API differences**: single-pair functions take a required `dist_type` (the `Metric` factories take `type_d`); `eps` and `g` are required where traj-dist defaults them to `200` and `(0, 0)`; DP-based algorithms return a `DpResult` (`.distance`) rather than a float; `pdist` / `cdist` take a `Metric` object rather than a metric name
- **Degenerate inputs signal differently**: traj-dist returns `inf`, the magic number `9e100`, or raises `ZeroDivisionError` / `IndexError`. traj-dist-rs returns `NaN`, `Infinity`, or exactly `f64::MAX` (`1.7976931348623157e308`). A `math.isinf(d)` or `d == 9e100` check silently stops detecting anything
- **Known intentional divergence**: spherical SSPD returns the mean of the two directional distances (per the SSPD definition); the unpatched traj-dist returns twice that value (upstream bug, see CHANGELOG 1.0.0-rc.6)
- **Known intentional divergence**: `edr()` follows the paper definition (Chen et al., SIGMOD 2005, Definition 2): the DP base case is `pi[i][0] = i`, `pi[0][j] = j` and points match when the distance is `<= eps`, so dropping leading points is no longer free and values can be larger than traj-dist returns (e.g. `[[0,0],[10,0],[11,0],[12,0]]` vs `[[10,0],[11,0],[12,0]]` with `eps=0.5`: 0.25 here vs 0.0 there). Use `edr_compat_traj_dist()` / `Metric.edr_compat_traj_dist()` to reproduce the original traj-dist behavior (zero-initialized boundary, strict `<`) bit-for-bit
- **Behavior change (no compat entry, on purpose)**: `frechet()` now computes the continuous Fréchet distance exactly, via an exact Eiter–Mannila decision predicate (directional free-space propagation) bisected to machine precision. The previous implementation, inherited from traj-dist, was a defective approximation: e.g. `[[0,0],[10,0]]` vs `[[0,0],[5,10],[10,0]]` returned 8.94427190999916, below the provable lower bound 10.0, and results could violate `d_cont <= d_discrete`. Values will change systematically, usually upward. Unlike `edr`, no `frechet_compat_traj_dist()` is offered: the old numbers were errors, not an alternative convention.
- **Performance**: ~24.3x faster than Cython implementation on average (~12x for Euclidean distances; ~36.7x for spherical; ~295x vs. the pure-Python traj-dist implementation). See `mk_docs/docs/performance.md` for the full 1.3.0 benchmark.

## Algorithm coverage and limitations

Two reference pages describe the boundaries of what this library computes:

| Page | Contents |
|------|----------|
| [Algorithm coverage](mk_docs/docs/algorithm_coverage.md) | Per-algorithm table of supported `type_d` values, required hyperparameters, return types and matrix shapes, `Metric` factories, Rust entry points, the traj-dist equivalent of every function, and the SOWD port with its deliberate divergences |
| [Known limitations](mk_docs/docs/known_limitations.md) | The degenerate-input contract (`NaN`, `Infinity`, the exact `f64::MAX` sentinel), the traj-dist sentinel migration warning, input-rejection rules and resource caps, and the conventions that differ from the original papers |

Read the second one before porting code that inspects return values: the sentinel for
"not computable" here is `1.7976931348623157e308`, not `inf`.

## Quick Start

### Python

```python
import numpy as np
import traj_dist_rs

# Define trajectories as list of [x, y] coordinates or numpy arrays
traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

# Calculate SSPD distance
distance = traj_dist_rs.sspd(traj1, traj2, dist_type="euclidean")
print(f"SSPD distance: {distance}")

# Calculate DTW distance (returns DpResult with distance and optional matrix)
result = traj_dist_rs.dtw(traj1, traj2, dist_type="euclidean", use_full_matrix=False)
print(f"DTW distance: {result.distance}")

# Calculate Hausdorff distance
distance = traj_dist_rs.hausdorff(traj1, traj2, dist_type="spherical")
print(f"Hausdorff distance: {distance}")

# Batch computation with pdist (pairwise distances)
trajectories = [np.array([[0.0, 0.0], [1.0, 1.0]]) for _ in range(10)]
metric = traj_dist_rs.Metric.sspd(type_d="euclidean")
distances = traj_dist_rs.pdist(trajectories, metric=metric, parallel=True)
print(f"Computed {len(distances)} pairwise distances")

# With progress bar (rendered to stderr)
distances = traj_dist_rs.pdist(trajectories, metric=metric, parallel=True, show_progress=True)

# Cross-distance computation with cdist
dist_matrix = traj_dist_rs.cdist(trajectories[:5], trajectories[5:], metric=metric)
print(f"Distance matrix shape: {dist_matrix.shape}")
```

### Rust

```rust
use traj_dist_rs::distance::sspd::sspd;
use traj_dist_rs::distance::dtw::dtw;
use traj_dist_rs::distance::base::TrajectoryCalculator;
use traj_dist_rs::distance::distance_type::DistanceType;
use traj_dist_rs::distance::batch::{pdist, Metric, DistanceAlgorithm};

fn main() {
    let traj1 = vec![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let traj2 = vec![[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]];

    // Calculate SSPD distance
    let dist = sspd(&traj1, &traj2, DistanceType::Euclidean);
    println!("SSPD distance: {}", dist);

    // Calculate DTW distance
    let calculator = TrajectoryCalculator::new(&traj1, &traj2, DistanceType::Euclidean);
    let result = dtw(&calculator, false);
    println!("DTW distance: {}", result.distance);

    // Batch computation with pdist
    let trajectories = vec![
        vec![[0.0, 0.0], [1.0, 1.0]],
        vec![[0.0, 1.0], [1.0, 0.0]],
        vec![[0.5, 0.5], [1.5, 1.5]],
    ];
    let metric = Metric::new(DistanceAlgorithm::SSPD, DistanceType::Euclidean).unwrap();
    let distances = pdist(&trajectories, &metric, true, true).unwrap();
    println!("Computed {} pairwise distances", distances.len());
}
```

Columnar (struct-of-arrays) buffers, as stored by Arrow / GeoArrow, can be passed
without copying any point:

```rust
use traj_dist_rs::distance::batch::{pdist, DistanceAlgorithm, Metric};
use traj_dist_rs::distance::distance_type::DistanceType;
use traj_dist_rs::traits::SoACoords;

fn main() {
    // One shared x/y buffer pair plus Arrow-style offsets for three lines:
    // line 0 = 0..3, line 1 = 3..6, line 2 = 6..8
    let x = vec![0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 5.0, 6.0];
    let y = vec![0.0, 1.0, 2.0, 1.0, 0.0, 3.0, 5.0, 6.0];
    let views = SoACoords::from_ranges(&x, &y, &[0, 3, 6, 8]);

    let metric = Metric::new(DistanceAlgorithm::SSPD, DistanceType::Euclidean).unwrap();
    let distances = pdist(&views, &metric, true, false).unwrap();
    println!("Computed {} pairwise distances", distances.len());
}
```

## Installation

### From PyPI (Python)

```bash
pip install traj-dist-rs
```

**Minimal Dependencies**: traj-dist-rs only requires **numpy >= 1.21** to function. This makes it extremely lightweight and easy to install compared to alternatives that depend on pandas, shapely, or other heavy libraries.

### Requirements

- **Python**: 3.10, 3.11, 3.12, 3.13, or 3.14; the free-threaded build of 3.14 is supported and has
  its own wheels (`cp314t`)
- **NumPy**: >= 1.21 (the only runtime dependency)
- **Platform**: Linux, macOS, or Windows

### From crates.io

```bash
cargo add traj-dist-rs --features parallel
```

### Cargo features

The default feature is `serialize`, which enables the `bincode` `Encode`/`Decode`
implementations for `DpResult` and is implied by `python-binding`. A lean
Rust-only build can disable it (`default-features = false`), leaving `thiserror`
as the only required dependency. `parallel` (Rayon `pdist`/`cdist`) and
`progress` (`indicatif` progress bars) are opt-in. SOWD's geohash codec is
implemented in-tree, so there is no `geohash` or `strum` dependency.

### Installation Options

**Basic Installation** (minimal dependencies):
```bash
pip install traj-dist-rs
```

**Installation with Test Dependencies** (for development):
```bash
pip install traj-dist-rs[test]
```

**From Source** (requires Rust toolchain):

**Prerequisites:**
- Rust 1.85 or later
- uv

**Build and install:**
```bash
# Clone the repository
git clone https://github.com/Davidham3/traj-dist-rs.git
cd traj-dist-rs

# Compile and install via uv
uv pip install .
```

**Rust-only build:**
```bash
cargo build --release --features parallel
```

## Performance

Compared to the original traj-dist implementation (median runtimes over the 50 trajectory pairs of the 1.3.0 benchmark; full tables in `mk_docs/docs/performance.md`):

### Overall Performance

| Implementation | Average Speedup |
|---------------|-----------------|
| Rust vs Python | **~295x** faster |
| Rust vs Cython | **~24.3x** faster |

### By Distance Type

**Euclidean Distance:**
- Rust vs Python: **~423x** faster
- Rust vs Cython: **~12.0x** faster

**Spherical Distance:**
- Rust vs Python: **~149x** faster
- Rust vs Cython: **~36.7x** faster (SOWD at precision 7 is **227x** vs Cython and **402x** vs Python)

### Batch Computation Performance

**pdist (DTW, 5 trajectories, 10 distances):**

| Trajectory Length | Distance  | Rust Seq vs `traj-dist` | Rust Par vs `traj-dist` |
|-------------------|-----------|-------------------|-------------------|
| 10 points   | Euclidean | 12.53x | 1.02x |
| 100 points  | Euclidean | 12.51x | 15.32x |
| 1000 points | Euclidean | 6.46x  | **51.04x** |
| 10 points   | Spherical | 3.31x  | 0.18x (parallel overhead) |
| 100 points  | Spherical | 7.98x  | 22.97x |
| 1000 points | Spherical | 3.19x  | 34.08x |

**cdist (DTW, 5×5, 25 distances):**

| Trajectory Length | Distance  | Rust Seq vs `traj-dist` | Rust Par vs `traj-dist` |
|-------------------|-----------|-------------------|-------------------|
| 10 points   | Euclidean | 10.75x | 1.60x |
| 100 points  | Euclidean | 12.22x | 21.60x |
| 1000 points | Euclidean | 10.50x | **60.82x** |
| 10 points   | Spherical | 2.56x  | 0.89x (parallel overhead) |
| 100 points  | Spherical | 3.30x  | 11.82x |
| 1000 points | Spherical | 3.17x  | 21.93x |

**Real-world Example: TrajCL Data Preprocessing**
- Dataset: 7,000 trajectories (Porto dataset)
- Task: DTW distance matrix computation
- Performance: **31.8x** faster than traj-dist baseline (2933s → 92s)

*For detailed performance analysis with statistics, see [performance.md](mk_docs/docs/performance.md).*

## Documentation

- **Installation Guide**: [installation.md](mk_docs/docs/installation.md)
- **Python User Guide**: [usage_for_python.ipynb](mk_docs/docs/usage_for_python.ipynb)
- **Rust User Guide**: [usage_for_rust.ipynb](mk_docs/docs/usage_for_rust.ipynb)
- **Algorithm Coverage**: [algorithm_coverage.md](mk_docs/docs/algorithm_coverage.md)
- **Architecture**: [architecture.md](mk_docs/docs/architecture.md)
- **Known Limitations**: [known_limitations.md](mk_docs/docs/known_limitations.md)
- **Performance Report**: [performance.md](mk_docs/docs/performance.md)
- **Examples**: [examples/](examples/) - Python and Rust example code

## Testing

Run comprehensive integration tests:

```bash
bash scripts/pre_build.sh
```

## Contributing

We welcome contributions! Please see our contributing guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Run tests and ensure they pass via `bash scripts/pre_build.sh`
5. Commit your changes (`git commit -m 'Add amazing feature'`)
6. Push to the branch (`git push origin feature/amazing-feature`)
7. Open a Pull Request

### Development Workflow

For daily development, use the pre-build script:
```bash
bash scripts/pre_build.sh
```

This script will:
- Format Rust and Python code
- Run linting (clippy, ruff)
- Run all tests (Rust + Python)
- Generate Python stub files
- Build Python bindings

## Project Structure

```
traj-dist-rs/
├── src/
│   ├── distance/       # distance algorithms, kernels, batch computation
│   ├── traits/         # AsCoord / CoordSequence traits and SoACoords view
│   ├── binding/        # Python bindings (PyO3, python-binding feature)
│   └── lib.rs          # Library entry point
├── benches/            # Criterion-free micro-benchmarks (cargo bench)
├── tests/              # Rust integration tests
├── py_tests/           # Python integration tests
├── python/             # Python package source
├── mk_docs/            # MkDocs documentation site
└── scripts/            # Build and utility scripts
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Original [traj-dist](https://github.com/bguillouet/traj-dist) library for algorithm reference
- [PyO3](https://github.com/PyO3/pyo3) for Python bindings
- The Rust community for excellent tooling and libraries

## Support

- **Issues**: Report bugs and request features via GitHub Issues
- **Discussions**: Join discussions about usage and development
- **Documentation**: Check the [mk_docs/docs/](mk_docs/docs/) directory for detailed guides
