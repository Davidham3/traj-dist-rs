# traj-dist-rs

**High-performance trajectory distance & similarity measures in Rust and Python.**

A high-performance Rust implementation of trajectory distance algorithms with Python bindings, offering significant speed improvements over the original [traj-dist](https://github.com/bguillouet/traj-dist) library.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![Rust Version](https://img.shields.io/badge/rust-1.85%2B-orange)](https://www.rust-lang.org/)

## About

**traj-dist-rs** is a high-performance trajectory distance calculation library written in Rust, providing both native Rust APIs and Python bindings via PyO3. It is based on the original [traj-dist](https://github.com/bguillouet/traj-dist) library with additional algorithms (e.g., EDwP), focusing on performance optimization and modern language features.

### Why traj-dist-rs?

- **Performance**: **~295x faster** than Python implementation and **~24.3x faster** than Cython implementation on average
- **Batch Computation**: Native `pdist` and `cdist` functions with parallel support up to **60.8x** faster than `traj-dist`
- **Zero Dependencies**: Only requires **numpy >= 1.21** - no heavy dependencies like polars, pyarrow, pandas, or shapely
- **Safety**: Rust's memory safety guarantees eliminate common runtime errors
- **Cross-platform**: Supports Linux, macOS, and Windows with native binaries
- **Dual API**: Use it from Python or Rust with minimal overhead
- **Accuracy**: Euclidean and spherical values match the traj-dist baseline within the correctness-suite tolerance (1.5e-8), except where the baseline itself contradicts the algorithm definition: spherical SSPD intentionally returns the mean (half of the unpatched upstream), `edr()` intentionally follows the paper while `edr_compat_traj_dist()` reproduces traj-dist bit-for-bit, and `frechet()` intentionally returns the exact continuous distance where the traj-dist kernel is an approximation. See [Known Limitations](known_limitations.md)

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

SOWD is Spherical-only and reports distances in cell-index units. Per-algorithm details - distance types, required hyperparameters, return shapes, and the traj-dist equivalent of every function - are in [Algorithm Coverage](algorithm_coverage.md).

### Distance Types

- **Euclidean** - 2D Euclidean distance (all algorithms)
- **Spherical** - Haversine distance for geographic coordinates (all algorithms except continuous Frechet, which is Euclidean-only and rejects `spherical` with `ValueError`; Discrete Fréchet and EDwP gained the spherical branch in 1.1.0)

Geographic input follows the traj-dist convention: `[longitude, latitude]` pairs in degrees (`x` = longitude, `y` = latitude).

### Degenerate and Non-Finite Inputs

All algorithms share one uniform policy (since 1.0.0-rc.6; previously each algorithm had its own mix of sentinels). [Known Limitations](known_limitations.md#the-degenerate-input-contract) is the reference page for this table; it adds the migration warning and a self-check script.

| Input | Result |
|-------|--------|
| Any coordinate is NaN | `NaN` (dominates everything else, including infinite coordinates) |
| Any coordinate is ±Inf (no NaN) | `Infinity` |
| One trajectory empty | exactly `f64::MAX` = `1.7976931348623157e308` (the "no similarity" sentinel); LCSS / EDR / EDR-compat return exactly `1.0`, the maximum of their normalised `[0, 1]` scale |
| Both trajectories empty | same rule as above, not distance 0 |
| One-point trajectory vs non-empty | the exact value, no sentinel (DTW, Hausdorff, Discret Frechet, ERP and both compat variants; LCSS / EDR return `1.0` only when the point matches nothing, and an exact value once `eps` is large enough to match) |
| SSPD / EDwP with a trajectory of < 2 points | exactly `f64::MAX` (segment-based measure, no segments exist) |
| Identical trajectories | exactly `0` for every algorithm, at coordinate scales from `1e-8` to `1e300`. `sspd` and `hausdorff` join the other eight via an endpoint guard added in 1.0.0-rc.7: see [Exact zero for identical inputs](known_limitations.md#exact-zero-for-identical-inputs) |

Additional notes:

- `frechet(point, curve)` returns the distance from the point to the farthest vertex of the curve (the exact continuous Fréchet distance for a degenerate curve); the `is_frechet_distance_at_most` predicate accepts one-point curves and raises `ValueError` on empty ones.
- The `*_with_matrix` entry points consume a caller-supplied distance matrix verbatim: coordinate-level screening does not apply there (trust boundary - the matrix values are the inputs).
- Degenerate hyperparameters are rejected up front with `ValueError`: negative/NaN/infinite `eps` (LCSS, EDR), non-finite or malformed ERP gap points `g`, and gap arrays whose length mismatches the matrix shape. Oversized full-matrix requests raise `ValueError` against a 4 GiB budget instead of aborting the process.
- Values around ±1e155+ coordinates (where naive `dx*dx + dy*dy` overflows) are computed with scaling fallbacks, so results stay finite whenever the true distance fits in `f64`.
- traj-dist signals the same situations with `inf`, with `9e100`, or by raising. `math.isinf(d)` and `d == 9e100` therefore stop detecting anything after a migration; the sentinel to test against here is `1.7976931348623157e308`.

### Batch Computation

- **`pdist`** - Pairwise distance matrix for trajectory collections (compressed format)
- **`cdist`** - Cross-distance matrix between two trajectory collections
- **Parallel processing** - Automatic parallelization using Rayon for large datasets
- **Progress display** - Built-in progress bar via `show_progress=True` (powered by `indicatif`, rendered to stderr)
- **Metric API** - Type-safe configuration with factory methods

### Additional Features

- Matrix return for DP-based algorithms (DTW, LCSS, EDR, ERP, Discret Frechet, EDwP)
- Precomputed distance matrix support for efficient batch computations
- Zero-copy NumPy array support for optimal performance
- Pickle serialization for `DpResult` objects (compatible with joblib)
- Comprehensive error handling for invalid inputs
- Full Python type hints for better IDE support

### Keywords / Search Terms

Common search terms related to this library:

- **Core concepts**: trajectory similarity, trajectory distance, similarity measures, trajectory analysis
- **Algorithms**: DTW, LCSS, EDR, ERP, Fréchet distance, Hausdorff distance, SSPD
- **Applications**: trajectory clustering, trajectory similarity search, nearest neighbor retrieval, mobility data analysis, GPS trace analysis
- **Domains**: time series similarity, spatiotemporal data, movement pattern mining, anomaly detection

### Migration from traj-dist

If you used the original `traj-dist` library, most of its surface carries over at a fraction of the runtime. It is not a drop-in replacement: algorithm coverage, hyperparameter defaults, return types and degenerate-input signals all differ. The complete lists are in [Algorithm Coverage](algorithm_coverage.md) and [Known Limitations](known_limitations.md); the headline items:

- **SOWD: ported, different surface**: `traj_dist_rs.sowd(t1, t2, precision=7)` covers traj-dist's `sowd_grid(t1, t2, type_d="spherical", converted=False, precision=p)` and `Metric.sowd(precision=...)` powers `pdist` / `cdist` (one shared lattice per batch - upstream's intended batch flow, which upstream's `pdist(metric="sowd_grid")` never actually delivered). There is no `converted` parameter, degenerate inputs follow this library's `NaN` / `Infinity` / `f64::MAX` contract instead of raising `IndexError`, and cell paths with consecutive duplicates no longer return `inf`. Values match upstream bit-for-bit on the golden corpus. Details: [Algorithm Coverage](algorithm_coverage.md#sowd-what-it-measures-and-where-it-diverges)
- **Not everywhere**: continuous Fréchet is Euclidean-only (traj-dist restricts it to `euclidean` too). Discrete Fréchet and EDwP accept both distance types here since 1.1.0, where traj-dist is Euclidean-only for the former and has no EDwP at all
- **API differences**: single-pair functions take a required `dist_type` (the `Metric` factories take `type_d`); `eps` and `g` are required where traj-dist defaults them to `200` and `(0, 0)`; DP-based algorithms return a `DpResult` (`.distance`) rather than a float; `pdist` / `cdist` take a `Metric` object rather than a metric name
- **Degenerate inputs signal differently**: traj-dist returns `inf`, the magic number `9e100`, or raises `ZeroDivisionError` / `IndexError`. traj-dist-rs returns `NaN`, `Infinity`, or exactly `f64::MAX` (`1.7976931348623157e308`). A `math.isinf(d)` or `d == 9e100` check silently stops detecting anything
- **Known intentional divergence**: spherical SSPD returns the mean of the two directional distances (per the SSPD definition); the unpatched traj-dist returns twice that value (upstream bug, see CHANGELOG 1.0.0-rc.6)
- **Known intentional divergence**: `edr()` follows the paper definition (Chen et al., SIGMOD 2005, Definition 2): the DP base case is `pi[i][0] = i`, `pi[0][j] = j` and points match when the distance is `<= eps`, so dropping leading points is no longer free and values can be larger than traj-dist returns (e.g. `[[0,0],[10,0],[11,0],[12,0]]` vs `[[10,0],[11,0],[12,0]]` with `eps=0.5`: 0.25 here vs 0.0 there). Use `edr_compat_traj_dist()` / `Metric.edr_compat_traj_dist()` to reproduce the original traj-dist behavior (zero-initialized boundary, strict `<`) bit-for-bit
- **Behavior change (no compat entry, on purpose)**: `frechet()` now computes the continuous Fréchet distance exactly, via an exact Eiter–Mannila decision predicate (directional free-space propagation) bisected to machine precision. The previous implementation, inherited from traj-dist, was a defective approximation: e.g. `[[0,0],[10,0]]` vs `[[0,0],[5,10],[10,0]]` returned 8.94427190999916, below the provable lower bound 10.0, and results could violate `d_cont <= d_discrete`. Values will change systematically, usually upward. Unlike `edr`, no `frechet_compat_traj_dist()` is offered: the old numbers were errors, not an alternative convention.
- **Performance**: ~24.3x faster than Cython implementation on average (~12x for Euclidean distances; ~36.7x for spherical; ~295x vs. the pure-Python traj-dist implementation). See [Performance](performance.md) for the full 1.3.0 benchmark and [Scratch Benchmark](scratch_benchmark.md) for the row-loop `Scratch` measurements.
