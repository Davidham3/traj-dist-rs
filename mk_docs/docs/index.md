# traj-dist-rs

**High-performance trajectory distance & similarity measures in Rust and Python.**

A high-performance Rust implementation of trajectory distance algorithms with Python bindings, offering significant speed improvements over the original [traj-dist](https://github.com/bguillouet/traj-dist) library.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/downloads/)
[![Rust Version](https://img.shields.io/badge/rust-1.85%2B-orange)](https://www.rust-lang.org/)

## About

**traj-dist-rs** is a high-performance trajectory distance calculation library written in Rust, providing both native Rust APIs and Python bindings via PyO3. It is based on the original [traj-dist](https://github.com/bguillouet/traj-dist) library with additional algorithms (e.g., EDwP), focusing on performance optimization and modern language features.

### Why traj-dist-rs?

- **Performance**: **~232x faster** than Python implementation and **~6.4x faster** than Cython implementation on average
- **Batch Computation**: Native `pdist` and `cdist` functions with parallel support up to **60.7x** faster than `traj-dist`
- **Zero Dependencies**: Only requires **numpy >= 1.21** - no heavy dependencies like polars, pyarrow, pandas, or shapely
- **Safety**: Rust's memory safety guarantees eliminate common runtime errors
- **Cross-platform**: Supports Linux, macOS, and Windows with native binaries
- **Dual API**: Use it from Python or Rust with minimal overhead
- **Accuracy**: All algorithms verified against the original implementation with < 1e-8 error margin (baseline: the patched traj-dist fork; note spherical SSPD intentionally returns the mean, so its values are half of the unpatched upstream — see CHANGELOG 1.0.0-rc.6)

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

### Distance Types

- **Euclidean** - 2D Euclidean distance (all algorithms)
- **Spherical** - Haversine distance for geographic coordinates (all algorithms except Frechet, Discret Frechet, and EDwP)

Geographic input follows the traj-dist convention: `[longitude, latitude]` pairs in degrees (`x` = longitude, `y` = latitude).

### Degenerate and Non-Finite Inputs

All algorithms share one uniform policy (since 1.0.0-rc.6; previously each algorithm had its own mix of sentinels):

| Input | Result |
|-------|--------|
| Any coordinate is NaN | `NaN` (dominates everything else) |
| Any coordinate is ±Inf (no NaN) | `Infinity` |
| One trajectory empty | `f64::MAX` (the "no similarity" sentinel); LCSS / EDR / EDR-compat instead return `1.0` when no point pair lies within `eps` — the maximum of their normalised `[0, 1]` scale, matching the Cython baseline |
| One-point trajectory vs non-empty | the exact DP value, no sentinel (DTW, Hausdorff, Discret Frechet, ERP and both compat variants; LCSS / EDR return `1.0` only when the point matches nothing, and an exact value once `eps` is large enough to match) |
| SSPD / EDwP with a trajectory of < 2 points | `f64::MAX` (segment-based measure, no segments exist) |

Additional notes:

- `frechet(point, curve)` returns the distance from the point to the farthest vertex of the curve (the exact continuous Fréchet distance for a degenerate curve); the `is_frechet_distance_at_most` predicate accepts one-point curves and raises `ValueError` on empty ones.
- The `*_with_matrix` entry points consume a caller-supplied distance matrix verbatim: coordinate-level screening does not apply there (trust boundary — the matrix values are the inputs).
- Degenerate hyperparameters are rejected up front with `ValueError`: negative/NaN/infinite `eps` (LCSS, EDR), non-finite or malformed ERP gap points `g`, and gap arrays whose length mismatches the matrix shape.
- Values around ±1e155+ coordinates (where naive `dx*dx + dy*dy` overflows) are computed with scaling fallbacks, so results stay finite whenever the true distance fits in `f64`.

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

If you used the original `traj-dist` library for trajectory similarity measurement, this library is compatible and offers significant performance improvements:

- **Algorithm compatibility**: Core algorithms (SSPD, DTW, Hausdorff, LCSS, EDR, ERP, Frechet, Discret Frechet) supported, plus EDwP (not in original traj-dist)
- **Known intentional divergence**: spherical SSPD returns the mean of the two directional distances (per the SSPD definition); the unpatched traj-dist returns twice that value (upstream bug, see CHANGELOG 1.0.0-rc.6)
- **Known intentional divergence**: `edr()` follows the paper definition (Chen et al., SIGMOD 2005, Definition 2): the DP base case is `pi[i][0] = i`, `pi[0][j] = j` and points match when the distance is `<= eps`, so dropping leading points is no longer free and values can be larger than traj-dist returns (e.g. `[[0,0],[10,0],[11,0],[12,0]]` vs `[[10,0],[11,0],[12,0]]` with `eps=0.5`: 0.25 here vs 0.0 there). Use `edr_compat_traj_dist()` / `Metric.edr_compat_traj_dist()` to reproduce the original traj-dist behavior (zero-initialized boundary, strict `<`) bit-for-bit
- **Behavior change (no compat entry, on purpose)**: `frechet()` now computes the continuous Fréchet distance exactly, via an exact Eiter–Mannila decision predicate (directional free-space propagation) bisected to machine precision. The previous implementation, inherited from traj-dist, was a defective approximation: e.g. `[[0,0],[10,0]]` vs `[[0,0],[5,10],[10,0]]` returned 8.94427190999916, below the provable lower bound 10.0, and results could violate `d_cont <= d_discrete`. Values will change systematically, usually upward. Unlike `edr`, no `frechet_compat_traj_dist()` is offered: the old numbers were errors, not an alternative convention.
- **Performance**: ~6.4x faster than Cython implementation on average (~8.5x for Euclidean distances; ~232x vs. the pure-Python traj-dist implementation). See `mk_docs/docs/performance.md` for the full 1.0.0-rc.6 benchmark.
