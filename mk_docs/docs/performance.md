# Performance Benchmark Report

Benchmarks are summarized using the **median runtime**.

> **Provenance.** Measured with `traj-dist-rs 1.1.0`. Regenerate with `scripts/benchmark/run_benchmark.sh`; a release that changed hot paths without regenerating this report leaves the numbers below describing the earlier version.

## TL;DR

- `traj-dist-rs` is on average **~251x faster** than `traj-dist (Python)`
- `traj-dist-rs` is on average **~17.5x faster** than `traj-dist (Cython)`
- Parallel batch execution reaches up to **~64.5x speedup** over `traj-dist (Cython)` on large inputs

## Benchmark Scope

This report compares `traj-dist-rs`, `traj-dist (Cython)`, and `traj-dist (Python)`.

Algorithms covered:

- DISCRET_FRECHET
- DTW
- EDR (measured via `edr_compat_traj_dist`, the convention implemented by the Cython baseline; the paper-convention `edr` runs the identical DP with identical runtime)
- EDWP (Euclidean; no Cython implementation, Python baseline from [TrajCL](https://github.com/changyanchuan/TrajCL))
- ERP
- HAUSDORFF
- LCSS
- SSPD
- SOWD (spherical only; `sowd_grid(..., converted=False, precision=7)` on the traj-dist side, i.e. Python geohash rasterizer plus Cython kernel, against the pure-Python kernel for the Python baseline)

Not compared: the spherical branches of discrete FRECHET and EDWP, added in 1.1.0 -
traj-dist has neither, so there is no counterpart to race against.

Excluded: **continuous FRECHET**. Since 1.0.0-rc.6 the upstream traj-dist
kernel is known to be a defective approximation (e.g. it returns
8.94427190999916 instead of the exact 10.0 for `[[0,0],[10,0]]` vs
`[[0,0],[5,10],[10,0]]`), so its runtime does not measure the same
computation; `traj-dist-rs` computes the exact value instead (exact
decision predicate bisected to machine precision, O(n*m*log(1/tol))).
See the CHANGELOG for details.

Distance types:

- euclidean
- spherical

All summary values use the **median runtime** across benchmark samples.
Batch benchmarks compare Rust and Cython implementations.

## Figures

![README overview figure](assets/benchmark_speedup_readme.svg)

![Speedup by algorithm and distance type](assets/benchmark_speedup_by_distance.svg)

![Batch computation speedup](assets/benchmark_batch_speedup.svg)

## Summary Table

| algorithm       | distance_type   | hyperparam                                         | traj-dist-rs   | traj-dist (Cython)   | traj-dist (Python)   | traj-dist-rs vs traj-dist (Cython)   | traj-dist-rs vs traj-dist (Python)   |
|:----------------|:----------------|:---------------------------------------------------|:---------------|:---------------------|:---------------------|:-------------------------------------|:-------------------------------------|
| DISCRET_FRECHET | euclidean       | eps=None; g=None; precision=None                   | 0.0013 ms      | 0.0052 ms            | 0.5235 ms            | 4.00x                                | 402.65x                              |
| DTW             | euclidean       | eps=None; g=None; precision=None                   | 0.0009 ms      | 0.0077 ms            | 0.4372 ms            | 8.50x                                | 485.78x                              |
| DTW             | spherical       | eps=None; g=None; precision=None                   | 0.0027 ms      | 0.0082 ms            | 0.3774 ms            | 3.04x                                | 139.76x                              |
| EDR             | euclidean       | eps=0.01; g=None; precision=None                   | 0.0013 ms      | 0.0054 ms            | 0.3917 ms            | 4.15x                                | 301.35x                              |
| EDR             | spherical       | eps=0.01; g=None; precision=None                   | 0.0034 ms      | 0.0081 ms            | 0.2563 ms            | 2.38x                                | 75.40x                               |
| EDWP            | euclidean       | eps=None; g=None; precision=None                   | 0.0030 ms      | N/A                  | 1.4844 ms            | N/A                                  | 494.82x                              |
| ERP             | euclidean       | eps=None; g=[-122.41443, 37.77646]; precision=None | 0.0018 ms      | 0.0188 ms            | 0.3586 ms            | 10.47x                               | 199.22x                              |
| ERP             | spherical       | eps=None; g=[-122.41443, 37.77646]; precision=None | 0.0045 ms      | 0.0244 ms            | 0.9949 ms            | 5.42x                                | 221.10x                              |
| HAUSDORFF       | euclidean       | eps=None; g=None; precision=None                   | 0.0016 ms      | 0.0154 ms            | 0.4466 ms            | 9.62x                                | 279.12x                              |
| HAUSDORFF       | spherical       | eps=None; g=None; precision=None                   | 0.0271 ms      | 0.0682 ms            | 1.5314 ms            | 2.52x                                | 56.51x                               |
| LCSS            | euclidean       | eps=0.01; g=None; precision=None                   | 0.0012 ms      | 0.0054 ms            | 0.3833 ms            | 4.50x                                | 319.42x                              |
| LCSS            | spherical       | eps=0.01; g=None; precision=None                   | 0.0032 ms      | 0.0080 ms            | 0.2156 ms            | 2.50x                                | 67.39x                               |
| SSPD            | euclidean       | eps=None; g=None; precision=None                   | 0.0018 ms      | 0.0200 ms            | 0.4940 ms            | 11.11x                               | 274.44x                              |
| SSPD            | spherical       | eps=None; g=None; precision=None                   | 0.0315 ms      | 0.0712 ms            | 1.8267 ms            | 2.26x                                | 57.90x                               |
| SOWD            | spherical       | eps=None; g=None; precision=7                      | 0.0111 ms      | 1.9351 ms            | 4.2867 ms            | 174.33x                              | 386.19x                              |

## Key Findings

- Against `traj-dist (Cython)`, the largest single-case speedup is **174.33x** on **SOWD (spherical)**.
- Against `traj-dist (Python)`, the largest single-case speedup is **494.82x** on **EDWP (euclidean)**.
- On **euclidean** benchmarks, `traj-dist-rs` is on average **7.48x** faster than `traj-dist (Cython)` and **344.60x** faster than `traj-dist (Python)`.
- On **spherical** benchmarks, `traj-dist-rs` is on average **27.49x** faster than `traj-dist (Cython)` and **143.46x** faster than `traj-dist (Python)`.
- In batch mode, parallel Rust reaches up to **64.47x** speedup on `pdist` and **41.51x** on `cdist`.

## Batch Computation

### Configuration

- **Algorithm**: dtw
- **Number of trajectories**: 5 (fixed)
- **pdist computation**: 10 distances
- **Trajectory lengths tested**: 10, 100, 1000
- **Distance types**: euclidean, spherical

### Results

| Function   | Distance Type   |   Traj Length |   Distances | traj-dist (Cython) (ms)   | traj-dist-rs Seq (ms)   | traj-dist-rs Par (ms)   | Speedup (Seq)   | Speedup (Par)   |
|:-----------|:----------------|--------------:|------------:|:--------------------------|:------------------------|:------------------------|:----------------|:----------------|
| cdist      | euclidean       |            10 |          25 | 0.2638 ms                 | 0.0381 ms               | 0.5170 ms               | 6.92x           | 0.51x           |
| cdist      | euclidean       |           100 |          25 | 13.1054 ms                | 1.3850 ms               | 0.6068 ms               | 9.46x           | 21.60x          |
| cdist      | euclidean       |          1000 |          25 | 1465.8636 ms              | 133.3170 ms             | 35.3124 ms              | 11.00x          | 41.51x          |
| cdist      | spherical       |            10 |          25 | 0.3156 ms                 | 0.1244 ms               | 0.5994 ms               | 2.54x           | 0.53x           |
| cdist      | spherical       |           100 |          25 | 25.7251 ms                | 11.3180 ms              | 2.6958 ms               | 2.27x           | 9.54x           |
| cdist      | spherical       |          1000 |          25 | 2598.5466 ms              | 979.3531 ms             | 256.0176 ms             | 2.65x           | 10.15x          |
| pdist      | euclidean       |            10 |          10 | 0.0965 ms                 | 0.0101 ms               | 0.5119 ms               | 9.55x           | 0.19x           |
| pdist      | euclidean       |           100 |          10 | 6.6031 ms                 | 0.5653 ms               | 0.5402 ms               | 11.68x          | 12.22x          |
| pdist      | euclidean       |          1000 |          10 | 596.9252 ms               | 51.6549 ms              | 9.2590 ms               | 11.56x          | 64.47x          |
| pdist      | spherical       |            10 |          10 | 0.1202 ms                 | 0.0459 ms               | 0.6434 ms               | 2.62x           | 0.19x           |
| pdist      | spherical       |           100 |          10 | 12.6452 ms                | 4.7353 ms               | 1.3935 ms               | 2.67x           | 9.07x           |
| pdist      | spherical       |          1000 |          10 | 1074.4691 ms              | 417.5303 ms             | 62.3494 ms              | 2.57x           | 17.23x          |

### Notes

- `traj-dist-rs` sequential already outperforms `traj-dist (Cython)` across the tested batch cases.
- Parallel Rust provides the largest gains on longer trajectories.
- For small inputs, parallel overhead can outweigh the benefits of parallel execution.
