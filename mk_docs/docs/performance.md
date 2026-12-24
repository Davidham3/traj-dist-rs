# Performance Benchmark Report

Benchmarks are summarized using the **median runtime**.

> **Provenance.** Measured with `traj-dist-rs 1.3.0`. Regenerate with `scripts/benchmark/run_benchmark.sh`; a release that changed hot paths without regenerating this report leaves the numbers below describing the earlier version. All three implementations are measured in the same run on the same machine, so compare speedup ratios within one report rather than absolute milliseconds across machines or power profiles.

## TL;DR

- `traj-dist-rs` is on average **~295x faster** than `traj-dist (Python)`
- `traj-dist-rs` is on average **~24.3x faster** than `traj-dist (Cython)`
- Parallel batch execution reaches up to **~60.8x speedup** over `traj-dist (Cython)` on large inputs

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
| DISCRET_FRECHET | euclidean       | eps=None; g=None; precision=None                   | 0.0009 ms      | 0.0045 ms            | 0.5423 ms            | 4.81x                                | 576.87x                              |
| DTW             | euclidean       | eps=None; g=None; precision=None                   | 0.0007 ms      | 0.0123 ms            | 0.4491 ms            | 17.71x                               | 648.09x                              |
| DTW             | spherical       | eps=None; g=None; precision=None                   | 0.0022 ms      | 0.0138 ms            | 0.3651 ms            | 6.29x                                | 166.28x                              |
| EDR             | euclidean       | eps=0.01; g=None; precision=None                   | 0.0009 ms      | 0.0048 ms            | 0.2915 ms            | 5.20x                                | 314.81x                              |
| EDR             | spherical       | eps=0.01; g=None; precision=None                   | 0.0024 ms      | 0.0077 ms            | 0.1903 ms            | 3.17x                                | 78.30x                               |
| EDWP            | euclidean       | eps=None; g=None; precision=None                   | 0.0026 ms      | N/A                  | 1.0639 ms            | N/A                                  | 412.29x                              |
| ERP             | euclidean       | eps=None; g=[-122.41443, 37.77646]; precision=None | 0.0014 ms      | 0.0119 ms            | 0.2801 ms            | 8.57x                                | 201.02x                              |
| ERP             | spherical       | eps=None; g=[-122.41443, 37.77646]; precision=None | 0.0033 ms      | 0.0260 ms            | 0.6981 ms            | 7.82x                                | 210.04x                              |
| HAUSDORFF       | euclidean       | eps=None; g=None; precision=None                   | 0.0011 ms      | 0.0138 ms            | 0.5102 ms            | 12.78x                               | 473.47x                              |
| HAUSDORFF       | spherical       | eps=None; g=None; precision=None                   | 0.0246 ms      | 0.0637 ms            | 1.2571 ms            | 2.59x                                | 51.14x                               |
| LCSS            | euclidean       | eps=0.01; g=None; precision=None                   | 0.0007 ms      | 0.0081 ms            | 0.2874 ms            | 12.13x                               | 430.58x                              |
| LCSS            | spherical       | eps=0.01; g=None; precision=None                   | 0.0023 ms      | 0.0148 ms            | 0.1371 ms            | 6.53x                                | 60.31x                               |
| SSPD            | euclidean       | eps=None; g=None; precision=None                   | 0.0012 ms      | 0.0263 ms            | 0.3774 ms            | 22.53x                               | 323.36x                              |
| SSPD            | spherical       | eps=None; g=None; precision=None                   | 0.0243 ms      | 0.0739 ms            | 1.7545 ms            | 3.05x                                | 72.34x                               |
| SOWD            | spherical       | eps=None; g=None; precision=7                      | 0.0081 ms      | 1.8484 ms            | 3.2717 ms            | 227.33x                              | 402.37x                              |

## Key Findings

- Against `traj-dist (Cython)`, the largest single-case speedup is **227.33x** on **SOWD (spherical)**.
- Against `traj-dist (Python)`, the largest single-case speedup is **648.09x** on **DTW (euclidean)**.
- On **euclidean** benchmarks, `traj-dist-rs` is on average **11.96x** faster than `traj-dist (Cython)` and **422.56x** faster than `traj-dist (Python)`.
- On **spherical** benchmarks, `traj-dist-rs` is on average **36.68x** faster than `traj-dist (Cython)` and **148.68x** faster than `traj-dist (Python)`.
- In batch mode, parallel Rust reaches up to **51.04x** speedup on `pdist` and **60.82x** on `cdist`.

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
| cdist      | euclidean       |            10 |          25 | 0.1610 ms                 | 0.0150 ms               | 0.1007 ms               | 10.75x          | 1.60x           |
| cdist      | euclidean       |           100 |          25 | 19.4873 ms                | 1.5950 ms               | 0.9021 ms               | 12.22x          | 21.60x          |
| cdist      | euclidean       |          1000 |          25 | 1664.1182 ms              | 158.4762 ms             | 27.3602 ms              | 10.50x          | 60.82x          |
| cdist      | spherical       |            10 |          25 | 0.2513 ms                 | 0.0980 ms               | 0.2835 ms               | 2.56x           | 0.89x           |
| cdist      | spherical       |           100 |          25 | 23.2145 ms                | 7.0381 ms               | 1.9632 ms               | 3.30x           | 11.82x          |
| cdist      | spherical       |          1000 |          25 | 3221.8722 ms              | 1015.7260 ms            | 146.9056 ms             | 3.17x           | 21.93x          |
| pdist      | euclidean       |            10 |          10 | 0.2193 ms                 | 0.0175 ms               | 0.2152 ms               | 12.53x          | 1.02x           |
| pdist      | euclidean       |           100 |          10 | 11.6766 ms                | 0.9334 ms               | 0.7621 ms               | 12.51x          | 15.32x          |
| pdist      | euclidean       |          1000 |          10 | 536.8396 ms               | 83.1401 ms              | 10.5181 ms              | 6.46x           | 51.04x          |
| pdist      | spherical       |            10 |          10 | 0.1032 ms                 | 0.0312 ms               | 0.5768 ms               | 3.31x           | 0.18x           |
| pdist      | spherical       |           100 |          10 | 21.9175 ms                | 2.7476 ms               | 0.9542 ms               | 7.98x           | 22.97x          |
| pdist      | spherical       |          1000 |          10 | 1291.2588 ms              | 405.0885 ms             | 37.8861 ms              | 3.19x           | 34.08x          |

### Notes

- `traj-dist-rs` sequential already outperforms `traj-dist (Cython)` across the tested batch cases.
- Parallel Rust provides the largest gains on longer trajectories.
- For small inputs, parallel overhead can outweigh the benefits of parallel execution.
