# Performance Benchmark Report

Benchmarks are summarized using the **median runtime**.

> **Provenance.** Measured with `traj-dist-rs 1.0.0`. Regenerate with `scripts/benchmark/run_benchmark.sh`; a release that changed hot paths without regenerating this report leaves the numbers below describing the earlier version.

## TL;DR

- `traj-dist-rs` is on average **~239x faster** than `traj-dist (Python)`
- `traj-dist-rs` is on average **~6.0x faster** than `traj-dist (Cython)`
- Parallel batch execution reaches up to **~44.7x speedup** over `traj-dist (Cython)` on large inputs

## Benchmark Scope

This report compares `traj-dist-rs`, `traj-dist (Cython)`, and `traj-dist (Python)`.

Algorithms covered:

- DISCRET_FRECHET
- DTW
- EDR (measured via `edr_compat_traj_dist`, the convention implemented by the Cython baseline; the paper-convention `edr` runs the identical DP with identical runtime)
- EDWP (Euclidean only, no Cython implementation; Python baseline from [TrajCL](https://github.com/changyanchuan/TrajCL))
- ERP
- HAUSDORFF
- LCSS
- SSPD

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

| algorithm       | distance_type   | hyperparam                         | traj-dist-rs   | traj-dist (Cython)   | traj-dist (Python)   | traj-dist-rs vs traj-dist (Cython)   | traj-dist-rs vs traj-dist (Python)   |
|:----------------|:----------------|:-----------------------------------|:---------------|:---------------------|:---------------------|:-------------------------------------|:-------------------------------------|
| DISCRET_FRECHET | euclidean       | eps=None; g=None                   | 0.0012 ms      | 0.0072 ms            | 0.5961 ms            | 6.00x                                | 496.75x                              |
| DTW             | euclidean       | eps=None; g=None                   | 0.0010 ms      | 0.0072 ms            | 0.4956 ms            | 7.20x                                | 495.60x                              |
| DTW             | spherical       | eps=None; g=None                   | 0.0033 ms      | 0.0103 ms            | 0.4421 ms            | 3.12x                                | 133.98x                              |
| EDR             | euclidean       | eps=0.01; g=None                   | 0.0014 ms      | 0.0073 ms            | 0.4134 ms            | 5.21x                                | 295.25x                              |
| EDR             | spherical       | eps=0.01; g=None                   | 0.0036 ms      | 0.0106 ms            | 0.2536 ms            | 2.93x                                | 70.44x                               |
| EDWP            | euclidean       | eps=None; g=None                   | 0.0036 ms      | N/A                  | 1.4761 ms            | N/A                                  | 410.03x                              |
| ERP             | euclidean       | eps=None; g=[-122.41443, 37.77646] | 0.0021 ms      | 0.0225 ms            | 0.3548 ms            | 10.74x                               | 168.98x                              |
| ERP             | spherical       | eps=None; g=[-122.41443, 37.77646] | 0.0046 ms      | 0.0307 ms            | 1.0102 ms            | 6.74x                                | 222.02x                              |
| HAUSDORFF       | euclidean       | eps=None; g=None                   | 0.0019 ms      | 0.0225 ms            | 0.4922 ms            | 11.87x                               | 259.03x                              |
| HAUSDORFF       | spherical       | eps=None; g=None                   | 0.0288 ms      | 0.0892 ms            | 1.5102 ms            | 3.10x                                | 52.44x                               |
| LCSS            | euclidean       | eps=0.01; g=None                   | 0.0011 ms      | 0.0066 ms            | 0.3929 ms            | 6.00x                                | 357.18x                              |
| LCSS            | spherical       | eps=0.01; g=None                   | 0.0032 ms      | 0.0102 ms            | 0.2146 ms            | 3.17x                                | 67.08x                               |
| SSPD            | euclidean       | eps=None; g=None                   | 0.0021 ms      | 0.0189 ms            | 0.5020 ms            | 9.00x                                | 239.07x                              |
| SSPD            | spherical       | eps=None; g=None                   | 0.0300 ms      | 0.0831 ms            | 2.1409 ms            | 2.77x                                | 71.36x                               |

## Key Findings

- Against `traj-dist (Cython)`, the largest single-case speedup is **11.87x** on **HAUSDORFF (euclidean)**.
- Against `traj-dist (Python)`, the largest single-case speedup is **496.75x** on **DISCRET_FRECHET (euclidean)**.
- On **euclidean** benchmarks, `traj-dist-rs` is on average **8.00x** faster than `traj-dist (Cython)` and **340.24x** faster than `traj-dist (Python)`.
- On **spherical** benchmarks, `traj-dist-rs` is on average **3.64x** faster than `traj-dist (Cython)` and **102.89x** faster than `traj-dist (Python)`.
- In batch mode, parallel Rust reaches up to **44.74x** speedup on `pdist` and **32.92x** on `cdist`.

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
| cdist      | euclidean       |            10 |          25 | 0.2254 ms                 | 0.0372 ms               | 0.5435 ms               | 6.06x           | 0.41x           |
| cdist      | euclidean       |           100 |          25 | 17.8077 ms                | 2.0592 ms               | 1.1128 ms               | 8.65x           | 16.00x          |
| cdist      | euclidean       |          1000 |          25 | 1622.8869 ms              | 258.7583 ms             | 49.3000 ms              | 6.27x           | 32.92x          |
| cdist      | spherical       |            10 |          25 | 0.3001 ms                 | 0.1382 ms               | 0.7567 ms               | 2.17x           | 0.40x           |
| cdist      | spherical       |           100 |          25 | 26.2639 ms                | 11.8110 ms              | 2.6494 ms               | 2.22x           | 9.91x           |
| cdist      | spherical       |          1000 |          25 | 3115.2167 ms              | 982.3061 ms             | 289.9921 ms             | 3.17x           | 10.74x          |
| pdist      | euclidean       |            10 |          10 | 0.0885 ms                 | 0.0133 ms               | 0.8972 ms               | 6.65x           | 0.10x           |
| pdist      | euclidean       |           100 |          10 | 6.6710 ms                 | 0.7073 ms               | 1.1367 ms               | 9.43x           | 5.87x           |
| pdist      | euclidean       |          1000 |          10 | 642.9983 ms               | 100.2977 ms             | 14.3731 ms              | 6.41x           | 44.74x          |
| pdist      | spherical       |            10 |          10 | 0.1858 ms                 | 0.0646 ms               | 0.7384 ms               | 2.88x           | 0.25x           |
| pdist      | spherical       |           100 |          10 | 12.2648 ms                | 6.1861 ms               | 1.9360 ms               | 1.98x           | 6.34x           |
| pdist      | spherical       |          1000 |          10 | 1152.4054 ms              | 428.3565 ms             | 76.2174 ms              | 2.69x           | 15.12x          |

### Notes

- `traj-dist-rs` sequential already outperforms `traj-dist (Cython)` across the tested batch cases.
- Parallel Rust provides the largest gains on longer trajectories.
- For small inputs, parallel overhead can outweigh the benefits of parallel execution.
