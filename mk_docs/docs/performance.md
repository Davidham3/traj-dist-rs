# Performance Benchmark Report

Benchmarks are summarized using the **median runtime**.

> **Provenance.** Measured with `traj-dist-rs 1.0.0-rc.6`. Regenerate with
> `scripts/benchmark/run_benchmark.sh`; a release that changed hot paths without
> regenerating this report leaves the numbers below describing the earlier version.
>
> 1.0.0-rc.7 is such a release. It shares `sspd`'s point-distance tables between the
> two directional means (1.25x-1.52x on a single pair, from 400x400 to 2000x2000
> points) and clamps the Haversine near the antipode, but both changes sit below this
> harness's resolution - roughly a factor of two at the 6-19 point trajectories timed
> here. See the CHANGELOG entry for 1.0.0-rc.7 for the measurements behind that claim.

## TL;DR

- `traj-dist-rs` is on average **~232x faster** than `traj-dist (Python)`
- `traj-dist-rs` is on average **~6.4x faster** than `traj-dist (Cython)`
- Parallel batch execution reaches up to **~60.7x speedup** over `traj-dist (Cython)` on large inputs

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
| DISCRET_FRECHET | euclidean       | eps=None; g=None                   | 0.0011 ms      | 0.0087 ms            | 0.4626 ms            | 7.91x                                | 420.50x                              |
| DTW             | euclidean       | eps=None; g=None                   | 0.0009 ms      | 0.0076 ms            | 0.4993 ms            | 8.44x                                | 554.72x                              |
| DTW             | spherical       | eps=None; g=None                   | 0.0026 ms      | 0.0107 ms            | 0.4125 ms            | 4.12x                                | 158.67x                              |
| EDR             | euclidean       | eps=0.01; g=None                   | 0.0010 ms      | 0.0068 ms            | 0.2960 ms            | 6.80x                                | 296.00x                              |
| EDR             | spherical       | eps=0.01; g=None                   | 0.0030 ms      | 0.0174 ms            | 0.2187 ms            | 5.80x                                | 72.92x                               |
| EDWP            | euclidean       | eps=None; g=None                   | 0.0032 ms      | N/A                  | 1.2260 ms            | N/A                                  | 383.11x                              |
| ERP             | euclidean       | eps=None; g=[-122.41443, 37.77646] | 0.0024 ms      | 0.0224 ms            | 0.2735 ms            | 9.35x                                | 113.96x                              |
| ERP             | spherical       | eps=None; g=[-122.41443, 37.77646] | 0.0051 ms      | 0.0261 ms            | 0.8576 ms            | 5.12x                                | 168.16x                              |
| HAUSDORFF       | euclidean       | eps=None; g=None                   | 0.0013 ms      | 0.0162 ms            | 0.4531 ms            | 12.46x                               | 348.54x                              |
| HAUSDORFF       | spherical       | eps=None; g=None                   | 0.0248 ms      | 0.0817 ms            | 1.3722 ms            | 3.30x                                | 55.44x                               |
| LCSS            | euclidean       | eps=0.01; g=None                   | 0.0009 ms      | 0.0060 ms            | 0.3034 ms            | 6.67x                                | 337.17x                              |
| LCSS            | spherical       | eps=0.01; g=None                   | 0.0027 ms      | 0.0099 ms            | 0.1702 ms            | 3.69x                                | 63.06x                               |
| SSPD            | euclidean       | eps=None; g=None                   | 0.0025 ms      | 0.0190 ms            | 0.5225 ms            | 7.58x                                | 209.00x                              |
| SSPD            | spherical       | eps=None; g=None                   | 0.0357 ms      | 0.0764 ms            | 2.2901 ms            | 2.14x                                | 64.15x                               |

## Key Findings

- Against `traj-dist (Cython)`, the largest single-case speedup is **12.46x** on **HAUSDORFF (euclidean)**.
- Against `traj-dist (Python)`, the largest single-case speedup is **554.72x** on **DTW (euclidean)**.
- On **euclidean** benchmarks, `traj-dist-rs` is on average **8.46x** faster than `traj-dist (Cython)` and **332.87x** faster than `traj-dist (Python)`.
- On **spherical** benchmarks, `traj-dist-rs` is on average **4.03x** faster than `traj-dist (Cython)` and **97.07x** faster than `traj-dist (Python)`.
- In batch mode, parallel Rust reaches up to **60.66x** speedup on `pdist` and **47.21x** on `cdist`.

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
| cdist      | euclidean       |            10 |          25 | 0.2234 ms                 | 0.0222 ms               | 0.3444 ms               | 10.06x          | 0.65x           |
| cdist      | euclidean       |           100 |          25 | 18.0572 ms                | 1.3627 ms               | 0.6576 ms               | 13.25x          | 27.46x          |
| cdist      | euclidean       |          1000 |          25 | 1470.3660 ms              | 131.9624 ms             | 31.1454 ms              | 11.14x          | 47.21x          |
| cdist      | spherical       |            10 |          25 | 0.3427 ms                 | 0.1155 ms               | 0.6189 ms               | 2.97x           | 0.55x           |
| cdist      | spherical       |           100 |          25 | 25.2580 ms                | 10.8127 ms              | 2.4579 ms               | 2.34x           | 10.28x          |
| cdist      | spherical       |          1000 |          25 | 2676.5739 ms              | 911.4874 ms             | 247.5890 ms             | 2.94x           | 10.81x          |
| pdist      | euclidean       |            10 |          10 | 0.0832 ms                 | 0.0084 ms               | 0.6745 ms               | 9.90x           | 0.12x           |
| pdist      | euclidean       |           100 |          10 | 8.0295 ms                 | 0.5440 ms               | 0.4719 ms               | 14.76x          | 17.02x          |
| pdist      | euclidean       |          1000 |          10 | 626.9434 ms               | 62.1448 ms              | 10.3346 ms              | 10.09x          | 60.66x          |
| pdist      | spherical       |            10 |          10 | 0.1509 ms                 | 0.0338 ms               | 0.5559 ms               | 4.46x           | 0.27x           |
| pdist      | spherical       |           100 |          10 | 9.7255 ms                 | 3.1323 ms               | 1.5613 ms               | 3.10x           | 6.23x           |
| pdist      | spherical       |          1000 |          10 | 1072.3836 ms              | 437.9261 ms             | 65.2901 ms              | 2.45x           | 16.42x          |

### Notes

- `traj-dist-rs` sequential already outperforms `traj-dist (Cython)` across the tested batch cases.
- Parallel Rust provides the largest gains on longer trajectories.
- For small inputs, parallel overhead can outweigh the benefits of parallel execution.
