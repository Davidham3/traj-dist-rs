# Performance Benchmark Report (traj-dist-rs 2.0.0)

Benchmarks are summarized using the **median runtime**.

> **Provenance.** Measured with the loaded `traj-dist-rs` Python package (version `2.0.0`; extension SHA-256 `d2e48c744119539d3862447e69e08ae3ecb69a35ca4d63839ee5adc081d82703`) and upstream `traj-dist` baselines (Cython: `1.1`; Python: `1.1`) in one same-host run on 2026-12-28T02:54:49Z.
>
> Run configuration: single-pair K=50 trajectory pairs, warmup 5, measured 10 runs; batch DTW warmup 1, measured 1 run(s) per configuration (Cython batch provenance: `1.1`, warmup 1, measured 1).
>
> Host/runtime: Python 3.10.17, Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.35, CPU `Intel(R) Core(TM) Ultra 9 285H`, CPU affinity [2, 3, 4, 5], RAYON_NUM_THREADS=4, loadavg at start `0.67 0.45 0.32 1/577 97832`. Source commit recorded by harness: `459b6ae94d12d6e4e08dad78deccc5608b7fc4d3 (2.0.0 src; benchmark/docs refresh uncommitted)`.
>
> Recorded host power conditions (operator-supplied or absent; not an OS effective-power telemetry claim): Operator-attested Windows Best performance, Energy Saver OFF, AC; read-only telemetry confirmed AC online (battery 99%, not discharging) and low load; effective Windows overlay/Energy Saver are not OS-readable under ConstrainedLanguage; WSL2 guest affinity 2-5, RAYON_NUM_THREADS=4.
>
> All three implementations are measured in the same run on the same machine; compare speedup ratios within this report rather than absolute milliseconds across machines or power profiles.

## TL;DR

- `traj-dist-rs` is on average **~280x faster** than `traj-dist (Python)` across the like-for-like cells in this report
- `traj-dist-rs` is on average **~25.4x faster** than `traj-dist (Cython)` across the like-for-like cells in this report
- Parallel batch execution reaches up to **~30.1x speedup** over `traj-dist (Cython)` on large inputs

Changed-semantics rows (see below) are excluded from these averages, figures, and key findings.

## Benchmark Scope

This report compares `traj-dist-rs 2.0`, `traj-dist (Cython)`, and `traj-dist (Python)`.

Algorithms covered:

- SSPD (Euclidean in like-for-like aggregates; spherical is listed as changed semantics below)
- DTW
- Hausdorff (Euclidean in like-for-like aggregates; spherical is listed as changed semantics below)
- LCSS (timed for transparency but excluded from aggregates: 2.0 uses inclusive `<= eps`, upstream uses strict `< eps`)
- EDR via `edr_compat_traj_dist` on the Rust 2.0 side, mapped explicitly to upstream traj-dist's EDR convention; standard EDR is not compared
- ERP via `erp_compat_traj_dist` on the Rust 2.0 side, mapped explicitly to upstream traj-dist's ERP convention; standard ERP is not compared
- Discrete Frechet (Euclidean only; upstream has no spherical variant)
- EDwP (Euclidean; no Cython implementation, Python baseline from [TrajCL](https://github.com/changyanchuan/TrajCL); spherical branch is not compared and uses changed spherical projection semantics)
- SOWD (spherical only; upstream `sowd_grid(..., type_d="spherical", converted=False, precision=7)`, i.e. Python geohash rasterizer plus Cython kernel, against the pure-Python kernel for the Python baseline; no batch comparison because upstream `pdist(metric="sowd_grid")` raises; the timed fixture is away from the `+180` longitude / `+90` latitude boundary cells changed in 2.0)

Changed-semantics rows excluded from speedup aggregates and figures:

- **LCSS**: 2.0 matches inclusively (`<= eps`), upstream traj-dist matches strictly (`< eps`). The timed workload does not establish a general same-predicate comparison.
- **Spherical SSPD and Hausdorff**: 2.0 uses signed minor-arc projection on nonambiguous arcs (KI-17), which can change numerical results relative to upstream's spherical projection; the timed rows measure different spherical kernels. Spherical EDwP shares the same changed projection rule and has no upstream counterpart, so it is not in this comparison.

Not compared: the spherical branches of Discrete Frechet and EDwP have no upstream counterpart in traj-dist. Standard EDR and standard ERP have different conventions from upstream and are intentionally replaced by the named compat calls in this external comparison.

Excluded: **continuous Frechet**. The upstream traj-dist kernel is a known defective approximation (for example it returns `8.94427190999916` instead of `10.0` for `[[0,0],[10,0]]` vs `[[0,0],[5,10],[10,0]]`), so its runtime does not measure the same computation. `traj-dist-rs` uses a floating-point free-space solver; see [Known Limitations](known_limitations.md#the-continuous-frechet-kernel).

Distance types:

- euclidean
- spherical

All summary values use the **median runtime** across benchmark samples. Batch benchmarks compare Rust and Cython implementations for DTW only.

## Figures

![README overview figure](assets/benchmark_speedup_readme.svg)

![Speedup by algorithm and distance type](assets/benchmark_speedup_by_distance.svg)

![Batch computation speedup](assets/benchmark_batch_speedup.svg)

## Summary Table (Like-for-Like)

| algorithm        | distance_type   | hyperparam                                         | traj-dist-rs   | traj-dist (Cython)   | traj-dist (Python)   | traj-dist-rs vs traj-dist (Cython)   | traj-dist-rs vs traj-dist (Python)   |
|:-----------------|:----------------|:---------------------------------------------------|:---------------|:---------------------|:---------------------|:-------------------------------------|:-------------------------------------|
| SSPD             | euclidean       | eps=None; g=None; precision=None                   | 0.0010 ms      | 0.0105 ms            | 0.2957 ms            | 10.52x                               | 295.57x                              |
| DTW              | euclidean       | eps=None; g=None; precision=None                   | 0.0006 ms      | 0.0045 ms            | 0.2910 ms            | 7.96x                                | 512.73x                              |
| DTW              | spherical       | eps=None; g=None; precision=None                   | 0.0019 ms      | 0.0070 ms            | 0.2403 ms            | 3.68x                                | 126.65x                              |
| Hausdorff        | euclidean       | eps=None; g=None; precision=None                   | 0.0009 ms      | 0.0106 ms            | 0.2843 ms            | 11.63x                               | 312.71x                              |
| EDR (compat)     | euclidean       | eps=0.01; g=None; precision=None                   | 0.0007 ms      | 0.0041 ms            | 0.1997 ms            | 5.64x                                | 272.07x                              |
| EDR (compat)     | spherical       | eps=0.01; g=None; precision=None                   | 0.0021 ms      | 0.0066 ms            | 0.1363 ms            | 3.06x                                | 63.57x                               |
| ERP (compat)     | euclidean       | eps=None; g=[-122.41443, 37.77646]; precision=None | 0.0009 ms      | 0.0107 ms            | 0.1691 ms            | 12.03x                               | 190.60x                              |
| ERP (compat)     | spherical       | eps=None; g=[-122.41443, 37.77646]; precision=None | 0.0026 ms      | 0.0193 ms            | 0.5292 ms            | 7.46x                                | 204.62x                              |
| Discrete Frechet | euclidean       | eps=None; g=None; precision=None                   | 0.0008 ms      | 0.0039 ms            | 0.3064 ms            | 4.90x                                | 384.91x                              |
| EDwP             | euclidean       | eps=None; g=None; precision=None                   | 0.0022 ms      | N/A                  | 0.7458 ms            | N/A                                  | 341.64x                              |
| SOWD             | spherical       | eps=None; g=None; precision=7                      | 0.0072 ms      | 1.3519 ms            | 2.7044 ms            | 186.82x                              | 373.72x                              |

## Changed-Semantics Comparisons (Excluded From Speedup Aggregates)

These cells were timed in the same run, but they do not measure the same numerical rule as upstream traj-dist. No speedup ratio is reported and they are excluded from the TL;DR averages, figures, and key findings.

| algorithm   | distance_type   | hyperparam                       | traj-dist-rs   | traj-dist (Cython)   | traj-dist (Python)   | category                                       |
|:------------|:----------------|:---------------------------------|:---------------|:---------------------|:---------------------|:-----------------------------------------------|
| SSPD        | spherical       | eps=None; g=None; precision=None | 0.0102 ms      | 0.0514 ms            | 1.2121 ms            | changed semantics (KI-17 spherical projection) |
| Hausdorff   | spherical       | eps=None; g=None; precision=None | 0.0093 ms      | 0.0519 ms            | 0.8363 ms            | changed semantics (KI-17 spherical projection) |
| LCSS        | euclidean       | eps=0.01; g=None; precision=None | 0.0005 ms      | 0.0038 ms            | 0.1911 ms            | changed semantics (LCSS threshold)             |
| LCSS        | spherical       | eps=0.01; g=None; precision=None | 0.0020 ms      | 0.0066 ms            | 0.1065 ms            | changed semantics (LCSS threshold)             |

Notes:

- **changed semantics (KI-17 spherical projection)**: 2.0 spherical SSPD, Hausdorff and EDwP use signed minor-arc projection on nonambiguous arcs; numerical results can differ from upstream. Timings are excluded from like-for-like speedup aggregates.
- **changed semantics (LCSS threshold)**: 2.0 LCSS matches when the point distance is <= eps, while upstream traj-dist uses strict < eps. Timings measure different matching predicates and are excluded from speedup aggregates.

## Key Findings (Like-for-Like Cells)

- Against `traj-dist (Cython)`, the largest single-case speedup is **186.82x** on **SOWD (spherical)**.
- Against `traj-dist (Python)`, the largest single-case speedup is **512.73x** on **DTW (euclidean)**.
- On **euclidean** like-for-like cells, `traj-dist-rs` is on average **8.78x** faster than `traj-dist (Cython)` and **330.03x** faster than `traj-dist (Python)`.
- On **spherical** like-for-like cells, `traj-dist-rs` is on average **50.25x** faster than `traj-dist (Cython)` and **192.14x** faster than `traj-dist (Python)`.
- In batch mode, parallel Rust reaches up to **30.09x** speedup on `pdist` and **21.71x** on `cdist`.

## Batch Computation

### Configuration

- **Algorithm**: dtw
- **Number of trajectories**: 5 (fixed)
- **pdist computation**: 10 distances
- **cdist computation**: 5x5 = 25 distances
- **Trajectory lengths tested**: 10, 100, 1000
- **Distance types**: euclidean, spherical
- **Repetitions**: warmup 1, measured 1 per configuration

### Results

| Function   | Distance Type   |   Traj Length |   Distances | traj-dist (Cython) (ms)   | traj-dist-rs Seq (ms)   | traj-dist-rs Par (ms)   | Speedup (Seq)   | Speedup (Par)   |
|:-----------|:----------------|--------------:|------------:|:--------------------------|:------------------------|:------------------------|:----------------|:----------------|
| cdist      | euclidean       |            10 |          25 | 0.1325 ms                 | 0.0146 ms               | 0.0186 ms               | 9.10x           | 7.11x           |
| cdist      | euclidean       |           100 |          25 | 10.6171 ms                | 1.0128 ms               | 0.5925 ms               | 10.48x          | 17.92x          |
| cdist      | euclidean       |          1000 |          25 | 950.2594 ms               | 109.1608 ms             | 43.7625 ms              | 8.71x           | 21.71x          |
| cdist      | spherical       |            10 |          25 | 0.2268 ms                 | 0.1136 ms               | 0.1168 ms               | 2.00x           | 1.94x           |
| cdist      | spherical       |           100 |          25 | 22.1428 ms                | 7.1983 ms               | 3.0654 ms               | 3.08x           | 7.22x           |
| cdist      | spherical       |          1000 |          25 | 2151.9594 ms              | 746.7639 ms             | 289.8114 ms             | 2.88x           | 7.43x           |
| pdist      | euclidean       |            10 |          10 | 0.0506 ms                 | 0.0077 ms               | 0.0617 ms               | 6.56x           | 0.82x           |
| pdist      | euclidean       |           100 |          10 | 3.6882 ms                 | 0.4003 ms               | 0.1794 ms               | 9.21x           | 20.56x          |
| pdist      | euclidean       |          1000 |          10 | 386.8902 ms               | 44.5291 ms              | 12.8593 ms              | 8.69x           | 30.09x          |
| pdist      | spherical       |            10 |          10 | 0.0924 ms                 | 0.0315 ms               | 0.0430 ms               | 2.93x           | 2.15x           |
| pdist      | spherical       |           100 |          10 | 9.2308 ms                 | 2.8319 ms               | 1.2006 ms               | 3.26x           | 7.69x           |
| pdist      | spherical       |          1000 |          10 | 866.7585 ms               | 290.2634 ms             | 87.1894 ms              | 2.99x           | 9.94x           |

### Notes

- Both sides use the same DTW definition and the same random inputs; batch rows are like-for-like.
- Parallel Rust provides the largest gains on longer trajectories.
- For small inputs, parallel overhead can outweigh the benefits of parallel execution.
