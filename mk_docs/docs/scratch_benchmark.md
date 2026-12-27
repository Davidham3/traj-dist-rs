# Scratch Row-Loop Benchmark (v1.3.0 only)

> **Provenance.** Measured with `traj-dist-rs 1.3.0` at commit `3c129a3` on 2026-12-24.
> Command: `cargo bench --bench row_loop` on an Intel Core Ultra 9 285H, Linux, rustc 1.98.1
> (CPU frequency governor not exposed in this environment). Raw stdout is kept locally at
> `benchmark_output/row_loop_benchmark.txt` (gitignored, not shipped).

This benchmark measures row-at-a-time Rust computation with one caller-owned `Scratch`
reused across the rows (`Metric::distance_with_scratch`) versus allocating fresh state for
each row via `Metric::distance`. Each row is a fixed pair of trajectories of the stated
length; a case runs 64 rows for length 64 and 16 rows for length 256. Timings are median
runtimes and the ratio shown is the median paired `reused / fresh` ratio (lower is better).

The benchmark asserts bitwise equality of the reused and fresh results before timing.
DP-dominated workloads are close to 1.0x; ratios on individual runs can move by roughly
10% from run-to-run noise. Allocation-heavy cases (large SSPD/Hausdorff point tables)
and small administrative allocations (SOWD) show the clearest reuse benefit.

| algorithm/type | length | rows | reused | fresh | reused/fresh | samples |
|:--|--:|--:|--:|--:|--:|--:|
| SSPD/euclidean | 64 | 64 | 2.46ms | 2.54ms | 0.99x | 66 |
| SSPD/euclidean | 256 | 16 | 13.77ms | 27.72ms | 0.50x | 14 |
| DTW/euclidean | 64 | 64 | 1.58ms | 1.59ms | 1.00x | 100 |
| DTW/euclidean | 256 | 16 | 7.41ms | 8.96ms | 0.99x | 25 |
| Hausdorff/euclidean | 64 | 64 | 2.44ms | 3.02ms | 1.01x | 75 |
| Hausdorff/euclidean | 256 | 16 | 16.68ms | 28.46ms | 0.59x | 8 |
| LCSS/euclidean | 64 | 64 | 713.39µs | 704.44µs | 1.00x | 100 |
| LCSS/euclidean | 256 | 16 | 2.91ms | 2.93ms | 1.00x | 68 |
| EDR/euclidean | 64 | 64 | 2.06ms | 2.03ms | 1.01x | 57 |
| EDR/euclidean | 256 | 16 | 14.83ms | 12.54ms | 1.22x | 14 |
| EDRCompatTrajDist/euclidean | 64 | 64 | 2.15ms | 2.09ms | 1.01x | 46 |
| EDRCompatTrajDist/euclidean | 256 | 16 | 8.70ms | 8.58ms | 1.01x | 10 |
| ERP/euclidean | 64 | 64 | 1.99ms | 2.00ms | 1.00x | 95 |
| ERP/euclidean | 256 | 16 | 13.51ms | 13.46ms | 1.07x | 13 |
| ERPCompatTrajDist/euclidean | 64 | 64 | 2.08ms | 2.05ms | 1.00x | 39 |
| ERPCompatTrajDist/euclidean | 256 | 16 | 16.47ms | 17.16ms | 0.99x | 12 |
| Discret Frechet/euclidean | 64 | 64 | 2.43ms | 2.43ms | 1.00x | 53 |
| Discret Frechet/euclidean | 256 | 16 | 10.40ms | 10.79ms | 0.96x | 17 |
| EDwP/euclidean | 64 | 64 | 7.06ms | 7.11ms | 1.00x | 27 |
| EDwP/euclidean | 256 | 16 | 32.18ms | 31.66ms | 0.97x | 8 |
| SSPD/spherical | 64 | 64 | 80.43ms | 86.39ms | 0.95x | 8 |
| SSPD/spherical | 256 | 16 | 327.66ms | 345.90ms | 0.94x | 8 |
| DTW/spherical | 64 | 64 | 5.52ms | 4.73ms | 0.99x | 21 |
| DTW/spherical | 256 | 16 | 30.35ms | 30.77ms | 0.99x | 8 |
| Hausdorff/spherical | 64 | 64 | 80.48ms | 87.46ms | 1.05x | 8 |
| Hausdorff/spherical | 256 | 16 | 326.58ms | 343.34ms | 0.98x | 8 |
| LCSS/spherical | 64 | 64 | 5.11ms | 5.18ms | 0.99x | 38 |
| LCSS/spherical | 256 | 16 | 32.23ms | 30.41ms | 1.00x | 8 |
| EDR/spherical | 64 | 64 | 5.22ms | 5.25ms | 1.00x | 37 |
| EDR/spherical | 256 | 16 | 27.18ms | 28.39ms | 1.06x | 8 |
| EDRCompatTrajDist/spherical | 64 | 64 | 5.28ms | 5.28ms | 0.99x | 31 |
| EDRCompatTrajDist/spherical | 256 | 16 | 29.58ms | 29.61ms | 1.19x | 8 |
| ERP/spherical | 64 | 64 | 5.34ms | 5.34ms | 1.01x | 30 |
| ERP/spherical | 256 | 16 | 23.65ms | 29.37ms | 1.03x | 8 |
| ERPCompatTrajDist/spherical | 64 | 64 | 5.31ms | 5.28ms | 1.00x | 29 |
| ERPCompatTrajDist/spherical | 256 | 16 | 29.84ms | 29.34ms | 1.06x | 8 |
| Discret Frechet/spherical | 64 | 64 | 7.09ms | 6.11ms | 1.00x | 22 |
| Discret Frechet/spherical | 256 | 16 | 23.56ms | 29.15ms | 0.84x | 8 |
| EDwP/spherical | 64 | 64 | 233.26ms | 232.77ms | 1.06x | 8 |
| EDwP/spherical | 256 | 16 | 917.99ms | 930.19ms | 1.01x | 8 |
| Frechet/euclidean | 64 | 64 | 489.98ms | 503.77ms | 1.01x | 8 |
| Frechet/euclidean | 256 | 16 | 1.82s | 1.88s | 0.99x | 8 |
| SOWD/spherical | 64 | 64 | 109.04µs | 115.74µs | 0.94x | 100 |
| SOWD/spherical | 256 | 16 | 121.24µs | 122.93µs | 0.99x | 100 |

## Interpretation

- `SSPD/euclidean` and `Hausdorff/euclidean` at length 256 are the clearest gains
  (`0.50x` and `0.59x`): their `n*m` point tables and segment-length buffers are large
  enough that per-row allocation and page faults matter.
- `SOWD/spherical` improves modestly (`0.94x` at 64 points, `0.99x` at 256) after the
  1.3.0 scratch path removed per-segment heap allocations and hash strings.
- Compute-bound DP and geometry-heavy cases (`DTW`, `LCSS`, `EDR`, `ERP`, `EDwP`,
  continuous `Frechet`) stay near `1.0x`; the row-loop API removes allocator calls but
  does not change their arithmetic.

The full external comparison against `traj-dist (Cython)` and `traj-dist (Python)` is in
[performance.md](performance.md) and is regenerated independently by
`scripts/benchmark/run_benchmark.sh`; see the [Benchmark Reproduction Guide](benchmark_guide.md).
This report and its table describe `traj-dist-rs 1.3.0`; rerun both harnesses on the same
power profile before comparing results from a different machine or release.
