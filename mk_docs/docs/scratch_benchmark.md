# Scratch Row-Loop Benchmark (traj-dist-rs 2.0.0)

> **Provenance.** Measured with `traj-dist-rs 2.0.0` on 2026-12-28 (source commit recorded by harness: `459b6ae94d12d6e4e08dad78deccc5608b7fc4d3 (2.0.0 src; benchmark/docs refresh uncommitted)`), on `Intel(R) Core(TM) Ultra 9 285H`, Linux-6.18.58.1-microsoft-standard-WSL2-x86_64-with-glibc2.35, rustc 1.98.1 (48a229cea 2026-09-01). Command: `taskset -c 2-5 env RAYON_NUM_THREADS=4 cargo bench --bench row_loop`. Raw stdout (`row_loop_benchmark.txt`) stays locally under the gitignored `benchmark_output/` directory and is not shipped.
>
> Host/runtime: Python 3.10.17, CPU affinity [2, 3, 4, 5], RAYON_NUM_THREADS=4, loadavg at start `0.48 0.56 0.39 1/551 99179`. Recorded host power conditions (operator-supplied or absent; not an OS effective-power telemetry claim): Operator-attested Windows Best performance, Energy Saver OFF, AC; read-only telemetry confirmed AC online (battery 99%, not discharging) and low load; effective Windows overlay/Energy Saver are not OS-readable under ConstrainedLanguage; WSL2 guest affinity 2-5, RAYON_NUM_THREADS=4.

This benchmark measures row-at-a-time Rust computation with one caller-owned `Scratch` reused across the rows (`Metric::distance_with_scratch`) versus allocating fresh state for each row via `Metric::distance`. Each row is a fixed pair of trajectories of the stated length; a case runs 64 rows for length 64 and 16 rows for length 256. Timings are median runtimes and the ratio shown is the median paired `reused / fresh` ratio (lower is better).

The benchmark asserts bitwise equality of the reused and fresh results before timing. DP-dominated workloads are close to 1.0x; ratios on individual runs can move by roughly 10% from run-to-run noise. Allocation-heavy cases (large SSPD/Hausdorff point tables) and small administrative allocations (SOWD) show the clearest reuse benefit.

| algorithm/type | length | rows | reused | fresh | reused/fresh | samples |
|:--|--:|--:|--:|--:|--:|--:|
| SSPD/euclidean | 64 | 64 | 2.05ms | 2.08ms | 0.99x | 93 |
| SSPD/euclidean | 256 | 16 | 8.69ms | 13.59ms | 0.64x | 18 |
| DTW/euclidean | 64 | 64 | 1.06ms | 1.06ms | 1.00x | 100 |
| DTW/euclidean | 256 | 16 | 4.47ms | 4.49ms | 1.00x | 39 |
| Hausdorff/euclidean | 64 | 64 | 1.83ms | 1.85ms | 0.99x | 100 |
| Hausdorff/euclidean | 256 | 16 | 9.37ms | 15.48ms | 0.62x | 16 |
| LCSS/euclidean | 64 | 64 | 585.73µs | 589.78µs | 1.00x | 100 |
| LCSS/euclidean | 256 | 16 | 2.08ms | 2.08ms | 1.00x | 96 |
| EDR/euclidean | 64 | 64 | 1.55ms | 1.55ms | 1.00x | 100 |
| EDR/euclidean | 256 | 16 | 6.74ms | 6.81ms | 0.99x | 27 |
| EDRCompatTrajDist/euclidean | 64 | 64 | 1.64ms | 1.65ms | 1.00x | 100 |
| EDRCompatTrajDist/euclidean | 256 | 16 | 6.91ms | 6.92ms | 1.00x | 27 |
| ERP/euclidean | 64 | 64 | 1.70ms | 1.70ms | 0.99x | 100 |
| ERP/euclidean | 256 | 16 | 7.31ms | 7.23ms | 1.01x | 27 |
| ERPCompatTrajDist/euclidean | 64 | 64 | 1.68ms | 1.68ms | 1.00x | 100 |
| ERPCompatTrajDist/euclidean | 256 | 16 | 7.16ms | 7.11ms | 1.01x | 28 |
| Discrete Frechet/euclidean | 64 | 64 | 2.06ms | 2.08ms | 1.00x | 94 |
| Discrete Frechet/euclidean | 256 | 16 | 8.83ms | 9.26ms | 0.98x | 22 |
| EDwP/euclidean | 64 | 64 | 5.89ms | 5.97ms | 1.00x | 33 |
| EDwP/euclidean | 256 | 16 | 26.11ms | 24.97ms | 1.06x | 8 |
| SSPD/spherical | 64 | 64 | 28.76ms | 29.03ms | 0.99x | 8 |
| SSPD/spherical | 256 | 16 | 126.19ms | 130.88ms | 0.99x | 8 |
| DTW/spherical | 64 | 64 | 3.97ms | 3.99ms | 0.99x | 47 |
| DTW/spherical | 256 | 16 | 16.70ms | 16.63ms | 1.00x | 11 |
| Hausdorff/spherical | 64 | 64 | 27.29ms | 25.90ms | 1.05x | 8 |
| Hausdorff/spherical | 256 | 16 | 114.06ms | 118.93ms | 0.97x | 8 |
| LCSS/spherical | 64 | 64 | 4.55ms | 4.54ms | 1.00x | 44 |
| LCSS/spherical | 256 | 16 | 17.34ms | 17.52ms | 1.01x | 10 |
| EDR/spherical | 64 | 64 | 4.41ms | 4.39ms | 1.00x | 43 |
| EDR/spherical | 256 | 16 | 18.29ms | 18.55ms | 1.01x | 10 |
| EDRCompatTrajDist/spherical | 64 | 64 | 4.37ms | 4.35ms | 1.00x | 39 |
| EDRCompatTrajDist/spherical | 256 | 16 | 18.30ms | 18.93ms | 1.02x | 10 |
| ERP/spherical | 64 | 64 | 4.49ms | 4.45ms | 1.00x | 43 |
| ERP/spherical | 256 | 16 | 17.65ms | 17.82ms | 0.98x | 11 |
| ERPCompatTrajDist/spherical | 64 | 64 | 4.47ms | 4.47ms | 1.00x | 44 |
| ERPCompatTrajDist/spherical | 256 | 16 | 17.93ms | 18.57ms | 1.00x | 10 |
| Discrete Frechet/spherical | 64 | 64 | 4.17ms | 4.15ms | 1.00x | 47 |
| Discrete Frechet/spherical | 256 | 16 | 18.50ms | 19.10ms | 0.98x | 9 |
| EDwP/spherical | 64 | 64 | 118.19ms | 119.09ms | 1.01x | 8 |
| EDwP/spherical | 256 | 16 | 482.49ms | 486.99ms | 0.99x | 8 |
| Frechet/euclidean | 64 | 64 | 355.03ms | 352.67ms | 1.02x | 8 |
| Frechet/euclidean | 256 | 16 | 1.40s | 1.42s | 0.99x | 8 |
| SOWD/spherical | 64 | 64 | 99.13µs | 104.73µs | 0.95x | 100 |
| SOWD/spherical | 256 | 16 | 106.97µs | 109.53µs | 0.98x | 100 |

## Interpretation

- The clearest reuse gains in this run (lowest reused/fresh ratios): `Hausdorff/euclidean` at 256 points (0.62x), `SSPD/euclidean` at 256 points (0.64x), `SOWD/spherical` at 64 points (0.95x).
- Compute-bound DP and geometry-heavy cases stay near 1.0x in general: the row-loop API removes allocator calls but does not change their arithmetic.
- Small differences near 1.0x can be run-to-run noise; compare results from the same host and power profile rather than across machines or profiles.

The full external comparison against `traj-dist (Cython)` and `traj-dist (Python)` is in [performance.md](performance.md) and is regenerated independently by `scripts/benchmark/run_benchmark.sh`; see the [Benchmark Reproduction Guide](benchmark_guide.md).
