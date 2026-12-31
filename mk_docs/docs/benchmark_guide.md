# Benchmark Reproduction Guide

Sections 1–4 reproduce the two independent 2.0 benchmark reports. For the 2.1 API, see [aligned-row benchmarks](#5-aligned-row-benchmarks-21), which produce separate reports.

- [External comparison](performance.md) (`performance.md` and the three SVG figures under `mk_docs/docs/assets/`), produced by `scripts/benchmark/run_benchmark.sh`.
- [Scratch row-loop benchmark](scratch_benchmark.md), produced by `cargo bench --bench row_loop` and rendered by `scripts/benchmark/render_scratch_benchmark.py`.

The external pipeline measures `traj-dist-rs 2.0` against upstream `traj-dist` Cython and Python implementations on one machine in one run. The Scratch benchmark is Rust-only and measures reused `Scratch` versus fresh per-row allocation. Compare ratios within one report and on one host/power profile; absolute milliseconds are not portable across machines or power profiles.

## 1. Prerequisites

- Linux or WSL2 with bash (the existing reports were measured in WSL2).
- [`uv`](https://docs.astral.sh/uv/) for Python environments and the locked project dependencies.
- Rust/Cargo and a C compiler for the Python extension and the Scratch harness. The current reports used `rustc 1.98.1`; the crate's MSRV is Rust 1.85.
- A sibling checkout of the upstream `traj-dist` baseline with its own `.venv` containing the installed upstream `traj-dist` package. The baseline used for comparisons has double-precision spherical distances and the spherical SSPD mean fix; record the baseline source identity when archiving results.
- Windows/WSL2 power telemetry is not universally readable. If you run on such a host, record the operator-attested power mode, Energy Saver state and AC status explicitly in `BENCHMARK_CONDITIONS`; do not present operator attestation as an OS effective-power telemetry reading.

Check the tools:

```bash
uv --version
rustc --version
cargo --version
```

## 2. Isolated workspace and environment setup

Use a fresh temporary workspace (created with `mktemp -d`). Do not reuse or modify the original checkout's `.venv`. The external script expects this sibling layout because it resolves `../traj-dist` relative to the `traj-dist-rs` repository:

```text
<WORK>/
├── traj-dist/     # upstream baseline checkout with its own .venv
└── traj-dist-rs/  # 2.0 checkout with its own .venv and built extension
```

Example isolated copy from an existing workspace:

```bash
WORK="$(mktemp -d)"
rsync -a --exclude .git --exclude target --exclude .venv --exclude benchmark_output \
  /path/to/traj-dist-rs/ "$WORK/traj-dist-rs/"
rsync -a --exclude .git --exclude .venv --exclude build --exclude dist --exclude traj_dist.egg-info \
  /path/to/traj-dist/ "$WORK/traj-dist/"
```

### 2.1 Build the upstream `traj-dist` baseline environment

```bash
cd "$WORK/traj-dist"
bash scripts/setup_traj_dist_env.sh
```

The script creates a Python 3.8 `.venv`, installs the pinned upstream dependencies and builds/installs `traj-dist`. Verify from a directory other than the baseline source tree so the local source package does not shadow the installed egg:

```bash
(cd /tmp && "$WORK/traj-dist/.venv/bin/python" \
  -c "import traj_dist.distance as tdist; print('traj-dist import OK')")
```

### 2.2 Build the `traj-dist-rs` 2.0 environment

```bash
cd "$WORK/traj-dist-rs"
uv sync --locked --dev --all-extras --no-install-project
source .venv/bin/activate
maturin develop --release
python -c "import traj_dist_rs; print(traj_dist_rs.__version__)"
deactivate
```

`--all-extras` installs the docs/report dependencies (including `matplotlib`, `seaborn`, `tabulate`, `pandas`, `polars` and `pyarrow`). Do **not** pass `--features` on the `maturin` command line: `pyproject.toml` already sets the binding features (`python-binding`, `parallel`, `progress`), and CLI `--features` overrides them. Do not run `uv run --python ...` inside the repository; it can recreate the project `.venv`.

## 3. Run the external comparison

### 3.1 Command

```bash
cd "$WORK/traj-dist-rs"
K=50 WARMUP_RUNS=5 NUM_RUNS=10 bash scripts/benchmark/run_benchmark.sh
```

Those are also the script defaults. `K` is the number of sampled trajectory pairs from `traj-dist/data/benchmark_trajectories.pkl` (seed 42); `WARMUP_RUNS` and `NUM_RUNS` control single-pair repetitions. The batch step uses its own fixed 1 warmup and 1 measured run per configuration, recorded in the provenance/report.

For a controlled same-host run, keep the power profile, AC state and background load constant. On Windows/WSL2, for example, the existing reports were measured with operator-attested Windows Best performance, Energy Saver OFF and AC connected; available read-only telemetry was checked for AC/load. Pin guest CPUs and parallel threads if you want to document them:

```bash
cd "$WORK/traj-dist-rs"
taskset -c 2-5 env RAYON_NUM_THREADS=4 \
  K=50 WARMUP_RUNS=5 NUM_RUNS=10 \
  BENCHMARK_CONDITIONS='Operator-attested Windows Best performance, Energy Saver OFF, AC; read-only telemetry confirmed AC online and low load; effective Windows overlay/Energy Saver not OS-readable.' \
  TRAJ_DIST_RS_SOURCE_COMMIT='<commit-or-source-id>' \
  bash scripts/benchmark/run_benchmark.sh
```

Record the conditions and source identity using the environment variables or your own archive notes; the values are written into the provenance JSON and the generated report. Adjust the CPU mask to your host.

### 3.2 What the pipeline does

1. Samples `K` trajectory pairs from the upstream benchmark pickle into `benchmark_output/baseline_trajectories.parquet`.
2. Times the upstream `traj-dist` Cython kernels and the pure-Python kernels for the single-pair cases.
3. Times the `traj-dist-rs` 2.0 Python API for the same single-pair cases. The runner uses the required keyword-only `distance_type` selector on multi-model calls, explicit `Metric` factories for batch calls and keyword-only `pdist`/`cdist` execution options. Upstream call spellings are mapped explicitly in the baseline script.
4. Times batch DTW `pdist`/`cdist` for 5 trajectories of lengths 10, 100 and 1000, both Euclidean and spherical, on Cython and on Rust sequential/parallel. Spherical fixtures are generated as valid longitude/latitude pairs (longitude `[-180, 180]`, latitude `[-80, 80]`).
5. Writes result parquet files plus runtime provenance JSON files, then analyzes them and writes `mk_docs/docs/performance.md` and the three SVG assets.

The report takes versions and build identity from the loaded packages: the `traj-dist-rs` distribution/module version, the built extension SHA-256, and the upstream `traj-dist` baseline distribution versions, plus host/runtime details and any recorded conditions/source commit. It does not infer the measured version from a manifest file.

### 3.3 Algorithm coverage and comparability

Like-for-like cells included in the report's summary table, aggregates, figures and key findings:

- **SSPD** (Euclidean), **DTW** (Euclidean and spherical), **Hausdorff** (Euclidean).
- **EDR (compat)** via `edr_compat_traj_dist` on the 2.0 side, mapped to the upstream `traj-dist` EDR convention. Standard 2.0 EDR has different matching/output semantics and is not compared.
- **ERP (compat)** via `erp_compat_traj_dist` on the 2.0 side, mapped to the upstream `traj-dist` ERP convention. Standard 2.0 ERP is not compared.
- **Discrete Frechet** (Euclidean only; upstream has no spherical variant).
- **EDwP** (Euclidean; the Python baseline is from TrajCL and there is no Cython implementation).
- **SOWD** (spherical, `precision=7`): the upstream side uses its Python grid rasterizer plus its Cython kernel (`sowd_grid` with `converted=False`); the Python baseline uses the same rasterizer plus the pure-Python kernel. There is no batch comparison because upstream `pdist(metric="sowd_grid")` raises.

Changed-semantics cells timed for transparency but excluded from speedup aggregates and figures (listed in their own report section with no speedup ratio):

- **LCSS** (Euclidean and spherical): 2.0 matches inclusively (`<= eps`), while upstream `traj-dist` uses strict `< eps`.
- **Spherical SSPD and Hausdorff**: 2.0 uses signed minor-arc projection on nonambiguous arcs (the KI-17 numerical change), which can differ from upstream spherical projection. Spherical EDwP shares the changed rule and has no upstream counterpart, so it is not in the timed configuration.

Excluded or not compared:

- **Continuous Fréchet**: upstream's kernel is a known defective approximation, so its runtime does not measure the same computation. `traj-dist-rs` uses a floating-point free-space solver; see [Known Limitations](known_limitations.md#the-continuous-frechet-kernel).
- Spherical Discrete Frechet and spherical EDwP have no upstream counterpart.
- Batch benchmarks cover DTW only. `pdist`/`cdist` for the other algorithms are not part of the external report.

### 3.4 Outputs and archive rules

The script:

- Clears and recreates `benchmark_output/` in the candidate checkout.
- Writes raw parquet results and provenance JSONs to `benchmark_output/`:
  - `baseline_trajectories.parquet` and its metadata JSON;
  - `traj_dist_cython_benchmark.parquet`, `traj_dist_python_benchmark.parquet`, `traj_dist_rs_rust_benchmark.parquet`;
  - `traj_dist_cython_batch_benchmark.parquet`, `traj_dist_rs_rust_batch_benchmark.parquet`;
  - `traj_dist_rs_provenance.json`, `traj_dist_cython_provenance.json`, `traj_dist_python_provenance.json`, `traj_dist_rs_batch_provenance.json`, `traj_dist_cython_batch_provenance.json`.
- Overwrites the tracked report and figures:
  - `mk_docs/docs/performance.md`
  - `mk_docs/docs/assets/benchmark_speedup_readme.svg`
  - `mk_docs/docs/assets/benchmark_speedup_by_distance.svg`
  - `mk_docs/docs/assets/benchmark_batch_speedup.svg`

Keep raw `benchmark_output/` data and command/telemetry logs outside the repository (in a unique temporary directory or CI artifact); `benchmark_output/` is gitignored and not shipped. Review the generated report and figures before committing them. The analyzer prints a README summary snippet to stdout only; it does not modify `README.md`.

Because the external script clears `benchmark_output/` at startup, archive its raw output first if you also want to keep the Scratch stdout there, or run the Scratch harness after the external pipeline.

## 4. Run the Scratch row-loop benchmark

The Scratch harness is a standalone Rust benchmark, independent of the Python comparison pipeline. Run it from the candidate repository root:

```bash
cd "$WORK/traj-dist-rs"
mkdir -p benchmark_output
cargo bench --bench row_loop > benchmark_output/row_loop_benchmark.txt 2>&1
source .venv/bin/activate
BENCHMARK_CONDITIONS='<same host/power conditions as the run>' \
TRAJ_DIST_RS_SOURCE_COMMIT='<commit-or-source-id>' \
python scripts/benchmark/render_scratch_benchmark.py \
  --command 'cargo bench --bench row_loop'
```

To record guest affinity and Rayon thread settings in the provenance, apply the same `taskset`/`RAYON_NUM_THREADS` wrapper to both commands, for example:

```bash
taskset -c 2-5 env RAYON_NUM_THREADS=4 \
  cargo bench --bench row_loop > benchmark_output/row_loop_benchmark.txt 2>&1

taskset -c 2-5 env RAYON_NUM_THREADS=4 \
  BENCHMARK_CONDITIONS='Operator-attested Windows Best performance, Energy Saver OFF, AC.' \
  TRAJ_DIST_RS_SOURCE_COMMIT='<commit-or-source-id>' \
  python scripts/benchmark/render_scratch_benchmark.py \
  --command 'taskset -c 2-5 env RAYON_NUM_THREADS=4 cargo bench --bench row_loop'
```

What it measures:

- Every supported `Metric` variant and distance type (22 metrics: ten two-model measures on Euclidean and spherical, continuous Fréchet on Euclidean, and SOWD on spherical), at trajectory lengths 64 (64 rows) and 256 (16 rows): 44 reported cases.
- For each row, the harness computes the same trajectory pair with one caller-owned reused `Scratch` (`Metric::distance_with_scratch`) and with fresh per-row state (`Metric::distance`), asserts bitwise equality of the two results before timing, warms up, then reports median runtimes and the median paired `reused / fresh` ratio (lower is better).
- It streams plain text to stdout; `scripts/benchmark/render_scratch_benchmark.py` parses that text and writes the tracked report `mk_docs/docs/scratch_benchmark.md` with provenance and host/condition details. Raw stdout remains gitignored in `benchmark_output/row_loop_benchmark.txt`; archive it outside the repository and do not commit it.
- It runs with the default Cargo feature set; no Python extension, network access or external baseline environment is involved.

## 5. Aligned-row benchmarks (2.1)

Run from a checkout with the 2.1 API, using the isolated environment in section 2 for the Python commands. The aligned workload computes only `(a[i], b[i])`. Keep the native and external captures, reports and provenance separate. Comparisons are limited to traj-dist-rs itself and upstream `traj-dist` equivalent per-pair loops. All-pairs `pdist`/`cdist` do extra work and are not speedup baselines. No GeoPolars, SedonaDB, MovingPandas or new adapters are in the benchmark matrix.

A quick smoke and script checks are for verification. Full measured reports are informational, not a CI or release gate. Publish only after a maintainer requests a run in an uncontended window, with the built source identity, power/AC state, affinity, thread settings and other conditions recorded. Run benchmarks and allocator diagnostics sequentially, not alongside builds/tests or other measurements. Use a unique archive directory outside the checkout: the 2.0 runner clears `benchmark_output/`, including any rowwise runs still there.

### 5.1 Native Rust benchmark

The public-API harness checks parity before timing. It compares a native `Metric::distance_with_scratch` loop with serial and parallel `rowwise` on uniform, ragged and skewed inputs for Euclidean and spherical DTW and discrete Fréchet. Parallel chunks are auto, 1, an intermediate value, and the row count. Separate end-to-end SOWD cases measure `Auto`, `Shared`, and `PerPair`; timings include any lattice preparation, and scores across scopes need not agree. Quick mode uses smaller workloads and fewer samples. Without `--features parallel`, only serial timings are available.

```bash
archive=$(mktemp -d "${TMPDIR:-/tmp}/rowwise-native.XXXXXXXX")
ROWWISE_BENCH_QUICK=1 cargo bench --locked --bench rowwise --features parallel > "$archive/quick.tsv"

# Full matrix: set the actual power profile and record any affinity/thread overrides.
ROWWISE_BENCH_POWER_PROFILE='<observed or operator-attested profile>' \
  cargo bench --locked --bench rowwise --features parallel > "$archive/full.tsv"
```

Preserve raw stdout without mixing in Cargo stderr. `meta format=rowwise_benchmark_v1` identifies the TSV schema; the renderer checks the workload and result matrix, `precheck passed`, and terminal `elapsed_ns`. Provenance comes from the capture, not the renderer's host. Record overrides to `RAYON_NUM_THREADS`, `ROWWISE_BENCH_SMALL_ROWS`, `ROWWISE_BENCH_LARGE_ROWS`, `ROWWISE_BENCH_SOWD_ROWS`, `ROWWISE_BENCH_CHUNK`, `ROWWISE_BENCH_WARMUPS` and `ROWWISE_BENCH_SAMPLES` if used.

### 5.2 Ignored SOWD phase diagnostic

Run the two modes separately with one test thread and the default Cargo features. `ROWWISE_DIAG_ROWS=3` is sufficient for a smoke (default: 192 rows). Time mode measures shared preparation and distance computation over the **same** prepared paths. Memory mode reports retained path capacity at the phase boundary and peak incremental live heap observed by the Rust allocator per phase, not RSS or total RAM. `PerPair` has no shared preparation phase; it is timed separately end to end, not broken down by subtracting medians.

```bash
ROWWISE_DIAG_MODE=time cargo test --locked --release --lib rowwise_sowd_phase_diagnostic \
  -- --ignored --nocapture --test-threads=1 > "$archive/time.log" 2>&1
ROWWISE_DIAG_MODE=memory cargo test --locked --release --lib rowwise_sowd_phase_diagnostic \
  -- --ignored --nocapture --test-threads=1 > "$archive/memory.log" 2>&1

.venv/bin/python scripts/benchmark/render_rowwise_benchmark.py --input "$archive/quick.tsv" \
  --command 'ROWWISE_BENCH_QUICK=1 cargo bench --locked --bench rowwise --features parallel' \
  --diagnostic-time "$archive/time.log" --diagnostic-memory "$archive/memory.log" \
  --output "$archive/rowwise_benchmark.md"
```

For native publication, render `full.tsv` using `--kind publication --command '<actual capture command>' --source '<built source identity>' --conditions '<actual window and conditions>'`. With no `--output`, publication generates `mk_docs/docs/rowwise_benchmark.md`; verification without that override writes beside the capture. The phase logs are optional and remain labeled verification even in a publication report. Pass `--diagnostic-time-command` and `--diagnostic-memory-command` to record their actual commands if overridden.

### 5.3 External Python comparison

The fixed matrix compares traj-dist-rs serial/parallel `rowwise` (auto and three explicit chunk sizes), its Python scalar loop, and upstream Cython and pure-Python equivalent loops. The cases are DTW (Euclidean and spherical) and discrete Fréchet (Euclidean only; upstream has no spherical version). Continuous Fréchet, changed-semantics cases and SOWD are excluded from these external speedup ratios. Ratios are end-to-end per case on matched aligned rows, not pooled or kernel-only; input preparation is outside timing. Use the native report for the Rust scratch-loop and SOWD scope comparisons.

Both Python environments need NumPy and PyArrow. The upstream environment must load the installed `traj_dist` kernels; the candidate environment must load a rowwise extension built with parallel support (`maturin develop --release`, without a `--features` override). The runner defaults to a verification report beside the raw inputs, samples, logs and provenance under `benchmark_output/rowwise_external/run.XXXXXXXX/`.

```bash
# Verification smoke; report stays with the raw capture.
RAYON_NUM_THREADS=2 ROWWISE_ROWS=6 ROWWISE_WARMUPS=1 ROWWISE_RUNS=2 \
  BENCHMARK_CONDITIONS='verification only; host power not controlled' \
  bash scripts/benchmark/run_rowwise_benchmark.sh

# Publication only: set actual conditions and built source identity.
BENCHMARK_CONDITIONS='<uncontended window, power/AC, affinity and threads>' \
  TRAJ_DIST_RS_SOURCE_COMMIT='<built source identity, including dirty tree if applicable>' \
  ROWWISE_REPORT_KIND=publication bash scripts/benchmark/run_rowwise_benchmark.sh
```

Publication requires the approved Porto pickle (SHA-256 `928801a6c2facdfb709a47bd9b79e4d9abee3c773e356555bcf932d846a84343`), the default 1,000 pairs and seed 42, and at least the default two warm-ups and five samples. Alternate pickle inputs are verification-only; **load trusted pickles only**. Overrides: `ROWWISE_SEED`, `ROWWISE_PORTO_PKL`, `ROWWISE_UPSTREAM_ROOT`, `ROWWISE_UPSTREAM_PYTHON`, `ROWWISE_CANDIDATE_PYTHON`, `ROWWISE_OUTPUT_ROOT`, and `RAYON_NUM_THREADS`, in addition to the row/warm-up/sample settings above. Archive the whole run directory; records include the source and parquet digests, run ID and loaded module identities.

To re-render a completed directory, run `.venv/bin/python scripts/benchmark/analyze_rowwise_benchmark_results.py --run-dir DIR --kind verification` (or use `--kind publication` for a qualified capture, with optional `--output FILE`). The analyzer validates `rowwise_external_v2` provenance, the full case matrix and candidate parity. Publication without an output override generates `mk_docs/docs/rowwise_performance.md`; verification never needs the site path.

## 6. References

- Upstream `traj-dist`: <https://github.com/bguillouet/traj-dist> (the workspace baseline fork includes precision fixes).
- `traj-dist-rs`: <https://github.com/Davidham3/traj-dist-rs>

---

**Last Updated**: 2026-12-28
