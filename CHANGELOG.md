# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.1.0] - 2026-12-31

### Added

- Rust and Python `rowwise` compute one finite distance per aligned pair in input order. The two collections must have the same nonzero length; there is no broadcasting, null mode, or partial result. Rust exposes `RowwiseOptions`; Python exposes keyword-only execution options. `chunk_size` optionally caps the number of rows per parallel output slice.
- `SowdLatticeScope` and Rust `Metric::sowd`, plus Python `Metric.sowd(precision=7, *, lattice_scope="auto")`, select global shared or per-pair SOWD lattices. Standalone `sowd` keeps its signature and pair-local lattice semantics, and the default `pdist`/`cdist` behavior remains a shared lattice. SOWD lattice scope may be revisited in 3.0; GeoPolars SOWD is not currently supported.
- Rust `TrajDistError::RowwiseFailure` with `RowwiseSide`, and Python `RowwiseError` with read-only `row`, `side`, and `category` properties. Python conversion errors retain the original exception as `__cause__`.
- Rust/Python rowwise parity, scope, error and concurrency coverage; a native rowwise benchmark, ignored SOWD phase diagnostic and separate external Python comparison pipeline. The guides cover aligned batches, error handling, lattice comparability and benchmark reproduction.

### Fixed

- Python `rowwise` now propagates `KeyboardInterrupt`, `SystemExit`, `GeneratorExit` and `MemoryError` raised during coordinate conversion unchanged instead of wrapping them in `RowwiseError`. Python-side collection, list/point conversion, trajectory arena rows and native view tables use fallible reservation and report `MemoryError` on capacity failure; pathological list lengths and iterable growth are covered as well. Core batch-output and SOWD cell-path reservations return checked library errors (`TrajDistError` or indexed `RowwiseError`). Algorithm-specific scratch buffers are not universally protected against allocation failure.
- SOWD rasterization now traverses directly from the start cell to the endpoint cell under half-open cell ownership: a vertex exactly on an internal grid line belongs to the lower cell, zero-length segments are skipped, grid-aligned segments stay on their row or column, shared-line collinear vertices do not add cells, and corner crossings use a robust orientation predicate with a reversible deterministic tie rule. This is a deliberate correction to the upstream port; the existing shared-lattice golden corpus is unchanged.
- EDwP tie-breaking for equal-length trajectories now uses the same deterministic trajectory order (length, then coordinate sequence) in full-matrix, rolling and scratch paths; deliberately constructed exact row/column score ties no longer make `distance(a, b)` differ from `distance(b, a)` or `pdist` depend on input order. The tie rule itself selects the same candidate as before whenever scores are unequal; results affected by exact ties may differ from 2.0 and the bundled Python reference, and the separate numerical fixes below can also change extreme or boundary inputs.
- Euclidean point distances, point-to-segment residuals and projection interpolation preserve tiny nonzero separations and avoid overflow in squared lengths and endpoint differences, while preferring finite raw differences so huge common coordinates do not erase segment direction; EDwP no longer treats a nonzero tiny segment as zero length after squaring underflows. Spherical Haversine handles physically identical `±180°`/pole coordinates as zero, preserves adjacent `f64` longitude differences on cached paths, applies periodic reduction when finite longitude subtraction overflows, treats zero-length arcs as points in point-to-path queries, and uses a `hypot` fallback when representable half-angle components would lose precision after squaring. SSPD uses an overflow-safe incremental mean when an intermediate sum overflows.
- `owd_grid` stops scanning target cells once it finds an exact zero distance, without changing scores. Non-TTY progress thread creation failure degrades gracefully instead of panicking, and progress-bar stderr write failures are ignored.
- 64-bit DP-matrix byte limits and Python preflight arithmetic are overflow-safe, and the bincode pickle decode allocation limit is selected for 32-bit targets rather than using the 64-bit constant.
- Rowwise benchmark validation checks implementation identity, required kernel module identities and digests, exact workload length summaries, full/parallel publication captures (while labeling reduced verification captures as custom), positive-time diagnostics, and output paths that alias raw input or source evidence. Reports are written atomically and existing report permissions are preserved. Synthetic validation fixtures run in CI and `scripts/pre_build.sh`; real upstream measurement remains an optional integration test.
- Release workflows bind the initiating event commit, tag and package versions through one strict parser (normalizing prerelease versions per ecosystem), verify wheel/sdist metadata, the exact 30-wheel platform/interpreter matrix (including `cp314-cp314t`) and existing PyPI digests plus crates.io package identity and published VCS commit before any registry publish, serialize same-tag release runs and re-check the remote tag before creating a draft release, reject reused TestPyPI versions, and only promote stable docs from strict stable versions not older than the current stable alias (or explicit maintainer override). CI checks generated stub drift, runs binding-feature Rust library tests, adds an MSRV 1.85 check, and excludes the timing-only free-threaded test from PR CI.

### Changed

- Single-pair, batch and rowwise stubs use `Sequence[Sequence[float]] | ndarray` as a documented approximation of Python inputs and `Literal` for `lattice_scope`, `RowwiseError.side` and `RowwiseError.category`; at runtime a trajectory must still be a Python list of point sequences or a supported NumPy array. Package docs correct the `Discrete Fréchet` spelling and clarify that continuous Fréchet and SOWD are single-model.
- Removed unused `thiserror` and `num_cpus` dependencies and the `indicatif` `rayon` feature; `parallel` now enables only `rayon`, while an empty `num_cpus` Cargo feature remains for 2.0 feature-forwarding compatibility.
- Documented exception propagation during conversion, generator buffer stability, the distinction between fallibly reserved binding buffers and algorithm scratch allocations, rolling DP rows versus total auxiliary space, and the numerical boundary behavior in README and MkDocs sources. `pre_build.sh` runs the standalone rowwise examples; CI runs the test suites and rowwise benchmark validation tests.

## [2.0.0] - 2026-12-28

### Breaking changes

- Rust imports move to the crate root; `prelude` and deep public paths are removed. Use `BatchOptions` and `DpOutput` instead of boolean switches in Rust, `DiscreteFrechet` / `discrete_frechet` with the corrected spelling, and `erp` for standard ERP. Single-pair operations can borrow different coordinate representations on either side.
- Distance calls return checked results. Rust exposes structured `TrajDistError` with trajectory locations and issues; Python raises `TrajDistError`, a `ValueError` subclass. Invalid input no longer returns NaN, infinity, a maximum-float sentinel or an empty batch. The returned scalar is finite on success; DP table cells need not be.
- Python functions and `Metric` factories with two distance models require keyword-only `distance_type`. Coordinate Python calls with DP tables also make `use_full_matrix` keyword-only (the `*_with_matrix` calls keep positional `use_full_matrix`). Coordinate ERP requires an explicit gap point; `erp_standard` and `erp_standard_with_matrix` become `erp` and `erp_with_matrix`, and `Metric.discret_frechet` becomes `Metric.discrete_frechet`.
- Rust single-pair EDwP uses the unified checked form `edwp(t1, t2, distance_type, output) -> Result<DpResult, TrajDistError>`; `edwp_with_distance_type` and the implicit Euclidean three-argument `edwp` are removed. Public `DistanceAlgorithm::validate(&self)` is removed; validate through `Metric::new(algorithm, distance_type)`.
- Public calculators, lazy custom costs, and manual SOWD raster/grid operations are removed. For supported DP measures use checked, borrowed row-major cost slices in Rust or the existing Python matrix operations. Batch SOWD still uses a shared lattice; it need not match pairwise SOWD.
- Rust defaults to no optional features. Enable `serialize` explicitly for bincode on `DpResult`; Python still enables it and retains its pickle format.

### Numerical changes

- Standard EDR returns raw edit counts and uses inclusive matching: per-axis for planar coordinates, Haversine metres for spherical coordinates. Use max-axis costs for planar precomputed parity. Named upstream compatibility retains strict scalar matching, zero DP borders, and normalization.
- LCSS matches inclusively on the supplied geometry's point distance, including equality and zero threshold; its normalized output is unchanged. Standard ERP keeps cumulative gap costs. When both EDwP trajectories are stationary (and each meets minimum length), EDwP returns the distance between their positions, without a DP table.
- Spherical SSPD, Hausdorff and EDwP use signed projection on nonambiguous minor arcs; this corrects short endpoint classification, projections near the arc-plane normal, and some long-arc complementary-foot cases. Ambiguous arcs retain the legacy handling.
- The continuous Fréchet threshold call checks mandatory links and uses sufficient geometric bounds at exceptional floating-point scales. If the bounds cannot decide, it returns `UncertainFrechetDecision` (Python `TrajDistError`). The scalar solver is not a certificate for that predicate.

### Documentation

- See [Upgrading from 1.x](mk_docs/docs/migrating_from_1_x.md) for porting examples, [Algorithm Coverage](mk_docs/docs/algorithm_coverage.md) for definitions and test evidence, and [Known Limitations](mk_docs/docs/known_limitations.md) for the error and precision contract.
- Refreshed the current benchmark docs for 2.0 only: [performance.md](mk_docs/docs/performance.md) and its generated figures report a fresh same-host external comparison, [scratch_benchmark.md](mk_docs/docs/scratch_benchmark.md) reports a fresh Scratch row-loop run, and [benchmark_guide.md](mk_docs/docs/benchmark_guide.md) documents the migrated 2.0 pipeline and isolated reproduction workflow. Provenance records the loaded package/extension and baseline identities, run configuration, host details and recorded host-power attestation; changed-semantics comparisons (LCSS inclusive-vs-strict threshold and KI-17 spherical projection changes) are segregated from like-for-like speedup aggregates, with continuous Fréchet still excluded. Prior v1.3.0 report snapshots/figures were removed from the current docs (git history retains them).

---

## [1.3.0] - 2026-12-24

### Added

- Reusable `Scratch` intermediate-buffer API: `Scratch::new()`, `Scratch::shrink()`,
  `Default`, and `Metric::distance_with_scratch(&mut scratch, &t1, &t2)`, covering
  every `Metric` algorithm and distance type. Results are bit-identical to
  `Metric::distance`, which creates a fresh `Scratch` per call. `Scratch` is `Send`
  but not `Sync`; reuse one per worker thread.
- `serialize` feature (enabled by default) gating `bincode::Encode`/`Decode` for
  `DpResult`; `python-binding` enables it. With `default-features = false`, `bincode`
  is not compiled or linked.
- Row-loop benchmark (`benches/row_loop.rs`) comparing reused `Scratch` with
  per-row `Metric::distance`.
- Regression coverage for `Scratch` reuse, degenerate inputs, and zero allocations
  after warm-up across every supported `Metric` combination.

### Changed

- Removed the `geohash` dependency: SOWD's geohash encoding/decoding is implemented
  in-tree (`distance::geohash`) and matches `geohash 0.13.2` / upstream `geohash2`
  outputs bit-for-bit for in-range coordinates. SOWD remains available with no
  extra dependency or feature.
- Removed the `strum` and `strum_macros` dependencies by implementing
  `FromStr`/`Display` for `DistanceType` by hand. Accepted values remain the exact
  lowercase `euclidean` and `spherical`.
- `DistanceType`'s `FromStr::Err` changed from `strum::ParseError` to
  `TrajDistError` (invalid names return `TrajDistError::InvalidParams`). This is
  the only public API change requiring Rust callers to update error handling.

### Documentation

- Documented `Scratch`, the `serialize` feature/default feature set, and the
  reduced dependency graph in README and architecture docs.
- Regenerated the 1.3.0 performance report and figures, refreshed the README and
  guide speedup numbers, and added the Scratch row-loop benchmark documentation.

---

## [1.2.1] - 2026-12-23

### Documentation

- Clarified coordinate order, units, and CRS assumptions for Euclidean and
  spherical distances, including which algorithms return normalized or
  cell-index values.
- Clarified that `SoACoords::from_ranges` borrows adjacent coordinate slices,
  preserves empty rows, and allocates a vector of views without copying points.
- Corrected the rolling discrete Fréchet DP storage bound to `O(m)`, where
  `m` is the second trajectory's length.

### Tests

- Added a discrete Fréchet regression case covering both input orders and
  both matrix modes, plus coverage for repeated SoA offsets and unused
  buffer ends. No API or numerical behavior has changed.

---

## [1.2.0] - 2026-12-20

### Added

#### Zero-Copy Input From Columnar (Struct-Of-Arrays) Storage
- `traits::SoACoords` is a borrowed trajectory view over separated x/y slices -
  the layout Arrow / GeoArrow (and therefore GeoPolars) store line vertices in.
  `SoACoords::new(x, y)` wraps one line; `SoACoords::from_ranges(x, y, offsets)`
  borrows a whole batch from a shared buffer pair plus an Arrow-style offset
  array (gaps between lines are allowed). The views implement `CoordSequence`,
  so every single-pair algorithm and `pdist` / `cdist` accept them directly,
  including under `parallel`, with no point copied into `Vec<[f64; 2]>`.
  This is the Rust-side entry point for feeding columnar geometry to the
  library without an intermediate materialisation step (the GeoPolars kernel
  integration pattern). See `examples/soa_columnar.rs`; pinned by
  `tests/soa_view.rs` (byte-identical results against owned-AoS inputs for
  SSPD / Hausdorff / DTW and pdist / cdist, both distance types).
- `SoACoord` stores the two `f64` values read from the buffers (no reference
  chain); `SoACoords::{get, len}` and `SoACoord::{x, y}` are `#[inline(always)]`,
  and the shared Euclidean kernels (`euclidean_distance`,
  `projection_parameter`, `point_to_segment`, `point_to_trajectory`) gained
  `#[inline]`. `benches/soa_vs_aos.rs` (`cargo bench --bench soa_vs_aos`)
  compares borrowed SoA against owned `Vec<[f64; 2]>` with paired-median
  timing: 0.98x-1.07x across DTW / SSPD / Hausdorff, both distance types -
  within machine noise, where the Euclidean SSPD / Hausdorff kernels were
  10-18% slower before the inline hints.

#### Documentation
- New architecture page `mk_docs/docs/architecture.md`; the README gains a
  `SoACoords` Rust example and feature bullet.

### Changed

#### Internal Organization (No Public API Change)
- `src/distance/batch.rs` split into `src/distance/batch/` (`metric.rs` for
  `DistanceAlgorithm` / `Metric`, `cells.rs` for SOWD batch pre-gridding,
  `progress.rs`, `pdist.rs`, `cdist.rs`, re-exported from `mod.rs`);
  `src/traits.rs` split into `src/traits/` (`coord.rs`, `soa.rs`, re-exported
  from `mod.rs`). Every public path is unchanged.
- Python bindings: the repeated distance-type parsing folded into
  `binding::parse_distance_type`; redundant per-item `python-binding` cfg
  attributes removed. Error text and behavior unchanged.
- `DpResult`'s `Display` simplified (both arms wrote the same thing); crate
  docs fixed (EDwP was still described as Euclidean-only; the SoA input is now
  listed under Features).

---

## [1.1.0] - 2026-12-20

### Added

#### SOWD: The Last traj-dist Measure Is Now Ported
- `traj_dist_rs.sowd(t1, t2, precision=7)` computes the Symmetrized One-Way Distance on
  a geohash-aligned cell lattice: trajectories are rasterized cell by cell into integer
  index paths, and the distance is the symmetrized mean of per-cell nearest distances in
  cell-index units. It matches traj-dist's
  `sowd_grid(t1, t2, type_d="spherical", converted=False, precision=p)` bit-for-bit on
  the golden corpus (`scripts/generate_sowd_golden.py`, 42 upstream pairs at precisions
  3/5/7; Rust side `tests/sowd_golden.rs`, Python side `py_tests/test_sowd.py`).
  Spherical only - the lattice is a geohash over lon/lat - and the new `geohash` crate
  dependency (0.13) agrees with upstream's `geohash2` on hashes, centers and half-widths
  for in-range coordinates.
- `Metric.sowd(precision=...)` joins the factory set and powers `pdist` / `cdist` with a
  **shared lattice**: the whole batch is rasterized once (cdist grids the union of both
  collections), so matrix entries stay comparable across the batch - the batch flow
  upstream always intended but never shipped (its `pdist(metric="sowd_grid")` raises in
  every mode). The Rust core lives in `distance::sowd` (`sowd_grid`, `trajectories_to_grid`,
  `owd_grid`, `sowd_grid_cells`); `DistanceAlgorithm` gained a `SOWD { precision }`
  variant with `precision` validated to 1..=12.
- Deliberate divergences from traj-dist, all recorded in
  [Algorithm Coverage](mk_docs/docs/algorithm_coverage.md): the distance kernel is the
  exact mean-of-min definition (upstream's incremental fast kernel equals it on every
  path the rasterizer can produce but returns `inf` on hand-supplied cell paths with
  consecutive duplicates); the unified degenerate contract replaces upstream's crashes
  (NaN coordinate → NaN, infinite → Infinity, empty → `f64::MAX`, and a single-point
  trajectory grids to a one-cell path instead of raising `IndexError`); finite
  coordinates outside the geohash domain yield NaN instead of geohash2's silent clamp;
  and there is no `converted` parameter (upstream issue #15 has no counterpart).

#### Discrete Fréchet Accepts Spherical Distance
- `discret_frechet(t1, t2, "spherical")`, `Metric.discret_frechet(type_d="spherical")`
  and batch `pdist` / `cdist` with that metric now run the same DP over the same
  Haversine point-distance kernel every other spherical measure uses. The DP consumed
  only the pairwise point-distance matrix all along; the Euclidean-only restriction was
  an entry-point guard, removed here. Degenerate inputs (empty / one-point / NaN /
  Inf) behave exactly like the Euclidean branch.
- traj-dist has no spherical `discret_frechet` (it raises `ValueError`), so there is no
  upstream golden for this branch. Validation: kernel equals a manual DP over the
  great-circle matrix; on small equatorial extents the spherical value equals the
  Euclidean value scaled by the shared radius constant (R = 6378137.0, identical in
  both codebases); identical inputs are exactly 0 and the measure is symmetric.
  Continuous Fréchet remains Euclidean-only; EDwP gained its spherical branch in
  the section below.

#### EDwP Accepts Spherical Distance
- `edwp(t1, t2, dist_type="spherical")`, `Metric.edwp(type_d="spherical")` and batch
  `pdist` / `cdist` with that metric run every kernel of the DP — edge lengths,
  point-to-point scores and the point-to-segment projection — on great-circle geometry,
  in metres. The Rust API stays non-breaking: `edwp()` keeps its three-argument
  Euclidean form, and the new `edwp_with_distance_type(t1, t2, use_full_matrix,
  DistanceType)` carries the distance type. Python `edwp()` gained a trailing
  `dist_type="euclidean"` keyword, so existing two-argument calls are bit-identical.
- The spherical projection is a new kernel, `project_point_to_segment_spherical`
  (along/cross-track foot point on the great-circle arc). Its clamp semantics mirror
  the Euclidean `t < 0 || t > 1` rule (foot outside the arc snaps to the nearer
  endpoint; no snap band on either side), and its interior foot point uses the
  standard destination-point formula advancing along the arc's own bearing.
- traj-dist has no EDwP at all and TrajCL is Euclidean-only, so the branch has no
  external baseline. Validation: the kernel equals the published EDwP recurrence
  re-run as a manual reference DP over the spherical kernels (relative 1e-12); on
  sub-kilometre equatorial inputs the spherical value equals the Euclidean value
  scaled by the shared radius (R = 6378137.0) to a relative deviation of ~1e-8
  across 40 randomized pairs; identical inputs are exactly 0, the measure is
  symmetric, and the degenerate contract is branch-independent (empty side →
  `f64::MAX` with `matrix=None`; one-point side against a real trajectory →
  `f64::MAX` inside a matrix that is still built; all-duplicate side → real finite
  value; NaN → NaN; infinite → Infinity). `requires_euclidean` narrows to continuous
  Fréchet only.

### Fixed

#### ERP's Public Entries Now Delegate to the Shared DP Kernel
- `erp_standard` and `erp_compat_traj_dist` carried their own inline copy of the
  whole DP (full matrix and rolling branches), duplicating the
  `erp_*_with_distances` kernels that the Python binding's matrix entry points
  call - four implementations of one recurrence, two of which (the kernels)
  were dead code in a pure-Rust build. The warning was cosmetic under
  `cargo build` (and tolerated by the CI examples step) but the evcxr Jupyter
  kernel compiles the crate with warnings denied, so the Rust user guide could
  not add any new `use traj_dist_rs::...` after the first one. The public
  entries now only derive the gap-distance vectors from `g` and delegate to the
  shared kernels, which are therefore live in every build; the duplicated
  inline DP and the temporary `#[cfg(feature = "python-binding")]` gate are
  gone. A new unit test locks bit-for-bit equality between the two paths for
  both variants, both distance types and both matrix modes.
- The degenerate-input prologue (NaN → NaN, infinite → Infinity, empty →
  the algorithm's sentinel) moved into one shared helper,
  `base::dp_degenerate_guard`, called by every calculator-based DP entry point
  (DTW, LCSS, EDR, ERP, discrete Frechet). `cargo check` is warning-free on
  default, `parallel,progress`, and (via clippy `--all-targets`) the full
  feature set.

#### The 1.1.0 Entry Points Are Exported At The Crate Root
- `edwp_with_distance_type` and `sowd_grid` were only reachable through their
  modules; they now join the crate-root re-exports and `prelude` alongside the
  other single-pair entry points. Algorithm Coverage now states precisely what
  is re-exported (SOWD's cell-path helpers stay in `distance::sowd`), and the
  `traj_dist_rs` package docstring no longer calls discrete Fréchet and EDwP
  Euclidean-only.

### Performance

#### The 1.1.0 Benchmark Report Is Regenerated And Covers SOWD
- `mk_docs/docs/performance.md` and the benchmark figures are regenerated for
  `traj-dist-rs 1.1.0` with the default run (`K=50`, `WARMUP_RUNS=5`,
  `NUM_RUNS=10`). Headline: ~251x over traj-dist (Python), ~17.5x over
  traj-dist (Cython), parallel batch up to ~64.5x. Existing algorithms kept
  their 1.0.0 hot paths; per-row movement is host noise, so compare ratios
  within one report rather than absolute medians across reports.
- SOWD joins the single-pair comparison at its spherical-only `precision=7`
  setting: 0.0111 ms on Rust vs 1.9351 ms for traj-dist (Cython, 174.3x) and
  4.2867 ms for traj-dist (Python, 386.2x). The upstream Cython entry is
  `sowd_grid(..., converted=False)` (Python geohash rasterizer - shared by
  both traj-dist baselines - plus the Cython kernel); the Python baseline runs
  the pure-Python kernel over the same grid builder. Batch SOWD cannot be
  compared because upstream `pdist(metric="sowd_grid")` raises. Spherical
  discrete Frechet and spherical EDwP have no upstream counterpart and are
  listed as not compared.
- `scripts/benchmark/` now carries SOWD end to end: `algorithms_config.json`,
  `benchmark_traj_dist.py` (both traj-dist baselines), `benchmark_traj_dist_rs.py`
  (SOWD takes no distance type and is named `sowd` in the Python binding) and
  `analyze_benchmark_results.py` (label mapping, ordering, scope note).

### Documentation

#### The Rust ERP Matrix Path Was Documented Under a Name That No Longer Exists
- The "Rust entry points" table in Algorithm Coverage listed
  `erp_standard_with_distances` / `erp_compat_traj_dist_with_distances` as entry
  points. Those functions became crate-internal in the pre-1.0 public-surface
  cleanup, leaving the documented path uncallable while the real path went
  unadvertised: the precomputed-matrix ERP form is reachable today through the
  public API, as
  `erp_standard(&PrecomputedDistanceCalculator::with_extra_distances(matrix, n0,
  n1, Some(gt0), Some(gt1)), &g, use_full_matrix)` (likewise for the compat
  entry point) - the calculator carries the gap-distance vectors, the entry
  point emits the DP matrix via `DpResult`. Verified end to end. The table now
  spells out this call; there is no capability gap with the other algorithms'
  matrix forms, only a naming/ergonomics difference with the Python binding
  (which takes `g` directly and derives the two vectors in the binding layer).

#### FAQ and Migration Guide Join the Docs Site
- Two new pages. `FAQ & Recipes` (faq.md): measure selection (alignment-aware
  vs point-set, max- vs mean-family, discrete vs continuous Fréchet with the
  provable-lower-bound counterexample), coordinate guidance (spherical metres vs
  local projections, the Web-Mercator trap), trajectory preparation
  (split/resample/NaN policy), the clustering pipeline from condensed `pdist`
  output to `scipy.cluster.hierarchy`, scaling (provable bounding-box pruning vs
  approximate candidate recall, and why the DTW sum breaks the former), batch
  functions vs joblib, and performance caveats. `Migrating from traj-dist`
  (migrating_from_traj_dist.md): the docs-site edition of the published
  migration guide, brought current for 1.1.0 - the SOWD row is now a bit-identical
  call instead of "no equivalent yet", and EDwP / discrete Fréchet are flagged as
  accepting spherical where traj-dist does not.
- `llms.txt` ships inside every mike version directory; `robots.txt` lives in
  `mk_docs/docs/` (served per version) and `deploy-docs.yml` gained a step that
  syncs it onto the gh-pages root after `mike deploy`, because search engines
  only read `/traj-dist-rs/robots.txt` and mike cannot place files there. The
  root file points at `latest/sitemap.xml`.

#### The User-Guide Notebooks Cover SOWD And The 1.1.0 Distance Types
- `usage_for_python.ipynb` and `usage_for_rust.ipynb`: the algorithm list now
  includes Fréchet, EDwP and SOWD, the "each algorithm supports both" claim was
  replaced by the actual per-measure rule (only continuous Fréchet is
  Euclidean-only; SOWD is Spherical-only), and a SOWD section demonstrates the
  single-pair call, self-distance zero and the batch `Metric.sowd` shared
  lattice. Notebooks stay source-only: outputs are generated at docs build time.

#### Upstream Issue Audit Notes
- Audited `bguillouet/traj-dist` issues and pull requests against this codebase.
  The correctness reports are already fixed or covered here: spherical SSPD
  halved (#23), ERP cumulative border initialisation via `erp_standard` (#8),
  EDR paper base cases via `edr()` with the compat entry preserved (#18), the
  SOWD `converted`/buffer-dtype crash removed by the API shape (#15),
  multithreaded `cdist` (#6), and the install/import reports (#1-#5, #9-#12,
  #16, #20-#22, #28, #29) addressed by prebuilt wheels and a proper
  `pyproject.toml`/maturin build.
- Three documentation gaps it surfaced are filled. Known Limitations states
  that coordinates are strictly 2-D (#27 is a shared scope limit; the
  precomputed-matrix route covers high-dimensional DP measures) and explains
  the tslearn DTW difference (#7: tslearn returns `sqrt(sum of squared point
  distances)`; this library sums point distances); FAQ gained guidance on
  choosing `eps` for LCSS/EDR (#14).

#### The Degenerate-Input Contract States Its Carve-Outs
- No algorithm behavior changed. An external review found that the contract page's
  opening sentence ("Every algorithm follows one policy") and the NaN-dominates table row
  were worded universally, while `frechet` has always answered the empty-curve sentinel
  before examining the other curve — so `frechet(empty, traj_with_NaN)` returns
  `f64::MAX`, not `NaN`. The page now scopes the coordinate rules to the trajectory-pair
  entry points and lists the shape and matrix surfaces as explicit carve-outs.
- The page's matrix sentence was stale: it said a caller-supplied matrix is consumed
  verbatim and NaN propagates out, which has not been true on the Python side since
  rc.7's `check_distance_matrix` (rejects NaN, infinite, and negative cells by flat
  index; finite cells of any magnitude pass). It now separates the Python screening from
  the Rust `PrecomputedDistanceCalculator`, which still consumes its matrix verbatim.
- Added: longitude/latitude ranges are not validated, and for some out-of-range finite
  latitudes the rc.7 Haversine clamp turns the old `sqrt`-of-negative `NaN` into a finite
  distance — including exact `0` for some distinct coordinate pairs that mix an
  out-of-range latitude, e.g. `(lon=0, lat=80)` against `(lon=180, lat=100)` where the
  argument is `a ≈ -6.9e-18`; identical points always had `a = 0` and were never
  affected — the failure of that input moved from loud to quiet.
- The precedence is now pinned rather than implied: the `frechet` docstring says the
  empty-curve rule outranks the coordinate rules, and `test_frechet_too_short` plus
  `TestDegenerateShapes` assert `frechet(empty, NaN/Inf) == f64::MAX` on both sides.

---

## [1.0.0] - 2026-12-15

The version-number freeze that 1.0.0-rc.7 announced. Everything a caller can reach
is now what 1.x promises to keep: the ten measures, their Python and Rust signatures,
the `Metric` factories, `DpResult`, and the boundary policy the known-limitations page
documents. Additions stay open; changes to those names and answers do not. One
algorithm sits outside that surface on purpose - SOWD has never been implemented here,
is documented as missing, and would arrive as a 1.x addition rather than gate this
release.

### Added

#### CI Runs The Rust Gates That Only Lived In pre_build.sh
- A `Lint` job runs `cargo fmt --check` and `cargo clippy --features
  python-binding,parallel,progress --all-targets -- -D warnings` - the same two commands
  `scripts/pre_build.sh` runs - plus `ruff check` and `ruff format --check` over
  `python/`, `py_tests/`, `examples/python/` and `scripts/`. Until now those four only
  ever ran on whichever machine ran the script, so a push could arrive unformatted and
  unlinted with all four CI jobs green. ruff runs at the version `uv.lock` resolves
  (0.15.4) rather than a floating one: its formatter is not stable across minors, so a
  floating version could flag a checkout that `pre_build.sh` had just cleaned.

#### The Free-Threaded Wheels Are Tested By The Wheel Matrix
- `[tool.cibuildwheel] test-skip` no longer carries `cp3*t-*`. Those cells get an
  override instead: no extras, `pytest` as the only test dependency, and `pytest
  --noconftest py_tests/test_free_threaded.py -m "not timing"` as the command. That file
  is the one part of the suite needing nothing beyond numpy and pytest - the `test`
  extra pulls polars, polars ships no free-threaded wheel, and building its sdist inside
  a test container is unbounded on the emulated aarch64 job - and it is the file that
  tests what those wheels claim: importing the extension leaves the GIL off, and
  concurrent answers equal sequential ones. Four of the five cells now run it;
  `cp314t-macosx_x86_64` stays build-only like every other Intel macOS cell. Resolved
  against the pinned cibuildwheel 3.3.1: all five free-threaded identifiers build, and
  the four non-Intel ones resolve a test command that runs.
- The deselected test asserts a wall-clock speedup floor, and a `timing` marker records
  why it cannot run there. Pinned to 4 CPUs under a best-performance CPU profile, its
  workload reaches 3.2x - 3.7x on an idle host but 1.30x - 1.52x with six CPU-bound
  processes sharing those same CPUs, against a bar of 2.0x - and a wheel-matrix runner
  is four shared cores on hardware this release process does not choose. The CI job
  `Test free-threaded Python` keeps the test: a red bar there costs a re-run, where on
  the release path it would cost the publish.

### Changed

#### The Wheel Matrix Is Explicitly Capped At CPython 3.14
- `[tool.cibuildwheel] skip` now carries `cp315*`. Nothing is selected by it while the
  build workflow pins cibuildwheel 3.3.1, which does not list CPython 3.15 at all: the
  pattern exists so that bumping cibuildwheel cannot start building interpreters the
  rest of the toolchain refuses. Measured today: `uv venv --python 3.15` resolves to
  `3.15.0a6`, so 3.15 is still alpha, and building this crate against it fails in pyo3
  0.26 with `error: the configured Python interpreter version (3.15) is newer than
  PyO3's maximum supported version (3.14)`. Supporting 3.15 is therefore a pyo3
  0.26 -> 0.30 upgrade plus the `numpy`/`pyo3-stub-gen` bumps that come with it, to be
  done once 3.15 is final rather than into an unstable ABI

#### Development Status Is Production/Stable
- `pyproject.toml` moves `Development Status :: 4 - Beta` to `5 - Production/Stable`, in
  step with the version number. The other Beta in that file stays: `Programming Language
  :: Python :: Free Threading :: 2 - Beta` is not a statement about how mature this
  library is but about one hazard that does not belong to this library - a caller who
  passes `refcheck=False` and mutates the input mid-call can still abort the
  interpreter - and that hazard is unfixed in the latest release of the crate that owns
  it. Dropping the tier would advertise a guarantee we have measured against us.

#### The Rust Public Surface Is 32 Intended Items, Not 72
- Everything reachable through a `pub` path becomes a 1.x promise now. The crate exposed
  72 items; the 40 that were implementation detail have been pulled back. They leaked
  only because the modules are `pub mod`: the whole PyO3 `binding` layer (`PyDpResult`,
  `PyMetric`, the `*_with_matrix` wrappers, `TrajectoryRef`, ...),
  `base::{NonFiniteVerdict, nonfinite_value}`, `erp::*_with_distances`,
  `euclidean::{point_to_segment, point_to_trajectory}`,
  `spherical::point_to_path_cached`, `discret_frechet::discret_frechet_euclidean`, and
  helpers only unit tests called. They are now `pub(crate)` (or `#[cfg(test)]` where
  only tests use them); two dead functions, `euclidean_distance_traj` and
  `extract_coords`, are gone. `binding` is `pub(crate)` as well - the `stub_gen` binary
  is a separate crate and reaches it through one `#[doc(hidden)] pub fn
  __generate_stubs()` compiled only with `python-binding`.
- The 32 that stay are the root re-exports and `prelude`, the module paths the README
  and the Rust guide use, and the documented spherical cache helpers
  (`SphericalTrajectoryCache`, `great_circle_distance{,_cached}`). A Rust caller who
  reached into one of the removed items from 1.0.0-rc.8 has to use the public entry
  point instead; none of them appeared in the README or the guide.

### Performance

#### The Published Report Now Describes 1.0.0
- `mk_docs/docs/performance.md` was regenerated at this version, and README and the
  docs index now quote its medians: **~6.0x** over the Cython implementation, **~239x**
  over the pure-Python one, **8.0x** and **340x** on Euclidean, **3.6x** and **103x**
  on spherical, and up to **44.74x** on `pdist` and **32.92x** on `cdist` in parallel
  batch. The report this one replaces carried rc.6's numbers and read ~6.4x and ~232x.
- `src/` and `python/` carry no commits between v1.0.0-rc.8 and here, so every delta
  in these ratios is host state, not code. Four full runs on one day over the same
  seed-42 baseline bracket that state: two under a battery-saver CPU profile rounded to
  5.6x over Cython (207x and 203x over Python), two under best performance read 5.7x
  (222x) and 6.0x (239x). The published report is the last of these.
- The power profile is worth naming because it moves the baselines more than this
  library: switching profiles made absolute medians ~9% slower for the Rust kernels,
  ~18% slower for traj-dist (Cython) and ~27% slower for traj-dist (Python), so the
  ratios rise while every implementation gets slower - the pure-Python baseline is the
  most clock-sensitive of the three. Expect a few percent of drift per host, not just
  per release.
- One casualty of regenerating the page: the rc.7 note written by hand under the
  provenance stamp, explaining why that release shipped rc.6's numbers, does not
  survive it, since the page no longer describes rc.6. The measurements it referenced
  stay in the 1.0.0-rc.7 entry.

---

## [1.0.0-rc.8] - 2026-12-09

### Added

#### Wheels For CPython 3.14
- `[tool.cibuildwheel] skip` carried `cp314*` while `requires-python` said `>=3.10`: a
  3.14 user matched no wheel and fell back to compiling the crate from the sdist.
  `requires-python` is unchanged - it already claimed 3.14; the wheels caught up. The
  matrix went from 20 build identifiers to 25 without the free-threaded tier and 30
  with it: GIL CPython 3.10-3.14 over linux x86_64/aarch64, macOS x86_64/arm64 and
  Windows AMD64, plus `cp314t` in each of those five arch slots.
- Measured before claiming it, on CPython 3.14.4: cibuildwheel 3.3.1 - the version the
  build workflow pins - running in the same `manylinux_2_28_x86_64` image produces a
  repaired `cp314-cp314-manylinux_2_28_x86_64` wheel with no source change, and its own
  `test-command` reports `396 passed`: the 398-test suite minus the two
  `test_debug_metainfo.py` tests that command ignores. The `test` extra cibuildwheel
  installs still resolves on 3.14 - `polars<2` picks `polars-runtime-32 1.44.2`, a
  `cp310-abi3` wheel, so that pin is not a blocker.
- Removing `cp314*` also admits `cp314t-*`, and the bare tier was not shippable: that
  wheel builds and passes the contract checks on a `Py_GIL_DISABLED=1` interpreter, but
  importing it puts the GIL back on - `RuntimeWarning: The global interpreter lock (GIL)
  has been enabled to load module 'traj_dist_rs._lib', which has not declared that it
  can run safely without the GIL`. A wheel that silently undoes the point of its own
  tier is worse than no wheel, so the 5 free-threaded identifiers ship in this release
  only together with the declaration, the classifier and the tests described under
  "Free-Threaded Builds Ship".
- `Programming Language :: Python :: 3.14` joins the classifiers (checked against
  PyPI's live classifier list), the README's supported-version line names 3.14, and the
  TestPyPI install smoke matrix in `.github/workflows/test-release.yml` gains 3.14.
- `skip` also loses `pp*`: cibuildwheel 3.x moved PyPy behind its `enable` option, so
  the group was never on and the selector filtered nothing; it only printed
  `Invalid skip selector: 'pp*' ... This selector will have no effect` on every build.
  PyPy stays out of the matrix - the entry was decoration, not a filter.

#### Free-Threaded Concurrency Audit
- `py_tests/test_free_threaded.py`: 33 tests aimed at the surfaces a GIL-free
  interpreter would share with no lock between threads - both `#[pyclass]` types under
  concurrent reads, `DpResult.matrix` (every read clones), one `Metric` serving ten
  concurrent batch calls across all eight algorithms, concurrent `pickle` decoding of
  one payload, `show_progress=True` combined with `parallel=True`, and caller arrays
  that come back unchanged after 50 overlapping batch calls. Two gates decide what runs:
  `Py_GIL_DISABLED` for the build, `sys._is_gil_enabled()` for whether the GIL survived
  importing us. On the GIL builds CI uses, 22 run and 11 skip; on CPython 3.14.4t, all
  33 run, which before the declaration below needed `PYTHON_GIL=0`.
- `tests/thread_safety.rs`: 4 tests. Compile-time `Send + Sync` for `DpResult`,
  `Metric`, `DistanceAlgorithm` and `DistanceType` - the types behind the two
  `#[pyclass]` newtypes, which pyo3 already requires but never shows in a test run -
  plus scoped-thread `pdist` calls sharing one `&Metric`, asserting the distance vectors
  match the sequential run exactly.
- `scripts/benchmark/free_threaded_scaling.py`: 1/2/4/8-thread scaling for four workload
  shapes (a millisecond `dtw`, a microsecond `sspd`, a pure-Python control,
  `pdist(parallel=True)`), with the job count held fixed across worker counts and the
  best wall clock kept. Three runs of it on one 20-core machine are what turned that
  skip into a decision rather than a hunch: at 8 threads the free-threaded build without
  the declaration reached 0.93x-0.98x, while the same build with `PYTHON_GIL=0` reached
  3.17x-3.56x and the pure-Python control moved with it, which located the ceiling on
  the missing declaration rather than on the Rust code. `pdist(parallel=True)` is flat
  in every column, which is the check that the measurement means what it says.
- `mk_docs/docs/known_limitations.md` gains "Free-threaded Python": those numbers, what
  the declaration commits to, and the hazard that outlives it because the bindings read
  caller arrays in place. Both halves measured. A thread landing `traj[0, 0] = 12345.0`
  while `pdist` was in flight moved the answer from 327.29 to 12671.08, on a GIL build
  and a GIL-free one alike (both release the GIL to run Rayon), while `ndarray.resize`
  mid-call drew `ValueError` from numpy's refcount guard on 971,240 consecutive
  attempts. With that guard off (`refcheck=False`) the free-threaded run aborted inside
  rust-numpy 0.26's borrow bookkeeping and the GIL run could not interleave the resize
  at all. The table is keyed by buffer address plus a stride-derived key and looked up
  again on release, so a buffer that moved in between fires an `unwrap()` in a function
  that cannot unwind; a mutex guards the table, so what was missing was not a lock but
  the invariant the GIL supplied for free. `installation.md` points a free-threaded
  installer at that section.

#### Free-Threaded Builds Ship
- `src/lib.rs` declares `#[pymodule(gil_used = false)]`, `[tool.cibuildwheel] skip` lost
  `cp*t-*`, and the wheel metadata gained the classifier
  `Programming Language :: Python :: Free Threading :: 2 - Beta`. `cp314t` joins the
  matrix in all five arch slots (linux x86_64/aarch64, macOS x86_64/arm64, Windows
  AMD64): 30 build identifiers, verified with `--print-build-identifiers` on
  cibuildwheel 3.3.1. On a wheel built from this tree, importing on CPython 3.14.4t
  under the default policy leaves `sys._is_gil_enabled()` at `False` and prints nothing;
  the same interpreter without the declaration reports `True` and prints the
  RuntimeWarning naming `traj_dist_rs._lib`.
- The suite passes there with no interpreter override at all: 431 passed, nothing
  skipped. The same tree on a GIL build reports 420 passed and 11 skipped, because those
  11 need calls that overlap. Reproducing 431 costs one thing CI will not pay for:
  polars has to come from its sdist, which lands a 1.4 GiB runtime library on native
  x86_64.
- `.github/workflows/ci.yml` gains `Test free-threaded Python`: uv provisions a 3.14t
  interpreter, installs `-e .` with pytest and numpy and nothing else, and runs
  `py_tests/test_free_threaded.py --noconftest` - 33 tests, about a minute. Verified as
  written on a copy of the tree. `--noconftest` is not tidiness: the shared fixtures
  import polars at module level, and polars publishes no free-threaded wheel. A `cp*t`
  interpreter's compatible-tag list holds 455 `abi3t` entries and zero plain `abi3`
  ones, so none of the 220 `abi3` wheels that `polars-runtime-32` has published across
  its 30 versions installs there either.
- `[tool.cibuildwheel] test-skip = "cp3*t-*"` for that same dependency: the matrix
  builds the free-threaded wheels but does not run `test-command` for them, because
  installing the `test` extra in that container means compiling polars from its sdist,
  which is unbounded on the emulated aarch64 job. The macOS override repeats the
  selector rather than trusting inheritance, since that table already replaces the
  top-level `test-skip`.
- `mk_docs/docs/known_limitations.md` is rewritten for "supported, Beta"; its scaling
  table gains a shipped column: medians of six runs on the same 20-core machine, 3.98x
  (2.94-4.99) at 8 threads for `dtw` and 2.96x (2.76-3.22) for `sspd`, against the 0.98x
  and 0.93x of the same interpreter without the declaration. The pure-Python control
  medians 2.73x in the same session, which is why the claim here is "about 3x" rather
  than the second digit of any one row.
- Why Beta and not Stable is written up in `known_limitations.md`: the hazard that
  survives the declaration lives in rust-numpy's borrow bookkeeping and fires only when
  the caller turns off numpy's own refcount guard, which is one `refcheck=False` away
  from being somebody else's process.

### Changed

#### Packaging Metadata
- `package.homepage` is gone. It held the GitHub URL that `package.repository` already
  held - crates.io published both fields with the identical value for 1.0.0-rc.7 - and
  the cargo in the wheel build image reports
  `package.homepage is redundant with package.repository` on every build. `repository`
  and the docs.rs `documentation` stay, so no link is lost; the CI metadata check reads
  `repository`, not `homepage`. Nothing moved on the Python side either: maturin does
  not read `package.homepage`, and the rc.7 wheel's METADATA carries no `Home-page`
  field.

#### The Assertion That Asserted Nothing
- `SyncProgressRef` - the handle that lets the batch progress bar be reached from Rayon
  workers - now derives `Sync` instead of carrying `unsafe impl Sync for
  SyncProgressRef<'_>`. Its two payload variants borrow `indicatif::ProgressBar` and
  `Arc<AtomicU64>`, both already `Sync`, so the derive accepts the type today and would
  reject the day one of them stops being - which is the whole job the assertion was
  meant to do, and the hand-written version can only pass. Removing it changes no
  codegen; verified by compiling and running the suite with `--features
  parallel,progress`, the only configuration that builds that path.
- That verification step did not exist. The Rust CI job and `pre_build.sh` ran `cargo
  test` on default features, which exclude `parallel` and `progress`, so the threaded
  paths in `src/distance/batch.rs` were never executed there - clippy builds them at
  step 2, which catches type errors and nothing else. Both now also run `cargo test
  --features parallel,progress`.


---

## [1.0.0-rc.7] - 2026-12-08

Intended as the last release before the 1.0 API and version-number freeze: the breaking
changes are batched here so that 1.0.0 itself is additive, and if another one turns out to
be necessary it gets its own prerelease. Seven of them, and all seven are cases where the
old answer was not merely imprecise but a wrong value a caller could not distinguish from
a right one: a `NaN` for valid near-antipodal coordinates that each algorithm then
laundered into a *different* wrong answer, a non-zero distance between a trajectory and
itself, `0.0` ("identical") for input the entry point could not score at all. The
behaviour-neutral work underneath is two refactors, and both were accepted only against a
numerical baseline captured before the change.

### Added

#### Two Documentation Pages For Contracts That Lived Only In Source Comments
- `mk_docs/docs/known_limitations.md`: the degenerate-input contract as one table (NaN
  dominates, infinite coordinates, the `f64::MAX` sentinel and which algorithms answer
  on the `[0, 1]` scale instead, single-point trajectories, identical input), how to
  detect "not computable" in calling code, every numeric divergence from traj-dist and
  why, input rejection and resource limits, the conventions kept from the papers and the
  ones kept away from them (EDR's two conventions, strict `<` in the match predicate,
  unnormalised DTW cost), the continuous Frechet kernel, and numerical notes - the
  euclidean kernel's inherited `1e-5` snap band with its measured error decay, and the
  conditioning of the Haversine near the antipode. It ends with a self-check snippet
  that runs the assumptions a caller's own code tends to make; the snippet is extracted
  and executed, exit 0
- `mk_docs/docs/algorithm_coverage.md`: capability matrix by algorithm and distance
  type, which measures are Euclidean-only and what that costs, return types (`float` vs
  `DpResult`, and what the matrix field holds), relationship to traj-dist including SOWD
  not being implemented, migration notes for the API shape, hyperparameter units and
  ranges
- README and the docs index link both, and their contract rows now match this release
  (identical-input exactness, the near-antipode clamp, the sentinel)
- `python/traj_dist_rs/__init__.py`'s module docstring claimed `edwp` returns a float;
  it returns a `DpResult`. `_lib.pyi` regenerated from the current Rust doc comments, so
  the stubs state ERP's two default-gap behaviours, EDwP's sentinel, and Hausdorff on a
  one-point trajectory

#### 140 Tests Pinning The Contracts In This Release
- `py_tests/test_rc7_contract.py` (55 tests): one test per behaviour change in this
  release - the near-antipode clamp, degenerate shapes, `*_with_matrix` input
  validation, batch pre-flight and arbitrary iterables, the Frechet NaN threshold,
  `g=None` per entry point
- `py_tests/test_precision_envelope.py` (26 tests): identical input returns exact `0`
  across 10 measures x 6 coordinate scales (`1e-8` to `1e300`) x 2 distance types, plus
  pins for the inherited `1e-5` snap band, so softening that band later requires a
  CHANGELOG entry rather than passing as a cleanup
- `py_tests/test_c_order_contract.py` (59 tests): both zero-copy doors - the
  `*_with_matrix` distance matrix and the `(N, 2)` trajectory array - accept C order
  only and reject Fortran-ordered, transposed, broadcast and strided input with
  `ValueError`. Neither message had any test. The contract is worth pinning because the
  shorter-looking NumPy API (`is_contiguous()`, `PyReadonlyArray::as_slice`) also
  accepts Fortran order and would then read the buffer in memory order: the same call
  returns a plausible wrong number instead of raising. The file pins the other side of
  the line too - a `1xN` or `Nx1` array is C- *and* F-contiguous, so those shapes
  compute today

### Changed

#### Packaging
- Removed the `[[tool.uv.index]]` override that pointed `uv` at
  `mirrors.aliyun.com`. `pyproject.toml` is shipped inside the sdist, so the
  override steered every downstream build-from-source onto a third-party
  mirror. A per-machine `~/.config/uv/uv.toml` gives the same speed-up locally
  without leaking into the published artifacts
- Regenerated `uv.lock` against the default index for the same reason; the
  previous lock had ~2100 mirror URLs baked into it. `uv.lock` is excluded from
  both the sdist and the crates.io package, so this only affects CI and
  contributors

#### Documentation deployment
- Fixed the docs build, which had been failing since 2026-12-04 and left the
  published site without a `1.0.0-rc.6` entry while `latest`/`stable` still
  pointed at rc.5. `cargo install evcxr_jupyter` was unpinned, so it resolved to
  0.23.0 (released 2026-11-19), whose `ra_ap_*` 0.0.358 dependencies require
  rustc >= 1.98, while the workflow pinned `toolchain: 1.94.1`. The install is
  now `--version 0.23.0 --locked` and the toolchain is 1.98.0; `--locked` alone
  would not have helped because 0.23.0's own lock file pins the same `ra_ap_*`
- `deploy-docs.yml` gained `workflow_dispatch` inputs `source-ref` and `version`
  so a historical release can be rebuilt with the current workflow. Dispatching
  on a tag ref runs that tag's own copy of the file, which is how a broken build
  step used to be unrecoverable for an already-published version
- The evcxr cache key is now keyed on the evcxr version instead of the repo's
  `Cargo.lock`, which used to evict the compiled binary on every release
- `usage_for_rust.ipynb` called `Metric::new(...)` as if it returned a `Metric`
  in 10 places. `Metric::new` has returned `Result<Metric, TrajDistError>` since
  rc.6, so the Rust user guide could not be executed. It was never noticed
  because docs deployment had been failing at the evcxr step since the same
  release. Every call now unwraps, and `scripts/check_rust_notebook.py` flattens
  the notebook into a `cargo check` target so this class of drift fails in CI
  instead of at release time

#### Breaking Changes In This Release (summary)
- Near-antipodal spherical coordinates return a real distance instead of `NaN` (and
  instead of the four other wrong answers the algorithms produced from that `NaN`)
- `sspd(t, t)` and `hausdorff(t, t)` return exactly `0.0` where they used to return a
  rounding residual of `~1e-15` of the coordinate scale
- `*_with_matrix` entry points reject `NaN`, infinite and negative cells with
  `ValueError` instead of computing from them
- `edwp` returns the `f64::MAX` sentinel for pairs whose combined length is zero,
  where it returned `0.0` - the value this library uses for "identical"
- Spherical `hausdorff` returns the great-circle distance when the target has one
  point, where it returned the sentinel
- `erp_compat_traj_dist(g=None)` resolves the gap point to `(0, 0)` instead of the
  centroid of both trajectories (a numeric change on every call that relied on `None`)
- `is_frechet_distance_at_most` raises `ValueError` on a NaN `eps` instead of
  answering `False`
- The continuous Frechet decision procedure's contract for a NaN `eps` is the only one
  of these that has no migration path other than "pass a real threshold"; everything
  else has either a compatible entry point or an explicit argument. traj-dist has none
  of these fixes, so each one widens the intentional divergence recorded in
  `mk_docs/docs/known_limitations.md`

#### `erp_compat_traj_dist(g=None)` Resolves To `(0, 0)`
- Upstream traj-dist resolves `g = np.zeros(dim)` in all three places that handle it, so
  the centroid default silently broke the compatibility this entry point exists to
  provide: passing `g=None`, which is how traj-dist's `erp(g=None)` is spelled, got a
  different number from the same call in traj-dist. `g=None` now answers exactly what
  passing `g=[0, 0]` answers, verified equal bit for bit; the two differ whenever the
  centroid is not the origin, which is every real dataset
- `erp_standard(g=None)` keeps resolving to the centroid of both trajectories - the
  standard formulation's gap point is meant to be a representative location, and `(0,
  0)` is the Gulf of Guinea for any real dataset. `Metric.erp*` still requires `g` and
  rejects `None`

#### `pdist` / `cdist` Accept Any Iterable Of Trajectories
- Widening, not breaking: the generated stub advertises `typing.Sequence`, but the
  implementation required an actual `list`. A tuple, a generator or an object-dtype
  array passed type checking and then raised `TypeError: ... cannot be converted to
  'PyList'`

#### `sspd`'s Scratch Memory Is Now O(n x m)
- About `16 n m` bytes - one point-distance table per direction, roughly 1.6 GB for a
  `10 000 x 10 000` point pair. `hausdorff` has had this profile all along (one table
  plus an explicit transpose); `sspd` did not allocate before. That memory is what buys
  the speed under *Performance*, and no allocation budget covers it: the 4 GiB limit is
  for the DP table and the batch output only. Documented under "Input rejection and
  resource limits"

#### The One-Way `spd` Direction Is Documented Per Distance Type
- No behaviour change. The Euclidean branch averages `t1 -> t2`, the spherical branch
  `t2 -> t1` - mirror images, matching the reference implementation's `_g_spd`. `sspd`
  averages both directions, so nothing user-visible depends on it, but the doc comment
  stated one direction for both. Pinned by a unit test that recomputes both directions
  and asserts which one each branch implements, so a future refactor that unifies them
  has to say so

### Performance

#### `sspd` Reads Each Point Distance Once Instead Of Four Times
- The two directional means now share precomputed tables - the `n x m` point distances
  and the segment lengths of each trajectory - instead of building them per direction,
  in which shape every point pair was evaluated once per segment it belongs to and every
  segment length once per probe point. For spherical input the trig cache is also built
  once per trajectory rather than once per direction
- Measured (minimum of 15 interleaved rounds, one pinned core, three independent
  builds per side, order alternating within and across rounds; the timing columns are
  the spread across the three builds, the speedup column runs from the conservative
  reading - fastest old build over slowest new build - to the optimistic one; every
  build of the new shape beat every build of the old one at every size):

  | Pair (points) | Recomputed (ms) | Shared tables (ms) | Speedup |
  |---|---|---|---|
  | euclidean 400 × 400 | 5.2 – 5.7 | 3.8 – 4.1 | 1.25× – 1.52× |
  | euclidean 1 000 × 1 000 | 34.2 – 37.4 | 24.3 – 27.2 | 1.26× – 1.54× |
  | euclidean 2 000 × 2 000 | 142.8 – 151.0 | 101.8 – 113.7 | 1.26× – 1.48× |
  | spherical 200 × 200 | 22.5 – 27.2 | 17.3 – 19.6 | 1.15× – 1.57× |
  | spherical 800 × 600 | 274.6 – 323.9 | 226.4 – 241.6 | 1.14× – 1.43× |
  | spherical 2 000 × 2 000 | 2511.5 – 2736.5 | 1915.7 – 2060.1 | 1.22× – 1.43× |

- Output is unchanged bit for bit, and the shape was chosen for that reason: each
  direction gets its own table, built in the argument order its kernel names distances
  in, so no kernel is fed a value it would not have computed itself and `d(a, b)` is
  never traded for `d(b, a)`. Accepted against a 312-cell numerical baseline frozen
  before the change (312/312 identical) plus
  `test_sspd_matches_the_table_free_reference_bit_for_bit` (9 shapes x both distance
  types, against a table-free reference kept in the test module)
- Rejected: one table read transposed, the shape `hausdorff` uses. It agreed bit for
  bit with the recomputed mirror over 4 500 spherical measurements, including
  near-antipodal coordinates where `1 - a` is smallest and a last-bit difference is
  amplified most, but its speed difference sat inside the instrument's noise
- `sspd` and `hausdorff` now cost about the same for the same pair (within ~6% at 400
  × 400 and 1 000 × 1 000, both distance types): both read the same shape of table

#### The Published Performance Report Was Not Regenerated For This Release

- `mk_docs/docs/performance.md` still carries the 1.0.0-rc.6 measurement, and this
  release did change code inside what that report times: the shared tables above, plus
  the Haversine clamp and the segment-endpoint guard under *Fixed*. Its trajectories are
  6-19 points, where one Rust call costs 1-3 µs
- Re-measuring it was attempted and then rejected on measurement rather than on
  preference. The engine times one implementation after another in sequential blocks,
  and a fresh run moved the table by more than this release's code change. The row that
  moved most, EDR spherical, went `5.80x -> 2.69x` against a Cython baseline whose Rust
  side rc.7 does not touch at all; the Euclidean rows for `DTW`, `LCSS` and
  `DISCRET_FRECHET`, also untouched, came back `1.09-1.22x` "slower"; and the Cython
  baseline itself, an extension installed in February that rc.7 cannot reach, moved
  `0.65-2.14x` between two runs of identical code
- Both builds were then compared directly: the wheel built from the `v1.0.0-rc.6` tag
  against this tree, same engine, same input parquet, alternating whole rounds, one
  pinned core. At five rounds per side no cell separated; narrowed to the cells whose
  hot path did change (`sspd`, `hausdorff`, both distance types) plus two untouched
  controls, with 15 alternating rounds per side, still no cell separated - rounds of one
  and the same build spread from 2.3 to 4.9 µs for `dtw` spherical, which is wider than
  any gap between the builds
- The published averages therefore carry a resolution of roughly a factor of two at
  these sizes, and a replacement would too: the same run resampled once says `~232x /
  ~6.4x` becomes `~207x / ~6.1x` overall, `8.46x` becomes `8.85x` for Euclidean and
  `4.03x` becomes `2.87x` for spherical, and there is no way to tell from those numbers
  how much of that is the library. Regenerating the report before a tag would replace
  one draw with another and attribute the difference to rc.7
- The speedups above are claimed only where the instrument does resolve a difference:
  milliseconds per call, intervals that do not overlap, output identical bit for bit.
  Making the report able to see a 20% change is its own change - interleaving the
  implementations inside the timing loop, pinning, reporting a minimum with an interval
  instead of a median, and timing more than one trajectory size - and is not something
  to land between here and the tag

### Fixed

#### Near-Antipodal Spherical Coordinates No Longer Return `NaN`
- The Haversine argument is mathematically at most `1` but rounds to
  `1.0000000000000002` for ordinary in-range coordinates in the band `|lat| >= 80` with
  `delta-lon` near `180`, so `sqrt(1 - a)` produced `NaN` - for coordinates a caller had
  no way to suspect. That `NaN` was then turned into a *different* wrong answer per
  algorithm, because the DP `min`/`max` reductions return the non-NaN operand: for `A =
  [[0, -87.5], [0, -87.5]]` and `B = [[180, 87.5], [180, 87.5]]` (true distance = half
  the circumference) `dtw` returned `nan`, `hausdorff` returned `f64::MAX` (the
  *degenerate input* sentinel), `sspd` returned `inf`, and `lcss`/`edr` returned `1.0`
  (their saturated scale). `frechet` was unaffected (Euclidean only)
- The argument is now clamped to `[0, 1]` with `f64::clamp`, chosen over `min`/`max`
  precisely because those return the non-NaN operand and would launder a NaN coordinate
  into a finite distance: the crate-wide "NaN dominates" policy is preserved. `sspd` and
  `hausdorff` return `20037508.342789244`, `dtw` and `erp_standard` return
  `40075016.68557849` (accumulated cost over two cells, not a per-point distance)
- Clamping does not fix conditioning, and the page says so: as `a -> 1` an error `e`
  in the argument moves the distance by about `R*e/sqrt(1 - a)`, and below `1 - a ~
  1e-16` the answer saturates at `pi * R`. Measured against a closed form for the same
  geometry the worst deviation is `2` cm (`1e-9` relative); the exact antipode (`lat =
  ±90`, never affected by the bug) returns `pi * R` exactly
- traj-dist has the same unclamped formula, so this is a deliberate break with
  bug-for-bug parity

#### `sspd` And `hausdorff` Reported A Distance Between A Trajectory And Itself
- The euclidean point-to-segment kernel had no guard for a probe point that *is* one
  of the segment's endpoints. Its projection parameter is `dot / (seg_len * seg_len)`;
  for the segment's own end vertex that division rounds to `1.0 - 1 ulp` often enough to
  take the interior branch, whose perpendicular residual is `~1e-15` of the coordinate
  scale. On 400 random trajectories (2-6 points, scales `1e-8` / `1` / `1e8` / `1e155`)
  `sspd(t, t)` and `hausdorff(t, t)` were non-zero for **96 of 400**, reading out as
  `~1e140` at scale `1e155`. The eight DP-based measures were already exact 400/400
- The guard tests bit-equality, not proximity, so it changes nothing else: an on-path
  point that is not a vertex keeps the inherited `1e-5` snap band, and because `NaN !=
  NaN` the NaN-dominates policy cannot route through it. All ten measures are now exact
  for identical input at every scale tested (`1e-8` to `1e300`), so `== 0.0` is a valid
  identity test for every entry point
- Blast radius measured rather than assumed: a 312-cell baseline (52 pairs x 3
  algorithms x 2 distance types) came back 310/312 bit-identical, the 2 exceptions being
  exactly the euclidean `sspd` / `hausdorff` cells of the corpus's one identical pair;
  600 non-identical pairs (2.2M segment evaluations, including pairs sharing exact
  vertices) stayed bit-identical. Against traj-dist, which has no guard, the split over
  800 identical-input measurements moves from `328` both-exact-zero / `280`
  only-this-library-zero / `148` both-nonzero-bit-identical to `328` / `472` / `0`

#### `*_with_matrix` Entry Points Validate Their Cells
- A caller-supplied distance matrix, and the ERP gap-distance arrays, bypass the
  coordinate scan `TrajectoryCalculator` performs, which left these as the only public
  surface with no non-finite policy at all. The DP kernels reduce with `f64::min` /
  `f64::max`, so a `NaN` cell vanished and the call answered with something that looked
  meaningful: `discret_frechet_with_matrix` and `erp_compat_traj_dist_with_matrix`
  returned `0.0` - "identical trajectories" - for undefined input, and `dtw_with_matrix`
  accepted `-inf` and returned `-inf`
- A `NaN`, infinite or negative cell now raises `ValueError` naming the flat index.
  Coverage: 7 entry points, 11 checks (7 matrices plus the 2 gap arrays for each ERP
  variant)

#### `edwp` Answered "Identical" Where It Could Not Score
- Every EDwP DP score is normalised by the combined length of both trajectories, so
  when that sum is exactly `0.0` (single-point and/or all-duplicate-point inputs) the
  divisions yield `0/0` or a spurious `0.0` - and `0.0` is the value this library uses
  for "identical", so a caller comparing distances was told two different trajectories
  were the same. It now returns the exact `f64::MAX` sentinel with `matrix=None`, the
  same signal `sspd` uses for "segment-based measure with no segments". The guard sits
  in the public entry point so the full-matrix and rolling-array modes cannot drift
  apart; identical trajectories that do have a usable segment still return exactly `0.0`

#### Spherical `hausdorff` On A One-Point Trajectory Returned The Sentinel
- The directed loop walks segments of the target, so with `n0 == 1` it never ran and
  every point degenerated to `f64::MAX`; the Euclidean branch already handled the case
  in `point_to_trajectory`, so the two distance types now agree. `hausdorff([[0, 0]],
  [[1, 1]], "spherical")` returns `157425.5` m. Empty trajectories still short-circuit
  to the sentinel, and `sspd` keeps returning it for a one-point input because it needs
  a segment on each side
- The test that was supposed to catch this asserted `distance > 0`, which the sentinel
  satisfies; the shared assertion in `py_tests/test_framework.py` is now `> 0` *and* `!=
  f64::MAX`

#### `is_frechet_distance_at_most` Answered A NaN Threshold
- It returned `False`, indistinguishable from a real "not within `eps`" and
  inconsistent with `lcss` / `edr` / `Metric.*`, which reject non-finite `eps`. An
  uncertain comparison is not evidence that the distance exceeds the threshold, so a NaN
  `eps` now raises `ValueError`. Infinite and negative thresholds are still answered
  (`True` / `False`): those are well-formed questions

#### Batch Output Allocation Could Kill The Interpreter Instead Of Raising
- The batch result is the largest allocation a call makes and was the only one outside
  the DP allocation budget: `cdist` over two 100 000-trajectory collections asks for 75
  GiB and `pdist` over 200 000 trajectories for 149 GiB, and Rust's default allocator
  handler aborts, so the old failure mode was an uncatchable kill of the user's whole
  Python session mid-pipeline - `except Exception` cannot see it. Both now pre-flight
  the buffer and raise `ValueError` above `MAX_DP_MATRIX_BYTES`, before any trajectory
  is converted

#### The 1.0.0-rc.6 Entry Overstated Identical-Input Exactness
- rc.6 states "identical trajectories at scale 1e200 now return 0 for every
  algorithm". On 300 random trajectories per scale that parenthetical was not true of
  the release it describes: in rc.6 `sspd` and `hausdorff` returned a rounding residual
  instead of `0` for **71 of 300** trajectories at `1e200` (`1e155` / `1e250` / `1e300`:
  74 / 67 / 74), bounded by `2e-15` and `4.4e-15` of the coordinate scale. The other
  eight algorithms were exact 400/400 at every scale, and the rest of the rc.6 sentence
  stands - the hypot/scaled paths do turn what used to leak `NaN` or the sentinel into
  finite values. The claim was over-read from a single axis-aligned sample. This release
  makes the sentence true
- The residual was not reference parity either: over 800 identical-input measurements
  the Cython baseline returned a residual where this library returned exact `0` in
  **280** cases, and the reverse never happened. The endpoint branch is `t <= 1e-5 || t
  >= 1.0` here versus `u < 1e-5 || u > 1` upstream, so a point exactly at a segment's
  end landed on the endpoint branch (exactly `0`) here and on the interior branch
  (residual) there - the two libraries disagreed about which vertices of their own
  trajectories were exact

#### The Development Gate Linted None Of The Binding Code
- `Cargo.toml` has `default = []`, so `cargo clippy -- -D warnings` in
  `scripts/pre_build.sh` skipped every file under `src/binding/` plus the parallel and
  progress paths and reported success on code it had never looked at. It now lints the
  feature set the wheel ships (`--features python-binding,parallel,progress
  --all-targets`); the first run with the features on produced four errors
- `cargo test` stays on default features, and the comment says why with measured
  facts: linking the test harness against `libpython` works only from an activated venv
  (3.10, `Py_ENABLE_SHARED=1`, 111 tests pass), while from a shell without it pyo3 picks
  a 3.12 whose `libpython` sits outside the loader cache and the harness fails to load
  at run time - a failure that reads as a broken machine rather than a missing `PATH`
  entry

#### An Example Had Its Coordinates Swapped And Reported Success On Failure
- `examples/python/batch_computation.py` stored its geographic trajectories as
  `[latitude, longitude]`, but the spherical kernels read column 0 as longitude and
  column 1 as latitude. Both values fall inside the other's valid range, so the wrong
  order is accepted without a word and returns a plausible wrong distance: it inflated
  New York - Los Angeles to 4925 km where the correct order gives 3947.6 km, and New
  York - London to 8212 km vs 5553.7 km. The example is what users copy and what the
  docs site renders, so the order is fixed, commented with why it matters, and the
  expected magnitudes are printed next to the matrix
- The same script swallowed every metric failure - `except Exception: print("Error -
  ...")` followed by "All batch computations completed successfully!" and exit 0 -
  inside a build gate running under `set -e`. Failures are collected and the example
  exits 1, so a broken example stops the build instead of congratulating itself
- `py_tests/test_batch_performance.py` moved to
  `scripts/benchmark/benchmark_batch_quick.py`. Its functions are named `benchmark_*`,
  so pytest collected 0 tests from it, yet it was counted as coverage for "large dataset
  performance tests" and `cibuildwheel`'s `test-command` carried a dedicated `--ignore`
  for it. It prints timings, does no warm-up, takes no repeated samples and writes no
  parquet, which is what the benchmark directory's other scripts do, so it is now named
  and placed for what it is; the `--ignore` that then pointed at nothing is gone from
  `pyproject.toml`

#### The Documentation Site Was Rendering Rust That Does Not Compile
- The deploy job had been failing earlier than any of this, at the evcxr install step,
  since 2026-12-04 (see *Documentation deployment* above), so `usage_for_rust.ipynb` had
  not been executed since rc.5 and its breakage was invisible. `mkdocs-jupyter` runs the
  notebooks with `allow_errors: false`, so once evcxr could be installed the notebook
  became the next thing standing between the site and a deploy: it still used the
  pre-rc.6 `Metric::new` signature, and 10 call sites passed the `Result` straight into
  `pdist` / `cdist` (`E0308 expected &Metric, found &Result<Metric, ...>`)
- Unwrapping was not sufficient. 48 further top-level `let` bindings needed explicit
  types, because the evcxr kernel stores cross-cell variables and reports "Couldn't
  automatically determine type of variable" whenever rust-analyzer cannot name the type,
  true for the generic distance entry points and for `CoordSequence::get`, which returns
  `Self::Coord`. Two prose corrections: `cdist` returns a flattened row-major buffer,
  not a shaped matrix, and the metrics are built with `.unwrap()` for a stated reason
- The compile check that came with the CI fix above only proves the code compiles, which
  is less than the kernel needs: `cargo check` accepts a bare `let metric =
  Metric::new(..)` and the cell fails at docs-deploy time instead. It now also rejects a
  top-level `let` without a `: Type`, and a `_` inside one, since both leave the kernel
  with a type it cannot name. The 5 top-level bindings still bare (4 `Instant::now()`
  timers, 1 coordinate literal) are annotated as well, so the rule has no exception in
  the notebook
- No cell was skipped, deleted or commented out to make the build pass, and `mkdocs
  build --strict` now exits 0 without warnings

### Internal

#### The Python Bindings Gave Up Seven Hand-Rolled Zero-Copy Prologues
- The `shape -> C-order -> data` sequence that all seven `*_with_matrix` functions
  repeated is now one helper (`with_flat_cells`) that hands the cells to a closure using
  ndarray's safe `as_slice`. `unsafe {}` blocks under `src/binding/`: 9 → 2
- The two that remain are documented with the reason they cannot be removed:
  `PyReadonlyArray` ties every safe view to `&self`, so a `TrajectoryRef` that lives for
  `'a` cannot be built safely, and `CoordSequence::Coord = PointRef<'a>` needs a
  lifetime `Vec::as_flattened` refuses to give (that idea was tried and does not
  compile). The layout the remaining pointer arithmetic depends on is pinned by a const
  assertion
- Verified behaviour-neutral in the strictest sense the harnesses allow: a 311-case /
  994-value golden snapshot, a 67-case probe that records each input's exception type,
  exact message and float result, and the 312-cell numerical baseline are all
  byte-identical before and after
- One earlier internal claim was measured and dropped rather than kept: `sspd`'s
  Euclidean branch was first left table-free because a shared table measured 19-21%
  *slower*. That measurement was sequential and unpinned, and the same protocol put two
  builds with line-for-line identical Euclidean code 25% apart. Alternating the two
  sides within each round separated the effect cleanly at every size, in favour of
  sharing, so both branches share

---

## [1.0.0-rc.6] - 2026-12-01

### Added

#### traj-dist Compatible EDR as a First-Class Entry Point
- `edr_compat_traj_dist()` and `edr_compat_traj_dist_with_matrix()` Python functions,
  `Metric.edr_compat_traj_dist(eps, type_d=...)`, and the Rust-side
  `distance::edr::edr_compat_traj_dist` plus `DistanceAlgorithm::EDRCompatTrajDist { eps }`
  batch variant
- Dual-baseline EDR correctness suite: `edr()` is validated against new
  `py_tests/data/paper_samples/` (executable Definition 2 reference generated by
  `scripts/generate_paper_edr_samples.py`, whose point-distance kernels replicate
  the Rust kernels operation-by-operation so `eps`-boundary comparisons agree),
  while `edr_compat_traj_dist()` stays bit-exact against the traj-dist Cython samples
- EDR divergence tests across the two conventions (prefix removal 0.25 vs 0.0,
  `<=` vs `<` at `dist == eps`) in Rust integration tests and Python tests

#### Rust API Surface (final pre-1.0 pass)
- Root-crate re-exports (`traj_dist_rs::{Metric, DistanceAlgorithm, DistanceType,
  TrajDistError, DpResult, ...}`) and a `traj_dist_rs::prelude` module so the
  common types no longer require deep module paths
- `PARALLEL_ENABLED: bool` constant telling callers whether the crate was built
  with the `parallel` feature; passing `parallel=true` without it now emits a
  one-time stderr warning instead of silently running sequentially
- `DistanceAlgorithm::ERPCompatTrajDist { g }` batch variant with the matching
  Python factory `Metric.erp_compat_traj_dist(g, type_d=...)`, closing the last
  gap between the batch API and the single-pair entry points

### Changed

#### SSPD Spherical Semantics Fix
- `sspd()` with `type_d="spherical"` now returns the **mean** of the two directional
  spd-distances, consistently with the Euclidean branch, the algorithm docstrings,
  and the original SSPD definition (Besse et al. 2015, Definition 15)
  - Previous behavior returned the **sum** of the two directional distances, i.e.
    exactly 2x the mean convention; results are therefore halved in this release
  - This was a bug inherited from the original traj-dist library, where the
    geographical `_g_sspd` forgot the `/2` used by the Euclidean `_e_sspd`
    (see upstream bguillouet/traj-dist PR #23, closed unmerged; the upstream
    docstrings always described SSPD as the mean)
  - **Intentional divergence**: traj-dist-rs no longer reproduces this upstream bug;
    spherical SSPD values are 2x smaller than those from the unpatched traj-dist
  - Fixed at the root in our traj-dist fork (cydist `sspd.pyx` and pydist `sspd.py`)
    and regenerated the Cython correctness samples (`py_tests/data/cython_samples/`)
  - Added regression test `test_sspd_spherical_is_mean_of_directional_spd` asserting
    spherical SSPD equals the mean of the two directional spd values
  - Symmetry, boundary behaviors, and all other algorithms are unaffected

#### EDR Paper-Faithful Semantics (default convention switched)
- `edr()` / `edr_with_matrix()` / `Metric.edr()` now implement the paper definition
  (Chen et al., SIGMOD 2005, Definition 2): DP base case `pi[i][0] = i`,
  `pi[0][j] = j`, points match when the point distance is `<= eps`, and the raw
  edit count is normalized by `max(n, m)`
  - The previous behavior (inherited from traj-dist) zero-initialized the DP
    boundary, making it free to skip leading points of a trajectory, and matched
    points with a strict `<`
  - **Values may become larger after this change** because dropping leading points
    is no longer free: `edr([[0,0],[10,0],[11,0],[12,0]], [[10,0],[11,0],[12,0]],
    eps=0.5)` changes from `0.0` to `0.25`; at the `dist == eps` boundary the paper
    convention matches where the legacy convention did not
  - Migration: call `edr_compat_traj_dist()` / `edr_compat_traj_dist_with_matrix()` /
    `Metric.edr_compat_traj_dist()` to reproduce the previous traj-dist behavior
    bit-for-bit (zero-initialized boundary, strict `<`), mirroring the existing
    `erp_standard` / `erp_compat_traj_dist` design

#### Continuous Fréchet Exact Rewrite (no compat entry, on purpose)
- `frechet()` / `Metric.frechet()` / batch `pdist`/`cdist` with the Frechet metric now
  compute the continuous Fréchet distance exactly, via a two-layer design:
  - `is_frechet_distance_at_most(t1, t2, eps)` is an **exact decision procedure**:
    the directional Eiter-Mannila free-space propagation (cells entered through
    their left/bottom sides, exiting as the shadow of the entry interval inside
    the convex cell free region) — sound and complete, no approximating rules
  - `frechet()` bisects that predicate over double-precision `eps` until
    adjacent doubles meet and returns the accepting end: the smallest double
    the predicate accepts, within a few ulp (~1e-15 relative, either
    direction) of the true value
- Three defects in the previous kernel (inherited from traj-dist) are fixed:
  (1) incomplete free-space reachability rules, (2) decision procedure and
  output not mutually consistent, (3) no guarantee `d_cont <= d_discrete`
  - Counterexample: `[[0,0],[10,0]]` vs `[[0,0],[5,10],[10,0]]` returned
    `8.94427190999916` — below the provable lower bound `10.0`; it now returns
    `10.0` within a few ulp
- Why not critical-value enumeration: calibration disproved the assumed
  candidate family. The exact optimum can be a **two-link equilibrium**
  (e.g. `min over q on an edge of max(|v1-q|, |v2-q|)` for two vertices of the
  other curve) that vertex/edge element distances never produce; fixtures
  `fr_rand_12` (true value `10.732262478579123893`) and `fr_rand_13`
  (`12.236395180270713134`) exhibit exactly this. Enumerating all such events
  does not scale, so the kernel bisects the exact predicate instead. (The
  frog/refinement family — `frechetlib` — only realizes these events in the
  limit and overshoots both fixtures by ~4e-5/8e-5; see Conradi, van der Hoog,
  Rotenberg, arXiv:2512.07728)
- **Values will change systematically, usually upward.** Unlike EDR/ERP, no
  `frechet_compat_traj_dist()` is provided: the old numbers were errors, not an
  alternative convention worth pinning
- New public API: `is_frechet_distance_at_most(t1, t2, eps)` exposes the exact
  decision predicate as an independent certificate (accepts `frechet()`'s
  output, rejects values below the final bisection bracket)
- Numerical hardening (code review round, same release): the free-interval
  quadratic is solved in scale-normalized coordinates (offset, edge and `eps`
  divided by one power of two; roots are scaling-invariant), so its
  discriminant — whose true magnitude is ~L²·eps² — cannot overflow. Before
  this, the predicate wrongly **rejected** `eps = inf` and `eps >= ~1e154`
  (discriminant `+inf` was treated as an empty free set) and `frechet()`
  returned INFINITY for finite curves at coordinate magnitudes >= ~1e78.
  Endpoint bounds now use `hypot`, the bisection converges to adjacent
  doubles (the old `1e-12 * max(1, hi)` absolute floor left sub-unit curves
  with zero bisection iterations and 2x relative error), and the tangent
  clamp envelope tightened from 16x to 4x machine epsilon (the looser band
  fabricated contacts ~15 ulp below critical values). Pinned by unit tests:
  predicate at `eps ∈ {inf, 1e154, NaN, negative}`, `frechet` at coordinate
  scales `{1e77, 1e78, 1e100, 1e200}` and O(1e-13) curves
- Evidence: S-level property suite (`tests/frechet_properties.rs`: self-certification,
  continuous <= discrete, exact symmetry, near-parallel adversarial sweep, degenerate
  repeated-vertex sweep, mesh-sampler agreement) over 23 curve-pair fixtures vendored
  at `tests/fixtures/frechet/` (clean-checkout runnable), `tests/frechet_decision.rs`,
  and closed-form algebraic anchors pinned in unit tests — including both two-link
  equilibria, where the frog-refinement oracle `frechetlib` overshoots by ~4e-5/8e-5
  and is therefore kept only as a soft upper band (it is not exact)

#### Degenerate Input And Non-Finite Policy Unification
- All algorithms now share one degenerate-input policy (code review round):
  - **NaN coordinate -> `NaN`; infinite coordinate -> `INFINITY`** (NaN wins
    when both appear), for every algorithm including the DP family. The DP
    kernels previously returned algorithm-specific artifacts: `discret_frechet`
    returned `0` for NaN input, `hausdorff`/`edwp` returned `f64::MAX`,
    `lcss`/`edr` returned a meaningless `0.5` (all comparisons false).
    Implemented as a pre-scanned verdict on `TrajectoryCalculator`
    (`DistanceCalculator::nonfinite_short_circuit`); precomputed-matrix
    calculators are unaffected (raw coordinates not visible there)
  - **Empty trajectories -> exact `f64::MAX`** sentinel everywhere, except
    LCSS / EDR / EDR-compat, which yield `1.0` whenever no point pair lies
    within `eps` — the maximum of their normalised `[0, 1]` scale, matching the
    Cython baseline (unchanged behaviour, now documented)
  - **SSPD / EDwP with fewer than 2 points -> exact `f64::MAX`.** Before:
    SSPD averaged a directional `f64::MAX` with a finite one-sided value and
    leaked `f64::MAX/2` (8.988465674311579e307, not the sentinel); EDwP
    compared against unvalidated projections and returned `f64::MAX` or 0.5
    unpredictably
  - **Other algorithms with a 1-point vs n-point pair now return the exact
    degenerate distance** instead of a sentinel: DTW / discret Fréchet /
    Hausdorff / LCSS / EDR / ERP behave as the DP recurrence already produced
    (LCSS / EDR still yield `1.0` while the lone point matches nothing, and an
    exact value once `eps` is generous enough to match it),
    and `frechet` gained an explicit rule — the stationary endpoint must
    leash the whole curve, so the distance is the farthest vertex distance
    (`|p - curve(t)|` is convex along each edge). `is_frechet_distance_at_most`
    accepts one-point curves with the same rule; only empty curves raise
    `ValueError` in the Python binding
- Batch `pdist`/`cdist` inherit the policy through the same kernels

#### Benchmark Methodology (performance report regenerated)
- Continuous Fréchet is removed from the speedup comparison: the upstream
  traj-dist kernel computes a provably incorrect value (see above), so its
  runtime does not measure the same computation and a speedup against it is
  meaningless. The report now carries an explanatory exclusion note instead
- EDR and ERP are benchmarked on the Rust side via `edr_compat_traj_dist` /
  `erp_compat_traj_dist`, matching the convention the Cython baseline implements.
  These timings are for the compatibility variants only.
- All other algorithm comparisons are unaffected by rc.6 changes (the SSPD
  spherical semantics fix halves values but not runtimes)

#### Rust API Last-Call Breaking Changes
- `Metric::new` now returns `Result<Metric, TrajDistError>` and validates the
  algorithm/distance-type combination and hyperparameters at construction
  (`eps` finite and non-negative, `g` finite; Euclidean-only algorithms rejected
  for `Spherical`), instead of failing later or silently computing garbage
- `Metric::distance` now returns `Result<f64, TrajDistError>` with the same
  checks; batch hot paths use a private unchecked variant, so `pdist`/`cdist`
  throughput is unchanged
- `DistanceAlgorithm`, `TrajDistError`, `Metric`, and `DpResult` are
  `#[non_exhaustive]` so future variants/fields are non-breaking additions
- Blanket trait impls: `AsCoord for &T where T: AsCoord` and
  `CoordSequence for [T] / [T; N] / Vec<T> / &T where T: AsCoord`, replacing
  the handful of concrete impls that made generic code fail on `&[f64; 2]`
- `TrajDistError::InvalidParams` `Display` now includes the offending payload
- `Cargo.toml` declares `rust-version = "1.85"` (edition 2024 floor) and
  `[package.metadata.docs.rs]` metadata

#### Input Validation On All Python Entry Points
- `lcss` / `edr` / `edr_compat_traj_dist` (pair and with-matrix variants) reject
  negative, NaN, or infinite `eps` with `ValueError`; these values silently
  degenerated the DP (NaN disabled every match) instead of erroring
- `erp_standard` / `erp_compat_traj_dist` reject malformed gap points `g`
  (not exactly two finite coordinates) with `ValueError`; negative coordinates
  remain legal (plain coordinates, e.g. longitudes)
- `Metric` factory methods surface the Rust-side validation as `ValueError`

#### Python Development Toolchain: ruff Replaces black, isort and autoflake
- The Python half of `scripts/pre_build.sh` chained four cleaners (autoflake,
  black, isort, ruff check). black and isort disagree out of the box and neither
  was configured, so isort's wrapped-import style was undone by black on every
  run; isort ran last, so the tree was isort-clean but black-dirty - which is why
  `isort --check` passed while `black --check py_tests/` failed even on a pristine
  checkout. The script could not notice: it ran the formatters instead of checking
  them
- One tool covers all three now: `ruff check --fix` (lint, unused imports through
  F401, import sorting through the "I" rules) followed by `ruff format`
  (black-compatible layout). black, isort and autoflake leave the dev group and
  `uv.lock` drops them with mypy-extensions, pytokens and pyflakes, which nothing
  else needed. The script goes from 16 numbered steps to 13
- autoflake's removal of unused *local variables* is deliberately not reproduced.
  ruff diagnoses it as F841 but marks the fix unsafe, so `ruff check --fix` leaves
  the code alone, reports it and exits 1: pre_build stops with a diagnostic rather
  than silently rewriting source. Adding `extend-safe-fixes = ["F841"]` restores
  the old automation if that trade looks wrong
- Generated stubs stop fighting the formatter: `stub_gen` followed by `ruff format`
  is byte-idempotent, so a build no longer leaves
  `python/traj_dist_rs/_lib.pyi` modified the way black used to restyle it
- The relayout touched 11 Python files and was checked to leave every AST
  identical, so that commit's diff is layout only. `git blame` attributes the
  reformatted lines to it: `.git-blame-ignore-revs` would hide that, but the list
  has to be maintained and it only helps blame, so this repository does not carry
  one
- Cargo-side checks are untouched: `cargo fmt` and `cargo clippy -D warnings`

#### Published Package Contents Trimmed
- A new `[package] exclude` in `Cargo.toml` keeps development-only files out of the
  crate, and out of the Python source distribution too since maturin builds the
  sdist from the same file list: `py_tests/` (the Python test suite plus its 3.5 MB
  of Cython reference-answer parquet fixtures), `scripts/`, the static-site plumbing
  (`mk_docs/mkdocs.yml`, `mk_docs/gen_ref_pages.py`, `mk_docs/docs/overrides/`),
  `.github/`, `.devcontainer/`, `uv.lock`, `context7.json` and `.python-version`
- The crate goes from 188 files / 5.1 MiB (2.9 MiB compressed) to 96 files /
  0.9 MiB (about 190 KiB compressed); the sdist payload from 187 files / 5.08 MiB
  to 95 files / 0.91 MiB
- Kept on purpose: `src/`, `python/`, `tests/` with the vendored
  `tests/fixtures/frechet/*.npz` (cargo test reads them), `examples/`, `README.md`,
  `CHANGELOG.md`, `LICENSE`, `pyproject.toml`, and `mk_docs/docs/` because the
  shipped README links into those pages, so a tarball still resolves its own links
- The release path does not read the package and is unchanged: CI and cibuildwheel
  work from a git checkout, where the excluded paths exist, so
  `pytest {project}/py_tests` in the cibuildwheel test step still finds the suite

### Fixed

#### ERP Standard (rolling mode) Boundary Initialization
- Fixed an off-by-one in the column-0 cumulative boundary of the rolling-array
  implementation of `erp_standard`: the sum was assigned before being accumulated,
  making `C[i][0]` lag one row behind and systematically under-estimating results.
  The rolling and full-matrix modes now always agree (verified by a new regression
  test on a path that runs along the boundary)
- This bug affected the default Python API (`erp_standard` with the default
  `use_full_matrix=False`) and batch computation via `Metric.erp()` / `pdist()` /
  `cdist()`; sample data showed up to ~35% relative deviation. `erp_compat_traj_dist`
  (the traj-dist-compatible variant) is unaffected

#### Batch API Validation
- `Metric.discret_frechet(type_d="spherical")` now raises `ValueError` instead of
  silently running the DP over haversine distances, consistent with the single-pair
  API which already rejected spherical distance for this algorithm

#### Documentation Accuracy
- `DpResult.matrix` docstrings (dtw/lcss/edr/erp/discret_frechet/edwp) no longer
  claim a 2-D shape: the returned array is flat row-major
- Frechet docstrings no longer claim an "exact solution" or a guaranteed
  "<= Discrete Frechet" bound: the ported algorithm's critical-value set and
  free-space decision procedure are simplified relative to the exact
  Eiter-Mannila algorithm and may deviate in both directions
- Frechet short-trajectory note corrected: returns the `f64::MAX` sentinel,
  not `float('inf')`
- sspd binding docstring documents the mean semantics and the intentional
  divergence from unpatched traj-dist
- Private spherical directed-Hausdorff helper documented with its actual
  direction (it mirrors the reversed direction of the upstream `_g_directed_hausdorff`;
  symmetric results are unaffected)

#### Hostile-Input Hardening (no more interpreter aborts)
- `DpResult` unpickling decodes with a 1 TiB allocation limit and rejects
  trailing bytes: a hostile payload declaring an astronomically large matrix
  now raises `RuntimeError` instead of aborting the process inside the Rust
  allocator (SIGABRT, which is not catchable from Python)
- Python bindings pre-flight DP matrix allocations against a 4 GiB cap
  (`use_full_matrix=True` on huge pairs, and the point-pair matrices of
  `hausdorff`/`edwp`): oversized requests raise `ValueError` instead of
  OOM-aborting
- `erp_*_with_matrix` reject gap-distance arrays whose length mismatches the
  matrix shape with `ValueError`; previously the kernel indexed out of bounds
  and raised `PanicException`, a `BaseException` that slips past
  `except Exception`
- The non-TTY progress monitor thread is stopped in `ProgressTracker::drop`,
  so panics or early exits no longer leak a thread waking every 10 seconds

#### Huge-Coordinate Overflow Faithfullness
- Euclidean point/segment kernels keep the bit-exact `sqrt(dx*dx + dy*dy)`
  path for ordinary inputs and fall back to `hypot`/scaled projections when
  the squares overflow (|coordinate| above ~1.34e154): distances that are
  representable in `f64` are now returned finite and honest instead of
  leaking `NaN` or the `f64::MAX` sentinel through SSPD, Hausdorff, EDwP and
  the DP algorithms (e.g. identical trajectories at scale 1e200 now return
  0 for every algorithm)

#### Test Suite Honesty
- All "test data not found" and "module not installed" paths in `py_tests/`
  now raise `RuntimeError` instead of `pytest.skip`, per the project's
  fail-loud policy (a skip silently shrank the correctness net in CI)
- Deleted the orphaned `cython_samples/frechet_euclidean.parquet` (referenced
  by neither metainfo nor any test)
- Regenerated the paper-EDR **spherical** reference samples with a metre-scale
  eps grid (100 / 1000 / 5000 m, around the sample point-distance
  distribution): the legacy unit-sphere eps values (0.01-0.05) never
  discriminated at WGS84 radius, leaving the three spherical pins saturated
  and byte-identical across eps
- `test_edr_eps_parameter` / `test_lcss_eps_parameter` assert the new
  `ValueError` policy for degenerate eps instead of the old
  "negative eps returns 1.0" behavior

#### Documentation Accuracy (second pass)
- README / index performance claims now quote one measurement instead of three
  conflicting ones: the 1.0.0-rc.6 run (~6.4x average vs Cython, ~8.5x for
  Euclidean / ~4.0x for Spherical, ~232x vs Python). Stale figures removed: a
  "3-10x faster" line, a 220x / 6.5x summary table attributed to a K=1000 run
  (the benchmark metadata records 50 pairs, seed 42), and a batch table whose
  0.21x / 9.73x / 71.24x pdist peaks the current report does not contain. The
  rewritten batch tables cover Spherical as well as Euclidean, and every rate
  was copied from `performance.md`
- `traj_dist_rs.__init__` docstring: Discret Frechet is Euclidean-only, not
  "Euclidean & Spherical"; benchmark guide agrees (the Cython baseline only
  implements its Euclidean variant)
- Both user-guide notebooks now use the `[longitude, latitude]` convention
  consistently for spherical examples (the spherical-distance section
  previously fed `[lat, lon]` pairs, the reverse of the kernel and of the
  cache section in the same notebook); the Python guide showed 7 of the 11
  `Metric` factories and now lists the traj-dist compatible variants and the
  Euclidean-only algorithms too, with the touched cells executed against the
  built extension
- Added a "Degenerate and Non-Finite Inputs" policy section to the docs home,
  covering the rc.6 sentinel/NaN/Inf table and the `*_with_matrix` trust
  boundary
- Fixed all rustdoc warnings (unescaped `C[i][j]` math in discret_frechet
  docs parsed as intra-doc links; bare URL in EDwP docs)

#### Wheel Test Environment
- Pinned the `test` extra to `polars<2`. `polars 2.0.0` publishes a
  `polars-runtime-32` wheel with no usable compiled binary on glibc 2.17, so
  inside the cibuildwheel manylinux2014 test container polars loads without its
  Rust module (`Polars binary is missing!`); `from polars._plr import PyLazyFrame`
  then fails silently through `contextlib.suppress`, and every `read_parquet()`
  in `py_tests/conftest.py` dies with `NameError: name 'PyLazyFrame' is not
  defined`. Because the `test` extra had no upper bound, this broke Linux wheel
  builds with no source change on our side. Verified in
  `quay.io/pypa/manylinux2014_x86_64`: 1.35.2 and 1.38.1 load their runtime and
  read the committed samples, 2.0.0 does not
- Moved the macOS wheel job from `macos-14` to `macos-15`. GitHub retired the
  `macos-14` label, so the job was cancelled about a second after being queued
  with `The configuration 'macos-14-arm64-us-default' is not supported`; since
  the TestPyPI publish job depends on the wheel build, the retired label also
  blocked the whole release smoke test
- Moved the Linux wheel builds from manylinux2014 (glibc 2.17) to
  manylinux_2_28 (glibc 2.28). numpy no longer ships manylinux_2_17 wheels for
  cp312+: `numpy>=1.21.6` resolved to 2.5.5, whose only Linux wheels are
  manylinux_2_28, so the cp312 test install fell back to an sdist and failed on
  `NumPy requires GCC >= 10.3` (the manylinux2014 image ships gcc 10.2.1).
  cp311 was quietly compiling numpy from source for ~3 minutes, so the
  manylinux2014 tag was already a false compatibility claim for cp311/cp312.
  Supported platforms are now glibc >= 2.28 (RHEL/Alma 8+, Debian 10+,
  Ubuntu 18.10+). This reverts the rc.2 downgrade, which was correct when numpy
  still published 2.17 wheels but is no longer reachable

---

## [1.0.0-rc.5] - 2026-04-20

### Added

#### Batch Computation
- Added non-TTY environment support for progress display in `pdist()` and `cdist()`
  - Automatically falls back to periodic logging (every 10 seconds) when `stderr` is not attached to a terminal
  - Uses a lightweight background monitor thread and atomic counters for thread-safe progress tracking
  - Prevents log spam in CI/CD pipelines or redirected outputs while still providing computation status

### Fixed

#### Documentation Updates
- Fixed `pdist` and `cdist` doc comments in Rust source (`src/binding/batch.rs`) to include missing `show_progress` parameter documentation
- Regenerated Python stub file (`_lib.pyi`) to reflect the updated API documentation
- Updated `__init__.py` module docstring:
  - Added Frechet and EDwP to the supported algorithms list
  - Documented distance type support per algorithm (Euclidean & Spherical vs Euclidean only)
  - Added Batch Computation section describing `pdist`/`cdist` with parallel and progress bar support
  - Added usage examples for `frechet()`, `edwp()`, and batch computation with `Metric` API

---

## [1.0.0-rc.4] - 2026-04-19

### Added

#### New Algorithm: Frechet Distance (Continuous)
- Implemented continuous Fréchet distance algorithm in Rust (`src/distance/frechet.rs`)
  - Considers all continuous points along curve segments (unlike Discrete Fréchet which only considers vertices)
  - Uses binary search over critical values with a free-space decision procedure
  - Result is always ≤ the Discrete Fréchet distance for the same trajectories
  - Only supports Euclidean distance (by design, as the algorithm relies on circle-line intersections)
  - No Python implementation in upstream traj-dist (only Cython); no Haversine/Spherical support
  - Time complexity: O(n*m * log(n*m))
- Python bindings for Frechet (`src/binding/distance/frechet.rs`)
  - `traj_dist_rs.frechet(traj1, traj2)` returns `float`
  - Supports both list and NumPy array inputs
- Batch computation support via `Metric.frechet()` factory method
  - Works with `pdist()` and `cdist()` for batch distance computation

#### New Algorithm: EDwP (Edit Distance with Projections)
- Implemented EDwP algorithm in Rust (`src/distance/edwp.rs`)
  - Designed for trajectories with inconsistent sampling rates
  - Uses point-to-segment projections to handle different sampling densities
  - Only supports Euclidean distance (by design, as projections are geometry-dependent)
  - Supports both full DP matrix return and memory-optimized rolling array mode
- Python bindings for EDwP (`src/binding/distance/edwp.rs`)
  - `traj_dist_rs.edwp(traj1, traj2, use_full_matrix=False)` returns `DpResult`
  - Supports both list and NumPy array inputs
- Batch computation support via `Metric.edwp()` factory method

#### Examples & Scripts
- Added Frechet and EDwP to batch computation examples (`batch_computation.rs`, `batch_computation.py`)
- Added Rust examples execution to `pre_build.sh` (Step 14-15)
- Added Frechet to `benchmark_guide.md` supported algorithms list
  - Works with `pdist()` and `cdist()` for batch distance computation
- Python reference implementation from [TrajCL](https://github.com/changyanchuan/TrajCL) included in `scripts/benchmark/extra_algos/edwp.py` for validation

#### Progress Display for Batch Computation
- Added `show_progress` parameter to `pdist()` and `cdist()` (both Rust and Python APIs)
  - Displays a real-time progress bar during batch distance computation using `indicatif` crate
  - Progress bar is rendered to stderr to avoid interfering with stdout
  - Implemented at the Rust layer to preserve Rayon's parallel processing capability
  - Uses `ParallelProgressIterator` for thread-safe progress updates in parallel mode
  - Progress granularity: per distance pair for `pdist`, per row (`n_b` distances) for `cdist`
  - Progress bar format: `pdist [SSPD/euclidean]  ████████░░░░  45/100  [00:02:00<00:01:00, 22.5/s]`
  - Zero-overhead design: no `ProgressBar` created when `show_progress=false`
  - Conditional compilation via `progress` feature flag for zero dependency cost when disabled
  - Python binding uses `py.detach()` to release GIL, allowing Rust to freely parallelize and output progress
- Added `progress` feature flag in `Cargo.toml`
  - `progress = ["indicatif"]` — opt-in progress bar support
  - Automatically enabled by `python-binding` feature
- Added `Display` trait implementation for `Metric` type
  - Formats as `"AlgorithmName/distance_type"` (e.g., `"SSPD/euclidean"`)
  - Used in progress bar prefix for clear identification


#### Utility Functions
- Added `project_point_to_segment()` in `distance::euclidean` module
  - Projects a point onto a line segment, returning the closest point on the segment
  - Supports independent generic type parameters (`<C, D, E: AsCoord>`) for flexible usage with mixed coordinate types
  - Used by EDwP algorithm for point-to-segment projection calculations
- Added `point_to_segment_distance()` in `distance::euclidean` module
  - Simplified version without precomputed parameters, used by Frechet algorithm
  - Uses threshold `u <= 0.00001` matching the original traj-dist implementation
- Added `circle_line_intersection()` in `distance::euclidean` module
  - Computes intersection points between a circle and a line
  - Used by Frechet algorithm for free-space computation

### Changed

#### Dependencies
- Added `indicatif` (v0.17, with `rayon` feature) as optional dependency for progress bar display
- Added `progress` feature flag: `progress = ["indicatif"]`
- `python-binding` feature now automatically enables `progress`
- Updated `pyproject.toml` maturin features to include `"progress"`

#### API Changes
- `pdist()` and `cdist()` signatures updated with new `show_progress` parameter (default: `false`)
  - Rust: `pdist(trajectories, metric, parallel, show_progress)`
  - Python: `pdist(trajectories, metric, parallel=True, show_progress=False)`
- Replaced deprecated `py.allow_threads()` with `py.detach()` in Python bindings (PyO3 0.26+)


#### Code Quality
- EDwP projection logic uses shared `project_point_to_segment()` function instead of inline implementation
  - Eliminates code duplication across 4 projection sites (2 in full_matrix, 2 in rolling_array)
  - Ensures consistent projection behavior across the codebase

#### Documentation
- Updated `README.md` and `mk_docs/docs/index.md` algorithm compatibility list to include Frechet and EDwP
- Updated `src/lib.rs` module-level documentation to list all 9 supported algorithms including Frechet and EDwP
- Updated `examples/python/basic_distance.py` and `examples/basic_distance.rs` with Frechet usage examples
- Updated `mk_docs/docs/performance.md` Algorithms covered list to include FRECHET

#### Benchmark Scripts
- Added Frechet to `scripts/benchmark/algorithms_config.json`
- Added Frechet function mapping in `benchmark_traj_dist.py` (Cython: `tdist.c_frechet`) and `benchmark_traj_dist_rs.py`
- Added `FRECHET` to `ALGORITHM_ORDER` and `norm_algo()` in `analyze_benchmark_results.py`
- Added FRECHET to `render_scope()` Algorithms covered list in `analyze_benchmark_results.py`
- Fixed `plot_overview()` NaN annotation handling for algorithms with partial baseline coverage (Frechet has no Python impl, EDwP has no Cython impl)

### Testing

#### EDwP Test Coverage
- Rust unit tests: empty trajectories, single-point, identical, symmetry, matrix dimensions, matrix consistency
- Rust integration tests in `tests/algorithms.rs`, `tests/boundary_cases.rs`, `tests/matrix_return.rs`
- Python integration tests (`py_tests/test_edwp.py`) validated against Python reference implementation with 0 error margin
- EDwP test case generation script (`scripts/generate_edwp_test_cases.py`)

#### Frechet Test Coverage
- Cython test samples generated (`py_tests/data/cython_samples/frechet_euclidean.parquet`, 1225 trajectory pairs)
- Python integration tests (`py_tests/test_frechet.py`): accuracy validation, mathematical properties, boundary cases, batch computation
- Frechet test case generation added to `scripts/generate_all_test_cases.sh` and `scripts/generate_test_case.py`
- Test framework (`py_tests/test_framework.py`) updated with Frechet-specific handling (no `type_d` parameter, returns `float` directly)

---

## [1.0.0-rc.3] - 2026-03-30

### Added

#### Performance
- Added `SphericalTrajectoryCache` struct in `distance::spherical` module for precomputing per-trajectory spherical distance data
  - Precomputes longitude in radians (`lng_rad`), latitude in radians (`lat_rad`), and cosine of latitude (`cos_lat`) for each trajectory point
  - Eliminates redundant trigonometric calculations when computing many distances between the same trajectory pair
  - Reduces computation per distance call from 6 trig ops to 2 (only `sin(Δlat/2)` and `sin(Δlon/2)`)
- Added `great_circle_distance_cached()` inline function for cache-accelerated Haversine distance computation
- Added `point_to_path_cached()` for cache-accelerated point-to-segment distance used by SSPD and Hausdorff

#### Optimization
- `TrajectoryCalculator` now automatically creates `SphericalTrajectoryCache` for both trajectories when `DistanceType::Spherical` is selected
  - All 5 DP-based algorithms (DTW, LCSS, EDR, ERP, Discret Frechet) benefit automatically with no API changes
- SSPD and Hausdorff algorithms now use `SphericalTrajectoryCache` internally for spherical distance computation
- `precompute_distance_matrix()` in `distance::utils` now uses cache for spherical distance computation
- Optimized `great_circle_distance()` to use `x * x` multiplication instead of `powi(2)` for minor additional gains

#### API
- Re-exported `DistanceCalculator` trait from `traj_dist_rs::traits` module for convenient access
  - Trait definition remains in `traj_dist_rs::distance::base` (no breaking change)
  - Users can now import via `use traj_dist_rs::traits::DistanceCalculator`

#### Documentation
- Added "Performance Optimization: SphericalTrajectoryCache" section to `usage_for_rust.ipynb`
- Added "Core Traits and Types" section to `usage_for_rust.ipynb` covering all 5 key types:
  - `AsCoord` — coordinate representation trait with usage demo
  - `CoordSequence` — trajectory sequence trait with iteration demo
  - `DistanceCalculator` — DP algorithm interface, demonstrated via `TrajectoryCalculator` and `PrecomputedDistanceCalculator`
  - `TrajectoryCalculator` — on-the-fly distance computation with Euclidean/Spherical support
  - `PrecomputedDistanceCalculator` — zero-copy precomputed matrix lookup
- Added module-level documentation (`//!`) to previously undocumented modules:
  - `traj_dist_rs::err` — error types and categories
  - `traj_dist_rs::traits` — core traits overview with cross-references
  - `traj_dist_rs::distance::base` — DP algorithm architecture and usage example
  - `traj_dist_rs::distance::euclidean` — formula and function list
  - `traj_dist_rs::distance::spherical` — Haversine formula and coordinate format

### Changed

#### Performance Results
- Spherical distance average speedup vs Cython improved from ~3.1x to **~3.6x** (+16%)
- Individual algorithm improvements vs previous benchmark:
  - DTW (spherical): 2.97x → 3.40x (+14%)
  - SSPD (spherical): 1.72x → 2.25x (+31%)
  - Hausdorff (spherical): 2.41x → 2.91x (+21%)
  - LCSS (spherical): 2.68x → 3.00x (+12%)
  - EDR (spherical): 2.58x → 3.32x (+29%)
  - ERP (spherical): 6.30x → 6.77x (+7%)
- Batch `cdist` spherical (length=1000): 7.73x → **12.01x** (+55%) parallel speedup vs Cython
- Batch `pdist` spherical (length=1000): 10.38x → **17.81x** (+72%) parallel speedup vs Cython

#### Documentation
- Updated `README.md` Performance section with new benchmark numbers
- Fixed incorrect link in `README.md`
- Added visualization charts to `performance.md` and `README.md`
- Removed overly detailed benchmark data from `performance.md` to improve readability
- Streamlined performance documentation to focus on key results and visual summaries

---

## [1.0.0-rc.2] - 2026-03-17

### Added

#### Development Environment
- Added `.devcontainer` configuration for GitHub Codespaces and VS Code Remote - Containers
  - Dockerfile based on Ubuntu with pre-installed development tools
  - Rust toolchain (stable) with rustup
  - uv package manager for Python dependency management
  - Pre-configured VS Code extensions (rust-analyzer, Python, Ruff, Even Better TOML)
  - Automated environment setup with postCreateCommand

#### Documentation
- Added Google Search Console verification meta tag for SEO
  - Meta tag added to MkDocs main.html override template
  - Enables Google Search Console ownership verification

### Changed

#### Linux Wheel Compatibility
- Updated `build-wheels-reusable.yml` to use manylinux2014 image for Linux builds
  - Added `CIBW_MANYLINUX_X86_64_IMAGE: manylinux2014` for x86_64 builds
  - Added `CIBW_MANYLINUX_AARCH64_IMAGE: manylinux2014` for arm64 builds
  - Wheel packages downgraded from manylinux_2_28 to manylinux_2_17
  - Ensures compatibility with older Linux distributions (glibc 2.17+)
  - Supported distributions now include CentOS 7, RHEL 7, Ubuntu 14.04, and other older systems

---

## [1.0.0-rc.1] - 2026-03-15

### Changed

#### Version Update
- Updated version from 1.0.0-beta.5 to 1.0.0-rc.1 for release candidate
- Python package version updated from 1.0.0b5 to 1.0.0rc1
- Ready for RC release with all features tested and verified

---

## [1.0.0-beta.5] - 2026-03-09

### Fixed

#### Documentation
- Fixed incorrect section reference in CHANGELOG.md 1.0.0-beta.4 entry
  - Changed "Quick Start section" to "Installation section" to accurately reflect the documentation section where the fix was applied

---

## [1.0.0-beta.4] - 2026-03-09

### Fixed

#### Documentation
- Fixed incorrect rust version in README.md Installation section

#### Release Workflow
- Renamed GitHub Actions workflow file from `create-prerelease.yml` to `create-release.yml`
  - Updated workflow to support both pre-release and official release automation
  - Workflow automatically detects version type (alpha, beta, rc, or stable)
  - Creates appropriate GitHub Release with correct pre-release flag

---

## [1.0.0-beta.3] - 2026-03-05

### Fixed

#### Release Issues
- Fixed download wheels issue in create-prerelease.yml GitHub Action workflow
  - Corrected wheel download path and artifact handling
  - Ensures pre-release packages are correctly built and distributed

#### Version Number Standardization
- Standardized version number format across the codebase
  - `Cargo.toml`: Uses semantic versioning format `1.0.0-beta.3` (Rust convention)
  - `pyproject.toml`: Uses PEP 440 format `1.0.0b3` (Python convention)
  - `python/traj_dist_rs/__init__.py`: Uses PEP 440 format `1.0.0b3` (Python convention)
  - `CHANGELOG.md`: Uses semantic versioning format `1.0.0-beta.3` (documentation convention)
  - Ensures proper version recognition by pip and other Python tools

---

## [1.0.0-beta.2] - 2026-03-05

### Fixed

#### Release Issues
- Fixed crates.io publication failure caused by keyword length exceeding 20 characters limit
  - Changed keyword from "trajectory-similarity" (22 characters) to "similarity" (11 characters)
  - Ensures compliance with crates.io keyword length constraints

---

## [1.0.0-beta.1] - 2026-02-25

### Added

#### Cross-Platform Support
- Complete multi-platform wheel support for Linux, macOS, and Windows
- Linux: Support for glibc (manylinux) C library
  - x86_64 and aarch64 architectures
  - 8 wheels total (manylinux only)
- macOS: Support for Intel (x86_64) and Apple Silicon (arm64) architectures
  - 8 wheels total
- Windows: Support for AMD64 architecture
  - 4 wheels total
- Total: 21 distribution packages (20 wheels + 1 source)

#### Testing Infrastructure
- Added optional test dependencies via `[project.optional-dependencies.test]`
  - polars>=1.8.2 for efficient parquet file reading
  - pydantic>=2.12.5 for data validation
  - pytest>=8.3.5 for test framework
- Removed pyarrow dependency from test requirements
  - Replaced with polars for better performance and smaller dependency footprint
  - Simplified test environment setup
  - Reduced wheel build complexity

#### Comprehensive Testing
- Full pytest integration for all platform builds
- 164 test cases covering:
  - All distance algorithms (SSPD, DTW, Hausdorff, LCSS, EDR, ERP, Discret Frechet)
  - Both Euclidean and Spherical distance types
  - Batch computation (pdist, cdist)
  - Pickle serialization
  - Precomputed distance matrices
  - Boundary cases and error handling
- Automated testing in CI for all platforms
- Test data automatically copied to build environment

#### GitHub Actions CI/CD
- Multi-platform wheel building workflow
- Automated testing on Linux, macOS, and Windows
- Support for Python 3.10, 3.11, 3.12, 3.13
- Configured cibuildwheel for reliable cross-platform builds

#### MkDocs Documentation
- Integrated MkDocs for modern, lightweight static site generation
- Comprehensive documentation structure with:
  - API reference pages automatically generated from Python docstrings
  - User guides for Python and Rust APIs
  - Installation and quick start guides
  - Performance benchmark reports with detailed statistics
  - Migration guides for version upgrades
- Live preview support with `mkdocs serve` for local development
- Production builds with `mkdocs build` for static website deployment
- Custom theme configuration for polished, professional appearance
- Navigation structure optimized for easy content discovery

### Changed

#### Dependencies
- Removed pyarrow from test dependencies
  - Replaced with polars for parquet file reading in tests
  - Reduced build complexity and dependency size
  - Improved cross-platform compatibility
- Added optional test dependencies via `[project.optional-dependencies.test]`
  - Users can now install test dependencies with: `pip install traj-dist-rs[test]`
  - Cleaner separation between runtime and test dependencies
- Added optional documentation dependencies via `[project.optional-dependencies.docs]`
  - Users can now install documentation dependencies with: `pip install traj-dist-rs[docs]`
  - Enables local documentation preview and production builds with MkDocs

---

## [1.0.0-alpha.1] - 2026-02-12

### Added

#### Internationalization
- Complete internationalization of the entire codebase
  - All documentation translated to English
  - All source code comments translated to English
  - All scripts and configuration files updated to English

#### Batch Computation
- `pdist()` function for pairwise distance computation (compressed matrix)
- `cdist()` function for distance matrix computation (full matrix)
- Support for all 7 distance algorithms in batch mode
- Strategy Pattern implementation with `Distance<T>` trait
- Type-safe parameter binding via `DistanceAlgorithm` enum
- Zero-copy NumPy array support for Python bindings

#### Architecture Improvements
- **Batch Computation Design (2026-02-12)**: Simplified architecture by removing `Distance<T>` trait
  - Changed from Strategy Pattern with generic `Distance<T>` trait to direct `Metric` type
  - `Metric::distance` changed from trait implementation to ordinary method
  - Simplified `pdist` and `cdist` function signatures:
    - From: `pdist<T, D>(..., calculator: &D) where D: Distance<T>`
    - To: `pdist<T>(..., metric: &Metric)`
  - Benefits: Reduced code complexity, lower understanding cost, maintained extensibility
  - Adding new algorithms now only requires:
    1. Adding variant to `DistanceAlgorithm` enum
    2. Adding match branch in `Metric::distance()` method
    3. Adding factory method in Python binding `PyMetric`
- Rayon's global thread pool for efficient parallelization
- Zero-copy NumPy array support
- Zero-copy PrecomputedDistanceCalculator (2026-02-12)
  - Changed `PrecomputedDistanceCalculator` to use flat array `&[f64]` instead of `Vec<Vec<f64>>`
  - Added `seq1_len` and `seq2_len` parameters to track matrix dimensions
  - Updated `seq1_extra_dists` and `seq2_extra_dists` to use `Option<&[f64]>`
  - Implemented zero-copy NumPy integration for all `*_with_matrix` functions
  - Flat indexing: `distance_matrix[idx1 * seq2_len + idx2]`
  - Benefits: Zero-copy, better performance, cache efficiency, consistent API
  - Affected functions: `dtw_with_matrix`, `lcss_with_matrix`, `edr_with_matrix`, `discret_frechet_with_matrix`, `erp_compat_traj_dist_with_matrix`, `erp_standard_with_matrix`

#### Parallel Processing
- Rayon integration for automatic parallelization
- Global thread pool for efficient parallel execution

#### Pickle Serialization
- Binary serialization support for `DpResult` objects using bincode
- `__reduce__` method implementation in `PyDpResult` class
- Compatible with `joblib.Parallel` for parallel processing
- High-performance binary serialization (better than JSON/serde_json)

#### Metric API
- `Metric` class with factory methods for type-safe configuration
- `Metric.sspd(type_d="euclidean")`
- `Metric.dtw(type_d="euclidean")`
- `Metric.hausdorff(type_d="euclidean")`
- `Metric.discret_frechet(type_d="euclidean")`
- `Metric.lcss(eps=5.0, type_d="euclidean")`
- `Metric.edr(eps=5.0, type_d="euclidean")`
- `Metric.erp(g=[0.0, 0.0], type_d="euclidean")`

#### Examples
- Comprehensive examples directory (`examples/`)
- 4 Python examples demonstrating all APIs:
  - `basic_distance.py` - Basic distance calculation examples
  - `batch_computation.py` - Batch computation (pdist/cdist) examples
  - `parallel_processing.py` - Parallel processing with joblib examples
  - `metric_api.py` - Metric API examples
- 3 Rust examples demonstrating all APIs:
  - `basic_distance.rs` - Basic distance calculation examples
  - `batch_computation.rs` - Batch computation examples with Rayon
  - `precomputed_matrix.rs` - Multiple distance calculations examples
- All examples verified and tested with 0 warnings

#### Testing
- 7 pickle serialization test cases added
- 22 batch computation test cases added
- Total: 305 tests passing (141 Rust + 157 Python + 7 pickle)
- All examples verified and tested

### Changed

#### Dependencies
- Added `rayon` (v1.8) for parallel processing (optional)
- Added `num_cpus` (v1.16) for CPU core detection (optional)
- Added `strum` (v0.26) for enum parsing and serialization
- Added `strum_macros` (v0.26) for enum derive macros
- Added `bincode` (v2) for binary serialization (better performance than serde_json)
- Added `rand` (v0.8) for example code generation (dev-dependency)
- All dependencies now use semantic versioning (`^`) for better safety and compatibility

#### Features
- `parallel` feature added to enable Rayon-based parallel processing
- `pyproject.toml` updated to include `parallel` feature in build configuration

#### Code Quality
- Resolved all warnings (0 warnings in build process)
- `strum` integration eliminated ~50 lines of duplicate parsing code
- Improved type safety and error messages
- All examples pass clippy with 0 warnings

### Fixed

#### Critical Bugs

#### Python Stub Files
- Fixed Metric class import issue causing Pylance "unknown import symbol" errors
  - Removed `module = "traj_dist_rs"` from `#[pyclass]` attributes
  - All types now automatically exposed in `_lib` module
  - Pylance type hints work correctly
- Fixed type annotation inconsistency in trajectory parameters
  - Updated all 7 algorithm functions to support `typing.List[typing.List[float]] | numpy.ndarray`
  - Users can now pass numpy arrays without Pylance errors
- Fixed pdist and cdist type annotations for better compatibility
  - Changed from `List` to `Sequence` (covariant type)
  - User's `list[ndarray]` can match `Sequence[List[List[float]] | ndarray]`
- Fixed critical .gitignore bug (2026-02-12)
  - `_lib.pyi` stub file was excluded from built wheel packages due to overly broad `.gitignore` rules
  - Removed problematic rules: `python/traj_dist_rs/_lib.*` and `python/traj_dist_rs/_lib/`
  - Wheel packages now include `_lib.pyi` for proper IDE type hints
  - Verified with `unzip -l` after building with `uvx cibuildwheel`
  - Ensures all users installing from PyPI or wheel packages get proper IDE support

#### Code Quality
- Fixed `useless_conversion` clippy warning in `src/binding/mod.rs`
  - Removed unnecessary `.into()` call
- Fixed `multiple_bound_locations` clippy warnings in `src/distance/batch.rs`
- Fixed boolean comparison warnings in benchmark scripts

### Documentation

#### pdist/cdist Symmetry
- Updated pdist docstring to clarify symmetry assumption
  - Assumes `distance(A, B) == distance(B, A)`
  - All standard algorithms are symmetric
  - Only computes upper triangle (i < j)
- Updated cdist docstring to explain when to use pdist vs cdist
  - Use cdist for asymmetric distances
  - Use cdist for cross-collection computations
  - Use pdist for symmetric distances (saves memory)

#### Development Tools
- Enhanced `pre_build.sh` to cover examples and scripts directories
  - Code formatting for `examples/python/` and `scripts/`
  - Code linting for all Python directories
  - Running all Python examples for validation
- Added `--release` mode to `maturin develop` for better performance
  - Example execution time reduced by 15-20x
  - Overall pre_build.sh time significantly reduced

### Performance

#### Batch Computation Performance (DTW, 5 trajectories, varying lengths [10, 100, 1000])

**pdist Performance (Cython vs Rust)**:
- Euclidean distance:
  - Rust sequential: Average 13.11x speedup (range: 8.02x - 15.76x)
  - Rust parallel: Average 31.36x speedup (range: 0.14x - 83.41x)
- Spherical distance:
  - Rust sequential: Average 1.80x speedup (range: 1.18x - 2.12x)
  - Rust parallel: Average 5.59x speedup (range: 0.21x - 10.99x)

**cdist Performance (Cython vs Rust, 5×5)**:
- Euclidean distance:
  - Rust sequential: Average 15.42x speedup (range: 15.20x - 15.85x)
  - Rust parallel: Average 25.70x speedup (range: 1.00x - 60.97x)
- Spherical distance:
  - Rust sequential: Average 3.87x speedup (range: 1.94x - 7.34x)
  - Rust parallel: Average 5.49x speedup (range: 3.41x - 7.16x)

**Key Findings**:
- Euclidean distance shows significant speedup benefits from Rust implementation
- Spherical distance has smaller speedup ratios due to complex haversine calculations
- Parallel execution provides better performance for larger trajectory lengths (length=1000)
- Parallel overhead is significant for small trajectories (length=10)
- Parallel efficiency improves with trajectory length: best results at length=1000
- Proper warmup (1 run) significantly improves measurement accuracy

**Overall Performance (Single trajectory pairs, K=1000, WARMUP_RUNS=10, NUM_RUNS=50)**:
- **Rust vs Python**: ~80x average performance improvement
- **Rust vs Cython**: ~3x average performance improvement

**By Distance Type**:
- Euclidean: Rust ~10x faster than Cython, ~378x faster than Python
- Spherical: Rust ~3x faster than Cython, ~83x faster than Python

### Migration Guide

#### Batch Computation

```python
import traj_dist_rs
import numpy as np

# Create trajectories
trajectories = [np.array([[0.0, 0.0], [1.0, 1.0]]) for _ in range(10)]

# Create metric configuration
metric = traj_dist_rs.Metric.sspd(type_d="euclidean")

# Compute pairwise distances (compressed matrix)
distances = traj_dist_rs.pdist(trajectories, metric=metric)

# Compute full distance matrix
distances_matrix = traj_dist_rs.cdist(trajectories, trajectories, metric=metric)

# Parallel computation
distances_parallel = traj_dist_rs.pdist(trajectories, metric=metric, parallel=True)
```

#### Parallel Processing with joblib

```python
import traj_dist_rs
from joblib import Parallel, delayed

def compute_distance(traj1, traj2):
    return traj_dist_rs.dtw(traj1, traj2, "euclidean", use_full_matrix=False)

# Parallel computation
trajs = [[[i*0.1, i*0.2] for i in range(3)] for _ in range(10)]
results = Parallel(n_jobs=-1)(
    delayed(compute_distance)(t1, t2) for i, t1 in enumerate(trajs) for j, t2 in enumerate(trajs)
)
```

### Installation

```bash
pip install traj-dist-rs
```

### Quick Example

```python
import traj_dist_rs

traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

# Calculate DTW distance
result = traj_dist_rs.dtw(traj1, traj2, "euclidean", use_full_matrix=False)
print(f"DTW distance: {result.distance}")

# Batch computation
import numpy as np
trajectories = [np.array([[0.0, 0.0], [1.0, 1.0]]) for _ in range(10)]
metric = traj_dist_rs.Metric.sspd(type_d="euclidean")
distances = traj_dist_rs.pdist(trajectories, metric=metric, parallel=True)
print(f"Computed {len(distances)} distances")
```

### Acknowledgments

- Original [traj-dist](https://github.com/bguillouet/traj-dist) library for algorithm reference and validation
- [PyO3](https://github.com/PyO3/pyo3) for Python bindings
- [Rayon](https://github.com/rayon-rs/rayon) for parallel processing
- The Rust community for excellent tooling and libraries

---

## [0.1.0-alpha.1] - 2026-02-05

### Added

#### Core Features
- Initial release of traj-dist-rs, a high-performance Rust implementation of trajectory distance algorithms
- Python bindings via PyO3 for seamless integration with Python projects
- Native Rust API for high-performance applications
- Support for 7 distance algorithms:
  - SSPD (Symmetric Segment-Path Distance)
  - DTW (Dynamic Time Warping)
  - Discret Frechet
  - Hausdorff
  - LCSS (Longest Common Subsequence)
  - EDR (Edit Distance on Real sequence)
  - ERP (Edit distance with Real Penalty) - both standard and traj-dist compatible variants
- Support for two distance types:
  - Euclidean distance for 2D coordinates
  - Spherical (Haversine) distance for geographic coordinates

#### Advanced Features
- Matrix return for DP-based algorithms (DTW, LCSS, EDR, ERP, Discret Frechet)
- Precomputed distance matrix support for efficient batch computations
- Comprehensive error handling for invalid inputs (NaN, Infinity, negative epsilon, etc.)
- Full Python type hints for better IDE support and autocompletion
- Support for numpy arrays and Python lists as trajectory inputs

#### Testing & Validation
- 36 Rust integration tests covering:
  - Boundary cases (empty trajectories, single-point trajectories)
  - Error handling (NaN, Infinity, invalid parameters)
  - Matrix return verification
  - Algorithm correctness
- 111 Python integration tests across all algorithms and distance types
- User acceptance tests (17 Python tests, 15 Rust tests)
- All algorithms verified against original traj-dist implementation with < 1e-8 error margin

#### Performance
- **~73x faster** than original Python implementation
- **~2.7x faster** than Cython implementation on average
- **~389x faster** than Python for Euclidean distance (up to 595x for DTW)
- **~76x faster** than Python for Spherical distance
- **~10x faster** than Cython for Euclidean distance (up to 16x for SSPD)

#### Build & Distribution
- Python 3.10, 3.11, 3.12, and 3.13 wheel packages for Linux
- PyO3 bindings with automatic type stub generation
- cibuildwheel configuration for multi-platform builds
- Pre-build script for automated testing and code quality checks

#### Documentation
- Comprehensive API documentation (Python and Rust)
- Installation guide with multiple methods
- Usage examples for both Python and Rust
- Algorithm documentation with mathematical details
- Performance benchmark report with detailed statistics
- User guides for Python and Rust developers

### Changed

#### Improvements
- Upgraded precision from float to double for spherical distance calculations (compared to original traj-dist)
- Enhanced error handling with descriptive error messages
- Optimized memory usage for large trajectory datasets

### Known Limitations

- Discret Frechet algorithm only supports Euclidean distance, not Spherical
- Frechet and SOWD algorithms are only available in Rust API (not exposed to Python)
- Batch distance calculation functions (cdist/pdist) are not yet implemented
- Currently only Linux wheels are available (Windows and macOS coming soon)

### Planned Features (Future Releases)

- [ ] Expose Frechet algorithm to Python
- [ ] Expose SOWD algorithm to Python
- [ ] Implement batch distance calculation (cdist/pdist)
- [ ] Windows and macOS wheel packages
- [ ] Parallel computation support
- [ ] SIMD optimizations for distance calculations
- [ ] Additional distance metrics
- [ ] Jupyter notebook tutorials
- [ ] Performance optimizations for specific use cases

### Performance Details

#### Algorithm Performance (Median Values, Euclidean Distance)

| Algorithm | Rust vs Python | Rust vs Cython |
|-----------|----------------|----------------|
| SSPD | 345.70x | 16.13x |
| DTW | 594.74x | 8.53x |
| Discret Frechet | 554.07x | 6.52x |
| Hausdorff | 320.79x | 14.07x |
| LCSS | 381.35x | 6.56x |
| EDR | 339.62x | 6.06x |
| ERP | 187.20x | 12.03x |

*For detailed performance analysis, see [mk_docs/docs/performance.md](mk_docs/docs/performance.md)*

### Installation

```bash
pip install traj-dist-rs
```

### Quick Example

```python
import traj_dist_rs

traj1 = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]
traj2 = [[0.1, 0.1], [1.1, 1.1], [2.1, 2.1]]

# Calculate DTW distance
result = traj_dist_rs.dtw(traj1, traj2, type_d="euclidean", use_full_matrix=False)
print(f"DTW distance: {result.distance}")
```

### Acknowledgments

- Original [traj-dist](https://github.com/bguillouet/traj-dist) library for algorithm reference and validation
- [PyO3](https://github.com/PyO3/pyo3) for Python bindings
- The Rust community for excellent tooling and libraries

---

[Unreleased]: https://github.com/Davidham3/traj-dist-rs/compare/v2.1.0...HEAD
[2.1.0]: https://github.com/Davidham3/traj-dist-rs/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/Davidham3/traj-dist-rs/compare/v1.3.0...v2.0.0
[1.3.0]: https://github.com/Davidham3/traj-dist-rs/compare/v1.2.1...v1.3.0
[1.2.1]: https://github.com/Davidham3/traj-dist-rs/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/Davidham3/traj-dist-rs/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/Davidham3/traj-dist-rs/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/Davidham3/traj-dist-rs/compare/v1.0.0-rc.8...v1.0.0
[1.0.0-rc.8]: https://github.com/Davidham3/traj-dist-rs/compare/v1.0.0-rc.7...v1.0.0-rc.8
[1.0.0-rc.7]: https://github.com/Davidham3/traj-dist-rs/compare/v1.0.0-rc.6...v1.0.0-rc.7
[1.0.0-rc.6]: https://github.com/Davidham3/traj-dist-rs/compare/v1.0.0-rc.5...v1.0.0-rc.6
[1.0.0-rc.5]: https://github.com/Davidham3/traj-dist-rs/compare/v1.0.0-rc.4...v1.0.0-rc.5
[1.0.0-rc.4]: https://github.com/Davidham3/traj-dist-rs/compare/v1.0.0-rc.3...v1.0.0-rc.4
[1.0.0-rc.3]: https://github.com/Davidham3/traj-dist-rs/releases/tag/v1.0.0-rc.3
[1.0.0-rc.2]: https://github.com/Davidham3/traj-dist-rs/releases/tag/v1.0.0-rc.2
[1.0.0-rc.1]: https://github.com/Davidham3/traj-dist-rs/releases/tag/v1.0.0-rc.1
[1.0.0-beta.5]: https://github.com/Davidham3/traj-dist-rs/releases/tag/v1.0.0-beta.5
[1.0.0-beta.4]: https://github.com/Davidham3/traj-dist-rs/releases/tag/v1.0.0-beta.4
[1.0.0-beta.3]: https://github.com/Davidham3/traj-dist-rs/releases/tag/v1.0.0-beta.3
[1.0.0-beta.2]: https://github.com/Davidham3/traj-dist-rs/releases/tag/v1.0.0-beta.2
[1.0.0-beta.1]: https://github.com/Davidham3/traj-dist-rs/releases/tag/v1.0.0-beta.1
[1.0.0-alpha.1]: https://github.com/Davidham3/traj-dist-rs/releases/tag/v1.0.0-alpha.1
[0.1.0-alpha.1]: https://github.com/Davidham3/traj-dist-rs/releases/tag/v0.1.0-alpha.1
