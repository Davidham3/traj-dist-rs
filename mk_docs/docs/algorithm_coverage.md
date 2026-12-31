# Algorithm Coverage

## Capability matrix

The names below are direct calls and Python `Metric` factories. All are available through Rust `Metric` and the three batch APIs (`pdist`, `cdist`, `rowwise`). Each row describes the returned **scalar**. See [Known Limitations](known_limitations.md) for validation and numerical limits.

| Measure | Geometry | Parameters and output | Definition or library convention |
|---|---|---|---|
| `sspd` | Euclidean, spherical | Distance units | Besse et al.'s Symmetrized Segment-Path Distance: mean of the two directed mean vertex-to-path distances. Every vertex is compared with the opposite polyline. |
| `dtw` | Euclidean, spherical | Sum in distance units | Dynamic Time Warping: minimum accumulated vertex-link cost over monotone alignments; no length normalization or window. |
| `hausdorff` | Euclidean, spherical | Distance units | Maximum of both directed maximum vertex-to-polyline distances; not the continuous Hausdorff distance over all points of both polylines. |
| `lcss` | Euclidean, spherical | `eps` in distance units; `1 - LCS / min(n,m)`, in `[0,1]` | Longest Common Subsequence with radial point distance **`<= eps`**, including zero. No temporal window. |
| `edr` | Euclidean, spherical | `eps` in coordinate units (planar) or metres (spherical); raw edit count | Chen et al., SIGMOD 2005, Definitions 1–2: planar **both** axis differences `<= eps`. Spherical extension uses Haversine `<= eps`. Prefix borders are edit counts; no normalization. |
| `edr_compat_traj_dist` | Euclidean, spherical | `eps` in distance units; normalized `[0,1]` | Upstream-style strict scalar distance `< eps`, zero prefix borders, and division by `max(n,m)`. Not an alias for 1.x standard EDR. |
| `erp` | Euclidean, spherical | Explicit gap coordinate `g`; unnormalized distance cost | Standard Edit Distance with Real Penalty (Chen & Ng, VLDB 2004): gap penalties are point-to-`g` distances, prefix borders are cumulative. |
| `erp_compat_traj_dist` | Euclidean, spherical | Explicit gap coordinate `g`; unnormalized distance cost | Upstream convention: initialization uses whole-trajectory gap totals on the corresponding borders instead of cumulative prefixes. |
| `discrete_frechet` | Euclidean, spherical | Distance units | Eiter–Mannila-style discrete Fréchet: minimize the largest vertex-link cost on a monotone coupling. |
| `frechet` | Euclidean only | Distance units; optional decision threshold in coordinate units | Continuous Fréchet of polygonal curves with monotone traversal (Alt–Godau free-space formulation). The implementation searches in floating-point; the public threshold operation has a separate [precision contract](known_limitations.md#the-continuous-frechet-kernel). |
| `edwp` | Euclidean, spherical | Unnormalized distance cost | Edit Distance with Projections: projection insertion and length-weighted replacement; spherical is this library's great-circle extension. Exact row/column score ties use a deterministic trajectory order (length, then coordinate sequence) so swapping inputs keeps the same score. Both stationary sides return the point separation. |
| `sowd` | Spherical only | Geohash `precision` in `1..=12` (Python default 7); cell-index units | Grid SOWD: mean nearest-cell Euclidean distance in index space, averaged over both directions. A revisited cell contributes again. |

## Distance models and coordinate assumptions

Euclidean inputs are planar `[x, y]` in a common coordinate system; a point distance has the same unit as the coordinates. Spherical inputs are `[longitude, latitude]` in degrees. Haversine point distances and great-circle projections use radius `6_378_137 m`, not an ellipsoidal geodesic. Discrete scores and SOWD have the separate units shown above. `g` is a coordinate, not a penalty or a distance. See [the input contract](known_limitations.md) for valid ranges and minimum lengths.

## Return types

SSPD, Hausdorff, continuous Fréchet and SOWD return scalar distances. The threshold call `is_frechet_distance_at_most` returns a Boolean on success. All other direct distance calls return `DpResult` with `distance` and an optional flat, row-major **DP table**, not the input costs. With lengths `n,m`:

| Measure | Shape when requested | What the table stores |
|---|---|---|
| DTW, discrete Fréchet | `(n+1, m+1)` | Accumulated cost / maximum link of an optimal coupling, respectively |
| LCSS | `(n+1, m+1)` | Match counts, not the normalized distance |
| EDR, EDR compat | `(n+1, m+1)` | Edit costs before normalization; only standard's last cell is the reported raw count |
| ERP, ERP compat | `(n+1, m+1)` | Edit costs including explicit gap penalties |
| EDwP | `(n, m)` | Projection-edit costs; `matrix` is absent when both trajectories are stationary |

Rust requests the table via `DpOutput::WithMatrix`; Python uses `use_full_matrix=True`. DTW, discrete Fréchet, LCSS, both EDR variants and both ERP variants can instead consume supplied costs (`*_from_cost_matrix` in Rust, `*_with_matrix` in Python). These calls have **no geometry selector**; they validate and use supplied scalar costs. For standard EDR use `max(abs(dx), abs(dy))` to reproduce planar matching or Haversine metres to reproduce spherical matching, not Euclidean norm for planar parity. Both ERP variants also take the two vectors of point-to-gap distances. See the [upgrade examples](migrating_from_1_x.md#replace-calculators-with-coordinate-or-borrowed-cost-calls).

## SOWD: what it measures and where it diverges

SOWD rasterizes trajectories onto a geohash-aligned lattice built from their extents. Configure `SowdLatticeScope` with Rust `Metric::sowd` or use Python `Metric.sowd(precision=7, *, lattice_scope="auto")` with `"auto"`, `"shared"` or `"per_pair"`.

| Entry point | `Auto` (default) | `Shared` | `PerPair` |
|---|---|---|---|
| Standalone `sowd` / single-pair Rust `Metric::distance` | Pair's joint lattice | Same pair lattice | Same pair lattice |
| `pdist` | One lattice for the collection | Same shared lattice | One lattice per `i < j` pair |
| `cdist` | One lattice across both collections | Same shared lattice | One lattice per output cell |
| `rowwise` | One lattice across both collections | Same shared lattice, independent of chunks | One lattice per aligned pair |

Standalone `sowd` takes no scope option. Extents affect the grid walk, so `PerPair` matches standalone SOWD but may differ from `Shared`. With the same inputs and shared lattice, `rowwise` matches the diagonal of `cdist`. Cell-index units depend on the lattice and precision; do not compare across precisions or interpret them as metres. Single-point paths are allowed. There is no public directional OWD, manual grid reuse, or preconverted-cell interface. See [SOWD limits](known_limitations.md#comparing-sowd-lattice-scores).

Rasterization uses half-open cell membership: a vertex exactly on an internal grid line belongs to the lower cell on each axis, and each segment starts from its own endpoint's cell. The traversal walks from the start cell to the end cell in 4-connected steps, advancing only toward the endpoint on each axis, so its length is `1 + |dx| + |dy|` cells. For a canonical increasing-longitude direction, a corner crossing advances X then Y on positive slopes and Y then X on negative slopes; a robust orientation predicate with exact fallback distinguishes exact collinear corners from near-corner crossings, and reversing the segment reverses the path exactly. Consecutive duplicate points contribute no segment, and a segment lying on an internal grid line stays on that row or column. This is a deliberate correction to the upstream port for boundary-aligned and collinear-vertex inputs; ordinary interior paths retain the upstream grid walk.

## Correctness evidence and its scope

The files below are in the repository's [`tests/`](https://github.com/Davidham3/traj-dist-rs/tree/main/tests) and [`py_tests/`](https://github.com/Davidham3/traj-dist-rs/tree/main/py_tests), except for the SOWD lattice unit tests in `src/distance/sowd.rs`. These checks are independent of the original Python/Cython implementation; they are not a proof across all inputs.

| Measure | Discriminating check |
|---|---|
| SSPD | `spherical_short_arcs.rs`: only the inserted apex contributes on a shared-endpoint 2×3 equatorial detour; divide its independently computed clamped distance by six. |
| DTW | `test_rc7_contract.py` (`test_dtw_accumulates_instead_of_normalising`): two forced antipodal links cost exactly two half-circumferences, not one. `test_dtw_matrix_content` checks DP boundaries and table layout. |
| Hausdorff | `spherical_short_arcs.rs`: the same equatorial detour gives the entire apex-to-path distance; the long-arc case rejects a foot on the complementary arc. |
| LCSS | `algorithms.rs` (`lcss_planar_uses_inclusive_radial_threshold`): zero/equality match; an out-of-radius diagonal does not. `matrix_return.rs` checks counts and metre costs. |
| EDR | `algorithms.rs` (`edr_planar_matches_both_axes_at_inclusive_eps`): compare a diagonal square-corner match with a point outside one axis. `matrix_return.rs` checks raw prefix edits, max-axis costs and spherical equality. |
| ERP | `matrix_return.rs` (`erp_prefix_deletion_costs_the_explicit_gap_distance`): a deletion costs the specified point-to-gap distance, with hand-derived prefix totals; checks coordinate and precomputed calls. |
| Discrete Fréchet | `algorithms.rs` (`test_discrete_frechet_integer_grid_regression`): fixed integer-grid case distinguishes the allowed coupling; `matrix_return.rs` checks DP values. |
| Continuous Fréchet | `frechet_properties.rs`: independent arc-length mesh reachability away from the threshold envelope, plus the continuous ≤ discrete invariant. `frechet_decision.rs`: hand-derived distance 10 for the apex counterexample, analytical endpoint, parallel-curve and tent bounds, extreme scales and explicit uncertainty. |
| EDwP | `algorithms.rs` and `spherical_short_arcs.rs`: an equatorial insertion with shared endpoints reduces to the independently determined apex-to-foot distance, including a metre-scale arc; planar DP cells are checked in `matrix_return.rs`; an exact equal-length row/column tie checks full, rolling, scratch, `cdist` and `rowwise` symmetry. |
| SOWD | `sowd.rs`: explicit raster paths, half-open boundary ownership, robust exact-collinear corner orientation, reversal consistency and mean-of-min cell distances, including hand-built lattices, not just upstream outputs. |

Paper references for the audited definitions: Besse et al., [Review and Perspective for Distance-Based Trajectory Clustering](https://arxiv.org/abs/1508.04904), Definition 15 (SSPD), and Chen et al., [Robust and Fast Similarity Search for Moving Object Trajectories](https://cse.hkust.edu.hk/~leichen/pub/05/sigmod05.pdf), Definitions 1–2 (planar EDR). The standard EDR corpus uses a separate reference DP; its spherical comparisons use the vector-angle formula, not production Haversine. The zero-threshold LCSS corpus uses an independent matching-index approach.

Batch regression checks use the same coordinate inputs on both sides of each comparison:

- `tests/rowwise_core.rs` checks all non-SOWD metrics against aligned single-pair results bit for bit and pins validation order, row/side and late pair failures. `tests/rowwise_chunking.rs` checks chunk and execution invariance, feature fallback and progress. `py_tests/test_rowwise.py` checks the NumPy result contract, conversion/validation precedence, exception chaining and getter-only error fields; `py_tests/test_free_threaded.py` exercises concurrent read-only calls.
- `tests/rowwise_sowd.rs` and `py_tests/test_rowwise_sowd.py` pin a two-row precision-1 fixture: `Auto`/`Shared` returns `[1.0, 0.0]` and matches the `cdist` diagonal; `PerPair` returns `[0.0, 0.0]` and matches standalone `sowd`. The Rust tests also exercise singleton paths, exact geographic bounds, input permutations, chunk invariance and row-specific coordinate errors. `tests/sowd_scope.rs` checks single-pair and `pdist`/`cdist` scope behavior, including legacy defaults and per-pair scalar parity.

The named compat variants use the upstream recurrences intentionally. The vendored Cython samples and SOWD golden corpus are **compatibility** evidence, not independent paper oracles. The [upstream migration guide](migrating_from_traj_dist.md) explains known divergences.

## Performance benchmarks

The [Performance Benchmark Report](performance.md) compares the 2.0 Rust implementation with upstream `traj-dist` on like-for-like cells and separates changed-semantics rows from speedup aggregates. The [Scratch benchmark](scratch_benchmark.md) measures reused per-row buffers in Rust, and the [Benchmark Reproduction Guide](benchmark_guide.md) covers both 2.0 harnesses and the separate 2.1 aligned-row benchmarks. See [Known Limitations](known_limitations.md) for the spherical projection and continuous Fréchet precision contracts.
