# Algorithm Coverage

## Capability matrix

The names below are direct calls and Python `Metric` factories; all are available through Rust `Metric` and both batch APIs. Each row describes the returned **scalar**. See [Known Limitations](known_limitations.md) for validation and numerical limits.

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
| `edwp` | Euclidean, spherical | Unnormalized distance cost | Edit Distance with Projections: projection insertion and length-weighted replacement; spherical is this library's great-circle extension. Both stationary sides return the point separation. |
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

The pair API rasterizes two trajectories onto a geohash-aligned lattice built from their joint extents. The batch API rasterizes **all** trajectories onto one shared lattice. Extents can affect the grid walk, so a pairwise score need not equal its batch cell. Cell-index units depend on the lattice and precision; do not compare values across precisions or interpret them as metres. Single-point paths are allowed. There is no public directional OWD, manual grid reuse, or preconverted-cell interface in 2.0.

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
| EDwP | `algorithms.rs` and `spherical_short_arcs.rs`: an equatorial insertion with shared endpoints reduces to the independently determined apex-to-foot distance, including a metre-scale arc; planar DP cells are checked in `matrix_return.rs`. |
| SOWD | `sowd.rs`: explicit raster paths and mean-of-min cell distances, including hand-built lattices, not just upstream outputs. |

Paper references for the audited definitions: Besse et al., [Review and Perspective for Distance-Based Trajectory Clustering](https://arxiv.org/abs/1508.04904), Definition 15 (SSPD), and Chen et al., [Robust and Fast Similarity Search for Moving Object Trajectories](https://cse.hkust.edu.hk/~leichen/pub/05/sigmod05.pdf), Definitions 1–2 (planar EDR). The standard EDR corpus uses a separate reference DP; its spherical comparisons use the vector-angle formula, not production Haversine. The zero-threshold LCSS corpus uses an independent matching-index approach.

The named compat variants use the upstream recurrences intentionally. The vendored Cython samples and SOWD golden corpus are **compatibility** evidence, not independent paper oracles. The [upstream migration guide](migrating_from_traj_dist.md) explains known divergences.

## Performance benchmarks

The [Performance Benchmark Report](performance.md) compares the 2.0 Rust implementation with upstream `traj-dist` on like-for-like cells and separates changed-semantics rows from speedup aggregates. The [Scratch benchmark](scratch_benchmark.md) measures reused per-row buffers in Rust, and the [Benchmark Reproduction Guide](benchmark_guide.md) documents how to reproduce both harnesses on an isolated setup. See [Known Limitations](known_limitations.md) for the spherical projection and continuous Fréchet precision contracts.
