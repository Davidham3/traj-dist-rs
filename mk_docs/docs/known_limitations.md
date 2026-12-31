# Known Limitations

<a id="the-degenerate-input-contract"></a>

## Input rejection and resource limits

A successful distance call returns a finite scalar. Invalid input does not become a numeric sentinel, NaN, infinity, or a partial batch. Rust returns `Result` with non-exhaustive `TrajDistError`; Python raises `traj_dist_rs.TrajDistError` (a `ValueError` subclass) for library validation. Ordinary Python binding errors such as missing keywords or unsuitable argument types can still raise `TypeError`. Do not match diagnostic strings or rely on which of several invalid coordinates or concurrent numerical failures wins.

| Check | Contract |
|---|---|
| Configuration | Checked before trajectory computation. The algorithm must support the chosen geometry; LCSS and EDR thresholds must be finite and nonnegative, ERP requires an explicit finite XY gap (with valid latitude if spherical), and SOWD precision is `1..=12`. |
| Coordinates | Finite XY only. Spherical latitude is in `[-90,90]`. SOWD also requires longitude in `[-180,180]`; other spherical operations accept finite longitude, but huge values can lose precision. |
| Minimum length | At least one point per side; SSPD and EDwP need at least two. Duplicate vertices are valid. Two valid stationary EDwP trajectories return the distance between positions and no DP table. One-point continuous Fréchet is the farthest distance to any vertex of the opposite curve. |
| Batch | `pdist` needs at least two trajectories; `cdist` needs at least one on each side. `rowwise` needs two collections with the same nonzero length. Output size is checked before pair computation. `cdist` validates all first-side entries then all second-side entries; `rowwise` validates in row order, first side before second. |
| Precomputed costs | Both dimensions must be positive; shape and product are checked before reading cells. Costs must be finite and nonnegative. ERP's gap slices must match their respective trajectory lengths, and gap costs must also be finite and nonnegative. |
| Resource limits | Python preflights batch output and requested full DP tables against a 4 GiB budget, checking the applicable allocation size. This is not a process-memory cap or a promise that smaller allocations always succeed. Rust checks shapes and arithmetic; callers own memory budgeting. |

<a id="detecting-not-computable-in-your-code"></a>

### Detecting invalid inputs in your code

Use Rust's `InvalidTrajectory { location, issue }` to distinguish `FirstInput`, `SecondInput`, `Collection { index }`, `CdistFirst { index }` and `CdistSecond { index }`. Issues include `Empty`, `TooFewPoints { required, actual }`, `NonFiniteCoordinate`, `LatitudeOutOfRange` and `LongitudeOutOfRange` (with zero-based vertex index and offending value where relevant). Other variants include `InvalidParams`, `DataConversionError`, `InvalidMatrix`, `InvalidMatrixCell { index, value }` (index within the applicable flat cost or gap slice), `NonFiniteResult` and `UncertainFrechetDecision`. Python exposes the exception class, not Rust enum fields. See the [upgrade guide](migrating_from_1_x.md) for handling examples.

The finite-result promise refers to `DpResult.distance`, not every cell in `DpResult.matrix`: boundary or intermediate DP state can include infinity even for a finite answer. A finite score does not prove that it is a metric in the strict mathematical sense or that zero implies identical input.

## Coordinates are two-dimensional

The core accepts planar XY or spherical longitude/latitude **in degrees**, depending on the model. It does not infer or compare CRS metadata, reproject, or interpret altitude/timestamps. Transform or extract XY before calling. The [algorithm reference](algorithm_coverage.md) describes models and units.

Rust's `SoACoords::new` requires equal XY slice lengths. `SoACoords::from_ranges` additionally needs at least two nondecreasing in-bounds offsets; equal offsets form an empty view, which a distance operation then rejects. The view constructors can panic when their preconditions are violated. Custom `CoordSequence` implementations must provide valid indices according to their own `len`; checked distance functions do not catch caller-code panics.

Python trajectory arrays must be aligned `float64` with shape `(n, 2)` and C-contiguous storage; matrices likewise use aligned C-contiguous `float64`. A single trajectory must be a Python list of XY point sequences or a supported NumPy array; an outer tuple is not accepted. Lists are copied as needed. Type annotations use nested `Sequence` types as a documented approximation so common point representations such as lists of tuples type-check. Convert strided, Fortran-order or different-dtype arrays explicitly, e.g. `np.ascontiguousarray(values, dtype=np.float64)` (and ensure alignment for arrays backed by unusual buffers).

## Aligned batches: input and error contract

`rowwise` computes only `(a[i], b[i])`. Length mismatch and two empty collections are errors. There is no broadcasting, null output, or `on_row_error` option. A failing call returns no partial output.

| Error context | Examples |
|---|---|
| Collection or call (no row) | Length mismatch, empty collections, invalid options, output size/allocation, global shared SOWD lattice construction and whole-collection path-vector reserves. Python argument type and outer iterator exceptions are not wrapped as row errors. |
| Row + `First` or `Second` | Python row conversion/borrow, invalid trajectory, or shared SOWD rasterization/allocation attributable to one trajectory. |
| Row + `Pair` | Unaddressable workspace shape for the actual pair, non-finite distance, or an unannotated per-pair SOWD lattice/rasterization/compute failure. |

Row indices are zero-based. Rust wraps indexed errors in `TrajDistError::RowwiseFailure`; Python raises `RowwiseError` with `row`, `side` and `category` (see [Architecture](architecture.md#python-bindings)). Preflight order is deterministic; parallel computation may return any observed failure.

Python preflights the `float64` output against 4 GiB. This checks only the result buffer, not collected Python references, the trajectory arena, copied lists, per-job scratch or SOWD paths. It is neither a total RAM limit nor a guarantee that an allocation will succeed. Python-side collection, point-buffer, arena and view-table reservations report `MemoryError` on capacity failure. Core batch-output and SOWD cell-path reservations return checked library errors, which surface as `TrajDistError` or an indexed `RowwiseError` where applicable. Algorithm-specific scratch buffers and DP kernel workspaces are not universally protected against allocation failure. The outer iterables are materialized as object references before row conversion, so yielded trajectories and their point objects must stay stable until the call returns; a generator that reuses a mutable buffer must yield independent snapshots. `MemoryError` and non-`Exception` control-flow exceptions raised during row conversion propagate unchanged.

Some metrics allocate quadratic per-pair workspaces: SSPD and Hausdorff hold two point-distance tables (`O(n*m)` `f64` each), and continuous Fréchet keeps its own solver buffers. Rolling DP rows use `O(m)` space for second-trajectory length `m`, while ERP gap vectors and spherical coordinate caches make total auxiliary space `O(n+m)`. `working_shape` checks addressability, not available memory, so a few large pairs dispatched in parallel can have a much larger peak than the small `rowwise` output array. Size batches accordingly and do not treat the 4 GiB output/DP preflight as a total-memory cap.

`RowwiseError`'s read-only attributes are attached to exceptions raised by the library; directly constructing `RowwiseError("...")` does not initialize them.

## Free-threaded Python

The extension declares `gil_used = false`; importing on a free-threaded interpreter does not enable the GIL if it was off. On conventional builds the three batch bindings detach around computation; single-pair bindings hold the GIL. `rowwise` uses one arena across both collections: lists become owned coordinates, while supported arrays are borrowed with read guards. Concurrent read-only sharing is supported, including on free-threaded Python. The guards do not make caller mutation safe: keep array contents and metadata unchanged for the entire call, including through aliases, shared memory and native writers. Use a private copy or coordinate writers yourself. Avoid combining a Python worker pool indiscriminately with Rayon batch parallelism. The extension retains `DpResult` pickle compatibility and hardens decoding; never unpickle untrusted data.

## Comparing SOWD lattice scores

SOWD scores are in cell-index units, not metres. `Auto` uses the pair's lattice for single-pair calls, one shared lattice for `pdist`/`cdist`, and one shared lattice over **all** `a` and `b` trajectories for `rowwise`. `Shared` always uses one lattice per call; `PerPair` uses each pair's own lattice, so scores can differ from shared results and may not be directly comparable across grids or precisions. Splitting a shared batch across calls can change scores; changing `chunk_size` or the number of threads within one call cannot.

Lattice axes are virtual, but rasterized cell paths occupy memory. High precision and long segments can produce large paths; the cell-distance kernel's work scales with the product of the two path lengths. Shared preparation retains all paths at once; per-pair execution re-rasterizes and retains reusable path capacity in active scratch space. Fallible reserves are not a RAM cap. Progress covers distance computation **after** serial preparation and finishes only on success.

The scope API may be revisited in 3.0. GeoPolars does not currently support SOWD; elementwise/chunked execution would need per-pair semantics or a separate global-lattice preparation step.

## The continuous Fréchet kernel

The scalar search bisects the internal squared-domain free-space sweep. The public `is_frechet_distance_at_most` additionally checks mandatory endpoint links and can disagree with the returned scalar, even for a normal threshold:

```python
import traj_dist_rs as td

a = [[0.0, 0.0], [0.0, 0.0]]
b = [[1.0, 0.0], [1.0, 1e-200]]
assert td.frechet(a, b) == 1.0
assert not td.is_frechet_distance_at_most(a, b, 1.0)
```

For valid curves, a negative threshold returns false and positive infinity returns true; NaN is invalid. At exceptional scales (e.g. an overflowing or subnormal positive threshold square, very large coordinates, or wholly tiny nonzero geometry at zero leash), the public predicate uses sufficient geometric bounds instead of trusting the rounded quadratic. For example, parallel segments separated by `1e200` reject `1e155` and accept `1e200`. If the bounds cannot decide, Rust returns `TrajDistError::UncertainFrechetDecision` and Python raises `TrajDistError`. Uncertainty is not false. The ordinary sweep still has cancellation/tangency limits; the scalar's trial squares can overflow or underflow. Neither path is a universally exact arithmetic certificate. Continuous Fréchet is excluded from external speedup comparisons because upstream's kernel is a defective approximation; see the [Performance Benchmark Report](performance.md).

## Numerical notes

- **Spherical projection.** On nonambiguous minor arcs, spherical SSPD, Hausdorff and EDwP use a signed along-track angle to distinguish interior feet from points past an endpoint or on the complementary arc. SSPD and Hausdorff use a cross-track angle that also preserves small offsets near a plane-normal probe. This fixes reproduced errors on metre/submetre arcs and some long arcs; it does not define a unique geodesic through antipodes. Exactly coincident or numerically ambiguous arcs retain legacy handling. See the [analytical checks](algorithm_coverage.md#correctness-evidence-and-its-scope).
- **Spherical point distances.** Haversine clamps its argument to `[0,1]` to prevent roundoff-induced NaN near antipodes, but can saturate near the half circumference. Exact physical aliases (`-180`/`180` longitude and equal poles) return zero, differences are formed in degrees before scaling so cached paths preserve adjacent `f64` longitudes, and a finite subtraction overflow receives periodic reduction. The `hypot` fallback avoids loss of representable half-angle components when their squares underflow; extremely small degree-to-radian conversions or half-angle operations can still underflow in binary64, and huge finite longitudes outside the reduction trigger remain subject to precision limits. Zero-length arcs are treated as points in point-to-path SSPD/Hausdorff queries. A sphere is not an ellipsoid; don't use those values as precise ellipsoidal geodesics.
- **Euclidean magnitudes.** `hypot` fallback preserves tiny nonzero point and point-to-segment separations when squared lengths underflow; projection parameters and interior interpolation use scaled arithmetic when squared lengths underflow/overflow or endpoint differences overflow. Scaled arithmetic avoids several intermediate overflow and underflow cases, but arbitrary extreme-magnitude projections can still incur ordinary floating-point rounding error. EDwP distinguishes a truly zero-length segment from one whose squared length merely underflowed. SSPD uses a stable incremental mean only when an intermediate sum overflows. The continuous Fréchet scalar/predicate extreme-scale caveats above remain separate.
- **Euclidean segment snap.** SSPD and Hausdorff snap a projection in the first `1e-5` fraction of a segment to the start. A point exactly 5 m from the start of a 1000 km segment can therefore score 5 m despite lying on the line. The additional point-to-segment error is at most `1e-5 × segment_length` for that segment. EDwP uses a separate projection and has no such band.
- **EDwP ties.** When row and column insertion scores tie exactly (for example on equal-length integer-aligned inputs), a deterministic total order on the two trajectories (length first, then coordinate sequence) chooses the same physical candidate after swapping inputs. Only exact equality is treated as a tie; there is no epsilon tolerance. This preserves symmetry for full, rolling, scratch, `cdist` and `rowwise` paths; non-tied candidates keep the upstream preference, though separate numerical boundary fixes may still change extreme inputs.
- **SOWD boundaries.** Rasterization assigns a vertex on an internal grid line to the lower cell on each axis and traverses from the start cell to the end cell in 4-connected steps without ever moving away from the endpoint. Zero-length duplicate vertices are skipped, shared-line vertices do not add a cell, grid-aligned segments stay on their row or column, and corner crossings use a robust orientation predicate with a reversible deterministic tie order. This intentionally differs from the upstream rasterizer on such boundary inputs; the shared-lattice golden corpus is unchanged.
- **Lattice scores.** See [Comparing SOWD lattice scores](#comparing-sowd-lattice-scores).
