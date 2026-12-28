# Known Limitations

<a id="the-degenerate-input-contract"></a>

## Input rejection and resource limits

A successful distance call returns a finite scalar. Invalid input does not become a numeric sentinel, NaN, infinity, or a partial batch. Rust returns `Result` with non-exhaustive `TrajDistError`; Python raises `traj_dist_rs.TrajDistError` (a `ValueError` subclass) for library validation. Ordinary Python binding errors such as missing keywords or unsuitable argument types can still raise `TypeError`. Do not match diagnostic strings or rely on which of several invalid coordinates or concurrent numerical failures wins.

| Check | Contract |
|---|---|
| Configuration | Checked before trajectory computation. The algorithm must support the chosen geometry; LCSS and EDR thresholds must be finite and nonnegative, ERP requires an explicit finite XY gap (with valid latitude if spherical), and SOWD precision is `1..=12`. |
| Coordinates | Finite XY only. Spherical latitude is in `[-90,90]`. SOWD also requires longitude in `[-180,180]`; other spherical operations accept finite longitude, but huge values can lose precision. |
| Minimum length | At least one point per side; SSPD and EDwP need at least two. Duplicate vertices are valid. Two valid stationary EDwP trajectories return the distance between positions and no DP table. One-point continuous Fréchet is the farthest distance to any vertex of the opposite curve. |
| Batch | `pdist` needs at least two trajectories; `cdist` needs at least one on each side. Output size is checked before pair computation. Validate collections in input order, all first-side entries then all second-side entries for `cdist`. |
| Precomputed costs | Both dimensions must be positive; shape and product are checked before reading cells. Costs must be finite and nonnegative. ERP's gap slices must match their respective trajectory lengths, and gap costs must also be finite and nonnegative. |
| Resource limits | Python preflights batch output and requested full DP tables against a 4 GiB budget, checking the applicable allocation size. This is not a process-memory cap or a promise that smaller allocations always succeed. Rust checks shapes and arithmetic; callers own memory budgeting. |

<a id="detecting-not-computable-in-your-code"></a>

### Detecting invalid inputs in your code

Use Rust's `InvalidTrajectory { location, issue }` to distinguish `FirstInput`, `SecondInput`, `Collection { index }`, `CdistFirst { index }` and `CdistSecond { index }`. Issues include `Empty`, `TooFewPoints { required, actual }`, `NonFiniteCoordinate`, `LatitudeOutOfRange` and `LongitudeOutOfRange` (with zero-based vertex index and offending value where relevant). Other variants include `InvalidParams`, `DataConversionError`, `InvalidMatrix`, `InvalidMatrixCell { index, value }` (index within the applicable flat cost or gap slice), `NonFiniteResult` and `UncertainFrechetDecision`. Python exposes the exception class, not Rust enum fields. See the [upgrade guide](migrating_from_1_x.md) for handling examples.

The finite-result promise refers to `DpResult.distance`, not every cell in `DpResult.matrix`: boundary or intermediate DP state can include infinity even for a finite answer. A finite score does not prove that it is a metric in the strict mathematical sense or that zero implies identical input.

## Coordinates are two-dimensional

The core accepts planar XY or spherical longitude/latitude **in degrees**, depending on the model. It does not infer or compare CRS metadata, reproject, or interpret altitude/timestamps. Transform or extract XY before calling. The [algorithm reference](algorithm_coverage.md) describes models and units.

Rust's `SoACoords::new` requires equal XY slice lengths. `SoACoords::from_ranges` additionally needs at least two nondecreasing in-bounds offsets; equal offsets form an empty view, which a distance operation then rejects. The view constructors can panic when their preconditions are violated. Custom `CoordSequence` implementations must provide valid indices according to their own `len`; checked distance functions do not catch caller-code panics.

Python trajectory arrays must be aligned `float64` with shape `(n, 2)` and C-contiguous storage; matrices likewise use aligned C-contiguous `float64`. Lists are copied as needed. Convert strided, Fortran-order or different-dtype arrays explicitly, e.g. `np.ascontiguousarray(values, dtype=np.float64)` (and ensure alignment for arrays backed by unusual buffers).

## Free-threaded Python

The extension declares that it does not need the GIL (`gil_used = false`). Only the Python batch `pdist`/`cdist` bindings detach and release the GIL around computation; single-pair bindings hold the GIL on conventional GIL builds. On a free-threaded interpreter, the extension runs without the GIL by design (and import does not enable it if it was off). This does not make it safe to modify an array while Rust is borrowing it. Keep NumPy inputs and all aliases immutable for the duration of each call (including other threads, shared memory, and native writers). Use a private copy or coordinate writers yourself. Avoid indiscriminately combining a Python worker pool with Rayon batch parallelism; choose one scheduling layer for a workload. The Python extension retains `DpResult` pickle compatibility and hardens decoding; never unpickle untrusted data.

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
- **Spherical point distances.** Haversine clamps its argument to `[0,1]` to prevent roundoff-induced NaN near antipodes, but can saturate near the half circumference. A sphere is not an ellipsoid; don't use those values as precise ellipsoidal geodesics.
- **Euclidean segment snap.** SSPD and Hausdorff snap a projection in the first `1e-5` fraction of a segment to the start. A point exactly 5 m from the start of a 1000 km segment can therefore score 5 m despite lying on the line. The additional point-to-segment error is at most `1e-5 × segment_length` for that segment. EDwP uses a separate projection and has no such band.
- **Lattice scores.** SOWD's pair and batch results can differ even on identical pair inputs to those two modes. The [SOWD reference](algorithm_coverage.md#sowd-what-it-measures-and-where-it-diverges) explains the roles of extents and precision.
