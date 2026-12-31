# Upgrading from traj-dist-rs 1.x

This guide is for users of **traj-dist-rs**, not the original Python/Cython library. For that project see [Migrating from traj-dist](migrating_from_traj_dist.md). Upgrade call sites first, then rebaseline results: several changes are deliberately numerical.

## Update call sites

| 1.x | 2.0 |
|---|---|
| Rust `prelude`, `distance::*`, `traits::*` or `err::*` imports | Import public items from `traj_dist_rs::{...}`. |
| Rust `DistanceAlgorithm::DTW`, `SSPD`, `LCSS`, `EDR`, `ERP`, `EDwP`, `SOWD`, `DiscretFrechet` | `Dtw`, `Sspd`, `Lcss`, `Edr`, `Erp`, `Edwp`, `Sowd`, `DiscreteFrechet`; compat variants follow the same casing. `DistanceAlgorithm`, `DistanceType` and `TrajDistError` are non-exhaustive. |
| Rust `edwp(t1, t2, use_full_matrix)` and `edwp_with_distance_type(t1, t2, use_full_matrix, distance_type)` | `edwp(t1, t2, distance_type, output) -> Result<DpResult, TrajDistError>` using `DpOutput`. The distance type is required; there is no implicit Euclidean form. |
| Rust `DistanceAlgorithm::validate(&self)` | Removed. Validate through `Metric::new(algorithm, distance_type)`, which returns `Result<Metric, TrajDistError>` and also checks algorithm/distance-type compatibility. |
| Rust `pdist`/`cdist` boolean arguments; DP full-table booleans | `BatchOptions { parallel, show_progress }` (defaults both false), `DpOutput::DistanceOnly` or `DpOutput::WithMatrix`. |
| Python positional selectors, `dist_type=`, factory `type_d=` or implicit Euclidean EDwP | Required keyword-only `distance_type=` wherever both models are supported. Continuous Fréchet and SOWD remain single-model calls without a selector. |
| `discret_frechet` / `discret_frechet_with_matrix` | `discrete_frechet` / Python `discrete_frechet_with_matrix`; Rust `discrete_frechet_from_cost_matrix`. |
| Python `Metric.discret_frechet(...)` | `Metric.discrete_frechet(distance_type=...)`; keyword-only selector with no default. |
| Standard `erp_standard`, `erp_standard_with_matrix`; Python coordinate `g=None` | `erp`, Python `erp_with_matrix`, Rust `erp_from_cost_matrix`; pass an explicit coordinate `g` on both standard and compat coordinate calls. Compute the former standard centroid yourself if that was your policy; use `[0.0, 0.0]` for the former compat default. |
| Python batch positional `parallel`/`show_progress` | Pass the options by keyword. `metric` can still be positional or keyword. |
| Sentinel, NaN or infinity checks for invalid input | Handle the Rust `Result` or Python `TrajDistError`; do not discard valid zeros. |

```python
import traj_dist_rs as td

first = [[0.0, 0.0], [1.0, 1.0]]
second = [[0.0, 0.0], [2.0, 1.0]]
result = td.erp(first, second, [0.0, 0.0], distance_type="euclidean")
assert result.distance == 1.0
metric = td.Metric.erp([0.0, 0.0], distance_type="euclidean")
assert td.pdist([first, second], metric, parallel=False).tolist() == [1.0]

try:
    td.erp([], second, [0.0, 0.0], distance_type="euclidean")
except td.TrajDistError:
    pass  # library validation failed; a bad call signature is still a TypeError
else:
    raise AssertionError("expected an invalid trajectory")
```

### DP table keywords in Python

Python coordinate calls that can return a DP table—`dtw`, `discrete_frechet`, `edwp`, and the LCSS/EDR/ERP coordinate entry points—make `use_full_matrix` keyword-only alongside `distance_type`. Passing `True` positionally raises `TypeError`; use `use_full_matrix=True`. The precomputed-cost `*_with_matrix` functions keep their positional `use_full_matrix` argument as the final parameter.

```python
import traj_dist_rs as td

first = [[0.0, 0.0], [1.0, 1.0]]
second = [[0.0, 1.0], [1.0, 0.0]]
result = td.dtw(first, second, distance_type="euclidean", use_full_matrix=True)
assert result.matrix is not None
```

### ERP matrix keywords in Python

For both matrix functions—1.x `erp_standard_with_matrix` (now `erp_with_matrix`) and `erp_compat_traj_dist_with_matrix` (name unchanged)—rename `seq0_gap_dists=` to `first_gap_distances=` and `seq1_gap_dists=` to `second_gap_distances=`. The positional order is unchanged: cost matrix, first gap distances, second gap distances, optional `use_full_matrix`.

```python
import numpy as np
import traj_dist_rs as td

costs = np.array([[1.0]])
first_gap = np.array([2.0])
second_gap = np.array([3.0])
for erp_matrix in (td.erp_with_matrix, td.erp_compat_traj_dist_with_matrix):
    result = erp_matrix(
        costs, first_gap_distances=first_gap, second_gap_distances=second_gap
    )
    positional = erp_matrix(costs, first_gap, second_gap, True)
    assert result.distance == positional.distance == 1.0
    assert positional.matrix is not None
```

## Replace calculators with coordinate or borrowed cost calls

`DistanceCalculator`, `TrajectoryCalculator`, `PrecomputedDistanceCalculator` and `precompute_distance_matrix` are no longer public. Call coordinate functions directly. For scalar work construct a `Metric` once and optionally reuse `Scratch` per worker; either can borrow different `CoordSequence` representations for the two sides. For precomputed input build your own row-major costs and lend the resulting slice to `*_from_cost_matrix`; ERP also borrows both point-to-gap slices. **There is no public replacement for lazy/custom cell callbacks**: a materialized `n × m` cost table is not a memory-equivalent migration.

```rust
use traj_dist_rs::{dtw, dtw_from_cost_matrix, edwp, pdist, BatchOptions, DistanceAlgorithm,
    DistanceType, DpOutput, Metric, SoACoords, TrajDistError, TrajectoryIssue,
    TrajectoryLocation};

fn main() -> Result<(), TrajDistError> {
    let a: [[f64; 2]; 2] = [[0.0, 0.0], [1.0, 0.0]];
    let b: [[f64; 2]; 2] = [[0.0, 1.0], [1.0, 1.0]];
    let b_x = [0.0, 1.0];
    let b_y = [1.0, 1.0];
    let b_view = SoACoords::new(&b_x, &b_y);
    let direct = dtw(&a, &b_view, DistanceType::Euclidean, DpOutput::DistanceOnly)?;

    let costs: Vec<f64> = a.iter().flat_map(|p| {
        b.iter().map(move |q| (p[0] - q[0]).hypot(p[1] - q[1]))
    }).collect();
    let from_costs = dtw_from_cost_matrix(&costs, (2, 2), DpOutput::WithMatrix)?;
    assert_eq!(direct.distance, from_costs.distance);
    assert!(from_costs.matrix.is_some());

    let metric = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean)?;
    assert_eq!(pdist(&[a, b], &metric, BatchOptions::default())?, vec![2.0]);
    let edwp_result = edwp(&a, &b, DistanceType::Euclidean, DpOutput::WithMatrix)?;
    assert!(edwp_result.matrix.is_some());
    let empty: [[f64; 2]; 0] = [];
    assert!(matches!(metric.distance(&a, &empty), Err(TrajDistError::InvalidTrajectory {
        location: TrajectoryLocation::SecondInput, issue: TrajectoryIssue::Empty,
    })));
    Ok(())
}
```

The old manual SOWD grid functions (`trajectories_to_grid`, `sowd_grid_cells`, `owd_grid`, `sowd_grid`) have no public grid-reuse counterpart. Use `sowd` on coordinates or `Metric::new(DistanceAlgorithm::Sowd { precision }, DistanceType::Spherical)` for batch work. Account for [pair versus batch lattice selection](algorithm_coverage.md#sowd-what-it-measures-and-where-it-diverges).

## Rebaseline results

- **Standard EDR** now reports a raw count, and a planar diagonal can match when both axis differences are within `eps`, even if the Euclidean norm exceeds it. Construct planar precomputed costs with `max(abs(dx), abs(dy))`; use Haversine metres for the spherical branch. The upstream compat variant does **not** reproduce 1.x standard semantics. If you need the old planar radial predicate and normalization, supply radial costs to standard precomputed EDR and divide its raw scalar by `max(n,m)` (for valid nonempty inputs).
- **LCSS** now accepts equality with `eps`, including equal points at zero. Its normalized scale is unchanged; retest threshold-heavy workloads. **ERP** keeps its recurrences; choosing a different explicit gap point can change results.
- **Spherical SSPD, Hausdorff and EDwP** use signed minor-arc projection; some smooth or near-endpoint cases change, and a complementary foot on a long arc can produce a large difference. Both stationary EDwP sides return the position distance and no table. The continuous Fréchet decision may return uncertainty at exceptional scales; see [precision limits](known_limitations.md#the-continuous-frechet-kernel).
- **SOWD** now assigns coordinates exactly at `+180°` longitude or `+90°` latitude to the last valid cell on that axis, and uses half-open cell membership for vertices on internal grid lines. Collinear vertices on a shared grid line no longer add cells, and grid-aligned segments stay on their row or column. Rebaseline pair and batch results involving those boundaries; this does not wrap `+180°` to `−180°`.
- **EDwP** resolves exact equal-length row/column score ties with a deterministic trajectory order, so `distance(a, b) == distance(b, a)` and `pdist` no longer depends on input order for those ties. Non-tied candidates keep their previous selection, but other 2.1 numerical fixes can still change extreme or boundary inputs.
- **Rust serialization** is opt-in: `cargo add traj-dist-rs --features serialize` if you encode/decode `DpResult` with bincode. The default core does not need bincode. Python still supports its existing pickle format; do not unpickle untrusted data.
