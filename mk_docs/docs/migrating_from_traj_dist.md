# Migrating from traj-dist

This page is for users of [bguillouet/traj-dist](https://github.com/bguillouet/traj-dist), the original Python/Cython project. If you already use `traj-dist-rs` 1.x, see the [1.x upgrade guide](migrating_from_1_x.md) instead. The two projects can be installed side by side; this is not a drop-in import replacement.

## Install and import

```bash
pip install traj-dist-rs
```

| Python/Cython `traj_dist.distance` | Python `traj_dist_rs` |
|---|---|
| `type_d` with a default | Required keyword-only `distance_type` for multi-model calls; no selector on continuous Fréchet, SOWD or cost-matrix calls |
| Scalar distance from every function | DP functions return `DpResult`; read `.distance`. SSPD, Hausdorff, continuous Fréchet and SOWD return floats. |
| Default `eps` / default ERP gap | Pass `eps` explicitly; pass a real XY gap such as `[0.0, 0.0]` for upstream ERP's default. `None` is not a shortcut. |
| `discret_frechet` | `discrete_frechet`; it also accepts spherical geometry. |
| `pdist(..., metric="dtw", type_d=...)` | Create `Metric.dtw(distance_type=...)` and pass it to `pdist` or `cdist`. Set `parallel` and `show_progress` by keyword. |
| `sowd_grid(..., converted=...)` | `sowd` on coordinates, or `Metric.sowd` for batch. No public preconverted cell paths or manual lattice reuse. |

```python
import traj_dist_rs as td

first = [[0.0, 0.0], [1.0, 1.0]]
second = [[0.0, 0.0], [2.0, 1.0]]
score = td.dtw(first, second, distance_type="euclidean").distance
metric = td.Metric.dtw(distance_type="euclidean")
assert td.pdist([first, second], metric, parallel=False).tolist() == [score]

# Use the named compatibility convention when porting old ERP thresholds.
old_style = td.erp_compat_traj_dist(first, second, [0.0, 0.0], distance_type="euclidean")
```

## Choose what to compare

- To compare with upstream EDR or ERP, select `edr_compat_traj_dist` or `erp_compat_traj_dist`, also available as `Metric` factories. Standard EDR, standard ERP and LCSS can change your results for the reasons in the [algorithm reference](algorithm_coverage.md). Do not carry a normalized upstream EDR threshold over to the raw default.
- Spherical SSPD averages the two directed scores; unpatched upstream adds them. This library also clamps Haversine roundoff and uses signed minor-arc projection on nonambiguous segments. Do not use a blanket factor of two as a parity guarantee on all spherical inputs.
- Continuous Fréchet uses a continuous free-space solver; upstream can underestimate on valid curves, so it is not an oracle for this routine. EDwP has no upstream equivalent here; exact equal-length row/column score ties use a symmetric deterministic order rather than always preferring one direction. SOWD uses cell-index units and half-open grid-line ownership (collinear boundary vertices and grid-aligned segments stay on the same cells); see the [SOWD lattice distinction](algorithm_coverage.md#sowd-what-it-measures-and-where-it-diverges) before mixing batch and scalar results.
- Invalid input raises `traj_dist_rs.TrajDistError` (a `ValueError` subclass). An invalid call signature remains a `TypeError`. Do not translate every exception into the same numeric distance. See [Known Limitations](known_limitations.md) for single-point and non-finite input policy.

Use representative valid, invalid and threshold-adjacent pairs to compare outputs before migrating an entire dataset. If needed, use `np.ascontiguousarray(input_array, dtype=np.float64)` on nonconforming NumPy input, and check that the result has shape `(n, 2)`. Compare the scalar before replacing a downstream threshold or clustering pipeline. The [2.0 benchmark reports](performance.md) include scope, comparability caveats and provenance.
