#!/usr/bin/env python
"""Generate standard EDR reference values for the sampled trajectory pairs.

Chen et al. (SIGMOD 2005), Definitions 1–2: compare both coordinate axes
inclusively, initialize index boundaries, and return the raw edit count.
Spherical matching is the library's extension using great-circle metres
(radius 6378137 m), not a claim made by the paper.

Use sampled coordinates from the legacy Cython fixture files, not their
answers. The fixtures store only trajectories and reference distances.

    python scripts/generate_paper_edr_samples.py
    python scripts/generate_paper_edr_samples.py --rewrite-metainfo
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import pyarrow as pa
import pyarrow.parquet as pq

R = 6378137.0
DATA = pathlib.Path(__file__).resolve().parents[1] / "py_tests" / "data"

# The old eps grid (0.01/0.02/0.05 m) yields very few matches. Exercise arc
# distances around the sample distribution (p10 ~33 m, p50 ~850 m) instead.
PAPER_SPHERICAL_EPS = [100.0, 1000.0, 5000.0]


def _unit_vector(point):
    lon, lat = map(math.radians, point)
    return math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)


def _arc_metres(p, q):
    # Independent of production Haversine: the angle between unit vectors
    # is atan2(|p × q|, p · q), including at both ends of [0, pi].
    x, y, z = p
    u, v, w = q
    return R * math.atan2(
        math.hypot(y * w - z * v, z * u - x * w, x * v - y * u),
        x * u + y * v + z * w,
    )


def paper_edr(t1, t2, eps: float, type_d: str) -> int:
    """Index boundaries and unit-cost edits, without normalization."""
    n, m = len(t1), len(t2)
    if type_d == "euclidean":
        matches = [[max(abs(x - u), abs(y - v)) <= eps for u, v in t2] for x, y in t1]
    elif type_d == "spherical":
        a, b = list(map(_unit_vector, t1)), list(map(_unit_vector, t2))
        matches = [[_arc_metres(p, q) <= eps for q in b] for p in a]
    else:
        raise ValueError(f"Unknown distance type: {type_d}")

    table = [list(range(m + 1))] + [[i] + [0] * m for i in range(1, n + 1)]
    for i, row_matches in enumerate(matches, start=1):
        for j, matched in enumerate(row_matches, start=1):
            table[i][j] = min(
                table[i - 1][j] + 1,
                table[i][j - 1] + 1,
                table[i - 1][j - 1] + (not matched),
            )
    return table[n][m]


def _fixture_specs():
    """Return compatibility metadata and (source, expected metadata) pairs."""
    path = DATA / "metainfo" / "edr.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    compat = [
        dict(row, algorithm="edr_compat_traj_dist")
        for row in rows
        if row["implemented_by"] == "cydist"
    ]
    spherical_source = next(row for row in compat if row["type_d"] == "spherical")
    specs = [(r, r["eps"]) for r in compat if r["type_d"] == "euclidean"]
    specs.extend((spherical_source, eps) for eps in PAPER_SPHERICAL_EPS)
    targets = []
    for source, eps in specs:
        model = source["type_d"]
        target = dict(
            source,
            algorithm="edr",
            implemented_by="paper",
            eps=eps,
            sample_file=f"paper_samples/edr_raw_{model}_eps_{eps}.parquet",
        )
        targets.append((source, target))
    return path, compat, targets


def rewrite_metainfo() -> None:
    path, compat, targets = _fixture_specs()
    rows = compat + [target for _, target in targets]
    path.write_text(
        "\n".join(json.dumps(row, separators=(",", ":")) for row in rows) + "\n"
    )


def main() -> None:
    _, _, targets = _fixture_specs()
    for source, target in targets:
        table = pq.read_table(DATA / source["sample_file"], columns=["traj1", "traj2"])
        distances = [
            paper_edr(row["traj1"], row["traj2"], target["eps"], target["type_d"])
            for row in table.to_pylist()
        ]
        out = DATA / target["sample_file"]
        out.parent.mkdir(exist_ok=True)
        pq.write_table(
            table.append_column("distance", pa.array(distances, type=pa.float64())), out
        )
        print(f"wrote {target['sample_file']} ({len(distances)} rows)")


if __name__ == "__main__":
    if "--rewrite-metainfo" in sys.argv:
        rewrite_metainfo()
    else:
        main()
