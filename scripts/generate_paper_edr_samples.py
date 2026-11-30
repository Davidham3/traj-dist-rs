#!/usr/bin/env python
"""Generate paper-faithful EDR reference samples (L1 executable definition).

Reference: Chen et al. (SIGMOD 2005), Definition 2:
  base case pi[i][0] = i, pi[0][j] = j; two points match when the point
  distance is <= eps; the raw edit count is normalized by max(n, m).

Point distances use the same kernel semantics that the cython reference was
validated against: euclidean norm, or haversine with R = 6378137 m
(traj-dist great_circle_distance, input points are [lon, lat]).

Reads the existing cython EDR samples (columns traj1/traj2) under
py_tests/data/cython_samples/edr_*.parquet and writes same-stem parquet
files with the paper-faithful distance to py_tests/data/paper_samples/.

Usage:
    python scripts/generate_paper_edr_samples.py
"""

from __future__ import annotations

import math
import pathlib
import sys

import pyarrow as pa
import pyarrow.parquet as pq

RAD = math.pi / 180.0
R = 6378137.0  # WGS84 Earth radius in meters (matches traj-dist kernel)

DATA = pathlib.Path(__file__).resolve().parents[1] / "py_tests" / "data"


def _euclid(p1, p2):
    """Bit-exact clone of traj_dist_rs::distance::euclidean::euclidean_distance."""
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return math.sqrt(dx * dx + dy * dy)


def _spherical_caches(traj):
    """Clone of SphericalTrajectoryCache::from_trajectory."""
    lng_rad = [RAD * p[0] for p in traj]
    lat_rad = [RAD * p[1] for p in traj]
    cos_lat = [math.cos(r) for r in lat_rad]
    return lng_rad, lat_rad, cos_lat


def _haversine_cached(c1, i, c2, j):
    """Bit-exact clone of great_circle_distance_cached."""
    lng1_rad, lat1_rad, cos_lat1 = c1
    lng2_rad, lat2_rad, cos_lat2 = c2
    dlat = lat2_rad[j] - lat1_rad[i]
    dlon = lng2_rad[j] - lng1_rad[i]
    sin_dlat_half = math.sin(dlat * 0.5)
    sin_dlon_half = math.sin(dlon * 0.5)
    a = (
        sin_dlat_half * sin_dlat_half
        + cos_lat1[i] * cos_lat2[j] * sin_dlon_half * sin_dlon_half
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c


def paper_edr(t1, t2, eps: float, type_d: str) -> float:
    """EDR per Definition 2 (index base case, `<=` matching, /max).

    The point-distance kernels replicate the Rust implementation operation by
    operation (scalar IEEE double arithmetic) so comparisons exactly at the
    eps boundary classify identically on both sides.
    """
    n, m = len(t1), len(t2)
    if n == 0 or m == 0:
        return 1.0

    if type_d == "euclidean":
        cost = [[0.0 if _euclid(p, q) <= eps else 1.0 for q in t2] for p in t1]
    else:
        c1 = _spherical_caches(t1)
        c2 = _spherical_caches(t2)
        cost = [
            [0.0 if _haversine_cached(c1, i, c2, j) <= eps else 1.0 for j in range(m)]
            for i in range(n)
        ]

    # DP with pi[i][0] = i, pi[0][j] = j
    prev = list(range(m + 1))  # row 0: [0, 1, ..., m]
    prev = [float(v) for v in prev]
    for i in range(1, n + 1):
        curr = [float(i)] + [0.0] * m
        cost_row = cost[i - 1]
        for j in range(1, m + 1):
            curr[j] = min(
                prev[j] + 1.0,
                curr[j - 1] + 1.0,
                prev[j - 1] + cost_row[j - 1],
            )
        prev = curr
    return prev[m] / max(n, m)


def rewrite_metainfo() -> None:
    """Make py_tests/data/metainfo/edr.jsonl dual-track (idempotent).

    Legacy cython rows (algorithm "edr") are renamed to "edr_compat_traj_dist"
    (they stay the compat baseline), and paper rows (implemented_by "paper",
    sample_file under paper_samples/) are appended for the same eps grid.
    """
    import json

    path = DATA / "metainfo" / "edr.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    cython_rows, paper_rows = [], []
    for row in rows:
        if row.get("implemented_by") == "paper":
            continue  # regenerated below
        if row.get("algorithm") == "edr":
            row = dict(row, algorithm="edr_compat_traj_dist")
        cython_rows.append(row)
    for row in cython_rows:
        paper_rows.append(
            dict(
                row,
                algorithm="edr",
                implemented_by="paper",
                sample_file=row["sample_file"].replace(
                    "cython_samples/", "paper_samples/"
                ),
            )
        )

    out = cython_rows + paper_rows
    path.write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in out) + "\n")
    print(
        f"metainfo rewritten: {len(cython_rows)} compat + {len(paper_rows)} paper rows"
    )


def main() -> None:
    src_dir = DATA / "cython_samples"
    out_dir = DATA / "paper_samples"
    out_dir.mkdir(exist_ok=True)

    files = sorted(src_dir.glob("edr_*.parquet"))
    if not files:
        raise SystemExit(
            "no cython EDR samples found; run generate_all_test_cases.sh first"
        )

    total = 0
    differing = 0
    for path in files:
        stem = path.stem  # edr_<type>_eps_<value>
        parts = stem.split("_")
        type_d = parts[1]
        eps = float(parts[3])
        assert type_d in ("euclidean", "spherical"), f"unexpected sample name: {stem}"

        table = pq.read_table(path)
        distances = [
            paper_edr(row["traj1"], row["traj2"], eps, type_d)
            for row in table.to_pylist()
        ]

        old = table.column("distance").to_pylist()
        differing += sum(1 for a_, b_ in zip(old, distances) if abs(a_ - b_) > 1e-9)
        total += len(distances)

        out = pa.table(
            {
                "traj1": table.column("traj1"),
                "traj2": table.column("traj2"),
                "distance": pa.array(distances, type=pa.float64()),
            }
        )
        pq.write_table(out, out_dir / path.name)
        print(f"wrote paper_samples/{path.name} ({len(distances)} rows)")

    print(f"total rows: {total}, differing from cython (bug fixed): {differing}")


if __name__ == "__main__":
    if "--rewrite-metainfo" in sys.argv:
        rewrite_metainfo()
    else:
        main()
