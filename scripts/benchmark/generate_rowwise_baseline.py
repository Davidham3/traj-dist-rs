#!/usr/bin/env python3
"""Sample a dedicated, bounded set of aligned pairs from the trusted Porto pickle."""

import argparse
import hashlib
import os
import pickle
import platform
import random
import shlex
import socket
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from benchmark_provenance import _sha256_file, write_provenance
from generate_baseline_trajectories import save_to_parquet

ROOT = Path(__file__).resolve().parents[2]
BASELINE = "rowwise_baseline.parquet"
BASELINE_METADATA = "rowwise_baseline.json"
DEFAULT_ROWS = 1000
DEFAULT_SEED = 42
APPROVED_PORTO_SHA256 = (
    "928801a6c2facdfb709a47bd9b79e4d9abee3c773e356555bcf932d846a84343"
)
RUN_ID_ENV = "ROWWISE_RUN_ID"


def source_label(digest):
    return "Porto" if digest == APPROVED_PORTO_SHA256 else "alternate pickle"


def run_context(run_id):
    return {
        "run_id": run_id,
        "hostname": socket.gethostname(),
        "conditions": os.environ.get("BENCHMARK_CONDITIONS"),
    }


def main():
    started_ns = time.time_ns()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=ROOT.parent / "traj-dist/data/benchmark_trajectories.pkl",
    )
    parser.add_argument(
        "--kind", choices=("verification", "publication"), default="verification"
    )
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    # Only load a local, trusted pickle (the sibling checkout by default).
    source = args.source.resolve()
    source_bytes = source.read_bytes()
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    if args.kind == "publication" and source_sha256 != APPROVED_PORTO_SHA256:
        parser.error(
            f"publication requires the approved Porto pickle (SHA-256 {APPROVED_PORTO_SHA256})"
        )
    run_id = os.environ.get(RUN_ID_ENV) or uuid.uuid4().hex
    # Load exactly the bytes we identified above, even if the path changes.
    tracks = pickle.loads(source_bytes, encoding="latin1")
    eligible = [
        i
        for i, track in enumerate(tracks)
        if 3 <= len(track) <= 64
        and np.shape(track) == (len(track), 2)
        and np.isfinite(track).all()
    ]
    if not 3 <= args.rows <= len(eligible) // 2:
        parser.error(f"--rows must be in [3, {len(eligible) // 2}] for this source")
    indices = random.Random(args.seed).sample(eligible, 2 * args.rows)
    pairs = [(tracks[a], tracks[b]) for a, b in zip(indices[::2], indices[1::2])]
    baseline = args.output_dir / BASELINE
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_to_parquet(pairs, baseline)
    lengths = [len(tracks[i]) for i in indices]
    write_provenance(
        args.output_dir,
        BASELINE_METADATA,
        {
            **run_context(run_id),
            "started_ns": started_ns,
            "finished_ns": time.time_ns(),
            "command": shlex.join([sys.executable, *sys.argv]),
            "python_version": platform.python_version(),
            "source": str(source),
            "source_sha256": source_sha256,
            "source_label": source_label(source_sha256),
            "baseline_sha256": _sha256_file(baseline),
            "seed": args.seed,
            "rows": args.rows,
            "eligible_tracks": len(eligible),
            "min_points": min(lengths),
            "max_points": max(lengths),
            "unequal_length_pairs": sum(len(a) != len(b) for a, b in pairs),
            "point_pairs": sum(len(a) * len(b) for a, b in pairs),
            "source_indices": list(zip(indices[::2], indices[1::2])),
        },
    )


if __name__ == "__main__":
    main()
