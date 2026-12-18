"""Generate SOWD golden fixtures from upstream traj-dist (Cython ground truth).

Format (consumed by tests/sowd_golden.rs), whitespace separated:
  # comment lines
  @pair <index> prec=<p>
  t <lon>,<lat> <lon>,<lat> ...        # trajectory 1 (repr float, round-trips)
  t <lon>,<lat> ...                    # trajectory 2
  c <x>,<y> ...                        # upstream cell path of trajectory 1
  c <x>,<y> ...                        # upstream cell path of trajectory 2
  d <sowd value as repr(float)>        # upstream c_sowd_grid on the sliced cells
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import traj_dist.distance as tdist
from traj_dist.cydist.sowd import c_sowd_grid
from traj_dist.pydist import linecell as linec

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("out", type=str, help="Output fixture path")
parser.add_argument(
    "--traj-data",
    type=str,
    default="../traj-dist/data/benchmark_trajectories.pkl",
    help="Trajectory data file (relative to the traj-dist-rs root)",
)
args = parser.parse_args()
OUT = args.out

PKL = Path(args.traj_data)
if not PKL.exists():
    # Fall back to a script-location-relative path so the script runs from
    # anywhere (same convention as scripts/generate_test_case.py).
    PKL = (
        Path(__file__).resolve().parent.parent.parent
        / "traj-dist"
        / "data"
        / "benchmark_trajectories.pkl"
    )
with open(PKL, "rb") as f:
    bench = pickle.Unpickler(f, encoding="latin1").load()
# ---- corpus -------------------------------------------------------------
synthetic = [
    (  # east-bound with a bump (lon-major dominant)
        [[0.001, 0.001], [0.02, 0.011], [0.041, 0.001]],
        [[0.001, 0.006], [0.02, 0.016], [0.051, 0.006]],
    ),
    (  # north-bound dominant (lat-major branch)
        [[0.001, 0.001], [0.006, 0.02], [0.001, 0.041]],
        [[0.006, 0.001], [0.011, 0.02], [0.006, 0.051]],
    ),
    (  # coiling path: revisits cells (offset off 0.0: exact geohash split ties
        # differ between geohash2 and the geohash crate, see dev-notes)
        [
            [0.01, 0.01],
            [0.06, 0.01],
            [0.06, 0.06],
            [0.01, 0.06],
            [0.01, 0.03],
            [0.04, 0.03],
        ],
        [[0.02, 0.02], [0.05, 0.02], [0.05, 0.05], [0.02, 0.05]],
    ),
    (  # reversed direction pair (decroissant branches)
        [[0.05, 0.05], [0.03, 0.03], [0.01, 0.04]],
        [[0.045, 0.04], [0.02, 0.02], [0.015, 0.045]],
    ),
]

rng = np.random.default_rng(20261218)
idx = rng.choice(len(bench), size=(10, 2))
real = []
for a, b in idx:
    ta = np.asarray(bench[a], dtype=float)[:12]
    tb = np.asarray(bench[b], dtype=float)[:12]
    real.append((ta.tolist(), tb.tolist()))

corpus = []
for prec in (3, 5, 7):
    for ta, tb in synthetic:
        corpus.append((prec, np.asarray(ta, float), np.asarray(tb, float)))
for prec in (3, 5, 7):
    for ta, tb in real:
        corpus.append((prec, np.asarray(ta, float), np.asarray(tb, float)))

# ---- emit ---------------------------------------------------------------
lines = ["# SOWD golden fixtures generated from traj-dist Cython + pydist.linecell"]
n_value_mismatch = 0
for i, (prec, ta, tb) in enumerate(corpus):
    cells, *_ = linec.trajectory_set_grid([ta, tb], prec)
    c1 = np.array(cells[0])[:, :2]
    c2 = np.array(cells[1])[:, :2]
    golden = c_sowd_grid(c1.astype("long"), c2.astype("long"))
    entry = tdist.sowd_grid(ta, tb, type_d="spherical", converted=False, precision=prec)
    if not (golden == entry or (np.isnan(golden) and np.isnan(entry))):
        n_value_mismatch += 1
        print(f"WARN pair {i}: c_sowd_grid {golden} != public entry {entry}")
    lines.append(f"@pair {i} prec={prec}")
    lines.append("t " + " ".join(f"{repr(x)},{repr(y)}" for x, y in ta))
    lines.append("t " + " ".join(f"{repr(x)},{repr(y)}" for x, y in tb))
    lines.append("c " + " ".join(f"{x},{y}" for x, y in c1))
    lines.append("c " + " ".join(f"{x},{y}" for x, y in c2))
    lines.append(f"d {repr(float(golden))}")

# ---- shared-lattice set records ------------------------------------------
# Upstream's intended batch flow: one lattice over the whole set, pairwise
# c_sowd_grid on the resulting cell paths (its pdist(metric="sowd_grid")
# plumbing is broken, so drive the kernels directly).
sets = [
    [
        np.asarray(synthetic[0][0], float),
        np.asarray(synthetic[0][1], float),
        np.asarray(synthetic[2][0], float),
        np.asarray(synthetic[2][1], float),
    ],
    list(real[i][0] for i in range(3)),
]
set_corpus = []
for s in sets:
    set_corpus.append((3, [np.asarray(t, float) for t in s]))
    set_corpus.append((5, [np.asarray(t, float) for t in s]))

n_sets = 0
for si, (prec, traj_set) in enumerate(set_corpus):
    cells, *_ = linec.trajectory_set_grid(traj_set, prec)
    cell_paths = [np.array(c)[:, :2].astype("long") for c in cells]
    lines.append(f"@set {si} prec={prec} n={len(traj_set)}")
    for t in traj_set:
        lines.append("t " + " ".join(f"{repr(x)},{repr(y)}" for x, y in t))
    for c in cell_paths:
        lines.append("c " + " ".join(f"{x},{y}" for x, y in c))
    upper = [
        repr(float(c_sowd_grid(cell_paths[i], cell_paths[j])))
        for i in range(len(cell_paths))
        for j in range(i + 1, len(cell_paths))
    ]
    lines.append("m " + " ".join(upper))
    n_sets += 1

with open(OUT, "w") as f:
    f.write("\n".join(lines) + "\n")
print(
    f"wrote {len(corpus)} golden pairs and {n_sets} golden sets to {OUT}; "
    f"c_sowd vs entry mismatches: {n_value_mismatch}"
)
