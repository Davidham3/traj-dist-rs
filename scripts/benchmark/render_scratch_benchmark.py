#!/usr/bin/env python3
"""Render the Scratch row-loop benchmark report from `cargo bench --bench row_loop`.

Usage (from the repository root, with the candidate project's venv active):

    mkdir -p benchmark_output
    cargo bench --bench row_loop > benchmark_output/row_loop_benchmark.txt 2>&1
    python scripts/benchmark/render_scratch_benchmark.py

The report keeps the measured table and provenance; the raw stdout remains in
the gitignored `benchmark_output/` directory rather than being committed.
"""

import argparse
import importlib.metadata
import re
import subprocess
import time
from pathlib import Path

from benchmark_provenance import host_environment

ROW_RE = re.compile(
    r"^(?P<algorithm>.+?)\s+(?P<length>\d+)\s+(?P<rows>\d+)\s+"
    r"(?P<reused>\S+)\s+(?P<fresh>\S+)\s+(?P<ratio>\d+\.\d+)x"
    r"\s+\(n=(?P<samples>\d+)\)$"
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    project_root = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root / "benchmark_output" / "row_loop_benchmark.txt",
        help="Raw stdout from `cargo bench --bench row_loop`",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / "mk_docs" / "docs" / "scratch_benchmark.md",
        help="Markdown report path",
    )
    parser.add_argument(
        "--command",
        default="cargo bench --bench row_loop",
        help="Command that produced the raw stdout (recorded in provenance)",
    )
    return parser.parse_args()


def parse_rows(text: str):
    rows = []
    header_seen = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("algorithm/type"):
            header_seen = True
            continue
        if not header_seen:
            continue
        match = ROW_RE.match(stripped)
        if match:
            row = match.groupdict()
            row["ratio_value"] = float(row["ratio"])
            rows.append(row)
    if not rows:
        raise ValueError("No row_loop result rows found in benchmark output")
    return rows


def rustc_version() -> str:
    try:
        return subprocess.check_output(
            ["rustc", "--version"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def package_version() -> str:
    try:
        return importlib.metadata.version("traj-dist-rs")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def render_report(rows, input_path: Path, command: str) -> str:
    environment = host_environment()
    version = package_version()
    measured_date = time.strftime("%Y-%m-%d", time.gmtime())
    source_commit = environment.get("source_commit") or "not recorded"
    conditions = environment.get("conditions")
    if conditions:
        conditions = str(conditions).strip()
        if not conditions.endswith((".", "!", "?")):
            conditions += "."
    else:
        conditions = (
            "not recorded in benchmark provenance; treat results as same-host "
            "relative ratios"
        )
    header = [
        f"# Scratch Row-Loop Benchmark (traj-dist-rs {version})",
        "",
        f"> **Provenance.** Measured with `traj-dist-rs {version}` on {measured_date} "
        f"(source commit recorded by harness: `{source_commit}`), on "
        f"`{environment.get('processor', 'unknown')}`, "
        f"{environment.get('platform', 'unknown')}, {rustc_version()}. "
        f"Command: `{command}`. Raw stdout (`{input_path.name}`) stays locally "
        "under the gitignored `benchmark_output/` directory and is not shipped.",
        ">",
        f"> Host/runtime: Python {environment.get('python_version', 'unknown')}, "
        f"CPU affinity {environment.get('cpu_affinity', 'unknown')}, "
        f"RAYON_NUM_THREADS={environment.get('rayon_num_threads') or 'unset'}, "
        f"loadavg at start `{environment.get('loadavg_at_start', 'unknown')}`. "
        f"Recorded host power conditions (operator-supplied or absent; not an OS "
        f"effective-power telemetry claim): {conditions}",
        "",
        "This benchmark measures row-at-a-time Rust computation with one caller-owned "
        "`Scratch` reused across the rows (`Metric::distance_with_scratch`) versus "
        "allocating fresh state for each row via `Metric::distance`. Each row is a "
        "fixed pair of trajectories of the stated length; a case runs 64 rows for "
        "length 64 and 16 rows for length 256. Timings are median runtimes and the "
        "ratio shown is the median paired `reused / fresh` ratio (lower is better).",
        "",
        "The benchmark asserts bitwise equality of the reused and fresh results before "
        "timing. DP-dominated workloads are close to 1.0x; ratios on individual runs "
        "can move by roughly 10% from run-to-run noise. Allocation-heavy cases (large "
        "SSPD/Hausdorff point tables) and small administrative allocations (SOWD) show "
        "the clearest reuse benefit.",
        "",
        "| algorithm/type | length | rows | reused | fresh | reused/fresh | samples |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]

    for row in rows:
        header.append(
            f"| {row['algorithm']} | {row['length']} | {row['rows']} | "
            f"{row['reused']} | {row['fresh']} | {row['ratio']}x | "
            f"{row['samples']} |"
        )

    best = sorted(rows, key=lambda row: (row["ratio_value"], row["algorithm"]))[:3]
    best_text = ", ".join(
        f"`{row['algorithm']}` at {row['length']} points ({row['ratio']}x)"
        for row in best
    )
    interpretation = [
        "",
        "## Interpretation",
        "",
        f"- The clearest reuse gains in this run (lowest reused/fresh ratios): {best_text}.",
        "- Compute-bound DP and geometry-heavy cases stay near 1.0x in general: the "
        "row-loop API removes allocator calls but does not change their arithmetic.",
        "- Small differences near 1.0x can be run-to-run noise; compare results from the "
        "same host and power profile rather than across machines or profiles.",
        "",
        "The full external comparison against `traj-dist (Cython)` and `traj-dist (Python)` "
        "is in [performance.md](performance.md) and is regenerated independently by "
        "`scripts/benchmark/run_benchmark.sh`; see the "
        "[Benchmark Reproduction Guide](benchmark_guide.md).",
        "",
    ]
    return "\n".join(header + interpretation)


def main():
    args = parse_args()
    text = args.input.read_text(encoding="utf-8")
    rows = parse_rows(text)
    report = render_report(rows, args.input, args.command)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(f"Wrote {args.output} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
