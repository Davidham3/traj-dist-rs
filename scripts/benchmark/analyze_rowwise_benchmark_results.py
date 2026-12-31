#!/usr/bin/env python3
"""Render an external Python rowwise report from one complete measurement run."""

import argparse
import os
import re
from pathlib import Path
from statistics import median
from time import time_ns
from uuid import UUID

from benchmark_provenance import (
    _sha256_file,
    ensure_output_not_input,
    write_report_atomic,
)
from benchmark_rowwise_traj_dist import (
    CAPTURE_FORMAT,
    CASES,
    DEFAULT_RUNS,
    DEFAULT_WARMUPS,
    chunks,
    read_json,
    utc_timestamp,
)
from generate_rowwise_baseline import (
    APPROVED_PORTO_SHA256,
    BASELINE,
    BASELINE_METADATA,
    DEFAULT_ROWS,
    DEFAULT_SEED,
    ROOT,
    RUN_ID_ENV,
    source_label,
)


def validate_run_context(meta, runs):
    run_id = meta.get("run_id")
    if not isinstance(run_id, str) or UUID(hex=run_id).hex != run_id:
        raise ValueError(
            "Missing or invalid external run ID; rerun the benchmark for v2 captures"
        )
    if os.environ.get(RUN_ID_ENV, run_id) != run_id:
        raise ValueError("External run ID does not match this invocation")
    latest = time_ns()
    previous_end = 0
    for name, artifact in (("baseline", meta), *runs.items()):
        provenance = artifact if name == "baseline" else artifact["provenance"]
        if artifact.get("run_id") != run_id or provenance.get("run_id") != run_id:
            raise ValueError(f"{name} run ID does not match the baseline run ID")
        if not meta.get("hostname") or any(
            field not in provenance
            or field not in meta
            or provenance[field] != meta[field]
            for field in ("hostname", "conditions")
        ):
            raise ValueError(f"{name} hostname or conditions do not match the baseline")
        start, end = artifact.get("started_ns"), artifact.get("finished_ns")
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 < start < end <= latest
            or start < previous_end
            or (
                name != "baseline"
                and provenance.get("timestamp_utc") != utc_timestamp(start)
            )
        ):
            raise ValueError(
                f"{name} has an inconsistent measurement window or timestamp"
            )
        previous_end = end
    return previous_end


# Required kernel modules per benchmark case.  The capture records the
# module file digest keyed by ``kernel.__module__``; this validates module
# identity/digests, not a per-case symbol mapping.
KERNEL_MODULES = {
    "cython": {
        ("dtw", "euclidean"): ("c_e_dtw", "traj_dist.cydist.dtw"),
        ("dtw", "spherical"): ("c_g_dtw", "traj_dist.cydist.dtw"),
        ("discrete_frechet", "euclidean"): (
            "c_discret_frechet",
            "traj_dist.cydist.discret_frechet",
        ),
    },
    "python": {
        ("dtw", "euclidean"): ("e_dtw", "traj_dist.pydist.dtw"),
        ("dtw", "spherical"): ("s_dtw", "traj_dist.pydist.dtw"),
        ("discrete_frechet", "euclidean"): (
            "discret_frechet",
            "traj_dist.pydist.discret_frechet",
        ),
    },
}


def read_run(run_dir):
    meta = read_json(run_dir, BASELINE_METADATA)
    if (
        not isinstance(meta.get("source"), str)
        or not meta["source"].strip()
        or not _valid_sha256(meta.get("source_sha256"))
    ):
        raise ValueError("Invalid or missing baseline source identity")
    digest = meta["baseline_sha256"]
    rows = meta["rows"]
    if rows < 3 or _sha256_file(run_dir / BASELINE) != digest:
        raise ValueError("Invalid aligned baseline")
    runs = {
        name: read_json(run_dir, f"{name}.json")
        for name in ("cython", "python", "rust")
    }
    meta["run_finished_ns"] = validate_run_context(meta, runs)
    if meta.get("source_label") != source_label(meta["source_sha256"]):
        raise ValueError("Baseline source label does not match its digest")
    warmups, samples = runs["rust"]["warmups"], runs["rust"]["runs"]
    if warmups < 1 or samples < 1 or runs["rust"].get("parity") != "bitwise":
        raise ValueError("Missing timing samples, warmups or bitwise parity precheck")
    medians = {}
    provenance = {}
    for name, raw in runs.items():
        if (
            raw["format"],
            raw["source_sha256"],
            raw["baseline_sha256"],
            raw["rows"],
            raw["warmups"],
            raw["runs"],
        ) != (CAPTURE_FORMAT, meta["source_sha256"], digest, rows, warmups, samples):
            raise ValueError(
                f"{name} timings were not collected for this baseline and timing configuration"
            )
        provenance[name] = raw["provenance"]
        _validate_implementation_identity(name, provenance[name])
        expected = {(*case, "scalar_loop", None) for case in CASES}
        if name == "rust":
            expected.update(
                (*case, method, chunk)
                for case in CASES
                for method in ("rowwise_serial", "rowwise_parallel")
                for chunk in chunks(rows)
            )
        medians[name] = values = {}
        for result in raw["results"]:
            key = (
                result["algorithm"],
                result["distance_type"],
                result["method"],
                result["chunk"],
            )
            times = result["samples_ns"]
            if (
                key not in expected
                or key in values
                or len(times) != samples
                or any(type(t) is not int or t <= 0 for t in times)
            ):
                raise ValueError(f"Invalid or duplicate {name} timing row: {key}")
            values[key] = median(times)
        if expected != values.keys():
            raise ValueError(f"Incomplete {name} benchmark matrix")
    return meta, warmups, samples, provenance, medians


def _validate_implementation_identity(name, provenance):
    implementation, baseline, benchmark = {
        "rust": ("traj-dist-rs", None, "rowwise_external"),
        "cython": ("traj-dist", "cython", "rowwise_external"),
        "python": ("traj-dist", "python", "rowwise_external"),
    }[name]
    actual = (
        provenance.get("implementation"),
        provenance.get("baseline_implementation"),
        provenance.get("benchmark"),
    )
    if name == "rust":
        valid = (
            actual[0] == implementation and actual[1] is None and actual[2] == benchmark
        )
    else:
        valid = actual == (implementation, baseline, benchmark)
    if not valid:
        raise ValueError(f"{name} capture implementation/provenance mismatch")


def _valid_sha256(value):
    return (
        isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None
    )


def _validate_kernel_modules(name, provenance):
    modules = provenance.get("kernel_modules")
    if not isinstance(modules, dict) or not modules:
        raise ValueError(f"Publication requires {name} kernel module SHA-256 digests")
    for module, entry in modules.items():
        if (
            not isinstance(module, str)
            or not module
            or not isinstance(entry, dict)
            or not _valid_sha256(entry.get("sha256"))
        ):
            raise ValueError(
                f"Publication requires recorded SHA-256 digests for {name} kernel module {module!r}"
            )
    required = {module for _, module in KERNEL_MODULES[name].values()}
    missing = sorted(required - modules.keys())
    if missing:
        raise ValueError(
            f"Publication requires {name} kernel module digests for "
            f"{sorted(required)}; missing {missing}"
        )
    return modules


def format_ms(ns):
    return f"{ns / 1e6:.6f}"


def render_report(run_dir, kind, meta, warmups, samples, provenance, medians):
    rows = meta["rows"]
    rust = provenance["rust"]
    conditions = rust.get("conditions")
    if kind == "publication" and meta["source_sha256"] != APPROVED_PORTO_SHA256:
        raise ValueError(
            f"Publication requires the approved Porto pickle (SHA-256 {APPROVED_PORTO_SHA256})"
        )
    if kind == "publication" and (
        rows != DEFAULT_ROWS
        or meta["seed"] != DEFAULT_SEED
        or warmups < DEFAULT_WARMUPS
        or samples < DEFAULT_RUNS
        or not (conditions or "").strip()
        or not (rust.get("source_commit") or "").strip()
    ):
        raise ValueError(
            "Publication requires default rows/seed, at least the default warmups/samples, "
            "recorded uncontended conditions and candidate source identity"
        )
    if kind == "publication":
        if not _valid_sha256(rust.get("extension_sha256")):
            raise ValueError(
                "Publication requires a recorded candidate extension SHA-256 digest"
            )
        for name in ("cython", "python"):
            _validate_kernel_modules(name, provenance[name])
    lines = [
        "# External Python Rowwise Performance",
        "",
        "> **Verification only.** This run is not a controlled publication measurement."
        if kind == "verification"
        else "> **Publication measurement.** Conditions below are operator-attested.",
        "",
        "This report compares **aligned pairs**, not all-pairs `pdist`/`cdist`. "
        "It is separate from the native Rust rowwise benchmark and the 2.0 performance and Scratch reports.",
        "",
        f"- Sample: {rows:,} aligned pairs, seed {meta['seed']}; sampled {2 * rows:,} distinct track indices "
        f"without replacement from {meta['eligible_tracks']:,} finite 2D tracks of 3–64 points. "
        "Consecutive sampled indices form each ordered pair. "
        f"Measured length range: {meta['min_points']}–{meta['max_points']}; "
        f"{meta['unequal_length_pairs']:,} unequal-length pairs; {meta['point_pairs']:,} point pairs.",
        f"- Source: {meta['source_label']} (`{meta['source']}`). Pickle SHA-256: `{meta['source_sha256']}`; "
        f"aligned parquet SHA-256: `{meta['baseline_sha256']}`.",
        f"- Timing: total wall-clock median per invocation (warm-ups: {warmups}; samples per method: {samples}). "
        "All methods materialize a `float64` result vector. Parquet reads, conversion to C-contiguous NumPy arrays, "
        "metric construction, correctness checks and disposal of the returned vector are outside the timer. "
        "Rowwise includes its one-time input collection/borrowing, validation, compute and output allocation; "
        "scalar loops include Python iteration, per-pair calls (PyO3 plus `DpResult.distance` for Rust) and output construction. "
        "No separate conversion-only or kernel-only timing is inferred.",
        "- Comparability: DTW Euclidean/Spherical and Discrete Fréchet Euclidean only. "
        "The upstream Discrete Fréchet kernel lacks a spherical variant. The 2.0 upstream naming mapping is retained; "
        "EDR/ERP compat variants are not in this matrix. Continuous Fréchet, LCSS strict/inclusive and "
        "spherical SSPD/Hausdorff (KI-17), SOWD (including shared lattices) and other libraries are excluded. "
        "Every Rust rowwise configuration matched the Rust scalar loop bitwise before sampling. "
        "Upstream results were checked for finiteness, not cross-implementation bitwise equality.",
        "",
        "## Scalar loops (ms)",
        "",
        "| Algorithm | Distance | Upstream Cython | Upstream Python | Rust Python API |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for algo, distance in CASES:
        key = (algo, distance, "scalar_loop", None)
        cython, python, scalar = (
            format_ms(medians[impl][key]) for impl in ("cython", "python", "rust")
        )
        lines.append(f"| {algo} | {distance} | {cython} | {python} | {scalar} |")
    lines.extend(
        [
            "",
            "## Rowwise configurations",
            "",
            "Speedups are the named scalar loop's median divided by the rowwise median (higher is better). "
            "Each ratio compares exactly the same aligned workload; no cross-algorithm average is computed.",
            "",
            "| Algorithm | Distance | Mode | Chunk | Median (ms) | Cython / rowwise | Python / rowwise | Rust scalar / rowwise |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for algo, distance in CASES:
        key = (algo, distance, "scalar_loop", None)
        for mode in ("serial", "parallel"):
            for chunk in chunks(rows):
                value = medians["rust"][algo, distance, f"rowwise_{mode}", chunk]
                ratios = " | ".join(
                    f"{medians[impl][key] / value:.2f}×"
                    for impl in ("cython", "python", "rust")
                )
                lines.append(
                    f"| {algo} | {distance} | {mode} | {chunk or 'auto'} | {format_ms(value)} | {ratios} |"
                )
    lines.extend(
        [
            "",
            "## Provenance and raw artifacts",
            "",
            f"- Run ID: `{meta['run_id']}`; capture window UTC: {utc_timestamp(meta['started_ns'])} "
            f"to {utc_timestamp(meta['run_finished_ns'])}; host: `{meta['hostname']}`.",
            f"- Conditions: {conditions or 'not recorded'}.",
            f"- Candidate source identifier: `{rust.get('source_commit') or 'not recorded'}`.",
            f"- Candidate extension SHA-256: `{rust['extension_sha256']}`.",
            f"- Baseline generator (Python {meta['python_version']}): `{meta['command']}`.",
            f"- Raw run directory: `{run_dir.name}` (normally under the gitignored "
            "`benchmark_output/rowwise_external/`). Archive the whole directory before running the 2.0 pipeline "
            "or cleaning `benchmark_output/`; it contains `run.log`, input parquet, paired indices and raw samples.",
            "",
        ]
    )
    for name, runtime in provenance.items():
        lines.extend(
            [
                f"### {name}",
                "",
                f"- `{runtime['distribution_name']} {runtime['distribution_version']}`; "
                f"Python {runtime['python_version']}; NumPy {runtime['numpy_version']}; PyArrow {runtime['pyarrow_version']}.",
                f"- {runtime['timestamp_utc']}; `{runtime['platform']}`, `{runtime['processor']}`; "
                f"affinity `{runtime['cpu_affinity']}`, start load `{runtime['loadavg_at_start']}`.",
                f"- Thread environment: `{runtime['thread_env']}` (unset means runtime default).",
                f"- Command: `{runtime['command']}`.",
            ]
        )
        for module, identity in runtime.get("kernel_modules", {}).items():
            lines.append(f"- Loaded kernel `{module}` SHA-256: `{identity['sha256']}`.")
        lines.append("")
    lines.extend(
        [
            "Full runs are informational release evidence, not a CI gate. "
            "Run in an uncontended window with recorded build and host conditions for publication.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="Default: rowwise_performance.md in the run directory (verification) or mk_docs/docs (publication)",
    )
    parser.add_argument(
        "--kind", choices=("verification", "publication"), default="verification"
    )
    args = parser.parse_args()
    report_dir = ROOT / "mk_docs/docs" if args.kind == "publication" else args.run_dir
    output = args.output or report_dir / "rowwise_performance.md"
    meta = read_json(args.run_dir, BASELINE_METADATA)
    ensure_output_not_input(
        output,
        [
            args.run_dir / name
            for name in (
                BASELINE_METADATA,
                BASELINE,
                "cython.json",
                "python.json",
                "rust.json",
                "run.log",
            )
        ]
        + [meta.get("source")],
    )
    report = render_report(args.run_dir, args.kind, *read_run(args.run_dir))
    write_report_atomic(output, report)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
