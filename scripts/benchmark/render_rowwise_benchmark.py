#!/usr/bin/env python3
"""Render native Task 9B TSV and optional Task 9A diagnostic logs as Markdown."""

import argparse
from pathlib import Path

from benchmark_provenance import (
    _sha256_file,
    ensure_output_not_input,
    write_report_atomic,
)

ROOT = Path(__file__).resolve().parents[2]
SECTIONS = {"dp_end_to_end": "DP end to end", "sowd_end_to_end": "SOWD end to end"}
FULL_NATIVE_MINIMUMS = {
    "small_rows": 1000,
    "large_rows": 5000,
    "sowd_rows": 128,
    "requested_intermediate_chunk": 32,
    "warmups": 1,
    "samples": 5,
}


def _ragged_summary(rows):
    values = []
    for residue in range(min(rows, 57)):
        values.append(8 + residue)
        values.append(8 + ((residue * 17 + 11) % 57))
    return min(values), max(values), 0


def _skewed_summary(rows):
    heavy_rows = max(0, min(rows // 4 + 4, rows) - rows // 4)
    if heavy_rows == rows:
        return 256, 256, heavy_rows
    if heavy_rows == 0:
        return 16, 16, 0
    return 16, 256, heavy_rows


def expected_workloads(meta):
    """Exact shape/length summary emitted by benches/rowwise.rs."""
    small = int(meta.get("small_rows", "0"))
    large = int(meta.get("large_rows", "0"))
    sowd = int(meta.get("sowd_rows", "0"))
    return {
        "uniform_l16_small": ("uniform", small, 16, 16, 0),
        "uniform_l16_large": ("uniform", large, 16, 16, 0),
        "uniform_l64_small": ("uniform", small, 64, 64, 0),
        "uniform_l64_large": ("uniform", large, 64, 64, 0),
        "ragged_large": ("ragged", large, *_ragged_summary(large)),
        "skewed_large": ("skewed", large, *_skewed_summary(large)),
        "sowd_local": ("local", sowd, 8, 8, 0),
    }


def capture_class(meta):
    """Classify a capture by its actual timing configuration, not just QUICK."""
    if meta.get("quick") == "true":
        return "quick"
    try:
        full = all(
            int(meta.get(key, "0")) >= minimum
            for key, minimum in FULL_NATIVE_MINIMUMS.items()
        )
    except (TypeError, ValueError):
        return "custom"
    return "full" if full else "custom"


def validate_matrix(meta, workloads, groups):
    size_keys = ("small_rows", "large_rows", "sowd_rows")
    small, large, sowd = (int(meta.get(key, "0")) for key in size_keys)
    requested = int(meta.get("requested_intermediate_chunk", "0"))
    parallel = meta.get("feature_parallel")
    if (
        min(small, large, sowd) < 3
        or requested < 2
        or parallel not in ("true", "false")
    ):
        raise ValueError("Invalid native workload or feature metadata")
    expected = expected_workloads(meta)
    try:
        actual = {
            key: (
                row["shape"],
                int(row["rows"]),
                int(row["min_points"]),
                int(row["max_points"]),
                int(row["heavy_rows"]),
            )
            for key, row in workloads.items()
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid native workload summary metadata") from exc
    if expected != actual:
        raise ValueError(
            "Native workload matrix does not match captured configuration or length rules"
        )

    dp, sowd = set(), set()
    for workload, row in workloads.items():
        methods = [("rowwise_serial", "auto")]
        if workload == "sowd_local":
            if parallel == "true":
                methods.append(("rowwise_parallel", "auto"))
            sowd.update(
                (workload, "SOWD/spherical", precision, scope, *method)
                for precision in ("5", "7")
                for scope in ("auto", "shared", "per_pair")
                for method in methods
            )
        else:
            methods.append(("native_scratch", "-"))
            if parallel == "true":
                n = int(row["rows"])
                methods.extend(
                    ("rowwise_parallel", chunk)
                    for chunk in ("auto", "1", str(min(requested, n - 1)), str(n))
                )
            dp.update(
                (workload, f"{algorithm}/{distance}", "-", "-", *method)
                for algorithm in ("DTW", "Discrete Frechet")
                for distance in ("euclidean", "spherical")
                for method in methods
            )
    for section, expected in (("dp_end_to_end", dp), ("sowd_end_to_end", sowd)):
        actual = groups[section]
        missing, extra = expected - actual.keys(), actual.keys() - expected
        if missing or extra:
            raise ValueError(
                f"Invalid {section} matrix: missing {sorted(missing)}, extra {sorted(extra)}"
            )
        for key, row in actual.items():
            claimed = row["serial_over_parallel"]
            if key[-2] != "rowwise_parallel":
                if claimed != "-":
                    raise ValueError(f"Unexpected serial/parallel ratio for {key}")
                continue
            serial = actual[(*key[:-2], "rowwise_serial", "auto")]
            ratio = int(serial["median_ns"]) / int(row["median_ns"])
            # The Rust TSV rounds to three decimals after converting durations
            # to f64 seconds; tolerate half a last-place unit plus FP error.
            if claimed == "-" or not abs(float(claimed) - ratio) <= 0.0005000001:
                raise ValueError(
                    f"Inconsistent serial/parallel ratio for {key}: {claimed} vs {ratio:.3f}"
                )
            row["serial_over_parallel"] = f"{ratio:.3f}"


def parse_benchmark(path):
    meta, schemas, workloads, groups = {}, {}, {}, {}
    precheck, section = False, None
    for line in path.read_text(encoding="utf-8").splitlines():
        record, *values = line.split("\t")
        if "elapsed_ns" in meta and record in (
            "meta",
            "precheck",
            "workload_columns",
            "workload",
            "result_columns",
            "section",
            "result",
        ):
            raise ValueError("Native benchmark record follows elapsed_ns")
        if record == "meta":
            key, value = values
            if key in meta:
                raise ValueError(f"Duplicate native benchmark metadata: {key}")
            meta[key] = value
        elif record == "precheck":
            if precheck or values != ["passed"]:
                raise ValueError("Expected one successful native benchmark precheck")
            precheck = True
        elif record in ("workload_columns", "result_columns"):
            schemas[record.removesuffix("_columns")] = values
        elif record == "section":
            (section,) = values
            if section not in SECTIONS or section in groups:
                raise ValueError(f"Unexpected native benchmark section: {section}")
            groups[section] = {}
        elif record == "workload":
            row = dict(zip(schemas[record], values, strict=True))
            if row["id"] in workloads:
                raise ValueError(f"Duplicate native workload: {row['id']}")
            workloads[row["id"]] = row
        elif record == "result":
            row = dict(zip(schemas[record], values, strict=True))
            low, med, high, samples = (
                int(row[key]) for key in ("min_ns", "median_ns", "max_ns", "samples")
            )
            key = tuple(
                row[name]
                for name in (
                    "workload",
                    "metric",
                    "precision",
                    "scope",
                    "method",
                    "chunk",
                )
            )
            if (
                not precheck
                or section is None
                or row["workload"] not in workloads
                or key in groups[section]
                or not 0 < low <= med <= high
                or samples != int(meta["samples"])
                or samples < 1
            ):
                raise ValueError(
                    f"Invalid or duplicate native benchmark result: {line}"
                )
            groups[section][key] = row
        # Cargo build/status stderr may have been captured alongside stdout.
    if (
        meta.get("format") != "rowwise_benchmark_v1"
        or meta.get("quick") not in ("true", "false")
        or not precheck
        or int(meta.get("elapsed_ns", "0")) <= 0
        or groups.keys() != SECTIONS.keys()
        or not all(groups.values())
    ):
        raise ValueError(f"Incomplete or unsupported rowwise benchmark capture: {path}")
    validate_matrix(meta, workloads, groups)
    return meta, workloads.values(), groups


def parse_diagnostic(path, mode):
    fixture, checks, measures = {}, {}, {}
    passed = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("test result: ok. 1 passed; 0 failed;"):
            passed = True
        if "rowwise_sowd " not in line:
            continue
        fields = line.split("rowwise_sowd ", 1)[1].split()
        if fields[0] == "check":
            checks = dict(field.split("=", 1) for field in fields[1:])
            continue
        values = dict(field.split("=", 1) for field in fields)
        if "rows" in values:
            if fixture:
                raise ValueError(f"Multiple diagnostics in one capture: {path}")
            fixture = values
            continue
        scope = values.pop("scope")
        if values.pop("mode", mode) != mode:
            raise ValueError(f"Expected a {mode} diagnostic in {path}")
        for key, value in values.items():
            if (scope, key) in measures:
                raise ValueError(f"Duplicate {scope} {key} in {path}")
            measures[scope, key] = value
    expected = {
        "time": (
            ("shared_auto", "prep_median_ns"),
            ("shared_auto", "compute_median_ns"),
            ("shared_auto", "samples"),
            ("shared", "end_to_end_median_ns"),
            ("per_pair", "end_to_end_median_ns"),
        ),
        "memory": (
            ("shared_auto", "prep_peak_incremental_bytes"),
            ("shared_auto", "compute_peak_incremental_bytes"),
        ),
    }
    required = (("shared_auto", "retained_path_bytes"), *expected[mode])
    positive_prefixes = ("shared_auto", "shared", "per_pair")
    positive_keys = {
        "prep_median_ns",
        "compute_median_ns",
        "samples",
        "end_to_end_median_ns",
    }
    if (
        not passed
        or not all(
            checks.get(key) == "ok"
            for key in (
                "shared_expected",
                "auto_equals_shared",
                "per_pair_equals_scalar",
            )
        )
        or any(
            int(fixture.get(key, "0")) <= 0
            for key in ("rows", "points_per_track", "precision")
        )
        or any(
            key not in measures
            or int(measures[key]) < 0
            or (
                mode == "time"
                and key[0] in positive_prefixes
                and key[1] in positive_keys
                and int(measures[key]) == 0
            )
            for key in required
        )
    ):
        raise ValueError(f"Incomplete SOWD {mode} diagnostic: {path}")
    return fixture, [(scope, key, measures[scope, key]) for scope, key in required]


def render_report(args, meta, workloads, groups, diagnostics):
    capture = capture_class(meta)
    power_profile = (meta.get("power_profile") or "").strip().lower()
    if args.kind == "publication" and (
        capture != "full"
        or meta.get("feature_parallel") != "true"
        or not power_profile
        or power_profile == "unknown"
        or not all(
            (value or "").strip()
            for value in (args.command, args.source, args.conditions)
        )
    ):
        raise ValueError(
            "Publication requires a full native capture with parallel enabled, recorded "
            "power profile, command, source identity and uncontended conditions"
        )
    lines = [
        "# Native Rust Rowwise Benchmark",
        "",
        "> **Verification only.** Do not treat these measurements as controlled release numbers."
        if args.kind == "verification"
        else "> **Publication measurement.** Native benchmark conditions below are operator-attested.",
        "",
        f"Capture: **{capture}** native matrix. "
        "This is not a Python API or upstream comparison. SOWD scopes are separate workloads; "
        "Shared and PerPair distances need not agree.",
        "",
        f"- Command: `{args.command or 'not supplied'}`.",
        f"- Native source identity: `{args.source or 'not supplied'}`.",
        f"- Native conditions: {args.conditions or 'not supplied'}.",
        f"- Native raw capture: `{args.input.name}` (SHA-256 `{_sha256_file(args.input)}`).",
        "",
        "The timing unit is one complete Rust invocation. Input generation and returned output disposal are untimed. "
        "The native scalar loop reuses one `Scratch` for the invocation; rowwise includes validation, scratch "
        "setup and output allocation. SOWD end-to-end timings also include lattice and rasterization work. "
        "The last column divides each matching serial rowwise median by the parallel median; `—` is not applicable.",
        "",
        "## Captured metadata",
        "",
        "| Key | Value |",
        "| --- | --- |",
    ]
    lines.extend(f"| `{key}` | {value} |" for key, value in meta.items())
    lines.extend(
        [
            "",
            "## Workloads",
            "",
            "| Workload | Shape | Rows | Min. points | Max. points | Heavy rows |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in workloads:
        lines.append(
            "| "
            + " | ".join(
                row[key]
                for key in (
                    "id",
                    "shape",
                    "rows",
                    "min_points",
                    "max_points",
                    "heavy_rows",
                )
            )
            + " |"
        )
    for section, title in SECTIONS.items():
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Workload | Metric | Precision | Scope | Method | Chunk | Samples | Median (ms) | Min–max (ms) | Serial / parallel |",
                "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in groups[section].values():
            labels = [
                row[key]
                for key in (
                    "workload",
                    "metric",
                    "precision",
                    "scope",
                    "method",
                    "chunk",
                    "samples",
                )
            ]
            low, med, high = (
                int(row[key]) / 1e6 for key in ("min_ns", "median_ns", "max_ns")
            )
            ratio = row["serial_over_parallel"]
            lines.append(
                "| "
                + " | ".join("—" if val == "-" else val for val in labels)
                + f" | {med:.6f} | {low:.6f}–{high:.6f} | "
                + ("—" if ratio == "-" else f"{ratio}×")
                + " |"
            )
    if diagnostics:
        lines.extend(
            [
                "",
                "## Separate SOWD phase diagnostic",
                "",
                "These ignored release-mode test captures are **verification only**, not part of the native timing matrix. "
                "They use serial calls and prevalidated inputs. Shared and Auto use the same preparation path. "
                "Phase and end-to-end medians are independently measured (not additive); PerPair has no shared prep phase. "
                "Retained path bytes are allocated vector capacities at the prep boundary; memory peaks count incremental "
                "live bytes observed by the Rust allocator, not RSS. The compute phase starts with the prepared paths still live.",
            ]
        )
    for path, mode, command, fixture, metrics in diagnostics:
        lines.extend(
            [
                "",
                f"### Diagnostic: {mode}",
                "",
                f"- Capture: `{path.name}` (SHA-256 `{_sha256_file(path)}`).",
                f"- Command: `{command or 'not supplied'}`.",
                f"- Fixture: {fixture['rows']} rows, {fixture['points_per_track']} points per track, precision {fixture['precision']}.",
                "",
                "| Scope | Measurement | Value |",
                "| --- | --- | ---: |",
            ]
        )
        lines.extend(
            f"| {scope} | `{key}` | {value} |" for scope, key, value in metrics
        )
    lines.extend(
        [
            "",
            "Archive raw captures and their command/condition notes outside Git. Full native and external "
            "measurements are informational, not a hard CI/release gate. Use an uncontended window for publication.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Raw output from cargo bench --bench rowwise",
    )
    parser.add_argument("--diagnostic-time", type=Path)
    parser.add_argument("--diagnostic-memory", type=Path)
    parser.add_argument("--diagnostic-time-command")
    parser.add_argument("--diagnostic-memory-command")
    parser.add_argument(
        "--command",
        help="Command that produced the native capture, including environment overrides",
    )
    parser.add_argument(
        "--conditions",
        help="Native measurement timestamp, host power and contention notes",
    )
    parser.add_argument(
        "--source", help="Source identity of the native build used for measurement"
    )
    parser.add_argument(
        "--kind", choices=("verification", "publication"), default="verification"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Default: *.verification.md beside the capture, or mk_docs/docs/rowwise_benchmark.md for publication",
    )
    args = parser.parse_args()
    diagnostics = [
        (
            path,
            mode,
            getattr(args, f"diagnostic_{mode}_command"),
            *parse_diagnostic(path, mode),
        )
        for mode in ("time", "memory")
        if (path := getattr(args, f"diagnostic_{mode}")) is not None
    ]
    report = render_report(args, *parse_benchmark(args.input), diagnostics)
    if args.kind == "publication":
        default_output = ROOT / "mk_docs/docs/rowwise_benchmark.md"
    else:
        default_output = args.input.with_suffix(".verification.md")
    output = args.output or default_output
    ensure_output_not_input(
        output,
        [args.input, args.diagnostic_time, args.diagnostic_memory],
    )
    write_report_atomic(output, report)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
