"""Focused rowwise artifact checks with self-contained synthetic fixtures."""

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest
from analyze_rowwise_benchmark_results import read_run, render_report
from benchmark_rowwise_traj_dist import CAPTURE_FORMAT, CASES, chunks, utc_timestamp
from generate_rowwise_baseline import (
    APPROVED_PORTO_SHA256,
    BASELINE,
    BASELINE_METADATA,
    DEFAULT_ROWS,
    DEFAULT_SEED,
    source_label,
)
from render_rowwise_benchmark import parse_benchmark

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[1]
NATIVE = (
    Path(os.environ["ROWWISE_TEST_NATIVE_TSV"])
    if os.environ.get("ROWWISE_TEST_NATIVE_TSV")
    else None
)


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _digest(label):
    return _sha256(label.encode("utf-8"))


def _synthetic_external_run(
    directory,
    *,
    rows=DEFAULT_ROWS,
    seed=DEFAULT_SEED,
    warmups=2,
    runs=5,
    source_sha256=APPROVED_PORTO_SHA256,
    source_path=None,
    hostname="synthetic-host",
    conditions="synthetic uncontended conditions",
    run_id=None,
):
    directory.mkdir(parents=True, exist_ok=True)
    baseline_bytes = b"synthetic aligned baseline parquet placeholder\n"
    baseline = directory / BASELINE
    baseline.write_bytes(baseline_bytes)
    baseline_sha256 = _sha256(baseline_bytes)
    source = Path(source_path) if source_path is not None else directory / "source.pkl"
    if not source.exists():
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"synthetic source pickle placeholder\n")
    run_id = run_id or uuid.uuid4().hex
    base = time.time_ns() - 10_000_000_000

    def window(index):
        start = base + index * 2_000_000
        return start, start + 1_000_000

    baseline_start, baseline_end = window(0)
    meta = {
        "run_id": run_id,
        "hostname": hostname,
        "conditions": conditions,
        "started_ns": baseline_start,
        "finished_ns": baseline_end,
        "command": "synthetic baseline command",
        "python_version": "3.12.0-synthetic",
        "source": str(source.resolve()),
        "source_sha256": source_sha256,
        "source_label": source_label(source_sha256),
        "baseline_sha256": baseline_sha256,
        "seed": seed,
        "rows": rows,
        "eligible_tracks": 2 * rows + 10,
        "min_points": 3,
        "max_points": 64,
        "unequal_length_pairs": rows // 2,
        "point_pairs": rows * 64,
    }
    (directory / BASELINE_METADATA).write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    def provenance(name, start):
        data = {
            "implementation": "traj-dist-rs" if name == "rust" else "traj-dist",
            "benchmark": "rowwise_external",
            "run_id": run_id,
            "hostname": hostname,
            "conditions": conditions,
            "timestamp_utc": utc_timestamp(start),
            "distribution_name": "traj-dist-rs" if name == "rust" else "traj-dist",
            "distribution_version": "2.1.0-synthetic",
            "python_version": "3.12.0-synthetic",
            "numpy_version": "1.0.0-synthetic",
            "pyarrow_version": "1.0.0-synthetic",
            "platform": "Linux-synthetic",
            "processor": "Synthetic CPU",
            "cpu_affinity": [0, 1],
            "loadavg_at_start": "0.00 0.00 0.00",
            "thread_env": {"RAYON_NUM_THREADS": "1"},
            "command": f"synthetic {name} command",
        }
        if name == "rust":
            data.update(
                {
                    "source_commit": "synthetic-source-commit",
                    "extension_module": "/synthetic/_lib.so",
                    "extension_sha256": _digest("rust-extension"),
                }
            )
        else:
            data["baseline_implementation"] = name
            if name == "cython":
                data["kernel_modules"] = {
                    "traj_dist.cydist.dtw": {
                        "file": "/synthetic/cydist/dtw.so",
                        "sha256": _digest("cython-dtw"),
                    },
                    "traj_dist.cydist.discret_frechet": {
                        "file": "/synthetic/cydist/discret_frechet.so",
                        "sha256": _digest("cython-discret-frechet"),
                    },
                }
            else:
                data["kernel_modules"] = {
                    "traj_dist.pydist.dtw": {
                        "file": "/synthetic/pydist/dtw.py",
                        "sha256": _digest("python-dtw"),
                    },
                    "traj_dist.pydist.discret_frechet": {
                        "file": "/synthetic/pydist/discret_frechet.py",
                        "sha256": _digest("python-discret-frechet"),
                    },
                }
        return data

    for index, name in enumerate(("cython", "python", "rust"), start=1):
        start, end = window(index)
        results = []
        for case_index, (algorithm, distance) in enumerate(CASES):
            samples = [1000 + case_index * 100 + i for i in range(runs)]
            results.append(
                {
                    "algorithm": algorithm,
                    "distance_type": distance,
                    "method": "scalar_loop",
                    "chunk": None,
                    "samples_ns": samples,
                }
            )
            if name == "rust":
                for method in ("rowwise_serial", "rowwise_parallel"):
                    for chunk in chunks(rows):
                        results.append(
                            {
                                "algorithm": algorithm,
                                "distance_type": distance,
                                "method": method,
                                "chunk": chunk,
                                "samples_ns": [
                                    2000 + case_index * 100 + i for i in range(runs)
                                ],
                            }
                        )
        capture = {
            "format": CAPTURE_FORMAT,
            "run_id": run_id,
            "source_sha256": source_sha256,
            "baseline_sha256": baseline_sha256,
            "started_ns": start,
            "finished_ns": end,
            "rows": rows,
            "runs": runs,
            "warmups": warmups,
            "provenance": provenance(name, start),
            "results": results,
            "parity": "bitwise" if name == "rust" else None,
        }
        (directory / f"{name}.json").write_text(
            json.dumps(capture, indent=2) + "\n", encoding="utf-8"
        )
    (directory / "run.log").write_text("synthetic external run log\n", encoding="utf-8")
    return directory


def _expected_workload_summary(workload_id, rows):
    if workload_id.startswith("uniform_l16_"):
        return 16, 16, 0
    if workload_id.startswith("uniform_l64_"):
        return 64, 64, 0
    if workload_id == "ragged_large":
        values = []
        for residue in range(min(rows, 57)):
            values.append(8 + residue)
            values.append(8 + ((residue * 17 + 11) % 57))
        return min(values), max(values), 0
    if workload_id == "skewed_large":
        heavy = max(0, min(rows // 4 + 4, rows) - rows // 4)
        if heavy == rows:
            return 256, 256, heavy
        if heavy == 0:
            return 16, 16, 0
        return 16, 256, heavy
    if workload_id == "sowd_local":
        return 8, 8, 0
    raise AssertionError(f"unknown workload {workload_id}")


def _synthetic_native_capture(tmp_path, **meta_overrides):
    meta = {
        "format": "rowwise_benchmark_v1",
        "quick": "false",
        "feature_parallel": "true",
        "small_rows": "1000",
        "large_rows": "5000",
        "sowd_rows": "128",
        "requested_intermediate_chunk": "32",
        "warmups": "1",
        "samples": "5",
        "power_profile": "balanced",
    }
    meta.update({key: str(value) for key, value in meta_overrides.items()})
    small, large, sowd = (
        int(meta["small_rows"]),
        int(meta["large_rows"]),
        int(meta["sowd_rows"]),
    )
    requested = int(meta["requested_intermediate_chunk"])
    parallel = meta["feature_parallel"] == "true"
    lines = [f"meta\t{key}\t{value}" for key, value in meta.items()]
    lines += [
        "precheck\tpassed",
        "workload_columns\tid\tshape\trows\tmin_points\tmax_points\theavy_rows",
        "result_columns\tworkload\tmetric\tprecision\tscope\tmethod\tchunk\tmin_ns\tmedian_ns\tmax_ns\tsamples\tserial_over_parallel",
    ]
    workloads = [
        ("uniform_l16_small", "uniform", small),
        ("uniform_l16_large", "uniform", large),
        ("uniform_l64_small", "uniform", small),
        ("uniform_l64_large", "uniform", large),
        ("ragged_large", "ragged", large),
        ("skewed_large", "skewed", large),
        ("sowd_local", "local", sowd),
    ]
    for wid, shape, rows in workloads:
        min_points, max_points, heavy_rows = _expected_workload_summary(wid, rows)
        lines.append(
            f"workload\t{wid}\t{shape}\t{rows}\t{min_points}\t{max_points}\t{heavy_rows}"
        )

    def result(wid, metric, precision, scope, method, chunk, ratio):
        if method == "rowwise_parallel":
            low = med = high = 1000
            claimed = "2.000"
        else:
            low = med = high = 2000
            claimed = "-"
        return (
            f"result\t{wid}\t{metric}\t{precision}\t{scope}\t{method}\t{chunk}"
            f"\t{low}\t{med}\t{high}\t{meta['samples']}\t{claimed}"
        )

    lines.append("section\tdp_end_to_end")
    for wid, shape, rows in workloads[:-1]:
        methods = [("rowwise_serial", "auto"), ("native_scratch", "-")]
        if parallel:
            methods.extend(
                ("rowwise_parallel", chunk)
                for chunk in ("auto", "1", str(min(requested, rows - 1)), str(rows))
            )
        for algorithm in ("DTW", "Discrete Frechet"):
            for distance in ("euclidean", "spherical"):
                for method, chunk in methods:
                    lines.append(
                        result(
                            wid,
                            f"{algorithm}/{distance}",
                            "-",
                            "-",
                            method,
                            chunk,
                            None,
                        )
                    )
    lines.append("section\tsowd_end_to_end")
    methods = [("rowwise_serial", "auto")]
    if parallel:
        methods.append(("rowwise_parallel", "auto"))
    for precision in ("5", "7"):
        for scope in ("auto", "shared", "per_pair"):
            for method, chunk in methods:
                lines.append(
                    result(
                        "sowd_local",
                        "SOWD/spherical",
                        precision,
                        scope,
                        method,
                        chunk,
                        None,
                    )
                )
    lines.append("meta\telapsed_ns\t100")
    path = tmp_path / "native.tsv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path, parse_benchmark(path)


@pytest.fixture
def native_lines(tmp_path_factory):
    if NATIVE is not None and NATIVE.exists():
        return NATIVE.read_text().splitlines()
    path, _ = _synthetic_native_capture(tmp_path_factory.mktemp("native"))
    return path.read_text().splitlines()


@pytest.mark.parametrize("corruption", ["drop_row", "tamper_ratio", "drop_workload"])
def test_native_rejects_corrupt_capture(tmp_path, native_lines, corruption):
    if corruption == "drop_workload":
        native_lines = [
            line
            for line in native_lines
            if not line.startswith(
                ("result\tuniform_l16_small\t", "workload\tuniform_l16_small\t")
            )
        ]
    else:
        idx = next(
            i
            for i, line in enumerate(native_lines)
            if line.startswith("result\t") and "\trowwise_parallel\t" in line
        )
        if corruption == "drop_row":
            del native_lines[idx]
        else:
            native_lines[idx] = native_lines[idx].rsplit("\t", 1)[0] + "\t99.999"
    capture = tmp_path / "native.tsv"
    capture.write_text("\n".join(native_lines) + "\n")
    with pytest.raises(ValueError):
        parse_benchmark(capture)


def test_native_verification_does_not_default_to_site(tmp_path, native_lines):
    scripts = tmp_path / "scripts/benchmark"
    scripts.mkdir(parents=True)
    for name in ("render_rowwise_benchmark.py", "benchmark_provenance.py"):
        shutil.copy(SCRIPTS / name, scripts / name)
    site_page = tmp_path / "mk_docs/docs/rowwise_benchmark.md"
    site_page.parent.mkdir(parents=True)
    site_page.write_text("existing publication\n")
    native = tmp_path / "native.tsv"
    native.write_text("\n".join(native_lines) + "\n")
    subprocess.run(
        [
            sys.executable,
            str(scripts / "render_rowwise_benchmark.py"),
            "--input",
            str(native),
        ],
        check=True,
    )
    assert site_page.read_text() == "existing publication\n"
    assert "Verification only" in native.with_suffix(".verification.md").read_text()


@pytest.fixture
def external_capture(tmp_path):
    return _synthetic_external_run(tmp_path / "synthetic-run")


def _publish(run_dir):
    return render_report(run_dir, "publication", *read_run(run_dir))


def _rewrite_json(path, mutate):
    data = json.loads(path.read_text(encoding="utf-8"))
    mutate(data)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def test_synthetic_external_run_is_accepted_and_rendered(tmp_path, external_capture):
    meta, warmups, samples, provenance, medians = read_run(external_capture)
    assert meta["rows"] == DEFAULT_ROWS
    assert warmups == 2 and samples == 5
    assert set(provenance) == {"cython", "python", "rust"}
    verification = render_report(
        external_capture, "verification", meta, warmups, samples, provenance, medians
    )
    assert "Verification only" in verification
    assert "Source: Porto" in verification
    publication = render_report(
        external_capture, "publication", meta, warmups, samples, provenance, medians
    )
    assert "Publication measurement" in publication
    assert "Loaded kernel `traj_dist.cydist.dtw`" in publication
    assert "Loaded kernel `traj_dist.pydist.dtw`" in publication


@pytest.mark.parametrize(
    "bad_field", ["hostname", "conditions", "timestamp_utc", "run_id", "started_ns"]
)
def test_external_rejects_mixed_capture(tmp_path, external_capture, bad_field):
    run = tmp_path / "run"
    shutil.copytree(external_capture, run)
    read_run(run)

    def mutate(capture):
        data = (
            capture if bad_field in ("run_id", "started_ns") else capture["provenance"]
        )
        data[bad_field] = 1 if bad_field == "started_ns" else "inconsistent"

    _rewrite_json(run / "cython.json", mutate)
    with pytest.raises(ValueError):
        read_run(run)


def test_identical_workload_does_not_allow_cross_run_capture(
    tmp_path, external_capture
):
    another = _synthetic_external_run(tmp_path / "another")
    run = tmp_path / "mixed"
    shutil.copytree(external_capture, run)
    capture = "cython.json"
    original = json.loads((run / capture).read_text())
    replacement = json.loads((another / capture).read_text())
    assert original["baseline_sha256"] == replacement["baseline_sha256"]
    shutil.copy(another / capture, run / capture)
    with pytest.raises(ValueError, match="run ID"):
        read_run(run)


def test_external_rejects_missing_source_identity(tmp_path, external_capture):
    for field in ("source", "source_sha256"):
        run = tmp_path / field
        shutil.copytree(external_capture, run)

        def mutate(meta, field=field):
            del meta[field]

        _rewrite_json(run / BASELINE_METADATA, mutate)
        with pytest.raises(ValueError, match="source identity"):
            read_run(run)


def test_non_porto_source_cannot_be_published(tmp_path):
    source = tmp_path / "alternate.pkl"
    source.write_bytes(b"unapproved pickle")
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "generate_rowwise_baseline.py"),
            "--kind",
            "publication",
            "--source",
            str(source),
            "--output-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "approved Porto" in result.stderr
    assert not (tmp_path / "rowwise_baseline.parquet").exists()


def test_alternate_source_report_is_labeled_and_cannot_be_published(tmp_path):
    source = tmp_path / "alternate.pkl"
    source.write_bytes(b"alternate pickle bytes\n")
    digest = _sha256(source.read_bytes())
    run = _synthetic_external_run(
        tmp_path / "alternate-run", source_sha256=digest, source_path=source
    )
    meta, warmups, samples, provenance, medians = read_run(run)
    assert "Source: alternate pickle" in render_report(
        run, "verification", meta, warmups, samples, provenance, medians
    )
    with pytest.raises(ValueError, match="approved Porto"):
        render_report(run, "publication", meta, warmups, samples, provenance, medians)


def test_publication_requires_candidate_source_identity(tmp_path, external_capture):
    run = tmp_path / "run"
    shutil.copytree(external_capture, run)
    _rewrite_json(
        run / "rust.json",
        lambda capture: capture["provenance"].update(source_commit="   "),
    )
    with pytest.raises(ValueError, match="candidate source identity"):
        _publish(run)


def test_output_root_with_leading_dash(tmp_path):
    env = {
        **os.environ,
        "ROWWISE_OUTPUT_ROOT": "-raw",
        "ROWWISE_UPSTREAM_PYTHON": sys.executable,
        "ROWWISE_CANDIDATE_PYTHON": sys.executable,
        "ROWWISE_PORTO_PKL": str(__file__),
        "ROWWISE_REPORT_KIND": "verification",
        "ROWWISE_ROWS": "2",
    }
    # Only test the shell's path handling; the generator must fail on this non-pickle input.
    result = subprocess.run(
        ["bash", str(SCRIPTS / "run_rowwise_benchmark.sh")],
        env=env,
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert [path.name for path in (tmp_path / "-raw").glob("run.*/*")] == ["run.log"]


def test_external_identity_validation_rejects_mislabeled_capture():
    from analyze_rowwise_benchmark_results import _validate_implementation_identity

    for rust_provenance in (
        {
            "implementation": "traj-dist-rs",
            "baseline_implementation": None,
            "benchmark": "rowwise_external",
        },
        {"implementation": "traj-dist-rs", "benchmark": "rowwise_external"},
    ):
        _validate_implementation_identity("rust", rust_provenance)
    with pytest.raises(ValueError, match="implementation/provenance mismatch"):
        _validate_implementation_identity(
            "rust",
            {
                "implementation": "traj-dist-rs",
                "baseline_implementation": "cython",
                "benchmark": "rowwise_external",
            },
        )
    _validate_implementation_identity(
        "cython",
        {
            "implementation": "traj-dist",
            "baseline_implementation": "cython",
            "benchmark": "rowwise_external",
        },
    )
    with pytest.raises(ValueError, match="implementation/provenance mismatch"):
        _validate_implementation_identity(
            "cython",
            {
                "implementation": "traj-dist",
                "baseline_implementation": "python",
                "benchmark": "rowwise_external",
            },
        )


def test_external_sha256_validation_requires_exact_hex():
    from analyze_rowwise_benchmark_results import _valid_sha256

    assert _valid_sha256("0" * 64)
    assert _valid_sha256("ABCDEF" + "0" * 58)
    for bad in ("g" * 64, "0" * 63, "0" * 65, " " + "0" * 64, "0" * 64 + "\n", None):
        assert not _valid_sha256(bad)


@pytest.mark.parametrize("implementation", ["cython", "python"])
def test_publication_requires_expected_kernel_modules(
    tmp_path, external_capture, implementation
):
    module, *_ = {
        "cython": ("traj_dist.cydist.dtw",),
        "python": ("traj_dist.pydist.dtw",),
    }[implementation]
    for mutation in ("unrelated_only", "missing_required", "bad_digest"):
        run = tmp_path / f"{implementation}-{mutation}"
        shutil.copytree(external_capture, run)

        def mutate(capture, mutation=mutation, module=module):
            modules = capture["provenance"]["kernel_modules"]
            if mutation == "unrelated_only":
                capture["provenance"]["kernel_modules"] = {
                    "unrelated.module": {
                        "file": "/synthetic/unrelated.so",
                        "sha256": _digest("unrelated"),
                    }
                }
            elif mutation == "missing_required":
                del modules[module]
            else:
                modules[module]["sha256"] = "not-a-sha256"

        _rewrite_json(run / f"{implementation}.json", mutate)
        with pytest.raises(ValueError):
            _publish(run)


@pytest.mark.parametrize("link_kind", ["direct", "symlink", "hardlink"])
def test_analyze_refuses_to_overwrite_source_pickle(tmp_path, link_kind):
    source = tmp_path / "source.pkl"
    original = b"source pickle bytes must stay intact\n"
    source.write_bytes(original)
    digest = _sha256(original)
    run = _synthetic_external_run(
        tmp_path / "run", source_sha256=digest, source_path=source
    )
    if link_kind == "direct":
        output = source
    elif link_kind == "symlink":
        output = tmp_path / "alias.md"
        output.symlink_to(source)
    else:
        output = tmp_path / "hardlink.md"
        os.link(source, output)
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "analyze_rowwise_benchmark_results.py"),
            "--run-dir",
            str(run),
            "--output",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "would overwrite input evidence" in result.stderr
    assert source.read_bytes() == original


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, "full"),
        ({"quick": "true"}, "quick"),
        ({"small_rows": 3, "large_rows": 3, "sowd_rows": 3}, "custom"),
        ({"warmups": 0, "samples": 1}, "custom"),
    ],
)
def test_native_capture_class_uses_actual_configuration(tmp_path, overrides, expected):
    from render_rowwise_benchmark import capture_class

    _, (meta, _, _) = _synthetic_native_capture(tmp_path, **overrides)
    assert capture_class(meta) == expected


def test_native_publication_rejects_reduced_or_serial_capture(tmp_path):
    from render_rowwise_benchmark import render_report

    for overrides in (
        {"small_rows": "3", "large_rows": "3", "sowd_rows": "3"},
        {"feature_parallel": "false"},
        {"warmups": "0", "samples": "1"},
        {"power_profile": "unknown"},
        {"power_profile": " UNKNOWN "},
        {"power_profile": "   "},
        {"power_profile": ""},
    ):
        path, (meta, workloads, groups) = _synthetic_native_capture(
            tmp_path / str(len(overrides)) / str(sorted(overrides.items())),
            **overrides,
        )
        args = argparse.Namespace(
            kind="publication",
            command="cargo bench",
            source="test-source",
            conditions="test conditions",
            input=path,
        )
        with pytest.raises(
            ValueError, match="Publication requires a full native capture"
        ):
            render_report(args, meta, workloads, groups, [])


def test_native_publication_normalizes_power_profile(tmp_path):
    from render_rowwise_benchmark import render_report

    path, (meta, workloads, groups) = _synthetic_native_capture(
        tmp_path, power_profile="  Balanced  "
    )
    args = argparse.Namespace(
        kind="publication",
        command="cargo bench",
        source="test-source",
        conditions="test conditions",
        input=path,
    )
    report = render_report(args, meta, workloads, groups, [])
    assert "Publication measurement" in report


def test_native_verification_accepts_reduced_capture_but_labels_custom(tmp_path):
    from render_rowwise_benchmark import render_report

    path, (meta, workloads, groups) = _synthetic_native_capture(
        tmp_path, small_rows=3, large_rows=3, sowd_rows=3
    )
    args = argparse.Namespace(
        kind="verification",
        command="cargo bench",
        source="test-source",
        conditions="test conditions",
        input=path,
    )
    report = render_report(args, meta, workloads, groups, [])
    assert "Capture: **custom** native matrix" in report


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [("min_points", "15"), ("max_points", "17"), ("heavy_rows", "1")],
)
def test_native_rejects_tampered_workload_length_summary(tmp_path, field, bad_value):
    path, _ = _synthetic_native_capture(tmp_path)
    lines = path.read_text().splitlines()
    columns = ["id", "shape", "rows", "min_points", "max_points", "heavy_rows"]
    index = next(
        i
        for i, line in enumerate(lines)
        if line.startswith("workload\tuniform_l16_small\t")
    )
    parts = lines[index].split("\t")
    parts[1 + columns.index(field)] = bad_value
    lines[index] = "\t".join(parts)
    corrupt = tmp_path / "tampered.tsv"
    corrupt.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Native workload matrix"):
        parse_benchmark(corrupt)


def test_parse_diagnostic_rejects_zero_time_measurements(tmp_path):
    from render_rowwise_benchmark import parse_diagnostic

    base = [
        "test result: ok. 1 passed; 0 failed;",
        "rowwise_sowd check shared_expected=ok auto_equals_shared=ok per_pair_equals_scalar=ok",
        "rowwise_sowd rows=1 points_per_track=2 precision=1",
        "rowwise_sowd scope=shared_auto retained_path_bytes=0 prep_median_ns={prep} compute_median_ns=1 samples=1 mode=time",
        "rowwise_sowd scope=shared end_to_end_median_ns=1",
        "rowwise_sowd scope=per_pair end_to_end_median_ns=1",
    ]
    good = tmp_path / "good.log"
    good.write_text("\n".join(base).format(prep=1) + "\n")
    assert parse_diagnostic(good, "time")[0]["rows"] == "1"
    bad = tmp_path / "bad.log"
    bad.write_text("\n".join(base).format(prep=0) + "\n")
    with pytest.raises(ValueError, match="Incomplete SOWD time diagnostic"):
        parse_diagnostic(bad, "time")

    memory = tmp_path / "memory.log"
    memory.write_text(
        "\n".join(
            [
                "test result: ok. 1 passed; 0 failed;",
                "rowwise_sowd check shared_expected=ok auto_equals_shared=ok per_pair_equals_scalar=ok",
                "rowwise_sowd rows=1 points_per_track=2 precision=1",
                "rowwise_sowd scope=shared_auto retained_path_bytes=0 prep_peak_incremental_bytes=0 compute_peak_incremental_bytes=0 mode=memory",
            ]
        )
        + "\n"
    )
    assert parse_diagnostic(memory, "memory")[0]["rows"] == "1"


def test_report_output_cannot_overwrite_input_evidence(tmp_path):
    from benchmark_provenance import ensure_output_not_input

    source = tmp_path / "rust.json"
    source.write_text("{}\n")
    alias = tmp_path / "alias.md"
    alias.symlink_to(source)
    with pytest.raises(ValueError, match="would overwrite input evidence"):
        ensure_output_not_input(alias, [source])
    ensure_output_not_input(tmp_path / "report.md", [source])


def test_synthetic_native_capture_rejects_tampered_or_missing_rows(tmp_path):
    path, _ = _synthetic_native_capture(tmp_path)
    lines = path.read_text().splitlines()
    tampered = list(lines)
    index = next(
        i
        for i, line in enumerate(tampered)
        if line.startswith("result\t") and "\trowwise_parallel\t" in line
    )
    tampered[index] = tampered[index].rsplit("\t", 1)[0] + "\t99.999"
    corrupt = tmp_path / "tampered.tsv"
    corrupt.write_text("\n".join(tampered) + "\n")
    with pytest.raises(ValueError):
        parse_benchmark(corrupt)

    missing = list(lines)
    del missing[index]
    corrupt = tmp_path / "missing.tsv"
    corrupt.write_text("\n".join(missing) + "\n")
    with pytest.raises(ValueError):
        parse_benchmark(corrupt)


def test_synthetic_native_capture_rejects_zero_samples(tmp_path):
    with pytest.raises(
        ValueError, match="Invalid or duplicate native benchmark result"
    ):
        _synthetic_native_capture(tmp_path, samples=0)


def test_native_publication_requires_recorded_identity_and_conditions(tmp_path):
    from render_rowwise_benchmark import render_report

    path, (meta, workloads, groups) = _synthetic_native_capture(tmp_path)
    for overrides in (
        {"command": None},
        {"source": "   "},
        {"conditions": ""},
    ):
        args = argparse.Namespace(
            kind="publication",
            command="cargo bench",
            source="test-source",
            conditions="test conditions",
            input=path,
        )
        for key, value in overrides.items():
            setattr(args, key, value)
        with pytest.raises(
            ValueError, match="Publication requires a full native capture"
        ):
            render_report(args, meta, workloads, groups, [])


def test_atomic_report_write_preserves_existing_file_on_replace_failure(
    tmp_path, monkeypatch
):
    from benchmark_provenance import write_report_atomic

    output = tmp_path / "report.md"
    output.write_text("previous report\n")
    monkeypatch.setattr(
        "benchmark_provenance.os.replace",
        lambda *_args: (_ for _ in ()).throw(OSError("replace failed")),
    )
    with pytest.raises(OSError, match="replace failed"):
        write_report_atomic(output, "new report\n")
    assert output.read_text() == "previous report\n"
    assert [path.name for path in tmp_path.iterdir()] == ["report.md"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX file permissions required")
def test_atomic_report_write_preserves_existing_permissions(tmp_path):
    from benchmark_provenance import write_report_atomic

    output = tmp_path / "report.md"
    output.write_text("previous report\n")
    output.chmod(0o640)
    write_report_atomic(output, "new report\n")
    assert output.read_text() == "new report\n"
    assert stat.S_IMODE(output.stat().st_mode) == 0o640
    assert [path.name for path in tmp_path.iterdir()] == ["report.md"]


def test_atomic_report_write_new_file_leaves_no_temporary_files(tmp_path):
    from benchmark_provenance import write_report_atomic

    output = tmp_path / "report.md"
    write_report_atomic(output, "new report\n")
    assert output.read_text() == "new report\n"
    assert [path.name for path in tmp_path.iterdir()] == ["report.md"]


def measure_external(path, **overrides):
    upstream = ROOT.parent / "traj-dist"
    if not (upstream / ".venv/bin/python").exists():
        pytest.skip("sibling traj-dist environment is not available")
    env = {
        **os.environ,
        "ROWWISE_OUTPUT_ROOT": str(path),
        "ROWWISE_ROWS": "6",
        "ROWWISE_WARMUPS": "1",
        "ROWWISE_RUNS": "2",
        "RAYON_NUM_THREADS": "2",
        "BENCHMARK_CONDITIONS": "test verification only",
        "ROWWISE_REPORT_KIND": "verification",
        **overrides,
    }
    subprocess.run(
        ["bash", str(SCRIPTS / "run_rowwise_benchmark.sh")], env=env, check=True
    )
    return next(path.glob("run.*"))


@pytest.fixture(scope="module")
def real_external_capture(tmp_path_factory):
    return measure_external(tmp_path_factory.mktemp("rowwise-external-real"))


def test_optional_real_upstream_external_run(real_external_capture):
    meta, warmups, samples, provenance, medians = read_run(real_external_capture)
    assert meta["rows"] == 6
    assert warmups == 1 and samples == 2
    report = render_report(
        real_external_capture,
        "verification",
        meta,
        warmups,
        samples,
        provenance,
        medians,
    )
    assert "Verification only" in report
    assert "Source:" in report
