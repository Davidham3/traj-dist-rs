#!/usr/bin/env python3
"""Runtime provenance helpers shared by the benchmark scripts.

The reports must describe the build that was actually executed.  Reading the
version from ``Cargo.toml`` can describe a checkout that was never built, so
these helpers record the loaded Python module/distribution, the extension
binary's path and SHA-256, the interpreter and host telemetry available at run
time.
"""

import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _module_file(module: Any) -> Optional[str]:
    path = getattr(module, "__file__", None)
    if path is None:
        return None
    return str(Path(path).resolve())


def _distribution_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cpu_model() -> Optional[str]:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def _loadavg() -> Optional[str]:
    try:
        return Path("/proc/loadavg").read_text(encoding="utf-8").strip()
    except OSError:
        return None


def host_environment() -> Dict[str, Any]:
    """Record the available run-time environment without changing the host."""
    affinity = None
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity = sorted(os.sched_getaffinity(0))
        except OSError:
            affinity = None
    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity": affinity,
        "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS"),
        "loadavg_at_start": _loadavg(),
        "hostname": socket.gethostname(),
        "source_commit": os.environ.get("TRAJ_DIST_RS_SOURCE_COMMIT"),
        "conditions": os.environ.get("BENCHMARK_CONDITIONS"),
    }


def collect_rust_provenance(
    benchmark: str, extra: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Provenance for the loaded ``traj_dist_rs`` Python extension."""
    import numpy as np
    import traj_dist_rs
    from traj_dist_rs import _lib

    extension_file = _module_file(_lib)
    data: Dict[str, Any] = {
        "implementation": "traj-dist-rs",
        "benchmark": benchmark,
        "distribution_name": "traj-dist-rs",
        "distribution_version": _distribution_version("traj-dist-rs"),
        "module_version": getattr(traj_dist_rs, "__version__", None),
        "module_file": _module_file(traj_dist_rs),
        "extension_module": _module_file(_lib),
        "extension_sha256": (
            _sha256_file(extension_file)
            if extension_file and Path(extension_file).is_file()
            else None
        ),
        "numpy_version": np.__version__,
    }
    data.update(host_environment())
    if extra:
        data.update(extra)
    return data


def collect_traj_dist_provenance(
    implementation: str,
    benchmark: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Provenance for one of the installed upstream ``traj-dist`` baselines."""
    import numpy as np
    import traj_dist
    import traj_dist.distance as tdist

    data: Dict[str, Any] = {
        "implementation": "traj-dist",
        "baseline_implementation": implementation,
        "benchmark": benchmark,
        "distribution_name": "traj-dist",
        "distribution_version": _distribution_version("traj-dist"),
        "module_version": getattr(traj_dist, "__version__", None),
        "module_file": _module_file(traj_dist),
        "distance_module_file": _module_file(tdist),
        "numpy_version": np.__version__,
    }
    data.update(host_environment())
    if extra:
        data.update(extra)
    return data


def write_provenance(output_dir: Path, filename: str, data: Dict[str, Any]) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_provenance(output_dir: Path, filename: str) -> Dict[str, Any]:
    path = output_dir / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Missing benchmark provenance file: {path}. "
            "Run scripts/benchmark/run_benchmark.sh so every implementation "
            "records its loaded package and build provenance."
        )
    return json.loads(path.read_text(encoding="utf-8"))
