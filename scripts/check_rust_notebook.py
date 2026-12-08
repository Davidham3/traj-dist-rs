#!/usr/bin/env python3
"""Compile-check the Rust code cells of mk_docs/docs/usage_for_rust.ipynb.

The docs build executes that notebook (`mkdocs-jupyter: execute: true`), so a
broken cell only shows up as a failed "Deploy Documentation" run -- and when the
failure is on a release tag, that tag's own copy of the workflow is what runs,
which is how `Metric::new` returning a `Result` since rc.6 went unnoticed for
months while the docs silently stopped deploying.

This script flattens the notebook back into one crate-level test and runs
`cargo check` on it, so the notebook fails like any other code.

Notes on the flattening:
- evcxr directives (`:dep`, `:opt`, ...) are dropped. `:dep` only matters for
  pulling dependencies into evcxr; here the crate is a path dependency of the
  example, so the same features are enabled via `cargo check --features`.
- `use` items are hoisted to module level and de-duplicated: evcxr tolerates the
  same import in two cells, Rust does not.
- `fn` items are hoisted to module level so they can see the imports.
- Everything else goes into a single `main`, which preserves the top-to-bottom
  shadowing that evcxr gives you between cells.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "mk_docs" / "docs" / "usage_for_rust.ipynb"
EXAMPLE = ROOT / "examples" / "_nbcheck_generated.rs"
# Must match the `:dep` feature list in the notebook.
FEATURES = "parallel,progress"


def flatten(notebook: dict) -> str:
    uses: list[str] = []
    fns: list[str] = []
    body: list[str] = []
    seen: set[str] = set()

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        lines = "".join(cell["source"]).split("\n")
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.lstrip()

            if stripped.startswith(":"):  # evcxr directive
                i += 1
                continue

            if stripped.startswith("use "):
                if stripped not in seen:
                    seen.add(stripped)
                    uses.append(line)
                i += 1
                continue

            if stripped.startswith("fn "):
                block = [line]
                i += 1
                while i < len(lines):
                    block.append(lines[i])
                    if lines[i].rstrip() == "}":
                        i += 1
                        break
                    i += 1
                fns.append("\n".join(block))
                continue

            body.append(line)
            i += 1
        body.append("")

    return "\n".join(
        [
            "#![allow(unused_imports, unused_variables, dead_code)]",
            *uses,
            *fns,
            "fn main() {",
            *body,
            "}",
            "",
        ]
    )


def main() -> int:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    EXAMPLE.write_text(flatten(notebook), encoding="utf-8")
    try:
        result = subprocess.run(
            [
                "cargo",
                "check",
                "--example",
                EXAMPLE.stem,
                "--features",
                FEATURES,
            ],
            cwd=ROOT,
        )
    finally:
        EXAMPLE.unlink(missing_ok=True)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
