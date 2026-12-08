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

`cargo check` proves the code compiles, which is not what the kernel needs. A
top-level `let` is hoisted by evcxr into a context struct that lives across
cells, so the kernel has to *name* its type, and it asks rust-analyzer to do
that. When rust-analyzer cannot produce a name - a generic entry point whose
return type is only determined by an associated type, an `impl Trait`, or a `_`
placeholder standing in for one - the cell fails at execution time with
"Couldn't automatically determine type of variable", which `cargo check` never
sees. That is why this script also asserts that every top-level binding writes
its own type. Indented bindings are left alone: they stay inside one cell and
the kernel does not store them.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = ROOT / "mk_docs" / "docs" / "usage_for_rust.ipynb"
EXAMPLE = ROOT / "examples" / "_nbcheck_generated.rs"
# Must match the `:dep` feature list in the notebook.
FEATURES = "parallel,progress"

# Column 0 only: an indented `let` is local to one cell and never enters the
# kernel's cross-cell context.
TOP_LEVEL_LET = re.compile(r"^let\s")
# Bracket nesting and two-character operators decide which `:` is a type
# annotation (not `::`) and which `=` starts the initializer (not `==` / `=>`).
TYPE_OPENERS = "([{"
TYPE_CLOSERS = ")]}"
TWO_CHAR_OPERATORS = ("::", "==", "!=", "<=", ">=", "=>", "->")


def _find_initializer(rest: str, start_depth: int = 0) -> tuple[int | None, int]:
    """Locate the depth-0 `=` that starts the initializer of a `let` binding.

    Returns `(index_of_equals, bracket_depth_at_end)`. The index is None when the
    string has no depth-0 `=`, i.e. the binding continues on a later line.
    """
    depth = start_depth
    i = 0
    while i < len(rest):
        char = rest[i]
        pair = rest[i : i + 2]
        if pair in TWO_CHAR_OPERATORS:
            i += 2
            continue
        if char in TYPE_OPENERS:
            depth += 1
        elif char in TYPE_CLOSERS:
            depth -= 1
        elif char == "=" and depth == 0:
            return i, depth
        i += 1
    return None, depth


def untyped_top_level_binding(lines: list[str], start: int) -> str | None:
    """Return why the `let` at `lines[start]` does not name its own type, or None.

    The pattern is everything before the initializer `=`; a depth-0 `:` in it is
    the type annotation. A `_` inside that annotation is treated as untyped,
    because the placeholder defers the question to the very inference that
    rust-analyzer failed.
    """
    parts: list[str] = []
    depth = 0
    for offset in range(start, len(lines)):
        text = lines[offset][len("let ") :] if offset == start else lines[offset]
        equals, depth = _find_initializer(text, depth)
        if equals is not None:
            parts.append(text[:equals])
            after_colon = _annotation_of("\n".join(parts))
            if after_colon is None:
                return "no `: Type` annotation"
            if re.search(r"(^|[\s,\[<&])_(?:$|[\s,\]>&])", after_colon):
                return "the annotation uses a `_` placeholder"
            return None
        parts.append(text)
        # A `;` at depth 0 ends a binding that never had an initializer (`let x;`);
        # without this the scan would swallow the next statement.
        if depth == 0 and text.rstrip().endswith(";"):
            break

    # No initializer on any line (`let x;`): the kernel still has to store a
    # nameable type, so the annotation is required here too.
    if _annotation_of("\n".join(parts)) is None:
        return "no `: Type` annotation"
    return None


def _annotation_of(pattern: str) -> str | None:
    """The text after the depth-0 `:` of a `let` pattern, or None if unannotated."""
    depth = 0
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if pattern[i : i + 2] in TWO_CHAR_OPERATORS:
            i += 2
            continue
        if char in TYPE_OPENERS:
            depth += 1
        elif char in TYPE_CLOSERS:
            depth -= 1
        elif char == ":" and depth == 0:
            return pattern[i + 1 :]
        i += 1
    return None


def untyped_top_level_bindings(notebook: dict) -> list[str]:
    """Every top-level `let` the evcxr kernel would refuse to store."""
    problems: list[str] = []
    cell_no = 0
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        cell_no += 1
        lines = "".join(cell["source"]).split("\n")
        for index, line in enumerate(lines):
            if not TOP_LEVEL_LET.match(line):
                continue
            reason = untyped_top_level_binding(lines, index)
            if reason:
                problems.append(
                    f"code cell {cell_no}, line {index + 1}: {reason}: {line.strip()}"
                )
    return problems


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

    problems = untyped_top_level_bindings(notebook)
    if problems:
        print(
            f"{NOTEBOOK.relative_to(ROOT)}: {len(problems)} top-level binding(s) "
            "the evcxr kernel cannot type:",
            file=sys.stderr,
        )
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        print(
            "Write an explicit `: Type` on each. `cargo check` accepts them because an\n"
            "inferred type still compiles, but the kernel hoists a top-level binding\n"
            "into a context that lives across cells and has to name the type, so the\n"
            "cell fails only when the docs build executes the notebook.",
            file=sys.stderr,
        )
        return 1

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
