#!/usr/bin/env python3
"""Fail when a hand-maintained version string disagrees with the Rust workspace version.

`Cargo.toml` under `[workspace.package]` is the only place the version is written down by hand.
Python reads its version from the Cargo manifest at build time, the C++ CMake package parses the
workspace manifest, and the C ABI reports the crate version at run time. What remains are literal
strings in user-facing files plus the `TG_VERSION_*` macros in the C header, which C consumers need
at compile time; this script keeps all of them in step.

Benchmark tables and the technical report are deliberately not checked: they describe the release
that produced those measurements and must not be rewritten by a later version bump.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (path, pattern whose first group holds the version)
REFERENCES = (
    ("sdks/python/Cargo.toml", r'^version = "([^"]+)"'),
    ("README.md", r"release-v([0-9]+\.[0-9]+\.[0-9]+)-"),
    ("README.zh-CN.md", r"release-v([0-9]+\.[0-9]+\.[0-9]+)-"),
    ("website/src/components/LandingPage.astro", r"releases/tag/v([0-9]+\.[0-9]+\.[0-9]+)"),
    ("website/src/pages/SKILL.md.ts", r"TideGraph Agent Skill \(v([0-9]+\.[0-9]+\.[0-9]+)\)"),
    ("website/src/pages/llms-small.txt.ts", r"# TideGraph v([0-9]+\.[0-9]+\.[0-9]+)"),
)

# C consumers need the version at compile time, so the C header repeats it as macros.
HEADER = "include/tidegraph.h"
HEADER_MACROS = (
    ("TG_VERSION_MAJOR", 0),
    ("TG_VERSION_MINOR", 1),
    ("TG_VERSION_PATCH", 2),
)

# Files that must not write a version literal, with the reason reported on failure.
DERIVED = (
    ("sdks/python/pyproject.toml", r'^version = "', "maturin fills the dynamic version from sdks/python/Cargo.toml"),
    ("sdks/python/src/tidegraph/__init__.py", r'^__version__ = "', "it re-exports the compiled module attribute"),
    ("sdks/cpp/CMakeLists.txt", r"^\s*VERSION [0-9]+\.", "the CMake package parses the workspace manifest"),
)


def fail(message: str) -> None:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(1)


def workspace_version() -> str:
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    start = text.find("[workspace.package]")
    if start < 0:
        fail("Cargo.toml: [workspace.package] is missing")
    end = text.find("\n[", start)
    block = text[start : end if end >= 0 else len(text)]
    match = re.search(r'^version = "([^"]+)"', block, re.MULTILINE)
    if match is None:
        fail("Cargo.toml: [workspace.package] has no version line")
    return match.group(1)


def header_macro(text: str, name: str) -> str | None:
    match = re.search(rf"^#define {name} (.+)$", text, re.MULTILINE)
    return None if match is None else match.group(1).strip().strip('"')


def main() -> int:
    version = workspace_version()
    problems: list[str] = []

    header_path = ROOT / HEADER
    header_text = ""
    if not header_path.exists():
        problems.append(f"{HEADER}: file is missing")
    else:
        header_text = header_path.read_text(encoding="utf-8")
        parts = version.split(".")
        if len(parts) != 3:
            problems.append(f"Cargo.toml: version {version} is not <major>.<minor>.<patch>")
        else:
            for name, index in HEADER_MACROS:
                declared = header_macro(header_text, name)
                if declared is None:
                    problems.append(f"{HEADER}: {name} is missing")
                elif declared != parts[index]:
                    problems.append(f"{HEADER}: {name} is {declared}, workspace says {parts[index]}")
            declared_string = header_macro(header_text, "TG_VERSION_STRING")
            if declared_string is None:
                problems.append(f"{HEADER}: TG_VERSION_STRING is missing")
            elif declared_string != version:
                problems.append(f"{HEADER}: TG_VERSION_STRING is {declared_string}, workspace says {version}")

    for relative, pattern in REFERENCES:
        path = ROOT / relative
        if not path.exists():
            problems.append(f"{relative}: file is missing")
            continue
        match = re.search(pattern, path.read_text(encoding="utf-8"), re.MULTILINE)
        if match is None:
            problems.append(f"{relative}: no version matching {pattern!r}")
        elif match.group(1) != version:
            problems.append(f"{relative}: says {match.group(1)}, workspace says {version}")

    for relative, pattern, reason in DERIVED:
        path = ROOT / relative
        if not path.exists():
            problems.append(f"{relative}: file is missing")
            continue
        if re.search(pattern, path.read_text(encoding="utf-8"), re.MULTILINE):
            problems.append(f"{relative}: hard-codes a version, but {reason}")

    cargo_toml_text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    for match in re.finditer(
        r'^(tg-[a-z0-9-]+)\s*=\s*\{\s*version\s*=\s*"([^"]+)"\s*,\s*path\s*=\s*"crates/',
        cargo_toml_text,
        re.MULTILINE,
    ):
        crate_name, dep_ver = match.group(1), match.group(2)
        if dep_ver != version:
            problems.append(
                f"Cargo.toml [workspace.dependencies] {crate_name}: says {dep_ver}, workspace says {version}"
            )

    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        print(f"error: the version must be {version} everywhere listed above", file=sys.stderr)
        return 1

    print(
        f"version {version}: {len(REFERENCES)} references and {len(HEADER_MACROS) + 1} header macros agree, "
        f"{len(DERIVED)} spots stay derived"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
