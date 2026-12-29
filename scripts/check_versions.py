#!/usr/bin/env python3
"""Verify that all synced files and release tags match `versions.toml`.

`versions.toml` at the repository root is the single source of truth for:
  - `core`: Rust workspace crates (`tg-*`, `tidegraph`, `tg-server`, `tg-ffi`) and C99 ABI (`include/tidegraph.h`)
  - `sdks.python`: Python wheel & PyO3 extension (`sdks/python/Cargo.toml`)
  - `sdks.go`: Go module (`sdks/go/version.go`)
  - `sdks.cpp`: C++20 CMake package (`sdks/cpp/CMakeLists.txt`)

Run `python scripts/release.py sync` after editing `versions.toml` to update every derived target.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSIONS_FILE = ROOT / "versions.toml"
SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+$")


@dataclass(frozen=True)
class VersionConfig:
    core: str
    python: str
    go: str
    cpp: str

    @property
    def cpp_git_tag(self) -> str:
        return f"v{self.core}" if self.cpp == self.core else f"sdks/cpp/v{self.cpp}"

    @property
    def cpp_major_minor(self) -> str:
        major, minor, _ = self.cpp.split(".")
        return f"{major}.{minor}"

    def to_dict(self) -> dict[str, str]:
        return {
            "core": self.core,
            "python": self.python,
            "go": self.go,
            "cpp": self.cpp,
        }


def parse_versions_toml(path: Path = VERSIONS_FILE) -> VersionConfig:
    if not path.exists():
        raise ValueError(f"{path.relative_to(ROOT)} is missing")
    raw = path.read_bytes().decode("utf-8")
    data: dict[str, object]
    try:
        import tomllib  # Python 3.11+

        data = tomllib.loads(raw)
    except ModuleNotFoundError:
        # Minimal fallback parser for Python < 3.11
        section = ""
        parsed: dict[str, object] = {}
        sdks: dict[str, str] = {}
        for line in raw.splitlines():
            stripped = line.split("#", 1)[0].strip()
            if not stripped:
                continue
            if stripped.startswith("[") and stripped.endswith("]"):
                section = stripped[1:-1].strip()
                continue
            m = re.match(r'^([a-zA-Z0-9_-]+)\s*=\s*"([^"]+)"$', stripped)
            if m:
                k, v = m.group(1), m.group(2)
                if section == "sdks":
                    sdks[k] = v
                elif section == "":
                    parsed[k] = v
        parsed["sdks"] = sdks
        data = parsed

    core = data.get("core")
    sdks_obj = data.get("sdks")
    if not isinstance(core, str) or not isinstance(sdks_obj, dict):
        raise ValueError("versions.toml must define `core = \"x.y.z\"` and `[sdks]` table")

    python_ver = sdks_obj.get("python")
    go_ver = sdks_obj.get("go")
    cpp_ver = sdks_obj.get("cpp")
    for label, val in (("core", core), ("sdks.python", python_ver), ("sdks.go", go_ver), ("sdks.cpp", cpp_ver)):
        if not isinstance(val, str) or not SEMVER_RE.match(val):
            raise ValueError(f"versions.toml: `{label}` must be <major>.<minor>.<patch>, got {val!r}")

    assert isinstance(python_ver, str) and isinstance(go_ver, str) and isinstance(cpp_ver, str)
    return VersionConfig(core=core, python=python_ver, go=go_ver, cpp=cpp_ver)


# Files that must never hard-code a literal version string.
DERIVED = (
    (
        "sdks/python/pyproject.toml",
        r'^version = "',
        "maturin fills the dynamic version from sdks/python/Cargo.toml",
    ),
    (
        "sdks/python/src/tidegraph/__init__.py",
        r'^__version__ = "',
        "it re-exports the compiled module attribute",
    ),
    (
        "sdks/cpp/CMakeLists.txt",
        r"^\s*VERSION [0-9]+\.",
        "project() uses ${TIDEGRAPH_VERSION} resolved from versions.toml",
    ),
)

HEADER = "include/tidegraph.h"
GO_HEADER = "sdks/go/internal/ffi/include/tidegraph.h"
HEADER_MACROS = (
    ("TG_VERSION_MAJOR", 0),
    ("TG_VERSION_MINOR", 1),
    ("TG_VERSION_PATCH", 2),
)


def workspace_package_version(cargo_toml_text: str) -> str | None:
    start = cargo_toml_text.find("[workspace.package]")
    if start < 0:
        return None
    end = cargo_toml_text.find("\n[", start)
    block = cargo_toml_text[start : end if end >= 0 else len(cargo_toml_text)]
    match = re.search(r'^version = "([^"]+)"', block, re.MULTILINE)
    return None if match is None else match.group(1)


def header_macro(text: str, name: str) -> str | None:
    match = re.search(rf"^#define {name} (.+)$", text, re.MULTILINE)
    return None if match is None else match.group(1).strip().strip('"')


def check_all(cfg: VersionConfig) -> list[str]:
    problems: list[str] = []

    # 1. Root Cargo.toml (`core`)
    cargo_path = ROOT / "Cargo.toml"
    if not cargo_path.exists():
        problems.append("Cargo.toml: file is missing")
    else:
        cargo_text = cargo_path.read_bytes().decode("utf-8")
        ws_ver = workspace_package_version(cargo_text)
        if ws_ver != cfg.core:
            problems.append(f"Cargo.toml [workspace.package]: says {ws_ver}, versions.toml core says {cfg.core}")
        for match in re.finditer(
            r'^(tg-[a-z0-9-]+)\s*=\s*\{\s*version\s*=\s*"([^"]+)"\s*,\s*path\s*=\s*"crates/',
            cargo_text,
            re.MULTILINE,
        ):
            crate_name, dep_ver = match.group(1), match.group(2)
            if dep_ver != cfg.core:
                problems.append(
                    f"Cargo.toml [workspace.dependencies] {crate_name}: says {dep_ver}, versions.toml core says {cfg.core}"
                )

    # The benchmark package has its own version. Its path dependency tracks the core.
    if (ROOT / "benchmarks/Cargo.toml").is_file():
        lock = ROOT / "benchmarks/Cargo.lock"
        content = lock.read_text(encoding="utf-8") if lock.is_file() else ""
        dependency = re.search(r'^name = "tidegraph"\nversion = "([^"]+)"', content, re.MULTILINE)
        if not dependency or dependency.group(1) != cfg.core:
            problems.append(f"benchmarks/Cargo.lock must pin the tidegraph path dependency to {cfg.core}")

    # 2. C99 Header & Go header copy (`core`)
    header_path = ROOT / HEADER
    go_header_path = ROOT / GO_HEADER
    if not header_path.exists():
        problems.append(f"{HEADER}: file is missing")
    else:
        header_bytes = header_path.read_bytes()
        header_text = header_bytes.decode("utf-8")
        parts = cfg.core.split(".")
        for name, index in HEADER_MACROS:
            declared = header_macro(header_text, name)
            if declared != parts[index]:
                problems.append(f"{HEADER}: {name} is {declared}, versions.toml core says {parts[index]}")
        declared_string = header_macro(header_text, "TG_VERSION_STRING")
        if declared_string != cfg.core:
            problems.append(f"{HEADER}: TG_VERSION_STRING is {declared_string}, versions.toml core says {cfg.core}")
        if not go_header_path.exists():
            problems.append(f"{GO_HEADER}: file is missing")
        elif go_header_path.read_bytes() != header_bytes:
            problems.append(f"{GO_HEADER}: differs from {HEADER}; run `python scripts/release.py sync`")

    # 3. Pattern references mapped to their component version in `versions.toml`
    references = (
        ("sdks/python/Cargo.toml", r'^version = "([^"]+)"', cfg.python, "sdks.python"),
        ("sdks/go/tidegraph/doc.go", r'^const SDKVersion = "([^"]+)"', cfg.go, "sdks.go"),
        ("sdks/cpp/CMakeLists.txt", r'^set\(_tg_cpp_sdk_version "([^"]+)"\)', cfg.cpp, "sdks.cpp"),
        ("README.md", r"release-v([0-9]+\.[0-9]+\.[0-9]+)-", cfg.core, "core"),
        ("README.md", r'alt="Release v([0-9]+\.[0-9]+\.[0-9]+)"', cfg.core, "core"),
        ("README.md", r"TideGraph/sdks/go@v([0-9]+\.[0-9]+\.[0-9]+)", cfg.go, "sdks.go"),
        ("README.zh-CN.md", r"release-v([0-9]+\.[0-9]+\.[0-9]+)-", cfg.core, "core"),
        ("README.zh-CN.md", r'alt="Release v([0-9]+\.[0-9]+\.[0-9]+)"', cfg.core, "core"),
        ("README.zh-CN.md", r"TideGraph/sdks/go@v([0-9]+\.[0-9]+\.[0-9]+)", cfg.go, "sdks.go"),
        ("website/src/site.ts", r"^export const version = '([^']+)'", cfg.core, "core"),
        ("website/src/site.ts", r"^\s*python:\s*'([^']+)'", cfg.python, "sdks.python"),
        ("website/src/site.ts", r"^\s*go:\s*'([^']+)'", cfg.go, "sdks.go"),
        ("website/src/site.ts", r"^\s*cpp:\s*'([^']+)'", cfg.cpp, "sdks.cpp"),
        ("website/src/content/docs/sdk/go.mdx", r"`sdks/go/v([0-9]+\.[0-9]+\.[0-9]+)`", cfg.go, "sdks.go"),
        ("website/src/content/docs/sdk/go.en.mdx", r"`sdks/go/v([0-9]+\.[0-9]+\.[0-9]+)`", cfg.go, "sdks.go"),
        ("website/src/content/docs/sdk/cpp.mdx", r"^\s*GIT_TAG\s+([^\s\r\n]+)", cfg.cpp_git_tag, "cpp_git_tag"),
        ("website/src/content/docs/sdk/cpp.en.mdx", r"^\s*GIT_TAG\s+([^\s\r\n]+)", cfg.cpp_git_tag, "cpp_git_tag"),
        (
            "website/src/content/docs/sdk/cpp.mdx",
            r"find_package\(tidegraph ([0-9]+\.[0-9]+) REQUIRED\)",
            cfg.cpp_major_minor,
            "sdks.cpp major.minor",
        ),
        (
            "website/src/content/docs/sdk/cpp.en.mdx",
            r"find_package\(tidegraph ([0-9]+\.[0-9]+) REQUIRED\)",
            cfg.cpp_major_minor,
            "sdks.cpp major.minor",
        ),
    )

    for relative, pattern, expected, label in references:
        path = ROOT / relative
        if not path.exists():
            problems.append(f"{relative}: file is missing")
            continue
        text = path.read_bytes().decode("utf-8")
        match = re.search(pattern, text, re.MULTILINE)
        if match is None:
            problems.append(f"{relative}: no version matching {pattern!r}")
        elif match.group(1) != expected:
            problems.append(f"{relative}: says {match.group(1)!r}, versions.toml ({label}) says {expected!r}")

    # 4. Derived files that must not hard-code version literals
    for relative, pattern, reason in DERIVED:
        path = ROOT / relative
        if not path.exists():
            problems.append(f"{relative}: file is missing")
            continue
        text = path.read_bytes().decode("utf-8")
        if re.search(pattern, text, re.MULTILINE):
            problems.append(f"{relative}: hard-codes a version, but {reason}")

    return problems


def changelog_has_heading(headings: list[str]) -> bool:
    changelog_path = ROOT / "CHANGELOG.md"
    if not changelog_path.exists():
        return False
    text = changelog_path.read_bytes().decode("utf-8")
    for h in headings:
        if re.search(rf"^## \[{re.escape(h)}\](?:\s|-|$)", text, re.MULTILINE):
            return True
    return False


def verify_tag(cfg: VersionConfig, raw_tag: str) -> list[str]:
    tag = raw_tag[len("refs/tags/") :] if raw_tag.startswith("refs/tags/") else raw_tag
    problems: list[str] = []

    m_core = re.match(r"^v([0-9]+\.[0-9]+\.[0-9]+)$", tag)
    m_sdk = re.match(r"^sdks/(python|go|cpp)/v([0-9]+\.[0-9]+\.[0-9]+)$", tag)

    if m_core:
        ver = m_core.group(1)
        if ver != cfg.core:
            problems.append(f"tag {tag!r} expects versions.toml core = {ver!r}, but found {cfg.core!r}")
        if not changelog_has_heading([ver]):
            problems.append(f"CHANGELOG.md has no `## [{ver}]` section for tag {tag!r}")
    elif m_sdk:
        sdk_name, ver = m_sdk.group(1), m_sdk.group(2)
        actual = getattr(cfg, sdk_name)
        if ver != actual:
            problems.append(
                f"tag {tag!r} expects versions.toml sdks.{sdk_name} = {ver!r}, but found {actual!r}"
            )
        if not changelog_has_heading([f"{sdk_name}-{ver}", ver]):
            problems.append(
                f"CHANGELOG.md has no `## [{sdk_name}-{ver}]` or `## [{ver}]` section for tag {tag!r}"
            )
    else:
        problems.append(
            f"unrecognized release tag format {tag!r}; expected `vX.Y.Z` or `sdks/<python|go|cpp>/vX.Y.Z`"
        )

    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate TideGraph version consistency against versions.toml.")
    parser.add_argument("--json", action="store_true", help="Print versions.toml values as JSON after validation.")
    parser.add_argument(
        "--verify-tag",
        metavar="TAG",
        help="Also verify that a Git tag (e.g. v0.4.5 or sdks/python/v0.4.6) matches versions.toml and CHANGELOG.md.",
    )
    args = parser.parse_args(argv)

    try:
        cfg = parse_versions_toml()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    problems = check_all(cfg)
    if args.verify_tag:
        problems.extend(verify_tag(cfg, args.verify_tag))

    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        print("hint: edit `versions.toml` and run `python scripts/release.py sync`", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(cfg.to_dict()))
    else:
        summary = (
            f"versions ok (core={cfg.core}, python={cfg.python}, go={cfg.go}, cpp={cfg.cpp}): "
            f"all manifests, headers, docs and {len(DERIVED)} derived spots agree"
        )
        if args.verify_tag:
            summary += f" [verified tag: {args.verify_tag}]"
        print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
