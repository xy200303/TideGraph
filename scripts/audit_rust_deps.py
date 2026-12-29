#!/usr/bin/env python3
"""Inspect the resolved Rust dependency trees without changing either lock file.

The license column is Cargo metadata. An unrecognized expression needs review.
This inventory neither issues legal approvals nor proves MSRV compatibility.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"}
TARGETS = {
    "library": ("Cargo.toml", ["-p", "tidegraph", "-p", "tg-ffi"]),
    "server": ("Cargo.toml", ["-p", "tg-server"]),
    "python": ("sdks/python/Cargo.toml", []),
}


def run(*args: str) -> str:
    return subprocess.check_output(args, cwd=ROOT, encoding="utf-8")


def approved_form(expression: str) -> bool:
    # Recognize only flat clauses found in the manifests. Nested terms, WITH,
    # missing declarations and unfamiliar operators go to manual review.
    if not re.fullmatch(r"[\w.+/\- ]+", expression):
        return False
    return any(
        all(term.strip() in ALLOWED for term in option.split(" AND "))
        for option in expression.replace("/", " OR ").split(" OR ")
    )


def version(text: str) -> tuple[int, ...]:
    parts = tuple(map(int, text.split(".")))
    return parts + (0,) * (3 - len(parts))


def inspect(manifest: str, target: str, offline: bool, roots: dict[str, list[str]]) -> dict:
    config = tomllib.loads((ROOT / manifest).read_text(encoding="utf-8"))
    floor = config.get("workspace", config)["package"]["rust-version"]
    base = ["--manifest-path", manifest, "--locked"]
    if offline:
        base.append("--offline")
    metadata = json.loads(run("cargo", "metadata", *base, "--format-version", "1",
                              "--filter-platform", target, "--all-features"))
    packages = metadata["packages"]
    unsupported = sorted(
        f"{p['name']} {p['version']} ({p['rust_version']})"
        for p in packages if p["rust_version"] and version(p["rust_version"]) > version(floor)
    )
    report = {
        "rust_version": floor,
        "resolved": len(packages),
        "higher_minimum": unsupported,
        "undeclared_minimum": sum(p["rust_version"] is None for p in packages),
        "profiles": {},
    }
    for name, selected in roots.items():
        for profile, edges, features in [
            ("default", "normal,build", []),
            ("full", "normal,build", ["--all-features"]),
            ("test", "normal,build,dev", ["--all-features"]),
        ]:
            lines = run("cargo", "tree", *base, "--target", target, *selected,
                        "--prefix", "none", "--format", "{p}|{l}", "--edges", edges, *features)
            entries = {}
            for line in lines.splitlines():
                if not line.strip():
                    continue
                pkg, license_text = line.removesuffix(" (*)").rsplit("|", 1)
                pkg = pkg.split(" (", 1)[0]
                entries[pkg] = license_text.strip()
            review = {k: v for k, v in sorted(entries.items()) if not approved_form(v)}
            report["profiles"][f"{name}-{profile}"] = {"packages": len(entries), "review": review}
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--strict", action="store_true",
                        help="return a failure for any pending license review")
    args = parser.parse_args()
    target = args.target or next(
        line.removeprefix("host: ") for line in run("rustc", "-vV").splitlines()
        if line.startswith("host: ")
    )
    reports = {}
    failed = False
    for manifest in sorted({m for m, _ in TARGETS.values()}):
        roots = {name: flags for name, (m, flags) in TARGETS.items() if m == manifest}
        info = inspect(manifest, target, args.offline, roots)
        reports[manifest] = info
        failed |= bool(info["higher_minimum"])
        if not args.json:
            print(target, manifest, "declared", info["rust_version"], "higher",
                  info["higher_minimum"], "undeclared", info["undeclared_minimum"])
        for profile, row in info["profiles"].items():
            failed |= args.strict and bool(row["review"])
            if not args.json:
                print(profile, row["packages"], "packages,", len(row["review"]), "for review")
                for expr in sorted(set(row["review"].values())):
                    print("  ", expr or "(missing)", ", ".join(
                        name for name, value in row["review"].items() if value == expr))
    if args.json:
        print(json.dumps({"target": target, "manifests": reports}, indent=2, sort_keys=True))
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
