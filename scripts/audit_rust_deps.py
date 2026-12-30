#!/usr/bin/env python3
"""List direct third-party licenses and check the resolved Rust version floor.

License declarations are informational. Only Cargo failures and incompatible
declared Rust versions fail the check. Both product lock files stay read-only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ("Cargo.toml", "sdks/python/Cargo.toml")


def run(*args: str) -> str:
    return subprocess.check_output(args, cwd=ROOT, encoding="utf-8")


def version(text: str) -> tuple[int, ...]:
    parts = tuple(map(int, text.split(".")))
    return parts + (0,) * (3 - len(parts))


def metadata(manifest: str, target: str, offline: bool) -> dict:
    flags = ["--offline"] if offline else []
    return json.loads(run(
        "cargo", "metadata", "--manifest-path", manifest, "--locked", *flags,
        "--format-version", "1", "--filter-platform", target, "--all-features",
    ))


def rust_versions(manifest: str, packages: list[dict]) -> dict:
    config = tomllib.loads((ROOT / manifest).read_text(encoding="utf-8"))
    floor = config.get("workspace", config)["package"]["rust-version"]
    return {
        "rust_version": floor,
        "resolved": len(packages),
        "higher_minimum": sorted(
            f"{p['name']} {p['version']} ({p['rust_version']})"
            for p in packages if p["rust_version"] and version(p["rust_version"]) > version(floor)
        ),
        "undeclared_minimum": sum(p["rust_version"] is None for p in packages),
    }


def direct_dependencies(graph: dict, internal: set[str]) -> list[dict]:
    """Follow one resolved edge from each workspace member, including dev and build."""
    packages = {p["id"]: p for p in graph["packages"]}
    members = set(graph["workspace_members"])
    uses: dict[str, dict[str, set[str]]] = {}
    for node in graph["resolve"]["nodes"]:
        if node["id"] not in members:
            continue
        owner = packages[node["id"]]["name"]
        for dep in node["deps"]:
            # Package IDs distinguish renamed dependencies and parallel versions.
            if dep["pkg"] in internal:
                continue
            kinds = uses.setdefault(dep["pkg"], {})
            for edge in dep["dep_kinds"]:
                kinds.setdefault(edge["kind"] or "normal", set()).add(owner)

    rows = []
    for pkg_id, kinds in uses.items():
        pkg = packages[pkg_id]
        rows.append({
            "name": pkg["name"],
            "version": pkg["version"],
            "license": pkg["license"],
            "license_file": pkg["license_file"],
            "used_by": {kind: sorted(owners) for kind, owners in sorted(kinds.items())},
        })
    return sorted(rows, key=lambda row: (row["name"], row["version"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--msrv-only", action="store_true",
                        help="check Rust versions without collecting license declarations")
    args = parser.parse_args()
    target = args.target or next(
        line.removeprefix("host: ") for line in run("rustc", "-vV").splitlines()
        if line.startswith("host: ")
    )
    graphs = {m: metadata(m, target, args.offline) for m in MANIFESTS}
    # The Python project depends on the Rust facade across a workspace boundary.
    internal = {member for g in graphs.values() for member in g["workspace_members"]}
    reports = {}
    for manifest, graph in graphs.items():
        info = rust_versions(manifest, graph["packages"])
        if not args.msrv_only:
            info["direct_dependencies"] = direct_dependencies(graph, internal)
        reports[manifest] = info
        if not args.json:
            print(target, manifest, "declared", info["rust_version"], "higher",
                  info["higher_minimum"], "undeclared", info["undeclared_minimum"])
            if not args.msrv_only:
                print(len(info["direct_dependencies"]), "direct third-party packages (informational)")
                for row in info["direct_dependencies"]:
                    declaration = row["license"] or row["license_file"] or "(missing)"
                    owners = ", ".join(f"{k}={','.join(v)}" for k, v in row["used_by"].items())
                    print(" ", row["name"], row["version"], declaration, owners)
    if args.json:
        print(json.dumps({"target": target, "manifests": reports}, indent=2, sort_keys=True))
    return int(any(info["higher_minimum"] for info in reports.values()))


if __name__ == "__main__":
    sys.exit(main())
