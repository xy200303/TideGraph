#!/usr/bin/env python3
"""Check normal workspace dependencies and disk execution boundaries without building."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Only these production edges are allowed. Optional and build dependencies
# are visible in metadata even when the default CPU build does not select them.
DIRECT = {
    "tg-core": set(),
    "tg-model": {"tg-core"},
    "tg-statistics": {"tg-core"},
    "tg-backend": {"tg-core", "tg-model", "tg-statistics"},
    "tg-kernels-cpu": {"tg-core", "tg-backend"},
    "tg-kernels-gpu": {"tg-core", "tg-backend"},
    "tg-statistics-cpu": {"tg-core", "tg-model", "tg-statistics"},
    "tg-analytics-cpu": {"tg-core", "tg-model", "tg-backend", "tg-statistics-cpu"},
    "tg-analytics-gpu": {"tg-core", "tg-model", "tg-backend", "tg-kernels-gpu"},
    "tg-runtime": {
        "tg-core", "tg-model", "tg-backend", "tg-analytics-cpu", "tg-kernels-cpu",
        "tg-analytics-gpu", "tg-kernels-gpu",
    },
    "tg-distributed": {"tg-core", "tg-model", "tg-backend", "tg-runtime"},
    "tidegraph": {"tg-core", "tg-model", "tg-backend", "tg-runtime", "tg-distributed"},
    "tg-ffi": {"tg-core", "tg-runtime", "tg-distributed"},
    "tg-server": {"tg-core", "tg-runtime", "tg-distributed"},
}


def dependency_problems(metadata: dict) -> list[str]:
    packages = {pkg["name"]: pkg for pkg in metadata["packages"]}
    problems = [
        f"update architecture rules for {name}" for name in sorted(packages.keys() ^ DIRECT.keys())
    ]
    for name, package in packages.items():
        features = package["features"]
        for target in package.get("targets", []):
            if Path(target["src_path"]).resolve().is_relative_to(ROOT / "benchmarks"):
                problems.append(f"production target references benchmark: {name} -> {target['name']}")
        for dep in package["dependencies"]:
            other = dep["name"]
            path = dep.get("path")
            if other not in DIRECT and not path:
                continue
            if path and Path(path).resolve().is_relative_to(ROOT / "benchmarks"):
                problems.append(f"production depends on benchmark: {name} -> {other}")
                continue
            if dep["kind"] == "dev":
                continue
            if other not in DIRECT.get(name, ()):
                problems.append(f"invalid dependency {name} -> {other}")
                continue
            if name == "tg-runtime" and other.endswith("-gpu"):
                key = dep.get("rename") or other
                if not dep["optional"] or f"dep:{key}" not in features.get("gpu", ()):
                    problems.append(f"{name} -> {other} must be optional under gpu")
    return problems


def cpu_tree_problems(tree: str) -> list[str]:
    """The default CPU tree must not pull in an asynchronous runtime."""
    forbidden = {"wgpu", "cudarc", "tonic", "arrow-flight", "governor", "postgres",
                 "redb", "object_store", "tokio", "foyer-memory", "foyer-tokio"}
    problems = []
    stack = []
    for line in tree.splitlines():
        row = re.fullmatch(r"(\d+)(\S+) v[^|]+\|(.*)", line.removesuffix(" (*)"))
        if not row:
            return [f"unrecognized CPU dependency row: {line}"]
        depth, name = int(row[1]), row[2]
        if depth > len(stack) or (depth == 0 and (stack or name != "tidegraph")):
            return [f"invalid CPU dependency depth: {line}"]
        del stack[depth:]
        if name in forbidden or name.startswith(("wgpu-", "tonic-", "tokio-")):
            problems.append(f"unexpected default CPU dependency: {name}")
        stack.append(name)
    return problems if stack else ["empty CPU dependency tree"]


def dependency_report(metadata: dict) -> list[str]:
    """Direct production relationships from Cargo, independent of the allowlist."""
    packages = {pkg["name"]: pkg for pkg in metadata["packages"]}
    users = {name: set() for name in packages}
    edges = {}
    for name, pkg in packages.items():
        regular, optional = set(), set()
        for dep in pkg["dependencies"]:
            target = dep["name"]
            if dep["kind"] == "dev" or target not in packages:
                continue
            (optional if dep["optional"] else regular).add(target)
            users[target].add(name)
        edges[name] = (regular, optional - regular)
    lines = ["Package | Direct users | Required | Optional"]
    for name in sorted(packages, key=lambda n: (-len(users[n]), n)):
        regular, optional = (", ".join(sorted(s)) or "-" for s in edges[name])
        lines.append(f"{name} | {len(users[name])} | {regular} | {optional}")
    return lines


def workspace_problems(report: bool = False) -> list[str]:
    metadata = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--no-deps", "--locked", "--format-version", "1"],
            cwd=ROOT,
        )
    )
    tree = subprocess.check_output(
        ["cargo", "tree", "-p", "tidegraph", "--locked", "--prefix", "depth", "--format", "{p}|{f}"],
        cwd=ROOT, encoding="utf-8",
    )
    if report:
        print("\n".join(dependency_report(metadata)))
    return dependency_problems(metadata) + cpu_tree_problems(tree)


def disk_problems() -> list[str]:
    # This lightweight source check complements the zero-budget parity test.
    # Only explicit imports may bypass the catalog admission check.
    problems = []
    for crate in ("analytics-cpu", "analytics-gpu", "statistics-cpu", "model", "distributed"):
        for path in sorted((ROOT / "crates" / crate / "src").rglob("*.rs")):
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if re.search(r"\bmaterialize_in_memory\s*\(", line.split("//", 1)[0]):
                    problems.append(f"{path.relative_to(ROOT)}:{lineno} bypasses the CSR budget")
    return problems


def binding_problems(root: Path = ROOT) -> list[str]:
    """Only the composition root may name implementation crates in tg-runtime.

    This checks source references including optional features. Cargo metadata
    enforces inter-crate boundaries separately. Keep diagnostics file-specific.
    """
    runtime = root / "crates/runtime/src"
    concrete = re.compile(r"\btg_(?:analytics|kernels)_(?:cpu|gpu)\b")
    problems = []
    for path in sorted(runtime.rglob("*.rs")):
        if path == runtime / "builtin.rs":
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if concrete.search(line.split("//", 1)[0]):
                problems.append(
                    f"{path.relative_to(root)}:{number} references a concrete implementation "
                    "outside builtin.rs. Bind through tg-backend"
                )
    return problems


def kernel_memory_problems(root: Path = ROOT) -> list[str]:
    """Migrated CPU kernels consume workspaces and declare sizes at registration."""
    base = root / "crates/analytics-cpu/src"
    control = re.compile(
        r"\b(?:Headroom|ResourceBudget|resource_budget|process_budget|reserve_measured|"
        r"reserve_spare|plannable_host_bytes|set_limit|into_resident|measure_host)\b"
    )
    problems = []
    for module in ("bfs", "wcc", "mst", "pagerank", "centrality", "spectral", "traversal"):
        for path in [base / f"{module}.rs", *sorted((base / module).rglob("*.rs"))]:
            if not path.is_file() or path.name == "tests.rs":
                continue
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if control.search(line.split("//", 1)[0]):
                    problems.append(f"{path.relative_to(root)}:{n} move memory policy to runtime or storage")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="show actual workspace dependencies")
    args = parser.parse_args()
    problems = workspace_problems(args.report) + disk_problems() + binding_problems() + kernel_memory_problems()
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if problems:
        return 1
    print("Architecture checks passed for workspace dependencies, kernel binding, default CPU features and disk analytics")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
