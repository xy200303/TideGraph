#!/usr/bin/env python3
"""Check workspace dependencies, execution boundaries, and Rust directory layout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from layout_check import (
    CargoTarget,
    LargeFileEntry,
    LayoutIssue,
    LayoutScanResult,
    cargo_targets_from_manifests,
    cargo_targets_from_metadata,
    collect_git_revision_snapshot,
    collect_worktree_files,
    compare_layout_no_new,
    format_layout_report,
    layout_problems,
    scan_layout,
    scan_revision_layout,
    scan_worktree_layout,
    strip_rust_non_code,
)

ROOT = Path(__file__).resolve().parents[1]

__all__ = [
    "CargoTarget",
    "DIRECT",
    "LargeFileEntry",
    "LayoutIssue",
    "LayoutScanResult",
    "ROOT",
    "binding_problems",
    "cargo_targets_from_manifests",
    "cargo_targets_from_metadata",
    "collect_git_revision_snapshot",
    "collect_worktree_files",
    "compare_layout_no_new",
    "cpu_tree_problems",
    "dependency_problems",
    "dependency_report",
    "disk_problems",
    "format_layout_report",
    "kernel_memory_problems",
    "kernel_allocation_problems",
    "layout_problems",
    "scan_layout",
    "scan_revision_layout",
    "scan_worktree_layout",
    "strip_rust_non_code",
    "workspace_problems",
]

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


def _read_utf8(path: Path, root: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        rel = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
        raise RuntimeError(f"cannot read {rel}: {exc}") from exc


def disk_problems(root: Path = ROOT) -> list[str]:
    # This lightweight source check complements the zero-budget parity test.
    # Only explicit imports may bypass the catalog admission check.
    problems = []
    for crate in ("analytics-cpu", "analytics-gpu", "statistics-cpu", "model", "distributed"):
        src_dir = root / "crates" / crate / "src"
        if not src_dir.is_dir():
            continue
        for path in sorted(src_dir.rglob("*.rs")):
            for lineno, line in enumerate(_read_utf8(path, root).splitlines(), 1):
                if re.search(r"\bmaterialize_in_memory\s*\(", line.split("//", 1)[0]):
                    problems.append(f"{path.relative_to(root).as_posix()}:{lineno} bypasses the CSR budget")
    return problems


def binding_problems(root: Path = ROOT) -> list[str]:
    """Only the composition root may name implementation crates in tg-runtime.

    This checks source references including optional features. Cargo metadata
    enforces inter-crate boundaries separately. Keep diagnostics file-specific.
    """
    runtime = root / "crates/runtime/src"
    concrete = re.compile(r"\btg_(?:analytics|kernels)_(?:cpu|gpu)\b")
    problems = []
    if not runtime.is_dir():
        return problems
    for path in sorted(runtime.rglob("*.rs")):
        if path in (runtime / "builtin.rs", runtime / "builtin" / "mod.rs"):
            continue
        for number, line in enumerate(_read_utf8(path, root).splitlines(), 1):
            if concrete.search(line.split("//", 1)[0]):
                problems.append(
                    f"{path.relative_to(root).as_posix()}:{number} references a concrete implementation "
                    "outside builtin.rs. Bind through tg-backend"
                )
    return problems



_KERNEL_CRATES = ("analytics-cpu", "analytics-gpu", "kernels-cpu", "kernels-gpu", "statistics-cpu")
_CONTAINERS = (
    r"Vec|VecDeque|BinaryHeap|LinkedList|(?:A|Fx)?Hash(?:Map|Set)|BTree(?:Map|Set)|"
    r"SmallVec|TinyVec|IndexMap|IndexSet|BitVec"
)


def _production_code(code: str) -> str:
    """Blank out inline test modules and functions, preserving line numbers."""
    test = re.compile(r"#\s*\[\s*(?:cfg\s*\(\s*test\s*\)|test)\s*\]\s*"
                      r"(?:#\[[^\]]*\]\s*)*(?:pub(?:\([^)]*\))?\s+)?(?:mod|fn)\s+[^;{]+\{")
    start = 0
    chunks = []
    while match := test.search(code, start):
        chunks.append(code[start:match.start()])
        depth = 1
        start = match.end()
        while start < len(code) and depth:
            depth += (code[start] == "{") - (code[start] == "}")
            start += 1
        chunks.append("\n" * code.count("\n", match.start(), start))
    return "".join(chunks) + code[start:]


def _allocation_sites(code: str):
    # A Vec in a wire schema, return type or borrowed parameter allocates nothing.
    aliases = re.findall(rf"\b(?:{_CONTAINERS})\s+as\s+(\w+)", code)
    aliases += re.findall(rf"\btype\s+(\w+)(?:<[^;=]*>)?\s*=\s*(?:\w+::)*(?:{_CONTAINERS})\b", code)
    names = "|".join([_CONTAINERS, *map(re.escape, aliases)])
    alloc = re.compile(
        rf"\b(?:{names})\s*::\s*(?:<[^;{{}}]*?>\s*::\s*)?"
        r"(?:new|from|from_iter|default|with_capacity|with_hasher|with_capacity_and_hasher|from_raw_parts)\b"
        r"|\b(?:vec|smallvec|bitvec)\s*!\s*[\[({]"
        r"|\.\s*(?:to_vec|into_vec|collect_into_vec)\s*\("
        r"|\.\s*collect\s*(?:::\s*<[^;{}]*?>\s*)?\(\s*\)"
        rf"|:\s*(?:\w+::)*(?:{names})\b[^;=]*=\s*Default\s*::\s*default\s*\("
    )
    for match in alloc.finditer(code):
        yield code.count("\n", 0, match.start()) + 1


def kernel_allocation_problems(root: Path = ROOT) -> list[str]:
    """Catch common raw host allocations in computation, including managed GPU host paths."""
    problems = []
    parents: dict[Path, str] = {}
    for crate in (*_KERNEL_CRATES, "distributed", "backend"):
        src = root / "crates" / crate / "src"
        for path in sorted(src.rglob("*.rs")):
            relative = path.relative_to(src)
            if "tests" in relative.parts or path.name == "tests.rs":
                continue
            if crate == "backend" and relative.parts[0] not in {"contracts", "structures", "rules.rs", "types.rs"}:
                continue
            if crate == "distributed":
                # Job orchestration, wire codecs, partition routing and checkpoints
                # have separate lifetime and ownership rules.
                if not _worker_kernel(relative):
                    continue
            parent = path.parent / ("lib.rs" if path.parent == src else "mod.rs")
            if path != parent and parent.is_file():
                if parent not in parents:
                    parents[parent] = strip_rust_non_code(_read_utf8(parent, root))
                outer = parents[parent]
                if re.search(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]\s*"
                             rf"(?:pub(?:\([^)]*\))?\s+)?mod\s+{re.escape(path.stem)}\s*;", outer):
                    continue
            code = _production_code(strip_rust_non_code(_read_utf8(path, root)))
            # Coordinators gather one fallible response per owner with Rayon.
            # Scan the computation in these jobs without treating that gather as scratch.
            if crate == "distributed" and relative.parts[0] == "jobs":
                code = re.sub(r"\.collect::<Result<_>>\(\)\?", "", code)
            for line in _allocation_sites(code):
                problems.append(f"{path.relative_to(root).as_posix()}:{line} use Workspace for kernel buffers")
            if crate in ("analytics-cpu", "kernels-cpu") or (crate == "statistics-cpu" and path.name != "sbm.rs"):
                for m in re.finditer(r"\bstaging\s*::|\bworkspace\s*::\s*staging\b", code):
                    line = code.count("\n", 0, m.start()) + 1
                    problems.append(f"{path.relative_to(root).as_posix()}:{line} staging requires an owning grant")
    return problems


def _worker_kernel(path: Path) -> bool:
    if path.as_posix() in {"jobs/leiden.rs", "jobs/subgraph.rs"}:
        return True
    if path.parts[0] != "ops" or any(x in path.parts for x in ("batch", "flight", "checkpoint")):
        return False
    return path.name not in {"page.rs", "ipc.rs", "transfer.rs", "routes.rs", "coordinator.rs", "exchange.rs"}


def kernel_memory_problems(root: Path = ROOT) -> list[str]:
    """CPU compute kernels request their own workspace buffers without touching resource budgets."""
    control = re.compile(
        r"\b(?:Headroom|ResourceBudget|Reservation|resource_budget|process_budget|"
        r"reserve_output|allocate_output|reserve_measured|reserve_spare|"
        r"plannable_host_bytes|set_limit|into_resident|measure_host)\b"
    )
    problems = []
    for crate in ("analytics-cpu", "kernels-cpu", "statistics-cpu"):
        src_dir = root / "crates" / crate / "src"
        if not src_dir.is_dir():
            continue
        for path in sorted(src_dir.rglob("*.rs")):
            if path.name == "tests.rs" or "tests" in path.relative_to(src_dir).parts:
                continue
            for n, line in enumerate(_read_utf8(path, root).splitlines(), 1):
                if control.search(line.split("//", 1)[0]):
                    problems.append(f"{path.relative_to(root).as_posix()}:{n} move memory policy to runtime or storage")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="store_true", help="show actual workspace dependencies")
    parser.add_argument(
        "--layout",
        choices=("report", "no-new", "strict"),
        default="strict",
        help="directory layout check mode (default: strict zero-violation enforcement)",
    )
    parser.add_argument(
        "--base",
        help="Git base revision for `--layout no-new` (defaults to HEAD)",
    )
    args = parser.parse_args(argv)
    if args.base and args.layout != "no-new":
        print("error: --base is only valid with --layout no-new", file=sys.stderr)
        return 1
    try:
        layout_errs, layout_report = layout_problems(args.layout, base=args.base, root=ROOT)
        if layout_report:
            print("\n".join(layout_report))
        problems = (
            workspace_problems(args.report)
            + disk_problems()
            + binding_problems()
            + kernel_memory_problems()
            + kernel_allocation_problems()
            + layout_errs
        )
    except (OSError, UnicodeDecodeError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(
        f"Architecture checks passed for workspace dependencies, kernel binding, workspace allocation, "
        f"default CPU features, disk analytics and directory layout ({args.layout})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
