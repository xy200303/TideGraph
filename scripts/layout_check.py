#!/usr/bin/env python3
"""Pure Rust module/directory layout scanner and Git worktree/revision collectors."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import stat
import subprocess
import tomllib
from typing import Callable, Iterable

LAYOUT_ROOTS = ("crates", "tests", "sdks/python/rust", "benchmarks")
SKIP_DIR_NAMES = frozenset({
    ".git", "target", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache",
    ".astro", ".source", ".vscode", ".venv", "venv",
})
SKIP_REL_DIRS = frozenset({
    "build", "dist", "nvme_cache", "sdks/python/build", "sdks/python/dist", "website/dist",
})
LARGE_FILE_EXTS = frozenset(
    ".rs .wgsl .html .py .pyi .go .c .cpp .h .hpp .ps1 .proto .ts .tsx .js .mjs .css".split()
)
LARGE_FILE_THRESHOLD = 1000
VERY_LARGE_FILE_THRESHOLD = 2000


@dataclass(frozen=True, order=True)
class CargoTarget:
    package: str
    kind: tuple[str, ...]
    name: str
    src_path: str
    manifest_dir: str


@dataclass(frozen=True, order=True)
class LayoutIssue:
    rule: str
    path: str
    related: str | None
    area: str
    message: str
    hint: str

    def key(self) -> tuple[str, str]:
        return (self.rule, self.path)

    def format_line(self) -> str:
        where = f"{self.path} <-> {self.related}" if self.related else self.path
        return f"[{self.rule}] {where}: {self.message} ({self.hint})"


@dataclass(frozen=True)
class LargeFileEntry:
    path: str
    lines: int
    is_entry_file: bool


@dataclass(frozen=True)
class LayoutScanResult:
    issues: tuple[LayoutIssue, ...]
    src_pairs: tuple[LayoutIssue, ...]
    all_pairs: tuple[LayoutIssue, ...]
    large_files: tuple[LargeFileEntry, ...]

    def issue_map(self) -> dict[tuple[str, str], LayoutIssue]:
        return {issue.key(): issue for issue in self.issues}


def normalize_rel_path(path: str | PurePosixPath) -> PurePosixPath:
    text = str(path).replace("\\", "/").strip("/")
    if not text:
        return PurePosixPath(".")
    normed = posixpath.normpath(text)
    return PurePosixPath(normed) if normed not in ("", ".") else PurePosixPath(".")


def in_layout_scope(path: PurePosixPath) -> bool:
    posix = path.as_posix()
    return any(posix == prefix or posix.startswith(prefix + "/") for prefix in LAYOUT_ROOTS)


def classify_area(path: PurePosixPath) -> str:
    parts = path.parts
    if len(parts) >= 2 and parts[0] == "crates":
        return f"crates/{parts[1]}"
    if len(parts) >= 2 and parts[0] == "tests":
        return f"tests/{parts[1]}"
    if path.as_posix().startswith("sdks/python/rust"):
        return "sdks/python/rust"
    if parts and parts[0] == "benchmarks":
        return "benchmarks"
    return parts[0] if parts else "."


def is_reparse_or_symlink(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise RuntimeError(f"cannot stat {path}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400))


def has_safe_ancestors(root: Path, rel: PurePosixPath) -> bool:
    current = root
    for part in rel.parts:
        if part in (".", ".."):
            return False
        current = current / part
        if is_reparse_or_symlink(current):
            return False
    return current.is_file()


def strip_rust_non_code(source: str) -> str:
    """Replace Rust comments, strings, and char literals with spaces while preserving newlines."""
    out: list[str] = []
    n = len(source)
    i = 0
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue

        if ch == "/" and nxt == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if source[i] == "\n":
                    out.append("\n")
                    i += 1
                elif source[i] == "/" and i + 1 < n and source[i + 1] == "*":
                    depth += 1
                    i += 2
                elif source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            out.append(" ")
            continue

        if ch in ("r", "b", "c"):
            prefix_end = i + 2 if ch in ("b", "c") and nxt == "r" else (i + 1 if ch == "r" else i)
            if prefix_end > i:
                hashes = 0
                j = prefix_end
                while j < n and source[j] == "#":
                    hashes += 1
                    j += 1
                if j < n and source[j] == '"':
                    j += 1
                    closing = '"' + ("#" * hashes)
                    while j < n and not source.startswith(closing, j):
                        if source[j] == "\n":
                            out.append("\n")
                        j += 1
                    i = min(n, j + len(closing))
                    out.append(" ")
                    continue

        if ch == '"' or (ch in ("b", "c") and nxt == '"'):
            i += 2 if ch in ("b", "c") else 1
            while i < n:
                if source[i] == "\\":
                    if i + 1 < n and source[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if source[i] == '"':
                    i += 1
                    break
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            out.append(" ")
            continue

        if ch == "'" or (ch == "b" and nxt == "'"):
            start = i + (2 if ch == "b" else 1)
            if start < n:
                if source[start] == "\\":
                    end = start + 2
                    while end < n and source[end] not in ("'", "\n"):
                        end += 1
                    if end < n and source[end] == "'":
                        i = end + 1
                        out.append(" ")
                        continue
                elif start + 1 < n and source[start + 1] == "'" and source[start] != "\n":
                    i = start + 2
                    out.append(" ")
                    continue

        out.append(ch)
        i += 1
    return "".join(out)


_ATTR_PATH_RE = re.compile(
    r"^\s*(?:::)?\s*(?:r#)?[A-Za-z_][A-Za-z0-9_]*(?:\s*::\s*(?:r#)?[A-Za-z_][A-Za-z0-9_]*)*"
)


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(text[start:idx])
            start = idx + 1
    parts.append(text[start:])
    return parts


def _meta_has_path_redirect(meta: str) -> bool:
    trimmed = meta.strip()
    if not trimmed:
        return False
    match = _ATTR_PATH_RE.match(trimmed)
    if not match:
        return False
    raw_head = match.group(0).strip()
    if raw_head.startswith("::"):
        raw_head = raw_head[2:].lstrip()
    segments = [seg.strip().removeprefix("r#") for seg in raw_head.split("::") if seg.strip()]
    rest = trimmed[match.end() :].lstrip()
    if segments == ["path"] and rest.startswith("="):
        return True
    if (
        segments
        and segments[-1] == "cfg_attr"
        and (len(segments) == 1 or segments[0] in ("core", "std"))
        and rest.startswith("(")
        and rest.endswith(")")
    ):
        args = _split_top_level_commas(rest[1:-1])
        return any(_meta_has_path_redirect(sub) for sub in args[1:])
    return False


def has_path_attribute(stripped: str) -> bool:
    """Detect direct `#[path = ...]` and conditional or nested `#[cfg_attr(..., path = ...)]`."""
    n = len(stripped)
    i = 0
    while i < n:
        if stripped[i] != "#":
            i += 1
            continue
        j = i + 1
        while j < n and stripped[j].isspace():
            j += 1
        if j < n and stripped[j] == "!":
            j += 1
            while j < n and stripped[j].isspace():
                j += 1
        if j >= n or stripped[j] != "[":
            i += 1
            continue
        depth = 1
        k = j + 1
        while k < n and depth > 0:
            if stripped[k] in "([{":
                depth += 1
            elif stripped[k] in ")]}":
                depth -= 1
            k += 1
        body = stripped[j + 1 : k - 1 if depth == 0 else k]
        if _meta_has_path_redirect(body):
            return True
        i = k
    return False


def _expand_member_globs(
    base_dir: PurePosixPath,
    patterns: Iterable[str],
    manifest_dirs: set[PurePosixPath],
) -> set[PurePosixPath]:
    matched: set[PurePosixPath] = set()
    for pat in patterns:
        norm = normalize_rel_path(base_dir / pat).as_posix()
        compiled = re.compile("^" + re.escape(norm).replace(r"\*", "[^/]+") + "$")
        for candidate in manifest_dirs:
            if compiled.match(candidate.as_posix()):
                matched.add(candidate)
    return matched


def cargo_targets_from_manifests(
    files: Iterable[str | PurePosixPath],
    read_text: Callable[[str], str],
) -> list[CargoTarget]:
    """Resolve Cargo targets directly from Cargo.toml manifests and a virtual file set."""
    file_set = {normalize_rel_path(f) for f in files if str(f).strip()}
    manifests = sorted(p for p in file_set if p.name == "Cargo.toml")
    parsed: dict[PurePosixPath, dict] = {}
    for m in manifests:
        try:
            parsed[m] = tomllib.loads(read_text(m.as_posix()))
        except Exception as exc:
            raise ValueError(f"failed to parse {m.as_posix()}: {exc}") from exc

    manifest_dirs = {m.parent for m in manifests}
    active_package_manifests: set[PurePosixPath] = set()
    claimed_by_workspace: set[PurePosixPath] = set()

    for m, data in parsed.items():
        ws = data.get("workspace")
        if isinstance(ws, dict):
            members = ws.get("members")
            excludes = _expand_member_globs(m.parent, ws.get("exclude", ()), manifest_dirs)
            if members is not None:
                for member_dir in _expand_member_globs(m.parent, members, manifest_dirs) - excludes:
                    member_manifest = member_dir / "Cargo.toml"
                    if member_manifest in parsed:
                        active_package_manifests.add(member_manifest)
                        claimed_by_workspace.add(member_manifest)
            if "package" in data:
                active_package_manifests.add(m)

    for m, data in parsed.items():
        if m not in claimed_by_workspace and "package" in data:
            active_package_manifests.add(m)

    targets: list[CargoTarget] = []
    for m in sorted(active_package_manifests):
        data = parsed[m]
        pkg = data.get("package")
        if not isinstance(pkg, dict) or "name" not in pkg:
            continue
        pkg_name = str(pkg["name"])
        pkg_dir = m.parent
        manifest_dir_str = "" if pkg_dir == PurePosixPath(".") else pkg_dir.as_posix()
        seen_paths: set[tuple[str, PurePosixPath]] = set()

        def add_target(kinds: Iterable[str], name: str, rel_to_pkg: str | PurePosixPath) -> None:
            src = normalize_rel_path(pkg_dir / rel_to_pkg)
            kind_tuple = tuple(kinds)
            marker = (kind_tuple[0], src)
            if src in file_set and marker not in seen_paths:
                seen_paths.add(marker)
                targets.append(
                    CargoTarget(
                        package=pkg_name,
                        kind=kind_tuple,
                        name=name,
                        src_path=src.as_posix(),
                        manifest_dir=manifest_dir_str,
                    )
                )

        build_cfg = pkg.get("build")
        if build_cfg is not False:
            if isinstance(build_cfg, str):
                add_target(("custom-build",), "build-script-build", build_cfg)
            elif (pkg_dir / "build.rs") in file_set:
                add_target(("custom-build",), "build-script-build", "build.rs")

        lib_cfg = data.get("lib")
        if isinstance(lib_cfg, dict):
            lib_path = lib_cfg.get("path", "src/lib.rs")
            lib_name = lib_cfg.get("name", pkg_name.replace("-", "_"))
            lib_kinds = tuple(lib_cfg.get("crate-type", ("lib",)))
            add_target(lib_kinds, lib_name, lib_path)
        elif pkg.get("autolib", True) and (pkg_dir / "src/lib.rs") in file_set:
            add_target(("lib",), pkg_name.replace("-", "_"), "src/lib.rs")

        sections = (
            ("bin", "autobins", "src/bin", True),
            ("test", "autotests", "tests", False),
            ("example", "autoexamples", "examples", False),
            ("bench", "autobenches", "benches", False),
        )
        for kind_name, auto_flag, subdir, check_src_main in sections:
            explicit_entries = data.get(kind_name, ())
            explicit_names: set[str] = set()
            if isinstance(explicit_entries, list):
                for entry in explicit_entries:
                    if not isinstance(entry, dict) or "name" not in entry:
                        continue
                    t_name = str(entry["name"])
                    explicit_names.add(t_name)
                    if "path" in entry:
                        add_target((kind_name,), t_name, str(entry["path"]))
                    else:
                        for candidate in (
                            f"{subdir}/{t_name}.rs",
                            f"{subdir}/{t_name}/main.rs",
                            *(("src/main.rs",) if check_src_main and t_name == pkg_name else ()),
                        ):
                            if normalize_rel_path(pkg_dir / candidate) in file_set:
                                add_target((kind_name,), t_name, candidate)
                                break

            if pkg.get(auto_flag, True):
                if check_src_main and (pkg_dir / "src/main.rs") in file_set:
                    add_target((kind_name,), pkg_name, "src/main.rs")
                container = normalize_rel_path(pkg_dir / subdir)
                for f in sorted(file_set):
                    if f.suffix != ".rs":
                        continue
                    if f.parent == container and f.name not in ("mod.rs", "lib.rs", "main.rs"):
                        if f.stem not in explicit_names:
                            rel_f = f.relative_to(pkg_dir) if pkg_dir != PurePosixPath(".") else f
                            add_target((kind_name,), f.stem, rel_f)
                    elif f.name == "main.rs" and f.parent.parent == container:
                        dir_name = f.parent.name
                        if dir_name not in explicit_names:
                            rel_f = f.relative_to(pkg_dir) if pkg_dir != PurePosixPath(".") else f
                            add_target((kind_name,), dir_name, rel_f)

    return sorted(set(targets))


def collect_worktree_files(root: Path, *, use_git: bool = True) -> set[PurePosixPath]:
    """Collect tracked and unignored local files without traversing symlinks, junctions, or empty dirs."""
    root = root.resolve()
    discovered: set[PurePosixPath] = set()

    def scan_dir(current: Path, rel_prefix: PurePosixPath) -> list[PurePosixPath]:
        local_files: list[PurePosixPath] = []
        try:
            entries = sorted(os.scandir(current), key=lambda e: e.name)
        except OSError as exc:
            raise RuntimeError(f"cannot scan directory {current}: {exc}") from exc
        for entry in entries:
            if entry.name in SKIP_DIR_NAMES or entry.name.endswith(".egg-info"):
                continue
            entry_path = current / entry.name
            if is_reparse_or_symlink(entry_path):
                continue
            rel = normalize_rel_path(entry.name if rel_prefix == PurePosixPath(".") else rel_prefix / entry.name)
            if rel.as_posix() in SKIP_REL_DIRS:
                continue
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
                is_file = entry.is_file(follow_symlinks=False)
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise RuntimeError(f"cannot inspect {entry_path}: {exc}") from exc
            if is_dir:
                local_files.extend(scan_dir(entry_path, rel))
            elif is_file:
                local_files.append(rel)
        return local_files

    if use_git and (root / ".git").exists():
        tracked_raw = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode("utf-8")
        tracked = {normalize_rel_path(item) for item in tracked_raw.split("\0") if item}
        for rel in tracked:
            if any(part in SKIP_DIR_NAMES for part in rel.parts):
                continue
            if has_safe_ancestors(root, rel):
                discovered.add(rel)

        untracked_candidates = [p for p in scan_dir(root, PurePosixPath(".")) if p not in tracked]
        if untracked_candidates:
            payload = "\0".join(p.as_posix() for p in untracked_candidates) + "\0"
            proc = subprocess.run(
                ["git", "check-ignore", "--stdin", "-z"],
                cwd=root,
                input=payload.encode("utf-8"),
                capture_output=True,
                check=False,
            )
            if proc.returncode not in (0, 1):
                raise RuntimeError(proc.stderr.decode("utf-8", errors="replace").strip() or "git check-ignore failed")
            ignored = {normalize_rel_path(item) for item in proc.stdout.decode("utf-8").split("\0") if item}
            for rel in untracked_candidates:
                if rel not in ignored:
                    discovered.add(rel)
    else:
        discovered.update(scan_dir(root, PurePosixPath(".")))

    return discovered


def cargo_targets_from_metadata(root: Path, files: Iterable[str | PurePosixPath] | None = None) -> list[CargoTarget]:
    """Query `cargo metadata --locked --no-deps` across workspace root manifests."""
    root = root.resolve()
    file_set = {normalize_rel_path(f) for f in files} if files is not None else collect_worktree_files(root)
    manifests = sorted(p for p in file_set if p.name == "Cargo.toml")
    parsed: dict[PurePosixPath, dict] = {}
    for m in manifests:
        manifest_path = root / m.as_posix()
        if not manifest_path.is_file():
            continue
        try:
            parsed[m] = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
            raise RuntimeError(f"failed to read {m.as_posix()}: {exc}") from exc
    manifest_dirs = {m.parent for m in parsed}
    claimed: set[PurePosixPath] = set()
    roots_to_query: list[PurePosixPath] = []
    for m, data in parsed.items():
        ws = data.get("workspace")
        if isinstance(ws, dict):
            roots_to_query.append(m)
            excludes = _expand_member_globs(m.parent, ws.get("exclude", ()), manifest_dirs)
            for member_dir in _expand_member_globs(m.parent, ws.get("members", ()), manifest_dirs) - excludes:
                claimed.add(member_dir / "Cargo.toml")
    for m in parsed:
        if m not in claimed and m not in roots_to_query:
            roots_to_query.append(m)

    targets: set[CargoTarget] = set()
    for manifest in sorted(roots_to_query):
        meta = json.loads(
            subprocess.check_output(
                [
                    "cargo", "metadata", "--locked", "--no-deps", "--format-version", "1",
                    "--manifest-path", str(root / manifest.as_posix()),
                ],
                cwd=root,
                encoding="utf-8",
            )
        )
        for pkg in meta.get("packages", ()):
            mp = Path(pkg["manifest_path"]).resolve()
            if not mp.is_relative_to(root):
                continue
            pkg_rel = mp.parent.relative_to(root)
            manifest_dir_str = "" if pkg_rel == Path(".") else pkg_rel.as_posix()
            for t in pkg.get("targets", ()):
                sp = Path(t["src_path"]).resolve()
                if not sp.is_relative_to(root):
                    continue
                src_rel = sp.relative_to(root).as_posix()
                if normalize_rel_path(src_rel) not in file_set:
                    continue
                targets.add(
                    CargoTarget(
                        package=pkg["name"],
                        kind=tuple(t["kind"]),
                        name=t["name"],
                        src_path=src_rel,
                        manifest_dir=manifest_dir_str,
                    )
                )
    return sorted(targets)


def collect_git_revision_snapshot(
    rev: str,
    root: Path,
) -> tuple[set[PurePosixPath], list[CargoTarget], Callable[[str], str]]:
    """Read file paths, Cargo targets, and file contents from an arbitrary Git commit via a single cat-file batch."""
    root = root.resolve()
    verify = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if verify.returncode != 0:
        raise ValueError(f"cannot resolve base commit: {rev}")
    commit = verify.stdout.strip()
    raw_tree = subprocess.check_output(["git", "ls-tree", "-r", "-z", commit], cwd=root).decode("utf-8")
    files: set[PurePosixPath] = set()
    oid_by_path: dict[str, str] = {}
    for entry in raw_tree.split("\0"):
        if not entry:
            continue
        meta, rel_raw = entry.split("\t", 1)
        _mode, obj_type, oid = meta.split(" ")
        if obj_type != "blob":
            continue
        rel = normalize_rel_path(rel_raw)
        if any(part in SKIP_DIR_NAMES for part in rel.parts):
            continue
        files.add(rel)
        oid_by_path[rel.as_posix()] = oid

    needed_paths = sorted(
        p.as_posix()
        for p in files
        if p.name == "Cargo.toml" or p.suffix in LARGE_FILE_EXTS
    )
    unique_oids = sorted({oid_by_path[p] for p in needed_paths})
    blob_by_oid: dict[str, bytes] = {}
    if unique_oids:
        batch_in = ("\n".join(unique_oids) + "\n").encode("ascii")
        raw_blobs = subprocess.check_output(["git", "cat-file", "--batch"], cwd=root, input=batch_in)
        offset = 0
        total = len(raw_blobs)
        while offset < total:
            nl = raw_blobs.index(b"\n", offset)
            header = raw_blobs[offset:nl].decode("ascii").split(" ")
            oid = header[0]
            size = int(header[2])
            start = nl + 1
            end = start + size
            blob_by_oid[oid] = raw_blobs[start:end]
            offset = end + 1

    text_cache: dict[str, str] = {}

    def read_raw_bytes(rel_posix: str) -> bytes:
        oid = oid_by_path[rel_posix]
        if oid not in blob_by_oid:
            blob_by_oid[oid] = subprocess.check_output(["git", "cat-file", "blob", oid], cwd=root)
        return blob_by_oid[oid]

    def read_at_rev(rel_posix: str) -> str:
        if rel_posix not in text_cache:
            try:
                text_cache[rel_posix] = read_raw_bytes(rel_posix).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise RuntimeError(f"cannot decode {rel_posix} at {rev} as UTF-8: {exc}") from exc
        return text_cache[rel_posix]

    read_at_rev._read_bytes = read_raw_bytes  # type: ignore[attr-defined]
    targets = cargo_targets_from_manifests(files, read_at_rev)
    return files, targets, read_at_rev


def scan_layout(
    files: Iterable[str | PurePosixPath],
    targets: Iterable[CargoTarget],
    *,
    read_text: Callable[[str], str] | None = None,
    read_bytes: Callable[[str], bytes] | None = None,
) -> LayoutScanResult:
    """Pure directory layout analyzer over a normalized file list and Cargo target set."""
    file_list = sorted({
        normalize_rel_path(f)
        for f in files
        if str(f).strip() and normalize_rel_path(f) != PurePosixPath(".")
    })
    file_set = set(file_list)
    dirs = {parent for p in file_list for parent in p.parents if parent != PurePosixPath(".")}

    target_list = sorted(set(targets))
    target_roots = {normalize_rel_path(t.src_path) for t in target_list}

    auto_containers: set[PurePosixPath] = set()
    target_containers: set[PurePosixPath] = set()
    manifest_dirs = {
        normalize_rel_path(t.manifest_dir) if t.manifest_dir else PurePosixPath(".")
        for t in target_list
    } | {p.parent for p in file_list if p.name == "Cargo.toml"}

    for pkg_dir in manifest_dirs:
        target_containers.add(pkg_dir)
        for sub in ("tests", "examples", "benches", "src/bin"):
            c = normalize_rel_path(sub if pkg_dir == PurePosixPath(".") else pkg_dir / sub)
            auto_containers.add(c)
            target_containers.add(c)

    for tp in target_roots:
        if tp.name not in ("lib.rs", "main.rs"):
            target_containers.add(tp.parent)

    non_module_containers: set[PurePosixPath] = set(target_containers)
    for pkg_dir in manifest_dirs:
        for anc in pkg_dir.parents:
            if anc != PurePosixPath("."):
                non_module_containers.add(anc)
    for tp in target_roots:
        anchor = tp.parent if tp.name in ("lib.rs", "main.rs") else tp
        for anc in anchor.parents:
            if anc != PurePosixPath("."):
                non_module_containers.add(anc)

    issues: list[LayoutIssue] = []
    scoped_files = [p for p in file_list if in_layout_scope(p)]
    scoped_dirs = sorted(d for d in dirs if in_layout_scope(d))
    scoped_rs = [p for p in scoped_files if p.suffix == ".rs"]

    first_file_in_dir: dict[PurePosixPath, PurePosixPath] = {}
    for p in file_list:
        for parent in p.parents:
            if parent != PurePosixPath(".") and parent not in first_file_in_dir:
                first_file_in_dir[parent] = p

    first_rs_in_dir: dict[PurePosixPath, PurePosixPath] = {}
    for rs in scoped_rs:
        for parent in rs.parents:
            if parent != PurePosixPath(".") and parent not in first_rs_in_dir:
                first_rs_in_dir[parent] = rs

    files_by_lower: dict[str, list[PurePosixPath]] = {}
    for p in scoped_files:
        files_by_lower.setdefault(p.as_posix().lower(), []).append(p)
    for group in files_by_lower.values():
        if len(group) > 1:
            primary = group[0]
            for dup in group[1:]:
                issues.append(LayoutIssue(
                    rule="case_collision",
                    path=dup.as_posix(),
                    related=primary.as_posix(),
                    area=classify_area(dup),
                    message="paths differ only by letter case",
                    hint="unify file casing in snake_case",
                ))

    dirs_by_lower: dict[str, list[PurePosixPath]] = {}
    for d in scoped_dirs:
        dirs_by_lower.setdefault(d.as_posix().lower(), []).append(d)
    for group in dirs_by_lower.values():
        if len(group) > 1:
            first_rep = first_file_in_dir.get(group[0], group[0])
            for dup_dir in group[1:]:
                dup_rep = first_file_in_dir.get(dup_dir, dup_dir)
                issues.append(LayoutIssue(
                    rule="case_collision",
                    path=dup_rep.as_posix(),
                    related=first_rep.as_posix(),
                    area=classify_area(dup_dir),
                    message=f"directories {dup_dir.as_posix()} and {group[0].as_posix()} differ only by case",
                    hint="merge into a single lowercase directory",
                ))

    src_pairs: list[LayoutIssue] = []
    all_pairs: list[LayoutIssue] = []
    for rs in scoped_rs:
        stem_path = rs.with_suffix("")
        if stem_path in dirs:
            rep = first_file_in_dir.get(stem_path, stem_path)
            is_target = rs in target_roots
            hint = (
                f"move {rs.as_posix()} to {stem_path.as_posix()}/main.rs"
                if is_target and rs.parent in auto_containers
                else f"move {rs.as_posix()} to {stem_path.as_posix()}/mod.rs and keep {stem_path.name}/mod.rs thin"
            )
            issue = LayoutIssue(
                rule="module_dir_coexistence",
                path=rs.as_posix(),
                related=rep.as_posix(),
                area=classify_area(rs),
                message=f"file {rs.name} coexists with sibling directory {stem_path.name}/",
                hint=hint,
            )
            issues.append(issue)
            all_pairs.append(issue)
            if len(rs.parts) > 3 and rs.parts[0] == "crates" and rs.parts[2] == "src":
                src_pairs.append(issue)
        else:
            for d in (cand for cand in dirs_by_lower.get(stem_path.as_posix().lower(), ()) if cand != stem_path):
                rep = first_file_in_dir.get(d, d)
                issues.append(LayoutIssue(
                    rule="case_collision",
                    path=rs.as_posix(),
                    related=rep.as_posix(),
                    area=classify_area(rs),
                    message=f"file {rs.name} collides ignoring case with directory {d.name}/",
                    hint=f"consolidate into {d.as_posix()}/mod.rs",
                ))

    direct_rs_by_dir: dict[PurePosixPath, list[PurePosixPath]] = {}
    for rs in scoped_rs:
        direct_rs_by_dir.setdefault(rs.parent, []).append(rs)

    for d, children in sorted(direct_rs_by_dir.items()):
        child_names = {c.name for c in children}
        has_mod = "mod.rs" in child_names
        has_lib = "lib.rs" in child_names
        has_main = "main.rs" in child_names

        if has_mod and (has_lib or has_main):
            other = "lib.rs" if has_lib else "main.rs"
            issues.append(LayoutIssue(
                rule="duplicate_module_roots",
                path=(d / "mod.rs").as_posix(),
                related=(d / other).as_posix(),
                area=classify_area(d),
                message=f"directory {d.as_posix()} contains both mod.rs and {other}",
                hint=f"keep only {other} for Cargo target roots or mod.rs for submodules",
            ))
        if has_lib and has_main and ((d / "lib.rs") not in target_roots or (d / "main.rs") not in target_roots):
            issues.append(LayoutIssue(
                rule="duplicate_module_roots",
                path=(d / "main.rs").as_posix(),
                related=(d / "lib.rs").as_posix(),
                area=classify_area(d),
                message=f"directory {d.as_posix()} has non-target lib.rs and main.rs",
                hint="remove the unused entry root or declare the Cargo target explicitly",
            ))

        sibling_rs = d.with_suffix(".rs")
        if sibling_rs in file_set and (has_mod or has_main or has_lib):
            chosen = "mod.rs" if has_mod else ("main.rs" if has_main else "lib.rs")
            issues.append(LayoutIssue(
                rule="duplicate_module_roots",
                path=(d / chosen).as_posix(),
                related=sibling_rs.as_posix(),
                area=classify_area(d),
                message=f"both {sibling_rs.as_posix()} and {(d / chosen).as_posix()} act as candidate roots",
                hint=f"keep a single root ({(d / chosen).as_posix()})",
            ))

        is_target_root_dir = ((d / "lib.rs") in target_roots) or ((d / "main.rs") in target_roots)
        is_container = d in target_containers
        if not (has_mod or is_target_root_dir or is_container):
            if sibling_rs not in file_set:
                sample = sorted(children)[0]
                want = "mod.rs (or main.rs for standalone target)" if d.parent in auto_containers else "mod.rs"
                issues.append(LayoutIssue(
                    rule="missing_module_root",
                    path=d.as_posix(),
                    related=sample.as_posix(),
                    area=classify_area(d),
                    message=f"Rust directory {d.as_posix()} has child modules without {want}",
                    hint=f"add {(d / 'mod.rs').as_posix()} and wire child modules through standard mod declarations",
                ))
        elif d in manifest_dirs and not is_target_root_dir:
            for child in sorted(children):
                if child.name != "build.rs" and child not in target_roots:
                    issues.append(LayoutIssue(
                        rule="missing_module_root",
                        path=child.as_posix(),
                        related=(d / "Cargo.toml").as_posix() if (d / "Cargo.toml") in file_set else None,
                        area=classify_area(child),
                        message=f"unmounted Rust source {child.as_posix()} sits in package root",
                        hint="move into src/ or declare an explicit target in Cargo.toml",
                    ))

    for d in scoped_dirs:
        if d in direct_rs_by_dir or d not in first_rs_in_dir:
            continue
        is_target_root_dir = ((d / "lib.rs") in target_roots) or ((d / "main.rs") in target_roots)
        if is_target_root_dir or d in non_module_containers or d.with_suffix(".rs") in file_set:
            continue
        sample = first_rs_in_dir[d]
        want = "mod.rs (or main.rs for standalone target)" if d.parent in auto_containers else "mod.rs"
        issues.append(LayoutIssue(
            rule="missing_module_root",
            path=d.as_posix(),
            related=sample.as_posix(),
            area=classify_area(d),
            message=f"Rust directory {d.as_posix()} has descendant modules without {want}",
            hint=f"add {(d / 'mod.rs').as_posix()} and wire child modules through standard mod declarations",
        ))

    def _read_checked_text(rel_posix: str) -> str:
        if read_text is not None:
            try:
                content = read_text(rel_posix)
            except Exception as exc:
                raise RuntimeError(f"cannot read scanned source {rel_posix}: {exc}") from exc
            if content is None:
                raise RuntimeError(f"cannot read scanned source {rel_posix}: content is missing")
            return content
        if read_bytes is not None:
            try:
                raw = read_bytes(rel_posix)
            except Exception as exc:
                raise RuntimeError(f"cannot read scanned source {rel_posix}: {exc}") from exc
            if raw is None:
                raise RuntimeError(f"cannot read scanned source {rel_posix}: content is missing")
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise RuntimeError(f"cannot decode scanned source {rel_posix} as UTF-8: {exc}") from exc
        raise ValueError(f"scan_layout requires read_text or read_bytes to inspect {rel_posix}")

    if scoped_rs:
        include_re = re.compile(r"\binclude\s*!")
        inline_mod_re = re.compile(r"\bmod\s+(?:r#)?([A-Za-z_][A-Za-z0-9_]*)\s*\{")
        for rs in scoped_rs:
            rs_posix = rs.as_posix()
            stripped = strip_rust_non_code(_read_checked_text(rs_posix))
            if has_path_attribute(stripped):
                issues.append(LayoutIssue(
                    rule="path_attribute_bypass",
                    path=rs_posix,
                    related=None,
                    area=classify_area(rs),
                    message="uses #[path = ...] or #[cfg_attr(..., path = ...)] to bypass standard module directory layout",
                    hint="place submodules under mod.rs (or target main.rs) and declare `mod foo;`",
                ))
            if include_re.search(stripped):
                issues.append(LayoutIssue(
                    rule="include_macro_bypass",
                    path=rs_posix,
                    related=None,
                    area=classify_area(rs),
                    message="uses include!(...) to splice Rust source across files",
                    hint="replace include!(...) with a proper Rust submodule",
                ))

            is_dir_owner = rs.name in ("lib.rs", "main.rs", "mod.rs") or rs in target_roots
            child_base = rs.parent if is_dir_owner else rs.with_suffix("")
            shadowed = sorted({
                m.group(1)
                for m in inline_mod_re.finditer(stripped)
                if normalize_rel_path(child_base / m.group(1)) in dirs
            })
            for mod_name in shadowed:
                mod_dir = normalize_rel_path(child_base / mod_name)
                rep = first_file_in_dir.get(mod_dir, mod_dir)
                issues.append(LayoutIssue(
                    rule="inline_dir_module",
                    path=rs_posix,
                    related=rep.as_posix(),
                    area=classify_area(rs),
                    message=f"inline `mod {mod_name} {{ ... }}` shadows directory {mod_dir.as_posix()}/",
                    hint=f"replace inline block with `{mod_dir.as_posix()}/mod.rs` and `mod {mod_name};`",
                ))

    large_files: list[LargeFileEntry] = []
    if read_bytes is not None or read_text is not None:
        for p in file_list:
            if p.suffix not in LARGE_FILE_EXTS:
                continue
            p_posix = p.as_posix()
            if read_bytes is not None:
                try:
                    raw = read_bytes(p_posix)
                except Exception as exc:
                    raise RuntimeError(f"cannot read scanned file {p_posix}: {exc}") from exc
                if raw is None:
                    raise RuntimeError(f"cannot read scanned file {p_posix}: content is missing")
                line_count = len(raw.splitlines())
            else:
                line_count = len(_read_checked_text(p_posix).encode("utf-8").splitlines())
            if line_count >= LARGE_FILE_THRESHOLD:
                large_files.append(LargeFileEntry(
                    path=p_posix,
                    lines=line_count,
                    is_entry_file=p.name in ("lib.rs", "main.rs", "mod.rs"),
                ))

    return LayoutScanResult(
        issues=tuple(sorted(set(issues))),
        src_pairs=tuple(sorted(set(src_pairs))),
        all_pairs=tuple(sorted(set(all_pairs))),
        large_files=tuple(sorted(large_files, key=lambda e: (-e.lines, e.path))),
    )


def scan_worktree_layout(
    root: Path,
    *,
    use_cargo_metadata: bool = True,
    use_git: bool = True,
) -> LayoutScanResult:
    root = root.resolve()
    files = collect_worktree_files(root, use_git=use_git)

    def read_text(rel_posix: str) -> str:
        try:
            return (root / rel_posix).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise RuntimeError(f"cannot read worktree file {rel_posix}: {exc}") from exc

    def read_bytes(rel_posix: str) -> bytes:
        try:
            return (root / rel_posix).read_bytes()
        except OSError as exc:
            raise RuntimeError(f"cannot read worktree file {rel_posix}: {exc}") from exc

    targets = (
        cargo_targets_from_metadata(root, files)
        if use_cargo_metadata
        else cargo_targets_from_manifests(files, read_text)
    )
    return scan_layout(files, targets, read_text=read_text, read_bytes=read_bytes)


def scan_revision_layout(rev: str, root: Path) -> LayoutScanResult:
    files, targets, read_text = collect_git_revision_snapshot(rev, root)
    read_bytes = getattr(read_text, "_read_bytes", None)
    return scan_layout(files, targets, read_text=read_text, read_bytes=read_bytes)


def format_layout_report(result: LayoutScanResult) -> list[str]:
    ge_2000 = sum(entry.lines >= VERY_LARGE_FILE_THRESHOLD for entry in result.large_files)
    by_rule: dict[str, int] = {}
    by_area: dict[str, int] = {}
    for issue in result.issues:
        by_rule[issue.rule] = by_rule.get(issue.rule, 0) + 1
        by_area[issue.area] = by_area.get(issue.area, 0) + 1

    lines = [
        f"layout summary: src_pairs={len(result.src_pairs)} all_pairs={len(result.all_pairs)} "
        f"total_issues={len(result.issues)} >=1000={len(result.large_files)} >=2000={ge_2000}"
    ]
    if by_rule:
        lines.append("issues by rule: " + ", ".join(f"{k}={v}" for k, v in sorted(by_rule.items())))
    if by_area:
        lines.append(
            "issues by area: "
            + ", ".join(f"{k}={v}" for k, v in sorted(by_area.items(), key=lambda kv: (-kv[1], kv[0])))
        )
    for issue in result.issues:
        lines.append(f"issue {issue.format_line()}")
    for entry in result.large_files:
        tag = " [entry-file]" if entry.is_entry_file else ""
        lines.append(f"large {entry.lines:5d} {entry.path}{tag}")
    return lines


def compare_layout_no_new(candidate: LayoutScanResult, base: LayoutScanResult) -> list[str]:
    base_keys = set(base.issue_map())
    return [
        f"new layout violation {issue.format_line()}"
        for issue in candidate.issues
        if issue.key() not in base_keys
    ]


def layout_problems(
    mode: str,
    *,
    base: str | None = None,
    root: Path,
    use_cargo_metadata: bool = True,
    use_git: bool = True,
) -> tuple[list[str], list[str]]:
    """Run directory layout checks in `report`, `no-new`, or `strict` mode."""
    candidate = scan_worktree_layout(root, use_cargo_metadata=use_cargo_metadata, use_git=use_git)
    if mode == "report":
        return [], format_layout_report(candidate)
    if mode == "strict":
        return [f"layout violation {issue.format_line()}" for issue in candidate.issues], []
    if mode == "no-new":
        base_result = scan_revision_layout(base or "HEAD", root)
        return compare_layout_no_new(candidate, base_result), []
    raise ValueError(f"unsupported layout mode: {mode}")
