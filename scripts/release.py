#!/usr/bin/env python3
"""Unified version synchronization, bumping, release-note extraction and tagging for TideGraph.

Single source of truth: `versions.toml` at the repository root.

Common workflows:
  1. Edit `versions.toml` by hand, then sync all files & lockfiles:
       python scripts/release.py sync

  2. Bump core and all SDKs together in one command:
       python scripts/release.py bump 0.4.6

  3. Bump one SDK independently (e.g. a Python-only or Go-only patch release):
       python scripts/release.py bump --python 0.4.6
       python scripts/release.py bump --go 0.4.6

  4. Check acceptance, layout and Rust version requirements before tagging:
       python scripts/release.py verify           # read-only, no Git operations
       python scripts/release.py tag              # dry-run preview
       python scripts/release.py tag --apply      # create annotated tags locally
       python scripts/release.py tag --apply --push

  5. Extract release notes for a tag from CHANGELOG.md (used by GitHub Actions releases):
       python scripts/release.py notes --tag v0.4.5
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from check_acceptance import read_report
from layout_check import layout_problems
from check_versions import (
    GO_HEADER,
    HEADER,
    ROOT,
    SEMVER_RE,
    VERSIONS_FILE,
    VersionConfig,
    check_all,
    parse_versions_toml,
    verify_tag,
)


def read_utf8(path: Path) -> str:
    return path.read_bytes().decode("utf-8").replace("\r\n", "\n")


def write_if_changed(path: Path, new_text: str) -> bool:
    old_bytes = path.read_bytes() if path.exists() else None
    if old_bytes is not None:
        # Preserve CRLF if the working-tree file currently uses CRLF.
        old_text = old_bytes.decode("utf-8")
        if "\r\n" in old_text and "\r\n" not in new_text:
            new_text = new_text.replace("\n", "\r\n")
    new_bytes = new_text.encode("utf-8")
    if old_bytes == new_bytes:
        return False
    path.write_bytes(new_bytes)
    return True


def replace_required(rel_path: str, pattern: str, repl: str, text: str, count: int = 0) -> str:
    new_text, n = re.subn(pattern, repl, text, count=count, flags=re.MULTILINE)
    if n == 0:
        raise RuntimeError(f"{rel_path}: expected pattern {pattern!r} not found")
    return new_text


def write_versions_toml(cfg: VersionConfig) -> bool:
    content = (
        "# Single source of truth for TideGraph core and multi-language SDK versions.\n"
        "# Edit versions here (or run `python scripts/release.py bump ...`), then run:\n"
        "#   python scripts/release.py sync\n"
        "#\n"
        "# - `core`: Rust workspace crates (`tg-*`, `tidegraph`, `tg-server`, `tg-ffi`) and C99 ABI (`include/tidegraph.h`).\n"
        "# - `[sdks]`: Language SDK versions. Usually bumped in lockstep with `core`, but any SDK may carry\n"
        "#   an independent patch/minor version when shipping SDK-only fixes.\n"
        "\n"
        f'core = "{cfg.core}"\n'
        "\n"
        "[sdks]\n"
        f'python = "{cfg.python}"\n'
        f'go = "{cfg.go}"\n'
        f'cpp = "{cfg.cpp}"\n'
    )
    return write_if_changed(VERSIONS_FILE, content)


def sync_all(cfg: VersionConfig, refresh_locks: bool = True) -> list[str]:
    changed: list[str] = []
    rust_version_changed = False
    py_rust_version_changed = False

    # 1. Root Cargo.toml (`core`)
    cargo_path = ROOT / "Cargo.toml"
    cargo_text = read_utf8(cargo_path)
    start = cargo_text.find("[workspace.package]")
    if start < 0:
        raise RuntimeError("Cargo.toml: [workspace.package] section not found")
    end = cargo_text.find("\n[", start)
    end_idx = end if end >= 0 else len(cargo_text)
    ws_block = replace_required(
        "Cargo.toml",
        r'^version = "[^"]+"',
        f'version = "{cfg.core}"',
        cargo_text[start:end_idx],
        count=1,
    )
    cargo_text = cargo_text[:start] + ws_block + cargo_text[end_idx:]
    cargo_text = replace_required(
        "Cargo.toml",
        r'^(tg-[a-z0-9-]+\s*=\s*\{\s*version\s*=\s*)"[^"]+"(\s*,\s*path\s*=\s*"crates/)',
        rf'\g<1>"{cfg.core}"\2',
        cargo_text,
    )
    if write_if_changed(cargo_path, cargo_text):
        changed.append("Cargo.toml")
        rust_version_changed = True

    # 2. C99 ABI header & Go SDK copy (`core`)
    major, minor, patch = cfg.core.split(".")
    header_path = ROOT / HEADER
    header_text = read_utf8(header_path)
    header_text = replace_required(HEADER, r"^#define TG_VERSION_MAJOR .+$", f"#define TG_VERSION_MAJOR {major}", header_text, count=1)
    header_text = replace_required(HEADER, r"^#define TG_VERSION_MINOR .+$", f"#define TG_VERSION_MINOR {minor}", header_text, count=1)
    header_text = replace_required(HEADER, r"^#define TG_VERSION_PATCH .+$", f"#define TG_VERSION_PATCH {patch}", header_text, count=1)
    header_text = replace_required(
        HEADER,
        r"^#define TG_VERSION_STRING .+$",
        f'#define TG_VERSION_STRING "{cfg.core}"',
        header_text,
        count=1,
    )
    if write_if_changed(header_path, header_text):
        changed.append(HEADER)

    go_header_path = ROOT / GO_HEADER
    header_bytes = header_path.read_bytes()
    if not go_header_path.exists() or go_header_path.read_bytes() != header_bytes:
        go_header_path.write_bytes(header_bytes)
        changed.append(GO_HEADER)

    # 3. Python SDK Cargo.toml (`sdks.python`)
    py_cargo_path = ROOT / "sdks/python/Cargo.toml"
    py_cargo_text = read_utf8(py_cargo_path)
    py_cargo_text = replace_required(
        "sdks/python/Cargo.toml",
        r'^version = "[^"]+"',
        f'version = "{cfg.python}"',
        py_cargo_text,
        count=1,
    )
    if write_if_changed(py_cargo_path, py_cargo_text):
        changed.append("sdks/python/Cargo.toml")
        py_rust_version_changed = True

    # 4. Go SDK tidegraph/doc.go & Go docs (`sdks.go`)
    go_doc_path = ROOT / "sdks/go/tidegraph/doc.go"
    go_doc_text = read_utf8(go_doc_path)
    go_doc_text = replace_required(
        "sdks/go/tidegraph/doc.go",
        r'^const SDKVersion = "[^"]+"',
        f'const SDKVersion = "{cfg.go}"',
        go_doc_text,
        count=1,
    )
    if write_if_changed(go_doc_path, go_doc_text):
        changed.append("sdks/go/tidegraph/doc.go")

    for go_doc, repl in (
        (
            "website/src/content/docs/sdk/go.mdx",
            f"`sdks/go/v{cfg.go}` 对应 Go SDK `{cfg.go}`",
        ),
        (
            "website/src/content/docs/sdk/go.en.mdx",
            f"`sdks/go/v{cfg.go}` is release `{cfg.go}` of the Go SDK",
        ),
    ):
        p = ROOT / go_doc
        t = read_utf8(p)
        if go_doc.endswith(".en.mdx"):
            t = replace_required(
                go_doc,
                r"`sdks/go/v[0-9]+\.[0-9]+\.[0-9]+` is release `[0-9]+\.[0-9]+\.[0-9]+` of the Go SDK",
                repl,
                t,
                count=1,
            )
        else:
            t = replace_required(
                go_doc,
                r"`sdks/go/v[0-9]+\.[0-9]+\.[0-9]+` 对应 Go SDK `[0-9]+\.[0-9]+\.[0-9]+`",
                repl,
                t,
                count=1,
            )
        if write_if_changed(p, t):
            changed.append(go_doc)

    # 5. C++ SDK CMakeLists.txt & C++ docs (`sdks.cpp`)
    cmake_path = ROOT / "sdks/cpp/CMakeLists.txt"
    cmake_text = read_utf8(cmake_path)
    cmake_text = replace_required(
        "sdks/cpp/CMakeLists.txt",
        r'^set\(_tg_cpp_sdk_version "[^"]+"\)',
        f'set(_tg_cpp_sdk_version "{cfg.cpp}")',
        cmake_text,
        count=1,
    )
    if write_if_changed(cmake_path, cmake_text):
        changed.append("sdks/cpp/CMakeLists.txt")

    for cpp_doc in ("website/src/content/docs/sdk/cpp.mdx", "website/src/content/docs/sdk/cpp.en.mdx"):
        p = ROOT / cpp_doc
        t = read_utf8(p)
        t = replace_required(
            cpp_doc,
            r"^(\s*GIT_TAG\s+)[^\s\r\n]+",
            rf"\g<1>{cfg.cpp_git_tag}",
            t,
            count=1,
        )
        t = replace_required(
            cpp_doc,
            r"find_package\(tidegraph [0-9]+\.[0-9]+ REQUIRED\)",
            f"find_package(tidegraph {cfg.cpp_major_minor} REQUIRED)",
            t,
            count=1,
        )
        if write_if_changed(p, t):
            changed.append(cpp_doc)

    # 6. README badges (`core`, `sdks.go`) & Website site.ts (`core` + `sdks.*`)
    for readme_rel in ("README.md", "README.zh-CN.md"):
        p = ROOT / readme_rel
        t = read_utf8(p)
        t = replace_required(readme_rel, r"release-v[0-9]+\.[0-9]+\.[0-9]+-", f"release-v{cfg.core}-", t, count=1)
        t = replace_required(readme_rel, r'alt="Release v[0-9]+\.[0-9]+\.[0-9]+"', f'alt="Release v{cfg.core}"', t, count=1)
        t = replace_required(
            readme_rel,
            r"TideGraph/sdks/go@v[0-9]+\.[0-9]+\.[0-9]+",
            f"TideGraph/sdks/go@v{cfg.go}",
            t,
            count=1,
        )
        if write_if_changed(p, t):
            changed.append(readme_rel)

    site_path = ROOT / "website/src/site.ts"
    site_text = read_utf8(site_path)
    site_text = replace_required("website/src/site.ts", r"^export const version = '[^']+'", f"export const version = '{cfg.core}'", site_text, count=1)
    site_text = replace_required("website/src/site.ts", r"^(\s*python:\s*)'[^']+'", rf"\g<1>'{cfg.python}'", site_text, count=1)
    site_text = replace_required("website/src/site.ts", r"^(\s*go:\s*)'[^']+'", rf"\g<1>'{cfg.go}'", site_text, count=1)
    site_text = replace_required("website/src/site.ts", r"^(\s*cpp:\s*)'[^']+'", rf"\g<1>'{cfg.cpp}'", site_text, count=1)
    if write_if_changed(site_path, site_text):
        changed.append("website/src/site.ts")

    # 7. Refresh Cargo.lock files offline via `cargo metadata` when Rust versions change
    if refresh_locks and (rust_version_changed or py_rust_version_changed):
        if rust_version_changed:
            subprocess.run(
                ["cargo", "metadata", "--format-version", "1"],
                cwd=ROOT,
                stdout=subprocess.DEVNULL,
                check=True,
            )
            changed.append("Cargo.lock")
            # Source-only distributions can omit the independent benchmark workspace.
            bench = ROOT / "benchmarks" / "Cargo.toml"
            if bench.is_file():
                subprocess.run(
                    ["cargo", "metadata", "--manifest-path", str(bench), "--format-version", "1"],
                    cwd=ROOT,
                    stdout=subprocess.DEVNULL,
                    check=True,
                )
                changed.append("benchmarks/Cargo.lock")
        subprocess.run(
            ["cargo", "metadata", "--manifest-path", "sdks/python/Cargo.toml", "--format-version", "1"],
            cwd=ROOT,
            stdout=subprocess.DEVNULL,
            check=True,
        )
        changed.append("sdks/python/Cargo.lock")

    return changed


def expected_tags(cfg: VersionConfig) -> list[tuple[str, str]]:
    """Return (tag_name, annotation_message) pairs implied by `versions.toml`."""
    tags: list[tuple[str, str]] = [
        (f"v{cfg.core}", f"TideGraph v{cfg.core}"),
        (f"sdks/go/v{cfg.go}", f"TideGraph Go SDK v{cfg.go}"),
    ]
    if cfg.python != cfg.core:
        tags.append((f"sdks/python/v{cfg.python}", f"TideGraph Python SDK v{cfg.python}"))
    if cfg.cpp != cfg.core:
        tags.append((f"sdks/cpp/v{cfg.cpp}", f"TideGraph C++20 SDK v{cfg.cpp}"))
    return tags


def existing_git_tags() -> set[str]:
    proc = subprocess.run(
        ["git", "tag", "-l"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return {line.strip() for line in proc.stdout.splitlines() if line.strip()}


def extract_changelog_notes(cfg: VersionConfig, raw_tag: str) -> str:
    tag = raw_tag[len("refs/tags/") :] if raw_tag.startswith("refs/tags/") else raw_tag
    m_core = re.match(r"^v([0-9]+\.[0-9]+\.[0-9]+)$", tag)
    m_sdk = re.match(r"^sdks/(python|go|cpp)/v([0-9]+\.[0-9]+\.[0-9]+)$", tag)

    candidates: list[str]
    if m_core:
        candidates = [m_core.group(1)]
    elif m_sdk:
        sdk_name, ver = m_sdk.group(1), m_sdk.group(2)
        candidates = [f"{sdk_name}-{ver}", ver]
    else:
        candidates = [cfg.core]

    changelog_text = read_utf8(ROOT / "CHANGELOG.md")
    body = ""
    for heading in candidates:
        pattern = re.compile(
            rf"^## \[{re.escape(heading)}\][^\n]*\n(.*?)(?=^## \[|\Z)",
            re.MULTILINE | re.DOTALL,
        )
        m = pattern.search(changelog_text)
        if m:
            body = m.group(1).strip()
            break

    version_matrix = (
        "### Component Versions\n\n"
        f"- **Rust Core & C99 ABI (`tidegraph` / `tidegraphd`)**: `{cfg.core}`\n"
        f"- **Python SDK (`pip install tidegraph`)**: `{cfg.python}`\n"
        f"- **Go SDK (`sdks/go/v{cfg.go}`)**: `{cfg.go}`\n"
        f"- **C++20 SDK (`find_package(tidegraph)`)**: `{cfg.cpp}`"
    )
    if body:
        return f"{body}\n\n---\n\n{version_matrix}\n"
    return f"{version_matrix}\n"


def run_abi_check() -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts/check_abi.py")], cwd=ROOT, check=True)


def cmd_status(_args: argparse.Namespace) -> int:
    cfg = parse_versions_toml()
    print("versions.toml:")
    print(f"  core        : {cfg.core}")
    print(f"  sdks.python : {cfg.python}")
    print(f"  sdks.go     : {cfg.go}")
    print(f"  sdks.cpp    : {cfg.cpp}")

    tags = existing_git_tags()
    print("\nrelease tags:")
    for tag_name, _msg in expected_tags(cfg):
        state = "exists" if tag_name in tags else "PENDING (not tagged yet)"
        print(f"  {tag_name:<24} [{state}]")

    problems = check_all(cfg)
    if problems:
        print("\nstatus: OUT OF SYNC (run `python scripts/release.py sync`)", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    print("\nstatus: all files in sync with versions.toml")
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    cfg = parse_versions_toml()
    changed = sync_all(cfg, refresh_locks=not args.no_lock)
    problems = check_all(cfg)
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 1
    if changed:
        print(f"synced {len(changed)} file(s) from versions.toml (core={cfg.core}, python={cfg.python}, go={cfg.go}, cpp={cfg.cpp}):")
        for f in changed:
            print(f"  - {f}")
    else:
        print(f"already in sync (core={cfg.core}, python={cfg.python}, go={cfg.go}, cpp={cfg.cpp})")
    return 0


def cmd_bump(args: argparse.Namespace) -> int:
    cur = parse_versions_toml()
    all_ver = args.version
    if not any((all_ver, args.core, args.python, args.go, args.cpp)):
        print(
            "error: pass a unified version (e.g. `bump 0.4.6`) or one/more component flags (`--core`, `--python`, `--go`, `--cpp`)",
            file=sys.stderr,
        )
        return 1

    new_core = args.core or all_ver or cur.core
    new_python = args.python or all_ver or cur.python
    new_go = args.go or all_ver or cur.go
    new_cpp = args.cpp or all_ver or cur.cpp

    for label, val in (("core", new_core), ("python", new_python), ("go", new_go), ("cpp", new_cpp)):
        if not SEMVER_RE.match(val):
            print(f"error: invalid semantic version for {label}: {val!r} (expected X.Y.Z)", file=sys.stderr)
            return 1

    new_cfg = VersionConfig(core=new_core, python=new_python, go=new_go, cpp=new_cpp)
    changed: list[str] = []
    if write_versions_toml(new_cfg):
        changed.append("versions.toml")
    changed.extend(sync_all(new_cfg, refresh_locks=not args.no_lock))

    problems = check_all(new_cfg)
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 1

    print(
        f"bumped versions -> core={new_cfg.core}, python={new_cfg.python}, go={new_cfg.go}, cpp={new_cfg.cpp} "
        f"({len(changed)} file(s) updated)"
    )
    for f in changed:
        print(f"  - {f}")
    return 0


def cmd_notes(args: argparse.Namespace) -> int:
    cfg = parse_versions_toml()
    tag = args.tag or f"v{cfg.core}"
    notes = extract_changelog_notes(cfg, tag)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(notes.encode("utf-8"))
        print(f"wrote release notes for {tag} to {out_path}")
    else:
        sys.stdout.write(notes)
    return 0


# Keep the default set aligned with the Linux and Windows release jobs.
RELEASE_TARGETS = (
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "x86_64-pc-windows-msvc",
)
MACOS_TARGETS = ("x86_64-apple-darwin", "aarch64-apple-darwin")


def check_layout() -> list[str]:
    """Run full repository directory/module layout check without spawning Cargo or Git."""
    errors, _ = layout_problems("strict", root=ROOT, use_cargo_metadata=False, use_git=False)
    return errors


def verify_release(*, macos: bool, offline: bool) -> int:
    """Check every target even if the checklist, layout, or another target fails."""
    failed = []
    try:
        cfg = parse_versions_toml()
        unified = cfg.core if cfg.core == cfg.python == cfg.go == cfg.cpp else None
        print(read_report(require_complete=True, release_version=unified))
    except ValueError as exc:
        failed.append(str(exc))
    failed.extend(check_layout())
    targets = RELEASE_TARGETS + (MACOS_TARGETS if macos else ())
    for target in targets:
        cmd = [sys.executable, str(ROOT / "scripts/audit_rust_deps.py"), "--msrv-only", "--target", target]
        if offline:
            cmd.append("--offline")
        if subprocess.run(cmd, cwd=ROOT).returncode:
            failed.append(f"Cargo metadata or Rust version check failed for {target}")
    for problem in failed:
        print(f"error: {problem}", file=sys.stderr)
    return int(bool(failed))


def cmd_tag(args: argparse.Namespace) -> int:
    cfg = parse_versions_toml()
    problems = check_all(cfg)
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        print("hint: run `python scripts/release.py sync` and commit before tagging", file=sys.stderr)
        return 1

    run_abi_check()

    existing = existing_git_tags()
    pending = [(tag, msg) for tag, msg in expected_tags(cfg) if tag not in existing]
    if not pending:
        print("no new tags to create: all tags for current versions.toml already exist:")
        for tag, _ in expected_tags(cfg):
            print(f"  - {tag}")
        return 0

    for tag, _ in pending:
        tag_problems = verify_tag(cfg, tag)
        if tag_problems:
            for p in tag_problems:
                print(f"error: {p}", file=sys.stderr)
            return 1

    if verify_release(macos=args.macos, offline=args.offline):
        return 1

    if not args.apply:
        print("dry-run: preflight passed; the following new annotated tag(s) would be created:")
        for tag, msg in pending:
            print(f"  - {tag}  ({msg!r})")
        print("re-run with `--apply` (and optional `--push`) after committing all changes.")
        return 0

    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if dirty:
        print("error: working tree has uncommitted tracked changes; commit them before `--apply`:", file=sys.stderr)
        print(dirty, file=sys.stderr)
        return 1

    for tag, msg in pending:
        subprocess.run(["git", "tag", "-a", tag, "-m", msg], cwd=ROOT, check=True)
        print(f"created annotated tag: {tag}")

    if args.push:
        tag_names = [t for t, _ in pending]
        subprocess.run(["git", "push", args.remote, *tag_names], cwd=ROOT, check=True)
        print(f"pushed tag(s) to {args.remote}: {', '.join(tag_names)}")

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TideGraph version sync and release helper.")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("status", help="Show versions.toml, tag status and sync check.")

    p_sync = sub.add_parser("sync", help="Propagate versions.toml to all manifests, headers, docs and Cargo.lock files.")
    p_sync.add_argument("--no-lock", action="store_true", help="Skip refreshing Cargo.lock files.")

    p_bump = sub.add_parser("bump", help="Update versions.toml (all together or individual SDKs) and sync.")
    p_bump.add_argument("version", nargs="?", help="Set core and all SDKs to X.Y.Z.")
    p_bump.add_argument("--core", metavar="X.Y.Z", help="Set Rust core & C99 ABI version.")
    p_bump.add_argument("--python", metavar="X.Y.Z", help="Set Python SDK version.")
    p_bump.add_argument("--go", metavar="X.Y.Z", help="Set Go SDK version.")
    p_bump.add_argument("--cpp", metavar="X.Y.Z", help="Set C++20 SDK version.")
    p_bump.add_argument("--no-lock", action="store_true", help="Skip refreshing Cargo.lock files.")

    p_notes = sub.add_parser("notes", help="Extract Markdown release notes for a tag from CHANGELOG.md.")
    p_notes.add_argument("--tag", help="Git tag (e.g. v0.4.5 or sdks/python/v0.4.6); defaults to v<core>.")
    p_notes.add_argument("--out", help="Write notes to file instead of stdout.")

    p_tag = sub.add_parser("tag", help="Verify preflight checks and create/push missing Git release tags.")
    p_verify = sub.add_parser("verify", help="Check acceptance, layout and Rust versions without tagging.")
    for command in (p_verify, p_tag):
        command.add_argument("--macos", action="store_true", help="Include both optional macOS wheel targets.")
        command.add_argument("--offline", action="store_true", help="Use only cached Cargo metadata and packages.")
    p_tag.add_argument("--apply", action="store_true", help="Actually create the annotated Git tag(s).")
    p_tag.add_argument("--push", action="store_true", help="Push newly created tag(s) to remote (requires --apply).")
    p_tag.add_argument("--remote", default="origin", help="Git remote to push tags to (default: origin).")

    args = parser.parse_args(argv)
    cmd = args.cmd or "status"
    try:
        if cmd == "status":
            return cmd_status(args)
        if cmd == "sync":
            return cmd_sync(args)
        if cmd == "bump":
            return cmd_bump(args)
        if cmd == "notes":
            return cmd_notes(args)
        if cmd == "verify":
            return verify_release(macos=args.macos, offline=args.offline)
        if cmd == "tag":
            return cmd_tag(args)
    except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
