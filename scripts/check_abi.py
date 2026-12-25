#!/usr/bin/env python3
"""Fail when `include/tidegraph.h` and the `tg-ffi` exports disagree.

`include/tidegraph.h` is maintained in lockstep with `crates/ffi/src/lib.rs`, and the Go SDK ships
a byte-identical copy of it for cgo. A new export that skips one of those three files compiles fine
and then fails at link or run time, so this compares the symbol sets and the copy before that
happens.

The check is textual on purpose: it does not need a C compiler or the target triple, so it runs in
the first CI job on any platform.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER = Path("include/tidegraph.h")
GO_HEADER = Path("sdks/go/internal/ffi/include/tidegraph.h")
FFI = Path("crates/ffi/src/lib.rs")


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


def symbols(path: Path, pattern: str) -> set[str]:
    if not path.exists():
        raise SystemExit(f"error: {path.relative_to(ROOT)} is missing")
    return set(re.findall(pattern, strip_comments(path.read_text(encoding="utf-8"))))


def main() -> int:
    header = ROOT / HEADER
    declared = symbols(header, r"\b(tg_[a-z0-9_]+)\s*\(")
    exported = symbols(ROOT / FFI, r'extern "C" fn (tg_[a-z0-9_]+)')

    problems = [f"{HEADER}: declares {name}(), {FFI} has no such export" for name in sorted(declared - exported)]
    problems += [f"{FFI}: exports {name}(), {HEADER} does not declare it" for name in sorted(exported - declared)]

    go_header = ROOT / GO_HEADER
    if not go_header.exists():
        problems.append(f"{GO_HEADER}: file is missing")
    elif go_header.read_bytes() != header.read_bytes():
        problems.append(f"{GO_HEADER}: differs from {HEADER}, copy it again")

    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1

    print(f"C ABI {len(declared)} symbols: header, tg-ffi and the Go header copy agree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
