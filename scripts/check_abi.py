#!/usr/bin/env python3
"""Check the public C header, Go copy, Rust definitions and optional linked exports."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HEADER = Path("include/tidegraph.h")
GO_HEADER = Path("sdks/go/internal/ffi/include/tidegraph.h")
FFI = Path("crates/ffi/src")

# Mask strings and comments before looking for declarations or guards. Keep the
# ABI literal, preserving line numbers for diagnostics.
TRIVIA = re.compile(
    r'//[^\n]*|/\*.*?\*/|(?:b|c)?r(?P<hash>#+|)".*?"(?P=hash)'
    r'|(?:b|c)?"(?:\\.|[^"\\])*"|(?:b)?\'(?:\\.|[^\'\\])\'',
    re.DOTALL,
)
EXPORT = re.compile(
    r'(?P<attr>#\s*\[\s*unsafe\s*\(\s*no_mangle\s*\)\s*\]\s*)?'
    r'\bpub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+(?P<name>\w+)\s*\('
)
GUARD = re.compile(r'\s*(?:let\s+_\s*=\s*)?(?:std::panic::)?(?:ffi_guard|catch_unwind)\s*\(')


def masked(path: Path) -> str:
    def replace(m: re.Match[str]) -> str:
        value = m.group()
        return value if value == '"C"' else re.sub(r"[^\n]", " ", value)

    return TRIVIA.sub(replace, path.read_text(encoding="utf-8"))


# Public entry points use only named scalars, handles and raw pointers.
# Fail closed if a more complex declarator appears. This check does not
# establish field layout, enum values, ownership or a platform calling ABI.
C_DECL = re.compile(r"(?m)^([\w *]+?)\s+(tg_[a-z0-9_]+)\s*\(([^()]*)\)\s*;")
RUST_TYPES = {
    "usize": "size_t", "c_char": "char", "u8": "uint8_t", "u16": "uint16_t",
    "u32": "uint32_t", "u64": "uint64_t", "i64": "int64_t", "f32": "float",
    "FFI_ArrowArrayStream": "struct ArrowArrayStream",
    "f64": "double", "FFI_ArrowArray": "struct ArrowArray", "FFI_ArrowSchema": "struct ArrowSchema",
}


def c_type(rust: str) -> str:
    parts = rust.split()
    if not parts:
        return "void"
    base = parts.pop()
    value = RUST_TYPES.get(base, base)
    for pointer in reversed(parts):
        if pointer == "*const":
            value = value + " const" if value.endswith("*") else "const " + value
        elif pointer != "*mut":
            return "unsupported " + rust
        value += "*"
    return value


def c_signatures(header: str) -> dict[str, tuple[str, ...]]:
    signatures = {}
    for result, name, params in C_DECL.findall(header):
        types = [result.strip()]
        if params.strip() != "void":
            for param in params.split(","):
                value = re.sub(r"\b\w+$", "", param.strip())
                value = re.sub(r"\s+", " ", value.strip()).replace(" *", "*")
                types.append(value)
        signatures[name] = tuple(types)
    return signatures


def rust_exports(root: Path, errors: list[str], signatures: dict[str, tuple[str, ...]]) -> set[str]:
    exports: dict[str, str] = {}
    for path in sorted((root / FFI).rglob("*.rs")):
        source = masked(path)
        for match in EXPORT.finditer(source):
            name = match["name"]
            line = source.count("\n", 0, match.start("name")) + 1
            location = f"{path.relative_to(root)}:{line}"
            if name in exports:
                errors.append(f"{location}: duplicate {name}(), first exported at {exports[name]}")
            exports[name] = location
            if not match["attr"]:
                errors.append(f"{location}: {name}() lacks #[unsafe(no_mangle)]")
            if name in signatures:
                params, _, tail = source[match.end():].partition(")")
                result = tail.partition("{")[0].strip().removeprefix("->")
                types = (c_type(result), *(c_type(p.partition(":")[2])
                                            for p in params.split(",") if p.strip()))
                if types != signatures[name]:
                    errors.append(f"{location}: signature mismatch {name}() "
                                  f"header={signatures[name]} Rust={types}")
            # Stop at the start of this function's body. Never search beyond
            # the first statement or accept a guard in a following function.
            body = re.match(r"[^;{}]*\{", source[match.end():])
            if not body or not GUARD.match(source, match.end() + body.end()):
                errors.append(f"{location}: {name}() lacks an entry panic boundary")
    return set(exports)


def linked_exports(library: Path) -> set[str]:
    if library.suffix.lower() == ".dll":
        output = subprocess.check_output(["objdump", "-p", str(library)], text=True, errors="replace")
        # PE export name table, excluding imported dependency symbols.
        output = output.partition("[Ordinal/Name Pointer] Table")[2].split("\n\n", 1)[0]
    else:
        flags = ["-gU"] if library.suffix == ".dylib" else ["-D", "--defined-only"]
        output = subprocess.check_output(["nm", *flags, str(library)], text=True, errors="replace")
    return set(re.findall(r"(?m)\s_?(tg_[a-zA-Z0-9_]+)\s*$", output))


def check(root: Path, library: Path | None = None) -> list[str]:
    errors: list[str] = []
    header = root / HEADER
    declared = Counter(re.findall(r"\b(tg_[a-z0-9_]+)\s*\(", masked(header)))
    for name, count in declared.items():
        if count > 1:
            errors.append(f"{HEADER}: duplicate declaration {name}()")
    if not declared:
        errors.append(f"{HEADER}: no declarations")
    signatures = c_signatures(masked(header))
    for name in sorted(declared.keys() - signatures.keys()):
        errors.append(f"{HEADER}: unsupported declaration {name}()")
    sources = [(str(FFI), rust_exports(root, errors, signatures))]
    if library is not None:
        sources.append((str(library), linked_exports(library)))
    for origin, exports in sources:
        for name in sorted(declared.keys() - exports):
            errors.append(f"{origin}: missing export {name}()")
        for name in sorted(exports - declared.keys()):
            errors.append(f"{origin}: {name}() absent from {HEADER}")
    go_header = root / GO_HEADER
    if not go_header.is_file() or go_header.read_bytes() != header.read_bytes():
        errors.append(f"{GO_HEADER}: missing or differs from {HEADER}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, help="compare the built DLL, dylib or shared object")
    args = parser.parse_args()
    errors = check(ROOT, args.library)
    for problem in errors:
        print(f"error: {problem}", file=sys.stderr)
    if errors:
        return 1
    print("C ABI checks passed" + (f" for {args.library}" if args.library else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
