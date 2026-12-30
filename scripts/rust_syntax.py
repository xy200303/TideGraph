"""Lex Rust comments, literals and path attributes for the layout scanner."""

from __future__ import annotations

import re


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
