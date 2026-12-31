"""Run the published examples, including the four language tabs on the homepage."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

SITE = Path(__file__).resolve().parents[1]
ROOT = SITE.parent
DOCS = SITE / "src/content/docs"
TARGET = Path(os.getenv("CARGO_TARGET_DIR", ROOT / "target")).resolve() / "debug"


def examples():
    # English and Chinese share source. Only identical snippets can share a run.
    blocks = {}
    expected = {}
    for path in sorted(DOCS.glob("*/*.mdx")):
        code = re.findall(
            r"^```(\S+)([^\n]*)\n(.*?)^```[ \t]*$",
            path.read_text(encoding="utf8"),
            re.M | re.S,
        )
        previous = None
        for i, (lang, options, src) in enumerate(code, 1):
            if lang == "text":
                if options.strip() == 'title="stdout"':
                    assert previous is not None, f"Unpaired stdout in {path}"
                    expected[previous] = src.rstrip()
                previous = None
                continue
            previous = f"{path.stem}/{i}"
            blocks.setdefault((lang, src.strip()), []).append(previous)
    tabs = (SITE / "src/components/Examples.tsx").read_text(encoding="utf8")
    home = re.findall(r"lang: '(\w+)',\s*code: `([^`]*)`", tabs)
    assert len(home) == 4
    for lang, src in home:
        blocks.setdefault((lang, src.replace("\\\\", "\\").strip()), []).append(
            "home/" + lang
        )
    return blocks, expected


def run(lang, src, tmp):
    shutil.copy(SITE / "public/assets/edges.csv", tmp / "edges.csv")
    env = os.environ.copy()
    env["PATH"] = str(TARGET) + os.pathsep + env["PATH"]

    def call(args, cwd=tmp):
        return subprocess.run(
            args,
            cwd=cwd,
            env=env,
            check=True,
            timeout=180,
            capture_output=True,
            text=True,
            encoding="utf8",
            errors="replace",
        ).stdout

    file = tmp / (
        "example." + dict(python="py", rust="rs", cpp="cpp", go="go", c="c")[lang]
    )
    file.write_text(src + "\n", encoding="utf8")
    if lang == "python":
        return call([sys.executable, "-X", "utf8", file])
    exe = tmp / ("demo.exe" if os.name == "nt" else "demo")
    if lang == "rust":
        call(
            [
                "rustc",
                "--edition=2024",
                file,
                "--extern",
                f"tidegraph={TARGET / 'libtidegraph.rlib'}",
                "-L",
                f"dependency={TARGET / 'deps'}",
                "-o",
                exe,
            ]
        )
    elif lang == "go":
        env["CGO_ENABLED"] = "1"
        env["CGO_LDFLAGS"] = "-L."
        # Put a simple path on the compiler search list even when the checkout uses Unicode.
        env["LIBRARY_PATH"] = str(TARGET) + os.pathsep + env.get("LIBRARY_PATH", "")
        call(
            [
                "go",
                "build",
                "-ldflags=-s -w",
                "-mod=readonly",
                "-tags",
                "tidegraph_cgo",
                "-o",
                exe,
                file,
            ],
            ROOT / "sdks/go",
        )
    else:
        cpp = lang == "cpp"
        link = (
            [TARGET / "tidegraph_ffi.dll"]
            if os.name == "nt"
            else ["-L", TARGET, "-ltidegraph_ffi", f"-Wl,-rpath,{TARGET}"]
        )
        call(
            [
                "g++" if cpp else "gcc",
                "-std=c++20" if cpp else "-std=c99",
                "-I",
                ROOT / "include",
                "-I",
                ROOT / "sdks/cpp/include",
                file,
                *link,
                "-o",
                exe,
            ]
        )
    return call([exe])


def main():
    failures = []
    count = total = 0
    blocks, expected = examples()
    for (lang, src), names in blocks.items():
        pages = {name.split("/")[0] for name in names}
        if sys.argv[1:] and not any(
            arg in (lang, *names, *pages) for arg in sys.argv[1:]
        ):
            continue
        count += 1
        total += len(names)
        try:
            with TemporaryDirectory() as folder:
                result = run(lang, src, Path(folder))
                for name in names:
                    if name in expected:
                        assert result.rstrip() == expected[name], (
                            f"{name} expected {expected[name]!r}, got {result.rstrip()!r}"
                        )
                if "home/" + lang in names:
                    assert "0.30785" in result, result
                print(
                    "PASS",
                    names,
                    result.strip()[:90] if "home/" + lang in names else "",
                    flush=True,
                )
        except (subprocess.SubprocessError, AssertionError, OSError) as e:
            failures.append(names)
            print(
                "FAIL",
                names,
                (getattr(e, "stderr", None) or str(e))[-1300:],
                flush=True,
            )
    print(count, "distinct programs,", total, "listings,", len(failures), "failures")
    if failures or not count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
