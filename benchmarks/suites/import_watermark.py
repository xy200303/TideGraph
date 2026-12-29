"""Probe CSV admission in a separate process per run. Use a matching local SDK."""

import argparse
import importlib.machinery
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIB = 1 << 20
CASES = (("auto", 16, "lazy"), ("full", 16, "rejected"), ("auto", 32, "full"))


def peak_rss_bytes():
    if sys.platform == "win32":
        value = subprocess.check_output(
            [
                "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                f"(Get-Process -Id {os.getpid()}).PeakWorkingSet64",
            ],
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        return int(value.strip())
    if sys.platform not in ("linux", "darwin"):
        raise RuntimeError("unsupported peak RSS units")
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def load_sdk(native):
    if native:
        sys.path.insert(0, str(ROOT / "sdks/python/src"))
        name = "tidegraph._native"
        loader = importlib.machinery.ExtensionFileLoader(name, str(native.resolve()))
        spec = importlib.util.spec_from_loader(name, loader)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        loader.exec_module(module)
    import tidegraph

    return tidegraph


def measure(path, case, native):
    tg = load_sdk(native)
    mode, limit_mib, expected = CASES[case]
    cap = limit_mib * MIB
    cache = path.parent / "index"
    opts = dict(timestamp_col="t", chunk_nodes=8, cache_dir=str(cache), host_limit_bytes=cap)
    before = peak_rss_bytes()
    report = tg.preflight_import(str(path), probe="complete", **opts)
    after_probe = peak_rss_bytes()
    if cache.exists():
        raise RuntimeError("probe created a cache")
    available = report["budget"]["available_host_bytes"]
    full = report["peak_host_bytes"]["upper_bytes"]
    lazy = report["lazy_host_bytes"]["upper_bytes"]
    if report["budget"]["memory_watermark_pct"] != 80 or available != (cap * 4) // 5:
        raise RuntimeError("expected the 80% policy and sufficient free host memory")
    if not lazy <= available or (full <= available) != (limit_mib == 32):
        raise RuntimeError(f"inconsistent admission costs: {report}")
    if report["recommendation"] != ("full" if full <= available else "lazy"):
        raise RuntimeError("auto preflight disagrees with available bytes")
    try:
        graph = tg.import_csv(str(path), mode=mode, **opts)
    except tg.BudgetExceededError as exc:
        if expected != "rejected" or cache.exists() or exc.resource != "host":
            raise
        actual = "rejected"
    else:
        actual = "lazy" if graph.is_disk_scanned else "full"
        if (graph.num_nodes, graph.logical_num_edges, graph.num_edges) != (256, 200_000, 400_000):
            raise RuntimeError("wrong graph counts")
    after_import = peak_rss_bytes()
    if actual != expected:
        raise RuntimeError(f"{mode} admitted {actual}, expected {expected}")
    return {
        "mode": mode, "host_limit_bytes": cap, "available_bytes": available,
        "full_upper_bytes": full, "lazy_upper_bytes": lazy, "actual": actual,
        "peak_before_bytes": before, "peak_after_probe_bytes": after_probe,
        "peak_after_import_bytes": after_import,
        "peak_increase_bytes": after_import - before,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, help="path to the built Python extension")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--child", type=int, choices=range(len(CASES)), help=argparse.SUPPRESS)
    parser.add_argument("--path", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child is not None:
        print(json.dumps(measure(args.path, args.child, args.native)))
        return
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    output = {
        "platform": platform.platform(), "python": platform.python_version(),
        "memory_watermark_pct": 80, "rows": 200_000, "chunk_nodes": 8, "runs": [],
    }
    for run in range(args.repeat):
        for case in range(len(CASES)):
            with tempfile.TemporaryDirectory(prefix="tg-admission-") as work:
                path = Path(work) / "edges.csv"
                with path.open("w", encoding="utf8", newline="\n") as file:
                    file.write("u,v,w,t\n")
                    for i in range(200_000):
                        file.write(f"{i % 256},{(i + 1) % 256},1,{i}\n")
                command = [sys.executable, __file__, "--child", str(case), "--path", str(path)]
                if args.native:
                    command.extend(["--native", str(args.native)])
                result = json.loads(subprocess.check_output(command))
                output["runs"].append({"run": run + 1, **result})
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
