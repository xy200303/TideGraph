"""Start isolated workers and sample GPU memory; run one benchmark at a time."""

import json
import sys
import time
from pathlib import Path
import subprocess
import os
import random
import psutil


def monitor(proc):
    import win32pdh as pdh

    q = pdh.OpenQuery()
    counters = [
        pdh.AddCounter(q, f"\\GPU Process Memory(*)\\{x} Usage")
        for x in ("Dedicated", "Shared")
    ]
    readings = []
    pid = f"pid_{proc.pid}_"
    start = time.perf_counter()
    try:
        while proc.poll() is None:
            pdh.CollectQueryData(q)
            sample = [
                pdh.GetFormattedCounterArray(c, pdh.PDH_FMT_DOUBLE) for c in counters
            ]
            if any(k.startswith(pid) for k in sample[0]):
                readings.append(
                    [
                        round((time.perf_counter() - start) * 1000, 2),
                        *[
                            int(sum(v for k, v in a.items() if k.startswith(pid)))
                            for a in sample
                        ],
                    ]
                )
            time.sleep(0.05)
    finally:
        pdh.CloseQuery(q)
    return readings


def run(folder, name, lib):
    source = folder / name
    result = source / (lib + ".json")
    if result.exists():
        return
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        str(Path(__file__).with_name("worker.py")),
        str(source),
        lib,
        str(result),
    ]
    if lib == "SciPy-map" and not (source / "weights").exists():
        subprocess.run([*cmd, "weights"], check=True)
    if lib == "TG-lazy" and not list(source.glob("topology*")):
        subprocess.run([*cmd, "export"], check=True)
    print("START", name, lib, time.strftime("%H:%M:%S"), flush=True)
    with subprocess.Popen(cmd) as child:
        if lib == "TG-GPU":
            data = monitor(child)
            if data:
                (source / "gpu_memory.json").write_text(json.dumps(data))
        else:
            while child.poll() is None:
                if (
                    psutil.virtual_memory().available < 4 * 1024**3
                    or psutil.swap_memory().free < 3 * 1024**3
                    and psutil.swap_memory().total > 0
                ):
                    child.terminate()
                    raise MemoryError("Host headroom reached")
                time.sleep(0.4)
        if child.wait():
            print("FAILED", lib, name, flush=True)
            return
    data = json.loads(result.read_text())
    for path in source.glob("*.json"):
        if path.name in ("gpu_memory.json", "input.json"):
            continue
        other = json.loads(path.read_text())
        if other["input"] != data["input"]:
            raise ValueError("Input mismatch")
        for task, obs in other["tasks"].items():
            if task in data["tasks"] and obs["check"] != data["tasks"][task]["check"]:
                raise ValueError(
                    (name, lib, path, task, obs["check"], data["tasks"][task]["check"])
                )


if __name__ == "__main__":
    for key in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ[key] = "1"
    folder = Path(sys.argv[1])
    rng = random.Random(6318)
    for case in sys.argv[2:]:
        name, _, spec = case.partition(":")
        libs = (
            spec.split(",")
            if spec
            else ["TG", "SciPy", "NetworKit", "igraph", "rustworkx"]
        )
        if not spec:
            rng.shuffle(libs)
        for lib in libs:
            run(folder, name, lib)
