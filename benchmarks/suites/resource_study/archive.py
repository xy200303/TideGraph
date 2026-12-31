"""Package measurement logs without copying external datasets into the repository."""

from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
import subprocess
from importlib.metadata import version

from inputs import URLS, SCALE, sha


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def main(folder, out):
    sources = Path(__file__).parent
    data = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "tools": {lib: version(lib) for lib in ["numpy", "scipy", "psutil", "pywin32"]},
        "threads": {"rayon": 1, "blas": 1, "openmp": 1},
        "driver_sha256": {
            f.name: sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for f in sorted(sources.glob("*.py"))
        },
        "io_columns_bytes": [
            "process_read",
            "process_write",
            "host_disk_read",
            "host_disk_write",
        ],
        "gpu_columns": ["elapsed_ms", "dedicated_bytes", "shared_bytes"],
        "cases": {},
    }
    for name in [*URLS, *SCALE]:
        root = folder / name
        inp = load(root / "input.json")
        if (
            name in URLS
            and sha(folder / URLS[name].split("/")[-1]) != inp["archive_sha256"]
        ):
            raise ValueError("Dataset changed")
        for field in ("indptr", "indices"):
            if sha(root / field) != inp[field + "_sha256"]:
                raise ValueError("CSR digest mismatch")
        group = data["cases"][name] = {"input": inp, "runs": {}}
        for f in sorted(root.glob("*.json")):
            if f.stem in ("input", "gpu_memory"):
                continue
            run = load(f)
            if run.pop("input") != inp or run["lib"] != f.stem:
                raise ValueError(f)
            group["runs"][f.stem] = run
        if name in ("1M", "10M"):
            group["gpu_memory"] = load(root / "gpu_memory.json")
        if name in ("ca-GrQc", "facebook_combined"):
            more = load(folder / (name + "-extra.json"))
            if more.pop("input") != inp:
                raise ValueError(name)
            group["extra"] = more
    with out.open("x", encoding="utf8") as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
