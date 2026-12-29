"""Measure CPU graph handoff, training and their overlap in isolated processes."""

import argparse
from array import array
import gc
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from import_watermark import load_sdk, peak_rss_bytes


CASES = ("export", "training", "combined")
NODES = 262_144


def prepare(tg, prefix):
    src = array("I", range(NODES))
    dst = src[1:] + src[:1]
    if sys.byteorder != "little":
        src.byteswap()
        dst.byteswap()
    graph = tg.import_edges_bytes(src.tobytes(), dst.tobytes(), directed=True, num_nodes=NODES)
    graph.export_ipc(str(prefix))


def measure(tg, prefix, case):
    import psutil
    import torch
    import torch_geometric
    from torch_geometric.nn import GCNConv

    process = psutil.Process(os.getpid())
    phases = []
    graph = None
    training = case != "export"
    result = {"case": case, "torch": torch.__version__, "pyg": torch_geometric.__version__,
              "phases": phases}

    def record(phase, *tensors):
        memory = process.memory_info()
        usage = graph.host_memory_usage() if graph is not None else None
        phases.append({
            "phase": phase,
            "tg_host": usage,
            "rss_bytes": memory.rss,
            "process_peak_bytes": memory.peak_wset if sys.platform == "win32" else peak_rss_bytes(),
            # Only explicit live application tensors. Excludes allocator slack,
            # intermediate activations and PyG internals. Shared CSR/COO stay in TG.
            "app_visible_tensor_bytes": sum(t.numel() * t.element_size() for t in tensors),
        })
        return usage

    record("libraries")
    if case == "training":
        src = torch.arange(NODES)
        index = torch.stack([src, (src + 1) % NODES], 0)
        weights = torch.ones([NODES])
        del src
        owned = (index, weights)
        record("torch_input", *owned)
    else:
        graph = tg.import_ipc(str(prefix), mode="full")
        if graph.num_nodes != NODES or graph.num_edges != NODES:
            raise ValueError("unexpected directed cycle")
        base = record("csr")
        data = graph.to_pyg_data()
        index, weights = data.edge_index, data.edge_weight
        if weights.data_ptr() != graph.csr_views()[2].data_ptr:
            raise ValueError("weights were copied")
        if index.numel() * index.element_size() != 16 * graph.num_edges:
            raise ValueError("incorrect COO allocation")
        at_export = record("pyg_input")
        for key in ("reserved_bytes", "resident_bytes"):
            if at_export[key] != base[key] + 16 * graph.num_edges:
                raise ValueError(f"COO charge mismatch for {key}")
        owned = ()
    if training:
        torch.manual_seed(31)
        x = torch.ones([NODES, 8], requires_grad=True)
        model = GCNConv(8, 4)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        optimizer.zero_grad()
        out = model(x, index, weights)
        params = tuple(model.parameters())
        record("forward", *owned, x, *params, out)
        loss = out.mean()
        loss.backward()
        optimizer.step()
        if x.grad is None or not torch.isfinite(x.grad).all():
            raise ValueError("missing or nonfinite gradient")
        result["loss"] = float(loss.detach())
        record("updated", *owned, x, *params, out, loss, x.grad, *(p.grad for p in params))
        del loss, out, optimizer, model, x, params
    if graph is not None:
        del data, weights
        gc.collect()
        if record("index_held")["reserved_bytes"] != at_export["reserved_bytes"]:
            raise ValueError("COO released while a tensor still owns its storage")
        del index
        gc.collect()
        released = record("index_released")
        for key in ("reserved_bytes", "resident_bytes"):
            if released[key] != base[key]:
                raise ValueError("COO not released with last tensor")
    return result


def verify(report):
    """Validate archived phase measurements without loading the SDK or training libraries."""
    runs = report["runs"]
    if (tuple(r["case"] for r in runs) != CASES or report["nodes"] != NODES
            or report["entries"] != NODES or report["coo_bytes"] != 16 * NODES):
        raise ValueError("unexpected experiment or topology")
    if not math.isfinite(runs[1]["loss"]) or runs[1]["loss"] != runs[2]["loss"]:
        raise ValueError("training reference disagrees with TG input")
    if len({(run["torch"], run["pyg"]) for run in runs}) != 1:
        raise ValueError("training dependencies differ between processes")
    for run in runs:
        training_only = run["case"] == "training"
        expected = ["libraries"]
        expected += ["torch_input"] if training_only else ["csr", "pyg_input"]
        if run["case"] != "export":
            expected += ["forward", "updated"]
        if not training_only:
            expected += ["index_held", "index_released"]
        if [p["phase"] for p in run["phases"]] != expected:
            raise ValueError("incomplete or unordered observations")
        prev_peak = 0
        prev_tg_peak = 0
        for sample in run["phases"]:
            phase = sample["phase"]
            peak = sample["process_peak_bytes"]
            if not 0 < sample["rss_bytes"] <= peak or peak < prev_peak:
                raise ValueError("invalid process high water")
            prev_peak = peak
            # f32 x[N,8], output[N,4], weights[8,4] and bias[4].
            # The updated phase adds gradients of x and parameters, and scalar loss.
            visible = 20 * NODES if training_only and phase != "libraries" else 0
            if phase in ("forward", "updated"):
                visible += 4 * (12 * NODES + 36)
            if phase == "updated":
                visible += 4 * (8 * NODES + 36 + 1)
            if visible != sample["app_visible_tensor_bytes"]:
                raise ValueError("incorrect training payload")
            host = sample["tg_host"]
            if phase == "libraries" or training_only:
                if host is not None:
                    raise ValueError("unexpected TG graph")
                continue
            if phase == "csr":
                base = host
            delta = 0 if phase in ("csr", "index_released") else 16 * NODES
            for key in ("reserved_bytes", "resident_bytes"):
                if host[key] != base[key] + delta:
                    raise ValueError("wrong COO lifetime")
            if not (0 < host["resident_bytes"] <= host["reserved_bytes"] <= host["peak_bytes"]
                    and host["peak_bytes"] >= prev_tg_peak):
                raise ValueError("invalid TG budget peak")
            prev_tg_peak = host["peak_bytes"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--verify", type=Path, help="validate saved JSON without loading the SDK")
    parser.add_argument("--child", choices=CASES, help=argparse.SUPPRESS)
    parser.add_argument("--prefix", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.verify:
        verify(json.loads(args.verify.read_text(encoding="utf-8-sig")))
        print("Verified COO lifetime, training overlap and process peaks")
        return
    tg = load_sdk(args.native)
    if args.child:
        print(json.dumps(measure(tg, args.prefix, args.child), allow_nan=False))
        return
    runs = []
    with tempfile.TemporaryDirectory(prefix="tg-pyg-memory-") as root:
        prefix = Path(root) / "cycle"
        prepare(tg, prefix)
        for case in CASES:
            cmd = [sys.executable, __file__, "--child", case, "--prefix", str(prefix)]
            if args.native:
                cmd += ["--native", str(args.native.resolve())]
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            runs.append(json.loads(subprocess.check_output(cmd, env=env)))
    report = {"system": platform.platform(), "python": platform.python_version(),
              "tg": tg.__version__, "nodes": NODES, "entries": NODES,
              "cpu_threads": 1, "coo_bytes": 16 * NODES, "runs": runs}
    verify(report)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
