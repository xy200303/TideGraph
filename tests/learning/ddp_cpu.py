"""Optional two-rank CPU integration test. Run with the local TG wheel and PyG.

The training app partitions supervision, applies the mask, saves the model
and resumes in new processes. Both ranks read a local immutable IPC graph.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import tidegraph as tg


def publish(root: Path, revision: int) -> str:
    import pyarrow as pa

    graph = tg.import_ipc(str(root / "train"), mode="lazy", chunk_nodes=2)
    v = tg.TrainingRevision(
        dataset=5,
        revision=revision,
        model_checkpoint=revision,
        topology=1,
        id_mapping=1,
        partitioning=1,
        partition_nodes=2,
        width=1,
        cutoff_ms=20,
        features=tg.TableVersion(revision, 20),
        labels=tg.TableVersion(1, 20),
        split=tg.TableVersion(1, 20),
    )
    # A wrong switch to v2 must change the optimization trajectory.
    bias = 1 if revision == 1 else 100
    with graph.training_writer(root, v) as writer:
        for first in range(0, 6, 2):
            ids = [first + 1, first]
            writer.write_partition(
                v,
                pa.record_batch(
                    {
                        "node_id": pa.array(ids, type=pa.uint32()),
                        "values": pa.array(
                            [[i + bias] for i in ids], type=pa.list_(pa.float32(), 1)
                        ),
                        "label": pa.array([i % 2 for i in ids], type=pa.int64()),
                        "split": pa.array([int(i < 5) for i in ids], type=pa.uint8()),
                    }
                ),
            )
        return writer.finish()


def manifest(root: Path) -> dict[str, object]:
    # The application additionally rejects unexpected files in this tiny fixture.
    return {
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.glob("train.*.arrow"))
        },
        "cutoff_ms": 20,
        "seed": 31,
        "world_size": 2,
        "training": (root / "training.json").read_text(),
        "model_checkpoint": 1,
        "lr": 0.001,
    }


def verify_input(root: Path) -> dict[str, object]:
    identity = manifest(root)
    if (
        not identity["files"]
        or json.loads((root / "manifest.json").read_text()) != identity
    ):
        raise ValueError("training snapshot unavailable")
    return identity


def worker(root: Path, rank: int, phase: str) -> None:
    import torch
    import torch.distributed as dist
    from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch_geometric.nn import GCNConv

    identity = verify_input(root)
    dist.init_process_group(
        "gloo", init_method=(root / phase).as_uri(), world_size=2, rank=rank
    )
    try:
        graph = tg.import_ipc(str(root / "train"), mode="lazy", chunk_nodes=2)
        sampler = graph.neighbor_sampler([None], cutoff_ms=20, random_seed=31)
        torch.manual_seed(31)
        model = DDP(GCNConv(1, 1))
        # Training owns this accounting. A bucket is a logical collective
        # input. It cannot tell us how many bytes Gloo sent over the wire.
        traffic = dict(batches=0, graph_bytes=0, buckets=0, gradient_bytes=0)

        def measure(state, bucket):
            values = bucket.buffer()
            state["buckets"] += 1
            state["gradient_bytes"] += values.numel() * values.element_size()
            return allreduce_hook(None, bucket)

        if phase != "baseline":
            model.register_comm_hook(traffic, measure)
        # No momentum or stochastic layers. The identical learning rate and
        # model parameters fully determine SGD's next step.
        optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
        checkpoint = root / f"rank-{rank}.pt"
        start = 0
        supervised: list[int] = []
        reads = 0
        if phase == "resume":
            state = torch.load(checkpoint, weights_only=True, map_location="cpu")
            if state["identity"] != identity or state["rank"] != rank:
                raise ValueError("checkpoint does not match training input")
            model.load_state_dict(state["model"])
            start = state["step"]
            supervised = state["supervised"]
            reads = state["reads"]
            traffic.update(state["traffic"])
            assert start == 1

        receipt = state["training"] if phase == "resume" else identity["training"]
        assert receipt == identity["training"] and isinstance(receipt, str)
        training = graph.restore_training(root, receipt, model_checkpoint=1)
        initial = [p.detach().tolist() for p in model.parameters()]
        # Round-robin partition. Five real labels over eight slots leaves
        # one rank without any valid supervision in the last step.
        for step in range(start, 2):
            slots = [4 * step + rank + 2 * i for i in range(2)]
            seeds = [min(node, 5) for node in slots]
            batch = training.training_prefix(sampler, seeds)
            reads += batch.chunk_reads
            data = batch.to_pyg_data()
            columns = (
                data.n_id,
                data.seed_positions,
                data.hop_indptr,
                data.edge_index,
                data.edge_weight,
                data.edge_time,
                data.x,
                data.y,
                data.split,
            )
            assert batch.payload_bytes == sum(
                t.numel() * t.element_size() for t in columns
            )
            traffic["batches"] += 1
            traffic["graph_bytes"] += batch.payload_bytes
            assert data.n_id[data.seed_positions].tolist() == seeds
            assert all(t <= 20 for t in data.edge_time.tolist())
            supervised.extend(node for node in slots if node < 5)
            assert data.training_checkpoint == receipt
            assert data.x.tolist() == [[float(node + 1)] for node in data.n_id.tolist()]
            mask = data.split[data.seed_positions].float()
            assert mask.tolist() == [float(node < 5) for node in slots]
            assert data.y.tolist() == [i % 2 for i in data.n_id.tolist()]
            # Poison only padding on restart. Any leaked loss changes the final weights.
            padding = 10_000.0 if phase == "resume" else -10_000.0
            labels = data.y[data.seed_positions].float().masked_fill(mask == 0, padding)
            optimizer.zero_grad()
            pred = model(data.x, data.edge_index, data.edge_weight)[
                data.seed_positions, 0
            ]
            # DDP averages over two ranks. Normalize by the number of genuine
            # samples across ranks, including the final one-sample step.
            count = min(4, 5 - 4 * step)
            loss = ((pred - labels) ** 2 * mask).sum() * (2 / count)
            loss.backward()
            optimizer.step()
            if phase != "baseline":
                # The fixture has one weight and one bias, both float32.
                assert traffic["buckets"] == step + 1
                assert traffic["gradient_bytes"] == 8 * (step + 1)
            if step == 0 and phase == "reference":
                torch.save(
                    dict(
                        identity=identity,
                        training=data.training_checkpoint,
                        rank=rank,
                        step=1,
                        model=model.state_dict(),
                        supervised=supervised,
                        reads=reads,
                        traffic=traffic,
                    ),
                    checkpoint,
                )
        params = [p.detach().tolist() for p in model.parameters()]
        assert params != initial
        report = dict(
            supervised=supervised, params=params, steps=2, reads=reads, traffic=traffic
        )
        (root / f"{phase}-{rank}.json").write_text(json.dumps(report, allow_nan=False))
    finally:
        dist.destroy_process_group()


def run(root: Path) -> None:
    graph = tg.import_temporal_edges(
        [(0, 1, 1.0, 10), (2, 1, 4.0, 30), (1, 3, 1.0, 10), (3, 4, 1.0, 20)],
        directed=True,
        num_nodes=6,
    )
    graph.export_ipc(str(root / "train"))
    (root / "training.json").write_text(publish(root, 1))
    (root / "manifest.json").write_text(json.dumps(manifest(root)))
    for phase in ("baseline", "reference", "resume"):
        if phase == "resume":
            # Version 2 is available to both new ranks, but the model names v1.
            assert publish(root, 2) != (root / "training.json").read_text()
        processes = []
        try:
            for rank in range(2):
                cmd = [sys.executable, __file__, str(root), str(rank), phase]
                env = dict(
                    os.environ, TIDEGRAPH_MAX_MATERIALIZE_BYTES="0", OMP_NUM_THREADS="1"
                )
                processes.append(subprocess.Popen(cmd, env=env))
            for process in processes:
                if process.wait(timeout=150) != 0:
                    raise RuntimeError(f"{phase} worker failed")
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait()
        results = [
            json.loads((root / f"{phase}-{rank}.json").read_text()) for rank in range(2)
        ]
        assert sorted(i for row in results for i in row["supervised"]) == list(range(5))
        assert all(row["steps"] == 2 and row["reads"] > 0 for row in results)
        assert results[0]["params"] == results[1]["params"]
        if phase == "resume":
            for rank, row in enumerate(results):
                assert row == json.loads((root / f"reference-{rank}.json").read_text())
        for rank, row in enumerate(results):
            baseline = json.loads((root / f"baseline-{rank}.json").read_text())
            assert row["params"] == baseline["params"]
            assert row["traffic"]["batches"] == 2
            assert row["traffic"]["graph_bytes"] == baseline["traffic"]["graph_bytes"]
        totals = {
            k: sum(row["traffic"][k] for row in results) for k in results[0]["traffic"]
        }
        if phase == "baseline":
            # No hook means the training collective payload is unobserved.
            del totals["gradient_bytes"], totals["buckets"]
        print(phase, totals, flush=True)

    # The test owns this temporary dataset. Simulate an extra IPC component
    # appearing under the same prefix after checkpoint publication.
    (root / "train.unexpected.arrow").write_bytes(b"unpublished")
    try:
        verify_input(root)
    except ValueError as exc:
        assert "snapshot unavailable" in str(exc)
    else:
        raise AssertionError("changed training inputs were accepted")
    print("changed manifest rejected", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with tempfile.TemporaryDirectory(prefix="tg-ddp-") as path:
            run(Path(path))
    else:
        worker(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
