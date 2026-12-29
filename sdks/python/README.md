<div align="center">

<img src="https://raw.githubusercontent.com/xy200303/TideGraph/main/assets/logo.svg" alt="TideGraph Logo" width="72" height="72" />

# TideGraph (`tidegraph`)

**All-scale graph computing and similarity mining engine for Python, powered by Rust 2024 SIMD, out-of-core streaming, PostgreSQL binary `COPY` + `pgvector` streaming, multi-vendor GPUs (CUDA PTX & Vulkan/Metal/DX12 `wgpu`), and single-process `tidegraphd` worker clusters.**

[Website](https://tg.xyun.dev) · [Python SDK Docs](https://tg.xyun.dev/sdk/python/) · [Benchmark Report (PDF)](https://tg.xyun.dev/benchmarks/tidegraph_benchmark_report.pdf) · [GitHub](https://github.com/xy200303/TideGraph)

</div>

---

## Installation

Prebuilt `abi3` binary wheels are published for **Linux** (`x86_64`, `aarch64`) and **Windows** (`x64`) across **Python 3.10 – 3.14+**. No local Rust toolchain or GPU driver is required:

```bash
pip install tidegraph
```

The release workflow also builds **macOS** wheels, currently switched off because this repository
cannot schedule a macOS runner; set the repository variable `MACOS_WHEELS=1` to turn them back on.

If the wheel is not available for your platform yet, build it from source:

```bash
cd sdks/python && maturin develop --release
```

`tidegraph.__version__` is the compiled module's version, taken from the Cargo manifest at build
time. Release notes live in [CHANGELOG.md](../../CHANGELOG.md).

## 30-Second Quickstart

```python
import tidegraph as tg

# 1. Import an explicit edge list or CSV (`tg.import_csv("edges.csv")`)
g = tg.import_edges(
    [(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0), (2, 3, 0.5)],
    directed=False,
)

# 2. Run 25+ built-in graph mining operators (zero `ctx`, zero `.to_gpu()`)
pr = g.pagerank(alpha=0.85)
communities, modularity = g.leiden(resolution=1.0)
tris = g.triangles()

# 3. Mine weighted Jaccard / MinHash / Cosine Top-K graphs from sparse features or embeddings
feats = tg.encode_features_slice(
    node_names=["doc_0", "doc_1", "doc_2"],
    feature_sets=[["entity_a", "entity_b"], ["entity_a", "entity_b"], ["entity_c"]],
)
sim_graph = feats.build_jaccard(top_k=16, threshold_tau=0.30)

# 4. Out-of-core lazy mount for billion-edge GraphAr / Arrow IPC datasets
g.export_graphar("./my_graph.graphar", chunk_nodes=250_000)
disk_g = tg.import_graphar("./my_graph.graphar", mode="lazy")
local_hop = disk_g.subgraph(seeds=[0], hops=2)
```

## Four-Level Execution Backend Control (`Engine`)

TideGraph routes operators automatically (`"auto"`), while letting you lock execution to CPU or GPU per call, per `with` block, process-wide, or via `TIDEGRAPH_ENGINE`. Explicit `"gpu"` / `"cuda"` / `"wgpu"` requests **fail fast with `ValueError`** rather than silently falling back to CPU when hardware or an algorithm is unavailable:

```python
# Per-call override
scores = g.pagerank(engine="cpu")

# Thread-local scoped override
with tg.use_engine("cpu"):
    wcc_labels = g.wcc()
    betw = g.betweenness_centrality(k_samples=64)
```

## Remote fixed-membership SBM

Install `tidegraph[arrow]`. The server must already have a simple, undirected graph with unit edge weights. For a four-node space with known memberships in **server node ID order**, run

```python
import os
import tidegraph as tg

with tg.RemoteClient("grpc://127.0.0.1:7687", token=os.environ["TIDEGRAPH_TOKEN"]) as client:
    snapshot = client.sbm_snapshot("demo")
    fit = client.sbm_fit(snapshot, [0, 0, 1, 1], 2, method="analytic_mle", engine="cpu")
    print(fit.pairs[1].probability, fit.execution["plan"]["kernel"])
```

This client uses PyArrow Flight without a local TG extension. A rejected snapshot requires checking node order again before retrying. A group pair without observable dyads has `probability=None` and `reason="no_dyads"`. Label uploads use at most 65,536 rows per batch. The returned Python object holds every group pair. To consume individual PyArrow batches, use `client.sbm_fit_batches(snapshot, labels, group_count, visit)`. The returned summary holds group sizes, totals and the execution report. Retained batches keep their buffers alive. Exceptions in `visit` cancel the exchange. Commit any staged output only after success. Use `connect_cluster` separately to register distributed compute workers.

## Shared graph snapshots

The Flight controller ships one partition at a time for lazy disk graphs by default.
To read the same immutable files on each worker, configure a shared root on both sides.
This local example expects a GraphAr directory named `events` inside `TG_GRAPH_ROOT`
and a nonempty `TIDEGRAPH_JOIN_TOKEN`. Use a build with Flight enabled.

```python
import os
from pathlib import Path
import tidegraph as tg

root = os.environ["TG_GRAPH_ROOT"]
token = os.environ["TIDEGRAPH_JOIN_TOKEN"]
graph = tg.import_graphar(str(Path(root) / "events"), mode="lazy")
with (
    tg.start_worker(engine="cpu", token=token, shared_root=root) as first,
    tg.start_worker(engine="cpu", token=token, shared_root=root) as second,
):
    cluster = tg.connect_cluster(
        [first.addr, second.addr], name="shared", token=token, shared_root=root
    )
    try:
        scores = graph.pagerank(engine=cluster.name)
    finally:
        tg.unregister_backend(cluster.registration)
```

Across processes, configure `TIDEGRAPH_WORKER_PEERS` on each worker for direct score
exchange. Paths may have different roots but must resolve to identical snapshots under
the same relative key. A permission or snapshot error stops the job. A worker's `shared_root` grants read access only.
Pass `output_root` separately to authorize new Top-K chunks. Use `scratch_dir` for
an existing local directory for temporary blocks. Passing any of these three paths
disables implicit storage grants. Omit all three to use the environment policy,
including `TIDEGRAPH_WORKER_SCRATCH_DIR`. Local scratch defaults to the system
temporary directory for embedded workers.

### Shared Top-K output

On trusted workers, set `output_root=root` on each `start_worker` call and use
`shared_root=root` on the controller. Use a fresh direct child of that directory.
Keep active stages private to the coordinator and its workers.

```python
features = tg.encode_features_slice(["a", "b", "c"], [["x"], ["x"], ["y"]])
graph = features.build_jaccard(
    top_k=1, threshold_tau=0.1, out_dir=str(Path(root) / "matches"),
    return_disk_scanned=True, engine=cluster.name,
)
```

The example runs while the workers are active. Each participating worker receives
each page once. Under memory pressure it can spill idle candidates or signatures
to a private local file. The active pair, heap, dictionary and output buffers
still need room in memory. Shared output returns one receipt per active worker.
Check the changes in `top_k_installed_bytes`, `top_k_partition_receipts`,
`top_k_receipt_bytes` and `top_k_result_bytes` in `cluster.stats()`. The last
counter stays unchanged for shared output. For local scratch traffic, compare
`worker.stats()` before and after a build. The `top_k_candidate_` counters
report `hits`, `evictions`, `reads`, `writes`, `read_bytes` and `written_bytes`.
Byte counts cover logical block I/O and exclude GraphAr output and Flight traffic.

Use `cluster.stats()["release_failures"]` to check for missing cleanup acknowledgements.
While a worker is running, `worker.stats()` reports `installed_partitions`,
`mount_chunks`, `mount_decoded_bytes`, `mount_object_gets` and `mount_object_body_bytes`
separately from Flight traffic. Calling it after shutdown raises `InvalidArgumentError`.

## Errors and Bulk Data

Native failures raise a specific class, so callers can branch without parsing text:

```python
import tidegraph as tg

try:
    tg.import_csv("missing.csv")
except tg.BudgetExceededError as err:
    print(err.worker, err.resource, err.resource_id, err.requested_bytes, err.available_bytes)
    raise
except tg.IoError:            # file system, CSV, Parquet, or Arrow IPC failure
    raise
except tg.InvalidArgumentError:  # path, index, or option out of range
    raise
except tg.BackendUnavailableError:  # explicit GPU asked for, none present or not compiled in
    raise
except tg.TideGraphError:     # base class for everything the engine raises
    raise
```

`BackendUnsupportedError` covers algorithms that have no GPU implementation (`scc`, `leiden`, ...);
the engine never falls back to the CPU silently.

Bulk data crosses the boundary as little-endian `bytes`, which avoids one Python object per value:

```python
g = tg.import_edges_bytes(
    src=array.array("I", src_ids).tobytes(),
    dst=array.array("I", dst_ids).tobytes(),
    weights=array.array("f", edge_weights).tobytes(),
    directed=False,
)
indptr, indices, weights = g.csr_buffers()   # np.frombuffer(..., dtype="<i8") views them
vecs = tg.load_vectors(np.asarray(matrix, dtype="<f4").tobytes(), dim=768)
```

Every long-running call releases the GIL, so other Python threads keep running while a
`pagerank` or a large `import_csv` is in flight.

## Highlights

- **41x – 279x Faster Than NetworkX** on identical power-law CSR graphs (`PageRank` **1.32 ms** vs **368.4 ms** on 10K nodes; `Triangles` **5.64 ms** vs **418.9 ms**).
- **26.4x Faster Fused Top-K Similarity Graph Construction** (`build_jaccard` **61.8 ms** / **14.2 MB** peak RSS vs `scipy.sparse` $A A^T$ **1,632 ms** / **412.6 MB**).
- `import_graphar` and `import_ipc` use the same `mode` as CSV. The default memory watermark is 80%.
- **Strict PEP 561 Static Typing** (`py.typed` + complete `_native.pyi` stub coverage for Pyright / Mypy / IDE autocompletion).

## License

Dual-licensed under **Apache-2.0 OR MIT**.
