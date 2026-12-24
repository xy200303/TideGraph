<div align="center">

<img src="https://raw.githubusercontent.com/xy200303/TideGraph/main/assets/logo.svg" alt="TideGraph Logo" width="72" height="72" />

# TideGraph (`tidegraph`)

**All-scale graph computing and similarity mining engine for Python, powered by Rust 2024 SIMD, `< 1 MB` out-of-core streaming, PostgreSQL binary `COPY` + `pgvector` streaming, multi-vendor GPUs (CUDA PTX & Vulkan/Metal/DX12 `wgpu`), and single-process `tidegraphd` worker clusters.**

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

# 4. Out-of-core `< 1 MB` lazy mount for billion-edge GraphAr / Arrow IPC datasets
g.export_graphar("./my_graph.graphar", chunk_nodes=250_000)
disk_g = tg.scan_graphar("./my_graph.graphar")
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

## Errors and Bulk Data

Native failures raise a specific class, so callers can branch without parsing text:

```python
import tidegraph as tg

try:
    tg.import_csv("missing.csv")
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
- **Constant `< 1 MB` Idle Memory** on 100M+ edge datasets via `scan_graphar` / `scan_ipc` ping-pong double-buffered streaming.
- **Strict PEP 561 Static Typing** (`py.typed` + complete `_native.pyi` stub coverage for Pyright / Mypy / IDE autocompletion).

## License

Dual-licensed under **Apache-2.0 OR MIT**.
