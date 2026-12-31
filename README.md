<div align="center">
  <img src="https://raw.githubusercontent.com/xy200303/TideGraph/main/assets/logo.svg" width="72" height="72" alt="TideGraph logo" />
  <h1>TideGraph</h1>
  <p><strong>A high-performance graph computing engine built in Rust with distributed execution.</strong></p>
  <p>
    Load CSV, PostgreSQL, GraphAr or Arrow IPC into one <code>Graph</code>.<br />
    Run graph algorithms and custom kernels through Rust, Python, C/C++ or Go.
  </p>

  <p>
    <a href="https://tg.xyun.dev"><img src="https://img.shields.io/badge/website-tg.xyun.dev-0369A1?style=flat-square&amp;labelColor=344054" alt="Website" /></a>
    <a href="https://github.com/xy200303/TideGraph/releases"><img src="https://img.shields.io/badge/release-v0.6.1-15803D?style=flat-square&amp;labelColor=344054&amp;logo=github&amp;logoColor=white" alt="Release v0.6.1" /></a>
    <a href="https://pypi.org/project/tidegraph/"><img src="https://img.shields.io/badge/PyPI-tidegraph-315E99?style=flat-square&amp;labelColor=344054&amp;logo=pypi&amp;logoColor=white" alt="PyPI" /></a>
    <img src="https://img.shields.io/badge/Core-Rust_%2B_C99_ABI-B74721?style=flat-square&amp;labelColor=344054&amp;logo=rust&amp;logoColor=white" alt="Rust + C99 ABI" /><br />
    <img src="https://img.shields.io/badge/GPU-CUDA_PTX_%7C_Vulkan_%7C_DX12_%7C_Metal-7041AD?style=flat-square&amp;labelColor=344054" alt="CUDA PTX | Vulkan | DX12 | Metal" />
    <img src="https://img.shields.io/badge/Platform-Windows_%7C_macOS_%7C_Linux-0F766E?style=flat-square&amp;labelColor=344054" alt="Windows | macOS | Linux" />
    <img src="https://img.shields.io/badge/License-Apache--2.0_%2F_MIT-995816?style=flat-square&amp;labelColor=344054" alt="Apache-2.0 / MIT" />
  </p>

  <p>
    <a href="https://tg.xyun.dev/en/overview/quickstart/">Quickstart</a> ·
    <a href="https://tg.xyun.dev/en/storage/loading-graphs/">Loading graphs</a> ·
    <a href="https://tg.xyun.dev/en/operators/algorithms/">Algorithms</a> ·
    <a href="https://tg.xyun.dev/en/operators/ergm/">ERGM</a> ·
    <a href="https://tg.xyun.dev/en/evaluation/benchmarks/">Benchmarks</a> ·
    <a href="docs/benchmarks/0.6.0/report.en.pdf">Technical report</a> ·
    <a href="CHANGELOG.md">Changelog</a>
  </p>

  <p><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a></p>
</div>

---

## Five libraries on 100 million directed edges

On a synthetic graph with **5 million vertices**, TideGraph returned hop distances from one source to every vertex in **0.95 s**. The next fastest library, igraph, took **4.50 s**. TideGraph also had the lowest peak working set. SciPy led on weighted shortest paths and igraph on weak components.

| Task | TideGraph | SciPy | NetworKit | igraph | rustworkx |
| --- | ---: | ---: | ---: | ---: | ---: |
| Minimum hops (s) | **0.95** | 5.48 | 5.21 | 4.50 | 7.24 |
| Weighted SSSP (s) | 10.51 | **7.75** | 11.08 | 21.16 | 16.02 |
| Weak components (s) | 0.74 | 8.93 | 7.99 | **0.41** | 23.41 |
| Strong components (s) | **3.92** | 5.90 | 6.92 | 14.09 | 22.78 |
| Peak working set (GiB) | **2.26** | 3.11 | 6.43 | 6.68 | 3.50 |

The [0.6.0 study](docs/benchmarks/0.6.0/README.md) used single-threaded Python calls on a Ryzen 7 H 255 running Windows. Times are medians of three calls after one warmup, excluding graph loading. SciPy uses unweighted Dijkstra for hop distances. Memory is the process peak across the four tasks. **Bold** marks the lowest value in each row.

[Loading costs, public graphs and GPU results](#performance-by-execution-track) · [0.6.0 report](docs/benchmarks/0.6.0/report.en.pdf) · [Raw measurements](docs/benchmarks/0.6.0/resources.json)

<details>
<summary>Engine, storage and SDK features</summary>

> **Pluggable backends, single-port `TideGraphService` gRPC + `Apache Arrow Flight`, PostgreSQL binary `COPY` + `pgvector`, native ERGM statistical inference & GOF diagnostics, `ContextSubgraph` & `CausalSubgraph`, `RoaringBitmap` masks, `redb` MVCC metadata, `object_store` GraphAr & 144-symbol C ABI** — CPU (`tg-kernels-cpu`, `tg-analytics-cpu` with 38 native CSR operators and zero external algorithm dependencies), physical GPU
> (`tg-kernels-gpu`, `tg-analytics-gpu`, 17 GPU operators including exact PPJoin `build_jaccard`, `f16`
> Cosine KNN, `triangles`, `k_core`, `lpa`, plus custom `@edge_kernel` construction and `propagate`), GraphScope (`tg.backends.register_graphscope`), and the
> Arrow Flight `tg-distributed` worker mesh (`tidegraphd --listen` / `python -m tidegraph worker`) plug into one
> dynamic `BackendRegistry`. Supports zero-`libpq` PostgreSQL binary `COPY` streaming (`import_pg`, `preflight_pg`, `load_vectors_pg` for `pgvector`/`halfvec`/`float4[]`, and `export_pg` result writeback), Read-Your-Writes multi-tenant MVCC graph spaces (`space.head_seq` + `min_required_seq`, lock-free `ArcSwap` micro-CSR snapshots & `mmap` hibernation), bounded GraphRAG `ContextSubgraph` & monotonic temporal `CausalSubgraph`, direct S3/OSS/COS `object_store` `GraphAr` loading (`import_graphar_uri`), portable 32-bit `RoaringBitmap` zero-copy masked graph analytics (`*_roaring`), embedded pure-Rust `redb` MVCC vertex dictionaries & sequence watermarks (`LocalMetaStore` / `MetaStore`), co-hosted `TideGraphService` gRPC + `Apache Arrow Flight` + `/readyz` on one port (`tidegraphd --listen` + Go `CGO_ENABLED=0` `Dial`), programmable node-feature edge construction (`build_edges` / `build_from_kernel`),
> synchronous custom message passing (`Graph.propagate`), zero-edge factorized virtual graphs (`ImplicitGraph`),
> $O(1)$ incremental `DeltaOverlay` mutations with zero-base-copy local `subgraph` and streaming `compact_to_ipc`, temporal window slicing,
> Python zero-copy `__dlpack__` / `__arrow_c_stream__` / `__array_interface__`
> views, and pure zero-compute `@cosmos.gl/graph` (WebGL2 GPU Nebula Atlas) interactive HTML export (`export_html`, `to_cosmograph`). See the [changelog](CHANGELOG.md).

</details>

## Contents

- [Why TideGraph](#why-tidegraph)
- [Install](#install)
- [Quick start](#quick-start)
- [What you get](#what-you-get)
- [Performance](#performance-by-execution-track)
- [Accuracy](#accuracy-by-execution-track)
- [SDKs](#sdks)
- [Repository layout](#repository-layout)
- [Development](#development)

## Why TideGraph

Developers building production graph analytics and GraphRAG systems repeatedly hit five painful walls with existing tools:

| Common Pain Point in Peer Engines | Typical Consequence | How TideGraph Solves It |
| --- | --- | --- |
| **Heavy standalone graph DBs & dual-write sync** (`Neo4j`, `NebulaGraph`, `JanusGraph`) | Tens of GBs of JVM/cluster overhead, fragile PG-to-Graph sync pipelines, and sudden OOM crashes on wide multi-hop traversals | **Zero-ETL over PostgreSQL 18 + `pgvector`**: PG stays your single ACID source of truth (`space.head_seq` + `MinRequiredSeq` Read-Your-Writes). `tidegraphd` enforces `--max-resident-bytes`, automatically hibernating cold spaces to `mmap` instead of OOM-killing the host. |
| **Open-by-default ports & single all-powerful tokens** (`Redis`, `Chroma`, `Qdrant`, single-key daemons) | Accidental public exposure on `0.0.0.0`, or one leaked token granting every tenant's data plus internal cluster takeover | **Loopback-only when unauthenticated**, `--data-dir` path sandbox + cloud-metadata SSRF block, **1 Master `TIDEGRAPH_TOKEN`** minting revocable `tg_<id>_<secret>` (`read`/`write`/`admin` + `tenant_a:*` space globs in `< 50 ns`), and a physically separate **`TIDEGRAPH_JOIN_TOKEN` (`tgj_...`)** restricted strictly to worker `DoExchange`. |
| **Large similarity matrices** | Storing every score grows quadratically with the node count | The similarity kernels filter candidates and keep the best K during scoring. For local queries, `mode="lazy"` reads graph chunks on demand. |
| **`0..N-1` integer-ID friction & supernode prompt explosion** (`rustworkx`, `cuGraph`, naive 2-hop GraphRAG) | Manual `UUID <-> int` tables break on deletions, and 100K-degree hub nodes flood LLM context windows with noise | **Space-scoped `redb` `UUID <-> u32` dictionaries** accept string keys (`SrcKey`, `SeedKeys`, `SourceKey`) directly over gRPC & Arrow Flight; **`ContextSubgraph`** damps super-hubs while preserving multi-anchor bridges, and **`CausalSubgraph`** enforces monotonic cross-hop timestamps. |
| **CUDA-only lock-in & silent CPU fallback** (`cuGraph`, GPU wrappers) | Fails to install without a multi-GB NVIDIA Linux CUDA toolkit, or silently drops back to 1-core CPU when VRAM/driver fails | **Zero GPU driver dependency by default**; dual-track runtime (`cudarc` dynamic PTX + cross-vendor `wgpu` Vulkan/DX12/Metal). Only `auto` picks hardware—explicit `engine="gpu"` or `"distributed"` fails fast with a typed error, never silently falling back. |

One `Graph` handle spans every scale without boilerplate `Context` objects or manual `.to_gpu()` transfers:
- **`import_*`** returns a graph from an existing topology. Use `mode="full"` for resident CSR on supported sources.
- CSV, GraphAr and IPC support `mode="lazy"`. The default memory watermark is 80%. IPC index memory scales with the number of vertices.
- **`build_*`** turns sparse feature sets, `pgvector` embeddings, or custom `@edge_kernel` rules directly into Top-K graphs.

## Install

| Language | Command | Notes |
| --- | --- | --- |
| Python | `pip install tidegraph` | Prebuilt `abi3` wheels for Linux `x86_64`/`aarch64`, macOS `arm64`/`x86_64`, and Windows `x64`, plus sdist (bundles CPU SIMD, `wgpu`, dynamic CUDA PTX, PostgreSQL binary `COPY`, `redb` `MetaStore`, `object_store` GraphAr URI, and Arrow Flight worker mesh). |
| Rust | `tidegraph = { git = "https://github.com/xy200303/TideGraph", tag = "v0.6.1" }` | Optional Cargo features: `gpu`, `postgres`, `redb`, `object-store`, `flight`. Not on crates.io yet. |
| Go | `go get github.com/xy200303/TideGraph/sdks/go@v0.6.1` | Default `CGO_ENABLED=0` includes `Dial` (shared-connection `TideGraphService` gRPC + Apache Arrow Flight) & `EncodeRoaring`; in-process mode adds `-tags tidegraph_cgo` and `libtidegraph_ffi`. |
| C / C++ | `cmake -S sdks/cpp -B build/cpp && cmake --build build/cpp` | Prebuilt `tidegraphd` + `libtidegraph_ffi` + CMake archives on GitHub Releases, or build from source. |
| Docker (`tidegraphd`) | `docker pull xy200303/tidegraph:latest` | Multi-arch (`linux/amd64`, `linux/arm64`) single-port `TideGraphService` gRPC + Apache Arrow Flight + `/readyz` server (also on `ghcr.io/xy200303/tidegraph:latest`; see [`deploy/docker-compose.yml`](deploy/docker-compose.yml)). |

The Python wheel bundles CPU SIMD, `wgpu` and dynamic CUDA PTX; no driver is touched until a GPU is
actually requested.

## Quick start

> The CSV examples use the 0.6 development API. Build the SDK and native library from the same checkout. Released packages use the API documented in their own tag. See the [migration guide](docs/architecture/图数据加载内存预检.md#s3-已接入的入口).

### Python

```python
import tidegraph as tg

g = tg.import_csv(
    "edges.csv",
    src_col="from_id",
    dst_col="to_id",
    directed=False,
)
print(g.num_nodes, g.num_edges)

pr = g.pagerank()                   # engine="auto"
labels, q = g.leiden(resolution=1.0)
tris = g.triangles()

huge = tg.import_csv("100gb_edges.csv", mode="lazy", cache_dir="./cache")
sub = huge.subgraph(seeds=[42, 99], hops=2)
```

### Rust

```rust
use tidegraph::{self as tg, Engine};

let g = tg::import_csv(std::path::Path::new("edges.csv"), true, b',', false)?;
let pr = g.pagerank(0.85, 50, 1e-6)?;
let tris = g.triangles_on(Engine::Cpu)?;

let huge = tg::import_graphar(std::path::Path::new("./edges.graphar"), tg::LoadMode::Lazy)?;
let sub = huge.subgraph(&[42, 99], 2)?;
```

### Go

```go
ctx := context.Background()
g, err := tidegraph.ImportCSVWithOptions(ctx, "edges.csv", tidegraph.CSVEdgeOptions{
    HasHeader: true,
    SrcCol:    "from_id",
    DstCol:    "to_id",
})
if err != nil {
    log.Fatal(err)
}
defer g.Close()

scores, err := g.PageRank(ctx, 0.85, 50, 1e-6, tidegraph.EngineAuto)
labels, modularity, err := g.Leiden(ctx, 1.0, tidegraph.EngineAuto)
```

### C++20

```cpp
#include <tidegraph/tidegraph.hpp>

tidegraph::CsvEdgeOpts opts{};
opts.src_col = "from_id";
opts.dst_col = "to_id";

auto g = tidegraph::import_csv("edges.csv", opts);
auto pr = g.pagerank(0.85f);
auto [labels, q] = g.leiden(1.0f);
auto tris = g.triangles(TG_ENGINE_CPU);

std::span<const int64_t> indptr = g.as_indptr();
```
## What you get

### Ingestion and persistence

| Family | Functions | Behaviour |
| --- | --- | --- |
| `import_csv` / `import_graphar` / `import_ipc` | `preflight_import`, `import_csv`, Rust `import_csv_with` | The 0.6 development API defaults to `auto`. Use `full` for resident CSR or `lazy` for on-demand chunks. Rebuild the SDK and native library together. |
| `import_*` | `import_pg`, `import_edges`, `import_temporal_edges`, `import_arrow`, `import_csr` | Eager CSR in RAM. Supports named CSV columns, read-only PostgreSQL binary `COPY` queries (`--features postgres`), Arrow tables (`pyarrow`/`polars`/`duckdb`), and companion vertex tables/queries. |
| `export_*` | `export_csv`, `export_pg`, `export_node_scores_pg`, `export_node_labels_pg`, `export_graphar`, `export_ipc`, `export_html` | Pure serialization back to CSV, PostgreSQL binary `COPY FROM STDIN` tables (edges, float scores, or integer labels), chunked Parquet, Arrow IPC, or standalone `@cosmos.gl/graph` WebGL2 Nebula Atlas HTML. |
| `load_*` / `encode_*` | `load_features_csv(mode="auto")`, `load_features_parquet(mode="auto")`, `encode_features_slice`, `load_vectors`, `load_vectors_pg` | Sparse feature sets (IDF weighted) and dense vectors (including direct `pgvector` `vector`/`halfvec` and `float4[]` binary streaming). |
| `build_*` | `build_jaccard`, `build_minhash`, `build_cosine_knn` (`f32` / `f16`), `build_edges` (`@edge_kernel`) | Top-K similarity and programmable node-feature graphs with in-place heap pruning on CPU, physical GPU, and `tg-distributed`. |
| Dynamic & Temporal | `add_edges`, `add_temporal_edges`, `remove_edges`, `compact`, `compact_to_ipc`, `filter_time_window`, `*_roaring` | $O(1)$ incremental `DeltaOverlay` upserts/tombstones, zero-base-copy local `subgraph` traversal, single-pass streaming `compact_to_ipc` snapshots, temporal window slicing, and `RoaringBitmap` node-mask filtering. |

### Operators & Precision Contract (`OpPrecision`)

37 native CSR operators, available from all four SDKs, each explicitly tagged with its mathematical precision tier (`AnalyticsOp::precision()` / `KernelOp::precision()`):

- **Centrality**: `degree_centrality`, `eigenvector_centrality`, `katz_centrality`, `pagerank`,
  `ppr`, `implicit_ppr`, `hits`, `betweenness_centrality`, `closeness_centrality`,
  `harmonic_centrality`.
- **Traversal and paths**: `bfs`, `sssp`, `bellman_ford` (negative weights & negative-cycle detection, RAM + out-of-core), `astar`, `k_shortest_paths` (Reverse-Dijkstra guided Yen loopless Top-K).
- **Connectivity, cycles and structure**: `wcc`, `scc`, `toposort`, `find_cycle` (stack-safe directed & undirected witness), `mst`, `steiner_tree` (KMB `2(1 - 1/|L|)`-approx), `articulation_points`, `bridges`,
  `k_core`, `k_truss`, `triangles`, `clustering_coefficient`.
- **Flows, matching, coloring and link prediction**: `max_flow` (Dinic + min `s-t` cut), `max_weight_matching` (general-graph Edmonds Blossom), `greedy_coloring` (Welsh-Powell greedy upper bound), `link_prediction` (`CommonNeighbors`, `Jaccard`, `AdamicAdar`, `ResourceAllocation`).
- **Community**: `leiden` (modularity or CPM), `louvain`, `lpa`.
- **Statistical network modeling (ERGM)**: `ergm_fit` (`exact_mple`, Raftery Horvitz-Thompson Case-Control `sampled_mple`, and parallel multi-chain Tie-No-Tie `mcmc_mle` across 15 structural & covariate terms) and `ergm_simulate`.
- **Topology queries**: `degree`, `degrees`, `neighbors`, `has_edge`, `edge_weight`, `subgraph`,
  `context_subgraph`, `causal_subgraph`, `transpose`, `induced_subgraph`, `filter_edges`, `degree_histogram`.

| Precision Tier (`OpPrecision`) | Operators & Builders | Mathematical Guarantee |
| --- | --- | --- |
| **`Exact`** | `build_jaccard` (PPJoin), `degree_centrality`, `bfs`, `sssp`, `bellman_ford`, `astar`, `k_shortest_paths`, `wcc`, `scc`, `toposort`, `find_cycle`, `mst`, `articulation_points`, `bridges`, `k_core`, `k_truss`, `triangles`, `clustering_coefficient`, `max_flow`, `max_weight_matching`, `link_prediction`, `causal_subgraph` | 100% exact combinatorial or floating-point closed-form solution |
| **`IterativeConvergent`** | `pagerank`, `ppr`, `implicit_ppr`, `hits`, `eigenvector_centrality`, `katz_centrality`, `propagate` | Fixed-point / spectral iteration stopping at residual $\le$ `tol` (`iterations` & `residual_l1` reported) |
| **`ExactOrSampled`** | `betweenness_centrality`, `closeness_centrality`, `harmonic_centrality` (`k_samples`), `build_cosine_knn` (`f32` vs `f16`), `build_edges` (`block_all_pairs` vs candidate blocking) | Exact by default (`k_samples=None`, `f32`); opt-in $K$-pivot sampling ($O(1/\sqrt{K})$) or `f16` quantization |
| **`ApproximationBound`** | `steiner_tree` | General Steiner Tree is NP-hard; Kou-Markowsky-Berman guarantees cost $\le 2(1 - 1/|L|) \cdot \text{OPT}$ |
| **`Heuristic`** | `leiden`, `louvain`, `lpa`, `greedy_coloring` (upper bound $\ge \chi(G)$), `build_minhash` (64B DOPH sketch), `context_subgraph` ($\varepsilon$-push + greedy bridges) | Fast polynomial heuristic / randomized sketch for NP-hard objectives or bounded-budget GraphRAG |
| **`StatisticalEstimator`** | `ergm_fit`, `ergm_simulate` | Composite pseudolikelihood (`exact_mple`), Horvitz-Thompson IPW case-control (`sampled_mple`), or TNT Markov chain (`mcmc_mle`) |

Degrees, ego networks and edge lookups are `O(1)` or `O(log d)` on the sorted CSR; `subgraph` on a
disk-scanned graph reads only the chunks the seed frontier touches.

### Backends and the fail-fast contract

| Engine | Track |
| --- | --- |
| `auto` (default) | Cost-based local routing: CPU for small graphs, physical GPU for large ones, CPU for operators without a GPU kernel (never makes remote network calls) |
| `cpu`, `cpu_simd`, `cpu_roaring` | Pure CPU (`tg-kernels-cpu` / `tg-analytics-cpu`), never touches a driver |
| `gpu`, `cuda`, `wgpu` | Physical GPU only (`tg-kernels-gpu` / `tg-analytics-gpu`), including cooperative 64-thread workgroup super-hub shaders and out-of-core `DiskScanned` GPU streaming |
| `distributed` (or custom name) | In-process or Flight worker mesh (`connect_cluster` / `register_inproc_cluster`) |
| `graphscope` (or custom name) | External Alibaba GraphScope cluster attached in Python via `tg.backends.register_graphscope(session)` |

`auto` is the only mode allowed to pick CPU. An explicit `gpu`, `cuda`, `wgpu`, `distributed` or
`graphscope` request returns `BackendNotAvailable` / `BackendUnsupported` when the feature or cluster
is unavailable, no physical adapter exists (software rasterisers such as WARP and llvmpipe are
rejected), or the operator is not implemented on that backend. It never falls back silently.

The fourth priority level is the `TIDEGRAPH_ENGINE` environment variable, after per-call,
`use_engine` scope and `set_engine` global.

### Out-of-core and distributed

Loading mode controls initial residency. On CPU, PageRank streams edges and BFS reads frontier chunks. Leiden, SCC and ERGM require a full CSR. Implicit loading checks the shared budget and live host headroom. Insufficient capacity returns `BudgetExceeded`. Set `TIDEGRAPH_MAX_MATERIALIZE_BYTES` to add an optional per-conversion CSR limit in bytes. Zero forbids implicit loads. Exceeding this explicit limit returns `BackendUnsupported`. Allow separate capacity for algorithm workspaces and device memory. CSV, GraphAr and IPC default to `mode="auto"`. Use `mode="full"` to require full residency or `mode="lazy"` for on-demand reads. Keep IPC snapshots immutable while mounted.

- Distributed execution has two pluggable tracks with no unidirectional rings and no artificial
  token-bucket bandwidth throttling:
  1. **`tg-distributed` (`tidegraphd` / `python -m tidegraph worker`)**: starts in a single process
     co-hosting strongly-typed `TideGraphService` gRPC, persistent `Apache Arrow Flight`
     (`FlightService::do_exchange`) bidirectional streams, `/readyz`, and Prometheus `/metrics` on one HTTP/2 port.
     Client/tenant access uses `TIDEGRAPH_TOKEN` + scoped `tg_<id>_<secret>` API keys (`read`/`write`/`admin` + space globs)
     or `TIDEGRAPH_READONLY_TOKEN`, isolated from internal worker communication (`TIDEGRAPH_JOIN_TOKEN`).
     To run PageRank, PPR, Katz, HITS or eigenvector centrality across processes, set `TIDEGRAPH_WORKER_PEERS`
     on each worker to the comma-separated trusted IP endpoints used by the controller
     (for example `10.0.0.1:7687,10.0.0.2:7687`). Each worker must be able to reach its peers.
     Without this setting, direct pull is limited to live loopback listeners in the same process.
     Upgrade the controller and all workers together. Pull protocol v3 splits boundary values,
     PPR initialization, checkpoints and results into pages of up to 65,536 scores.
     Older checkpoints remain on disk and are ignored. Workers keep their local scores in RAM.
     The controller still needs room for the final result. HITS has no checkpoint support.
     Set `--max-flight-bytes` or `TIDEGRAPH_MAX_FLIGHT_BYTES` on each server to cap application
     payloads shared across worker exchanges (default 512 MiB). The limit excludes socket and codec buffers.
     The controller sends one disk partition at a time by default. To read immutable GraphAr
     or IPC snapshots on each worker, set `shared_root` on the controller and
     `TIDEGRAPH_WORKER_SHARED_ROOT` on each worker. Roots can differ. The relative key and
     snapshot must match. Access or snapshot errors stop the job. Authorize individual
     GraphAr object URIs in the JSON array `TIDEGRAPH_WORKER_GRAPHAR_URIS`.
     Use `--max-host-bytes` for tracked allocations (80% usable) and `--max-scratch-bytes`
     for local spill space. Under pressure, workers save idle Top-K candidates in
     `TIDEGRAPH_WORKER_SCRATCH_DIR` under the data root. Monitor worker RSS separately.
     For shared Top-K output, configure `TIDEGRAPH_WORKER_OUTPUT_ROOT` separately on each worker
     and request a new directory directly under the controller's `shared_root`. Workers write
     GraphAr chunks and return receipts. Upgrade the controller and workers together.
     See [partition transport and memory limits](docs/architecture/统一存储与分布式数据交换.md#共享挂载与分片下发).
  2. **`GraphScope` (`tidegraph.backends.graphscope`)**: attaches a live `graphscope.Session` to
     `BackendRegistry` and hands off topology via in-memory DataFrames or `Apache GraphAr` Parquet
     chunks without temporary CSV files.

## Performance (by Execution Track)

The [0.6.0 technical report](docs/benchmarks/0.6.0/report.en.pdf) covers 70 experiments on a
Windows workstation with an AMD Ryzen 7 H 255 and Radeon 780M. Measurements use
[engine commit 2f1a6d4](https://github.com/xy200303/TideGraph/tree/2f1a6d41a78cc5bb2bdab9ef9c5838aad4d170ee).
[Data and reproduction instructions](docs/benchmarks/0.6.0/README.md) · [中文报告](docs/benchmarks/0.6.0/report.pdf)

### When does loading pay off?

On the 100-million-arc graph, loading the graph and running one hop query took **15.10 s with TideGraph** and **7.56 s with SciPy**. Reusing the graph saves about 4.54 s per additional query with TideGraph relative to SciPy. For the same source, the estimated cumulative times cross on the third query.

| Total time including loading | 1 query | 3 queries | 10 queries |
| --- | ---: | ---: | ---: |
| TideGraph | 15.10 s | **17.00 s** | **23.62 s** |
| SciPy | **7.56 s** | 18.53 s | 56.92 s |

The estimates add the measured load and first call to the warm median for each subsequent call. The chart shows warm timings on three graph sizes. The vertical axes use a log scale.

![Single-thread CPU time for hop distances, weighted shortest paths, WCC and SCC at 1M, 10M and 100M arcs](docs/benchmarks/0.6.0/figures/resources_scale.svg)

### Eight operations on the Facebook network

The undirected graph has 4,039 vertices and 88,234 edges. Each row shows the median of five timed rounds after one warmup, with the library order shuffled each round. A dash means the comparison was not measured.

| Task (ms) | TideGraph | igraph | NetworKit | rustworkx | SciPy | NetworkX |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Degree centrality | **0.121** | 0.341 | — | 1.455 | — | 1.453 |
| Core numbers | **1.708** | 2.335 | 2.596 | 22.304 | — | 134.234 |
| Triangles per vertex | **30.618** | 1013.943 | — | — | — | 487.354 |
| Local clustering | 33.423 | **24.145** | 134.968 | — | — | 3027.553 |
| Articulation points | **1.393** | 3.822 | — | 4.417 | — | 88.970 |
| Bridges | **1.701** | 5.613 | — | 4.276 | — | 700.656 |
| Minimum spanning forest | 26.306 | **9.008** | — | 9.548 | 17.170 | 394.996 |
| PageRank | **23.987** | 25.049 | 37.002 | — | — | 323.062 |

For core numbers, TideGraph took 1.71 ms against 22.30 ms for rustworkx. For minimum spanning forests, rustworkx took 9.55 ms against 26.31 ms for TideGraph. The triangle row includes listing and counting triples in igraph. TideGraph returns per-vertex counts directly.

[Distance queries on five public networks](docs/benchmarks/0.6.0/figures/resources_paths.svg) · [Timed samples and result checks](docs/benchmarks/0.6.0/resources.json)

### CPU, GPU and local Flight workers

| Task | Faster path | Other path |
| --- | ---: | ---: |
| Resident SSSP, 100K vertices and 999,945 arcs | GPU **30.93 ms** | CPU 44.58 ms |
| Resident PageRank, same graph | CPU **17.69 ms** | GPU 24.94 ms |
| PageRank with three Flight workers on one host | Shared GraphAr reads **245.43 ms** | Shipped partitions 610.73 ms |

## Accuracy (by Execution Track)

- Five libraries agreed on distances and component assignments across five public networks.
- CPU and GPU BFS matched the reference on all 3,200 vertices of the validation graph.
- Both Flight data paths matched resident CPU PageRank within a maximum absolute error of 5.82 × 10⁻¹¹. Recovery across two independent hosts remains [unverified](https://github.com/xy200303/TideGraph/issues/19).

## SDKs

| | Rust | Python | C ABI | C++ | Go |
| --- | --- | --- | --- | --- | --- |
| Operators | 37 | 37 | 37 | 37 | 37 |
| Errors | `tidegraph::Error` | `TideGraphError` + 5 subclasses | `TgStatus` | `tidegraph::Error` (holds `TgStatus`) | `*StatusError` |
| Bulk transfer | zero-copy `&[f32]` | zero-copy `BufferView` (`__dlpack__`, `__array_interface__`, `__arrow_c_array__`), `import_arrow`, `to_scipy_csr`, `to_pyg_data` | Arrow C Data Interface, `Tg*Buffer` | `std::span` views | CUDA-free copies into Go slices |
| Long calls | native | release the GIL | native | native | native |
| Handles | `Drop` | `Drop` | `tg_*_free` | move-only RAII | `Close()` plus finalizer |

Every failed call carries a typed status; nothing is stringly-typed except the message. The C ABI
declares 143 functions, and `scripts/check_abi.py` keeps the header, the Rust exports and the Go copy
in step.

## Repository layout

```text
TideGraph/
├── Cargo.toml                  # workspace, strict clippy gates, CPU-only default-members
├── include/tidegraph.h         # C99 ABI, 143 functions, checked against tg-ffi
├── crates/
│   ├── tidegraph/              # public Rust facade (use tidegraph as tg)
│   ├── model/                  # GraphView, Fragment, BackingKind, type-erased BackendCache
│   ├── backend/                # AnalyticsPlugin, KernelPlugin, BackendRegistry, open Engine
│   ├── core/                   # 64B CSR, SnapshotSpace MVCC, Context/CausalSubgraph, PG/GraphAr/IPC
│   ├── kernels-cpu/            # PPJoin Jaccard, DOPH MinHash, pulp tiled cosine GEMM
│   ├── kernels-gpu/            # isolated GPU construction kernels (cudarc PTX + wgpu WGSL)
│   ├── analytics-cpu/          # 37 native CSR operators, centrality, Blossom, Dinic, ERGM, Leiden/Louvain/LPA
│   ├── analytics-gpu/          # isolated GPU analytics (hub-cooperative WGSL + out-of-core stream)
│   ├── runtime/                # dual-state Graph handle, 4-level Engine routing, checkpoints
│   ├── distributed/            # Arrow Flight DoExchange P2P mesh, 2-stage shuffle, coarsened Leiden
│   ├── server/                 # tidegraphd single-port TideGraphService gRPC + Arrow Flight + /readyz
│   └── ffi/                    # extern "C" layer, libtidegraph_ffi
├── sdks/
│   ├── python/                 # PyO3 + maturin, PEP 517 src layout, GraphScope backend bridge
│   ├── go/                     # cgo binding + pure-Go cluster client (CGO_ENABLED=0)
│   └── cpp/                    # C++20 header wrapper + CMake package
├── scripts/                    # version and ABI contract checks
├── tests/                      # cross-backend parity, C ABI smoke tests
├── docs/benchmarks/            # LaTeX report and vector figures
└── website/                    # Fumapress bilingual documentation site & full-text search
```

Dependencies point one way: `tidegraph / tg-server / tg-ffi` → `tg-distributed` → `tg-runtime` →
`tg-analytics-{cpu,gpu}` → `tg-kernels-{cpu,gpu}` → `tg-backend` → `tg-model` → `tg-core`.

## Development

Use English for commits, pull requests, issues, comments and reviews. Follow the [commit guidelines](AGENTS.md#4-quality-gates-and-documentation-standards) for all commit subjects, including merges and squashes. For example, use `docs(readme): add cross-library benchmarks`.

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked            # 8 parity + 2 C ABI smoke tests

python scripts/check_versions.py           # every version string matches Cargo.toml
python scripts/check_abi.py                # header, ffi exports and the Go copy agree

(cd sdks/go && go test -race ./...)        # remote client
(cd sdks/python && maturin build --locked && pytest)
cmake -S sdks/cpp -B build/cpp && cmake --build build/cpp && ctest --test-dir build/cpp
```

Both lock files are committed and every build passes `--locked`, so a wheel or a release binary is
the same dependency set on every run.

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option.
