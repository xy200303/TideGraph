<div align="center">
  <img src="https://raw.githubusercontent.com/xy200303/TideGraph/main/assets/logo.svg" width="72" height="72" alt="TideGraph logo" />
  <h1>TideGraph</h1>
  <p><strong>All-scale graph computing and information mining engine.</strong></p>
  <p>
    One <code>Graph</code> type for a 6-node toy and a 10-billion-edge archive. Load CSV, PostgreSQL (<code>COPY</code> &amp; <code>pgvector</code>), GraphAr or Arrow IPC,<br />
    run 38 native CSR operators (including native ERGM inference &amp; GOF diagnostics) or custom edge/message kernels on CPU or GPU, and reach the same engine from Rust, Python, C/C++ and Go.
  </p>

  <p>
    <a href="https://tg.xyun.dev"><img src="https://img.shields.io/badge/website-tg.xyun.dev-0a0a0a?style=flat-square" alt="Website" /></a>
    <a href="https://github.com/xy200303/TideGraph/releases"><img src="https://img.shields.io/badge/release-v0.5.7-18181b?style=flat-square" alt="Release v0.5.7" /></a>
    <a href="https://pypi.org/project/tidegraph/"><img src="https://img.shields.io/badge/PyPI-tidegraph-18181b?style=flat-square" alt="PyPI" /></a>
    <img src="https://img.shields.io/badge/Core-Rust_%2B_C99_ABI-18181b?style=flat-square" alt="Rust + C99 ABI" />
    <img src="https://img.shields.io/badge/GPU-CUDA_PTX_%7C_Vulkan_%7C_DX12_%7C_Metal-27272a?style=flat-square" alt="CUDA PTX | Vulkan | DX12 | Metal" />
    <img src="https://img.shields.io/badge/Platform-Windows_%7C_macOS_%7C_Linux-3f3f46?style=flat-square" alt="Windows | macOS | Linux" />
    <img src="https://img.shields.io/badge/License-Apache--2.0_%2F_MIT-52525b?style=flat-square" alt="Apache-2.0 / MIT" />
  </p>

  <p>
    <a href="https://tg.xyun.dev/overview/quickstart/">Quickstart</a> ·
    <a href="https://tg.xyun.dev/storage/loading-graphs/">Loading graphs</a> ·
    <a href="https://tg.xyun.dev/operators/algorithms/">Algorithms</a> ·
    <a href="https://tg.xyun.dev/en/operators/ergm/">ERGM</a> ·
    <a href="https://tg.xyun.dev/evaluation/benchmarks/">Benchmarks</a> ·
    <a href="docs/benchmarks/report/tidegraph_benchmark_report.pdf">Technical report</a> ·
    <a href="CHANGELOG.md">Changelog</a>
  </p>

  <p><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a></p>
</div>

---

> **Pluggable backends, single-port `TideGraphService` gRPC + `Apache Arrow Flight`, PostgreSQL binary `COPY` + `pgvector`, native ERGM statistical inference & GOF diagnostics, `ContextSubgraph` & `CausalSubgraph`, `RoaringBitmap` masks, `redb` MVCC metadata, `object_store` GraphAr & 144-symbol C ABI** — CPU (`tg-kernels-cpu`, `tg-analytics-cpu` with 38 native CSR operators and zero external algorithm dependencies), physical GPU
> (`tg-kernels-gpu`, `tg-analytics-gpu`, 17 GPU operators including exact PPJoin `build_jaccard`, `f16`
> Cosine KNN, `triangles`, `k_core`, `lpa`, plus custom `@edge_kernel` construction and `propagate`), GraphScope (`tg.backends.register_graphscope`), and the
> Arrow Flight `tg-distributed` worker mesh (`tidegraphd --listen` / `python -m tidegraph worker`) plug into one
> dynamic `BackendRegistry`. Supports zero-`libpq` PostgreSQL binary `COPY` streaming (`import_pg`, `preflight_pg`, `load_vectors_pg` for `pgvector`/`halfvec`/`float4[]`, and `export_pg` result writeback), Read-Your-Writes multi-tenant MVCC graph spaces (`space.head_seq` + `min_required_seq`, lock-free `ArcSwap` micro-CSR snapshots & `mmap` hibernation), bounded GraphRAG `ContextSubgraph` & monotonic temporal `CausalSubgraph`, direct S3/OSS/COS `object_store` `GraphAr` loading (`import_graphar_uri`), portable 32-bit `RoaringBitmap` zero-copy masked graph analytics (`*_roaring`), embedded pure-Rust `redb` MVCC vertex dictionaries & sequence watermarks (`LocalMetaStore` / `MetaStore`), co-hosted `TideGraphService` gRPC + `Apache Arrow Flight` + `/readyz` on one port (`tidegraphd --listen` + Go `CGO_ENABLED=0` `Dial`), programmable node-feature edge construction (`build_edges` / `build_from_kernel`),
> synchronous custom message passing (`Graph.propagate`), zero-edge factorized virtual graphs (`ImplicitGraph`),
> $O(1)$ incremental `DeltaOverlay` mutations with zero-base-copy local `subgraph` and streaming `compact_to_ipc`, temporal window slicing,
> Python zero-copy `__dlpack__` / `__arrow_c_stream__` / `__array_interface__`
> views, and pure zero-compute `@cosmos.gl/graph` (WebGL2 GPU Nebula Atlas) interactive HTML export (`export_html`, `to_cosmograph`). See the [changelog](CHANGELOG.md).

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
| **`N × N` dense matrix OOM & RAM ceiling** (`NetworkX`, `SciPy`, `scikit-learn`) | Building Top-32 neighbors on 20K nodes materializes a `3.03 GB` matrix; graphs larger than RAM crash immediately | **`build_*` fuses scoring + thresholding + Top-K min-heap in registers** (`1.22 MB` peak RAM, **188.9× faster**); **`mode="lazy"` keeps chunked graphs on disk** and reads only touched chunks for local `k`-hop subgraphs. |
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
| Rust | `tidegraph = { git = "https://github.com/xy200303/TideGraph", tag = "v0.5.7" }` | Optional Cargo features: `gpu`, `postgres`, `redb`, `object-store`, `flight`. Not on crates.io yet. |
| Go | `go get github.com/xy200303/TideGraph/sdks/go@v0.5.7` | Default `CGO_ENABLED=0` includes `Dial` (shared-connection `TideGraphService` gRPC + Apache Arrow Flight) & `EncodeRoaring`; in-process mode adds `-tags tidegraph_cgo` and `libtidegraph_ffi`. |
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

Measured on one workstation: AMD Ryzen 7 H 255 (8C/16T, Zen 4 AVX-512), Radeon 780M (RDNA 3, `wgpu`),
48 GB DDR5, Windows x64, `rustc 1.98 --release`. Full 30-page track-organized & adversarial robustness report:
[`docs/benchmarks/report/tidegraph_benchmark_report.pdf`](docs/benchmarks/report/tidegraph_benchmark_report.pdf).

| Track | Workload | TideGraph | Baseline | Result |
| --- | --- | ---: | ---: | --- |
| **CPU** | `import_csv`, 100K nodes / 1M edges | 476 ms | NetworkX 6,493 ms | **13.7× faster, >36× less RAM** (`8.77 MB` CSR) |
| **CPU** | Power-law Jaccard, 20K nodes / 200M pairs | 85.5 ms | SciPy `B@B.T` 16,157 ms | **188.9× faster, 2,485× less peak RAM** (`1.22 MB` vs `3.03 GB`) |
| **CPU** | Cosine KNN, 20K × 256, Top-32 | 1,786 ms | scikit-learn 9,269 ms | **5.2× faster, 1,234× less RAM** |
| **CPU** | Curved `GWESP` ERGM (`ergm_fit`), 100K nodes / 5B dyads | 1,688 ms | Dense GLM matrix `223.5 GiB` OOM | **6,803× less RAM (`33.6 MB`)**; `2.27M` TNT proposals/s; `12.7×` faster than full MPLE@2K |
| **CPU** | HITS / PageRank / BFS / Leiden, 100K / 1M | 92.6 / 11.9 / 3.82 / 986 ms | C igraph 3,526 / 212 / 61 / 7,341 ms | **38.1× / 17.8× / 16.0× / 7.4× faster** |
| **CPU** | Same-process native CSR vs `rustworkx-core 0.18` / `petgraph 0.8` (17 ops) | `k_core` 16.0 / `steiner` 46.7 / `bf` 91.5 ms | `rx` 358.6 / 417.3 / 500.5 ms | **All 17 faster (`1.10×–22.46×`)**; zero runtime `rustworkx` dependency |
| **GPU** | SSSP / HITS / BFS (`wgpu` VRAM hot), 100K / 1M | 32.8 / 445.6 / 7.84 ms | C igraph 288 / 3,526 / 61.2 ms | **8.8× / 7.9× / 7.8× faster** (`4.24×` hot cache gain) |
| **GPU** | 64B MinHash (`wgpu`), 40K nodes / 800M pairs | 1,327 ms | 16T CPU SIMD 3,063 ms | **2.31× faster**; OOC GPU PageRank beats OOC CPU by **1.26×** |
| **Distributed** | `tidegraphd` Arrow Flight mesh (2–8 partitions), 100K | `1/P` shard RAM (`1.10 MB`@P=8) | Full-vector broadcast / C igraph | **−40% boundary traffic**; **2.6–3.5× less wire bytes** via direct `GraphAr`; 4-worker Cosine KNN **1.24× faster than 1-node** |

## Accuracy (by Execution Track)

| Track | Scope | Oracle | Result |
| --- | --- | --- | --- |
| **CPU** | 37 native CSR ops (spectral, discrete, Blossom, Dinic, K-Truss, Yen, ERGM) | `numpy.linalg.solve` (`float64`), `rustworkx-core`, NetworkX, C igraph, $2^{10}$-graph exact ERGM partition function | `L∞ ≤ 8.66e-8 < ε_f32`, **100% Top-100 recall**; 220 Blossom, 100 Dinic, 60 K-Truss, 35 Yen DFS, 15-term ERGM MPLE (`L∞ ≤ 2.29e-14`) & $2^{10}$-graph MCMLE (`Δθ = 0.0294`) verified |
| **GPU** | All 10 GPU operators (VRAM cached & OOC GPU) | `float64` closed form, SciPy, CPU reference | `L∞ ≤ 1.10e-7`, **100% Top-100 recall**; `BFS 3200/3200`, `WCC ARI = 1.0`, `Cosine F1 = 100%`, `MinHash` 100% bitwise equal to CPU |
| **Distributed** | All 17 sharded operators (`tidegraphd` 3-worker Arrow Flight) | `float64` closed form & single-node CPU | **0.0 divergence** on all 3 `build_*`, `Katz`, `HITS`, `K-Core`, `LPA (ΔQ = 0)`, `Triangles 727/727`, direct `GraphAr` load, and **checkpoint interruption/resume (`Δ = 0.0`)** |

CPU, `wgpu` and the out-of-core stream are checked against each other in `tests/parity/`; the
Python, Go and C++ suites assert the same canonical numbers for one fixture.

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
