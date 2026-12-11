<div align="center">
  <img src="https://raw.githubusercontent.com/xy200303/TideGraph/main/assets/logo.svg" width="76" height="76" alt="TideGraph Logo" />
  <h1>TideGraph</h1>
  <p><strong>A general-purpose, all-scale graph computing and information mining engine.</strong></p>
  <p>
    Load small or medium graphs from <code>.csv</code> edge lists in one line with zero <code>Context</code> boilerplate, mount billion-edge<br />
    archives in <code>&lt; 1 MB</code> RAM via <code>scan_*</code> out-of-core streaming, and accelerate across multi-vendor GPUs or rate-limited Flight rings.
  </p>

  <p>
    <a href="https://tg.xyun.dev"><img src="https://img.shields.io/badge/Website-tg.xyun.dev-0a0a0a?style=flat-square" alt="Website tg.xyun.dev" /></a>
    <a href="https://github.com/xy200303/TideGraph/releases"><img src="https://img.shields.io/badge/release-v0.3.0-18181b?style=flat-square" alt="Release v0.3.0" /></a>
    <a href="include/tidegraph.h"><img src="https://img.shields.io/badge/Core-Rust_%2B_C99_ABI-18181b?style=flat-square" alt="Rust + C99 ABI" /></a>
    <a href="#heterogeneous-gpu--explicit-fail-fast-contract"><img src="https://img.shields.io/badge/GPU-CUDA_PTX_%7C_Vulkan_%7C_DX12_%7C_Metal-27272a?style=flat-square" alt="CUDA PTX | Vulkan | DX12 | Metal" /></a>
    <a href="#multi-language-sdks"><img src="https://img.shields.io/badge/SDK-Rust_%7C_Python_%7C_Go_%7C_C%2B%2B20-0a0a0a?style=flat-square" alt="Rust | Python | Go | C++20 SDK" /></a>
    <img src="https://img.shields.io/badge/Platform-Win_%7C_macOS_%7C_Linux-3f3f46?style=flat-square" alt="Windows | macOS | Linux" />
    <img src="https://img.shields.io/badge/License-Apache--2.0_%2F_MIT-52525b?style=flat-square" alt="Apache-2.0 / MIT" />
  </p>

  <p>
    <a href="https://tg.xyun.dev">Website</a> ·
    <a href="https://tg.xyun.dev/guide/quickstart/">Quickstart</a> ·
    <a href="https://tg.xyun.dev/guide/loading-graphs/">Graph Ingestion</a> ·
    <a href="https://tg.xyun.dev/guide/algorithms/">Algorithms</a> ·
    <a href="https://tg.xyun.dev/architecture/benchmarks/">Benchmarks</a> ·
    <a href="docs/benchmarks/tidegraph_benchmark_report.pdf">Technical Report (PDF)</a> ·
    <a href="https://tg.xyun.dev/sdk/rust/">SDK Docs</a> ·
    <a href="https://tg.xyun.dev/llms.txt">llms.txt</a> ·
    <a href="https://tg.xyun.dev/SKILL.md">SKILL.md</a> ·
    <a href="CHANGELOG.md">Changelog</a>
  </p>

  <p>
    <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
  </p>
</div>

---

## Sub-Second Live Benchmark (200M Power-Law Pairs)

<div align="center">
  <img src="https://raw.githubusercontent.com/xy200303/TideGraph/main/assets/benchmark-banner.svg" width="100%" alt="TideGraph Power-Law Graph Construction & Mining Benchmark" />
</div>

> Reproducible locally via `cargo run --release --bin graph_mining_bench` (measured on Windows x64 `rustc 1.98 --release`: 20,000 nodes, 199,990,000 unordered candidate pairs, 5 super-hub features injected into 80% of nodes, 200 planted communities, `top_k = 32`, `threshold_tau = 0.35` — **176.5× faster and 2,485× lower peak intermediate memory** than `SciPy 1.17` sparse GEMM; see full multi-library tables below).

---

## Why TideGraph?

Lightweight in-memory graph libraries (`NetworkX`, `petgraph`) are ergonomic on small CSV graphs but trigger OOM on tens of millions of edges; distributed frameworks (`Spark GraphX`) impose JVM overhead and saturate shared cluster switches during All-to-All Shuffle on power-law data.

TideGraph (**TI**led **D**istributed **E**ngine for Complex **Graph**s) unifies both scales under a single `Graph` type:

1. **Zero `Context`, Zero Manual `.to_gpu()`, Dual-State Unified `Graph`**
   `import_*` loads graphs into memory with a hidden `OnceLock` VRAM CSR cache so consecutive GPU calls (`pagerank` $\rightarrow$ `bfs` $\rightarrow$ `wcc`) incur **0 bytes of repeated PCIe transfer**, while CPU-only ops (`leiden`, `scc`) read host memory directly. `scan_*` mounts billion-edge **Apache GraphAr** or **Arrow IPC** directories in **`< 1 MB` RAM**, streaming chunks through a 2-slot Ping-Pong sliding window or extracting local $k$-hop neighborhoods on demand (`g.subgraph(seeds, hops)`).
2. **Three Built-In Graph Construction Kernels (`build_*`)**
   Construct Top-$K$ similarity networks straight from sparse feature sets or dense embeddings: lossless rarity-prefix filtered Jaccard (`build_jaccard`), 64-byte DOPH 4-bit CPU/GPU MinHash (`build_minhash`), and `pulp` AVX-512/NEON + GPU Tiled GEMM Cosine KNN (`build_cosine_knn`).
3. **Complete Routine Topology, 7-Centrality & Graph Mining Suite**
   Instant $O(1)$ / $O(\log d_u)$ binary-search edge queries, full 7-centrality suite (`degree`, `eigenvector`, `katz`, `pagerank`/`ppr`/`implicit_ppr`, `hits`, exact `rustworkx-core` Brandes & $K$-sample `betweenness`, disconnected-safe `closeness` & `harmonic`), Beamer Direction-Optimizing `bfs`, `Delta-Stepping` + `Dijkstra` `sssp`, `astar`, `wcc`, stack-safe `scc`, `toposort`, `mst`, `articulation_points` & `bridges`, `leiden` (`Modularity` & `CPM`), `louvain`, `lpa`, `k_core`, and Degree-Ordered DAG `triangles`.
4. **Network-Safe Distributed Ring (`tidegraphd`)**
   Multi-node workers stream compressed shards around a **unidirectional Arrow Flight ring** paced by a **`governor` token-bucket bandwidth limiter (`max_net_bw_bps`)**, eliminating All-to-All Shuffle storms.

---

## Three Clear Ingestion & Construction Paths

| Path | Verb Family | Memory & Execution Semantics |
| --- | --- | --- |
| **1. Eager In-Memory Graph** | `import_csv`, `import_csv_with`, `import_edges`, `import_csr`, `import_graphar`, `import_ipc_mmap` | SIMD `csv::ByteRecord` zero-row-alloc parsing (with explicit `src_col`/`dst_col`/`weight_col` & separate `nodes.csv` `node_col`) & 64B-aligned CSR in RAM + lazy VRAM cache. |
| **2. Out-of-Core On-Demand Graph** | `scan_csv`, `scan_graphar`, `scan_ipc`, `scan_features_csv` | `< 1 MB` initial RAM; 2-pass bounded-RAM external bucket-sorting for large CSVs, 2-slot Ping-Pong chunk streaming, and $O(1)$ chunk-indexed `subgraph(seeds, hops)`. |
| **3. Computational Graph Build** | `load_features_*` / `load_vectors` $\rightarrow$ `build_jaccard`, `build_minhash`, `build_cosine_knn` | Fused similarity evaluation + in-place Top-$K$ min-heap pruning without materializing $O(N^2)$ dense matrices. |

---

## 60-Second Quickstart

```bash
# Install prebuilt Python wheel (Python 3.10+, zero Rust compiler required; includes CPU SIMD + wgpu + dynamic CUDA PTX)
pip install tidegraph

# Or run the full Rust workspace parity suite from source
cargo test --workspace

# Run the 20,000-node power-law co-occurrence, Leiden & DAG Triangle benchmark
cargo run --release --bin graph_mining_bench
```

---

## Multi-Language SDKs

### Python SDK (`pip install tidegraph` · `sdks/python`)

```python
import tidegraph as tg

# 1. Small/Medium Graph: Zero Context, Zero manual .to_gpu(), explicit column names & companion nodes.csv
g = tg.import_csv(
    "edges.csv",
    src_col="from_id",
    dst_col="to_id",
    weight_col="weight",
    nodes_csv="nodes.csv",
    node_col="node_id",
    directed=False,
)
print(g.num_nodes, g.num_edges, g.density)
pr = g.pagerank(alpha=0.85)                     # engine="auto": caches VRAM CSR on medium/large graphs
betw = g.betweenness_centrality(k_samples=256)  # None runs exact Brandes; int runs K-pivot approximation
tris = g.triangles()                            # Total triangles, per-node counts & clustering coefficient
labels, q = g.leiden(resolution=1.0)            # CPU-only exact refinement -> reads host CSR seamlessly

# Force 100% pure CPU (single call, scoped block, global tg.set_engine("cpu"), or TIDEGRAPH_ENGINE=cpu)
with tg.use_engine("cpu"):
    wcc = g.wcc()

# 2. Billion-Edge Out-of-Core Graph (< 1 MB initial RAM, works directly on large CSVs or GraphAr!)
huge = tg.scan_csv("100gb_edges.csv", src_col="src", dst_col="dst", cache_dir="./edge_cache")
pr_huge = huge.pagerank()                       # 2-slot Ping-Pong sliding window over disk chunks
sub = huge.subgraph(seeds=[42, 99], hops=2)     # Reads ONLY the disk chunks touched by the 2-hop frontier!

# 3. Build New Graphs from Sparse Features (eager or out-of-core sharded CSV/Parquet) or Dense Embeddings
feats = tg.scan_features_csv("docs.csv", node_col="doc_id", features_col="entities")
sim_g = feats.build_jaccard(top_k=32, threshold_tau=0.30, out_dir="./sim.graphar", return_disk_scanned=True)

vecs = tg.load_vectors(embeddings_f32, dim=768)
knn_g = vecs.build_cosine_knn(top_k=32, threshold_tau=0.45)
```

### Rust Native API (`crates/tidegraph`)

```rust
use std::path::Path;
use tidegraph::{self as tg, BuildOpts, Engine};

let g = tg::import_csv(Path::new("edges.csv"), true, b',', false)?;
let pr = g.pagerank(0.85, 50, 1e-6)?;
let cores = g.k_core()?;
let tris = g.triangles_on(Engine::Cpu)?;
let leiden = g.leiden(1.0)?;

// Out-of-Core < 1 MB disk-chunked graph
let huge = tg::scan_graphar(Path::new("./10b_edges.graphar"))?;
let sub = huge.subgraph(&[42], 2)?;
let scc = sub.scc()?;

// Build from sparse features
let feats = tg::load_features_csv(Path::new("features.csv"), true, b',', '|', true)?;
let sim = feats.build_jaccard(&BuildOpts::new(32, 0.30))?;
```

### Go SDK (`sdks/go`, Pure-Go `CGO_ENABLED=0` Ring Client & `cgo` Local Binding)

```sh
go get github.com/xy200303/TideGraph/sdks/go@latest   # tags: sdks/go/vX.Y.Z
```

```go
package main

import (
	"context"
	"log"

	tidegraph "github.com/xy200303/TideGraph/sdks/go"
)

func main() {
	ring, err := tidegraph.DialRing(tidegraph.RingConfig{
		Peers:       []string{"flight://192.168.1.10:9000", "flight://192.168.1.11:9000"},
		LocalRank:   0,
		MaxNetBwBps: 150 * 1024 * 1024,
	})
	if err != nil {
		log.Fatal(err)
	}
	defer ring.Close()

	if err := ring.PingPeers(context.Background(), 2000); err != nil {
		log.Fatal(err)
	}
}
```

### C++20 SDK (`sdks/cpp`, CMake package)

```cmake
find_package(tidegraph 0.2 REQUIRED)
target_link_libraries(my_app PRIVATE tidegraph::tidegraph)
```

```cpp
#include <tidegraph/tidegraph.hpp>

auto g = tidegraph::import_csv("edges.csv", /*has_header=*/true, ',', /*directed=*/false);
auto pr = g.pagerank(0.85f);
auto [labels, modularity] = g.leiden(1.0f);
auto tris = g.triangles(TG_ENGINE_CPU);

// O(1) zero-copy std::span views over 64-byte aligned CSR buffers
std::span<const int64_t> indptr = g.as_indptr();
std::span<const uint32_t> indices = g.as_indices();
```

---

## Heterogeneous GPU & Explicit Fail-Fast Contract

- **Four-Level `Engine` Priority**: `single-call argument > use_engine scope > set_engine global > TIDEGRAPH_ENGINE env > Auto`.
- **Dual Native GPU Tracks (`--features gpu`)**:
  1. **`CUDA PTX / cudarc`**: Dynamically loads `nvcuda.dll` / `libcuda.so` at runtime (zero compile-time `nvcc` required) for native NVIDIA hardware execution.
  2. **`wgpu` (`Vulkan / DirectX 12 / Apple Metal`)**: Lock-free Pull SpMV and register Top-$K$ compute shaders across AMD, Intel, and Apple Silicon GPUs.
- **Zero Silent GPU Fallback**: Only `Engine::Auto` may fall back to CPU. Whenever `Engine::Gpu` (`"gpu"`, `"cuda"`, `"wgpu"`) is explicitly requested, missing `--features gpu`, CPU software emulators (`WARP` / `llvmpipe`), or CPU-only exact algorithms (`build_jaccard`, `leiden`, `scc`) immediately return a typed error (`BackendNotAvailable` / `BackendUnsupported`).

---

## Multi-Library Performance & Numerical Accuracy Technical Report (`v0.2.0`)

All throughput and numerical accuracy measurements were collected sequentially on a single workstation (**AMD Ryzen 7 H 255** 8C/16T Zen 4 AVX-512, **AMD Radeon 780M** RDNA 3 physical GPU via `wgpu 23.0` DX12/Vulkan, **48 GB DDR5**, Windows x64 with default `1 MiB` thread stack, `rustc 1.98 --release`, CPython `3.11.0`) over identical deterministic on-disk datasets.

- **Full 19-Page Performance & Numerical Accuracy Technical Report**: [`docs/benchmarks/tidegraph_benchmark_report.pdf`](docs/benchmarks/tidegraph_benchmark_report.pdf) ([LaTeX `.tex` source](docs/benchmarks/tidegraph_benchmark_report.tex))
- **Raw Measured Performance & Accuracy JSONs**: [`benchmarks/results/latest_benchmark_results.json`](benchmarks/results/latest_benchmark_results.json) · [`benchmarks/results/latest_accuracy_results.json`](benchmarks/results/latest_accuracy_results.json)
- **Reproduction & 13-Chart Vector Plot Generators**: [`benchmarks/competitor_bench.{rs,py}`](benchmarks/competitor_bench.rs) · [`benchmarks/accuracy_eval.{rs,py}`](benchmarks/accuracy_eval.rs) · [`benchmarks/make_figs_report.py`](benchmarks/make_figs_report.py) · [`benchmarks/make_figs_accuracy.py`](benchmarks/make_figs_accuracy.py)

<div align="center">
  <img src="https://raw.githubusercontent.com/xy200303/TideGraph/main/docs/benchmarks/figures/fig1_headline_speedup.svg" width="96%" alt="TideGraph v0.2.0 Speedup over C, Rust, and BLAS Baselines" />
</div>

### 1. Graph Ingestion Latency & Topology Memory (`Suite W1`: 100K Nodes / 999,945 Directed Edges)

| Engine & Loader Entrypoint | Median Latency | Min / Max | Resident Topology RAM | Mechanism & Measured Comparison |
| --- | ---: | ---: | ---: | --- |
| **TideGraph** `scan_graphar` (lazy out-of-core) | **0.47 ms** | 0.35 / 1.03 ms | **0.02 MB** (`~20 KB`) | **94× faster startup** than eager load; reads chunk offset catalog only |
| **TideGraph** `import_edges` (in-memory tuples) | **21.80 ms** | 20.17 / 23.84 ms | **8.77 MB** | Two-pass counting sort + sorted row neighbors (64B-aligned CSR) |
| **TideGraph** `import_ipc_mmap` | **22.74 ms** | 19.79 / 23.88 ms | **8.77 MB** | Zero-deserialization OS page-cache Arrow IPC mapping |
| **TideGraph** `import_graphar` (Snappy Parquet) | **44.28 ms** | 42.25 / 45.57 ms | **8.77 MB** | Columnar chunked Parquet (~85% smaller on disk than CSV) |
| **TideGraph** `import_csv` (17.33 MB text CSV) | **553.18 ms** | 519.68 / 578.66 ms | **8.77 MB** | Single reused `csv::ByteRecord` + `fast-float2` zero-row-alloc parser |
| `petgraph 0.8.3` `DiGraph` (native Rust tuples) | 11.03 ms | 8.54 / 13.53 ms | 23.65 MB | Doubly-linked adjacency lists (**TideGraph CSR saves 62.9% RAM**) |
| `rustworkx 0.18.1` (CSV $\to$ `PyDiGraph`) | 1,290.64 ms | 1,254.6 / 1,292.6 ms | ~24.0 MB | TideGraph `import_csv` is **2.33× faster** & uses **2.7× less RAM** |
| `igraph 1.0.0` (C `Graph.Read_Ncol` / TupleList) | 2,664.35 ms | 2,632.0 / 3,032.8 ms | ~31.5 MB | TideGraph `import_csv` is **4.82× faster** & uses **3.6× less RAM** |
| `NetworkX 3.6.1` (CSV $\to$ `DiGraph`) | 5,069.28 ms | 5,029.4 / 5,109.1 ms | >320 MB | TideGraph `import_csv` is **9.16× faster** & uses **>36× less RAM** |

### 2. Power-Law Co-Occurrence & Dense Cosine KNN Construction (`Suites W2 & W3`: `Top-32`, `τ = 0.35`)

<div align="center">
  <img src="https://raw.githubusercontent.com/xy200303/TideGraph/main/docs/benchmarks/figures/fig3_powerlaw_jaccard_scaling.svg" width="96%" alt="Power-Law Jaccard Scaling and Intermediate Memory Wall Elimination" />
</div>

| Dataset & Graph Construction Task | TideGraph v0.2.0 | `SciPy 1.17` / `OpenBLAS` / `sklearn` | Peak Intermediate RAM (TG vs Baseline) | Measured Speedup & Exactness Verification |
| --- | ---: | ---: | ---: | --- |
| **5K Power-Law Jaccard** (`12.5M` pairs, 80% super-hubs) | **8.86 ms** (IDF) / 41.26 ms (unw.) | 1,048.06 ms (`394.10 ms` bare `B@B.T`) | **1.22 MB** vs 189.53 MB | **118.3× faster** (`25.4×` unw.); exact **159,684** edges match SciPy 100% |
| **10K Power-Law Jaccard** (`50M` pairs, 80% super-hubs) | **27.61 ms** (IDF) / 126.64 ms (unw.) | 3,691.92 ms (`1,614.97 ms` bare `B@B.T`) | **1.22 MB** vs 758.23 MB | **133.7× faster** (`29.2×` unw.); exact **319,502** edges match SciPy 100% |
| **20K Power-Law Jaccard** (`200M` pairs, 80% super-hubs) | **95.31 ms** (IDF) / 469.25 ms (unw.) | 16,821.39 ms (`6,808.37 ms` bare `B@B.T`) | **1.22 MB** vs **3,033.97 MB** | **176.5× faster** (`35.8×` unw.), **2,485× less RAM**; exact **638,940** edges |
| **40K Power-Law Jaccard & MinHash** (`800M` pairs) | **366.08 ms** (IDF) / **1,411.90 ms** (`wgpu` MinHash) | >65,000 ms (extrapolated; `1.59B` nnz) | **1.22 MB** vs >12.1 GB | Radeon 780M `wgpu` beats 16T CPU MinHash (`4,468.84 ms`) by **3.17×** |
| **20,000 × 256 Dense Cosine Top-32 KNN** (`640,000` edges) | **2,435.56 ms** (`pulp` L2-tiled AVX-512) | 8,526.95 ms (OpenBLAS) / 8,808.36 ms (`sklearn`) | **1.24 MB** vs **1,525.88 MB** | **3.50× vs OpenBLAS / 3.62× vs sklearn**, **1,234× less RAM** (eliminates 3 GB DRAM round-trip) |

### 3. Scale-Free Graph Mining Operators & `<1 MB` Out-of-Core Streaming (`Suites W4 & W5`)

<div align="center">
  <img src="https://raw.githubusercontent.com/xy200303/TideGraph/main/docs/benchmarks/figures/fig5_analytics_100k_grouped.svg" width="96%" alt="100K-Node / 1M-Edge Multi-Library Graph Analytics Comparison" />
</div>

| Graph Operator (`100K` Nodes / `1M` Directed Edges unless noted) | TideGraph (CPU) | TideGraph (`wgpu` / `<1MB` OOC) | `igraph 1.0` (C) | `rustworkx 0.18` | `petgraph 0.8` / `SciPy 1.17` | `NetworkX 3.6` | Measured Advantage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **PageRank** (`α = 0.85, tol = 1e-6`) | **23.30 ms** | 69.52 ms (`wgpu`) / 575.76 ms (OOC) | 215.72 ms | 248.59 ms | — | 4,228.91 ms | **9.26× vs igraph / 10.7× vs rx / 181.5× vs NX** |
| **BFS** (single-source hop distances) | **5.97 ms** | 9.65 ms (`wgpu`) | 54.02 ms | — | 13.50 ms (`SciPy`) | 504.37 ms | **9.05× vs igraph / 2.26× vs SciPy** |
| **SSSP** (weighted shortest paths) | 48.67 ms | **41.59 ms** (`wgpu`) | 246.31 ms | 225.27 ms | 109.03 ms (`pg`) / 71.18 ms (`SciPy`) | 1,794.11 ms | **5.92× vs igraph / 2.62× vs petgraph** |
| **WCC** (weakly connected components) | 8.18 ms (`2.12 ms` min) | 7.44 ms (`wgpu`) / 66.20 ms (OOC) | 6.20 ms | 177.02 ms | **3.91 ms** (`pg`) / 46.59 ms (`SciPy`) | 536.62 ms | **23.8× vs rustworkx / 6.26× vs SciPy** |
| **SCC** (1 MiB stack-safe iterative FW-BW + Tarjan) | **47.08 ms** | — | 149.37 ms | 175.54 ms | 73.59 ms (`pg`, overflows 1 MiB stack) | 1,720.78 ms | **3.17× vs igraph** (`petgraph` crashes on 1 MiB stack) |
| **K-Core** (coreness decomposition) | **49.98 ms** | — | 56.45 ms | 818.50 ms | — | — | **16.4× vs rustworkx** (`118.8×` vs NX at 10K) |
| **Triangles** (`22,833` exact on `2M` undirected edges) | 55.16 ms | **48.10 ms** (`wgpu`) | 180.69 ms | 842.48 ms | — | — | **3.76× vs igraph / 17.5× vs rustworkx** |
| **Leiden Clustering** (`Modularity`) | **1,075.31 ms** | — | 6,718.35 ms | — | — | — | **6.25× vs C igraph** (`176.9×` vs NX at 10K) |
| **MST** (Kruskal minimum spanning forest) | **48.81 ms** | — | — | — | 373.63 ms (`petgraph`) | — | **7.66× faster than native Rust petgraph** |
| **2-Hop Local Subgraph** (`subgraph([0,1024], 2)`) | **3.87 ms** | **35.94 ms** (`<1MB` `scan_graphar`) | — | — | — | — | Reads touched chunks only (`6,438` nodes / `25,956` edges) |
| **2K-Node Brandes Betweenness** (exact / `k=64` sampled) | **94.40 ms** (`4.16 ms`) | — | 421.70 ms | 98.15 ms | — | 24,679.55 ms | **4.47× vs igraph / beats rx with 62.9% less RAM / 22.7× sampled** |

### 4. Numerical Accuracy, IEEE-754 `float64` Ground-Truth & 5-Backend Equivalence (`Suites A1–A4`)

<div align="center">
  <img src="https://raw.githubusercontent.com/xy200303/TideGraph/main/docs/benchmarks/figures/acc_fig1_cross_library_numerical.svg" width="96%" alt="TideGraph Numerical Accuracy vs IEEE-754 float64 Analytical Solvers and NetworkX" />
</div>

| Verification Dimension & Suite | Ground-Truth Oracle (`float64` / Exact) | Measured Error / Topological Parity | Multi-Backend Equivalence (`CPU` · `wgpu` · `<1MB` OOC · `Ring`) |
| --- | --- | --- | --- |
| **12 Spectral & Centrality Ops** (`PageRank`, `PPR`, `Implicit Bi-PPR`, `Eigenvector`, `Katz`, `HITS`, `Brandes`, `Closeness`, `Harmonic`) | `numpy.linalg.solve` closed-form $(I-\alpha M)^{-1}$ + `NetworkX` + `C igraph` | **$L_\infty \in [1.87\times 10^{-9},\, 8.66\times 10^{-8}] < \epsilon_{\text{f32}}$**; **100.0% Top-100 Hub Recall**; Spearman $\rho \ge 0.999997$ | `Eigenvector` & `HITS` CPU vs OOC **`Δ = 0.0`**; `PageRank` CPU vs `wgpu` **$L_\infty = 1.00\times 10^{-9}$** |
| **Lossless PPJoin Jaccard** (`N = 2,400`, 80% super-hubs, `Top-20`) | `SciPy float64` exact pairwise intersection $B_{\text{idf}} B_1^T$ | **11,832 / 11,832 edges (`0` missed, `0` extra, `F1 = 100.00%`)**; weight $L_\infty = 1.42\times 10^{-7}$ | `CpuSimd == CpuRoaring`; OOC Ping-Pong & 3-Node Flight Ring **`Δ = 0.0`** |
| **L2-Tiled & GPU Cosine KNN** (`2,000 × 128`, `Top-16`) | `NumPy float64` exact BLAS $V V^T$ | **32,000 / 32,000 edges (`0` missed, `0` extra, `F1 = 100.00%`)**; CPU $L_\infty = 1.68\times 10^{-7}$ | Prime multi-tile (`tile = 397`) **`Δ = 0.0`**; `wgpu` GPU `32,000/32,000` (`F1 = 100%`) |
| **12 Discrete Combinatorial Ops** (`BFS`, `Delta-SSSP`, `A*`, `WCC`, `SCC`, `Toposort`, `MST`, `Cut-Vertices`, `Bridges`, `K-Core`, `Triangles`, `Subgraph`) | `NetworkX`, `C igraph`, `SciPy csgraph` (`N = 3,200` multi-component + bridges + cycles) | **100% zero-error topological match** (`BFS 3200/3200`, `SCC 487/487 ARI=1.0`, `Triangles 727/727`, `MST err=0.0`, `DAG 0 violations`) | `Delta-SSSP` invariant across $\Delta \in [0.05, 2.00]$ ($L_\infty = 3.40\times 10^{-7}$); OOC 2-hop subgraph `10,400/10,400` |
| **Planted-Partition SBM Clustering** (`N = 1,000`, 8 uneven clusters, $\mu \in [0.05, 0.45]$) | Planted ground-truth labels + `C igraph` Leiden & `NetworkX` Louvain | Modularity $Q$ matches `C igraph` to **5 decimal places** across all $\mu$; $\mu=0.45$ **`ARI = 0.98816`** (beats `NX Louvain 0.98360`) | Opt-in `build_minhash` CPU vs `wgpu` **`F1 = 1.000`**; `betweenness(k=256)` **92% Top-50 recall at 7.38× speedup** |

---

## Repository Layout

```text
├── Cargo.toml                  # Rust Workspace manifest & strict clippy lint gates
├── AGENTS.md                   # Architectural red lines & cross-language naming contracts
├── CHANGELOG.md                # Release notes for the crates and all three SDKs
├── include/tidegraph.h         # Pure C99 ABI + Arrow C Data Interface zero-copy header
├── docs/benchmarks/            # Publication-grade LaTeX performance report (.tex & compiled .pdf)
├── crates/
│   ├── tidegraph/              # [pkg: tidegraph] Unified public Rust facade
│   ├── core/                   # [pkg: tg-core] 64B CSR, zero-copy petgraph traits, DiskGraphCatalog, SIMD CSV/GraphAr/mmap
│   ├── kernels/                # [pkg: tg-kernels] PPJoin Jaccard, 64B DOPH MinHash, pulp Cosine GEMM, CUDA PTX & wgpu
│   ├── analytics/              # [pkg: tg-analytics] 7 centralities, BFS/SSSP/A*, WCC/SCC/MST, Leiden/LPA/K-Core/Triangles
│   ├── runtime/                # [pkg: tg-runtime] Dual-state Graph, 4-level Engine router, Ping-Pong OOC & Flight ring
│   ├── server/                 # [pkg: tg-server] Standalone `tidegraphd` rate-limited Arrow Flight worker daemon
│   └── ffi/                    # [pkg: tg-ffi] Panic-guarded `extern "C"` exports (`libtidegraph_ffi`)
├── sdks/                       # Thin Python (PyO3), Go (cgo + pure-Go Flight), and C++20 RAII wrappers
├── website/                    # Bilingual Astro + Starlight docs & 4-layer LLM retrieval endpoints (tg.xyun.dev)
├── tests/                      # Cross-backend power-law parity suite & C99 FFI smoke tests
└── benchmarks/                 # Multi-library head-to-head Rust & Python benchmark suite + JSON results
```

---

## License

Dual-licensed under either [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
