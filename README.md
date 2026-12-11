<div align="center">
  <img src="assets/logo.svg" width="76" height="76" alt="TideGraph Logo" />
  <h1>TideGraph</h1>
  <p><strong>A general-purpose, all-scale graph computing and information mining engine.</strong></p>
  <p>
    Load small or medium graphs from <code>.csv</code> edge lists in one line with zero <code>Context</code> boilerplate, mount billion-edge<br />
    archives in <code>&lt; 1 MB</code> RAM via <code>scan_*</code> out-of-core streaming, and accelerate across multi-vendor GPUs or rate-limited Flight rings.
  </p>

  <p>
    <a href="https://tg.xyun.dev"><img src="https://img.shields.io/badge/Website-tg.xyun.dev-0a0a0a?style=flat-square" alt="Website tg.xyun.dev" /></a>
    <a href="https://github.com/xy200303/TideGraph/releases"><img src="https://img.shields.io/badge/release-v0.2.0-18181b?style=flat-square" alt="Release v0.2.0" /></a>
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
    <a href="https://tg.xyun.dev/sdk/rust/">SDK Docs</a> ·
    <a href="https://tg.xyun.dev/llms.txt">llms.txt</a> ·
    <a href="https://tg.xyun.dev/SKILL.md">SKILL.md</a>
  </p>

  <p>
    <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
  </p>
</div>

---

## Sub-Second Live Benchmark (200M Power-Law Pairs)

<div align="center">
  <img src="assets/benchmark-banner.svg" width="100%" alt="TideGraph Power-Law Graph Construction & Mining Benchmark" />
</div>

> Reproducible locally via `cargo run --release --bin graph_mining_bench` (measured on Windows x64 `rustc 1.98.1 --release`: 20,000 nodes with sparse feature sets, 199,990,000 unordered candidate pairs, 5 ubiquitous hub features injected into 80% of nodes, 200 planted communities, `top_k = 32`, `threshold_tau = 0.35`).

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
| **1. Eager In-Memory Graph** | `import_csv`, `import_edges`, `import_csr`, `import_graphar`, `import_ipc_mmap` | SIMD `csv::ByteRecord` zero-row-alloc parsing & 64B-aligned CSR in RAM + lazy internal GPU VRAM cache. |
| **2. Out-of-Core On-Demand Graph** | `scan_graphar`, `scan_ipc` | `< 1 MB` initial RAM; $O(1)$ metadata stats, 2-slot Ping-Pong chunk streaming, and $O(1)$ chunk-indexed `subgraph(seeds, hops)`. |
| **3. Computational Graph Build** | `load_features_*` / `load_vectors` $\rightarrow$ `build_jaccard`, `build_minhash`, `build_cosine_knn` | Fused similarity evaluation + in-place Top-$K$ min-heap pruning without materializing $O(N^2)$ dense matrices. |

---

## 60-Second Quickstart

```bash
# Run full parity suite (power-law Jaccard, Cosine KNN, scan_graphar out-of-core, 7 centralities, 3-node Flight ring, C-ABI)
cargo test --workspace

# Run the 20,000-node power-law co-occurrence, Leiden & DAG Triangle benchmark
cargo run --release --bin graph_mining_bench

# Optional: enable dual-track GPU kernels (dynamic CUDA PTX via cudarc + Vulkan/DX12/Metal via wgpu)
cargo test -p tidegraph --features gpu --test powerlaw_parity
```

---

## Multi-Language SDKs

### Python SDK (`sdks/python`, `PyO3 + maturin`)

```python
import tidegraph as tg

# 1. Small/Medium Graph: Zero Context, Zero manual .to_gpu(), transparent VRAM CSR caching
g = tg.import_csv("edges.csv", has_header=True, directed=False)
print(g.num_nodes, g.num_edges, g.density)
pr = g.pagerank(alpha=0.85)                     # engine="auto": caches VRAM CSR on medium/large graphs
betw = g.betweenness_centrality(k_samples=256)  # None runs exact Brandes; int runs K-pivot approximation
tris = g.triangles()                            # Total triangles, per-node counts & clustering coefficient
labels, q = g.leiden(resolution=1.0)            # CPU-only exact refinement -> reads host CSR seamlessly

# Force 100% pure CPU (single call, scoped block, global tg.set_engine("cpu"), or TIDEGRAPH_ENGINE=cpu)
with tg.use_engine("cpu"):
    wcc = g.wcc()

# 2. Billion-Edge Out-of-Core Graph (< 1 MB initial RAM, never OOMs)
huge = tg.scan_graphar("./10b_edges.graphar")
pr_huge = huge.pagerank()                       # 2-slot Ping-Pong sliding window over disk chunks
sub = huge.subgraph(seeds=[42, 99], hops=2)     # Reads ONLY the disk chunks touched by the 2-hop frontier!

# 3. Build New Graphs from Sparse Features or Dense Embeddings
feats = tg.load_features_parquet("docs.parquet", "doc_id", "entities")
sim_g = feats.build_jaccard(top_k=32, threshold_tau=0.30, out_dir="./sim.graphar")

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

### C++20 Single-Header RAII SDK (`sdks/cpp/include/tidegraph.hpp`)

```cpp
#include "tidegraph.hpp"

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

## Multi-Library Benchmark Highlights & LaTeX Report

Measured on **AMD Ryzen 7 H 255** (8C/16T Zen 4 AVX-512), **AMD Radeon 780M** (RDNA 3 `wgpu`), 48 GB DDR5, Windows x64 (`rustc --release`, Python `3.11`). Full reproducible LaTeX report & raw JSON: [`docs/benchmarks/tidegraph_benchmark_report.pdf`](docs/benchmarks/tidegraph_benchmark_report.pdf) ([`.tex` source](docs/benchmarks/tidegraph_benchmark_report.tex), [`latest_benchmark_results.json`](benchmarks/results/latest_benchmark_results.json)).

| Workload / Operator | TideGraph v0.2.0 | `igraph 1.0` (C) | `rustworkx 0.18` | `SciPy 1.17` / `sklearn` | `NetworkX 3.6` | Key Gain |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **20K-Node Power-Law Top-32 Jaccard** (200M pairs, 80% super-hubs) | **95.31 ms** (`1.22 MB`) | — | — | 16,821.39 ms (`3,034 MB`) | — | **176.5x faster, 2,485x less RAM** |
| **20K x 256 Dense Cosine Top-32 KNN** | **2,435.56 ms** (`1.24 MB`) | — | — | 8,808.36 ms (`1,526 MB`) | — | **3.62x faster, 1,234x less RAM** |
| **100K-Node / 1M-Edge CSV Import** (`import_csv` / `<1 MB` `scan_graphar`) | **553.18 ms** (`0.47 ms` scan) | 2,664.35 ms | 1,290.64 ms | — | 5,069.28 ms | **2.33x–9.16x faster CSV** |
| **100K-Node PageRank** (`alpha=0.85, tol=1e-6`) | **23.30 ms** | 215.72 ms | 248.59 ms | — | 4,228.91 ms | **9.26x vs igraph / 10.7x vs rx** |
| **100K-Node SSSP** (Weighted Shortest Paths) | **41.59 ms** (`wgpu`) | 246.31 ms | 225.27 ms | 71.18 ms | 1,794.11 ms | **5.92x vs igraph / 2.62x vs petgraph** |
| **100K-Node Triangles** (`2M` undirected CSR edges) | **48.10 ms** (`wgpu`) | 180.69 ms | 842.48 ms | — | — | **3.76x vs igraph / 17.5x vs rx** |
| **100K-Node Leiden Clustering** (`Modularity`) | **1,075.31 ms** | 6,718.35 ms | — | — | — | **6.25x faster than C igraph** |
| **2K-Node Exact Brandes Betweenness** (+ `k=64` sampled) | **94.40 ms** (`4.16 ms`) | 421.70 ms | 98.15 ms | — | 24,679.55 ms | **4.47x vs igraph / 22.7x sampled** |

---

## Repository Layout

```text
├── Cargo.toml                  # Rust Workspace manifest & strict clippy lint gates
├── AGENTS.md                   # Architectural red lines & cross-language naming contracts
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
