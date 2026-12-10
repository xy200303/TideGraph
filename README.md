<div align="center">
  <img src="assets/logo.svg" width="76" height="76" alt="TideGraph Logo" />
  <h1>TideGraph</h1>
  <p><strong>A general-purpose, all-scale graph computing and information mining engine.</strong></p>
  <p>
    Load small or medium graphs straight from <code>.csv</code> edge lists and in-memory tuples in one line, or mine billion-scale networks<br />
    with built-in Jaccard co-occurrence pruning, NVMe <code>mmap</code> tiling, multi-vendor GPUs, and rate-limited Arrow Flight rings.
  </p>

  <p>
    <a href="https://xy200303.github.io/TideGraph/"><img src="https://img.shields.io/badge/Website-Docs_%26_LLMs-0a0a0a?style=flat-square" alt="Documentation Website" /></a>
    <a href="https://github.com/xy200303/TideGraph/releases"><img src="https://img.shields.io/badge/release-v0.1.0-18181b?style=flat-square" alt="Release v0.1.0" /></a>
    <a href="include/tidegraph.h"><img src="https://img.shields.io/badge/Core-Rust_%2B_C99_ABI-18181b?style=flat-square" alt="Rust + C99 ABI" /></a>
    <a href="#multi-vendor-gpu--cpu-execution"><img src="https://img.shields.io/badge/GPU-Vulkan_%7C_DX12_%7C_Metal_%7C_CUDA-27272a?style=flat-square" alt="Multi-Vendor GPU" /></a>
    <a href="#multi-language-sdks"><img src="https://img.shields.io/badge/SDK-Rust_%7C_Python_%7C_Go_%7C_C%2B%2B20-0a0a0a?style=flat-square" alt="Rust | Python | Go | C++20 SDK" /></a>
    <img src="https://img.shields.io/badge/Platform-Win_%7C_macOS_%7C_Linux-3f3f46?style=flat-square" alt="Windows | macOS | Linux" />
    <img src="https://img.shields.io/badge/License-Apache--2.0_%2F_MIT-52525b?style=flat-square" alt="Apache-2.0 / MIT" />
  </p>

  <p>
    <a href="https://xy200303.github.io/TideGraph/">Website</a> ·
    <a href="https://xy200303.github.io/TideGraph/guide/quickstart/">Quickstart</a> ·
    <a href="https://xy200303.github.io/TideGraph/guide/loading-graphs/">Graph Ingestion</a> ·
    <a href="https://xy200303.github.io/TideGraph/sdk/rust/">SDK Docs</a> ·
    <a href="https://xy200303.github.io/TideGraph/llms.txt">llms.txt</a> ·
    <a href="https://xy200303.github.io/TideGraph/SKILL.md">SKILL.md</a>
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

Most graph tools force an uncomfortable trade-off: lightweight in-memory libraries (`NetworkX`, `petgraph`) are ergonomic on small CSV graphs but run out of memory on tens of millions of edges, whereas distributed frameworks (`Spark GraphX`) impose heavy JVM overhead and can saturate shared cluster switches during All-to-All Shuffle on power-law data.

TideGraph (**TI**led **D**istributed **E**ngine for Complex **Graph**s) scales smoothly from quick local scripts to multi-node out-of-core clusters:

1. **Zero-Ceremony Small Graphs, Streaming Billion-Edge Big Graphs**
   Load an `edges.csv` file or an in-memory `[(u, v, w)]` slice directly into a compact CSR graph for instant PageRank, Leiden clustering, and Connected Components—or switch on local NVMe `Arrow IPC mmap` double buffering and **Apache GraphAr** chunked Parquet persistence when graphs outgrow RAM.
2. **Built-In Co-Occurrence & Jaccard Graph Construction**
   Turn raw node-feature tables (user-item logs, document-entity tags, RAG knowledge chunks, or biological feature sets) directly into Top-$K$ similarity graphs. Lossless rarity prefix filtering (`PPJoin`) and 64-byte DOPH 4-bit signatures skip high-frequency super-hubs without materializing dense `Tile x Tile` matrices.
3. **Projection-Free Bipartite Information Mining (`Implicit PPR`)**
   Run Personalized PageRank and Random Walk with Restart ($z = A_w^T D_U^{-1} x$, $y = A D_V^{-1} z$) directly over sparse `Node <-> Feature` bipartite sets without materializing millions or billions of projected unipartite edges.
4. **Network-Safe Distributed Ring (`tidegraphd`)**
   When scaling across machines, workers stream compressed shards around a **unidirectional Arrow Flight ring** paced by a **`governor` token-bucket bandwidth limiter (`max_net_bw_bps`)**, eliminating All-to-All Shuffle storms on shared LAN networks.

---

## Flexible Graph Ingestion

TideGraph supports four native ways to load or construct graphs depending on your data source and scale:

| Ingestion Path | API Entry | Best For |
| --- | --- | --- |
| **1. CSV Edge Lists** | `load_edges_csv("edges.csv", ...)` | Small-to-medium graphs (`src,dst` or `src,dst,weight`); auto-maps string or integer vertex IDs and supports directed or undirected expansion. |
| **2. In-Memory Edge Tuples / CSR** | `build_graph_from_edges(...)` / `CsrSimGraph::new(...)` | Fast programmatic graph construction in Rust, Python, Go, or C++ scripts with zero disk I/O. |
| **3. Apache GraphAr & Arrow `mmap`** | `load_graphar("./graph.graphar")` | Instant columnar chunk loading and zero-copy 64-byte aligned `Arrow IPC mmap` streaming for massive billion-edge graphs. |
| **4. Co-Occurrence / Jaccard Builder** | `load_entity_sets_csv(...)` / `load_entity_sets(...)` $\rightarrow$ `build_jaccard_graph(...)` | Automatically mining sparse Top-$K$ similarity networks from `node -> feature_set` CSV or Parquet datasets. |

---

## 60-Second Quickstart

### 1. Build & Verify Core Engine (Zero GPU Driver Required)

```bash
# Run unit tests, CSV/tuple graph tests, power-law parity tests, 3-node Flight ring, and C-ABI tests
cargo test --workspace

# Run the 20,000-node power-law co-occurrence & Leiden clustering benchmark
cargo run --release --bin graph_mining_bench

# Optional: enable cross-vendor GPU compute shaders (Vulkan / DirectX 12 / Metal via wgpu)
cargo test -p tidegraph-runtime --features gpu --test powerlaw_parity
```

### 2. Start a Rate-Limited Distributed Worker (`tidegraphd`)

```bash
# Cap outbound NIC bandwidth strictly at 150 MiB/s (157,286,400 B/s)
cargo run --release -p tidegraph-server -- \
  --listen 0.0.0.0:9000 \
  --max-net-bw-bps 157286400 \
  --shard 0=./nvme_cache/shard_0
```

---

## Multi-Language SDKs

All SDKs bind thinly to TideGraph's panic-guarded C99 boundary ([`include/tidegraph.h`](include/tidegraph.h)) and the **Apache Arrow C Data Interface** (`ArrowArray` / `ArrowSchema`), or connect over Arrow Flight to `tidegraphd`.

### Rust Native API (Small CSV Graphs & Massive Co-Occurrence Mining)

```rust
use std::path::Path;
use tidegraph_kernels::{ComputeDevice, SimilarityMode};
use tidegraph_runtime::{Context, ContextConfig, JaccardBuildOptions};

let ctx = Context::new(ContextConfig {
    device: ComputeDevice::Auto,
    ..ContextConfig::default()
})?;

// Mode 1: Load an existing graph directly from a CSV edge list (or build_graph_from_edges)
let g = ctx.load_edges_csv(Path::new("edges.csv"), /*has_header=*/true, b',', /*directed=*/false)?;
let pr = ctx.compute_pagerank(&g, 0.85, 50, 1e-6)?;
let communities = ctx.compute_leiden(&g, 1.0)?;

// Mode 2: Mine a Top-K Jaccard similarity graph from sparse feature sets (CSV or Parquet)
let bi = ctx.load_entity_sets_csv(Path::new("item_features.csv"), true, b',', '|', true)?;
let ppr = ctx.compute_implicit_ppr(&bi, &[0], 0.85, 30, 1e-6)?; // zero-materialization random walk
let sim_graph = ctx.build_jaccard_graph(&bi, &JaccardBuildOptions {
    top_k: 50,
    threshold_tau: 0.30,
    mode: SimilarityMode::Exact,
    save_graphar_dir: Some("./sim_network.graphar".into()),
    ..JaccardBuildOptions::default()
})?;
```

### Python SDK (`sdks/python`, `PyO3 + maturin`)

```python
import tidegraph as tg

with tg.Context(device="auto", work_dir="./nvme_cache") as ctx:
    # A. Direct small/medium graph analytics from CSV or in-memory tuples
    g = ctx.load_edges_csv("edges.csv", has_header=True, directed=False)
    labels, modularity = g.compute_leiden(resolution=1.0)

    # B. Large-scale co-occurrence & Jaccard graph construction from feature sets
    bipartite = ctx.load_entity_sets("node_features.parquet", "node_id", "features", weighted_idf=True)
    node_scores, feature_scores = bipartite.compute_implicit_ppr(seed_nodes=[0], alpha=0.85)

    sim_graph = bipartite.build_jaccard_graph(
        top_k=50,
        threshold_tau=0.30,
        mode="exact",
        save_path="./sim_network.graphar",
    )
    sim_graph.to_csv("./top_1000_links.csv", max_edges=1000)
```

### Go SDK (`sdks/go`, Dual-Mode: Pure-Go `CGO_ENABLED=0` Flight Client & `cgo` Embedded)

```go
package main

import (
	"context"
	"log"

	tidegraph "github.com/xy200303/TideGraph/sdks/go"
)

func main() {
	// Remote cluster mode ("flight://...") compiles with CGO_ENABLED=0;
	// local embedded mode uses `-tags tidegraph_cgo` with Cluster: "local".
	tg, err := tidegraph.NewContext(tidegraph.Config{
		Cluster:     "flight://192.168.1.10:9000",
		Device:      tidegraph.DeviceAuto,
		MaxNetBwBps: 150 * 1024 * 1024,
	})
	if err != nil {
		log.Fatal(err)
	}
	defer tg.Close()

	if err := tg.PingRemote(context.Background(), 2000); err != nil {
		log.Fatal(err)
	}
}
```

### C++20 Header-Only RAII SDK (`sdks/cpp/include/tidegraph.hpp`)

```cpp
#include "tidegraph.hpp"

tidegraph::Context ctx(TG_DEVICE_AUTO);

// Load directly from CSV edge list or construct via Jaccard feature co-occurrence
auto graph = ctx.load_edges_csv("edges.csv", /*has_header=*/true, ',', /*directed=*/false);
auto clusters = ctx.compute_leiden(graph, /*resolution=*/1.0f);

// Zero-copy O(1) std::span views over contiguous CSR buffers
std::span<const int64_t> indptr = graph.as_indptr();
std::span<const uint32_t> indices = graph.as_indices();
std::span<const float> weights = graph.as_weights();
```

---

## Core Capabilities

| Area | Highlights |
| --- | --- |
| **Universal Graph I/O (`tidegraph-core`)** | Direct `CSV` edge-list & feature-set loaders with automatic string-ID dictionary interning; in-memory tuple CSR builder; **Apache GraphAr** Snappy chunked Parquet persistence (~85% smaller than huge CSV dumps); 64-byte aligned **Arrow IPC `mmap`** hot shard cache. |
| **Co-Occurrence & Similarity Kernels (`tidegraph-kernels`)** | Exact IDF-weighted & unweighted Jaccard via Bayardo/PPJoin rarity prefix filtering + suffix upper-bound early exit (`*_cpu_simd` & `*_cpu_roaring`); 64-byte DOPH 4-bit weighted MinHash signatures with branchless SWAR `POPCNT` and `wgpu` GPU compute shaders. |
| **Graph Mining & Analytics (`tidegraph-analytics`)** | Projection-free bipartite `compute_implicit_ppr`; lock-free Pull-CSC `compute_pagerank`; parallel Afforest `compute_wcc`; multi-level `compute_leiden` with connected-subgraph refinement; runtime `libloading` hooks for `libcugraph_c`, `libhipgraph_c`, and `SuiteSparse:GraphBLAS`. |
| **Out-of-Core & Ring Runtime (`tidegraph-runtime`)** | Bounded 2-slot `Ping-Pong` double buffering overlapping disk/network I/O with multi-core/GPU compute; atomic `manifest.json` tile checkpointing; Arrow Flight unidirectional ring streaming shaped by `governor` token buckets. |
| **Typical Scenarios** | Knowledge graph & RAG entity link discovery, user-item recommendation co-occurrence, citation & social community clustering, anti-fraud group detection, and scientific/biomedical entity mining. |

---

## Multi-Vendor GPU & CPU Execution

- **Zero-Driver Default (`cargo build`)**: Powered by `rayon` work-stealing parallelism, `roaring` compressed bitmaps, and hardware `POPCNT` instructions. Runs on any laptop or server with zero GPU dependencies.
- **Cross-Vendor GPU (`--features gpu`)**: Targets **Vulkan, DirectX 12, and Apple Metal** via `wgpu`, executing fused 4-bit DOPH signature matching and per-thread Top-$K$ min-heap selection inside VRAM across NVIDIA, AMD, Intel, and Apple Silicon GPUs.
- **Dynamic C-ABI Vendor Plugins (`libloading`)**: Probes host paths at runtime for `libcugraph_c` (NVIDIA RAPIDS), `libhipgraph_c` (AMD ROCm), and `libgraphblas` (SuiteSparse) without compile-time linker coupling.

---

## Development & Repository Layout

```bash
cargo fmt --check                                                           # Format check
cargo clippy --workspace --all-targets -- -D warnings                       # Strict lint gate (denies unwrap/expect)
cargo clippy --workspace --all-targets --features tidegraph-runtime/gpu -- -D warnings
cargo test --workspace                                                      # Full parity, CSV & FFI smoke suite
cd sdks/go && go test -race ./...                                           # Go SDK race-detector suite
```

```text
├── Cargo.toml                  # Rust Workspace manifest & strict clippy lint gates
├── AGENTS.md                   # Architectural red lines & cross-language naming contracts
├── cbindgen.toml               # C99 header generation config
├── include/tidegraph.h         # Pure C99 ABI + Arrow C Data Interface contract
├── crates/
│   ├── tidegraph-core/         # CSR/Bipartite types, CSV/Parquet/GraphAr/mmap I/O & IDF rarity encoder
│   ├── tidegraph-kernels/      # Exact rarity-prefix filters, 64B DOPH SIMD kernels & wgpu GPU shaders
│   ├── tidegraph-analytics/    # Implicit bipartite PPR, parallel Leiden/PageRank/WCC & dynamic C plugins
│   ├── tidegraph-runtime/      # Ping-Pong out-of-core scheduler, Flight ring transport & token-bucket QoS
│   ├── tidegraph-server/       # Standalone `tidegraphd` distributed Arrow Flight ring worker daemon
│   └── tidegraph-ffi/          # Panic-guarded `extern "C"` exports (`libtidegraph`)
├── sdks/
│   ├── go/                     # Go SDK: `CGO_ENABLED=0` Flight remote client + `cgo` local embedded binding
│   ├── python/                 # Python SDK (`PyO3 + maturin`): `import tidegraph as tg`
│   └── cpp/                    # C++20 single-header RAII wrapper (`tidegraph.hpp`)
├── tests/
│   ├── parity/                 # CSV/tuple tests & power-law parity suite (SIMD/Roaring/mmap/Flight/GPU)
│   └── ffi_smoke/              # C-ABI lifecycle & Arrow C Data zero-copy verification
└── benchmarks/                 # Reproducible power-law graph construction & mining benchmark
```

---

## License

Dual-licensed under either [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
