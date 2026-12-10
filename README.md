<div align="center">
  <img src="assets/logo.svg" width="76" height="76" alt="TideGraph Logo" />
  <h1>TideGraph</h1>
  <p><strong>The tiled, network-safe graph engine for massive set similarity and complex network mining.</strong></p>
  <p>
    Eliminate power-law super-hub clique explosions with lossless rarity prefix filters and 64-byte DOPH bit-signatures.<br />
    Stream double-buffered shards across local NVMe <code>mmap</code> or rate-limited Arrow Flight rings—on CPU or multi-vendor GPUs.
  </p>

  <p>
    <a href="https://github.com/xy200303/TideGraph/releases"><img src="https://img.shields.io/badge/release-v0.1.0-0a0a0a?style=flat-square" alt="Release v0.1.0" /></a>
    <a href="include/tidegraph.h"><img src="https://img.shields.io/badge/Core-Rust_%2B_C99_ABI-18181b?style=flat-square" alt="Rust + C99 ABI" /></a>
    <a href="#multi-vendor-gpu--cpu-execution"><img src="https://img.shields.io/badge/GPU-Vulkan_%7C_DX12_%7C_Metal_%7C_CUDA-27272a?style=flat-square" alt="Multi-Vendor GPU" /></a>
    <a href="#multi-language-sdks"><img src="https://img.shields.io/badge/SDK-Rust_%7C_Python_%7C_Go_%7C_C%2B%2B20-0a0a0a?style=flat-square" alt="Rust | Python | Go | C++20 SDK" /></a>
    <img src="https://img.shields.io/badge/Platform-Win_%7C_macOS_%7C_Linux-3f3f46?style=flat-square" alt="Windows | macOS | Linux" />
    <img src="https://img.shields.io/badge/License-Apache--2.0_%2F_MIT-52525b?style=flat-square" alt="Apache-2.0 / MIT" />
  </p>

  <p>
    <a href="#60-second-quickstart">Quickstart</a> ·
    <a href="#why-tidegraph">Why TideGraph</a> ·
    <a href="#multi-language-sdks">SDK Docs</a> ·
    <a href="#three-tier-graph-storage">Storage Format</a> ·
    <a href="docs/技术调研与架构设计.md">Architecture Spec</a> ·
    <a href="AGENTS.md">AGENTS.md</a>
  </p>

  <p>
    <strong>English</strong> · <a href="README.zh-CN.md">简体中文</a>
  </p>
</div>

---

## Sub-Second Live Benchmark (200M Power-Law Pairs)

<div align="center">
  <img src="assets/benchmark-banner.svg" width="100%" alt="TideGraph Power-Law Pharma Patent Benchmark" />
</div>

> Reproducible locally via `cargo run --release --bin pharma_patent_bench` (measured on Windows x64 `rustc 1.98.1 --release`: 20,000 synthetic pharmaceutical patents, 199,990,000 candidate pairs, 5 ubiquitous hub genes such as `TP53` and `EGFR` injected into 80% of nodes, `top_k = 32`, `threshold_tau = 0.35`).

---

## Why TideGraph?

Building all-pairs Jaccard similarity graphs over millions or billions of sparse entity sets (such as pharmaceutical patents mapped to genes and targets) breaks conventional distributed frameworks like Spark: a single popular gene appearing in $10^6$ documents triggers $\binom{10^6}{2} \approx 5 \times 10^{11}$ intermediate candidate pairs, saturating cluster switches with All-to-All Shuffle traffic and producing multi-terabyte `.csv` edge dumps.

TideGraph (**TI**led **D**istributed **E**ngine for Complex **Graph**s) solves this at both the mathematical and systems layers:

1. **Lossless Rarity Prefix Filtering & 64-Byte DOPH Signatures**
   Entities are globally re-indexed by ascending document frequency with optional smooth IDF weights. Exact mode (`PPJoin` weighted prefix + positional upper-bound filtering) legally skips high-frequency super-hubs without losing a single true edge; approximate mode packs 128-bin Densified One-Permutation Hashing (DOPH) into one 64-byte cache line (`8 x u64`) evaluated via branchless SWAR `POPCNT` or GPU shaders.
2. **In-Kernel Fused Top-$K$ Min-Heap (Zero Edge Explosion)**
   TideGraph never materializes dense `Tile x Tile` similarity matrices or unbounded edge lists. Intersection, $\tau$-threshold pruning, and per-node binary min-heap replacement fuse inside a pre-allocated workspace, bounding output size strictly to $\le K \cdot N$ edges with zero inner-loop heap allocations.
3. **Zero-Materialization Bipartite Propagation (`Implicit PPR`)**
   For Personalized PageRank, Random Walk with Restart, and novel target association ranking, `compute_implicit_ppr` executes two-step Markov random walks ($z = A_w^T D_U^{-1} x$, $y = A D_V^{-1} z$) directly over the sparse `Patent <-> Gene` bipartite graph—avoiding projected graph construction altogether.
4. **Ping-Pong Out-of-Core `mmap` & Network-Safe Arrow Flight Ring**
   A single bounded double-buffered scheduler unifies single-node NVMe `Arrow IPC mmap` execution (with atomic `manifest.json` crash resumption) and multi-node distributed execution. Cluster workers (`tidegraphd`) pass compact set shards around a **unidirectional Arrow Flight ring** gated by a **`governor` token-bucket bandwidth limiter (`max_net_bw_bps`)**, eliminating TCP incast and protecting shared LAN switches.

---

## 60-Second Quickstart

### 1. Build & Run Native Rust Engine (Zero GPU Driver Required)

Default builds compile cleanly in 100% safe/pure CPU Rust on Windows, macOS, and Linux:

```bash
# Run unit tests, power-law brute-force parity tests, 3-node Flight ring test, and C-ABI smoke tests
cargo test --workspace

# Run the 20,000-patent power-law benchmark (~200M candidate pairs)
cargo run --release --bin pharma_patent_bench

# Enable cross-vendor GPU compute kernels (Vulkan / DirectX 12 / Metal via wgpu)
cargo test -p tidegraph-runtime --features gpu --test powerlaw_parity
```

### 2. Launch a Rate-Limited Distributed Ring Worker (`tidegraphd`)

```bash
# Cap outbound NIC throughput strictly at 150 MiB/s (157,286,400 B/s) on shared office/lab networks
cargo run --release -p tidegraph-server -- \
  --listen 0.0.0.0:9000 \
  --max-net-bw-bps 157286400 \
  --shard 0=./nvme_cache/shard_0
```

---

## Multi-Language SDKs

All SDKs bind thinly to TideGraph's panic-guarded C99 boundary ([`include/tidegraph.h`](include/tidegraph.h)) and the **Apache Arrow C Data Interface** (`ArrowArray` / `ArrowSchema`) for zero-copy array handoff, or speak Arrow Flight directly to `tidegraphd`.

### Rust Native API

```rust
use tidegraph_kernels::{ComputeDevice, SimilarityMode};
use tidegraph_runtime::{Context, ContextConfig, JaccardBuildOptions};

let ctx = Context::new(ContextConfig {
    device: ComputeDevice::Auto,
    tile_nodes: 250_000,
    max_net_bw_bps: 150 * 1024 * 1024,
    ..ContextConfig::default()
})?;

let bi = ctx.encode_string_sets(&patent_ids, &gene_target_sets, true)?;

// Path A: Projection-free bipartite Personalized PageRank (zero patent-patent edges materialized)
let ppr = ctx.compute_implicit_ppr(&bi, &[0], 0.85, 30, 1e-6)?;

// Path B: Streaming Top-K Jaccard construction persisted as Apache GraphAr Parquet chunks
let sim_graph = ctx.build_jaccard_graph(&bi, &JaccardBuildOptions {
    top_k: 50,
    threshold_tau: 0.30,
    mode: SimilarityMode::Exact,
    save_graphar_dir: Some("./patent_sim.graphar".into()),
    ..JaccardBuildOptions::default()
})?;

let clusters = ctx.compute_leiden(&sim_graph, 1.0)?;
```

### Python SDK (`sdks/python`, `PyO3 + maturin`)

```python
import tidegraph as tg

with tg.Context(device="auto", tile_nodes=250_000, work_dir="./nvme_cache") as ctx:
    bipartite = ctx.load_entity_sets("patents_genes.parquet", "patent_id", "genes", weighted_idf=True)

    # Zero-materialization gene-target association scoring
    patent_scores, target_scores = bipartite.compute_implicit_ppr(seed_nodes=[0], alpha=0.85)

    # Double-buffered streaming Top-K Jaccard build -> Apache GraphAr
    sim_graph = bipartite.build_jaccard_graph(
        top_k=50,
        threshold_tau=0.30,
        mode="exact",
        save_path="./patent_sim.graphar",
    )
    labels, modularity = sim_graph.compute_leiden(resolution=1.0)
    sim_graph.to_csv("./top_1000_patent_links.csv", max_edges=1000)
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
	// Pass Cluster: "flight://192.168.1.10:9000" for CGO_ENABLED=0 pure-Go microservice deployments,
	// or build with `-tags tidegraph_cgo` and Cluster: "local" for in-process C-ABI execution.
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

tidegraph::Context ctx(TG_DEVICE_AUTO, 250000);
auto bi = ctx.encode_bipartite_csr(num_nodes, indptr_span, indices_span, /*weighted_idf=*/true);
auto graph = ctx.build_jaccard_graph(bi, /*top_k=*/50, /*threshold_tau=*/0.30f);

// Zero-copy O(1) std::span views directly over Rust CSR buffers
std::span<const int64_t> indptr = graph.as_indptr();
std::span<const uint32_t> indices = graph.as_indices();
std::span<const float> weights = graph.as_weights();
```

---

## Core Capabilities

| Layer | Highlights |
| --- | --- |
| **Similarity Construction (`tidegraph-kernels`)** | Exact IDF-weighted & unweighted Jaccard via Bayardo/PPJoin rarity prefix filtering + suffix upper-bound early exit (`*_cpu_simd` flat CSR postings & `*_cpu_roaring` compressed bitmaps); 64-byte DOPH 4-bit weighted MinHash signatures with branchless SWAR `POPCNT` and `wgpu` GPU compute shaders (`*_gpu_cubecl`). |
| **Complex Graph Analytics (`tidegraph-analytics`)** | Projection-free bipartite `compute_implicit_ppr`; parallel pull-CSC `compute_pagerank`; lock-free Afforest `compute_wcc`; multi-level `compute_leiden` with connected-subgraph refinement; runtime `libloading` hooks for `libcugraph_c`, `libhipgraph_c`, and `SuiteSparse:GraphBLAS`. |
| **Three-Tier Graph Storage (`tidegraph-core`)** | Persistent **Apache GraphAr** chunked Snappy Parquet (`offset/chunk*.parquet` + `adj_list/chunk*.parquet` with 1-byte `weight_q8` quantization, cutting disk size by ~85% vs `edges.csv`); zero-decompression 64-byte aligned **Arrow IPC `mmap`** hot shard cache; bounded CSV summary export. |
| **Out-of-Core & Ring Runtime (`tidegraph-runtime`)** | Bounded 2-slot `Ping-Pong` double buffering overlapping disk/network I/O with multi-core/GPU compute; atomic write-temp-and-rename `manifest.json` tile checkpointing; Arrow Flight unidirectional ring streaming shaped by `governor` token buckets. |
| **Panic-Safe FFI (`tidegraph-ffi`)** | Every `extern "C"` symbol wrapped in `std::panic::catch_unwind` returning typed `TgStatus` codes with thread-local diagnostics (`tg_last_error_message`) and zero-copy Arrow C Data Interface export. |

---

## Three-Tier Graph Storage

| Storage Tier | Format | Role |
| --- | --- | --- |
| **1. Delivery & Inspection** | `CSV / MySQL` | Human-readable export for top-ranked gene-target pairs and downstream BI dashboards (`to_csv_top_edges`). Never used for full billion-edge topology dumps. |
| **2. Persistent Graph Archive** | **Apache GraphAr** (`YAML` + Chunked `Parquet`) | Vertex/edge-decoupled columnar chunks ordered by source node. Eliminates repeated source ID strings and ASCII serialization bottlenecks; directly queryable via DuckDB, Polars, or PyArrow. |
| **3. Runtime & Out-of-Core Cache** | **Arrow CSR + Arrow IPC `mmap`** | Contiguous 64-byte aligned `indptr`, `indices`, and `weights` buffers mapped directly from NVMe SSDs into CPU SIMD or GPU buffers with zero parsing overhead. |

---

## Multi-Vendor GPU & CPU Execution

- **Zero-Driver Default (`cargo build`)**: Uses `rayon` work-stealing parallelism, `roaring` compressed bitmaps, and LLVM auto-vectorized `POPCNT` kernels. Runs everywhere with zero GPU runtime dependencies.
- **Cross-Vendor GPU (`--features gpu`)**: Targets **Vulkan, DirectX 12, and Apple Metal** via `wgpu`, executing fused 4-bit DOPH signature matching and per-thread Top-$K$ min-heap selection directly inside VRAM across NVIDIA, AMD, Intel, and Apple Silicon GPUs.
- **Dynamic C-ABI Vendor Plugins (`libloading`)**: Probes host paths at runtime for `libcugraph_c` (NVIDIA RAPIDS), `libhipgraph_c` (AMD ROCm), and `libgraphblas` (SuiteSparse) without compile-time linker coupling.

---

## Development & Repository Layout

```bash
cargo fmt --check                                                           # Format check
cargo clippy --workspace --all-targets -- -D warnings                       # Strict lint gate (denies unwrap/expect)
cargo clippy --workspace --all-targets --features tidegraph-runtime/gpu -- -D warnings
cargo test --workspace                                                      # Full parity & FFI smoke test suite
cd sdks/go && go test -race ./...                                           # Go SDK race-detector suite
```

```text
├── Cargo.toml                  # Rust Workspace manifest & strict clippy lint gates
├── AGENTS.md                   # Architectural red lines & cross-language naming contracts
├── cbindgen.toml               # C99 header generation config
├── include/tidegraph.h         # Pure C99 ABI + Arrow C Data Interface contract
├── crates/
│   ├── tidegraph-core/         # CSR/Bipartite types, parallel IDF rarity encoder, GraphAr & Arrow mmap I/O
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
│   ├── parity/                 # Power-law super-hub parity tests (BruteForce vs SIMD/Roaring/mmap/Flight/GPU)
│   └── ffi_smoke/              # C-ABI lifecycle & Arrow C Data zero-copy verification
└── benchmarks/                 # Reproducible power-law pharmaceutical patent benchmark
```

---

## License

Dual-licensed under either [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT) at your option.
