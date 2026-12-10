import type { APIRoute } from 'astro';
import { toAbsoluteUrl } from '../lib/urls';

export const GET: APIRoute = async ({ site }) => {
  const content = `# TideGraph — Compact LLM & Coding Agent Reference (llms-small.txt)

> Repository: https://github.com/xy200303/TideGraph
> Docs Index: ${toAbsoluteUrl(site, '/llms.txt')}
> Full Corpus: ${toAbsoluteUrl(site, '/llms-full.txt')}
> RAG Chunks: ${toAbsoluteUrl(site, '/llms-chunks.json')}

## 1. What TideGraph Solves

TideGraph is a general-purpose, all-scale graph computing and complex information mining engine written in Rust:
- **Small & Medium Graphs**: Load \`.csv\` edge lists (\`src,dst\` or \`src,dst,weight\`, string or integer IDs) or in-memory \`[(u, v, w)]\` tuples directly into compact CSR arrays for PageRank, Leiden clustering, and Weakly Connected Components (WCC).
- **Co-Occurrence & Jaccard Graph Construction**: Convert sparse \`Node -> FeatureSet\` tables (CSV or Parquet) into Top-K similarity graphs using lossless Bayardo/PPJoin rarity prefix filtering (\`SimilarityMode::Exact\`) or 64-byte DOPH 4-bit weighted MinHash signatures (\`SimilarityMode::ApproxDoph\` on CPU SIMD or cross-vendor \`wgpu\` GPUs). Never materializes dense \`Tile x Tile\` matrices.
- **Projection-Free Bipartite Mining (\`compute_implicit_ppr\`)**: Computes Personalized PageRank / Random Walk with Restart directly over \`Node <-> Feature\` bipartite CSR via two SpMV passes without materializing projected unipartite edges.
- **Out-of-Core & Network-Safe Distributed Ring**: Scales past RAM with 2-slot Ping-Pong \`Arrow IPC mmap\` double buffering, \`Apache GraphAr\` chunked Parquet storage, atomic \`manifest.json\` tile checkpointing, and \`tidegraphd\` unidirectional Arrow Flight rings shaped by \`governor\` token buckets (\`max_net_bw_bps\`).

## 2. Four Graph Ingestion Modes

1. **CSV Edge List**: \`ctx.load_edges_csv(path, has_header, delimiter, directed)\`
2. **In-Memory Edge Tuples / Raw CSR**: \`ctx.build_graph_from_edges(num_nodes_hint, &edges, directed)\` or \`CsrSimGraph::new(num_nodes, indptr, indices, weights)\`
3. **Apache GraphAr & Arrow IPC mmap**: \`load_graphar(dir)\` / \`save_graphar(graph, dir, chunk_nodes)\` / \`load_tile_arrow_ipc_mmap(path)\`
4. **Feature Co-Occurrence Builder**: \`ctx.load_entity_sets_csv(...)\` or \`ctx.load_entity_sets_parquet(...)\` -> \`ctx.build_jaccard_graph(&bipartite, &opts)\`

## 3. Multi-Language Quick Reference

### 3.1 Rust (\`tidegraph-runtime\`, \`tidegraph-kernels\`, \`tidegraph-core\`)

\`\`\`rust
use std::path::Path;
use tidegraph_kernels::{ComputeDevice, SimilarityMode};
use tidegraph_runtime::{Context, ContextConfig, JaccardBuildOptions};

let ctx = Context::new(ContextConfig {
    device: ComputeDevice::Auto,
    tile_nodes: 8192,
    max_net_bw_bps: 150 * 1024 * 1024,
    work_dir: None,
})?;

// A. Direct CSV edge-list analytics
let g = ctx.load_edges_csv(Path::new("edges.csv"), true, b',', false)?;
let pr = ctx.compute_pagerank(&g, 0.85, 50, 1e-6)?;
let wcc = ctx.compute_wcc(&g)?;
let leiden = ctx.compute_leiden(&g, 1.0)?;

// B. Bipartite feature co-occurrence & Top-K Jaccard construction
let bi = ctx.load_entity_sets_csv(Path::new("item_features.csv"), true, b',', '|', true)?;
let ppr = ctx.compute_implicit_ppr(&bi, &[0], 0.85, 30, 1e-6)?;
let sim = ctx.build_jaccard_graph(&bi, &JaccardBuildOptions {
    top_k: 50,
    threshold_tau: 0.30,
    mode: SimilarityMode::Exact,
    save_graphar_dir: Some("./sim.graphar".into()),
    ..JaccardBuildOptions::default()
})?;
\`\`\`

### 3.2 Python SDK (\`import tidegraph as tg\`)

\`\`\`python
import tidegraph as tg

with tg.Context(device="auto", tile_nodes=8192, work_dir="./nvme_cache") as ctx:
    # A. Direct CSV or in-memory edges
    g = ctx.load_edges_csv("edges.csv", has_header=True, directed=False)
    labels, modularity = g.compute_leiden(resolution=1.0)
    pr_scores = g.compute_pagerank(alpha=0.85, max_iters=50, tol_l1=1e-6)

    # B. Co-occurrence Jaccard graph from Parquet or CSV
    bi = ctx.load_entity_sets("node_features.parquet", "node_id", "features", weighted_idf=True)
    node_scores, feat_scores = bi.compute_implicit_ppr(seed_nodes=[0], alpha=0.85)
    sim = bi.build_jaccard_graph(top_k=50, threshold_tau=0.30, mode="exact", save_path="./sim.graphar")
    sim.to_csv("./top_edges.csv", max_edges=1000)
\`\`\`

### 3.3 Go SDK (\`github.com/xy200303/TideGraph/sdks/go\`)

Dual-mode: \`Cluster: "flight://host:9000"\` compiles with \`CGO_ENABLED=0\`; \`Cluster: "local"\` uses \`-tags tidegraph_cgo\`.

\`\`\`go
tg, err := tidegraph.NewContext(tidegraph.Config{
    Cluster:     "flight://192.168.1.10:9000",
    Device:      tidegraph.DeviceAuto,
    TileNodes:   8192,
    MaxNetBwBps: 150 * 1024 * 1024,
})
if err != nil {
    return err
}
defer tg.Close()

err = tg.PingRemote(ctx, 2000)
\`\`\`

### 3.4 C++20 Header-Only RAII SDK (\`sdks/cpp/include/tidegraph.hpp\`)

\`\`\`cpp
#include "tidegraph.hpp"

tidegraph::Context ctx(TG_DEVICE_AUTO, 8192, 150ULL * 1024 * 1024);
auto graph = ctx.load_edges_csv("edges.csv", true, ',', false);
auto leiden = ctx.compute_leiden(graph, 1.0f);

std::span<const int64_t> indptr = graph.as_indptr();
std::span<const uint32_t> indices = graph.as_indices();
std::span<const float> weights = graph.as_weights();
\`\`\`

## 4. C99 ABI Contract (\`include/tidegraph.h\`)

- Status codes: \`TG_STATUS_OK (0)\`, \`TG_STATUS_INVALID_ARGUMENT (1)\`, \`TG_STATUS_IO_ERROR (2)\`, \`TG_STATUS_BACKEND_UNAVAILABLE (3)\`, \`TG_STATUS_RUNTIME_ERROR (4)\`, \`TG_STATUS_PANIC_CAUGHT (99)\`.
- Devices: \`TG_DEVICE_AUTO (0)\`, \`TG_DEVICE_CPU_SIMD (1)\`, \`TG_DEVICE_CPU_ROARING (2)\`, \`TG_DEVICE_GPU (3)\`.
- Core exports: \`tg_context_new\`, \`tg_context_free\`, \`tg_load_edges_csv\`, \`tg_build_graph_from_edges\`, \`tg_load_entity_sets_csv\`, \`tg_load_entity_sets_parquet\`, \`tg_encode_bipartite_csr\`, \`tg_build_jaccard_graph\`, \`tg_compute_implicit_ppr\`, \`tg_compute_leiden\`, \`tg_compute_pagerank\`, \`tg_sim_graph_as_raw_csr\`, \`tg_sim_graph_export_arrow_csr\`, \`tg_save_graphar\`, \`tg_load_graphar\`, \`tg_sim_graph_to_csv\`, \`tg_last_error_message\`.

## 5. Distributed Ring Worker (\`tidegraphd\`)

\`\`\`bash
cargo run --release -p tidegraph-server -- \\
  --listen 0.0.0.0:9000 \\
  --max-net-bw-bps 157286400 \\
  --shard 0=./nvme_cache/shard_0
\`\`\`

## 6. Architectural Invariants & Naming Rules

1. Default \`cargo build\` is 100% pure CPU with zero GPU driver link dependencies; \`--features gpu\` enables cross-vendor \`wgpu\` shaders (Vulkan/DX12/Metal), and vendor C libraries (\`libcugraph_c\`, \`libhipgraph_c\`, \`libgraphblas\`) load dynamically via \`libloading\`.
2. Every \`extern "C"\` function wraps execution in \`catch_unwind\`; non-test Rust code forbids \`.unwrap()\` and \`.expect()\`.
3. Distributed nodes stream shards strictly around a unidirectional Arrow Flight ring throttled by \`governor\` (\`max_net_bw_bps\`) — never All-to-All Shuffle.
4. Sparse CSR arrays always use exact field names: \`indptr\` (\`i64\`, len N+1), \`indices\` (\`u32\`), \`weights\` (\`f32\`), \`degrees\` (\`u32\`). Physical units carry explicit suffixes (\`_bps\`, \`_bytes\`, \`_nodes\`, \`_ms\`).
`;

  return new Response(content, {
    headers: {
      'Content-Type': 'text/plain; charset=utf-8',
    },
  });
};
