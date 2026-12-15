import type { APIRoute } from 'astro';
import { toAbsoluteUrl } from '../lib/urls';

export const GET: APIRoute = async ({ site }) => {
  const content = `# TideGraph v0.4.2 — Compact LLM & Coding Agent Reference (llms-small.txt)

> Repository: https://github.com/xy200303/TideGraph
> Docs Index: ${toAbsoluteUrl(site, '/llms.txt')}
> Full Corpus: ${toAbsoluteUrl(site, '/llms-full.txt')}
> RAG Chunks: ${toAbsoluteUrl(site, '/llms-chunks.json')}
> Benchmark Report (PDF): ${toAbsoluteUrl(site, '/benchmarks/tidegraph_benchmark_report.pdf')}

## 1. Zero-Context Verb Taxonomy & Unified Dual-State \`Graph\`

TideGraph never forces single-machine callers to instantiate a \`Context\` or call manual \`.to_gpu()\`. One unified \`Graph\` type encapsulates eager \`InMemory\` CSR (with lazy internal \`OnceLock\` VRAM caching) and \`< 1 MB\` \`DiskScanned\` out-of-core chunked catalogs:

1. **Eager In-Memory Import & Export (\`import_*\` / \`export_*\`)** — Zero similarity compute:
   - \`import_csv(path, has_header, delimiter, directed)\`: Zero-row-alloc SIMD CSV/TSV edge loader (\`src,dst\` or \`src,dst,weight\`).
   - \`import_graphar(root_dir)\` / \`export_graphar(root_dir, chunk_nodes)\`: Snappy chunked **Apache GraphAr** Parquet archives.
   - \`import_ipc_mmap(ipc_path)\` / \`export_ipc(ipc_path)\`: 64-byte aligned **Arrow IPC \`mmap\`** shards.
   - \`import_edges(edges, directed)\`, \`import_csr(num_nodes, indptr, indices, weights)\`, \`export_csv(csv_path, max_edges)\`.

2. **Out-of-Core Lazy Disk Scan (\`scan_*\`, \`< 1 MB\` Initial RAM)**:
   - \`scan_graphar(root_dir)\`, \`scan_ipc(ipc_path, chunk_nodes)\`: Mount billion-edge disk graphs in \`< 1 MB\` RAM; algorithms stream chunks via 2-slot Ping-Pong prefetching, and \`g.subgraph(seeds, hops)\` loads only touched frontier disk chunks.

3. **Load Features / Vectors & Compute New Graphs (\`load_*\` / \`encode_*\` -> \`build_*\`)**:
   - \`load_features_csv\`, \`load_features_parquet\`, \`encode_features_slice\`, \`encode_features_csr\` -> \`FeatureSet\`.
   - \`features.build_jaccard(opts)\`: Lossless exact PPJoin rarity-prefix filtered Top-K Jaccard construction.
   - \`features.build_minhash(opts)\`: 64-byte DOPH 4-bit weighted MinHash Top-K construction (CPU SWAR \`POPCNT\`, CUDA PTX, or cross-vendor \`wgpu\`).
   - \`load_vectors(flat_data, dim)\` -> \`vectors.build_cosine_knn(opts)\`: L2-blocked \`pulp\` SIMD GEMM or CUDA PTX / \`wgpu\` Top-K Cosine KNN.

4. **Routine Topology & 20+ Graph Algorithms on \`Graph\` / \`FeatureSet\`**:
   - **Topology & Subgraphs**: \`num_nodes\`, \`num_edges\`, \`is_directed\`, \`density\`, \`average_degree\`, \`max_degree\`, \`degree\`, \`in_degree\`, \`out_degree\`, \`weighted_degree\`, \`degrees\`, \`degree_histogram\`, \`neighbors\`, \`has_edge\`, \`edge_weight\`, \`subgraph\`, \`induced_subgraph\`, \`filter_edges\`, \`to_undirected\`, \`transpose\`.
   - **Centrality & Walks**: \`degree_centrality\`, \`eigenvector_centrality\`, \`katz_centrality\`, \`pagerank\`, \`ppr\`, \`hits\`, \`betweenness_centrality\` (exact Brandes + k-pivot sampling), \`closeness_centrality\`, \`harmonic_centrality\`, \`features.implicit_ppr\`.
   - **Traversal, Connectivity & Trees**: \`bfs\` (direction-optimizing), \`sssp\` (Delta-Stepping / Dijkstra), \`astar\`, \`wcc\` (Afforest / GPU Hook-and-Jump), \`scc\` (FW-BW + Tarjan), \`toposort\`, \`mst\` (Kruskal), \`articulation_points\`, \`bridges\`.
   - **Community & Cohesion**: \`leiden\` (\`Modularity\` / \`CPM\`), \`louvain\`, \`lpa\`, \`k_core\`, \`triangles\` (degree-ordered DAG), \`clustering_coefficient\`.

## 2. Four-Level \`Engine\` Routing & Strict Explicit-GPU Fail-Fast

- Priority: **Single-call (\`engine=\` / \`*_on(Engine)\`) > Scoped (\`use_engine\` / \`with_engine\`) > Global (\`set_engine\`) > \`TIDEGRAPH_ENGINE\` env > \`Auto\`**.
- **Strict Fail-Fast**: Only \`Auto\` may fall back to CPU. Explicit \`Engine::Gpu\` (\`"gpu"\`, \`"cuda"\`, \`"wgpu"\`) rejects software adapters (\`WARP\` / \`llvmpipe\`) and returns \`Error::BackendNotAvailable\` / \`Error::BackendUnsupported\` immediately if physical GPU execution is unavailable.

## 3. Multi-Language Quick Reference

### 3.1 Rust (\`tidegraph\` facade over \`tg-core\`, \`tg-model\`, \`tg-backend\`, \`tg-kernels-cpu\`, \`tg-kernels-gpu\`, \`tg-analytics-cpu\`, \`tg-analytics-gpu\`, \`tg-distributed\`, \`tg-runtime\`)

\`\`\`rust
use std::path::Path;
use tidegraph::{self as tg, BuildOpts, Engine};

// 1. Eager import or <1 MB out-of-core scan
let g = tg::import_csv(Path::new("edges.csv"), true, b',', false)?;
let pr = g.pagerank(0.85, 50, 1e-6)?;
let wcc = g.wcc()?;
let leiden = g.leiden(1.0)?;

let huge = tg::scan_graphar(Path::new("./billion.graphar"))?;
let local_sub = huge.subgraph(&[0, 42], 2)?;

// 2. Scoped CPU override & feature/vector similarity graph construction
let sim = tg::with_engine(Engine::Cpu, || {
    let features = tg::load_features_csv(Path::new("item_features.csv"), true, b',', '|', true)?;
    let _ppr = features.implicit_ppr(&[0], 0.85, 30, 1e-6)?;
    features.build_jaccard(&BuildOpts::new(50, 0.30))
})?;
\`\`\`

### 3.2 Python SDK (\`import tidegraph as tg\`)

\`\`\`python
import tidegraph as tg

g = tg.import_csv("edges.csv", has_header=True, directed=False)
labels, modularity = g.leiden(resolution=1.0)
pr_scores = g.pagerank(alpha=0.85, max_iters=50, tol_l1=1e-6)

huge = tg.scan_graphar("./billion.graphar")
sub = huge.subgraph(seeds=[0], hops=2)

with tg.use_engine("cpu"):
    features = tg.load_features_parquet("node_features.parquet", "node_id", "features")
    node_scores, feat_scores = features.implicit_ppr(seeds=[0], alpha=0.85)
    sim = features.build_jaccard(top_k=50, threshold_tau=0.30, out_dir="./sim.graphar")
    sim.export_csv("./top_edges.csv", max_edges=1000)
\`\`\`

### 3.3 Go SDK (\`github.com/xy200303/TideGraph/sdks/go\`)

Dual-mode: \`DialCluster\` compiles with \`CGO_ENABLED=0\`; embedded local mode uses \`-tags tidegraph_cgo\` (\`ImportCSV\`, \`ImportGraphAr\`, \`ScanGraphAr\`, \`EncodeFeaturesCSR\`, \`LoadVectors\`, \`BuildJaccard\`, \`BuildMinHash\`, \`BuildCosineKNN\`, \`ConnectCluster\`, \`SetEngineName\`).

\`\`\`go
cluster, err := tidegraph.DialCluster(tidegraph.ClusterConfig{
    Peers: []string{"192.168.1.10:7687", "192.168.1.11:7687"},
    Name:  "distributed",
})
if err != nil {
    return err
}
defer cluster.Close()
engines, err := cluster.PingWorkersRPC(ctx, 2000)
\`\`\`

### 3.4 C++20 SDK (CMake package \`sdks/cpp\`, target \`tidegraph::tidegraph\`, header \`tidegraph/tidegraph.hpp\`)

\`\`\`cpp
#include <tidegraph/tidegraph.hpp>

auto graph = tidegraph::import_csv("edges.csv", true, ',', false);
auto [labels, modularity] = graph.leiden(1.0f);
auto pr = graph.pagerank(0.85f, 50, 1e-6f);

std::span<const int64_t> indptr = graph.as_indptr();
std::span<const uint32_t> indices = graph.as_indices();
std::span<const float> weights = graph.as_weights();
\`\`\`

## 4. C99 ABI Contract (\`include/tidegraph.h\`, library \`libtidegraph_ffi\`)

- Handles & Engine: \`TgGraph\`, \`TgFeatureSet\`, \`TgVectorSet\`, \`TgEngine\` (\`tg_set_engine\`, \`tg_reset_engine\`), \`TgStatus\` (\`TG_STATUS_BACKEND_UNAVAILABLE = 3\`, \`TG_STATUS_BACKEND_UNSUPPORTED = 5\`, \`TG_STATUS_PANIC_CAUGHT = 99\`).
- Import / Scan / Export: \`tg_import_csv\`, \`tg_import_graphar\`, \`tg_import_ipc_mmap\`, \`tg_scan_graphar\`, \`tg_scan_ipc\`, \`tg_import_edges\`, \`tg_import_csr\`, \`tg_export_graphar\`, \`tg_export_ipc\`, \`tg_export_csv\`.
- Features / Vectors & Graph Build: \`tg_load_features_csv\`, \`tg_load_features_parquet\`, \`tg_encode_features_csr\`, \`tg_load_vectors\`, \`tg_build_jaccard\`, \`tg_build_minhash\`, \`tg_build_cosine_knn\`.
- Topology, Views & Operators: \`tg_graph_stats\`, \`tg_graph_degree\`, \`tg_graph_has_edge\`, \`tg_graph_subgraph\`, \`tg_graph_as_raw_csr\`, \`tg_graph_export_arrow_csr\`, \`tg_graph_degree_centrality\`, \`tg_graph_eigenvector_centrality\`, \`tg_graph_katz_centrality\`, \`tg_graph_pagerank\`, \`tg_graph_ppr\`, \`tg_features_implicit_ppr\`, \`tg_graph_hits\`, \`tg_graph_betweenness_centrality\`, \`tg_graph_closeness_centrality\`, \`tg_graph_bfs\`, \`tg_graph_sssp\`, \`tg_graph_wcc\`, \`tg_graph_scc\`, \`tg_graph_toposort\`, \`tg_graph_leiden\`, \`tg_graph_louvain\`, \`tg_graph_lpa\`, \`tg_graph_k_core\`, \`tg_graph_triangles\`, \`tg_graph_free\`.
`;

  return new Response(content, {
    headers: {
      'Content-Type': 'text/plain; charset=utf-8',
    },
  });
};
