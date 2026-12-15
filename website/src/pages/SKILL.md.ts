import type { APIRoute } from 'astro';
import { toAbsoluteUrl } from '../lib/urls';

export const GET: APIRoute = async ({ site }) => {
  const skill = `---
name: tidegraph
description: Zero-Context all-scale graph computing & information mining engine. Import eager graphs (import_csv, import_graphar, import_ipc_mmap, import_edges, import_csr), mount <1 MB out-of-core disk graphs (scan_graphar, scan_ipc), build similarity/KNN graphs (build_jaccard, build_minhash, build_cosine_knn), and run 20+ centrality/traversal/community algorithms across Rust, Python, Go, C++20, and C99 ABI.
---

# TideGraph Agent Skill (v0.4.2)

Use this skill whenever writing code or operating workflows with **TideGraph** (\`tidegraph\` Rust facade & \`tg-*\` crates, \`import tidegraph as tg\` in Python, \`github.com/xy200303/TideGraph/sdks/go\`, \`tidegraph/tidegraph.hpp\` (CMake target \`tidegraph::tidegraph\`) in C++20, \`include/tidegraph.h\` C99 ABI, or \`tidegraphd\` distributed workers).

- Documentation Index: ${toAbsoluteUrl(site, '/llms.txt')}
- Compact Reference: ${toAbsoluteUrl(site, '/llms-small.txt')}
- RAG Chunk Corpus: ${toAbsoluteUrl(site, '/llms-chunks.json')}
- Benchmark Report (PDF): ${toAbsoluteUrl(site, '/benchmarks/tidegraph_benchmark_report.pdf')}

## Zero-Context Verb Taxonomy & Dual-State \`Graph\`

Single-machine code never creates a \`Context\` or calls manual \`.to_gpu()\`. \`Graph\` transparently wraps both \`InMemory\` CSR (with lazy internal \`OnceLock\` VRAM caching) and \`DiskScanned\` (\`< 1 MB\` out-of-core chunk streaming):

1. **Eager In-Memory Graph Import & Export (\`import_*\` / \`export_*\`)**:
   - \`import_csv(path, has_header, delimiter, directed)\`: Zero-row-allocation SIMD CSV/TSV edge loader.
   - \`import_graphar(root_dir)\` / \`export_graphar(root_dir, chunk_nodes)\`: Snappy chunked Apache GraphAr Parquet archives.
   - \`import_ipc_mmap(ipc_path)\` / \`export_ipc(ipc_path)\`: 64-byte aligned Arrow IPC zero-deserialization \`mmap\`.
   - \`import_edges(...)\` / \`import_csr(...)\` / \`export_csv(csv_path, max_edges)\`.

2. **Out-of-Core Lazy Disk Mounting (\`scan_*\`, \`< 1 MB\` Initial RAM)**:
   - \`scan_graphar(root_dir)\` and \`scan_ipc(ipc_path, chunk_nodes)\`: Mount billion-edge graphs in \`< 1 MB\` RAM; operators stream chunks via 2-slot Ping-Pong double buffering, and \`g.subgraph(seeds, hops)\` reads only touched frontier disk chunks.

3. **Build New Graphs from Raw Features or Embeddings (\`load_*\` -> \`build_*\`)**:
   - Sparse sets: \`load_features_csv\`, \`load_features_parquet\`, \`encode_features_slice\`, \`encode_features_csr\` -> \`features.build_jaccard\` (exact PPJoin rarity prefix pruning) or \`features.build_minhash\` (64-byte DOPH 4-bit signatures).
   - Dense vectors: \`load_vectors(flat_data, dim)\` -> \`vectors.build_cosine_knn\` (L2-blocked \`pulp\` SIMD GEMM or CUDA PTX / \`wgpu\` GPU shaders).

4. **Routine Topology & 20+ Graph Algorithms on \`Graph\` / \`FeatureSet\`**:
   - Routine metrics: \`num_nodes\`, \`num_edges\`, \`is_directed\`, \`density\`, \`average_degree\`, \`max_degree\`, \`degree\`, \`in_degree\`, \`out_degree\`, \`weighted_degree\`, \`degrees\`, \`degree_histogram\`, \`neighbors\`, \`has_edge\`, \`edge_weight\`, \`subgraph\`, \`induced_subgraph\`, \`filter_edges\`, \`to_undirected\`, \`transpose\`.
   - Centrality & Walks: \`degree_centrality\`, \`eigenvector_centrality\`, \`katz_centrality\`, \`pagerank\`, \`ppr\`, \`hits\`, \`betweenness_centrality\`, \`closeness_centrality\`, \`harmonic_centrality\`, and \`features.implicit_ppr\`.
   - Paths, Trees & Connectivity: \`bfs\`, \`sssp\`, \`astar\`, \`wcc\`, \`scc\`, \`toposort\`, \`mst\`, \`articulation_points\`, \`bridges\`.
   - Community & Cohesion: \`leiden\` (\`Modularity\` / \`CPM\`), \`louvain\`, \`lpa\`, \`k_core\`, \`triangles\`, \`clustering_coefficient\`.

## Four-Level \`Engine\` Priority & Strict Explicit-GPU Fail-Fast Contract

- Resolution order: **Single-call (\`engine=\` / \`*_on(Engine)\`) > Thread-local scope (\`use_engine\` / \`with_engine\`) > Global (\`set_engine\`) > \`TIDEGRAPH_ENGINE\` env > \`Engine::Auto\`**.
- **Strict Explicit-GPU Fail-Fast**: Only \`Engine::Auto\` may fall back to CPU. Explicit \`Engine::Gpu\` (\`"gpu"\`, \`"cuda"\`, \`"wgpu"\`) rejects CPU software rasterizers (\`WARP\` / \`llvmpipe\`) and returns \`Error::BackendNotAvailable\` / \`Error::BackendUnsupported\` immediately if GPU execution is unavailable—never silently downgrading to CPU.

## Structural & Pluggable Distributed Invariants

- Rust types carry no redundant \`TideGraph\` prefix (\`Graph\`, \`CsrGraph\`, \`FeatureSet\`, \`VectorSet\`, \`Engine\`, \`BuildOpts\`, \`ClusterHandle\`, \`Error\`, \`Result<T>\`). C99 ABI uses \`tg_*\` / \`Tg*\` (77 symbols).
- CSR buffers are strictly named \`indptr\` (\`i64\`, len \`N + 1\`), \`indices\` (\`u32\`), and \`weights\` (\`f32\`).
- Physical quantities carry unit suffixes: \`_bps\`, \`_bytes\`, \`_nodes\`, \`_ms\`, \`_sec\`.
- Multi-machine distributed execution uses \`connect_cluster(peers, name)\` + single-process \`tidegraphd --listen 0.0.0.0:7687\` (or \`tg.backends.register_graphscope(session)\` in Python), with zero unidirectional rings and zero artificial bandwidth rate-limiters.
`;

  return new Response(skill, {
    headers: {
      'Content-Type': 'text/markdown; charset=utf-8',
    },
  });
};
