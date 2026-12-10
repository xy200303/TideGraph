import type { APIRoute } from 'astro';
import { toAbsoluteUrl } from '../lib/urls';

export const GET: APIRoute = async ({ site }) => {
  const skill = `---
name: tidegraph
description: Build, load, and mine small-to-billion-edge graphs with TideGraph across Rust, Python, Go, C++20, and C99 ABI (CSV edge lists, in-memory tuples, Jaccard co-occurrence pruning, Implicit PPR, Leiden, out-of-core mmap, multi-vendor wgpu GPUs, and rate-limited Arrow Flight rings).
---

# TideGraph Agent Skill

Use this skill whenever writing code or operating workflows with **TideGraph** (\`tidegraph-*\` Rust crates, \`import tidegraph as tg\` in Python, \`github.com/xy200303/TideGraph/sdks/go\`, \`tidegraph.hpp\` in C++20, \`include/tidegraph.h\` C99 ABI, or \`tidegraphd\` distributed workers).

- Documentation Index: ${toAbsoluteUrl(site, '/llms.txt')}
- Compact Reference: ${toAbsoluteUrl(site, '/llms-small.txt')}
- RAG Chunk Corpus: ${toAbsoluteUrl(site, '/llms-chunks.json')}

## Choosing the Right Graph Ingestion Path

1. **Existing edge list on disk (small-to-medium CSV)**:
   Call \`load_edges_csv(path, has_header, delimiter, directed)\`. Accepts \`src,dst\` or \`src,dst,weight\` with integer or string IDs.
2. **Programmatic edges already in memory**:
   Call \`build_graph_from_edges(num_nodes_hint, edges, directed)\` or \`CsrSimGraph::new(num_nodes, indptr, indices, weights)\`.
3. **Billion-edge persistent graph or hot shard cache**:
   Use \`save_graphar\` / \`load_graphar\` (Snappy chunked Parquet) or \`save_tile_arrow_ipc\` / \`load_tile_arrow_ipc_mmap\` (64-byte aligned zero-copy mmap).
4. **Raw \`Node -> FeatureSet\` dataset (mining co-occurrence / similarity links)**:
   Load via \`load_entity_sets_csv\` or \`load_entity_sets_parquet\` with \`weighted_idf = true\`:
   - If you only need personalized ranking from seed nodes, run \`compute_implicit_ppr\` directly on the bipartite graph (zero projected edges materialized).
   - If you need an explicit similarity network (e.g., for \`compute_leiden\` community detection or export), run \`build_jaccard_graph\` with \`top_k\` and \`threshold_tau\`.

## Prefix & Naming Conventions

- \`load_*\` / \`save_*\`: Disk or object-store I/O.
- \`as_*\`: Zero-copy \`O(1)\` view or Arrow C Data export (\`as_indptr\`, \`as_arrow_csr\`).
- \`to_*\`: Deep copy, serialization, or device transfer (\`to_csv\`).
- \`build_*\` / \`compute_*\`: Heavy graph construction or analytics execution.
- CSR buffer names are strictly \`indptr\` (\`i64\`, len \`N + 1\`), \`indices\` (\`u32\`), and \`weights\` (\`f32\`).
- Rate, size, node-count, and duration parameters always carry unit suffixes: \`_bps\`, \`_bytes\`, \`_nodes\`, \`_ms\`.

## Distributed & GPU Guidelines

- Default builds require zero GPU drivers. Pass \`ComputeDevice::Auto\` (\`device="auto"\`) for automatic selection, or compile with \`--features gpu\` to enable Vulkan / DirectX 12 / Metal \`wgpu\` compute shaders for 64-byte DOPH MinHash Top-K joins.
- When launching \`tidegraphd\` on shared networks, always set \`--max-net-bw-bps\` (e.g., \`157286400\` for 150 MiB/s) so outbound Arrow Flight ring transfers respect NIC token-bucket limits.
`;

  return new Response(skill, {
    headers: {
      'Content-Type': 'text/markdown; charset=utf-8',
    },
  });
};
