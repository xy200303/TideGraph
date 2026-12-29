//! Comprehensive cross-backend parity & explicit-GPU fail-fast test suite for TideGraph.
//!
//! Verifies:
//! 1. Exact PPJoin Jaccard (`CpuSimd` == `CpuRoaring` == $O(N^2)$ Brute-Force) under 80% super-hub skew.
//! 2. Dense Embedding `build_cosine_knn` (`pulp` AVX-512/AVX2/NEON Tiled GEMM == Exact Reference).
//! 3. Unified `Graph`: `import_*` (`InMemory`) == `import_graphar` (lazy) / `import_ipc` (lazy) (`DiskScanned` Out-of-Core)
//!    across routine $O(1)$ / $O(\log d)$ queries, on-demand `subgraph`, centralities, traversal, and community ops.
//! 4. Full 7-Centrality, Beamer BFS, Delta-Stepping vs Dijkstra SSSP, `rustworkx-core` A*, WCC, SCC,
//!    DAG Toposort + cycle detection, Kruskal MST, Articulation Points & Bridges, Leiden (Modularity & CPM),
//!    Louvain, LPA, K-Core, and Degree-Ordered DAG Triangles.
//! 5. Four-level `Engine` priority & strict **Explicit-GPU Fail-Fast Red Line** (zero silent CPU fallback).
//! 6. Three-worker Arrow Flight mesh and in-process partitions vs single-node references.
//! 7. `CPU == GPU` parity & `OnceLock`/RwLock persistent VRAM CSR cache reuse (`--features gpu`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use tidegraph::{self as tg, Engine, Error, WorkerServer};

mod arrow_input;
mod powerlaw;
#[cfg(feature = "flight")]
mod remote_pull;
mod shared_propagate;
