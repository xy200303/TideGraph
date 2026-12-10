//! `tidegraph-core`: CSR & bipartite graph representations, parallel IDF rarity encoder,
//! Arrow zero-copy views, Arrow IPC `mmap` tile shards, and Apache GraphAr persistence.

pub mod encoder;
pub mod error;
pub mod graph;
pub mod storage;

pub use encoder::{encode_idf_rarity_csr, encode_idf_rarity_strings};
pub use error::{Result, TideGraphError};
pub use graph::{ArrowCsrView, BipartiteEntitySets, CsrSimGraph, EntityTileShard};
pub use storage::{
    load_edges_csv, load_entity_sets_csv, load_entity_sets_parquet, load_graphar,
    load_tile_arrow_ipc_mmap, save_graphar, save_tile_arrow_ipc, to_csv_top_edges,
};
