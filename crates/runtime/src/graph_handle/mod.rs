//! Unified dual-state [`Graph`] handle, builders, and top-level `import_*` / `export_*` / `load_*` verbs.

mod analytics;
mod build;
mod edits;
mod export;
mod query;
mod rules;
mod state;
mod statistics;
mod subgraph;
mod view;

use crate::builtin::ensure_builtin_backends;
use state::GraphBacking;
use tg_core::{DiskGraphCatalog, Error, Result};
use tg_model::BackendCache;

pub use crate::features::{
    FeatureSet, encode_features_csr, encode_features_slice, load_features_csv,
    load_features_parquet,
};
pub use crate::vectors::{VectorSet, load_vectors, load_vectors_pg};
pub use build::{
    BuildOpts, RuleColumn, RulePageStats, ScoredRows, TopKExecution, TopKPartition, TopKPlan,
    TopKSource,
};
pub use edits::{DiskCompaction, compact_to_ipc};
pub use export::{
    export_csv, export_graphar, export_html, export_html_with, export_ipc, export_node_labels_pg,
    export_node_scores_pg, export_pg, has_object_store_backend, has_postgres_backend,
    has_redb_backend, import_graphar_uri, import_typed_edges,
};
pub use query::{decode_roaring, encode_roaring};
pub use rules::{build_from_kernel, build_from_kernel_on, build_rule_rows};
pub use state::Graph;
pub use subgraph::{CausalGraphResult, ContextGraphResult};
pub use tg_backend::DistributedFeatureBuilder;
