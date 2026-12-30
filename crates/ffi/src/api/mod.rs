//! Domain-grouped C99 `extern "C"` API entry points.

pub mod analytics;
pub mod arrow_input;
pub mod batches;
pub mod build;
pub mod edits;
pub mod engine;
pub mod export;
pub mod graph;
pub mod graph_counts;
pub mod implicit;
pub mod import;
pub mod masks;
pub mod meta;
pub mod remote;
pub mod rules;
pub mod sbm;
pub mod statistics;
pub mod subgraph;
pub mod viz;

pub use analytics::*;
pub use arrow_input::{
    TgArrowEdgeOptions, tg_import_arrow_batch, tg_import_arrow_stream, tg_preflight_arrow_for_json,
    tg_preflight_arrow_json,
};
pub use batches::*;
pub use build::*;
pub use edits::{tg_graph_compact_disk, tg_graph_remove_edges_by_id};
pub use engine::*;
pub use export::*;
pub use graph::*;
pub use graph_counts::{tg_graph_edge_counts, tg_graph_stats};
pub use implicit::*;
pub use import::*;
pub use masks::*;
pub use meta::*;
pub use remote::*;
pub use rules::*;
pub use sbm::tg_graph_sbm_fit;
pub use statistics::*;
pub use subgraph::{tg_graph_causal_subgraph_json, tg_graph_context_subgraph_json};
pub use viz::*;
