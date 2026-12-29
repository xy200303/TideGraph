//! Pure C99 ABI boundary (`include/tidegraph.h`) for TideGraph.
#![allow(
    clippy::missing_safety_doc,
    clippy::too_many_arguments,
    linker_messages
)]

pub mod api;
mod arrow_csr;
mod arrow_input;
mod batches;
mod buffers;
mod columns;
mod edits;
mod error;
mod graph_counts;
mod guard;
mod handles;
mod options;
mod remote;
mod sbm;
mod scores;
mod subgraph;

#[allow(unused_imports)]
use arrow::array::{Array, StructArray};
#[allow(unused_imports)]
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi, to_ffi};
#[allow(unused_imports)]
use std::ffi::{CStr, CString};
#[allow(unused_imports)]
use std::os::raw::c_char;
#[allow(unused_imports)]
use std::panic::{AssertUnwindSafe, catch_unwind};
#[allow(unused_imports)]
use std::path::Path;
#[allow(unused_imports)]
use std::ptr;
#[allow(unused_imports)]
use std::sync::Mutex;
#[allow(unused_imports)]
use tg_core::{ArrowEdgeOpts, Error, RecordBatch};
#[allow(unused_imports)]
use tg_runtime::{ExecutionPlanner, GraphSource, LoadMode, PreflightOpts, preflight_import};

pub use api::*;
pub use arrow_csr::*;
pub use arrow_input::{
    TgArrowEdgeOptions, tg_import_arrow_batch, tg_import_arrow_stream, tg_preflight_arrow_json,
};
pub use batches::*;
pub(crate) use buffers::alloc_c_string;
pub use buffers::*;
pub use edits::{tg_graph_compact_disk, tg_graph_remove_edges_by_id};
pub use error::{TgStatus, tg_last_error_message};
pub use graph_counts::{tg_graph_edge_counts, tg_graph_stats};
pub(crate) use guard::ffi_guard;
pub use handles::*;
pub use options::*;
pub(crate) use options::{
    checked_options, cstr_to_str, parse_optional_path, parse_optional_string, resolve_c_engine,
    resolve_c_lp_metric,
};
pub use remote::*;
pub use sbm::tg_graph_sbm_fit;
pub use scores::*;
pub use subgraph::{tg_graph_causal_subgraph_json, tg_graph_context_subgraph_json};
