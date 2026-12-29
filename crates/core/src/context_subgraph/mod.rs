//! Budgeted GraphRAG context subgraph (`context_subgraph_*`) and temporal causal subgraph (`causal_subgraph_*`).

mod access;
mod catalog;
mod causal;
mod compact;
mod expansion;
mod memory;
mod selection;
mod types;

use crate::{CsrGraph, DeltaOverlay, GraphSnapshot, Result, ResultBuffer};
use access::LocalGraphAccess;
use ahash::{AHashMap, AHashSet};
use expansion::{Degree, DegreeCache, DegreeState, decay, edge_allowed_and_decay};
use std::cmp::Ordering;
use std::collections::BinaryHeap;
use types::TypedNeighborEntry;

pub use causal::{
    causal_subgraph_catalog, causal_subgraph_csr, causal_subgraph_delta, causal_subgraph_snapshot,
};
pub use expansion::{
    context_subgraph_catalog, context_subgraph_csr, context_subgraph_delta,
    context_subgraph_snapshot,
};
pub use types::{
    CausalNode, CausalSubgraphOpts, CausalSubgraphResult, CausalTimeOrder, ContextEdge,
    ContextNode, ContextSubgraphOpts, ContextSubgraphResult,
};
