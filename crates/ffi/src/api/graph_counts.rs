//! Scalar metadata stays on the C ABI. No adjacency buffer crosses this boundary.
use crate::{TgGraph, TgStatus, ffi_guard};
use tg_core::Error;

/// Query basic topology statistics (`num_nodes`, `num_edges`, `is_directed`, `density`) on any [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_stats(
    graph: *const TgGraph,
    out_num_nodes: *mut usize,
    out_num_edges: *mut usize,
    out_directed: *mut bool,
    out_density: *mut f64,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() {
            return Err(Error::InvalidArgument("null graph pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        unsafe {
            if !out_num_nodes.is_null() {
                *out_num_nodes = g.num_nodes();
            }
            if !out_num_edges.is_null() {
                *out_num_edges = g.num_edges();
            }
            if !out_directed.is_null() {
                *out_directed = g.is_directed();
            }
            if !out_density.is_null() {
                *out_density = g.density();
            }
        }
        Ok(())
    })
}

/// Read all edge counts from one snapshot. Any unwanted output can be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_edge_counts(
    graph: *const TgGraph,
    out_entries: *mut usize,
    out_logical_edges: *mut usize,
    out_self_loops: *mut usize,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() {
            return Err(Error::InvalidArgument("null graph pointer".into()));
        }
        // SAFETY: callers retain the graph and provide writable scalar outputs.
        let counts = unsafe { &(*graph).inner }.edge_counts();
        unsafe {
            if !out_entries.is_null() {
                *out_entries = counts.entries;
            }
            if !out_logical_edges.is_null() {
                *out_logical_edges = counts.logical;
            }
            if !out_self_loops.is_null() {
                *out_self_loops = counts.self_loops;
            }
        }
        Ok(())
    })
}
