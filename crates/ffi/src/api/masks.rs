//! Portable 32-bit `RoaringBitmap` codecs and zero-copy masked subgraphs & analytics.

use crate::buffers::{TgByteBuffer, vec_u8_into_buf};
use crate::columns;
use crate::columns::IntoColumn;
use crate::error::TgStatus;
use crate::guard::ffi_guard;
use crate::handles::TgGraph;
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
use std::slice;
use tg_core::Error;
use tg_runtime::{decode_roaring, encode_roaring};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_encode_roaring(
    nodes: *const u32,
    nodes_len: usize,
    out_bytes: *mut TgByteBuffer,
) -> TgStatus {
    ffi_guard(|| {
        if out_bytes.is_null() || (nodes.is_null() && nodes_len > 0) {
            return Err(Error::InvalidArgument(
                "null pointer in tg_encode_roaring".into(),
            ));
        }
        let slice = if nodes_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(nodes, nodes_len) }
        };
        let encoded = encode_roaring(slice)?;
        unsafe {
            *out_bytes = vec_u8_into_buf(encoded);
        }
        Ok(())
    })
}

/// Deserialize standard portable 32-bit `RoaringBitmap` bytes into sorted `u32` vertex IDs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_decode_roaring(
    roaring_bytes: *const u8,
    bytes_len: usize,
    out_nodes: *mut FFI_ArrowArray,
    out_nodes_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if out_nodes.is_null()
            || out_nodes_schema.is_null()
            || roaring_bytes.is_null()
            || bytes_len == 0
        {
            return Err(Error::InvalidArgument(
                "null or empty buffer in tg_decode_roaring".into(),
            ));
        }
        let bytes = unsafe { slice::from_raw_parts(roaring_bytes, bytes_len) };
        let nodes = decode_roaring(bytes)?;
        let nodes_column = columns::retain(tg_core::process_budget(), nodes)?;
        unsafe {
            nodes_column.publish(out_nodes, out_nodes_schema);
        }
        Ok(())
    })
}

/// Extract induced subgraph over vertices present in portable `RoaringBitmap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_filter_nodes_roaring(
    graph: *const TgGraph,
    roaring_bytes: *const u8,
    bytes_len: usize,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_graph.is_null() || roaring_bytes.is_null() || bytes_len == 0 {
            return Err(Error::InvalidArgument(
                "null or empty argument in tg_graph_filter_nodes_roaring".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let bytes = unsafe { slice::from_raw_parts(roaring_bytes, bytes_len) };
        let sub = g.filter_nodes_roaring(bytes)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: sub }));
        }
        Ok(())
    })
}

/// Extract $k$-hop neighborhood subgraph around `seeds` restricted strictly to `roaring_bytes`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_subgraph_roaring(
    graph: *const TgGraph,
    seeds: *const u32,
    seeds_len: usize,
    hops: usize,
    roaring_bytes: *const u8,
    bytes_len: usize,
    out_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_graph.is_null()
            || roaring_bytes.is_null()
            || bytes_len == 0
            || (seeds.is_null() && seeds_len > 0)
        {
            return Err(Error::InvalidArgument(
                "null or empty argument in tg_graph_subgraph_roaring".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let seed_slice = if seeds_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(seeds, seeds_len) }
        };
        let bytes = unsafe { slice::from_raw_parts(roaring_bytes, bytes_len) };
        let sub = g.subgraph_roaring(seed_slice, hops, bytes)?;
        unsafe {
            *out_graph = Box::into_raw(Box::new(TgGraph { inner: sub }));
        }
        Ok(())
    })
}

/// Breadth-First Search hop distances restricted strictly to vertices in `roaring_bytes`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_bfs_roaring(
    graph: *const TgGraph,
    source: u32,
    roaring_bytes: *const u8,
    bytes_len: usize,
    out_hops: *mut FFI_ArrowArray,
    out_hops_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_hops.is_null()
            || out_hops_schema.is_null()
            || roaring_bytes.is_null()
            || bytes_len == 0
        {
            return Err(Error::InvalidArgument(
                "null or empty argument in tg_graph_bfs_roaring".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let bytes = unsafe { slice::from_raw_parts(roaring_bytes, bytes_len) };
        let hops = g.bfs_roaring(source, bytes)?;
        let hops_column = hops.into_column()?;
        unsafe {
            hops_column.publish(out_hops, out_hops_schema);
        }
        Ok(())
    })
}

/// Leiden community detection restricted to vertices in `roaring_bytes` (`u32::MAX` outside).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_leiden_roaring(
    graph: *const TgGraph,
    resolution: f32,
    roaring_bytes: *const u8,
    bytes_len: usize,
    out_labels: *mut FFI_ArrowArray,
    out_labels_schema: *mut FFI_ArrowSchema,
    out_num_communities: *mut usize,
    out_modularity: *mut f64,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_labels.is_null()
            || out_labels_schema.is_null()
            || roaring_bytes.is_null()
            || bytes_len == 0
        {
            return Err(Error::InvalidArgument(
                "null or empty argument in tg_graph_leiden_roaring".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let bytes = unsafe { slice::from_raw_parts(roaring_bytes, bytes_len) };
        let res = g.leiden_roaring(resolution, bytes)?;
        let labels_column = res.labels.into_column()?;
        unsafe {
            if !out_num_communities.is_null() {
                *out_num_communities = res.num_communities;
            }
            if !out_modularity.is_null() {
                *out_modularity = res.modularity;
            }
            labels_column.publish(out_labels, out_labels_schema);
        }
        Ok(())
    })
}
