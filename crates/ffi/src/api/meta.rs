//! Embedded `redb` ACID node dictionary & sequence watermark store (`TgMetaStore`).
#![allow(unused_imports)]

use crate::buffers::{TgByteBuffer, alloc_c_string, vec_u8_into_buf};
use crate::columns;
use crate::columns::{IntoColumn, retain, weighted_edges};
use crate::error::TgStatus;
use crate::guard::ffi_guard;
use crate::handles::{TgFeatureSet, TgGraph, TgImplicitGraph, TgMetaStore, TgVectorSet};
use crate::options::{
    TgBuildOptions, TgCatalogOptions, TgCsvEdgeOptions, TgEngine, TgFeatureLoadOptions,
    TgPgEdgeOptions, catalog_options, cstr_to_str, parse_build_opts, parse_csv_edge_opts,
    parse_feature_opts, parse_optional_path, parse_optional_string, parse_pg_edge_opts,
    resolve_c_engine,
};
use arrow::array::{Array, StructArray};
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi, to_ffi};
use std::ffi::CString;
use std::os::raw::c_char;
use std::path::Path;
use std::{ptr, slice};
use tg_core::{ArrowEdgeOpts, CsvEdgeOpts, Error, FeatureLoadOpts, PgEdgeOpts, RecordBatch};
use tg_distributed::connect_cluster;
use tg_runtime::VectorPrecision;
use tg_runtime::{
    CatalogSource, EdgeKernelSpec, Engine, ExecutionPlanner, FeatureSet, Graph, GraphSource,
    ImplicitFeatureMap, ImplicitGraph, LinkPredictionMetric, LoadMode, LocalMetaStore, MstOptions,
    NodeFeatureTable, PreflightOpts, PropagateSpec, QualityObjective, VectorSet, VizOpts,
    build_from_kernel_on, compact_to_ipc, current_engine, decode_roaring, encode_features_csr,
    encode_roaring, ensure_builtin_backends, export_csv, export_graphar, export_html_with,
    export_ipc, export_node_labels_pg, export_node_scores_pg, export_pg, has_object_store_backend,
    has_postgres_backend, has_redb_backend, import_csr, import_csv, import_csv_with, import_edges,
    import_graphar, import_graphar_uri, import_ipc, import_pg, import_pg_with,
    import_temporal_edges, import_typed_edges, list_backends_json, load_features_csv,
    load_features_parquet, load_vectors, load_vectors_pg, preflight_import, reset_engine,
    resolve_engine, set_engine, set_engine_by_name,
};

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_store_open(
    db_path: *const c_char,
    out_store: *mut *mut TgMetaStore,
) -> TgStatus {
    ffi_guard(|| {
        if out_store.is_null() {
            return Err(Error::InvalidArgument(
                "null out_store in tg_meta_store_open".into(),
            ));
        }
        let p = unsafe { cstr_to_str(db_path, "db_path")? };
        let store = LocalMetaStore::open(Path::new(p))?;
        unsafe {
            *out_store = Box::into_raw(Box::new(TgMetaStore { inner: store }));
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_intern_nodes(
    store: *const TgMetaStore,
    keys: *const *const c_char,
    keys_len: usize,
    out_ids: *mut FFI_ArrowArray,
    out_ids_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null()
            || out_ids.is_null()
            || out_ids_schema.is_null()
            || (keys.is_null() && keys_len > 0)
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_meta_intern_nodes".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        let mut refs = Vec::with_capacity(keys_len);
        if keys_len > 0 {
            let ptrs = unsafe { slice::from_raw_parts(keys, keys_len) };
            for &kp in ptrs {
                refs.push(unsafe { cstr_to_str(kp, "key")? });
            }
        }
        let ids = s.intern_nodes(&refs)?;
        let ids_column = columns::retain(tg_core::process_budget(), ids)?;
        unsafe {
            ids_column.publish(out_ids, out_ids_schema);
        }
        Ok(())
    })
}

/// Resolve an external vertex key to its dense `u32` ID (`*out_found == false` if absent).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_lookup_id(
    store: *const TgMetaStore,
    key: *const c_char,
    out_found: *mut bool,
    out_id: *mut u32,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null() || out_found.is_null() || out_id.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_meta_lookup_id".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        let k = unsafe { cstr_to_str(key, "key")? };
        match s.lookup_id(k)? {
            Some(id) => unsafe {
                *out_found = true;
                *out_id = id;
            },
            None => unsafe {
                *out_found = false;
                *out_id = 0;
            },
        }
        Ok(())
    })
}

/// Resolve a dense `u32` vertex ID back to its external key (`*out_key` freed via [`crate::tg_string_free`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_lookup_key(
    store: *const TgMetaStore,
    node_id: u32,
    out_found: *mut bool,
    out_key: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null() || out_found.is_null() || out_key.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_meta_lookup_key".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        match s.lookup_key(node_id)? {
            Some(k) => {
                let raw = alloc_c_string(k)?;
                unsafe {
                    *out_found = true;
                    *out_key = raw;
                }
            }
            None => unsafe {
                *out_found = false;
                *out_key = ptr::null_mut();
            },
        }
        Ok(())
    })
}

/// Total number of unique vertices currently interned in `store`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_num_nodes(
    store: *const TgMetaStore,
    out_num_nodes: *mut u32,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null() || out_num_nodes.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_meta_num_nodes".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        let count = s.num_interned_nodes()?;
        unsafe {
            *out_num_nodes = count;
        }
        Ok(())
    })
}

/// Persist the latest upstream change sequence (`last_seq_id`) and optional snapshot file path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_set_watermark(
    store: *const TgMetaStore,
    graph_name: *const c_char,
    last_seq_id: i64,
    snapshot_path: *const c_char,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null() {
            return Err(Error::InvalidArgument(
                "null store in tg_meta_set_watermark".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        let gname = unsafe { cstr_to_str(graph_name, "graph_name")? };
        let snap = parse_optional_string(snapshot_path, "snapshot_path")?;
        s.set_watermark(gname, last_seq_id, snap.as_deref())
    })
}

/// Read persisted watermark JSON for `graph_name` (`*out_json == NULL` if absent; free via [`crate::tg_string_free`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_get_watermark_json(
    store: *const TgMetaStore,
    graph_name: *const c_char,
    out_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null() || out_json.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_meta_get_watermark_json".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        let gname = unsafe { cstr_to_str(graph_name, "graph_name")? };
        match s.get_watermark(gname)? {
            Some(wm) => {
                let json = serde_json::to_string(&wm).map_err(|e| {
                    Error::InvalidArgument(format!("failed to serialize watermark JSON: {}", e))
                })?;
                let raw = alloc_c_string(json)?;
                unsafe {
                    *out_json = raw;
                }
            }
            None => unsafe {
                *out_json = ptr::null_mut();
            },
        }
        Ok(())
    })
}

/// Intern external string/UUID vertex keys scoped to multi-tenant `space_id`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_intern_space_nodes(
    store: *const TgMetaStore,
    space_id: *const c_char,
    keys: *const *const c_char,
    keys_len: usize,
    out_ids: *mut FFI_ArrowArray,
    out_ids_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null()
            || out_ids.is_null()
            || out_ids_schema.is_null()
            || (keys_len > 0 && keys.is_null())
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_meta_intern_space_nodes".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        let sid = unsafe { cstr_to_str(space_id, "space_id")? };
        let mut refs = Vec::with_capacity(keys_len);
        if keys_len > 0 {
            let raw_slice = unsafe { slice::from_raw_parts(keys, keys_len) };
            for &ptr_k in raw_slice {
                refs.push(unsafe { cstr_to_str(ptr_k, "keys[i]")? });
            }
        }
        let ids = s.intern_space_nodes(sid, &refs)?;
        let ids_column = columns::retain(tg_core::process_budget(), ids)?;
        unsafe {
            ids_column.publish(out_ids, out_ids_schema);
        }
        Ok(())
    })
}

/// Batch-resolve `ids` (`u32`) back to external vertex keys inside `space_id` (`O(K log N)`).
/// Free `*out_keys` via [`crate::tg_node_names_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_resolve_space_nodes(
    store: *const TgMetaStore,
    space_id: *const c_char,
    ids: *const u32,
    ids_len: usize,
    out_keys: *mut *mut *mut c_char,
    out_count: *mut usize,
) -> TgStatus {
    ffi_guard(|| {
        if store.is_null()
            || out_keys.is_null()
            || out_count.is_null()
            || (ids_len > 0 && ids.is_null())
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_meta_resolve_space_nodes".into(),
            ));
        }
        let s = unsafe { &(*store).inner };
        let sid = unsafe { cstr_to_str(space_id, "space_id")? };
        let id_slice = if ids_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(ids, ids_len) }
        };
        let keys = s.resolve_space_nodes(sid, id_slice)?;
        let count = keys.len();
        if count == 0 {
            unsafe {
                *out_count = 0;
                *out_keys = ptr::null_mut();
            }
            return Ok(());
        }
        let mut pointers: Vec<*mut c_char> = keys
            .into_iter()
            .map(|k| {
                CString::new(k.replace('\0', " "))
                    .map(CString::into_raw)
                    .unwrap_or(ptr::null_mut())
            })
            .collect();
        pointers.shrink_to_fit();
        let raw = Box::into_raw(pointers.into_boxed_slice()) as *mut *mut c_char;
        unsafe {
            *out_count = count;
            *out_keys = raw;
        }
        Ok(())
    })
}
