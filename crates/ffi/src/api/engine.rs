//! Engine configuration, cluster attachment, ABI version, and compile-time backend probes.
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

use std::panic::{AssertUnwindSafe, catch_unwind};
#[unsafe(no_mangle)]
pub extern "C" fn tg_set_engine(engine: TgEngine) -> TgStatus {
    ffi_guard(|| {
        if engine == TgEngine::Default {
            reset_engine();
        } else {
            set_engine(resolve_c_engine(engine)?);
        }
        Ok(())
    })
}

/// Clear any process-wide `tg_set_engine` override.
#[unsafe(no_mangle)]
pub extern "C" fn tg_reset_engine() {
    let _ = catch_unwind(AssertUnwindSafe(reset_engine));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_set_engine_name(engine_name: *const c_char) -> TgStatus {
    ffi_guard(|| {
        ensure_builtin_backends()?;
        let name = unsafe { cstr_to_str(engine_name, "engine_name")? };
        set_engine_by_name(name)
    })
}

/// Query the currently active engine name on the calling thread (`*out_name` must be freed via [`crate::tg_string_free`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_current_engine_name(out_name: *mut *mut c_char) -> TgStatus {
    ffi_guard(|| {
        if out_name.is_null() {
            return Err(Error::InvalidArgument("null out_name pointer".into()));
        }
        ensure_builtin_backends()?;
        let eng = current_engine()?;
        let raw = alloc_c_string(eng.as_str().to_string())?;
        unsafe {
            *out_name = raw;
        }
        Ok(())
    })
}

/// Serialize all registered backends, availability status, and supported operators as JSON
/// (`*out_json` must be freed via [`crate::tg_string_free`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_list_backends_json(out_json: *mut *mut c_char) -> TgStatus {
    ffi_guard(|| {
        if out_json.is_null() {
            return Err(Error::InvalidArgument("null out_json pointer".into()));
        }
        ensure_builtin_backends()?;
        let json = list_backends_json()?;
        let raw = alloc_c_string(json)?;
        unsafe {
            *out_json = raw;
        }
        Ok(())
    })
}

/// Register a `tg-distributed` peer-to-peer worker cluster in the global `BackendRegistry` under
/// `cluster_name` (pass NULL or `""` for `"distributed"`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_connect_cluster(
    peer_addrs: *const *const c_char,
    peer_count: usize,
    cluster_name: *const c_char,
) -> TgStatus {
    ffi_guard(|| {
        if peer_addrs.is_null() || peer_count == 0 {
            return Err(Error::InvalidArgument(
                "peer_addrs must be non-null and peer_count >= 1".into(),
            ));
        }
        let ptr_slice = unsafe { slice::from_raw_parts(peer_addrs, peer_count) };
        let mut peers = Vec::with_capacity(peer_count);
        for &p in ptr_slice {
            let s = unsafe { cstr_to_str(p, "peer_addr")? };
            peers.push(s.to_string());
        }
        let name_opt = parse_optional_string(cluster_name, "cluster_name")?;
        let _ = connect_cluster(peers, name_opt.as_deref())?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn tg_abi_version() -> u32 {
    catch_unwind(|| 2).unwrap_or(0)
}

/// Version of the linked library, taken from the crate manifest at compile time.
static VERSION_CSTR: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");

/// Return the `tg-ffi` crate version as a NUL-terminated static string.
///
/// The pointer stays valid for the lifetime of the process and is never null, so callers do not
/// free it. The value follows the Cargo manifest, which keeps it in step with the workspace version.
#[unsafe(no_mangle)]
pub extern "C" fn tg_version_string() -> *const c_char {
    catch_unwind(|| VERSION_CSTR.as_ptr().cast::<c_char>()).unwrap_or(std::ptr::null())
}

#[unsafe(no_mangle)]
pub extern "C" fn tg_has_postgres_backend() -> bool {
    catch_unwind(has_postgres_backend).unwrap_or(false)
}

/// Return `true` when `libtidegraph_ffi` was compiled with `--features redb`.
#[unsafe(no_mangle)]
pub extern "C" fn tg_has_redb_backend() -> bool {
    catch_unwind(has_redb_backend).unwrap_or(false)
}

/// Return `true` when `libtidegraph_ffi` was compiled with `--features object-store`.
#[unsafe(no_mangle)]
pub extern "C" fn tg_has_object_store_backend() -> bool {
    catch_unwind(has_object_store_backend).unwrap_or(false)
}
