use super::*;
use crate::{TgEngine, TgGraph, TgStatus};
use arrow::{
    array::UInt32Array,
    ffi::{FFI_ArrowArray, FFI_ArrowSchema, from_ffi},
};
use std::ptr;
use std::{ffi::CString, fs};
use tg_core::artifact::staging_dir;
use tg_runtime::{LoadMode, import_edges, import_ipc};

#[test]
fn whole_bfs_column_keeps_one_grant_after_graph_close() -> Result<(), Box<dyn std::error::Error>> {
    use tg_core::{CsrGraph, Resource::Host, ResourceBudget};
    let csr = CsrGraph::from_edges(Some(4), &[(0, 1, 1.), (1, 2, 1.)], true)?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new("bfs-ffi", [(Host, ((base + 28) * 5).div_ceil(4))]);
    let graph = TgGraph {
        inner: tg_runtime::Graph::from_csr(
            csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?,
        ),
    };
    let mut array = FFI_ArrowArray::empty();
    let mut schema = FFI_ArrowSchema::empty();
    // SAFETY: distinct writable slots, live graph and exactly one import.
    let distances = unsafe {
        assert_eq!(
            tg_graph_bfs(&graph, 0, TgEngine::Cpu, &mut array, &mut schema),
            TgStatus::Ok
        );
        UInt32Array::from(from_ffi(array, &schema)?)
    };
    assert_eq!(budget.usage(Host)?.peak_bytes, base + 28);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + 16);
    let last = distances.slice(2, 2);
    drop((graph, schema, distances));
    assert_eq!(last.values().as_ref(), &[2, u32::MAX]);
    assert_eq!(budget.usage(Host)?.resident_bytes, 16);
    drop(last);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn arrow_owner_pins_paged_distances_after_close() -> Result<(), Box<dyn std::error::Error>> {
    let root = staging_dir(&std::env::temp_dir())?;
    let scratch = staging_dir(&root)?;
    let prefix = root.join("graph");
    let path = CString::new(scratch.to_string_lossy().as_bytes())?;
    import_edges(Some(8193), &[(0, 2048, 1.), (2048, 8192, 1.)], true)?.export_ipc(&prefix)?;
    // First hold a materialized page, then hold a never-visited page.
    for target in 0..=1 {
        let graph = TgGraph {
            inner: import_ipc(&prefix, 128, LoadMode::Lazy)?,
        };
        let mut cursor = ptr::null_mut();
        let mut token = ptr::null_mut();
        // SAFETY: all slots are owned by this test. The graph and token stay
        // live through open. Each Arrow array is moved into from_ffi exactly once.
        unsafe {
            assert_eq!(tg_cancellation_new(&mut token), TgStatus::Ok);
            let opts = TgBatchOptions {
                version: TG_BATCH_OPTIONS_VERSION,
                struct_size: size_of::<TgBatchOptions>() as u32,
                flags: TG_BATCH_HOST_LIMIT | TG_BATCH_CACHE_LIMIT,
                host_limit_bytes: 20_000,
                scratch_limit_bytes: 0,
                chunk_cache_limit_bytes: 0,
                scratch_dir: path.as_ptr(),
                cancellation: token,
            };
            assert_eq!(
                tg_graph_bfs_open(&graph, 0, TgEngine::Cpu, &opts, &mut cursor),
                TgStatus::Ok
            );
            drop(graph);
            for page in 0..=target {
                let mut first = usize::MAX;
                let mut array = FFI_ArrowArray::empty();
                let mut schema = FFI_ArrowSchema::empty();
                assert_eq!(
                    tg_batch_next(cursor, &mut first, &mut array, &mut schema),
                    TgStatus::Ok
                );
                assert_eq!(first, page * 1024);
                let values = UInt32Array::from(from_ffi(array, &schema)?);
                drop(schema);
                let mut other = FFI_ArrowArray::empty();
                let mut other_schema = FFI_ArrowSchema::empty();
                let mut sentinel = usize::MAX;
                assert_eq!(
                    tg_batch_next(cursor, &mut sentinel, &mut other, &mut other_schema),
                    TgStatus::InvalidArgument
                );
                assert_eq!(sentinel, usize::MAX);
                if page == target {
                    assert_eq!(tg_cancel(token), TgStatus::Ok);
                    tg_cancellation_free(token);
                    tg_batch_free(cursor);
                    assert!(fs::read_dir(&scratch)?.next().is_some());
                    assert_eq!(values.len(), 1024);
                    assert_eq!(values.value(0), if page == 0 { 0 } else { u32::MAX });
                    assert!(values.values()[1..].iter().all(|&v| v == u32::MAX));
                    break;
                }
            }
        }
        assert!(fs::read_dir(&scratch)?.next().is_none());
    }
    fs::remove_dir_all(root)?;
    Ok(())
}
