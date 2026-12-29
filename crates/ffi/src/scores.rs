//! Fixed-width score output. Both C slots are published together on success.
//! The array owns the score storage independently of the graph and schema.
use super::columns::IntoColumn;
use super::{TgEngine, TgGraph, TgImplicitGraph, TgStatus, ffi_guard, resolve_c_engine};
use arrow::ffi::{FFI_ArrowArray, FFI_ArrowSchema};
use std::slice;
use tg_core::{Error, ResultBuffer};

fn score_column(scores: ResultBuffer<f32>) -> tg_core::Result<(FFI_ArrowArray, FFI_ArrowSchema)> {
    Ok(scores.into_column()?.into_pair())
}

unsafe fn export_scores(
    scores: ResultBuffer<f32>,
    out_scores: *mut FFI_ArrowArray,
    out_schema: *mut FFI_ArrowSchema,
) -> tg_core::Result<()> {
    let (array, schema) = score_column(scores)?;
    // SAFETY: callers supply independent, non-null, writable empty slots.
    unsafe {
        out_scores.write(array);
        out_schema.write(schema);
    }
    Ok(())
}

/// Compute Eigenvector Centrality on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_eigenvector_centrality(
    graph: *const TgGraph,
    max_iters: u32,
    tol: f32,
    engine: TgEngine,
    out_scores: *mut FFI_ArrowArray,
    out_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_scores.is_null() || out_schema.is_null() {
            return Err(Error::InvalidArgument("null pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let res = g.eigenvector_centrality_on(max_iters, tol, resolve_c_engine(engine)?)?;
        unsafe { export_scores(res.scores, out_scores, out_schema) }
    })
}

/// Compute Katz Centrality on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_katz_centrality(
    graph: *const TgGraph,
    alpha: f32,
    beta: f32,
    max_iters: u32,
    tol: f32,
    engine: TgEngine,
    out_scores: *mut FFI_ArrowArray,
    out_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_scores.is_null() || out_schema.is_null() {
            return Err(Error::InvalidArgument("null pointer".into()));
        }
        let g = unsafe { &(*graph).inner };
        let res = g.katz_centrality_on(alpha, beta, max_iters, tol, resolve_c_engine(engine)?)?;
        unsafe { export_scores(res.scores, out_scores, out_schema) }
    })
}

/// Compute PageRank on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_pagerank(
    graph: *const TgGraph,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    engine: TgEngine,
    out_scores: *mut FFI_ArrowArray,
    out_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || out_scores.is_null() || out_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_pagerank".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let res = g.pagerank_on(alpha, max_iters, tol_l1, resolve_c_engine(engine)?)?;
        unsafe { export_scores(res.scores, out_scores, out_schema) }
    })
}

/// Compute Personalized PageRank over `seeds` on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_ppr(
    graph: *const TgGraph,
    seeds: *const u32,
    seeds_len: usize,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    engine: TgEngine,
    out_scores: *mut FFI_ArrowArray,
    out_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || seeds.is_null() || out_scores.is_null() || out_schema.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_ppr".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let seed_slice = unsafe { slice::from_raw_parts(seeds, seeds_len) };
        let res = g.ppr_on(
            seed_slice,
            alpha,
            max_iters,
            tol_l1,
            resolve_c_engine(engine)?,
        )?;
        unsafe { export_scores(res.scores, out_scores, out_schema) }
    })
}

/// Zero-copy PageRank restricted strictly to vertices in `roaring_bytes` (`0.0` outside).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_pagerank_roaring(
    graph: *const TgGraph,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    roaring_bytes: *const u8,
    bytes_len: usize,
    out_scores: *mut FFI_ArrowArray,
    out_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_scores.is_null()
            || out_schema.is_null()
            || roaring_bytes.is_null()
            || bytes_len == 0
        {
            return Err(Error::InvalidArgument(
                "null or empty argument in tg_graph_pagerank_roaring".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let bytes = unsafe { slice::from_raw_parts(roaring_bytes, bytes_len) };
        let res = g.pagerank_roaring(alpha, max_iters, tol_l1, bytes)?;
        unsafe { export_scores(res.scores, out_scores, out_schema) }
    })
}

/// Zero-copy Personalized PageRank restricted strictly to vertices in `roaring_bytes`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_ppr_roaring(
    graph: *const TgGraph,
    seeds: *const u32,
    seeds_len: usize,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    roaring_bytes: *const u8,
    bytes_len: usize,
    out_scores: *mut FFI_ArrowArray,
    out_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_scores.is_null()
            || out_schema.is_null()
            || roaring_bytes.is_null()
            || bytes_len == 0
            || (seeds.is_null() && seeds_len > 0)
        {
            return Err(Error::InvalidArgument(
                "null or empty argument in tg_graph_ppr_roaring".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let seed_slice = if seeds_len == 0 {
            &[][..]
        } else {
            unsafe { slice::from_raw_parts(seeds, seeds_len) }
        };
        let bytes = unsafe { slice::from_raw_parts(roaring_bytes, bytes_len) };
        let res = g.ppr_roaring(seed_slice, alpha, max_iters, tol_l1, bytes)?;
        unsafe { export_scores(res.scores, out_scores, out_schema) }
    })
}

/// Run $O(N \cdot D)$ zero-edge PageRank (or Personalized PageRank when `seeds_len > 0`) on [`TgImplicitGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_implicit_graph_pagerank(
    implicit_graph: *const TgImplicitGraph,
    seeds: *const u32,
    seeds_len: usize,
    alpha: f32,
    max_iters: u32,
    tol_l1: f32,
    out_scores: *mut FFI_ArrowArray,
    out_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if (seeds_len > 0 && seeds.is_null())
            || implicit_graph.is_null()
            || out_scores.is_null()
            || out_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_implicit_graph_pagerank".into(),
            ));
        }
        let ig = unsafe { &(*implicit_graph).inner };
        let res = if !seeds.is_null() && seeds_len > 0 {
            let s = unsafe { slice::from_raw_parts(seeds, seeds_len) };
            ig.ppr(s, alpha, max_iters, tol_l1)?
        } else {
            ig.pagerank(alpha, max_iters, tol_l1)?
        };
        unsafe { export_scores(res.scores, out_scores, out_schema) }
    })
}

/// Compute Kleinberg `HITS` Hub & Authority scores on [`TgGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_hits(
    graph: *const TgGraph,
    max_iters: u32,
    tol: f32,
    engine: TgEngine,
    out_hubs: *mut FFI_ArrowArray,
    out_hubs_schema: *mut FFI_ArrowSchema,
    out_authorities: *mut FFI_ArrowArray,
    out_authorities_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null()
            || out_hubs.is_null()
            || out_hubs_schema.is_null()
            || out_authorities.is_null()
            || out_authorities_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_hits".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let res = g.hits_on(max_iters, tol, resolve_c_engine(engine)?)?;
        // Build both columns before publishing either one.
        let (hubs, hs) = score_column(res.hubs)?;
        let (authorities, aschema) = score_column(res.authorities)?;
        unsafe {
            out_hubs.write(hubs);
            out_hubs_schema.write(hs);
            out_authorities.write(authorities);
            out_authorities_schema.write(aschema);
        }
        Ok(())
    })
}

/// Run $O(N \cdot D)$ zero-edge HITS Hub & Authority iteration on [`TgImplicitGraph`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_implicit_graph_hits(
    implicit_graph: *const TgImplicitGraph,
    max_iters: u32,
    tol: f32,
    out_hubs: *mut FFI_ArrowArray,
    out_hubs_schema: *mut FFI_ArrowSchema,
    out_authorities: *mut FFI_ArrowArray,
    out_authorities_schema: *mut FFI_ArrowSchema,
) -> TgStatus {
    ffi_guard(|| {
        if implicit_graph.is_null()
            || out_hubs.is_null()
            || out_hubs_schema.is_null()
            || out_authorities.is_null()
            || out_authorities_schema.is_null()
        {
            return Err(Error::InvalidArgument(
                "null pointer in tg_implicit_graph_hits".into(),
            ));
        }
        let ig = unsafe { &(*implicit_graph).inner };
        let res = ig.hits(max_iters, tol)?;
        // Build both columns before publishing either one.
        let (hubs, hs) = score_column(res.hubs)?;
        let (authorities, aschema) = score_column(res.authorities)?;
        unsafe {
            out_hubs.write(hubs);
            out_hubs_schema.write(hs);
            out_authorities.write(authorities);
            out_authorities_schema.write(aschema);
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::{array::Float32Array, ffi::from_ffi};
    use tg_core::{CsrGraph, Resource::Host, ResourceBudget};

    #[test]
    fn arrow_owner_outlives_graph_and_schema() -> tg_core::Result<()> {
        let n = 256;
        let graph = CsrGraph::from_edges(Some(n), &[(0, 1, 1.), (1, 2, 1.)], true)?;
        let budget = ResourceBudget::new("ffi", [(Host, 1 << 20)]);
        let bytes = graph.estimated_heap_bytes();
        let graph = TgGraph {
            inner: tg_runtime::Graph::from_csr(
                graph.retain_import_quota(budget.reserve(&[(Host, bytes)])?)?,
            ),
        };
        let mut array = FFI_ArrowArray::empty();
        let mut schema = FFI_ArrowSchema::empty();
        let status = unsafe {
            tg_graph_pagerank(&graph, 0.5, 1, 0., TgEngine::Cpu, &mut array, &mut schema)
        };
        assert_eq!(status, TgStatus::Ok);
        drop(graph);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 4 * n);
        let imported = Float32Array::from(unsafe { from_ffi(array, &schema) }?);
        drop(schema);
        let retained = imported.slice(0, 3);
        drop(imported);
        assert_eq!(budget.usage(Host)?.resident_bytes, 4 * n);
        assert!(retained.value(1) > retained.value(0));
        drop(retained);
        assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
        Ok(())
    }
}
