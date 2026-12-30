//! Runtime admission and workspace management for CPU `K-core`, `LPA`, and `Triangles`.
//! Non-CPU plugins (`wgpu`, `distributed`, custom registrations) own their full execution.

use super::{Graph, batches::BatchOptions};
use std::sync::atomic::AtomicU64;
use tg_backend::{
    AnalyticsOp, CommunityResult, Engine, TriangleResult,
    community::{Entry, KCoreCsrWork, KCoreStreamWork, Kernel, Kind, LpaCsrWork, LpaStreamWork},
    lpa::{initial, score_csr, score_disk},
    resolve_engine,
    symmetric::Rows,
    triangles::{Dag, Intersection, stream, summary},
};
use tg_core::{CancellationToken, Error, Resource, Result, ResultBuffer, Workspace};
use tg_model::GraphView;

#[cfg(test)]
mod tests;

fn overflow() -> Error {
    Error::InvalidArgument("community workspace overflow".into())
}

fn mismatch() -> Error {
    Error::Internal("community kernel does not match the bound operation or input".into())
}

fn empty<T>(capacity: usize) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(capacity)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    Ok(out)
}

struct BoxedIntersection(Box<dyn Intersection>);

impl Intersection for BoxedIntersection {
    fn push(&mut self, edge: (u32, u32), a: &[u32], b: &[u32], counts: &mut [u64]) -> Result<()> {
        self.0.push(edge, a, b, counts)
    }

    fn finish(&mut self, counts: &mut [u64]) -> Result<()> {
        self.0.finish(counts)
    }
}

fn execute_triangles(view: &GraphView<'_>, kernel: Kernel) -> Result<TriangleResult> {
    match kernel.entry {
        Entry::TrianglesCsr(run) => {
            let graph = view.as_csr().ok_or_else(mismatch)?;
            let n = graph.num_nodes;
            let dag = Dag::new(graph)?;
            let output = graph.resource_budget().reserve_output::<[u32; 3]>(n)?;
            let mut counts = empty::<AtomicU64>(n)?;
            counts.resize_with(n, || AtomicU64::new(0));
            // Optional local membership bitmaps, never an N by N matrix.
            // A refusal leaves the ordered projection and counts untouched.
            let mut masks =
                if dag.indices.len() >= 4096 && dag.indptr.windows(2).any(|p| p[1] - p[0] >= 128) {
                    let lanes = rayon::current_num_threads().saturating_mul(4).min(n);
                    Workspace::new(graph.resource_budget()).try_alloc_spare(lanes, [0u64; 64])?
                } else {
                    None
                };
            run(&dag, &counts, masks.as_deref_mut().unwrap_or_default());
            drop(masks);
            let degrees = dag.into_degrees();
            let raw_counts: Vec<u64> = counts.into_iter().map(AtomicU64::into_inner).collect();
            summary(raw_counts, &degrees, output)
        }
        Entry::TrianglesStream(make_intersection) => {
            let disk = view.as_catalog().ok_or_else(mismatch)?;
            stream(disk, |_, _| Ok(BoxedIntersection(make_intersection())))
        }
        _ => Err(mismatch()),
    }
}

impl Graph {
    /// Parallel weighted Label Propagation (`lpa`, `[Heuristic]` iterative neighbor-weight voting).
    pub fn lpa(&self, max_iters: u32) -> Result<CommunityResult> {
        self.lpa_on(max_iters, resolve_engine(None)?)
    }

    /// Label Propagation with explicit [`Engine`].
    pub fn lpa_on(&self, max_iters: u32, engine: Engine) -> Result<CommunityResult> {
        let view = self.view()?;
        let kind = if view.as_catalog().is_some() {
            Kind::LpaStream
        } else {
            Kind::LpaCsr
        };
        let (owner, kernel) =
            crate::global_registry().resolve_community(&engine, AnalyticsOp::Lpa, kind, &view)?;
        let Some(kernel) = kernel else {
            let out = owner.lpa(&view, max_iters)?;
            if out.labels.len() != view.num_nodes() {
                return Err(Error::InvalidArgument(
                    "lpa backend returned the wrong node count".into(),
                ));
            }
            return Ok(out);
        };
        let n = view.num_nodes();
        if n == 0 {
            return Ok(CommunityResult {
                labels: ResultBuffer::default(),
                num_communities: 0,
                modularity: 0.0,
            });
        }
        match kernel.entry {
            Entry::LpaCsr(run) => {
                let graph = view.as_csr().ok_or_else(mismatch)?;
                let col_bytes = n.checked_mul(size_of::<u32>()).ok_or_else(overflow)?;
                let pair_bytes = col_bytes.checked_mul(2).ok_or_else(overflow)?;
                let (incoming, mut quota) = if graph.directed {
                    let (csc, q) = graph.incoming_csc_with_workspace(pair_bytes)?;
                    (Some(csc), q)
                } else {
                    (
                        None,
                        graph.resource_budget().reserve_output::<u8>(pair_bytes)?,
                    )
                };
                let output_quota = quota.split(Resource::Host, col_bytes)?;
                let (mut current, mut next) = initial(n)?;
                let groups = {
                    let width = n.div_ceil(rayon::current_num_threads().max(1));
                    let maxima: Vec<usize> = (0..n)
                        .step_by(width)
                        .map(|first| {
                            (first..(first + width).min(n))
                                .map(|u| {
                                    (graph.indptr[u + 1] - graph.indptr[u]) as usize
                                        + incoming
                                            .as_ref()
                                            .map_or(0, |r| r.indptr[u + 1] - r.indptr[u])
                                })
                                .max()
                                .unwrap_or_default()
                        })
                        .collect();
                    let total_slots = maxima
                        .iter()
                        .try_fold(0usize, |acc, &m| acc.checked_add(m))
                        .ok_or_else(overflow)?;
                    let _scratch = graph
                        .resource_budget()
                        .reserve_output::<(u32, f32)>(total_slots)?;
                    let mut row_buffers = maxima
                        .into_iter()
                        .map(empty::<(u32, f32)>)
                        .collect::<Result<Vec<_>>>()?;
                    run(
                        graph,
                        incoming.as_deref(),
                        max_iters,
                        LpaCsrWork {
                            current: &mut current,
                            next: &mut next,
                            chunk_width: width,
                            row_buffers: &mut row_buffers,
                        },
                    )
                };
                drop(incoming);
                drop(next);
                drop(quota);
                let labels = output_quota.into_buffer(current)?;
                score_csr(graph, labels, groups)
            }
            Entry::LpaStream(run) => {
                let disk = view.as_catalog().ok_or_else(mismatch)?;
                let budget = disk.resource_budget();
                let output_quota = budget.reserve_output::<u32>(n)?;
                let _next_quota = budget.reserve_output::<u32>(n)?;
                let (mut current, mut next) = initial(n)?;
                let groups = {
                    let mut rows = Rows::new(disk)?;
                    let max_row = rows.max_row();
                    let _scratch = budget.reserve_output::<(u32, f32)>(max_row)?;
                    let mut row_buffer = empty::<(u32, f32)>(max_row)?;
                    run(
                        &mut rows,
                        disk.directed,
                        max_iters,
                        LpaStreamWork {
                            current: &mut current,
                            next: &mut next,
                            row_buffer: &mut row_buffer,
                        },
                    )?
                };
                drop(next);
                drop(_next_quota);
                let labels = output_quota.into_buffer(current)?;
                score_disk(disk, labels, groups)
            }
            _ => Err(mismatch()),
        }
    }

    /// Batagelj-Zaversnik $O(N + |E|)$ K-Core decomposition.
    pub fn k_core(&self) -> Result<ResultBuffer<u32>> {
        self.k_core_on(resolve_engine(None)?)
    }

    /// K-Core decomposition with explicit [`Engine`].
    pub fn k_core_on(&self, engine: Engine) -> Result<ResultBuffer<u32>> {
        self.k_core_internal(engine, CancellationToken::default())
    }

    /// K-Core decomposition with explicit [`BatchOptions`] (engine and task cancellation).
    pub fn k_core_with(&self, options: &BatchOptions) -> Result<ResultBuffer<u32>> {
        let engine = resolve_engine(options.engine.clone())?;
        self.k_core_internal(engine, options.cancellation.clone())
    }

    fn k_core_internal(
        &self,
        engine: Engine,
        cancel: CancellationToken,
    ) -> Result<ResultBuffer<u32>> {
        cancel.check()?;
        let view = self.view()?;
        let kind = if view.as_catalog().is_some() {
            Kind::KCoreStream
        } else {
            Kind::KCoreCsr
        };
        let (owner, kernel) =
            crate::global_registry().resolve_community(&engine, AnalyticsOp::KCore, kind, &view)?;
        let n = view.num_nodes();
        let Some(kernel) = kernel else {
            let out = owner.k_core(&view)?;
            if out.len() != n {
                return Err(Error::InvalidArgument(
                    "k_core backend returned the wrong node count".into(),
                ));
            }
            return Ok(out);
        };
        if n == 0 {
            return Ok(ResultBuffer::default());
        }
        match kernel.entry {
            Entry::KCoreCsr(run) => {
                let graph = view.as_csr().ok_or_else(mismatch)?;
                let min_words = n
                    .checked_mul(4)
                    .and_then(|v| v.checked_add(1))
                    .ok_or_else(overflow)?;
                let min_bytes = min_words
                    .checked_mul(size_of::<u32>())
                    .ok_or_else(overflow)?;
                let incoming = if graph.directed {
                    let (csc, guard) = graph.incoming_csc_with_workspace(min_bytes)?;
                    drop(guard);
                    Some(csc)
                } else {
                    None
                };
                let ws = Workspace::with_cancellation(graph.resource_budget(), cancel);
                let mut degrees = ws.alloc_filled(n, 0u32)?;
                let mut seen = ws.alloc_filled(n, u32::MAX)?;
                run(
                    graph,
                    incoming.as_deref(),
                    KCoreCsrWork {
                        workspace: &ws,
                        degrees: &mut degrees,
                        seen: &mut seen,
                    },
                )?;
                drop((incoming, seen));
                degrees.into_result()
            }
            Entry::KCoreStream(run) => {
                let disk = view.as_catalog().ok_or_else(mismatch)?;
                let ws = Workspace::with_cancellation(disk.resource_budget(), cancel);
                let mut core = ws.alloc_filled(n, u32::MAX)?;
                let mut seen = ws.alloc_filled(n, u32::MAX)?;
                let mut rows = Rows::new(disk)?;
                run(
                    &mut rows,
                    KCoreStreamWork {
                        workspace: &ws,
                        core: &mut core,
                        seen: &mut seen,
                    },
                )?;
                drop((rows, seen));
                core.into_result()
            }
            _ => Err(mismatch()),
        }
    }

    /// Degree-Ordered DAG Wedge Intersection triangle counting & local/global clustering coefficients.
    pub fn triangles(&self) -> Result<TriangleResult> {
        self.triangles_on(resolve_engine(None)?)
    }

    /// Triangle counting & clustering coefficients with explicit [`Engine`].
    pub fn triangles_on(&self, engine: Engine) -> Result<TriangleResult> {
        let view = self.view()?;
        let kind = if view.as_catalog().is_some() {
            Kind::TrianglesStream
        } else {
            Kind::TrianglesCsr
        };
        let (owner, kernel) = crate::global_registry().resolve_community(
            &engine,
            AnalyticsOp::Triangles,
            kind,
            &view,
        )?;
        match kernel {
            Some(kernel) => execute_triangles(&view, kernel),
            None => owner.triangles(&view),
        }
    }

    /// Per-vertex local clustering coefficients (`length == num_nodes`).
    pub fn clustering_coefficient(&self) -> Result<ResultBuffer<f32>> {
        self.clustering_coefficient_on(resolve_engine(None)?)
    }

    /// Per-vertex local clustering coefficients with explicit [`Engine`].
    pub fn clustering_coefficient_on(&self, engine: Engine) -> Result<ResultBuffer<f32>> {
        let view = self.view()?;
        let kind = if view.as_catalog().is_some() {
            Kind::TrianglesStream
        } else {
            Kind::TrianglesCsr
        };
        let (owner, kernel) = crate::global_registry().resolve_community(
            &engine,
            AnalyticsOp::ClusteringCoefficient,
            kind,
            &view,
        )?;
        match kernel {
            Some(kernel) => Ok(execute_triangles(&view, kernel)?.local_clustering),
            None => owner.clustering_coefficient(&view),
        }
    }
}
