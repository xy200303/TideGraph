//! Bind a single synchronous PageRank kernel for all iterations. Keep the
//! random-write accumulator in RAM when possible, spilling sequential scores first.
mod column;
#[cfg(test)]
mod tests;
use super::{
    BatchCursor, BatchExecution, BatchOptions, ExecutionPlanner, Graph,
    batches::{Values, admit_with_retry, filled},
};
use serde::Serialize;
use std::{path::PathBuf, sync::Arc};
use tg_backend::{
    AnalyticsPlugin, PageRankEntry, PageRankParams, PageRankStorage, PageRankWork,
    pagerank::RankRows, resolve_engine_with_source,
};
use tg_core::{
    DiskGraphCatalog, Error, Resource, Result,
    catalog::ChunkWindow,
    workspace::{PAGE_NODES, PageLayout, VertexPages},
};
use tg_model::BackingKind;

pub type PageRankExecution = BatchExecution<PageRankPlan, PageRankWork>;
pub type PageRankCursor = BatchCursor<f32, PageRankPlan, PageRankWork>;

#[derive(Debug, Serialize)]
pub struct PageRankPlan {
    #[serde(flatten)]
    pub binding: super::KernelBinding,
    pub params: PageRankParams,
    pub nodes: usize,
    pub storage: PageRankStorage,
    pub batch_nodes: usize,
    pub window_bytes: usize,
    pub edge_page_entries: Option<usize>,
    pub score_bytes: usize,
    pub accumulator_bytes: usize,
    pub score_frames: usize,
    pub accumulator_frames: usize,
    pub chunk_cache_limit_bytes: usize,
    pub minimum_host_bytes: usize,
    pub peak_host_bytes: usize,
    pub scratch_bytes: usize,
    pub memory_watermark_pct: u8,
    pub available_host_bytes: Option<usize>,
}

impl PageRankPlan {
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

#[derive(Clone, Copy)]
enum Layout {
    Flat,
    Scores(PageLayout<f32>),
    Both(PageLayout<f32>, PageLayout<f64>),
}

struct Bound {
    plan: PageRankPlan,
    layout: Layout,
    entry: PageRankEntry,
    root: PathBuf,
    _owner: Arc<dyn AnalyticsPlugin>,
}

fn overflow() -> Error {
    Error::InvalidArgument("PageRank workspace size overflow".into())
}

/// Score and accumulator columns coexist during a synchronous iteration.
pub(super) fn column_bytes(nodes: usize) -> Result<(usize, usize)> {
    Ok((
        nodes.checked_mul(size_of::<f32>()).ok_or_else(overflow)?,
        nodes.checked_mul(size_of::<f64>()).ok_or_else(overflow)?,
    ))
}

/// Prefer contiguous state. Only spill a column if shrinking the input
/// cannot keep it resident. A complete block allows reuse across rounds.
fn window(disk: Option<&DiskGraphCatalog>, room: usize) -> Result<(usize, Option<usize>)> {
    let Some(disk) = disk else {
        return Ok((0, None));
    };
    let block = disk.single_window_bytes()?;
    if room < block
        && let Some(scan) = disk.fit_weighted_scan(room)?
    {
        return Ok((scan.window_bytes()?, Some(scan.page_entries())));
    }
    Ok((block, None))
}

impl ExecutionPlanner {
    fn bind_pagerank(
        &self,
        graph: &Graph,
        params: PageRankParams,
        opts: &BatchOptions,
        column: Option<(Arc<dyn AnalyticsPlugin>, tg_backend::PageRankKernel, u64)>,
    ) -> Result<Bound> {
        params.validate()?;
        if column.is_none() && graph.needs_csr_compaction() {
            return Err(Error::BackendUnsupported {
                backend: "PageRank batches".into(),
                algorithm: "pagerank".into(),
                reason: "compact pending updates before ordered traversal".into(),
            });
        }
        let nodes = graph.num_nodes();
        let catalog = graph.as_disk_catalog_arc();
        let backing = if catalog.is_some() {
            BackingKind::DiskScanned
        } else {
            BackingKind::InMemory
        };
        let (engine, engine_source) = resolve_engine_with_source(opts.engine.clone())?;
        let (score_bytes, accumulator_bytes) = column_bytes(nodes)?;
        let flat = score_bytes
            .checked_add(accumulator_bytes)
            .ok_or_else(overflow)?;
        let (memory_watermark_pct, available_host_bytes) =
            self.batch_capacity(opts.host_limit_bytes)?;
        let available = available_host_bytes.unwrap_or(0);
        let (mut window_bytes, mut edge_page_entries) =
            window(catalog.as_deref(), available.saturating_sub(flat))?;
        let layout = if flat.saturating_add(window_bytes) <= available
            || catalog.is_none()
            || column.is_some()
            || nodes == 0
        {
            Layout::Flat
        } else {
            let score_min = PageLayout::<f32>::fit(nodes, 0)?.minimum_bytes();
            let hybrid = score_min
                .checked_add(accumulator_bytes)
                .ok_or_else(overflow)?;
            (window_bytes, edge_page_entries) =
                window(catalog.as_deref(), available.saturating_sub(hybrid))?;
            if hybrid.saturating_add(window_bytes) <= available {
                Layout::Scores(PageLayout::fit(
                    nodes,
                    available - window_bytes - accumulator_bytes,
                )?)
            } else {
                let both = score_min
                    .checked_add(PageLayout::<f64>::fit(nodes, 0)?.minimum_bytes())
                    .ok_or_else(overflow)?;
                (window_bytes, edge_page_entries) =
                    window(catalog.as_deref(), available.saturating_sub(both))?;
                let room = available.saturating_sub(window_bytes);
                let incoming = PageLayout::<f64>::fit(nodes, room.saturating_sub(score_min))?;
                let scores =
                    PageLayout::<f32>::fit(nodes, room.saturating_sub(incoming.peak_bytes()))?;
                Layout::Both(scores, incoming)
            }
        };
        let (storage, score_layout, acc_layout) = match layout {
            Layout::Flat => (PageRankStorage::Resident, None, None),
            Layout::Scores(s) => (PageRankStorage::PagedScores, Some(s), None),
            Layout::Both(s, a) => (PageRankStorage::Paged, Some(s), Some(a)),
        };
        let (owner, kernel, backend_generation) = match column {
            Some(bound) => bound,
            None => crate::global_registry().resolve_pagerank_batches(
                &engine,
                backing,
                graph.num_edges(),
                graph.backend_cache(),
                storage,
            )?,
        };
        let sum_host = |s: usize, a: usize| {
            s.checked_add(a)
                .and_then(|v| v.checked_add(window_bytes))
                .ok_or_else(overflow)
        };
        let minimum_host_bytes = sum_host(
            score_layout.map_or(score_bytes, PageLayout::minimum_bytes),
            acc_layout.map_or(accumulator_bytes, PageLayout::minimum_bytes),
        )?;
        let state_peak = sum_host(
            score_layout.map_or(score_bytes, PageLayout::peak_bytes),
            acc_layout.map_or(accumulator_bytes, PageLayout::peak_bytes),
        )?;
        let scratch_bytes = score_layout
            .map_or(0, PageLayout::scratch_bytes)
            .checked_add(acc_layout.map_or(0, PageLayout::scratch_bytes))
            .ok_or_else(overflow)?;
        let root = opts.scratch_dir.clone().unwrap_or_else(std::env::temp_dir);
        self.check_batch(
            minimum_host_bytes,
            available_host_bytes,
            scratch_bytes,
            opts.scratch_limit_bytes,
            &root,
        )?;
        let chunk_cache_limit_bytes = catalog
            .as_ref()
            .filter(|_| edge_page_entries.is_none())
            .map_or(0, |disk| {
                disk.scan_cache_limit(
                    window_bytes,
                    available_host_bytes.unwrap_or(0).saturating_sub(state_peak),
                    opts.chunk_cache_limit_bytes,
                    params.max_iters,
                )
            });
        let plan = PageRankPlan {
            binding: super::KernelBinding::new(
                &engine,
                engine_source,
                owner.as_ref(),
                backend_generation,
                kernel.name,
                kernel.contract_version,
            ),
            params,
            nodes,
            storage,
            batch_nodes: PAGE_NODES,
            window_bytes,
            edge_page_entries,
            score_bytes,
            accumulator_bytes,
            score_frames: score_layout.map_or(0, PageLayout::max_frames),
            accumulator_frames: acc_layout.map_or(0, PageLayout::max_frames),
            chunk_cache_limit_bytes,
            minimum_host_bytes,
            peak_host_bytes: state_peak
                .checked_add(chunk_cache_limit_bytes)
                .ok_or_else(overflow)?,
            scratch_bytes,
            memory_watermark_pct,
            available_host_bytes,
        };
        Ok(Bound {
            plan,
            layout,
            entry: kernel.entry,
            root,
            _owner: owner,
        })
    }

    pub fn explain_pagerank_batches(
        &self,
        graph: &Graph,
        params: PageRankParams,
        opts: BatchOptions,
    ) -> Result<PageRankPlan> {
        Ok(self.bind_pagerank(graph, params, &opts, None)?.plan)
    }

    pub fn open_pagerank_cursor(
        &self,
        graph: &Graph,
        params: PageRankParams,
        opts: BatchOptions,
    ) -> Result<PageRankCursor> {
        opts.cancellation.check()?;
        let mut bound = self.bind_pagerank(graph, params, &opts, None)?;
        let (scores, work) = self.execute_rank(graph, &mut bound, &opts.cancellation, None)?;
        Ok(PageRankCursor::new(
            bound.plan.nodes,
            scores,
            opts.cancellation,
            bound.plan,
            work,
        ))
    }

    fn execute_rank(
        &self,
        graph: &Graph,
        bound: &mut Bound,
        cancel: &tg_core::CancellationToken,
        seeds: Option<&[u32]>,
    ) -> Result<(Values<f32>, PageRankWork)> {
        cancel.check()?;
        let n = bound.plan.nodes;
        if n == 0 {
            return Ok((
                Values::Empty,
                PageRankWork {
                    converged: true,
                    ..Default::default()
                },
            ));
        }
        let root = &bound.root;
        let mut quota = admit_with_retry(
            &mut bound.plan,
            |p| self.reserve_batch(p.minimum_host_bytes, p.scratch_bytes, root),
            |p, available| {
                if !graph.is_disk_scanned() {
                    return Ok(false);
                }
                let fixed = p.minimum_host_bytes - p.window_bytes;
                let (bytes, entries) =
                    window(Some(graph.disk_catalog()?), available.saturating_sub(fixed))?;
                if bytes >= p.window_bytes || fixed.saturating_add(bytes) > available {
                    return Ok(false);
                }
                p.peak_host_bytes -= p.chunk_cache_limit_bytes + (p.window_bytes - bytes);
                p.minimum_host_bytes = fixed + bytes;
                p.window_bytes = bytes;
                p.edge_page_entries = entries;
                p.chunk_cache_limit_bytes = 0;
                p.available_host_bytes = Some(available);
                Ok(true)
            },
        )?;
        let plan = &bound.plan;
        let params = plan.params;
        let entry = bound.entry;
        let initial = 1.0 / n as f32;
        let view = graph.view()?;
        let mismatch = || Error::Internal("PageRank input does not match bound layout".into());
        let mut window;
        let rows = if let Some(disk) = view.as_catalog() {
            if let Some(entries) = plan.edge_page_entries {
                let scan = disk
                    .fit_weighted_scan(plan.window_bytes)?
                    .filter(|s| s.page_entries() == entries)
                    .ok_or_else(mismatch)?;
                Some(RankRows::Pages(scan))
            } else {
                window = ChunkWindow::new(disk, &self.budget, plan.chunk_cache_limit_bytes);
                Some(RankRows::Chunks(&mut window))
            }
        } else {
            None
        };
        let (scores, work) = match bound.layout {
            Layout::Flat => {
                let mut scores = quota.take_buffer(filled(n, initial, cancel)?)?;
                let mut incoming = filled(n, 0.0_f64, cancel)?;
                let _incoming = quota
                    .split(Resource::Host, plan.accumulator_bytes)?
                    .into_resident(plan.accumulator_bytes)?;
                let work = match entry {
                    PageRankEntry::Csr(run) => run(
                        view.as_csr().ok_or_else(mismatch)?,
                        params,
                        cancel,
                        &mut scores,
                        &mut incoming,
                    )?,
                    PageRankEntry::Chunks(run) => run(
                        rows.ok_or_else(mismatch)?,
                        params,
                        cancel,
                        &mut scores,
                        &mut incoming,
                        seeds,
                    )?,
                    _ => return Err(mismatch()),
                };
                (Values::Flat(scores), work)
            }
            Layout::Scores(s) => {
                let PageRankEntry::PagedScores(run) = entry else {
                    return Err(mismatch());
                };
                let mut incoming = filled(n, 0.0_f64, cancel)?;
                let _incoming = quota
                    .split(Resource::Host, plan.accumulator_bytes)?
                    .into_resident(plan.accumulator_bytes)?;
                let mut scores = VertexPages::new(s, initial, root, &mut quota)?;
                let work = run(
                    rows.ok_or_else(mismatch)?,
                    params,
                    cancel,
                    &mut scores,
                    &mut incoming,
                )?;
                (Values::Paged(Box::new(scores)), work)
            }
            Layout::Both(s, a) => {
                let PageRankEntry::Paged(run) = entry else {
                    return Err(mismatch());
                };
                let mut incoming = VertexPages::new(a, 0.0_f64, root, &mut quota)?;
                let mut scores = VertexPages::new(s, initial, root, &mut quota)?;
                let work = run(
                    rows.ok_or_else(mismatch)?,
                    params,
                    cancel,
                    &mut scores,
                    &mut incoming,
                )?;
                (Values::Paged(Box::new(scores)), work)
            }
        };
        cancel.check()?;
        Ok((scores, work))
    }

    pub fn run_pagerank_batches(
        &self,
        graph: &Graph,
        params: PageRankParams,
        opts: BatchOptions,
        emit: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<PageRankExecution> {
        self.open_pagerank_cursor(graph, params, opts)?
            .consume(emit)
    }
}

impl Graph {
    pub fn explain_pagerank_batches(
        &self,
        params: PageRankParams,
        opts: BatchOptions,
    ) -> Result<PageRankPlan> {
        self.batch_planner()?
            .explain_pagerank_batches(self, params, opts)
    }

    pub fn pagerank_cursor(
        &self,
        params: PageRankParams,
        opts: BatchOptions,
    ) -> Result<PageRankCursor> {
        self.batch_planner()?
            .open_pagerank_cursor(self, params, opts)
    }

    pub fn pagerank_batches(
        &self,
        params: PageRankParams,
        opts: BatchOptions,
        emit: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<PageRankExecution> {
        self.batch_planner()?
            .run_pagerank_batches(self, params, opts, emit)
    }
}
