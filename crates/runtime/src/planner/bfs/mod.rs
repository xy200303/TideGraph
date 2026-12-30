//! One BFS binding per job. Topology windows and writable distances have
//! independent lifetimes. Only a lazy cursor may spill the distance column.
use super::{
    BatchCursor, BatchExecution, BatchOptions, ExecutionPlanner, Graph,
    batches::{Values, admit_with_retry, filled},
};
use serde::Serialize;
use std::{path::PathBuf, sync::Arc};
use tg_backend::{
    AnalyticsPlugin, BfsEntry, BfsKernel, BfsWork, Engine, UNREACHABLE_HOP,
    resolve_engine_with_source,
};
use tg_core::{
    DiskGraphCatalog, Error, Resource, Result, ResultBuffer,
    catalog::{ChunkWindow, DEFAULT_CHUNK_CACHE_BYTES, SelectedRows},
    workspace::{PAGE_NODES, PageLayout, VertexPages},
};
use tg_model::BackingKind;

use super::VertexStorage;

#[derive(Debug, Serialize)]
pub struct BfsPlan {
    #[serde(flatten)]
    pub binding: super::KernelBinding,
    pub source: u32,
    pub nodes: usize,
    pub storage: VertexStorage,
    pub batch_nodes: usize,
    pub window_bytes: usize,
    pub edge_page_entries: Option<usize>,
    pub chunk_cache_limit_bytes: usize,
    pub chunk_cache_on_backtrack: bool,
    pub frontier_bytes: usize,
    pub distance_bytes: usize,
    pub minimum_host_bytes: usize,
    pub peak_host_bytes: usize,
    pub scratch_bytes: usize,
    pub max_frames: usize,
    pub memory_watermark_pct: u8,
    pub available_host_bytes: Option<usize>,
}

pub type BfsExecution = BatchExecution<BfsPlan, BfsWork>;
pub type BfsCursor = BatchCursor<u32, BfsPlan, BfsWork>;

impl BfsPlan {
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

struct Bound {
    plan: BfsPlan,
    layout: Option<PageLayout>,
    root: PathBuf,
    entry: BfsEntry,
    _owner: Arc<dyn AnalyticsPlugin>,
}

enum Route {
    Ordered(Box<Bound>),
    Resident(BfsKernel, Arc<dyn AnalyticsPlugin>),
    Column(Arc<dyn AnalyticsPlugin>),
}

fn too_large() -> Error {
    Error::InvalidArgument("BFS workspace size overflow".into())
}

pub(super) fn distance_bytes(nodes: usize) -> Result<usize> {
    nodes.checked_mul(size_of::<u32>()).ok_or_else(too_large)
}

impl BfsPlan {
    fn fit(
        &mut self,
        disk: Option<&DiskGraphCatalog>,
        whole: bool,
        cache: Option<usize>,
    ) -> Result<Option<PageLayout>> {
        let Some(disk) = disk else {
            return Ok(None);
        };
        let room = self
            .available_host_bytes
            .unwrap_or(0)
            .saturating_sub(self.frontier_bytes);
        let block = disk.single_window_bytes()?;
        let input = |state_bytes| -> Result<(usize, Option<usize>)> {
            let room = room.saturating_sub(state_bytes);
            if block <= room {
                return Ok((block, None));
            }
            let scan = disk.fit_selected_scan(room)?;
            Ok((scan.window_bytes()?, scan.page_entries()))
        };
        let (mut window, mut entries) = input(self.distance_bytes)?;
        let pages = if !whole && self.distance_bytes.saturating_add(window) > room {
            (window, entries) = input(PageLayout::<u32>::fit(self.nodes, 0)?.minimum_bytes())?;
            Some(PageLayout::fit(self.nodes, room.saturating_sub(window))?)
        } else {
            None
        };
        let fixed = self
            .frontier_bytes
            .checked_add(window)
            .ok_or_else(too_large)?;
        self.window_bytes = window;
        self.edge_page_entries = entries;
        self.storage = if pages.is_some() {
            VertexStorage::Paged
        } else {
            VertexStorage::Resident
        };
        self.max_frames = pages.map_or(0, PageLayout::max_frames);
        self.scratch_bytes = pages.map_or(0, PageLayout::scratch_bytes);
        self.minimum_host_bytes = fixed
            .checked_add(pages.map_or(self.distance_bytes, PageLayout::minimum_bytes))
            .ok_or_else(too_large)?;
        self.peak_host_bytes = fixed
            .checked_add(pages.map_or(self.distance_bytes, PageLayout::peak_bytes))
            .ok_or_else(too_large)?;
        self.chunk_cache_limit_bytes = 0;
        self.chunk_cache_on_backtrack = false;
        // A segmented reader never constructs a whole block to fill the cache.
        if entries.is_none() && disk.num_chunks > 1 {
            let bound = block
                .saturating_add(size_of::<tg_core::CsrChunk>())
                .saturating_mul(disk.num_chunks);
            self.chunk_cache_limit_bytes = self
                .available_host_bytes
                .unwrap_or(0)
                .saturating_sub(self.peak_host_bytes)
                .min(bound)
                .min(cache.unwrap_or(DEFAULT_CHUNK_CACHE_BYTES));
            self.chunk_cache_on_backtrack = cache.is_none() && self.chunk_cache_limit_bytes > 0;
            self.peak_host_bytes += self.chunk_cache_limit_bytes;
        }
        Ok(pages)
    }
}

impl ExecutionPlanner {
    fn bind_bfs(
        &self,
        graph: &Graph,
        source: u32,
        opts: &BatchOptions,
        whole: bool,
    ) -> Result<Route> {
        let nodes = graph.num_nodes();
        if source as usize >= nodes || nodes > u32::MAX as usize {
            return Err(Error::InvalidArgument(
                "invalid BFS source or node count".into(),
            ));
        }
        if !whole && graph.needs_csr_compaction() {
            return Err(Error::BackendUnsupported {
                backend: "BFS batches".into(),
                algorithm: "bfs".into(),
                reason: "compact pending updates before ordered traversal".into(),
            });
        }
        let (engine, engine_source) = resolve_engine_with_source(opts.engine.clone())?;
        let catalog = graph.as_disk_catalog_arc();
        let backing = if catalog.is_some() {
            BackingKind::DiskScanned
        } else {
            BackingKind::InMemory
        };
        let (owner, kernel, backend_generation) = crate::global_registry().resolve_bfs(
            &engine,
            backing,
            graph.num_edges(),
            graph.backend_cache(),
            whole,
        )?;
        let Some(kernel) = kernel else {
            return Ok(Route::Column(owner));
        };
        if whole && catalog.is_none() {
            return Ok(Route::Resident(kernel, owner));
        }
        let BfsKernel {
            name,
            contract_version,
            entry,
            workspace_bytes,
        } = kernel;
        let frontier_bytes = workspace_bytes(nodes)?;
        let distance_bytes = distance_bytes(nodes)?;
        let flat = frontier_bytes
            .checked_add(distance_bytes)
            .ok_or_else(too_large)?;
        let (memory_watermark_pct, available_host_bytes) =
            self.batch_capacity(opts.host_limit_bytes)?;
        let mut plan = BfsPlan {
            binding: super::KernelBinding::new(
                &engine,
                engine_source,
                owner.as_ref(),
                backend_generation,
                name,
                contract_version,
            ),
            source,
            nodes,
            storage: VertexStorage::Resident,
            batch_nodes: PAGE_NODES,
            window_bytes: 0,
            edge_page_entries: None,
            chunk_cache_limit_bytes: 0,
            chunk_cache_on_backtrack: false,
            frontier_bytes,
            distance_bytes,
            minimum_host_bytes: flat,
            peak_host_bytes: flat,
            scratch_bytes: 0,
            max_frames: 0,
            memory_watermark_pct,
            available_host_bytes,
        };
        let layout = plan.fit(catalog.as_deref(), whole, opts.chunk_cache_limit_bytes)?;
        let root = opts.scratch_dir.clone().unwrap_or_else(std::env::temp_dir);
        self.check_batch(
            plan.minimum_host_bytes,
            available_host_bytes,
            plan.scratch_bytes,
            opts.scratch_limit_bytes,
            &root,
        )?;
        Ok(Route::Ordered(Box::new(Bound {
            plan,
            entry,
            layout,
            root,
            _owner: owner,
        })))
    }

    fn ordered_bfs(&self, graph: &Graph, source: u32, opts: &BatchOptions) -> Result<Bound> {
        match self.bind_bfs(graph, source, opts, false)? {
            Route::Ordered(bound) => Ok(*bound),
            _ => Err(Error::Internal("whole-column BFS in a cursor".into())),
        }
    }

    pub fn explain_bfs_batches(
        &self,
        graph: &Graph,
        source: u32,
        opts: BatchOptions,
    ) -> Result<BfsPlan> {
        Ok(self.ordered_bfs(graph, source, &opts)?.plan)
    }

    pub fn run_bfs_batches(
        &self,
        graph: &Graph,
        source: u32,
        opts: BatchOptions,
        emit: impl FnMut(usize, &[u32]) -> Result<()>,
    ) -> Result<BfsExecution> {
        self.open_bfs_cursor(graph, source, opts)?.consume(emit)
    }

    pub fn open_bfs_cursor(
        &self,
        graph: &Graph,
        source: u32,
        opts: BatchOptions,
    ) -> Result<BfsCursor> {
        opts.cancellation.check()?;
        let mut bound = self.ordered_bfs(graph, source, &opts)?;
        let (distances, work) = self.execute_bfs(graph, &mut bound, &opts, false)?;
        Ok(BfsCursor::new(
            bound.plan.nodes,
            distances,
            opts.cancellation,
            bound.plan,
            work,
        ))
    }

    fn execute_bfs(
        &self,
        graph: &Graph,
        bound: &mut Bound,
        opts: &BatchOptions,
        whole: bool,
    ) -> Result<(Values<u32>, BfsWork)> {
        let cancellation = &opts.cancellation;
        cancellation.check()?;
        let mut quota = admit_with_retry(
            bound,
            |job| {
                self.reserve_batch(
                    job.plan.minimum_host_bytes,
                    job.plan.scratch_bytes,
                    &job.root,
                )
            },
            |job, available| {
                if !graph.is_disk_scanned() {
                    return Ok(false);
                }
                let previous = job.plan.minimum_host_bytes;
                job.plan.available_host_bytes = Some(available);
                job.layout = job.plan.fit(
                    Some(graph.disk_catalog()?),
                    whole,
                    opts.chunk_cache_limit_bytes,
                )?;
                if job.plan.minimum_host_bytes >= previous
                    || job.plan.minimum_host_bytes > available
                {
                    return Ok(false);
                }
                self.check_batch(
                    job.plan.minimum_host_bytes,
                    Some(available),
                    job.plan.scratch_bytes,
                    opts.scratch_limit_bytes,
                    &job.root,
                )?;
                Ok(true)
            },
        )?;
        let plan = &bound.plan;
        let (source, entry) = (plan.source, bound.entry);
        // Only the distance storage outlives traversal. Keep the window and
        // frontier charged until the kernel returns, never through delivery.
        let mut scratch =
            tg_core::WorkspaceLease::from(quota.split(Resource::Host, plan.frontier_bytes)?);
        let _window = (plan.window_bytes > 0)
            .then(|| quota.split(Resource::Host, plan.window_bytes))
            .transpose()?;
        cancellation.check()?;
        let view = graph.view()?;
        let mismatch = || Error::Internal("BFS kernel received the wrong graph view".into());
        let window = || {
            let disk = view.as_catalog().ok_or_else(mismatch)?;
            if let Some(limit) = plan.edge_page_entries {
                let scan = disk.fit_selected_scan(plan.window_bytes)?;
                if scan.page_entries() != Some(limit) {
                    return Err(mismatch());
                }
                return SelectedRows::pages(scan);
            }
            Ok(SelectedRows::chunks(if plan.chunk_cache_on_backtrack {
                ChunkWindow::adaptive(disk, &self.budget, plan.chunk_cache_limit_bytes)
            } else {
                ChunkWindow::new(disk, &self.budget, plan.chunk_cache_limit_bytes)
            }))
        };
        let (work, distances) = if let Some(pages) = bound.layout {
            let BfsEntry::Chunks { paged, .. } = entry else {
                return Err(mismatch());
            };
            // The pager owns the state and scratch leases until the final reader drops.
            let mut distances = VertexPages::new(pages, UNREACHABLE_HOP, &bound.root, &mut quota)?;
            let work = paged(
                window()?,
                source,
                &mut distances,
                cancellation,
                &mut scratch,
            )?;
            (work, Values::Paged(Box::new(distances)))
        } else {
            let dist = filled(plan.nodes, UNREACHABLE_HOP, cancellation)?;
            // Filled pages are already reflected in OS free memory. Mark
            // them resident before a decoded block requests optional space.
            let mut dist = quota.into_buffer(dist)?;
            let work = match entry {
                BfsEntry::Csr { ordered, .. } => ordered(
                    view.as_csr().ok_or_else(mismatch)?,
                    source,
                    &mut dist,
                    cancellation,
                    &mut scratch,
                )?,
                BfsEntry::Chunks { flat, .. } => {
                    flat(window()?, source, &mut dist, cancellation, &mut scratch)?
                }
            };
            (work, Values::Flat(dist))
        };
        cancellation.check()?;
        Ok((distances, work))
    }
}

mod column;
#[cfg(test)]
mod tests;

impl Graph {
    pub fn explain_bfs_batches(&self, source: u32, opts: BatchOptions) -> Result<BfsPlan> {
        self.batch_planner()?
            .explain_bfs_batches(self, source, opts)
    }
    /// Complete the traversal and return a cursor. Dropping it stops delivery.
    pub fn bfs_cursor(&self, source: u32, opts: BatchOptions) -> Result<BfsCursor> {
        self.batch_planner()?.open_bfs_cursor(self, source, opts)
    }

    /// Deliver distances in ascending node-ID ranges. The callback borrows the
    /// slice only until return. An error stops delivery and releases the job.
    pub fn bfs_batches(
        &self,
        source: u32,
        opts: BatchOptions,
        emit: impl FnMut(usize, &[u32]) -> Result<()>,
    ) -> Result<BfsExecution> {
        self.batch_planner()?
            .run_bfs_batches(self, source, opts, emit)
    }
}
