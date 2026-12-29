//! One binding for WCC. A whole-column request must keep its output resident.
//! A cursor over a lazy graph can reuse the same writable pages through delivery.
use super::{
    BatchCursor, BatchExecution, BatchOptions, ExecutionPlanner, Graph, KernelBinding,
    VertexStorage,
    batches::{Values, filled},
};
use serde::Serialize;
use std::{path::PathBuf, sync::Arc};
pub use tg_backend::wcc::{CONTRACT_VERSION, Entry, Kernel, Layout, Work};
use tg_backend::{AnalyticsPlugin, Engine, resolve_engine_with_source};
use tg_core::{
    Error, Reservation, Result, ResultBuffer,
    workspace::{PAGE_NODES, PageLayout, VertexPages},
};
use tg_model::BackingKind;

#[derive(Debug, Serialize)]
pub struct Plan {
    #[serde(flatten)]
    pub binding: KernelBinding,
    pub nodes: usize,
    pub entries: usize,
    pub storage: VertexStorage,
    pub label_bytes: usize,
    pub batch_nodes: usize,
    pub window_bytes: usize,
    /// Maximum decoded entries per page, independent of the vertex state layout.
    pub edge_page_entries: Option<usize>,
    pub read_ahead: bool,
    pub minimum_host_bytes: usize,
    pub peak_host_bytes: usize,
    pub scratch_bytes: usize,
    pub max_frames: usize,
    pub memory_watermark_pct: u8,
    pub available_host_bytes: Option<usize>,
}
impl Plan {
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

pub type Execution = BatchExecution<Plan, Work>;
pub type Cursor = BatchCursor<u32, Plan, Work>;

fn overflow() -> Error {
    Error::InvalidArgument("WCC workspace size overflow".into())
}

pub(super) fn label_bytes(nodes: usize) -> Result<usize> {
    nodes.checked_mul(size_of::<u32>()).ok_or_else(overflow)
}

struct Bound {
    plan: Plan,
    entry: Entry,
    pages: Option<PageLayout>,
    root: PathBuf,
    _owner: Arc<dyn AnalyticsPlugin>,
}

enum Route {
    Native(Box<Bound>),
    Whole(Arc<dyn AnalyticsPlugin>),
}

impl ExecutionPlanner {
    fn bind_wcc(&self, graph: &Graph, opts: &BatchOptions, whole: bool) -> Result<Route> {
        opts.cancellation.check()?;
        if !whole && graph.needs_csr_compaction() {
            return Err(Error::BackendUnsupported {
                backend: "WCC batches".into(),
                algorithm: "wcc".into(),
                reason: "compact pending updates before ordered output".into(),
            });
        }
        let (engine, origin) = resolve_engine_with_source(opts.engine.clone())?;
        let nodes = graph.num_nodes();
        if nodes > u32::MAX as usize {
            return Err(overflow());
        }
        let entries = graph.num_edges();
        let bytes = label_bytes(nodes)?;
        let disk = graph.as_disk_catalog_arc();
        let backing = if disk.is_some() {
            BackingKind::DiskScanned
        } else {
            BackingKind::InMemory
        };
        let (watermark, available) = self.batch_capacity(opts.host_limit_bytes)?;
        let cap = available.unwrap_or(0);
        let mut scan = disk
            .as_ref()
            .map(|d| d.edge_scan().fit_window(cap.saturating_sub(bytes)))
            .transpose()?;
        let mut window = scan.map(|s| s.window_bytes()).transpose()?.unwrap_or(0);
        let flat = window.checked_add(bytes).ok_or_else(overflow)?;
        let layout = match &disk {
            None => Layout::Csr,
            Some(d) if !whole && nodes > 0 && flat > cap => {
                let required = PageLayout::<u32>::fit(nodes, 0)?
                    .minimum_bytes()
                    .checked_add(label_bytes(PAGE_NODES)?)
                    .ok_or_else(overflow)?;
                let fitted = d.edge_scan().fit_window(cap.saturating_sub(required))?;
                window = fitted.window_bytes()?;
                scan = Some(fitted);
                Layout::Paged
            }
            Some(d)
                if d.num_chunks > 1
                    && scan.and_then(|s| s.page_entries()).is_none()
                    && flat.checked_add(window).is_some_and(|n| n <= cap) =>
            {
                Layout::Prefetch
            }
            Some(_) => Layout::Chunks,
        };
        let (owner, kernel, generation) = crate::global_registry().resolve_wcc(
            &engine,
            backing,
            entries,
            graph.backend_cache(),
            layout,
            whole,
        )?;
        let Some(kernel) = kernel else {
            return Ok(Route::Whole(owner));
        };
        let read_ahead = kernel.layout() == Layout::Prefetch;
        let window_bytes = if read_ahead {
            window.checked_mul(2).ok_or_else(overflow)?
        } else {
            window
        };
        let mut root = PathBuf::new();
        let mut pages = None;
        let mut plan = Plan {
            binding: KernelBinding::new(
                &engine,
                origin,
                owner.as_ref(),
                generation,
                kernel.name,
                kernel.contract_version,
            ),
            nodes,
            entries,
            storage: VertexStorage::Resident,
            label_bytes: bytes,
            batch_nodes: PAGE_NODES,
            edge_page_entries: scan.and_then(|s| s.page_entries()),
            read_ahead,
            window_bytes,
            minimum_host_bytes: window_bytes.checked_add(bytes).ok_or_else(overflow)?,
            peak_host_bytes: window_bytes.checked_add(bytes).ok_or_else(overflow)?,
            scratch_bytes: 0,
            max_frames: 0,
            memory_watermark_pct: watermark,
            available_host_bytes: available,
        };
        if kernel.layout() == Layout::Paged {
            // One reusable row of labels protects the currently compacted page
            // while a reference into an earlier page faults it out of memory.
            let fixed = window
                .checked_add(label_bytes(PAGE_NODES)?)
                .ok_or_else(overflow)?;
            let p = PageLayout::fit(nodes, cap.saturating_sub(fixed))?;
            plan.storage = VertexStorage::Paged;
            plan.minimum_host_bytes = fixed.checked_add(p.minimum_bytes()).ok_or_else(overflow)?;
            plan.peak_host_bytes = fixed.checked_add(p.peak_bytes()).ok_or_else(overflow)?;
            plan.max_frames = p.max_frames();
            plan.scratch_bytes = p.scratch_bytes();
            pages = Some(p);
            root = opts.scratch_dir.clone().unwrap_or_else(std::env::temp_dir);
        }
        self.check_batch(
            plan.minimum_host_bytes,
            available,
            plan.scratch_bytes,
            opts.scratch_limit_bytes,
            &root,
        )?;
        Ok(Route::Native(Box::new(Bound {
            plan,
            entry: kernel.entry,
            pages,
            root,
            _owner: owner,
        })))
    }

    fn bind_ordered_wcc(&self, graph: &Graph, opts: &BatchOptions) -> Result<Bound> {
        match self.bind_wcc(graph, opts, false)? {
            Route::Native(bound) => Ok(*bound),
            Route::Whole(_) => Err(Error::Internal("whole-column WCC in a cursor".into())),
        }
    }

    /// Other jobs may have grown between planning and the locked grant.
    /// Retry only the unopened decoder. Keep the bound plugin, label storage
    /// and scratch contract, and never replay already consumed input.
    fn admit_wcc(&self, graph: &Graph, bound: &mut Bound) -> Result<Reservation> {
        super::batches::admit_with_retry(
            bound,
            |job| {
                self.reserve_batch(
                    job.plan.minimum_host_bytes,
                    job.plan.scratch_bytes,
                    &job.root,
                )
            },
            |job, available| {
                let plan = &mut job.plan;
                if plan.edge_page_entries.is_none() {
                    return Ok(false);
                }
                let fixed = plan.minimum_host_bytes - plan.window_bytes;
                let scan = graph
                    .disk_catalog()?
                    .edge_scan()
                    .fit_window(available.saturating_sub(fixed))?;
                let bytes = scan.window_bytes()?;
                if bytes >= plan.window_bytes || fixed + bytes > available {
                    return Ok(false);
                }
                plan.available_host_bytes = Some(available);
                plan.minimum_host_bytes = fixed + bytes;
                plan.peak_host_bytes -= plan.window_bytes - bytes;
                plan.window_bytes = bytes;
                plan.edge_page_entries = scan.page_entries();
                Ok(true)
            },
        )
    }

    fn execute_wcc(
        &self,
        graph: &Graph,
        bound: &mut Bound,
        opts: &BatchOptions,
    ) -> Result<(Values<u32>, Work)> {
        let cancel = &opts.cancellation;
        cancel.check()?;
        let mut grant = self.admit_wcc(graph, bound)?;
        let plan = &bound.plan;
        let view = graph.view()?;
        let mismatch = || Error::Internal("WCC input differs from the bound layout".into());
        let disk = || view.as_catalog().ok_or_else(mismatch);
        let scan = || {
            let access = disk()?.edge_scan().fit_window(plan.window_bytes)?;
            if access.page_entries() != plan.edge_page_entries {
                return Err(mismatch());
            }
            Ok(access)
        };
        let (labels, work) = if let Some(layout) = bound.pages {
            let Entry::Paged(run) = bound.entry else {
                return Err(mismatch());
            };
            let mut pages = VertexPages::new(layout, u32::MAX, &bound.root, &mut grant)?;
            let work = run(scan()?, &mut pages, cancel)?;
            (Values::Paged(Box::new(pages)), work)
        } else {
            let mut labels = grant.take_buffer(filled(plan.nodes, 0u32, cancel)?)?;
            let work = match bound.entry {
                Entry::Csr(run) => run(view.as_csr().ok_or_else(mismatch)?, &mut labels, cancel)?,
                Entry::Prefetch(run) => run(disk()?, &mut labels, cancel)?,
                Entry::Chunks(run) => run(scan()?, &mut labels, cancel)?,
                Entry::Paged(_) => return Err(mismatch()),
            };
            (Values::Flat(labels), work)
        };
        cancel.check()?;
        if work.entries != plan.entries || work.components > plan.nodes {
            return Err(Error::Internal("inconsistent WCC work report".into()));
        }
        Ok((labels, work))
    }

    pub fn explain_wcc_batches(&self, graph: &Graph, opts: BatchOptions) -> Result<Plan> {
        Ok(self.bind_ordered_wcc(graph, &opts)?.plan)
    }

    pub fn open_wcc_cursor(&self, graph: &Graph, opts: BatchOptions) -> Result<Cursor> {
        let mut bound = self.bind_ordered_wcc(graph, &opts)?;
        let (values, work) = self.execute_wcc(graph, &mut bound, &opts)?;
        Ok(Cursor::new(
            bound.plan.nodes,
            values,
            opts.cancellation,
            bound.plan,
            work,
        ))
    }

    pub fn run_wcc_batches(
        &self,
        graph: &Graph,
        opts: BatchOptions,
        emit: impl FnMut(usize, &[u32]) -> Result<()>,
    ) -> Result<Execution> {
        self.open_wcc_cursor(graph, opts)?.consume(emit)
    }
}

impl Graph {
    pub fn explain_wcc_batches(&self, opts: BatchOptions) -> Result<Plan> {
        self.batch_planner()?.explain_wcc_batches(self, opts)
    }

    pub fn wcc_cursor(&self, opts: BatchOptions) -> Result<Cursor> {
        self.batch_planner()?.open_wcc_cursor(self, opts)
    }

    pub fn wcc_batches(
        &self,
        opts: BatchOptions,
        emit: impl FnMut(usize, &[u32]) -> Result<()>,
    ) -> Result<Execution> {
        self.batch_planner()?.run_wcc_batches(self, opts, emit)
    }

    /// Weak components in node order. The returned column retains its host grant.
    pub fn wcc(&self) -> Result<ResultBuffer<u32>> {
        self.wcc_column(None)
    }
    pub fn wcc_on(&self, engine: Engine) -> Result<ResultBuffer<u32>> {
        self.wcc_column(Some(engine))
    }

    fn wcc_column(&self, engine: Option<Engine>) -> Result<ResultBuffer<u32>> {
        let planner = self.batch_planner()?;
        let opts = BatchOptions {
            engine,
            ..Default::default()
        };
        match planner.bind_wcc(self, &opts, true)? {
            Route::Whole(plugin) => {
                let grant = self
                    .resource_budget()
                    .reserve_output::<u32>(self.num_nodes())?;
                let labels = plugin.wcc(&self.view()?)?;
                if labels.len() != self.num_nodes() {
                    return Err(Error::InvalidArgument(
                        "WCC backend returned the wrong node count".into(),
                    ));
                }
                grant.into_buffer(labels)
            }
            Route::Native(mut bound) => match planner.execute_wcc(self, &mut bound, &opts)?.0 {
                Values::Flat(values) => Ok(values),
                _ => Err(Error::Internal(
                    "whole-column WCC must return resident labels".into(),
                )),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tg_core::{
        CsrGraph, DiskGraphCatalog, Resource, ResourceBudget, artifact::staging_dir,
        export_graph_ipc,
    };

    #[test]
    fn concurrent_grant_after_binding_shrinks_only_the_input_page() -> Result<()> {
        let root = staging_dir(&std::env::temp_dir())?;
        let prefix = root.join("wcc");
        let n = 32_773;
        let edges: Vec<_> = (1..n as u32).map(|v| (0, v, 1.)).collect();
        let csr = CsrGraph::from_edges(Some(n), &edges, true)?;
        export_graph_ipc(&csr, &prefix)?;
        let graph = Graph::from_catalog(DiskGraphCatalog::scan_ipc(&prefix, n)?);
        let capacity = 2 << 20;
        let pool = ResourceBudget::new("race", [(Resource::Host, (capacity * 5usize).div_ceil(4))]);
        let planner = ExecutionPlanner::new(pool.clone());
        let opts = BatchOptions {
            engine: Some(Engine::Cpu),
            ..Default::default()
        };
        let mut job = planner.bind_ordered_wcc(&graph, &opts)?;
        let initial = job.plan.binding.clone();
        assert_eq!(job.plan.edge_page_entries, Some(32_768));
        let floor = 4 * n;
        let denied = pool.reserve(&[(Resource::Host, capacity - floor)])?;
        assert!(matches!(
            planner.execute_wcc(&graph, &mut job, &opts),
            Err(Error::BudgetExceeded {
                resource: Resource::Host,
                ..
            })
        ));
        assert_eq!(pool.usage(Resource::Host)?.reserved_bytes, capacity - floor);
        drop(denied);
        let concurrent = pool.reserve(&[(Resource::Host, capacity - floor - 65_536)])?;
        let (Values::Flat(labels), work) = planner.execute_wcc(&graph, &mut job, &opts)? else {
            panic!("resident labels changed layout");
        };
        assert_eq!(initial, job.plan.binding);
        assert_eq!(job.plan.edge_page_entries, Some(2048));
        assert!(job.plan.peak_host_bytes <= floor + 65_536);
        assert!(work.pages_read > 1);
        assert_eq!(work.components, 1);
        assert!(labels.iter().all(|&v| v == 0));
        drop(concurrent);
        assert_eq!(pool.usage(Resource::Host)?.reserved_bytes, floor);
        drop(labels);
        assert_eq!(pool.usage(Resource::Host)?.reserved_bytes, 0);
        drop(graph);
        std::fs::remove_dir_all(root)?;
        Ok(())
    }
}
