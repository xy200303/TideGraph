//! CPU traversal workspaces are prepared here. Other backends own their
//! complete call, including any device or network workspace.
use super::{
    Graph,
    batches::{admit_with_retry, filled},
};
use std::sync::atomic::AtomicU32;
use tg_backend::{
    Engine, resolve_engine,
    traversal::{Distance, Entry, Kind, Paths, Tarjan, Waves},
};
use tg_core::{
    CancellationToken, DiskGraphCatalog, Error, Headroom,
    Resource::Host,
    Result, ResultBuffer,
    catalog::{ChunkIo, ChunkWindow, DEFAULT_CHUNK_CACHE_BYTES, SelectedRows},
    workspace::PriorityQueue,
};
use tg_model::GraphView;

#[cfg(test)]
mod tests;

fn overflow() -> Error {
    Error::InvalidArgument("traversal workspace overflow".into())
}

fn mismatch() -> Error {
    Error::Internal("traversal kernel does not match the bound operation or input".into())
}

fn empty<T>(capacity: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(capacity)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    Ok(data)
}

fn whole<T: Copy>(
    view: &GraphView<'_>,
    run: impl FnOnce() -> Result<Vec<T>>,
) -> Result<ResultBuffer<T>> {
    let grant = view
        .resource_budget()
        .reserve_output::<T>(view.num_nodes())?;
    let values = run()?;
    if values.len() != view.num_nodes() {
        return Err(Error::InvalidArgument(
            "traversal backend returned the wrong node count".into(),
        ));
    }
    grant.into_buffer(values)
}

/// Use a reusable block when it fits. Reconsider paging only before
/// opening the first row, so no queue or in-degree update is replayed.
fn with_rows(
    disk: &DiskGraphCatalog,
    kind: Kind,
    run: impl FnOnce(&mut SelectedRows<'_>) -> Result<()>,
) -> Result<ChunkIo> {
    let budget = disk.resource_budget();
    let full = disk.single_window_bytes()?;
    let available = budget
        .plannable_host_bytes(Headroom::local(None).default_host_bytes())?
        .unwrap_or(0);
    let fit = |room| -> Result<_> {
        if full > room {
            let scan = disk.fit_selected_scan(room)?;
            let bytes = scan.window_bytes()?;
            if bytes < full && scan.page_entries().is_some() {
                return Ok((bytes, Some(scan)));
            }
        }
        Ok((full, None))
    };
    let mut input = fit(available)?;
    let _window = admit_with_retry(
        &mut input,
        |&(bytes, _)| budget.reserve_measured(&[(Host, bytes)], Headroom::measure_host),
        |current, room| {
            let smaller = fit(room)?;
            if smaller.0 >= current.0 || smaller.0 > room {
                return Ok(false);
            }
            *current = smaller;
            Ok(true)
        },
    )?;
    let mut rows = if let Some(scan) = input.1 {
        SelectedRows::pages(scan)?
    } else {
        let window = match kind {
            Kind::DiskDijkstra => ChunkWindow::adaptive(disk, budget, DEFAULT_CHUNK_CACHE_BYTES),
            Kind::DiskToposort => {
                let limit = disk.scan_cache_limit(full, available.saturating_sub(full), None, 2);
                ChunkWindow::new(disk, budget, limit)
            }
            _ => return Err(mismatch()),
        };
        SelectedRows::chunks(window)
    };
    run(&mut rows)?;
    Ok(rows.stats())
}

fn with_waves(view: &GraphView<'_>, run: impl FnOnce(Waves<'_>) -> Result<()>) -> Result<()> {
    let n = view.num_nodes();
    let active = n.min(view.num_edges().saturating_add(1));
    let bytes = n
        .checked_mul(5)
        .and_then(|a| a.checked_add(active.checked_mul(12)?))
        .ok_or_else(overflow)?;
    let _scratch = view
        .resource_budget()
        .reserve_output::<u8>(bytes)?
        .into_resident(bytes)?;
    let mut best = empty(n)?;
    let mut touched = empty(active)?;
    best.resize_with(n, || AtomicU32::new(f32::INFINITY.to_bits()));
    touched.resize_with(active, || AtomicU32::new(0));
    let mut seen = filled(n, false, &CancellationToken::default())?;
    run(Waves {
        best: &best,
        touched: &touched,
        seen: &mut seen,
        wave: &mut empty(active)?,
        settled: &mut empty(active)?,
    })
}

impl Graph {
    /// Finite nonnegative edge weights. Positive delta enables Delta-Stepping
    /// on resident CPU inputs with at least 4096 vertices.
    pub fn sssp(&self, source: u32, delta: f32) -> Result<ResultBuffer<f32>> {
        self.sssp_on(source, delta, resolve_engine(None)?)
    }

    pub fn sssp_on(&self, source: u32, delta: f32, engine: Engine) -> Result<ResultBuffer<f32>> {
        self.shortest_paths(source, delta, engine).map(|x| x.0)
    }

    fn shortest_paths(
        &self,
        source: u32,
        delta: f32,
        engine: Engine,
    ) -> Result<(ResultBuffer<f32>, ChunkIo)> {
        if !delta.is_finite() {
            return Err(Error::InvalidArgument("SSSP delta must be finite".into()));
        }
        let view = self.view()?;
        let n = view.num_nodes();
        if source as usize >= n {
            return Err(Error::InvalidArgument(format!(
                "SSSP source {source} >= num_nodes {n}"
            )));
        }
        let kind = if view.as_catalog().is_some() {
            Kind::DiskDijkstra
        } else if delta > 0. && n >= 4096 {
            Kind::DeltaStepping
        } else {
            Kind::Dijkstra
        };
        let (owner, kernel) = crate::global_registry().resolve_traversal(&engine, kind, &view)?;
        let mut io = ChunkIo::default();
        let Some(kernel) = kernel else {
            let dist = whole(&view, || owner.sssp(&view, source, delta))?;
            return Ok((dist, io));
        };
        let budget = view.resource_budget();
        let mut dist = budget.allocate_output::<f32>(n)?;
        dist.fill(f32::INFINITY);
        dist[source as usize] = 0.;
        if view.num_edges() == 0 && view.as_csr().is_some() {
            return Ok((dist, io));
        }
        let mut queue = PriorityQueue::new(budget)?;
        queue.reserve(1)?;
        queue.push(Distance {
            cost: 0.,
            node: source,
        })?;
        let paths = Paths {
            dist: &mut dist,
            queue: &mut queue,
        };
        match kernel.entry {
            Entry::Dijkstra(run) => run(view.as_csr().ok_or_else(mismatch)?, paths)?,
            Entry::DeltaStepping(run) => with_waves(&view, |waves| {
                run(view.as_csr().ok_or_else(mismatch)?, paths, delta, waves)
            })?,
            Entry::DiskDijkstra(run) => {
                io = with_rows(view.as_catalog().ok_or_else(mismatch)?, kind, |rows| {
                    run(rows, paths)
                })?;
            }
            _ => return Err(mismatch()),
        }
        Ok((dist, io))
    }

    /// Kahn order. Each layer is sorted by node ID for either input layout.
    pub fn toposort(&self) -> Result<ResultBuffer<u32>> {
        self.toposort_on(resolve_engine(None)?)
    }

    pub fn toposort_on(&self, engine: Engine) -> Result<ResultBuffer<u32>> {
        self.topological_order(engine).map(|x| x.0)
    }

    fn topological_order(&self, engine: Engine) -> Result<(ResultBuffer<u32>, ChunkIo)> {
        let view = self.view()?;
        let kind = if view.as_catalog().is_some() {
            Kind::DiskToposort
        } else {
            Kind::Toposort
        };
        let (owner, kernel) = crate::global_registry().resolve_traversal(&engine, kind, &view)?;
        if !view.is_directed() && view.num_edges() != 0 {
            return Err(Error::InvalidArgument(
                "toposort requires a directed acyclic graph (DAG)".into(),
            ));
        }
        let mut io = ChunkIo::default();
        let Some(kernel) = kernel else {
            return Ok((whole(&view, || owner.toposort(&view))?, io));
        };
        let n = view.num_nodes();
        if n == 0 {
            return Ok((ResultBuffer::default(), io));
        }
        let bytes = n.checked_mul(8).ok_or_else(overflow)?;
        let mut state = view
            .resource_budget()
            .reserve_output::<u8>(bytes)?
            .into_resident(bytes)?;
        let cancel = CancellationToken::default();
        let mut degrees = filled(n, 0, &cancel)?;
        let mut order = filled(n, 0, &cancel)?;
        match kernel.entry {
            Entry::Toposort(run) => run(
                view.as_csr().ok_or_else(mismatch)?,
                &mut degrees,
                &mut order,
            )?,
            Entry::DiskToposort(run) => {
                io = with_rows(view.as_catalog().ok_or_else(mismatch)?, kind, |rows| {
                    run(rows, &mut degrees, &mut order)
                })?;
            }
            _ => return Err(mismatch()),
        }
        Ok((state.take_buffer(order)?, io))
    }

    /// Strongly connected component labels. The local kernel requires a CSR.
    pub fn scc(&self) -> Result<ResultBuffer<u32>> {
        self.scc_on(resolve_engine(None)?)
    }

    pub fn scc_on(&self, engine: Engine) -> Result<ResultBuffer<u32>> {
        let view = self.view()?;
        let kind = if view.is_directed() {
            Kind::Tarjan
        } else {
            Kind::UndirectedComponents
        };
        let (owner, kernel) = crate::global_registry().resolve_traversal(&engine, kind, &view)?;
        let Some(kernel) = kernel else {
            return whole(&view, || owner.scc(&view));
        };
        view.with_csr(owner.name(), "scc", |graph| {
            let n = graph.num_nodes;
            let budget = view.resource_budget();
            let mut labels = budget.allocate_output::<u32>(n)?;
            match kernel.entry {
                Entry::UndirectedComponents(run) => run(graph, &mut labels)?,
                Entry::Tarjan(run) => {
                    let active = n.min(graph.num_edges());
                    let bytes = n
                        .checked_mul(8)
                        .and_then(|v| v.checked_add(active.checked_mul(12)?))
                        .ok_or_else(overflow)?;
                    let _scratch = budget.reserve_output::<u8>(bytes)?.into_resident(bytes)?;
                    let cancel = CancellationToken::default();
                    let mut discovery = filled(n, 0, &cancel)?;
                    let mut low = filled(n, 0, &cancel)?;
                    run(
                        graph,
                        &mut labels,
                        Tarjan {
                            discovery: &mut discovery,
                            low: &mut low,
                            stack: &mut empty(active)?,
                            frames: &mut empty(active)?,
                        },
                    )?;
                }
                _ => return Err(mismatch()),
            }
            Ok(labels)
        })
    }
}
