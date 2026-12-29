//! The output stays charged until the last consumer (including Arrow) drops it.
use super::*;
use tg_core::CsrGraph;

impl Graph {
    /// Hop distances in node order, u32::MAX for unreachable nodes.
    pub fn bfs(&self, source: u32) -> Result<ResultBuffer<u32>> {
        self.bfs_column(source, None)
    }

    pub fn bfs_on(&self, source: u32, engine: Engine) -> Result<ResultBuffer<u32>> {
        self.bfs_column(source, Some(engine))
    }

    fn bfs_column(&self, source: u32, engine: Option<Engine>) -> Result<ResultBuffer<u32>> {
        let planner = self.batch_planner()?;
        let opts = BatchOptions {
            engine,
            ..Default::default()
        };
        match planner.bind_bfs(self, source, &opts, true)? {
            Route::Column(plugin) => {
                let view = self.view()?;
                let output = self
                    .resource_budget()
                    .reserve_output::<u32>(self.num_nodes())?;
                let distances = plugin.bfs(&view, source)?;
                if distances.len() != self.num_nodes() {
                    return Err(Error::InvalidArgument(
                        "BFS backend returned the wrong node count".into(),
                    ));
                }
                output.into_buffer(distances)
            }
            Route::Resident(kernel, _owner) => {
                resident_column(self.as_csr()?, kernel, source, &opts.cancellation)
            }
            Route::Ordered(mut bound) => {
                match planner.execute_bfs(self, &mut bound, &opts, true)?.0 {
                    Values::Flat(distances) => Ok(distances),
                    _ => Err(Error::Internal(
                        "whole-column BFS requires resident distances".into(),
                    )),
                }
            }
        }
    }
}

fn resident_column(
    graph: &CsrGraph,
    kernel: BfsKernel,
    source: u32,
    cancel: &tg_core::CancellationToken,
) -> Result<ResultBuffer<u32>> {
    let BfsEntry::Csr { ordered, queue } = kernel.entry else {
        return Err(Error::Internal("expected a resident BFS kernel".into()));
    };
    let n = graph.num_nodes;
    let budget = graph.resource_budget();
    let output = distance_bytes(n)?;
    let isolated = n == 1 || graph.degrees[source as usize] == 0;
    let queue_bytes = if isolated { 0 } else { output };
    let compact = (kernel.workspace_bytes)(n)?;
    // One sample and one locked grant for both allocations. Untouched queue
    // capacity stays reserved. Retry only before the first discovery.
    let reserve = |workspace| {
        budget.reserve_output::<u8>(output.checked_add(workspace).ok_or_else(too_large)?)
    };
    let (mut quota, use_queue) = match reserve(queue_bytes) {
        Ok(q) => (q, true),
        Err(Error::BudgetExceeded {
            resource: Resource::Host,
            ..
        }) if compact < queue_bytes => (reserve(compact)?, false),
        Err(err) => return Err(err),
    };
    let mut ids = Vec::new();
    let mut distances = quota.take_buffer(filled(n, UNREACHABLE_HOP, cancel)?)?;
    if isolated {
        distances[source as usize] = 0;
    } else if !use_queue {
        ordered(graph, source, &mut distances, cancel)?;
    } else if let Err(err) = ids.try_reserve_exact(n) {
        if compact >= queue_bytes {
            return Err(Error::Runtime(err.to_string()));
        }
        quota.shrink_host_to(compact)?;
        ordered(graph, source, &mut distances, cancel)?;
    } else {
        queue(graph, source, &mut distances, &mut ids)?;
    }
    Ok(distances)
}
