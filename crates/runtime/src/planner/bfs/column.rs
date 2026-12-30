//! The output stays charged until the last consumer (including Arrow) drops it.
use super::*;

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
                let BfsEntry::Csr { column, .. } = kernel.entry else {
                    return Err(Error::Internal("expected a resident BFS kernel".into()));
                };
                column(
                    self.as_csr()?,
                    source,
                    &self.view()?.workspace_with_cancellation(opts.cancellation),
                )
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
