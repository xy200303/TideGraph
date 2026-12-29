//! A single linear upload. Publication is possible only after successful EOF.
//! A control-plane abort drops the prefix, unpublished buckets and all grants.
use super::*;
use crate::planner::stream::Admission;
use tg_core::ArrowRows;

enum State {
    Start,
    Rows(Box<ArrowRows<Admission>>),
    Properties(ArrowPages),
}

/// Import a forward-only stream by moving each decoded page into `push`.
/// The returned state owns any data it still needs. Drop it to abort.
pub struct ArrowStream {
    planner: ExecutionPlanner,
    opts: ArrowEdgeOpts,
    mode: LoadMode,
    limits: PreflightOpts,
    page_cap_bytes: usize,
    state: State,
}

impl ExecutionPlanner {
    /// For streamable schemas the cap applies per decoded page. Property
    /// projection needs all pages, so their sum must fit the same cap.
    pub fn arrow_stream(
        &self,
        opts: ArrowEdgeOpts,
        mode: LoadMode,
        limits: PreflightOpts,
        page_cap_bytes: usize,
    ) -> ArrowStream {
        ArrowStream {
            planner: self.clone(),
            opts,
            mode,
            limits,
            page_cap_bytes,
            state: State::Start,
        }
    }
}

impl ArrowStream {
    pub fn push(mut self, batch: RecordBatch) -> Result<Self> {
        self.opts.cancellation.check()?;
        let bytes = batch.get_array_memory_size();
        if bytes > self.page_cap_bytes {
            return Err(Error::BudgetExceeded {
                worker: "Arrow page".into(),
                resource: Resource::Host,
                requested_bytes: bytes,
                available_bytes: Some(self.page_cap_bytes),
            });
        }
        self.state = match self.state {
            State::Start => {
                let source = GraphSource::Arrow {
                    batches: &[],
                    opts: &self.opts,
                };
                let admission = self
                    .planner
                    .stream_admission(source, self.mode, &self.limits)?;
                if let Some(rows) = ArrowRows::start(&batch, &self.opts, admission)? {
                    State::Rows(rows.push(&batch)?)
                } else {
                    if self.mode == LoadMode::Lazy {
                        return Err(Error::InvalidArgument("lazy Arrow import cannot preserve selected properties, types or sequence IDs".into()));
                    }
                    let mut pages = ArrowPages::with_planner(
                        &self.planner,
                        self.limits.host_limit_bytes,
                        self.page_cap_bytes,
                    )?;
                    pages.push(batch)?;
                    State::Properties(pages)
                }
            }
            State::Rows(rows) => State::Rows(rows.push(&batch)?),
            State::Properties(mut pages) => {
                pages.push(batch)?;
                State::Properties(pages)
            }
        };
        Ok(self)
    }

    /// Commit after the caller has validated EOF, row count and transaction status.
    pub fn finish(self) -> Result<ImportedGraph> {
        self.opts.cancellation.check()?;
        match self.state {
            State::Start => Err(Error::InvalidArgument(
                "Arrow stream requires a batch with a schema".into(),
            )),
            State::Rows(rows) => {
                let (graph, admission) = rows.finish()?;
                admission.finish(graph)
            }
            State::Properties(pages) => {
                let source = GraphSource::Arrow {
                    batches: pages.as_slice(),
                    opts: &self.opts,
                };
                self.planner.load(
                    source,
                    LoadMode::Full,
                    &PreflightOpts {
                        host_limit_bytes: pages.remaining_host_limit_bytes(),
                        ..self.limits
                    },
                )
            }
        }
    }
}
