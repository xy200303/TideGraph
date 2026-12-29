//! Arrow pages are borrowed. Only the dictionary is live before final admission.
mod pages;
mod stream_input;
pub use stream_input::ArrowStream;
#[cfg(test)]
mod tests;
use super::*;
pub use pages::ArrowPages;
use tg_core::{ArrowEdgeOpts, ArrowInput, RecordBatch, Reservation};

pub fn import_arrow(batches: &[RecordBatch], opts: &ArrowEdgeOpts) -> Result<Graph> {
    ExecutionPlanner::default().import(
        GraphSource::Arrow { batches, opts },
        LoadMode::Auto,
        &PreflightOpts::default(),
    )
}

pub(super) struct Prepared<'a> {
    input: ArrowInput<'a>,
    pub(super) report: ImportReport,
    quota: Reservation,
    held_bytes: usize,
}

impl ExecutionPlanner {
    pub(super) fn prepare_arrow<'a>(
        &self,
        source: GraphSource<'a>,
        mode: LoadMode,
        opts: &PreflightOpts,
    ) -> Result<Prepared<'a>> {
        let GraphSource::Arrow {
            batches,
            opts: columns,
        } = source
        else {
            return Err(Error::Internal("expected Arrow batches".into()));
        };
        let budget = self.budget(source, mode, opts)?;
        let mut quota = self.budget.reserve(&[])?;
        let mut held_bytes = 0;
        let input = ArrowInput::inspect(batches, columns, |bytes| {
            require_bytes(
                Resource::Host,
                Some(ByteRange {
                    lower_bytes: bytes,
                    upper_bytes: Some(bytes),
                }),
                budget.available_host_bytes,
            )?;
            quota.grow_measured(&[(Resource::Host, bytes - held_bytes)], || {
                [(
                    Resource::Host,
                    self.headroom(source, LoadMode::Full)
                        .host_bytes(budget.reserve_bytes)
                        .unwrap_or(0),
                )]
            })?;
            held_bytes = bytes;
            Ok(())
        })?;
        let report = costs::assess(
            input.stats().clone(),
            input.costs()?,
            budget,
            opts.target_op,
        )?;
        Ok(Prepared {
            input,
            report,
            quota,
            held_bytes,
        })
    }

    pub(super) fn load_arrow(
        &self,
        source: GraphSource<'_>,
        mode: LoadMode,
        opts: &PreflightOpts,
    ) -> Result<ImportedGraph> {
        let Prepared {
            input,
            report,
            mut quota,
            held_bytes,
        } = self.prepare_arrow(source, mode, opts)?;
        if mode == LoadMode::Auto && report.recommendation.is_none() {
            report.required_host_bytes(LoadMode::Full)?;
        }
        let chosen = report.select(mode)?;
        self.admit_import(source, chosen, &report, &mut quota, held_bytes)?;
        if chosen == LoadMode::Lazy {
            return self.mount_graphar(input.build_lazy()?, quota);
        }
        let csr = input.build()?.retain_import_quota(quota)?;
        Ok(ImportedGraph::Resident(Box::new(csr)))
    }
}
