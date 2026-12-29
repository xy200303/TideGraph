//! One host/scratch admission policy for forward-only sources. The row prefix
//! can spill once. The same lease owns the transition and the resulting graph.
use super::*;
use tg_core::{
    Reservation,
    edge_stage::{EdgeAdmission, EdgeDemand, EdgeLayout, StagedGraph},
};

pub(super) struct Admission {
    planner: ExecutionPlanner,
    scratch_dir: Option<std::path::PathBuf>,
    mode: LoadMode,
    budget: ImportBudget,
    quota: Reservation,
    host_bytes: usize,
    scratch_bytes: usize,
}

impl Admission {
    fn reserve(&mut self, host: usize, scratch: usize) -> Result<()> {
        let check = |resource, bytes, cap: Option<usize>| {
            if bytes > 0 && cap.is_none_or(|value| bytes > value) {
                return Err(Error::BudgetExceeded {
                    worker: "local".into(),
                    resource,
                    requested_bytes: bytes,
                    available_bytes: cap,
                });
            }
            Ok(())
        };
        check(Resource::Host, host, self.budget.available_host_bytes)?;
        check(
            Resource::Scratch(0),
            scratch,
            self.budget.available_scratch_bytes,
        )?;
        let add_host = host.saturating_sub(self.host_bytes);
        let add_disk = scratch.saturating_sub(self.scratch_bytes);
        if add_host == 0 && add_disk == 0 {
            return Ok(());
        }
        self.quota.grow_measured(
            &[(Resource::Host, add_host), (Resource::Scratch(0), add_disk)],
            || {
                let now = self.planner.observe(self.scratch_dir.as_deref());
                [
                    (
                        Resource::Host,
                        now.host_bytes(self.budget.reserve_bytes).unwrap_or(0),
                    ),
                    (Resource::Scratch(0), now.scratch_bytes.unwrap_or(0)),
                ]
            },
        )?;
        self.host_bytes += add_host;
        self.scratch_bytes += add_disk;
        Ok(())
    }
}

impl EdgeAdmission for Admission {
    fn admit(&mut self, demand: EdgeDemand) -> Result<EdgeLayout> {
        if self.mode != LoadMode::Lazy {
            match self.reserve(demand.full_bytes, 0) {
                Ok(()) => return Ok(EdgeLayout::Resident),
                Err(Error::BudgetExceeded { .. }) if self.mode == LoadMode::Auto => {}
                Err(err) => return Err(err),
            }
        }
        let bytes = demand.lazy_bytes.ok_or_else(|| {
            Error::InvalidArgument("labels with line breaks cannot be preserved on disk".into())
        })?;
        self.reserve(bytes, demand.scratch_bytes)?;
        // During spill the old prefix is live. The collector submits a smaller
        // demand once those rows have been flushed and their storage dropped.
        if bytes < self.host_bytes {
            self.quota.shrink_host_to(bytes)?;
            self.host_bytes = bytes;
        }
        self.mode = LoadMode::Lazy;
        Ok(EdgeLayout::Buckets)
    }
}

impl Admission {
    pub(super) fn finish(self, graph: StagedGraph) -> Result<ImportedGraph> {
        match graph {
            StagedGraph::Resident(graph) => Ok(ImportedGraph::Resident(Box::new(
                graph.retain_import_quota(self.quota)?,
            ))),
            StagedGraph::Catalog(disk) => self.planner.mount_graphar(*disk, self.quota),
        }
    }
}

impl ExecutionPlanner {
    pub(super) fn stream_admission(
        &self,
        source: GraphSource<'_>,
        mode: LoadMode,
        limits: &PreflightOpts,
    ) -> Result<Admission> {
        Ok(Admission {
            planner: self.clone(),
            scratch_dir: Self::scratch_for(source, mode),
            mode,
            budget: self.budget(source, mode, limits)?,
            quota: self.budget.reserve(&[])?,
            host_bytes: 0,
            scratch_bytes: 0,
        })
    }
}
