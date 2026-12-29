//! A mounted source is already partitioned. There is no scratch writer and
//! no edge-list replay. Keep the same catalog from inspection through admission.
use super::*;
use tg_core::{CatalogSource, DiskGraphCatalog, ImportStage, Reservation};

struct Inspected {
    catalog: DiskGraphCatalog,
    version: String,
    mount_bytes: usize,
}

fn unknown(
    stop: StopReason,
    budget: ImportBudget,
    target: Option<ImportTarget>,
) -> Result<ImportReport> {
    let unavailable = ByteRange {
        lower_bytes: 0,
        upper_bytes: None,
    };
    let costs = ImportCosts {
        resident_bytes: unavailable,
        peak_host_bytes: unavailable,
        peak_stage: ImportStage::Mount,
        lazy_host_bytes: Some(unavailable),
        lazy_stage: Some(ImportStage::Mount),
        scratch_bytes: None,
    };
    costs::assess(
        SourceStats {
            stop: Some(stop),
            ..Default::default()
        },
        costs,
        budget,
        target,
    )
}

impl ExecutionPlanner {
    pub(super) fn probe_catalog(
        &self,
        input: CatalogSource<'_>,
        opts: &PreflightOpts,
    ) -> Result<ImportReport> {
        let budget = self.budget(GraphSource::Catalog(input), LoadMode::Auto, opts)?;
        let index_bytes = input.index_bytes()?;
        let stop = match opts.probe {
            Probe::Metadata if matches!(input, CatalogSource::Ipc { .. }) => {
                Some(StopReason::Metadata)
            }
            Probe::Sample(limits) if limits.timeout.is_zero() => Some(StopReason::Time),
            Probe::Sample(limits) if index_bytes > limits.max_bytes => Some(StopReason::Bytes),
            Probe::Sample(limits)
                if matches!(input, CatalogSource::Ipc { .. })
                    && index_bytes.saturating_sub(8) / 8 > limits.max_rows =>
            {
                Some(StopReason::Rows)
            }
            _ => None,
        };
        if let Some(reason) = stop {
            return unknown(reason, budget, opts.target_op);
        }
        let (_, report) = Self::inspect_catalog(input, index_bytes, budget, opts.target_op)?;
        Ok(report)
    }

    fn inspect_catalog(
        input: CatalogSource<'_>,
        index_bytes: usize,
        budget: ImportBudget,
        target: Option<ImportTarget>,
    ) -> Result<(Inspected, ImportReport)> {
        let version = input.version()?;
        let mount_bytes = input.mount_bytes(index_bytes)?;
        let catalog = input.open()?;
        let stats = catalog.import_stats(index_bytes, version.clone());
        let costs = catalog.import_costs(mount_bytes)?;
        if input.index_bytes()? != index_bytes {
            return Err(Error::InvalidArgument("catalog index size changed".into()));
        }
        input.verify(&version)?;
        let report = costs::assess(stats, costs, budget, target)?;
        Ok((
            Inspected {
                catalog,
                version,
                mount_bytes,
            },
            report,
        ))
    }

    pub(super) fn load_catalog(
        &self,
        input: CatalogSource<'_>,
        mode: LoadMode,
        opts: &PreflightOpts,
    ) -> Result<ImportedGraph> {
        let source = GraphSource::Catalog(input);
        let budget = self.budget(source, mode, opts)?;
        let bytes = input.index_bytes()?;
        let needed = input.mount_bytes(bytes)?;
        let index = ByteRange {
            lower_bytes: needed,
            upper_bytes: Some(needed),
        };
        require_bytes(Resource::Host, Some(index), budget.available_host_bytes)?;
        let mut quota = self
            .budget
            .reserve_measured(&[(Resource::Host, needed)], || {
                [(
                    Resource::Host,
                    self.headroom(source, mode)
                        .host_bytes(opts.reserve_bytes)
                        .unwrap_or(0),
                )]
            })?;
        let (prepared, report) = Self::inspect_catalog(input, bytes, budget, None)?;
        let selected = report.select(mode)?;
        let peak = report.required_host_bytes(selected)?;
        let additional = peak
            .checked_sub(needed)
            .ok_or_else(|| Error::Internal("catalog peak excludes mount".into()))?;
        if additional > 0 {
            quota.grow_measured(&[(Resource::Host, additional)], || {
                [(
                    Resource::Host,
                    self.headroom(source, selected)
                        .host_bytes(opts.reserve_bytes)
                        .unwrap_or(0),
                )]
            })?;
        }
        self.finish_catalog(input, prepared, selected, quota)
    }

    fn finish_catalog(
        &self,
        input: CatalogSource<'_>,
        prepared: Inspected,
        mode: LoadMode,
        quota: Reservation,
    ) -> Result<ImportedGraph> {
        let Inspected {
            catalog,
            version,
            mount_bytes,
        } = prepared;
        input.verify(&version)?;
        match mode {
            LoadMode::Lazy => Ok(ImportedGraph::Catalog(Arc::new(catalog.retain_mount(
                quota,
                mount_bytes,
                Arc::clone(&self.budget),
            )?))),
            LoadMode::Full => {
                // Explicit import has already admitted the full peak. The
                // ceiling for implicit operator conversions does not apply.
                let graph = catalog.materialize_in_memory()?;
                input.verify(&version)?;
                Ok(ImportedGraph::Resident(Box::new(
                    graph.retain_import_quota(quota)?,
                )))
            }
            LoadMode::Auto => Err(Error::Internal("unresolved catalog mode".into())),
        }
    }
}

pub fn import_graphar(root_dir: &Path, mode: LoadMode) -> Result<Graph> {
    ExecutionPlanner::default().import(
        GraphSource::Catalog(CatalogSource::GraphAr { root_dir }),
        mode,
        &PreflightOpts::default(),
    )
}

pub fn import_ipc(prefix: &Path, chunk_nodes: usize, mode: LoadMode) -> Result<Graph> {
    ExecutionPlanner::default().import(
        GraphSource::Catalog(CatalogSource::Ipc {
            prefix,
            chunk_nodes,
        }),
        mode,
        &PreflightOpts::default(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tg_core::artifact::staging_dir;

    #[test]
    fn catalog_change_between_plan_and_commit_returns_the_reservation() -> Result<()> {
        let root = staging_dir(&std::env::temp_dir())?;
        let prefix = root.join("ipc");
        crate::import_edges(None, &[(0, 1, 1.)], true)?.export_ipc(&prefix)?;
        let planner = ExecutionPlanner::new(ResourceBudget::new(
            "catalog",
            [(Resource::Host, 1 << 25), (Resource::Scratch(0), 0)],
        ));
        let input = CatalogSource::from_format("ipc", &prefix, 1)?;
        let budget = planner.budget(
            GraphSource::Catalog(input),
            LoadMode::Lazy,
            &PreflightOpts::default(),
        )?;
        let (prepared, _) =
            ExecutionPlanner::inspect_catalog(input, input.index_bytes()?, budget, None)?;
        let quota = planner
            .budget
            .reserve(&[(Resource::Host, prepared.mount_bytes)])?;
        fs::write(prefix.with_extension("edges.arrow"), b"replacement")?;
        assert!(
            matches!(planner.finish_catalog(input,prepared,LoadMode::Lazy,quota),
            Err(Error::InvalidArgument(message)) if message.contains("changed"))
        );
        assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
