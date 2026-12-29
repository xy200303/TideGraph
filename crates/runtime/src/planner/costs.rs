use super::*;

/// Read only the built-in CPU descriptors. No backend discovery or graph I/O.
fn resident_peak(
    resident: ByteRange,
    stats: &SourceStats,
    target: ImportTarget,
) -> Result<(&'static str, ByteRange)> {
    use tg_backend::PageRankStorage;
    use tg_model::BackingKind::InMemory;
    crate::ensure_builtin_backends()?;
    let snapshot = crate::global_registry().snapshot();
    let implementations = snapshot.cpu_implementations()?;
    let range = |kernel, arrays: &dyn Fn(usize) -> Result<(usize, usize)>| {
        let estimate = |base: usize, nodes: usize| {
            let (work, output) = arrays(nodes)?;
            base.checked_add(work)
                .and_then(|bytes| bytes.checked_add(output))
                .ok_or_else(|| Error::InvalidArgument("resident execution peak overflow".into()))
        };
        Ok((
            kernel,
            ByteRange {
                lower_bytes: estimate(resident.lower_bytes, stats.nodes)?,
                upper_bytes: resident
                    .upper_bytes
                    .map(|r| estimate(r, stats.upper_nodes()))
                    .transpose()?,
            },
        ))
    };
    match target {
        ImportTarget::Mst { algorithm } => {
            let kernel = tg_backend::mst::mst_kernel(implementations, algorithm, InMemory)
                .ok_or_else(|| Error::Internal("missing CPU MST estimator".into()))?;
            range(kernel.name, &|n| {
                Ok((
                    (kernel.workspace_bytes)(n, stats.entries)?,
                    tg_backend::mst::forest_bytes(n, stats.entries)?,
                ))
            })
        }
        ImportTarget::BfsBatches => {
            let kernel = tg_backend::bfs::bfs_kernel(implementations, InMemory)
                .ok_or_else(|| Error::Internal("missing CPU BFS estimator".into()))?;
            range(kernel.name, &|n| {
                Ok(((kernel.workspace_bytes)(n)?, bfs::distance_bytes(n)?))
            })
        }
        ImportTarget::WccBatches => {
            let kernel = tg_backend::wcc::kernel(implementations, tg_backend::wcc::Layout::Csr)
                .ok_or_else(|| Error::Internal("missing CPU WCC estimator".into()))?;
            range(kernel.name, &|n| Ok((0, wcc::label_bytes(n)?)))
        }
        ImportTarget::PageRankBatches => {
            let kernel = tg_backend::pagerank::pagerank_kernel(
                implementations,
                InMemory,
                PageRankStorage::Resident,
            )
            .ok_or_else(|| Error::Internal("missing CPU PageRank estimator".into()))?;
            range(kernel.name, &pagerank::column_bytes)
        }
    }
}

pub(super) fn report(
    source: GraphSource<'_>,
    stats: SourceStats,
    budget: ImportBudget,
    target_op: Option<ImportTarget>,
) -> Result<ImportReport> {
    let chunk = match source {
        GraphSource::Csv { opts, .. } => Some(opts.chunk_nodes),
        GraphSource::Edges { .. }
        | GraphSource::EdgeColumns { .. }
        | GraphSource::TemporalEdges { .. } => None,
        GraphSource::Arrow { .. }
        | GraphSource::Catalog(_)
        | GraphSource::Postgres { .. }
        | GraphSource::Csr { .. } => {
            return Err(Error::Internal("catalog sent to edge reader".into()));
        }
    };
    let costs = stats.import_costs(chunk)?;
    assess(stats, costs, budget, target_op)
}

pub(super) fn assess(
    stats: SourceStats,
    costs: ImportCosts,
    budget: ImportBudget,
    target_op: Option<ImportTarget>,
) -> Result<ImportReport> {
    let host = budget.available_host_bytes;
    let import_verdict = Verdict::assess(costs.peak_host_bytes, host);
    let scan_verdict = costs.lazy_host_bytes.map(|memory| {
        let verdict = Verdict::assess(memory, host);
        match costs.scratch_bytes {
            Some(disk) => verdict.and(Verdict::assess(disk, budget.available_scratch_bytes)),
            None => verdict,
        }
    });
    let (resident_cpu_kernel, execution_peak_bytes) = target_op
        .map(|target| resident_peak(costs.resident_bytes, &stats, target))
        .transpose()?
        .unzip();
    let execution_verdict = execution_peak_bytes.map(|bytes| Verdict::assess(bytes, host));
    let mut reasons = Vec::new();
    if stats.stop.is_some() {
        reasons.push("incomplete probe");
    }
    if host.is_none() {
        reasons.push("unknown host capacity");
    }
    if import_verdict == Verdict::Exceeds {
        reasons.push("full import exceeds host budget");
    }
    if import_verdict == Verdict::Uncertain {
        reasons.push("full import has no confirmed upper bound within budget");
    }
    match scan_verdict {
        None if stats.has_line_breaks => reasons.push("lazy labels cannot contain line breaks"),
        None => reasons.push("source has no lazy loader"),
        Some(Verdict::Fits) => (),
        _ => {
            if costs.scratch_bytes.is_some_and(|r| {
                Verdict::assess(r, budget.available_scratch_bytes) != Verdict::Fits
            }) {
                reasons.push("scratch capacity insufficient or unknown");
            }
            if costs
                .lazy_host_bytes
                .is_some_and(|r| Verdict::assess(r, host) != Verdict::Fits)
            {
                reasons.push("lazy working set does not fit confirmed host budget");
            }
        }
    }
    let recommendation = if import_verdict == Verdict::Fits {
        Some(LoadMode::Full)
    } else if scan_verdict == Some(Verdict::Fits) {
        Some(LoadMode::Lazy)
    } else {
        None
    };
    let observed_at_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    Ok(ImportReport {
        pg_estimate: None,
        source_stats: stats,
        costs,
        budget,
        observed_at_ms,
        import_verdict,
        scan_verdict,
        target_op,
        resident_cpu_kernel,
        execution_peak_bytes,
        execution_verdict,
        recommendation,
        reasons,
    })
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;

    #[test]
    fn a_resident_graph_can_exceed_the_execution_budget() -> Result<()> {
        let stats = SourceStats {
            nodes: 100_000_000,
            entries: 5_000_000_000,
            ..Default::default()
        };
        let resident = stats.import_costs(None)?.resident_bytes;
        let cap = Some(64usize << 30);
        assert_eq!(resident.upper_bytes, Some(41_200_000_008));
        assert_eq!(Verdict::assess(resident, cap), Verdict::Fits);
        let estimate = |algorithm| resident_peak(resident, &stats, ImportTarget::Mst { algorithm });
        let (_, sort) = estimate(tg_backend::MstAlgorithm::Kruskal)?;
        assert_eq!(sort.upper_bytes, Some(102_899_999_996));
        assert_eq!(Verdict::assess(sort, cap), Verdict::Exceeds);
        let (_, stream) = estimate(tg_backend::MstAlgorithm::Boruvka)?;
        assert_eq!(Verdict::assess(stream, cap), Verdict::Fits);
        Ok(())
    }
}
