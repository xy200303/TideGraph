use super::*;
use tg_core::{CsrGraph, ImportStage};

pub fn import_edges(
    num_nodes_hint: Option<usize>,
    edges: &[(u32, u32, f32)],
    directed: bool,
) -> Result<Graph> {
    ExecutionPlanner::default().import(
        GraphSource::Edges {
            num_nodes_hint,
            edges,
            directed,
        },
        LoadMode::Auto,
        &PreflightOpts::default(),
    )
}

pub fn import_temporal_edges(
    num_nodes_hint: Option<usize>,
    edges: &[(u32, u32, f32, i64)],
    directed: bool,
) -> Result<Graph> {
    ExecutionPlanner::default().import(
        GraphSource::TemporalEdges {
            num_nodes_hint,
            edges,
            directed,
        },
        LoadMode::Auto,
        &PreflightOpts::default(),
    )
}

/// Adopt the caller's buffers. Count spare capacity because the returned graph
/// keeps each allocation until the last snapshot reference is dropped.
pub fn import_csr(
    num_nodes: usize,
    indptr: Vec<i64>,
    indices: Vec<u32>,
    weights: Vec<f32>,
) -> Result<Graph> {
    ExecutionPlanner::default().import_csr(
        num_nodes,
        indptr,
        indices,
        weights,
        &PreflightOpts::default(),
    )
}

fn csr_costs(num_nodes: usize, [indptr, indices, weights]: [usize; 3]) -> Result<ImportCosts> {
    let bytes = 8 * indptr as u128 + 4 * (indices as u128 + weights as u128 + num_nodes as u128);
    let bytes = usize::try_from(bytes)
        .map_err(|_| Error::InvalidArgument("CSR byte count overflow".into()))?;
    let range = ByteRange {
        lower_bytes: bytes,
        upper_bytes: Some(bytes),
    };
    Ok(ImportCosts {
        resident_bytes: range,
        peak_host_bytes: range,
        peak_stage: ImportStage::Validate,
        lazy_host_bytes: None,
        lazy_stage: None,
        scratch_bytes: None,
    })
}

impl ExecutionPlanner {
    pub(super) fn probe_csr(
        &self,
        source: GraphSource<'_>,
        opts: &PreflightOpts,
    ) -> Result<ImportReport> {
        let GraphSource::Csr {
            num_nodes,
            indptr,
            indices,
            weights,
        } = source
        else {
            return Err(Error::Internal("expected CSR input".into()));
        };
        let counts = CsrGraph::inspect_directed_csr(num_nodes, indptr, indices, weights)?;
        let stats = SourceStats {
            nodes: num_nodes,
            directed: Some(true),
            entries: counts.entries,
            edge_rows: counts.logical,
            read_rows: num_nodes,
            self_loops: counts.self_loops,
            ..Default::default()
        };
        costs::assess(
            stats,
            csr_costs(num_nodes, [indptr.len(), indices.len(), weights.len()])?,
            self.budget(source, LoadMode::Full, opts)?,
            opts.target_op,
        )
    }

    pub(super) fn reserve_csr(
        &self,
        source: GraphSource<'_>,
        capacity: [usize; 3],
        opts: &PreflightOpts,
    ) -> Result<tg_core::Reservation> {
        let GraphSource::Csr {
            num_nodes,
            indptr,
            indices,
            weights,
        } = source
        else {
            return Err(Error::Internal("expected CSR input".into()));
        };
        if num_nodes > u32::MAX as usize
            || num_nodes.checked_add(1) != Some(indptr.len())
            || indices.len() != weights.len()
        {
            return Err(Error::InvalidArgument("invalid CSR dimensions".into()));
        }
        let budget = self.budget(source, LoadMode::Full, opts)?;
        let host = require_bytes(
            Resource::Host,
            Some(csr_costs(num_nodes, capacity)?.peak_host_bytes),
            budget.available_host_bytes,
        )?;
        self.budget.reserve_measured(&[(Resource::Host, host)], || {
            let now = self.headroom(source, LoadMode::Full);
            [(
                Resource::Host,
                now.host_bytes(budget.reserve_bytes).unwrap_or(0),
            )]
        })
    }

    pub fn import_csr(
        &self,
        num_nodes: usize,
        indptr: Vec<i64>,
        indices: Vec<u32>,
        weights: Vec<f32>,
        opts: &PreflightOpts,
    ) -> Result<Graph> {
        let source = GraphSource::Csr {
            num_nodes,
            indptr: &indptr,
            indices: &indices,
            weights: &weights,
        };
        let quota = self.reserve_csr(
            source,
            [indptr.capacity(), indices.capacity(), weights.capacity()],
            opts,
        )?;
        let graph = tg_core::import_graph_csr(num_nodes, indptr, indices, weights)?;
        Ok(Graph::from_csr(graph.retain_import_quota(quota)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planner::tests::planner;

    #[test]
    fn borrowed_columns_share_the_slice_peak_and_sort_timestamps() -> Result<()> {
        let planner = planner(1 << 20);
        let src = [1, 0, 0, 0];
        let dst = [0, 1, 0, 1];
        let times = [12, 7, -3, 4];
        let opts = PreflightOpts::default();
        for timestamps in [None, Some(times.as_slice())] {
            let columns = tg_core::EdgeColumns::new(&src, &dst, None, timestamps)?;
            let source = GraphSource::EdgeColumns {
                num_nodes_hint: Some(3),
                columns,
                directed: false,
            };
            let report = planner.preflight_import(source, &opts)?;
            assert_eq!(report.source_stats.temporal, timestamps.is_some());
            assert_eq!(report.source_stats.entries, 7);
            let bytes = if timestamps.is_some() { 256 } else { 144 };
            assert_eq!(report.costs.peak_host_bytes.upper_bytes, Some(bytes));
            let graph = planner.import(source, LoadMode::Full, &opts)?;
            let csr = graph.as_csr()?;
            assert_eq!(csr.indptr, [0, 4, 7, 7]);
            assert_eq!(csr.indices, [0, 1, 1, 1, 0, 0, 0]);
            assert_eq!(csr.weights, [1.; 7]);
            assert_eq!(
                csr.timestamps_ms.as_deref(),
                timestamps.map(|_| [-3, 4, 7, 12, 4, 7, 12].as_slice())
            );
        }
        assert!(tg_core::EdgeColumns::new(&src, &dst, Some(&[1.]), None).is_err());
        assert!(tg_core::EdgeColumns::new(&src, &dst, None, Some(&[])).is_err());
        assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
        Ok(())
    }

    #[test]
    fn temporal_admission_counts_loops_and_rejects_unbounded_inputs() -> Result<()> {
        let planner = planner(1 << 20);
        let edges = [(0, 1, 3., -15), (1, 1, 4., 21)];
        let source = GraphSource::TemporalEdges {
            num_nodes_hint: Some(3),
            edges: &edges,
            directed: false,
        };
        let mut opts = PreflightOpts::default();
        let report = planner.preflight_import(source, &opts)?;
        assert!(report.source_stats.temporal);
        assert_eq!(
            (report.source_stats.entries, report.source_stats.self_loops),
            (3, 1)
        );
        // Splitting triples requires 32 bytes of indptr and two 48-byte edge buffers.
        assert_eq!(report.costs.resident_bytes.upper_bytes, Some(92));
        assert_eq!(report.costs.peak_host_bytes.upper_bytes, Some(128));
        opts.host_limit_bytes = Some(159);
        assert!(matches!(
            planner.import(source, LoadMode::Full, &opts),
            Err(Error::BudgetExceeded { .. })
        ));
        opts.host_limit_bytes = Some(160);
        assert!(planner.import(source, LoadMode::Lazy, &opts).is_err());
        let graph = planner.import(source, LoadMode::Auto, &opts)?;
        assert_eq!(
            graph.as_csr()?.timestamps_ms.as_deref(),
            Some([-15, -15, 21].as_slice())
        );
        assert_eq!(planner.budget.usage(Resource::Host)?.resident_bytes, 92);
        drop(graph);
        assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
        let invalid = GraphSource::TemporalEdges {
            num_nodes_hint: None,
            edges: &[(1, 2, f32::NAN, 0)],
            directed: true,
        };
        assert!(planner.import(invalid, LoadMode::Full, &opts).is_err());
        Ok(())
    }

    #[test]
    fn csr_charges_owned_capacity_or_the_borrowed_copy_once() -> Result<()> {
        let planner = planner(1 << 20);
        let mut indptr = Vec::with_capacity(32);
        indptr.extend([0, 1, 2]);
        let indices = vec![1, 1];
        let weights = vec![0.25, 1.];
        let source = GraphSource::Csr {
            num_nodes: 2,
            indptr: &indptr,
            indices: &indices,
            weights: &weights,
        };
        let mut opts = PreflightOpts {
            host_limit_bytes: Some(59),
            ..Default::default()
        };
        let report = planner.preflight_import(source, &opts)?;
        assert_eq!(report.source_stats.self_loops, 1);
        assert_eq!(report.costs.peak_host_bytes.upper_bytes, Some(48));
        assert_eq!(report.import_verdict, Verdict::Exceeds);
        assert!(matches!(
            planner.import(source, LoadMode::Full, &opts),
            Err(Error::BudgetExceeded { .. })
        ));
        opts.host_limit_bytes = Some(60);
        assert!(planner.import(source, LoadMode::Lazy, &opts).is_err());
        let graph = planner.import(source, LoadMode::Auto, &opts)?;
        assert_ne!(graph.as_csr()?.indptr.as_ptr(), indptr.as_ptr());
        assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 48);
        drop(graph);
        let mut wide = Vec::with_capacity(32);
        wide.extend_from_slice(&indptr);
        assert!(matches!(
            planner.import_csr(2, wide, indices.clone(), weights.clone(), &opts),
            Err(Error::BudgetExceeded { .. })
        ));
        let invalid = GraphSource::Csr {
            num_nodes: 2,
            indptr: &[0, 3, 2],
            indices: &indices,
            weights: &weights,
        };
        assert!(planner.preflight_import(invalid, &opts).is_err());
        assert!(planner.import(invalid, LoadMode::Full, &opts).is_err());
        assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
        opts.host_limit_bytes = None;
        let ptr = indptr.as_ptr();
        let graph = planner.import_csr(2, indptr, indices, weights, &opts)?;
        assert_eq!(graph.as_csr()?.indptr.as_ptr(), ptr);
        assert_eq!(planner.budget.usage(Resource::Host)?.resident_bytes, 280);
        let held = graph.clone();
        drop(graph);
        assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 280);
        drop(held);
        assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
        Ok(())
    }
}
