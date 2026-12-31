//! One import decision per request. Source readers never select compute backends.
mod batches;
pub use batches::{BatchCursor, BatchExecution, BatchOptions, VertexStorage};
mod community;
mod pagerank;
mod spectral;
mod traversal;
pub mod wcc;
pub use pagerank::{PageRankCursor, PageRankExecution, PageRankPlan};
mod bfs;
pub use bfs::{BfsCursor, BfsExecution, BfsPlan};
mod arrow;
pub use arrow::{ArrowPages, ArrowStream, import_arrow};
mod catalog;
mod memory;
pub use memory::{import_csr, import_edges, import_temporal_edges};
mod costs;
mod joint;
pub use joint::{JointPlan, JointResult, JointTask};
mod postgres;
mod stream;
pub use catalog::{import_graphar, import_ipc};
pub use postgres::{import_pg, import_pg_with};
mod ergm;
pub use ergm::{
    ErgmAccess, ErgmExecution, ErgmFitOutcome, ErgmGofOutcome, ErgmOptions, ErgmPlan,
    ErgmSimulateOutcome,
};
mod sbm;
pub use sbm::{SbmAccess, SbmExecution, SbmFitOptions, SbmFitResult, SbmGroups, SbmPlan};
mod mst;
use crate::Graph;
pub use mst::{MinimumSpanningForest, MstAccess, MstExecution, MstOptions, MstPlan};
use serde::Serialize;
use std::{
    path::Path,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};
pub use tg_core::LoadMode;
use tg_core::{
    ByteRange, CsvEdgeOpts, Error, Headroom, ImportCosts, ProbeLimits, Resource, ResourceBudget,
    Result, SourceStats, StopReason, probe_csv, process_budget, read_csv_full, read_csv_lazy,
};

/// Concrete implementation retained by a bound operation. The registry
/// generation identifies the owner even after a backend is replaced.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct KernelBinding {
    pub engine: String,
    pub engine_source: tg_backend::EngineSource,
    pub backend: String,
    pub backend_generation: u64,
    pub kernel: &'static str,
}

impl KernelBinding {
    fn new(
        engine: &tg_backend::Engine,
        engine_source: tg_backend::EngineSource,
        owner: &dyn tg_backend::AnalyticsPlugin,
        backend_generation: u64,
        kernel: &'static str,
    ) -> Self {
        Self {
            engine: engine.as_str().into(),
            engine_source,
            backend: owner.name().into(),
            backend_generation,
            kernel,
        }
    }
}

/// The space manager needs ownership of a freshly admitted CSR to attach node types.
/// Moving the allocation here avoids a second copy of all adjacency arrays.
#[derive(Debug)]
pub enum ImportedGraph {
    Resident(Box<tg_core::CsrGraph>),
    Catalog(Arc<tg_core::DiskGraphCatalog>),
}

impl ImportedGraph {
    pub fn into_graph(self) -> Graph {
        match self {
            Self::Resident(csr) => Graph::from_csr(*csr),
            Self::Catalog(catalog) => Graph::from_catalog_arc(catalog),
        }
    }
}

#[derive(Clone, Copy)]
pub enum GraphSource<'a> {
    Arrow {
        batches: &'a [tg_core::RecordBatch],
        opts: &'a tg_core::ArrowEdgeOpts,
    },
    Catalog(tg_core::CatalogSource<'a>),
    Postgres {
        dsn: &'a str,
        query: &'a str,
        opts: &'a tg_core::PgEdgeOpts,
    },
    Csv {
        path: &'a Path,
        opts: &'a CsvEdgeOpts,
    },
    Csr {
        num_nodes: usize,
        indptr: &'a [i64],
        indices: &'a [u32],
        weights: &'a [f32],
    },
    EdgeColumns {
        num_nodes_hint: Option<usize>,
        columns: tg_core::EdgeColumns<'a>,
        directed: bool,
    },
    TemporalEdges {
        num_nodes_hint: Option<usize>,
        edges: &'a [(u32, u32, f32, i64)],
        directed: bool,
    },
    Edges {
        num_nodes_hint: Option<usize>,
        edges: &'a [(u32, u32, f32)],
        directed: bool,
    },
}

#[derive(Debug, Clone, Copy)]
pub enum Probe {
    Metadata,
    Sample(ProbeLimits),
    Complete { max_record_bytes: usize },
}

/// Logical request for an optional estimate on a resident CPU graph.
/// Does not bind hardware, validate query inputs or reserve execution buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "operator", rename_all = "snake_case")]
pub enum ImportTarget {
    Mst {
        algorithm: tg_backend::MstAlgorithm,
    },
    BfsBatches,
    WccBatches,
    #[serde(rename = "pagerank_batches")]
    PageRankBatches,
}

impl ImportTarget {
    pub fn from_request(operator: Option<&str>, algorithm: Option<&str>) -> Result<Option<Self>> {
        match (operator, algorithm) {
            (None, None) => Ok(None),
            (Some("mst"), algorithm) => Ok(Some(Self::Mst {
                algorithm: algorithm.map(str::parse).transpose()?.unwrap_or_default(),
            })),
            (Some("bfs_batches"), None) => Ok(Some(Self::BfsBatches)),
            (Some("wcc_batches"), None) => Ok(Some(Self::WccBatches)),
            (Some("pagerank_batches"), None) => Ok(Some(Self::PageRankBatches)),
            (_, Some(_)) => Err(Error::InvalidArgument(
                "preflight algorithm requires target_op='mst'".into(),
            )),
            _ => Err(Error::InvalidArgument(
                "target_op must be mst, bfs_batches, wcc_batches or pagerank_batches".into(),
            )),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PreflightOpts {
    /// Explicit consent for read-only EXPLAIN, in milliseconds per statement.
    pub pg_plan_timeout_ms: Option<u32>,
    pub probe: Probe,
    pub host_limit_bytes: Option<usize>,
    pub reserve_bytes: usize,
    pub scratch_limit_bytes: Option<usize>,
    pub target_op: Option<ImportTarget>,
}
impl Default for PreflightOpts {
    fn default() -> Self {
        Self {
            pg_plan_timeout_ms: None,
            probe: Probe::Sample(ProbeLimits::default()),
            host_limit_bytes: None,
            reserve_bytes: Headroom::DEFAULT_HOST_RESERVE_BYTES,
            scratch_limit_bytes: None,
            target_op: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    Fits,
    Exceeds,
    Uncertain,
}

impl Verdict {
    pub fn assess(range: ByteRange, available: Option<usize>) -> Self {
        match available {
            Some(cap) if cap < range.lower_bytes => Self::Exceeds,
            Some(cap) if range.upper_bytes.is_some_and(|n| n <= cap) => Self::Fits,
            _ => Self::Uncertain,
        }
    }

    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::Exceeds, _) | (_, Self::Exceeds) => Self::Exceeds,
            (Self::Fits, Self::Fits) => Self::Fits,
            _ => Self::Uncertain,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ImportBudget {
    pub memory_watermark_pct: u8,
    pub observed: Headroom,
    pub reserve_bytes: usize,
    pub host_limit_bytes: Option<usize>,
    pub scratch_limit_bytes: Option<usize>,
    pub host_quota_bytes: Option<usize>,
    pub host_reserved_bytes: usize,
    pub available_host_bytes: Option<usize>,
    pub available_scratch_bytes: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImportReport {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pg_estimate: Option<tg_core::pg::PgEstimate>,
    pub source_stats: SourceStats,
    #[serde(flatten)]
    pub costs: ImportCosts,
    pub budget: ImportBudget,
    pub observed_at_ms: u128,
    pub import_verdict: Verdict,
    pub scan_verdict: Option<Verdict>,
    pub target_op: Option<ImportTarget>,
    /// Identifies only the estimator, never a commitment to run this kernel.
    pub resident_cpu_kernel: Option<&'static str>,
    pub execution_peak_bytes: Option<ByteRange>,
    pub execution_verdict: Option<Verdict>,
    pub recommendation: Option<LoadMode>,
    pub reasons: Vec<&'static str>,
}

fn require_bytes(
    resource: Resource,
    range: Option<ByteRange>,
    available: Option<usize>,
) -> Result<usize> {
    let requested_bytes = range.and_then(|r| r.upper_bytes).ok_or_else(|| {
        Error::InvalidArgument(
            "requested loader cannot preserve input fields or bound memory".into(),
        )
    })?;
    if available.is_none_or(|n| n < requested_bytes) {
        return Err(Error::BudgetExceeded {
            worker: "local".into(),
            resource,
            requested_bytes,
            available_bytes: available,
        });
    }
    Ok(requested_bytes)
}

impl ImportReport {
    fn select(&self, mode: LoadMode) -> Result<LoadMode> {
        if mode == LoadMode::Lazy && self.source_stats.has_line_breaks {
            return Err(Error::InvalidArgument(
                "lazy import cannot preserve line breaks in node labels (src_col, dst_col or node_col); use full".into(),
            ));
        }
        if mode != LoadMode::Auto {
            return Ok(mode);
        }
        self.recommendation.ok_or_else(|| {
            Error::InvalidArgument(format!("no feasible import: {}", self.reasons.join(", ")))
        })
    }
    fn required_host_bytes(&self, mode: LoadMode) -> Result<usize> {
        let host = if mode == LoadMode::Lazy {
            self.costs.lazy_host_bytes
        } else {
            Some(self.costs.peak_host_bytes)
        };
        require_bytes(Resource::Host, host, self.budget.available_host_bytes)
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

#[derive(Clone)]
pub struct ExecutionPlanner {
    budget: Arc<ResourceBudget>,
    #[cfg(test)]
    fixed: Option<Headroom>,
}

impl Default for ExecutionPlanner {
    fn default() -> Self {
        Self::new(Arc::clone(process_budget()))
    }
}

impl ExecutionPlanner {
    pub fn new(budget: Arc<ResourceBudget>) -> Self {
        Self {
            budget,
            #[cfg(test)]
            fixed: None,
        }
    }

    fn host_headroom(&self) -> Option<usize> {
        #[cfg(test)]
        if let Some(fixed) = self.fixed {
            return fixed.default_host_bytes();
        }
        Headroom::local(None).default_host_bytes()
    }

    /// Ordinary calls share the budget that owns the pinned input.
    /// Avoid building a delta snapshot before the operator's admission checks.
    pub(crate) fn for_snapshot(graph: &Graph) -> Result<Self> {
        Ok(Self::new(Arc::clone(graph.resource_budget())))
    }

    pub(crate) fn worker_budget(&self) -> &Arc<ResourceBudget> {
        &self.budget
    }

    fn scratch_for(source: GraphSource<'_>, mode: LoadMode) -> Option<std::path::PathBuf> {
        if mode == LoadMode::Full {
            return None;
        }
        let dir = match source {
            GraphSource::Postgres { opts, .. } => &opts.cache_dir,
            GraphSource::Arrow { opts, .. } => &opts.cache_dir,
            GraphSource::Csv { opts, .. } => &opts.cache_dir,
            _ => return None,
        };
        Some(
            dir.clone()
                .unwrap_or_else(|| std::env::temp_dir().join("tg-scans")),
        )
    }
    fn observe(&self, scratch: Option<&Path>) -> Headroom {
        #[cfg(test)]
        if let Some(fixed) = self.fixed {
            return fixed;
        }
        Headroom::local(scratch)
    }
    fn headroom(&self, source: GraphSource<'_>, mode: LoadMode) -> Headroom {
        self.observe(Self::scratch_for(source, mode).as_deref())
    }

    fn budget(
        &self,
        source: GraphSource<'_>,
        mode: LoadMode,
        opts: &PreflightOpts,
    ) -> Result<ImportBudget> {
        let observed = self.headroom(source, mode);
        let host = self.budget.usage(Resource::Host)?;
        let scratch = self.budget.usage(Resource::Scratch(0))?;
        let available_host_bytes = self
            .budget
            .plannable_host_bytes(observed.host_bytes(opts.reserve_bytes))?
            .map(|v| {
                opts.host_limit_bytes
                    .map_or(v, |limit| v.min(host.usable_bytes(limit)))
            });
        let available_scratch_bytes = scratch
            .available_bytes(observed.scratch_bytes)
            .map(|v| v.min(opts.scratch_limit_bytes.unwrap_or(usize::MAX)));
        Ok(ImportBudget {
            memory_watermark_pct: host.watermark_pct,
            observed,
            reserve_bytes: opts.reserve_bytes,
            host_limit_bytes: opts.host_limit_bytes,
            scratch_limit_bytes: opts.scratch_limit_bytes,
            host_quota_bytes: host.limit_bytes,
            host_reserved_bytes: host.reserved_bytes,
            available_host_bytes,
            available_scratch_bytes,
        })
    }

    /// Read-only inspection. A report neither holds a quota nor authorizes a future allocation.
    pub fn preflight_import(
        &self,
        source: GraphSource<'_>,
        opts: &PreflightOpts,
    ) -> Result<ImportReport> {
        let stats = match source {
            GraphSource::Arrow { .. } => {
                return Ok(self.prepare_arrow(source, LoadMode::Auto, opts)?.report);
            }
            GraphSource::Csr { .. } => return self.probe_csr(source, opts),
            GraphSource::Postgres { .. } => return self.probe_pg(source, opts),
            GraphSource::Catalog(input) => return self.probe_catalog(input, opts),
            GraphSource::Csv { path, opts: csv } => match opts.probe {
                Probe::Metadata => {
                    for file in std::iter::once(path).chain(csv.nodes_path.as_deref()) {
                        if !file.metadata()?.is_file() {
                            return Err(Error::InvalidArgument("expected CSV file".into()));
                        }
                    }
                    SourceStats {
                        stop: Some(StopReason::Metadata),
                        directed: Some(csv.directed),
                        temporal: csv.timestamp_col.is_some(),
                        ..Default::default()
                    }
                }
                Probe::Sample(limits) => probe_csv(path, csv, limits)?,
                Probe::Complete { max_record_bytes } => {
                    probe_csv(path, csv, ProbeLimits::complete(max_record_bytes))?
                }
            },
            GraphSource::EdgeColumns {
                num_nodes_hint,
                columns,
                directed,
            } => SourceStats::from_edge_columns(num_nodes_hint, columns, directed)?,
            GraphSource::TemporalEdges {
                num_nodes_hint,
                edges,
                directed,
            } => SourceStats::from_temporal_edges(num_nodes_hint, edges, directed)?,
            GraphSource::Edges {
                num_nodes_hint,
                edges,
                directed,
            } => SourceStats::from_edges(num_nodes_hint, edges, directed)?,
        };
        costs::report(
            source,
            stats,
            self.budget(source, LoadMode::Auto, opts)?,
            opts.target_op,
        )
    }

    /// Formal imports consume a replayable source and complete the statistics once.
    /// This path never treats a bounded sample or a caller-supplied report as authority.
    pub fn import(
        &self,
        source: GraphSource<'_>,
        mode: LoadMode,
        opts: &PreflightOpts,
    ) -> Result<Graph> {
        Ok(self.load(source, mode, opts)?.into_graph())
    }

    pub fn load(
        &self,
        source: GraphSource<'_>,
        mode: LoadMode,
        opts: &PreflightOpts,
    ) -> Result<ImportedGraph> {
        if matches!(
            (mode, source),
            (
                LoadMode::Lazy,
                GraphSource::Edges { .. }
                    | GraphSource::EdgeColumns { .. }
                    | GraphSource::TemporalEdges { .. }
                    | GraphSource::Csr { .. }
            )
        ) {
            return Err(Error::InvalidArgument(
                "in-memory arrays have no lazy loader".into(),
            ));
        }
        let max_record_bytes = match opts.probe {
            Probe::Complete { max_record_bytes } => max_record_bytes,
            _ => 16 << 20,
        };
        let stats = match source {
            GraphSource::Arrow { .. } => return self.load_arrow(source, mode, opts),
            GraphSource::Csr {
                num_nodes,
                indptr,
                indices,
                weights,
            } => {
                let quota =
                    self.reserve_csr(source, [indptr.len(), indices.len(), weights.len()], opts)?;
                let csr = tg_core::import_graph_csr(
                    num_nodes,
                    indptr.to_vec(),
                    indices.to_vec(),
                    weights.to_vec(),
                )?;
                return Ok(ImportedGraph::Resident(Box::new(
                    csr.retain_import_quota(quota)?,
                )));
            }
            GraphSource::Postgres { .. } => return self.load_pg(source, mode, opts),
            GraphSource::Catalog(input) => return self.load_catalog(input, mode, opts),
            GraphSource::Csv { path, opts } => {
                probe_csv(path, opts, ProbeLimits::complete(max_record_bytes))?
            }
            GraphSource::EdgeColumns {
                num_nodes_hint,
                columns,
                directed,
            } => SourceStats::from_edge_columns(num_nodes_hint, columns, directed)?,
            GraphSource::TemporalEdges {
                num_nodes_hint,
                edges,
                directed,
            } => SourceStats::from_temporal_edges(num_nodes_hint, edges, directed)?,
            GraphSource::Edges {
                num_nodes_hint,
                edges,
                directed,
            } => SourceStats::from_edges(num_nodes_hint, edges, directed)?,
        };
        if !stats.complete() {
            return Err(Error::InvalidArgument(
                "CSV record exceeds import limit".into(),
            ));
        }
        let report = costs::report(source, stats, self.budget(source, mode, opts)?, None)?;
        self.execute(source, mode, report)
    }

    fn mount_graphar(
        &self,
        catalog: tg_core::DiskGraphCatalog,
        reservation: tg_core::Reservation,
    ) -> Result<ImportedGraph> {
        let input = tg_core::CatalogSource::GraphAr {
            root_dir: catalog.backing_path(),
        };
        let bytes = input.mount_bytes(input.index_bytes()?)?;
        Ok(ImportedGraph::Catalog(Arc::new(catalog.retain_mount(
            reservation,
            bytes,
            Arc::clone(&self.budget),
        )?)))
    }

    fn admit_import(
        &self,
        source: GraphSource<'_>,
        chosen: LoadMode,
        report: &ImportReport,
        reservation: &mut tg_core::Reservation,
        held_bytes: usize,
    ) -> Result<()> {
        let budget = &report.budget;
        let bytes = report
            .required_host_bytes(chosen)?
            .checked_sub(held_bytes)
            .ok_or_else(|| Error::Internal("import peak omits dictionary".into()))?;
        let mut requests = vec![(Resource::Host, bytes)];
        if chosen == LoadMode::Lazy {
            requests.push((
                Resource::Scratch(0),
                require_bytes(
                    Resource::Scratch(0),
                    report.costs.scratch_bytes,
                    budget.available_scratch_bytes,
                )?,
            ));
        }
        reservation.grow_measured(&requests, || {
            let now = self.headroom(source, chosen);
            [
                (
                    Resource::Host,
                    now.host_bytes(budget.reserve_bytes).unwrap_or(0),
                ),
                (Resource::Scratch(0), now.scratch_bytes.unwrap_or(0)),
            ]
        })
    }

    fn execute(
        &self,
        source: GraphSource<'_>,
        mode: LoadMode,
        report: ImportReport,
    ) -> Result<ImportedGraph> {
        // A pessimistic dictionary bound can leave both recommendations
        // uncertain. A complete CSV can still try its actual decode phases.
        if let GraphSource::Csv { path, opts } = source
            && (mode == LoadMode::Full
                || (mode == LoadMode::Auto && report.recommendation != Some(LoadMode::Lazy)))
        {
            let usage = self.budget.usage(Resource::Host)?;
            let current = self
                .headroom(source, LoadMode::Full)
                .host_bytes(report.budget.reserve_bytes);
            let limit = self.budget.plannable_host_bytes(current)?.unwrap_or(0).min(
                report
                    .budget
                    .host_limit_bytes
                    .map_or(usize::MAX, |cap| usage.usable_bytes(cap)),
            );
            let graph = read_csv_full(path, opts, &report.source_stats, &self.budget, Some(limit))?;
            return Ok(ImportedGraph::Resident(Box::new(graph)));
        }
        let chosen = report.select(mode)?;
        let mut reservation = self.budget.reserve(&[])?;
        self.admit_import(source, chosen, &report, &mut reservation, 0)?;
        let stats = &report.source_stats;
        let graph = match (chosen, source) {
            (
                LoadMode::Full,
                GraphSource::Edges {
                    num_nodes_hint,
                    edges,
                    directed,
                },
            ) => tg_core::import_graph_edges(num_nodes_hint, edges, directed)?,
            (
                LoadMode::Full,
                GraphSource::TemporalEdges {
                    num_nodes_hint,
                    edges,
                    directed,
                },
            ) => tg_core::CsrGraph::from_temporal_edges(num_nodes_hint, edges, directed)?,
            (
                LoadMode::Full,
                GraphSource::EdgeColumns {
                    num_nodes_hint,
                    columns,
                    directed,
                },
            ) => tg_core::CsrGraph::from_edge_columns(num_nodes_hint, columns, directed)?,
            (LoadMode::Lazy, GraphSource::Csv { path, opts }) => {
                let catalog = read_csv_lazy(path, opts, stats)?;
                return self.mount_graphar(catalog, reservation);
            }
            _ => return Err(Error::Internal("unbound import loader".into())),
        };
        Ok(ImportedGraph::Resident(Box::new(
            graph.retain_import_quota(reservation)?,
        )))
    }
}

pub fn preflight_import(source: GraphSource<'_>, opts: &PreflightOpts) -> Result<ImportReport> {
    ExecutionPlanner::default().preflight_import(source, opts)
}

pub fn import_csv(path: &Path, has_header: bool, delimiter: u8, directed: bool) -> Result<Graph> {
    let opts = CsvEdgeOpts::new()
        .with_header(has_header)
        .with_delimiter(delimiter)
        .with_directed(directed);
    import_csv_with(path, &opts, LoadMode::Auto)
}

pub fn import_csv_with(path: &Path, opts: &CsvEdgeOpts, mode: LoadMode) -> Result<Graph> {
    ExecutionPlanner::default().import(
        GraphSource::Csv { path, opts },
        mode,
        &PreflightOpts::default(),
    )
}

#[cfg(test)]
mod tests;
