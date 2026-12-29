//! PostgreSQL admission. Preflight never consumes a COPY stream. During
//! import the same lease grows with the decoded prefixes of one snapshot.
use super::*;
use tg_core::{PgEdgeOpts, edge_stage::EdgeAdmission, pg};

impl ExecutionPlanner {
    pub(super) fn probe_pg(
        &self,
        source: GraphSource<'_>,
        limits: &PreflightOpts,
    ) -> Result<ImportReport> {
        let GraphSource::Postgres { dsn, query, opts } = source else {
            return Err(Error::Internal("missing PG input".into()));
        };
        pg::validate_pg_input(query, opts)?;
        let stats = SourceStats {
            directed: Some(opts.directed),
            nodes: opts.num_nodes_hint.unwrap_or(0),
            stop: Some(StopReason::Metadata),
            ..Default::default()
        };
        let costs = stats.import_costs(Some(opts.chunk_nodes))?;
        let mut report = costs::assess(
            stats,
            costs,
            self.budget(source, LoadMode::Auto, limits)?,
            limits.target_op,
        )?;
        match limits.pg_plan_timeout_ms {
            None => report.reasons.push("PostgreSQL probe disabled"),
            Some(0) => {
                return Err(Error::InvalidArgument(
                    "PG probe timeout must be positive".into(),
                ));
            }
            Some(timeout) => match pg::explain_pg(dsn, query, opts, timeout) {
                Ok(plan) => {
                    report.pg_estimate = Some(plan);
                    report
                        .reasons
                        .push("PostgreSQL estimates are not upper bounds");
                }
                Err(Error::Runtime(_)) => report.reasons.push("PostgreSQL estimate unavailable"),
                Err(e) => return Err(e),
            },
        }
        Ok(report)
    }

    pub(super) fn load_pg(
        &self,
        source: GraphSource<'_>,
        mode: LoadMode,
        limits: &PreflightOpts,
    ) -> Result<ImportedGraph> {
        let GraphSource::Postgres { dsn, query, opts } = source else {
            return Err(Error::Internal("missing PG input".into()));
        };
        let mut admission = self.stream_admission(source, mode, limits)?;
        let graph = pg::read_pg_graph(dsn, query, opts, |demand| admission.admit(demand))?;
        admission.finish(graph)
    }
}

pub fn import_pg(dsn: &str, query: &str, directed: bool) -> Result<Graph> {
    import_pg_with(
        dsn,
        query,
        &PgEdgeOpts::new().with_directed(directed),
        LoadMode::Auto,
    )
}

pub fn import_pg_with(dsn: &str, query: &str, opts: &PgEdgeOpts, mode: LoadMode) -> Result<Graph> {
    ExecutionPlanner::default().import(
        GraphSource::Postgres { dsn, query, opts },
        mode,
        &PreflightOpts::default(),
    )
}

#[cfg(test)]
mod tests;
