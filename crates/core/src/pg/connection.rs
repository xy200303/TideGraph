#[cfg(feature = "postgres")]
use super::PgColKind;
use crate::{Error, Result};
/// True when `tg-core` was compiled with `--features postgres`.
#[inline]
pub const fn has_postgres_connector() -> bool {
    cfg!(feature = "postgres")
}
#[cfg(not(feature = "postgres"))]
pub(super) fn pg_feature_unavailable_err() -> Error {
    Error::BackendNotAvailable {
        backend: "postgres".into(),
        reason: "PostgreSQL binary COPY connector requires Cargo feature 'postgres' (--features postgres)".into(),
    }
}

#[cfg(feature = "postgres")]
pub(super) fn map_pg_err(err: postgres::Error) -> Error {
    Error::Runtime(format!("PostgreSQL connector error: {}", err))
}

#[cfg(feature = "postgres")]
pub(super) fn connect_pg_client(dsn: &str) -> Result<postgres::Client> {
    if dsn.trim().is_empty() {
        return Err(Error::InvalidArgument(
            "PostgreSQL connection DSN must not be empty".into(),
        ));
    }
    postgres::Client::connect(dsn, postgres::NoTls).map_err(map_pg_err)
}

#[cfg(feature = "postgres")]
pub(super) fn describe_query_columns(
    tx: &mut postgres::Transaction<'_>,
    select_sql: &str,
) -> Result<Vec<PgColKind>> {
    let stmt = tx.prepare(select_sql).map_err(map_pg_err)?;
    stmt.columns()
        .iter()
        .map(|col| PgColKind::from_oid_and_name(col.type_().oid(), col.type_().name()))
        .collect()
}

/// Planner values describe the result set. No DSN, query or plan text leaves
/// this module. Estimates cannot authorize a full import.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct PgEstimate {
    pub edge_rows: u64,
    pub edge_width_bytes: u64,
    pub node_rows: Option<u64>,
    pub node_width_bytes: Option<u64>,
}

#[cfg(feature = "postgres")]
pub fn explain_pg(
    dsn: &str,
    query: &str,
    opts: &super::PgEdgeOpts,
    timeout_ms: u32,
) -> Result<PgEstimate> {
    fn estimate(
        tx: &mut postgres::Transaction<'_>,
        query: &str,
        validate: impl FnOnce(&[PgColKind]) -> Result<()>,
    ) -> Result<(u64, u64)> {
        let sql = super::sanitize_pg_select_query(query)?;
        validate(&describe_query_columns(tx, sql)?)?;
        let plan = tx
            .simple_query(&format!("EXPLAIN (FORMAT JSON) {sql}"))
            .map_err(map_pg_err)?;
        let json = plan
            .iter()
            .find_map(|message| match message {
                postgres::SimpleQueryMessage::Row(row) => row.get(0),
                _ => None,
            })
            .ok_or_else(|| Error::Runtime("missing PostgreSQL plan".into()))?;
        let value: serde_json::Value = serde_json::from_str(json)?;
        let field = |key: &str| {
            value[0]["Plan"][key]
                .as_u64()
                .ok_or_else(|| Error::Runtime("missing PostgreSQL estimate".into()))
        };
        Ok((field("Plan Rows")?, field("Plan Width")?))
    }
    if timeout_ms == 0 || timeout_ms > i32::MAX as u32 {
        return Err(Error::InvalidArgument(
            "invalid PG statement timeout".into(),
        ));
    }
    let mut client = connect_pg_client(dsn)?;
    let mut tx = client
        .build_transaction()
        .isolation_level(postgres::IsolationLevel::RepeatableRead)
        .read_only(true)
        .start()
        .map_err(map_pg_err)?;
    tx.simple_query(&format!("SET LOCAL statement_timeout = {timeout_ms}"))
        .map_err(map_pg_err)?;
    let (edge_rows, edge_width_bytes) = estimate(&mut tx, query, |columns| {
        super::import::edge_columns(columns, opts.direct_node_ids)
    })?;
    let nodes = opts
        .nodes_query
        .as_deref()
        .map(|q| {
            estimate(&mut tx, q, |columns| {
                super::import::node_column(columns, opts.direct_node_ids).map(|_| ())
            })
        })
        .transpose()?;
    tx.commit().map_err(map_pg_err)?;
    Ok(PgEstimate {
        edge_rows,
        edge_width_bytes,
        node_rows: nodes.map(|v| v.0),
        node_width_bytes: nodes.map(|v| v.1),
    })
}

#[cfg(not(feature = "postgres"))]
pub fn explain_pg(
    _dsn: &str,
    _query: &str,
    _opts: &super::PgEdgeOpts,
    _timeout_ms: u32,
) -> Result<PgEstimate> {
    Err(pg_feature_unavailable_err())
}
