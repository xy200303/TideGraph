//! Stream a single read-only snapshot. The planner grants capacity before
//! the collector grows. Both layouts consume the same decoded keys and rows.
use super::{PgEdgeOpts, connection::*, sanitize_pg_select_query};
use crate::edge_stage::{EdgeConfig, EdgeDemand, EdgeLayout, StagedGraph};
use crate::{Error, Result};
mod collect;
pub(super) use collect::Collector;

impl From<&PgEdgeOpts> for EdgeConfig {
    fn from(opts: &PgEdgeOpts) -> Self {
        Self {
            directed: opts.directed,
            chunk_nodes: opts.chunk_nodes,
            num_nodes_hint: opts.num_nodes_hint,
            direct_node_ids: opts.direct_node_ids,
            cache_dir: opts.cache_dir.clone(),
            cancellation: opts.cancellation.clone(),
        }
    }
}

pub fn validate_pg_input(query: &str, opts: &PgEdgeOpts) -> Result<()> {
    sanitize_pg_select_query(query)?;
    if let Some(q) = &opts.nodes_query {
        sanitize_pg_select_query(q)?;
    }
    validate_pg_options(opts)
}

// Validate roles before opening COPY, even when the result is empty or all
// values are NULL. EXPLAIN and the two storage layouts share this contract.
fn vertex_column(kind: super::PgColKind, direct: bool, role: &str) -> Result<()> {
    use super::PgColKind::*;
    match kind {
        Int2 | Int4 | Int8 | Oid => Ok(()),
        Uuid | Text if !direct => Ok(()),
        _ => Err(Error::InvalidArgument(format!(
            "unsupported PG {role} column {kind:?} for direct_node_ids={direct}"
        ))),
    }
}

#[cfg(feature = "postgres")]
pub(super) fn node_column(columns: &[super::PgColKind], direct: bool) -> Result<super::PgColKind> {
    let [kind] = columns else {
        return Err(Error::InvalidArgument(
            "nodes_query must return exactly one column".into(),
        ));
    };
    vertex_column(*kind, direct, "nodes_query")?;
    Ok(*kind)
}

pub(super) fn edge_columns(columns: &[super::PgColKind], direct: bool) -> Result<()> {
    use super::PgColKind::*;
    if !(2..=4).contains(&columns.len()) {
        return Err(Error::InvalidArgument(
            "expected PG src, dst[, weight[, timestamp]]; additional columns cannot be preserved"
                .into(),
        ));
    }
    vertex_column(columns[0], direct, "src")?;
    vertex_column(columns[1], direct, "dst")?;
    if let Some(kind) = columns.get(2)
        && !matches!(kind, Float4 | Float8 | Int2 | Int4 | Int8 | Numeric)
    {
        return Err(Error::InvalidArgument(format!(
            "unsupported PG weight column {kind:?}"
        )));
    }
    if let Some(kind) = columns.get(3)
        && !matches!(kind, Int4 | Int8 | Timestamp)
    {
        return Err(Error::InvalidArgument(format!(
            "unsupported PG timestamp column {kind:?}"
        )));
    }
    Ok(())
}

fn validate_pg_options(opts: &PgEdgeOpts) -> Result<()> {
    opts.cancellation.check()?;
    if opts.chunk_nodes == 0 || opts.num_nodes_hint.is_some_and(|v| v > u32::MAX as usize) {
        return Err(Error::InvalidArgument(
            "invalid PostgreSQL chunk size or vertex count".into(),
        ));
    }
    if !opts.direct_node_ids && opts.num_nodes_hint.is_some() {
        return Err(Error::InvalidArgument(
            "num_nodes_hint requires direct_node_ids".into(),
        ));
    }
    Ok(())
}

/// Pure COPY entry for readers already holding typed column metadata.
pub fn read_pg_copy<R: std::io::Read>(
    reader: R,
    columns: &[super::PgColKind],
    opts: &PgEdgeOpts,
    nodes: impl IntoIterator<Item = String>,
    admit: impl FnMut(EdgeDemand) -> Result<EdgeLayout>,
) -> Result<StagedGraph> {
    validate_pg_options(opts)?;
    let mut names = nodes.into_iter().peekable();
    if opts.direct_node_ids && names.peek().is_some() {
        return Err(Error::InvalidArgument(
            "named seeds require mapped PostgreSQL IDs".into(),
        ));
    }
    let mut stream = Collector::new(opts, columns, admit)?;
    for name in names {
        opts.cancellation.check()?;
        stream.seed(name.as_bytes())?;
    }
    stream.edges(reader, columns)?;
    stream.finish()
}

#[cfg(feature = "postgres")]
pub fn read_pg_graph(
    dsn: &str,
    query: &str,
    opts: &PgEdgeOpts,
    mut admit: impl FnMut(EdgeDemand) -> Result<EdgeLayout>,
) -> Result<StagedGraph> {
    validate_pg_input(query, opts)?;
    // Reject an impossible minimum before opening a connection. Column
    // metadata can increase the request before the first COPY is issued.
    admit(EdgeConfig::from(opts).minimum()?)?;
    let sql = sanitize_pg_select_query(query)?;
    let mut client = connect_pg_client(dsn)?;
    let mut tx = client
        .build_transaction()
        .isolation_level(postgres::IsolationLevel::RepeatableRead)
        .read_only(true)
        .start()
        .map_err(map_pg_err)?;
    let columns = describe_query_columns(&mut tx, sql)?;
    let node_input = opts
        .nodes_query
        .as_deref()
        .map(|nq| {
            let nq = sanitize_pg_select_query(nq)?;
            let cols = describe_query_columns(&mut tx, nq)?;
            node_column(&cols, opts.direct_node_ids).map(|kind| (nq, kind))
        })
        .transpose()?;
    let mut stream = Collector::new(opts, &columns, admit)?;
    if let Some((nq, kind)) = node_input {
        let nodes = tx
            .copy_out(&format!("COPY ({nq}) TO STDOUT (FORMAT BINARY)"))
            .map_err(map_pg_err)?;
        stream.nodes(nodes, kind)?;
    }
    let edges = tx
        .copy_out(&format!("COPY ({sql}) TO STDOUT (FORMAT BINARY)"))
        .map_err(map_pg_err)?;
    stream.edges(edges, &columns)?;
    opts.cancellation.check()?;
    tx.commit().map_err(map_pg_err)?;
    stream.finish()
}

#[cfg(not(feature = "postgres"))]
pub fn read_pg_graph(
    _dsn: &str,
    query: &str,
    opts: &PgEdgeOpts,
    _admit: impl FnMut(EdgeDemand) -> Result<EdgeLayout>,
) -> Result<StagedGraph> {
    validate_pg_input(query, opts)?;
    Err(pg_feature_unavailable_err())
}
