use super::parse_pg_copy_target;
use super::{PgColKind, connection::*, encode::*};
use crate::{CsrGraph, DiskGraphCatalog};
use crate::{Error, Result};
use std::io::{BufWriter, Write};
/// Encode all edges of an in-memory [`CsrGraph`] into a PostgreSQL `COPY FROM STDIN (FORMAT BINARY)`
/// stream (`2` columns `(src, dst)` or `3` columns `(src, dst, weight)`).
///
/// For undirected graphs, emits each undirected edge once (`src <= dst`) to avoid duplicate rows.
pub fn encode_pg_copy_edges_binary<W: Write>(
    writer: W,
    csr: &CsrGraph,
    col_kinds: &[PgColKind],
) -> Result<usize> {
    if col_kinds.len() != 2 && col_kinds.len() != 3 {
        return Err(Error::InvalidArgument(format!(
            "PostgreSQL edge export target must have 2 or 3 columns (src, dst[, weight]), got {}",
            col_kinds.len()
        )));
    }
    let has_weight = col_kinds.len() == 3;
    let field_count_be = (col_kinds.len() as i16).to_be_bytes();
    let names = csr.node_names.as_deref();

    let mut bw = BufWriter::with_capacity(256 * 1024, writer);
    write_pg_binary_header(&mut bw)?;

    let mut num_scratch = [0_u8; 40];
    let mut exported = 0_usize;

    for u in 0..csr.num_nodes {
        let s = csr.indptr[u] as usize;
        let e = csr.indptr[u + 1] as usize;
        let u32_id = u as u32;
        for pos in s..e {
            let v32_id = csr.indices[pos];
            if !csr.directed && u32_id > v32_id {
                continue;
            }
            bw.write_all(&field_count_be)?;
            write_pg_vertex_field(&mut bw, col_kinds[0], u32_id, names, &mut num_scratch)?;
            write_pg_vertex_field(&mut bw, col_kinds[1], v32_id, names, &mut num_scratch)?;
            if has_weight {
                write_pg_float_field(&mut bw, col_kinds[2], csr.weights[pos])?;
            }
            exported += 1;
        }
    }

    write_pg_binary_trailer(&mut bw)?;
    bw.flush()?;
    Ok(exported)
}

/// Stream an out-of-core [`DiskGraphCatalog`] directly into PostgreSQL `COPY FROM STDIN (FORMAT BINARY)`
/// via 2-slot Ping-Pong chunk reading without materializing the full graph in memory.
pub fn encode_pg_copy_catalog_edges_binary<W: Write>(
    writer: W,
    catalog: &DiskGraphCatalog,
    col_kinds: &[PgColKind],
) -> Result<usize> {
    if col_kinds.len() != 2 && col_kinds.len() != 3 {
        return Err(Error::InvalidArgument(format!(
            "PostgreSQL edge export target must have 2 or 3 columns, got {}",
            col_kinds.len()
        )));
    }
    let has_weight = col_kinds.len() == 3;
    let field_count_be = (col_kinds.len() as i16).to_be_bytes();
    let catalog_names = catalog.load_node_names()?;
    let names_ref = catalog_names.as_deref();

    let mut bw = BufWriter::with_capacity(256 * 1024, writer);
    write_pg_binary_header(&mut bw)?;

    let mut num_scratch = [0_u8; 40];
    let mut exported = 0_usize;

    catalog.stream_chunks_ping_pong(|chunk| {
        for local_u in 0..chunk.num_nodes {
            let u32_id = (chunk.start_node + local_u) as u32;
            let rs = chunk.indptr[local_u] as usize;
            let re = chunk.indptr[local_u + 1] as usize;
            for pos in rs..re {
                let v32_id = chunk.indices[pos];
                if !catalog.directed && u32_id > v32_id {
                    continue;
                }
                bw.write_all(&field_count_be)?;
                write_pg_vertex_field(&mut bw, col_kinds[0], u32_id, names_ref, &mut num_scratch)?;
                write_pg_vertex_field(&mut bw, col_kinds[1], v32_id, names_ref, &mut num_scratch)?;
                if has_weight {
                    write_pg_float_field(&mut bw, col_kinds[2], chunk.weights[pos])?;
                }
                exported += 1;
            }
        }
        Ok(())
    })?;

    write_pg_binary_trailer(&mut bw)?;
    bw.flush()?;
    Ok(exported)
}

/// Encode per-vertex `f32` scores (`pagerank`, `ppr`, centrality) into a 2-column `(node_id, score)`
/// PostgreSQL `COPY FROM STDIN (FORMAT BINARY)` stream.
pub fn encode_pg_copy_node_scores_binary<W: Write>(
    writer: W,
    num_nodes: usize,
    node_names: Option<&[String]>,
    scores: &[f32],
    col_kinds: &[PgColKind],
) -> Result<usize> {
    if scores.len() != num_nodes {
        return Err(Error::InvalidArgument(format!(
            "scores length {} does not match graph num_nodes {}",
            scores.len(),
            num_nodes
        )));
    }
    if col_kinds.len() != 2 {
        return Err(Error::InvalidArgument(format!(
            "PostgreSQL node score export target must have 2 columns (node_id, score), got {}",
            col_kinds.len()
        )));
    }
    let mut bw = BufWriter::with_capacity(256 * 1024, writer);
    write_pg_binary_header(&mut bw)?;
    let field_count_be = 2_i16.to_be_bytes();
    let mut num_scratch = [0_u8; 40];

    for (u, &score) in scores.iter().enumerate() {
        bw.write_all(&field_count_be)?;
        write_pg_vertex_field(
            &mut bw,
            col_kinds[0],
            u as u32,
            node_names,
            &mut num_scratch,
        )?;
        write_pg_float_field(&mut bw, col_kinds[1], score)?;
    }

    write_pg_binary_trailer(&mut bw)?;
    bw.flush()?;
    Ok(num_nodes)
}

/// Encode per-vertex `u32` discrete labels (`leiden`, `louvain`, `wcc`, `scc`, `k_core`) into a
/// 2-column `(node_id, label)` PostgreSQL `COPY FROM STDIN (FORMAT BINARY)` stream.
pub fn encode_pg_copy_node_labels_binary<W: Write>(
    writer: W,
    num_nodes: usize,
    node_names: Option<&[String]>,
    labels: &[u32],
    col_kinds: &[PgColKind],
) -> Result<usize> {
    if labels.len() != num_nodes {
        return Err(Error::InvalidArgument(format!(
            "labels length {} does not match graph num_nodes {}",
            labels.len(),
            num_nodes
        )));
    }
    if col_kinds.len() != 2 {
        return Err(Error::InvalidArgument(format!(
            "PostgreSQL node label export target must have 2 columns (node_id, label), got {}",
            col_kinds.len()
        )));
    }
    let mut bw = BufWriter::with_capacity(256 * 1024, writer);
    write_pg_binary_header(&mut bw)?;
    let field_count_be = 2_i16.to_be_bytes();
    let mut num_scratch = [0_u8; 40];

    for (u, &label) in labels.iter().enumerate() {
        bw.write_all(&field_count_be)?;
        write_pg_vertex_field(
            &mut bw,
            col_kinds[0],
            u as u32,
            node_names,
            &mut num_scratch,
        )?;
        write_pg_label_field(&mut bw, col_kinds[1], label, &mut num_scratch)?;
    }

    write_pg_binary_trailer(&mut bw)?;
    bw.flush()?;
    Ok(num_nodes)
}
/// Bulk-write all edges of a [`CsrGraph`] into PostgreSQL `table` via `COPY ... FROM STDIN (FORMAT BINARY)`.
#[cfg(feature = "postgres")]
pub fn export_graph_pg(csr: &CsrGraph, dsn: &str, table: &str) -> Result<usize> {
    let (select_sql, copy_sql) = parse_pg_copy_target(table)?;
    let mut client = connect_pg_client(dsn)?;
    let mut tx = client.transaction().map_err(map_pg_err)?;
    let col_kinds = describe_query_columns(&mut tx, &select_sql)?;
    let mut writer = tx.copy_in(&copy_sql).map_err(map_pg_err)?;
    let rows = encode_pg_copy_edges_binary(&mut writer, csr, &col_kinds)?;
    writer.finish().map_err(map_pg_err)?;
    tx.commit().map_err(map_pg_err)?;
    Ok(rows)
}

/// Bulk-write all edges of a [`CsrGraph`] into PostgreSQL `table`.
#[cfg(not(feature = "postgres"))]
pub fn export_graph_pg(_csr: &CsrGraph, _dsn: &str, table: &str) -> Result<usize> {
    let _ = parse_pg_copy_target(table)?;
    Err(pg_feature_unavailable_err())
}

/// Bulk-write all edges of an out-of-core [`DiskGraphCatalog`] into PostgreSQL `table` via
/// 2-slot Ping-Pong chunk streaming and `COPY ... FROM STDIN (FORMAT BINARY)`.
#[cfg(feature = "postgres")]
pub fn export_catalog_pg(catalog: &DiskGraphCatalog, dsn: &str, table: &str) -> Result<usize> {
    let (select_sql, copy_sql) = parse_pg_copy_target(table)?;
    let mut client = connect_pg_client(dsn)?;
    let mut tx = client.transaction().map_err(map_pg_err)?;
    let col_kinds = describe_query_columns(&mut tx, &select_sql)?;
    let mut writer = tx.copy_in(&copy_sql).map_err(map_pg_err)?;
    let rows = encode_pg_copy_catalog_edges_binary(&mut writer, catalog, &col_kinds)?;
    writer.finish().map_err(map_pg_err)?;
    tx.commit().map_err(map_pg_err)?;
    Ok(rows)
}

/// Bulk-write all edges of an out-of-core [`DiskGraphCatalog`] into PostgreSQL `table`.
#[cfg(not(feature = "postgres"))]
pub fn export_catalog_pg(_catalog: &DiskGraphCatalog, _dsn: &str, table: &str) -> Result<usize> {
    let _ = parse_pg_copy_target(table)?;
    Err(pg_feature_unavailable_err())
}

/// Bulk-write per-vertex `f32` scores (`(node_id, score)`) into PostgreSQL `table` via binary `COPY`.
#[cfg(feature = "postgres")]
pub fn export_node_scores_pg(
    num_nodes: usize,
    node_names: Option<&[String]>,
    scores: &[f32],
    dsn: &str,
    table: &str,
) -> Result<usize> {
    let (select_sql, copy_sql) = parse_pg_copy_target(table)?;
    let mut client = connect_pg_client(dsn)?;
    let mut tx = client.transaction().map_err(map_pg_err)?;
    let col_kinds = describe_query_columns(&mut tx, &select_sql)?;
    let mut writer = tx.copy_in(&copy_sql).map_err(map_pg_err)?;
    let rows =
        encode_pg_copy_node_scores_binary(&mut writer, num_nodes, node_names, scores, &col_kinds)?;
    writer.finish().map_err(map_pg_err)?;
    tx.commit().map_err(map_pg_err)?;
    Ok(rows)
}

/// Bulk-write per-vertex `f32` scores into PostgreSQL `table`.
#[cfg(not(feature = "postgres"))]
pub fn export_node_scores_pg(
    num_nodes: usize,
    _node_names: Option<&[String]>,
    scores: &[f32],
    _dsn: &str,
    table: &str,
) -> Result<usize> {
    if scores.len() != num_nodes {
        return Err(Error::InvalidArgument(format!(
            "scores length {} does not match graph num_nodes {}",
            scores.len(),
            num_nodes
        )));
    }
    let _ = parse_pg_copy_target(table)?;
    Err(pg_feature_unavailable_err())
}

/// Bulk-write per-vertex `u32` community/component labels (`(node_id, label)`) into PostgreSQL `table` via binary `COPY`.
#[cfg(feature = "postgres")]
pub fn export_node_labels_pg(
    num_nodes: usize,
    node_names: Option<&[String]>,
    labels: &[u32],
    dsn: &str,
    table: &str,
) -> Result<usize> {
    let (select_sql, copy_sql) = parse_pg_copy_target(table)?;
    let mut client = connect_pg_client(dsn)?;
    let mut tx = client.transaction().map_err(map_pg_err)?;
    let col_kinds = describe_query_columns(&mut tx, &select_sql)?;
    let mut writer = tx.copy_in(&copy_sql).map_err(map_pg_err)?;
    let rows =
        encode_pg_copy_node_labels_binary(&mut writer, num_nodes, node_names, labels, &col_kinds)?;
    writer.finish().map_err(map_pg_err)?;
    tx.commit().map_err(map_pg_err)?;
    Ok(rows)
}

/// Bulk-write per-vertex `u32` labels into PostgreSQL `table`.
#[cfg(not(feature = "postgres"))]
pub fn export_node_labels_pg(
    num_nodes: usize,
    _node_names: Option<&[String]>,
    labels: &[u32],
    _dsn: &str,
    table: &str,
) -> Result<usize> {
    if labels.len() != num_nodes {
        return Err(Error::InvalidArgument(format!(
            "labels length {} does not match graph num_nodes {}",
            labels.len(),
            num_nodes
        )));
    }
    let _ = parse_pg_copy_target(table)?;
    Err(pg_feature_unavailable_err())
}
