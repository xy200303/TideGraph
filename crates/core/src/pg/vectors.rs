use super::{
    PgColKind,
    connection::*,
    cursor::PgBinaryCopyCursor,
    decode::{decode_node_key_bytes, decode_vector_into_flat},
    sanitize_pg_select_query,
};
use crate::DenseVectorSet;
use crate::{Error, Result};
use std::io::Read;
/// Parse a PostgreSQL `COPY (<vector_select>) TO STDOUT (FORMAT BINARY)` stream into an
/// L2-normalized [`DenseVectorSet`] (`1` column `(embedding)` or `2` columns `(node_id, embedding)`).
pub fn parse_pg_copy_vectors_binary<R: Read>(
    reader: R,
    col_kinds: &[PgColKind],
) -> Result<DenseVectorSet> {
    if col_kinds.is_empty() || col_kinds.len() > 2 {
        return Err(Error::InvalidArgument(format!(
            "PostgreSQL vector query must return 1 column (embedding) or 2 columns (node_id, embedding), got {}",
            col_kinds.len()
        )));
    }
    let has_id = col_kinds.len() == 2;
    let vec_kind = col_kinds[col_kinds.len() - 1];

    let mut cur = PgBinaryCopyCursor::new(reader)?;
    let mut f_id = Vec::with_capacity(64);
    let mut f_vec = Vec::with_capacity(4096);
    let mut num_scratch = [0_u8; 40];
    let mut uuid_scratch = [0_u8; 36];

    let mut node_names: Option<Vec<String>> = if has_id { Some(Vec::new()) } else { None };
    let mut flat_vectors: Vec<f32> = Vec::new();
    let mut expected_dim: Option<usize> = None;
    let mut row_no = 0_usize;

    while let Some(ncols) = cur.next_row_fields()? {
        row_no += 1;
        if ncols != col_kinds.len() {
            return Err(Error::InvalidArgument(format!(
                "expected {} columns in PostgreSQL vector COPY row {}, got {}",
                col_kinds.len(),
                row_no,
                ncols
            )));
        }
        if has_id {
            if !cur.read_field_into(&mut f_id)? {
                return Err(Error::InvalidArgument(format!(
                    "NULL node_id at PostgreSQL vector COPY row {}",
                    row_no
                )));
            }
            let key = decode_node_key_bytes(
                col_kinds[0],
                &f_id,
                &mut num_scratch,
                &mut uuid_scratch,
                row_no,
            )?;
            let name_str = std::str::from_utf8(key).map_err(|e| {
                Error::InvalidArgument(format!("invalid UTF-8 node_id at row {}: {}", row_no, e))
            })?;
            if let Some(ref mut names) = node_names {
                names.push(name_str.to_owned());
            }
        }
        if !cur.read_field_into(&mut f_vec)? {
            return Err(Error::InvalidArgument(format!(
                "NULL embedding vector at PostgreSQL vector COPY row {}",
                row_no
            )));
        }
        let dim = decode_vector_into_flat(vec_kind, &f_vec, &mut flat_vectors, row_no)?;
        match expected_dim {
            None => expected_dim = Some(dim),
            Some(prev) if prev != dim => {
                return Err(Error::InvalidArgument(format!(
                    "inconsistent embedding dimension at row {}: expected {}, got {}",
                    row_no, prev, dim
                )));
            }
            Some(_) => {}
        }
    }

    let dim = expected_dim
        .ok_or_else(|| Error::InvalidArgument("PostgreSQL vector query returned 0 rows".into()))?;
    DenseVectorSet::from_flat_f32(&flat_vectors, dim, node_names)
}
/// Stream `pgvector` (`vector` / `halfvec`) or PostgreSQL `float4[]` / `float8[]` embeddings
/// via `COPY (<query>) TO STDOUT (FORMAT BINARY)` into an L2-normalized [`DenseVectorSet`].
#[cfg(feature = "postgres")]
pub fn load_vectors_pg(dsn: &str, query: &str) -> Result<DenseVectorSet> {
    let vec_sql = sanitize_pg_select_query(query)?;
    let mut client = connect_pg_client(dsn)?;
    let mut tx = client
        .build_transaction()
        .read_only(true)
        .start()
        .map_err(map_pg_err)?;

    let col_kinds = describe_query_columns(&mut tx, vec_sql)?;
    let copy_sql = format!("COPY ({}) TO STDOUT (FORMAT BINARY)", vec_sql);
    let reader = tx.copy_out(&copy_sql).map_err(map_pg_err)?;
    let vecs = parse_pg_copy_vectors_binary(reader, &col_kinds)?;
    tx.commit().map_err(map_pg_err)?;
    Ok(vecs)
}

/// Stream `pgvector` or `float4[]` embeddings from PostgreSQL into a [`DenseVectorSet`].
#[cfg(not(feature = "postgres"))]
pub fn load_vectors_pg(_dsn: &str, query: &str) -> Result<DenseVectorSet> {
    let _ = sanitize_pg_select_query(query)?;
    Err(pg_feature_unavailable_err())
}
