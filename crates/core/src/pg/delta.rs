use super::{
    PgColKind,
    connection::*,
    cursor::PgBinaryCopyCursor,
    decode::{decode_node_key_bytes, decode_timestamp_ms, decode_weight_f32},
    sanitize_pg_select_query,
};
use crate::{Error, Result};
use std::io::Read;
/// Incremental edge mutation row streamed from PostgreSQL `COPY (<delta_select>) TO STDOUT (FORMAT BINARY)`
/// for space-level monotonic `head_seq` catch-up (`seq_id > applied_seq`).
#[derive(Debug, Clone, PartialEq)]
pub struct PgDeltaRow {
    pub seq_id: i64,
    pub src_key: String,
    pub dst_key: String,
    pub weight: f32,
    pub edge_type: u16,
    pub timestamp_ms: Option<i64>,
    pub is_deleted: bool,
}

fn decode_pg_i64_scalar(kind: PgColKind, raw: &[u8], row_no: usize) -> Result<i64> {
    match kind {
        PgColKind::Int2 if raw.len() == 2 => Ok(i16::from_be_bytes([raw[0], raw[1]]) as i64),
        PgColKind::Int4 if raw.len() == 4 => {
            Ok(i32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]) as i64)
        }
        PgColKind::Oid if raw.len() == 4 => {
            Ok(u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]) as i64)
        }
        PgColKind::Int8 if raw.len() == 8 => Ok(i64::from_be_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ])),
        _ => Err(Error::InvalidArgument(format!(
            "expected integer PostgreSQL binary column at delta row {}, got {:?}",
            row_no, kind
        ))),
    }
}

fn decode_pg_bool_scalar(kind: PgColKind, raw: &[u8], row_no: usize) -> Result<bool> {
    match kind {
        PgColKind::Bool if raw.len() == 1 => Ok(raw[0] != 0),
        PgColKind::Int2 | PgColKind::Int4 | PgColKind::Int8 => {
            Ok(decode_pg_i64_scalar(kind, raw, row_no)? != 0)
        }
        _ => Err(Error::InvalidArgument(format!(
            "expected boolean/integer is_deleted column at delta row {}, got {:?}",
            row_no, kind
        ))),
    }
}

/// Parse a PostgreSQL binary `COPY` delta stream returning 3 to 7 columns:
/// `(seq_id, src_id, dst_id[, weight[, edge_type[, timestamp_ms[, is_deleted]]]])`.
pub fn parse_pg_copy_delta_rows_binary<R: Read>(
    reader: R,
    col_kinds: &[PgColKind],
) -> Result<Vec<PgDeltaRow>> {
    if !(3..=7).contains(&col_kinds.len()) {
        return Err(Error::InvalidArgument(format!(
            "PostgreSQL delta query must return 3..=7 columns (seq_id, src, dst[, weight[, edge_type[, ts[, is_deleted]]]]), got {}",
            col_kinds.len()
        )));
    }
    let expected = col_kinds.len();
    let mut cur = PgBinaryCopyCursor::new(reader)?;
    let mut f_buf = Vec::with_capacity(64);
    let mut num_scratch = [0_u8; 40];
    let mut uuid_scratch = [0_u8; 36];
    let mut out = Vec::new();
    let mut row_no = 0_usize;

    while let Some(ncols) = cur.next_row_fields()? {
        row_no += 1;
        if ncols != expected {
            return Err(Error::InvalidArgument(format!(
                "expected {} columns in PostgreSQL delta row {}, got {}",
                expected, row_no, ncols
            )));
        }
        if !cur.read_field_into(&mut f_buf)? {
            return Err(Error::InvalidArgument(format!(
                "NULL seq_id in PostgreSQL delta row {}",
                row_no
            )));
        }
        let seq_id = decode_pg_i64_scalar(col_kinds[0], &f_buf, row_no)?;

        if !cur.read_field_into(&mut f_buf)? {
            return Err(Error::InvalidArgument(format!(
                "NULL src_id in PostgreSQL delta row {}",
                row_no
            )));
        }
        let src_bytes = decode_node_key_bytes(
            col_kinds[1],
            &f_buf,
            &mut num_scratch,
            &mut uuid_scratch,
            row_no,
        )?;
        let src_key = String::from_utf8_lossy(src_bytes).into_owned();

        if !cur.read_field_into(&mut f_buf)? {
            return Err(Error::InvalidArgument(format!(
                "NULL dst_id in PostgreSQL delta row {}",
                row_no
            )));
        }
        let dst_bytes = decode_node_key_bytes(
            col_kinds[2],
            &f_buf,
            &mut num_scratch,
            &mut uuid_scratch,
            row_no,
        )?;
        let dst_key = String::from_utf8_lossy(dst_bytes).into_owned();

        let weight = if expected >= 4 && cur.read_field_into(&mut f_buf)? {
            decode_weight_f32(col_kinds[3], &f_buf, row_no)?
        } else {
            1.0
        };
        let edge_type = if expected >= 5 && cur.read_field_into(&mut f_buf)? {
            let v = decode_pg_i64_scalar(col_kinds[4], &f_buf, row_no)?;
            u16::try_from(v).unwrap_or(0)
        } else {
            0
        };
        let timestamp_ms = if expected >= 6 {
            if cur.read_field_into(&mut f_buf)? {
                Some(decode_timestamp_ms(col_kinds[5], &f_buf, row_no)?)
            } else {
                None
            }
        } else {
            None
        };
        let is_deleted = if expected >= 7 && cur.read_field_into(&mut f_buf)? {
            decode_pg_bool_scalar(col_kinds[6], &f_buf, row_no)?
        } else {
            false
        };

        out.push(PgDeltaRow {
            seq_id,
            src_key,
            dst_key,
            weight,
            edge_type,
            timestamp_ms,
            is_deleted,
        });
    }
    Ok(out)
}

/// Pull incremental `seq_id > applied_seq` edge mutations from PostgreSQL inside a `READ ONLY`
/// transaction via `COPY (<query>) TO STDOUT (FORMAT BINARY)`.
#[cfg(feature = "postgres")]
pub fn pull_pg_delta_rows(dsn: &str, query: &str) -> Result<Vec<PgDeltaRow>> {
    let delta_sql = sanitize_pg_select_query(query)?;
    let mut client = connect_pg_client(dsn)?;
    let mut tx = client
        .build_transaction()
        .read_only(true)
        .start()
        .map_err(map_pg_err)?;
    let col_kinds = describe_query_columns(&mut tx, delta_sql)?;
    let copy_sql = format!("COPY ({}) TO STDOUT (FORMAT BINARY)", delta_sql);
    let reader = tx.copy_out(&copy_sql).map_err(map_pg_err)?;
    let rows = parse_pg_copy_delta_rows_binary(reader, &col_kinds)?;
    tx.commit().map_err(map_pg_err)?;
    Ok(rows)
}

/// Pull incremental `seq_id > applied_seq` edge mutations from PostgreSQL.
#[cfg(not(feature = "postgres"))]
pub fn pull_pg_delta_rows(_dsn: &str, query: &str) -> Result<Vec<PgDeltaRow>> {
    let _ = sanitize_pg_select_query(query)?;
    Err(pg_feature_unavailable_err())
}
