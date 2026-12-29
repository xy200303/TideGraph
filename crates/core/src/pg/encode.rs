use super::{
    PG_COPY_BINARY_SIGNATURE, PgColKind,
    decode::{format_u32_ascii, parse_uuid_ascii},
};
use crate::{Error, Result};
use std::io::Write;
#[inline]
pub(super) fn write_pg_binary_header<W: Write>(w: &mut W) -> Result<()> {
    w.write_all(PG_COPY_BINARY_SIGNATURE)?;
    w.write_all(&0_i32.to_be_bytes())?; // flags
    w.write_all(&0_i32.to_be_bytes())?; // header extension length
    Ok(())
}

#[inline]
pub(super) fn write_pg_binary_trailer<W: Write>(w: &mut W) -> Result<()> {
    w.write_all(&(-1_i16).to_be_bytes())?;
    Ok(())
}

#[inline]
pub(super) fn write_pg_vertex_field<W: Write>(
    w: &mut W,
    kind: PgColKind,
    node_id: u32,
    node_names: Option<&[String]>,
    num_scratch: &mut [u8; 40],
) -> Result<()> {
    let ext_name = node_names
        .and_then(|ns| ns.get(node_id as usize))
        .map(String::as_str);
    match kind {
        PgColKind::Int2 => {
            let val: i16 = match ext_name {
                Some(s) => s.trim().parse::<i16>().map_err(|_| {
                    Error::InvalidArgument(format!(
                        "vertex label '{}' cannot be exported into SMALLINT column",
                        s
                    ))
                })?,
                None => i16::try_from(node_id).map_err(|_| {
                    Error::InvalidArgument(format!("vertex ID {} exceeds SMALLINT range", node_id))
                })?,
            };
            w.write_all(&2_i32.to_be_bytes())?;
            w.write_all(&val.to_be_bytes())?;
        }
        PgColKind::Int4 => {
            let val: i32 = match ext_name {
                Some(s) => s.trim().parse::<i32>().map_err(|_| {
                    Error::InvalidArgument(format!(
                        "vertex label '{}' cannot be exported into INTEGER column",
                        s
                    ))
                })?,
                None => i32::try_from(node_id).map_err(|_| {
                    Error::InvalidArgument(format!("vertex ID {} exceeds INTEGER range", node_id))
                })?,
            };
            w.write_all(&4_i32.to_be_bytes())?;
            w.write_all(&val.to_be_bytes())?;
        }
        PgColKind::Oid => {
            let val: u32 = match ext_name {
                Some(s) => s.trim().parse::<u32>().map_err(|_| {
                    Error::InvalidArgument(format!(
                        "vertex label '{}' cannot be exported into OID column",
                        s
                    ))
                })?,
                None => node_id,
            };
            w.write_all(&4_i32.to_be_bytes())?;
            w.write_all(&val.to_be_bytes())?;
        }
        PgColKind::Int8 => {
            let val: i64 = match ext_name {
                Some(s) => s.trim().parse::<i64>().map_err(|_| {
                    Error::InvalidArgument(format!(
                        "vertex label '{}' cannot be exported into BIGINT column",
                        s
                    ))
                })?,
                None => node_id as i64,
            };
            w.write_all(&8_i32.to_be_bytes())?;
            w.write_all(&val.to_be_bytes())?;
        }
        PgColKind::Uuid => {
            let s = ext_name.ok_or_else(|| {
                Error::InvalidArgument(
                    "exporting into UUID column requires external UUID node_names on Graph".into(),
                )
            })?;
            let raw = parse_uuid_ascii(s)?;
            w.write_all(&16_i32.to_be_bytes())?;
            w.write_all(&raw)?;
        }
        PgColKind::Text => {
            let bytes = match ext_name {
                Some(s) => s.as_bytes(),
                None => format_u32_ascii(node_id, num_scratch),
            };
            let len = i32::try_from(bytes.len()).map_err(|_| {
                Error::InvalidArgument("vertex label byte length overflows i32".into())
            })?;
            w.write_all(&len.to_be_bytes())?;
            w.write_all(bytes)?;
        }
        other => {
            return Err(Error::InvalidArgument(format!(
                "unsupported destination vertex column type {:?} in PostgreSQL export",
                other
            )));
        }
    }
    Ok(())
}

#[inline]
pub(super) fn write_pg_float_field<W: Write>(w: &mut W, kind: PgColKind, val: f32) -> Result<()> {
    match kind {
        PgColKind::Float4 => {
            w.write_all(&4_i32.to_be_bytes())?;
            w.write_all(&val.to_be_bytes())?;
        }
        PgColKind::Float8 => {
            w.write_all(&8_i32.to_be_bytes())?;
            w.write_all(&(val as f64).to_be_bytes())?;
        }
        other => {
            return Err(Error::InvalidArgument(format!(
                "unsupported destination float column type {:?} (expected REAL or DOUBLE PRECISION)",
                other
            )));
        }
    }
    Ok(())
}

#[inline]
pub(super) fn write_pg_label_field<W: Write>(
    w: &mut W,
    kind: PgColKind,
    label: u32,
    num_scratch: &mut [u8; 40],
) -> Result<()> {
    match kind {
        PgColKind::Int2 => {
            let v = i16::try_from(label).map_err(|_| {
                Error::InvalidArgument(format!("label {} exceeds SMALLINT range", label))
            })?;
            w.write_all(&2_i32.to_be_bytes())?;
            w.write_all(&v.to_be_bytes())?;
        }
        PgColKind::Int4 => {
            let v = i32::try_from(label).map_err(|_| {
                Error::InvalidArgument(format!("label {} exceeds INTEGER range", label))
            })?;
            w.write_all(&4_i32.to_be_bytes())?;
            w.write_all(&v.to_be_bytes())?;
        }
        PgColKind::Oid => {
            w.write_all(&4_i32.to_be_bytes())?;
            w.write_all(&label.to_be_bytes())?;
        }
        PgColKind::Int8 => {
            w.write_all(&8_i32.to_be_bytes())?;
            w.write_all(&(label as i64).to_be_bytes())?;
        }
        PgColKind::Text => {
            let bytes = format_u32_ascii(label, num_scratch);
            w.write_all(&(bytes.len() as i32).to_be_bytes())?;
            w.write_all(bytes)?;
        }
        other => {
            return Err(Error::InvalidArgument(format!(
                "unsupported destination label column type {:?}",
                other
            )));
        }
    }
    Ok(())
}
