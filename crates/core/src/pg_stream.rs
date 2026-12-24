//! PostgreSQL binary `COPY (FORMAT BINARY)` streaming graph, `pgvector` embedding, and result
//! writeback connector (`--features postgres`).
//!
//! Design rationale:
//! - Uses PostgreSQL's binary `COPY` wire stream rather than row-by-row text `SELECT` or batched
//!   `INSERT`, eliminating intermediate CSV files, text float parsing, and per-row heap allocations.
//! - Read entry points (`import_graph_pg*`, `scan_graph_pg*`, `load_vectors_pg`) execute inside a
//!   database-enforced `READ ONLY` transaction (`SET TRANSACTION READ ONLY`) and prepare the
//!   single-statement `SELECT` query first to inspect exact PostgreSQL column OIDs and extension
//!   types (`pgvector`'s `vector` / `halfvec`, native `float4[]` / `float8[]`, integer/UUID/text IDs).
//! - Write entry points (`export_graph_pg`, `export_catalog_pg`, `export_node_scores_pg`,
//!   `export_node_labels_pg`) validate target SQL identifiers strictly, inspect target column types
//!   via `SELECT ... LIMIT 0`, and stream binary tuples atomically via `COPY ... FROM STDIN (FORMAT BINARY)`.

#[cfg(feature = "postgres")]
use std::collections::hash_map::DefaultHasher;
use std::fs::{self, File};
#[cfg(feature = "postgres")]
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use ahash::AHashMap;

use crate::catalog::DiskGraphCatalog;
use crate::csv_stream::{
    BoundedBucketWriter, finalize_buckets_to_graphar_catalog, intern_stream_node,
};
use crate::error::{Error, Result};
use crate::graph::{CsrGraph, DenseVectorSet};

/// PostgreSQL binary `COPY` stream signature (`11 bytes`: `"PGCOPY\n\xff\r\n\0"`).
pub const PG_COPY_BINARY_SIGNATURE: &[u8; 11] = b"PGCOPY\n\xff\r\n\0";

/// Default vertex partition size (`65_536` vertices per GraphAr chunk) for `scan_graph_pg_with`.
pub const DEFAULT_PG_CHUNK_NODES: usize = 65_536;

/// Microsecond offset between Unix epoch (`1970-01-01`) and PostgreSQL epoch (`2000-01-01`) in ms.
const PG_EPOCH_UNIX_OFFSET_MS: i64 = 946_684_800_000;

/// Options controlling PostgreSQL binary `COPY` edge ingestion (`import_pg_with` / `scan_pg_with`).
#[derive(Debug, Clone)]
pub struct PgEdgeOpts {
    /// Whether edges are directed (`true` by default).
    pub directed: bool,
    /// When `true`, treat integer `src` and `dst` columns directly as compact `0..N-1` `u32` IDs
    /// without hash-table interning. When `false` (default), intern arbitrary integer, UUID, or
    /// text identifiers into `0..N-1` and preserve external keys in `Graph::node_names`.
    pub direct_node_ids: bool,
    /// Optional minimum vertex count hint when `direct_node_ids == true`.
    pub num_nodes_hint: Option<usize>,
    /// Optional companion read-only SQL `SELECT node_id FROM ...` executed in the same transaction
    /// prior to the edge query so degree-0 isolated vertices are preserved in deterministic order.
    pub nodes_query: Option<String>,
    /// Vertex partition size (`chunk_nodes`, default `65_536`) used by `scan_pg_with`.
    pub chunk_nodes: usize,
    /// Optional output GraphAr directory for `scan_pg_with` (`None` allocates a temp directory).
    pub cache_dir: Option<PathBuf>,
}

impl Default for PgEdgeOpts {
    fn default() -> Self {
        Self {
            directed: true,
            direct_node_ids: false,
            num_nodes_hint: None,
            nodes_query: None,
            chunk_nodes: DEFAULT_PG_CHUNK_NODES,
            cache_dir: None,
        }
    }
}

impl PgEdgeOpts {
    /// Construct default [`PgEdgeOpts`] (`directed = true`, `direct_node_ids = false`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set graph directionality.
    pub fn with_directed(mut self, directed: bool) -> Self {
        self.directed = directed;
        self
    }

    /// Configure whether integer endpoint columns map directly to `0..N-1` `u32` IDs without interning.
    pub fn with_direct_node_ids(mut self, direct: bool) -> Self {
        self.direct_node_ids = direct;
        self
    }

    /// Set optional minimum vertex count hint (used when `direct_node_ids == true`).
    pub fn with_num_nodes_hint(mut self, hint: Option<usize>) -> Self {
        self.num_nodes_hint = hint;
        self
    }

    /// Set optional companion `SELECT node_id FROM ...` query preserving isolated vertices.
    pub fn with_nodes_query(mut self, query: Option<String>) -> Self {
        self.nodes_query = query;
        self
    }

    /// Set source vertex chunk size for out-of-core `scan_pg_with`.
    pub fn with_chunk_nodes(mut self, chunk_nodes: usize) -> Self {
        self.chunk_nodes = chunk_nodes.max(1);
        self
    }

    /// Set explicit GraphAr output directory for out-of-core `scan_pg_with`.
    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }
}

/// Supported PostgreSQL column wire formats in `COPY (FORMAT BINARY)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PgColKind {
    /// `BOOLEAN` (`bool`, OID 16, 1-byte `0`/`1`).
    Bool,
    /// `SMALLINT` (`int2`, OID 21, 2-byte big-endian signed integer).
    Int2,
    /// `INTEGER` (`int4`, OID 23, 4-byte big-endian signed integer).
    Int4,
    /// `OID` (`oid`, OID 26, 4-byte big-endian unsigned integer).
    Oid,
    /// `BIGINT` (`int8`, OID 20, 8-byte big-endian signed integer).
    Int8,
    /// `REAL` (`float4`, OID 700, 4-byte big-endian IEEE-754 float).
    Float4,
    /// `DOUBLE PRECISION` (`float8`, OID 701, 8-byte big-endian IEEE-754 float).
    Float8,
    /// `NUMERIC` / `DECIMAL` (`numeric`, OID 1700, base-10000 big-endian limbs).
    Numeric,
    /// `TEXT` / `VARCHAR` / `BPCHAR` / `NAME` (OIDs 25, 1043, 1042, 19; raw UTF-8 bytes).
    Text,
    /// `UUID` (`uuid`, OID 2950, 16-byte binary RFC 4122 UUID).
    Uuid,
    /// `TIMESTAMP` / `TIMESTAMPTZ` (OIDs 1114, 1184; `i64` microseconds since `2000-01-01 UTC`).
    Timestamp,
    /// `REAL[]` (`_float4`, OID 1021; 1D binary PostgreSQL float4 array).
    Float4Array,
    /// `DOUBLE PRECISION[]` (`_float8`, OID 1022; 1D binary PostgreSQL float8 array).
    Float8Array,
    /// `pgvector` `vector` (`[dim: u16 BE, unused: u16 BE (0), values: dim * f32 BE]`).
    PgVector,
    /// `pgvector` `halfvec` (`[dim: u16 BE, unused: u16 BE (0), values: dim * f16 BE]`).
    PgHalfVec,
}

impl PgColKind {
    /// Resolve a PostgreSQL column OID and type name into a [`PgColKind`].
    pub fn from_oid_and_name(oid: u32, type_name: &str) -> Result<Self> {
        match oid {
            16 => Ok(Self::Bool),
            21 => Ok(Self::Int2),
            23 => Ok(Self::Int4),
            26 => Ok(Self::Oid),
            20 => Ok(Self::Int8),
            700 => Ok(Self::Float4),
            701 => Ok(Self::Float8),
            1700 => Ok(Self::Numeric),
            25 | 1043 | 1042 | 19 => Ok(Self::Text),
            2950 => Ok(Self::Uuid),
            1114 | 1184 => Ok(Self::Timestamp),
            1021 => Ok(Self::Float4Array),
            1022 => Ok(Self::Float8Array),
            _ => {
                if type_name.eq_ignore_ascii_case("vector") {
                    Ok(Self::PgVector)
                } else if type_name.eq_ignore_ascii_case("halfvec") {
                    Ok(Self::PgHalfVec)
                } else {
                    Err(Error::InvalidArgument(format!(
                        "unsupported PostgreSQL binary COPY column type '{}' (OID {})",
                        type_name, oid
                    )))
                }
            }
        }
    }
}

/// True when `tg-core` was compiled with `--features postgres`.
#[inline]
pub const fn has_postgres_connector() -> bool {
    cfg!(feature = "postgres")
}

/// Validate and normalize a read-only `SELECT` query before wrapping in `COPY (<query>) TO STDOUT`.
pub fn sanitize_pg_select_query(query: &str) -> Result<&str> {
    let mut trimmed = query.trim();
    while let Some(stripped) = trimmed.strip_suffix(';') {
        trimmed = stripped.trim_end();
    }
    if trimmed.is_empty() {
        return Err(Error::InvalidArgument(
            "PostgreSQL query must not be empty".into(),
        ));
    }
    Ok(trimmed)
}

fn validate_sql_identifier_segment(seg: &str) -> Result<()> {
    if seg.is_empty() {
        return Err(Error::InvalidArgument(
            "empty SQL identifier segment in PostgreSQL table target".into(),
        ));
    }
    if seg.starts_with('"') && seg.ends_with('"') && seg.len() >= 2 {
        let inner = &seg[1..seg.len() - 1];
        if inner.is_empty() {
            return Err(Error::InvalidArgument(
                "empty quoted SQL identifier in PostgreSQL table target".into(),
            ));
        }
        let bytes = inner.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                if i + 1 < bytes.len() && bytes[i + 1] == b'"' {
                    i += 2;
                    continue;
                }
                return Err(Error::InvalidArgument(format!(
                    "unescaped double quote inside SQL identifier '{}'",
                    seg
                )));
            }
            i += 1;
        }
        return Ok(());
    }
    let mut chars = seg.chars();
    let first = chars
        .next()
        .ok_or_else(|| Error::InvalidArgument("empty SQL identifier".into()))?;
    if !(first.is_ascii_alphabetic() || first == '_') {
        return Err(Error::InvalidArgument(format!(
            "invalid SQL identifier '{}': must start with ASCII letter, '_', or '\"'",
            seg
        )));
    }
    for ch in chars {
        if !(ch.is_ascii_alphanumeric() || ch == '_' || ch == '$') {
            return Err(Error::InvalidArgument(format!(
                "invalid character '{}' in SQL identifier '{}'",
                ch, seg
            )));
        }
    }
    Ok(())
}

/// Validate a PostgreSQL `COPY` table target (`table`, `schema.table`, or `schema.table (c1, c2, c3)`)
/// and return `(select_limit0_sql, copy_stdin_sql)`.
pub fn parse_pg_copy_target(target: &str) -> Result<(String, String)> {
    let trimmed = target.trim();
    if trimmed.is_empty() {
        return Err(Error::InvalidArgument(
            "PostgreSQL export target table must not be empty".into(),
        ));
    }

    let (table_part, cols_part) = match trimmed.find('(') {
        Some(open_idx) => {
            if !trimmed.ends_with(')') {
                return Err(Error::InvalidArgument(format!(
                    "malformed column list in PostgreSQL export target '{}'",
                    target
                )));
            }
            let tbl = trimmed[..open_idx].trim();
            let inside = trimmed[open_idx + 1..trimmed.len() - 1].trim();
            if inside.is_empty() {
                return Err(Error::InvalidArgument(
                    "PostgreSQL export target column list must not be empty".into(),
                ));
            }
            (tbl, Some(inside))
        }
        None => {
            if trimmed.contains(')') {
                return Err(Error::InvalidArgument(format!(
                    "unexpected ')' in PostgreSQL export target '{}'",
                    target
                )));
            }
            (trimmed, None)
        }
    };

    let mut table_segments = Vec::new();
    for seg in table_part.split('.') {
        let s = seg.trim();
        validate_sql_identifier_segment(s)?;
        table_segments.push(s);
    }
    if table_segments.len() > 2 {
        return Err(Error::InvalidArgument(format!(
            "PostgreSQL table reference '{}' may have at most schema.table",
            table_part
        )));
    }
    let qualified_table = table_segments.join(".");

    if let Some(cols_raw) = cols_part {
        let mut cols = Vec::new();
        for c in cols_raw.split(',') {
            let cs = c.trim();
            validate_sql_identifier_segment(cs)?;
            cols.push(cs);
        }
        let col_list = cols.join(", ");
        let select_sql = format!("SELECT {} FROM {} LIMIT 0", col_list, qualified_table);
        let copy_sql = format!(
            "COPY {} ({}) FROM STDIN (FORMAT BINARY)",
            qualified_table, col_list
        );
        Ok((select_sql, copy_sql))
    } else {
        let select_sql = format!("SELECT * FROM {} LIMIT 0", qualified_table);
        let copy_sql = format!("COPY {} FROM STDIN (FORMAT BINARY)", qualified_table);
        Ok((select_sql, copy_sql))
    }
}

// ============================================================================
// STACK-ALLOCATED ZERO-HEAP FORMATTERS & DECODERS FOR HOT COPY LOOPS
// ============================================================================

#[inline]
fn format_i64_ascii(val: i64, buf: &mut [u8; 40]) -> &[u8] {
    if val == 0 {
        buf[0] = b'0';
        return &buf[..1];
    }
    let neg = val < 0;
    let mut mag: u64 = if neg {
        val.wrapping_neg() as u64
    } else {
        val as u64
    };
    let mut pos = buf.len();
    while mag > 0 {
        pos -= 1;
        buf[pos] = b'0' + (mag % 10) as u8;
        mag /= 10;
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    &buf[pos..]
}

#[inline]
fn format_u32_ascii(mut val: u32, buf: &mut [u8; 40]) -> &[u8] {
    if val == 0 {
        buf[0] = b'0';
        return &buf[..1];
    }
    let mut pos = buf.len();
    while val > 0 {
        pos -= 1;
        buf[pos] = b'0' + (val % 10) as u8;
        val /= 10;
    }
    &buf[pos..]
}

#[inline]
fn format_uuid_ascii(raw: &[u8; 16], out: &mut [u8; 36]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut wp = 0_usize;
    for (idx, &b) in raw.iter().enumerate() {
        if idx == 4 || idx == 6 || idx == 8 || idx == 10 {
            out[wp] = b'-';
            wp += 1;
        }
        out[wp] = HEX[(b >> 4) as usize];
        out[wp + 1] = HEX[(b & 0x0F) as usize];
        wp += 2;
    }
}

#[inline]
fn parse_uuid_ascii(s: &str) -> Result<[u8; 16]> {
    let mut out = [0_u8; 16];
    let mut nibbles = [0_u8; 32];
    let mut count = 0_usize;
    for b in s.trim().bytes() {
        if b == b'-' {
            continue;
        }
        let nib = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => {
                return Err(Error::InvalidArgument(format!(
                    "invalid hex digit in UUID '{}'",
                    s
                )));
            }
        };
        if count >= 32 {
            return Err(Error::InvalidArgument(format!(
                "UUID '{}' exceeds 32 hex digits",
                s
            )));
        }
        nibbles[count] = nib;
        count += 1;
    }
    if count != 32 {
        return Err(Error::InvalidArgument(format!(
            "UUID '{}' must contain 32 hex digits",
            s
        )));
    }
    for i in 0..16 {
        out[i] = (nibbles[i * 2] << 4) | nibbles[i * 2 + 1];
    }
    Ok(out)
}

/// Convert IEEE-754 binary16 (`u16`) to `f32` (`pgvector` `halfvec` wire element).
#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal f16 -> normalized f32
            let mut m = frac;
            let mut e = 127_u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            f32::from_bits(sign | (e << 23) | (m << 13))
        }
    } else if exp == 0x1F {
        f32::from_bits(sign | 0x7F80_0000 | (frac << 13))
    } else {
        let e = exp + (127 - 15);
        f32::from_bits(sign | (e << 23) | (frac << 13))
    }
}

/// Decode PostgreSQL binary `NUMERIC` (OID 1700, base-10000 big-endian digits) into `f32`.
fn decode_pg_numeric_f32(bytes: &[u8]) -> Result<f32> {
    if bytes.len() < 8 {
        return Err(Error::InvalidArgument(
            "truncated PostgreSQL binary NUMERIC field".into(),
        ));
    }
    let ndigits = u16::from_be_bytes([bytes[0], bytes[1]]) as usize;
    let weight = i16::from_be_bytes([bytes[2], bytes[3]]) as i32;
    let sign = u16::from_be_bytes([bytes[4], bytes[5]]);
    let _dscale = u16::from_be_bytes([bytes[6], bytes[7]]);
    if bytes.len() != 8 + ndigits * 2 {
        return Err(Error::InvalidArgument(
            "corrupted PostgreSQL binary NUMERIC digit length".into(),
        ));
    }
    match sign {
        0xC000 => return Ok(f32::NAN),
        0xD000 => return Ok(f32::INFINITY),
        0xF000 => return Ok(f32::NEG_INFINITY),
        0x0000 | 0x4000 => {}
        other => {
            return Err(Error::InvalidArgument(format!(
                "unknown PostgreSQL binary NUMERIC sign 0x{:04x}",
                other
            )));
        }
    }
    if ndigits == 0 {
        return Ok(0.0);
    }
    let mut acc = 0.0_f64;
    for i in 0..ndigits {
        let d = u16::from_be_bytes([bytes[8 + i * 2], bytes[9 + i * 2]]) as f64;
        let exp = weight - (i as i32);
        acc += d * 10_000_f64.powi(exp);
    }
    if sign == 0x4000 {
        acc = -acc;
    }
    Ok(acc as f32)
}

#[inline]
fn decode_direct_u32(kind: PgColKind, bytes: &[u8], row_no: usize) -> Result<u32> {
    let val_i64 = match kind {
        PgColKind::Int2 => {
            if bytes.len() != 2 {
                return Err(Error::InvalidArgument(format!(
                    "expected 2-byte INT2 vertex ID at row {}",
                    row_no
                )));
            }
            i16::from_be_bytes([bytes[0], bytes[1]]) as i64
        }
        PgColKind::Int4 => {
            if bytes.len() != 4 {
                return Err(Error::InvalidArgument(format!(
                    "expected 4-byte INT4 vertex ID at row {}",
                    row_no
                )));
            }
            i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as i64
        }
        PgColKind::Oid => {
            if bytes.len() != 4 {
                return Err(Error::InvalidArgument(format!(
                    "expected 4-byte OID vertex ID at row {}",
                    row_no
                )));
            }
            return Ok(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        }
        PgColKind::Int8 => {
            if bytes.len() != 8 {
                return Err(Error::InvalidArgument(format!(
                    "expected 8-byte INT8 vertex ID at row {}",
                    row_no
                )));
            }
            i64::from_be_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ])
        }
        other => {
            return Err(Error::InvalidArgument(format!(
                "direct_node_ids requires integer vertex columns, got {:?} at row {}",
                other, row_no
            )));
        }
    };
    if val_i64 < 0 || val_i64 > (u32::MAX as i64) {
        return Err(Error::InvalidArgument(format!(
            "direct vertex ID {} out of u32 range [0, {}] at row {}",
            val_i64,
            u32::MAX,
            row_no
        )));
    }
    Ok(val_i64 as u32)
}

#[inline]
fn decode_node_key_bytes<'a>(
    kind: PgColKind,
    raw: &'a [u8],
    num_scratch: &'a mut [u8; 40],
    uuid_scratch: &'a mut [u8; 36],
    row_no: usize,
) -> Result<&'a [u8]> {
    match kind {
        PgColKind::Int2 => {
            if raw.len() != 2 {
                return Err(Error::InvalidArgument(format!(
                    "expected 2-byte INT2 at row {}",
                    row_no
                )));
            }
            let v = i16::from_be_bytes([raw[0], raw[1]]) as i64;
            Ok(format_i64_ascii(v, num_scratch))
        }
        PgColKind::Int4 => {
            if raw.len() != 4 {
                return Err(Error::InvalidArgument(format!(
                    "expected 4-byte INT4 at row {}",
                    row_no
                )));
            }
            let v = i32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]) as i64;
            Ok(format_i64_ascii(v, num_scratch))
        }
        PgColKind::Oid => {
            if raw.len() != 4 {
                return Err(Error::InvalidArgument(format!(
                    "expected 4-byte OID at row {}",
                    row_no
                )));
            }
            let v = u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
            Ok(format_u32_ascii(v, num_scratch))
        }
        PgColKind::Int8 => {
            if raw.len() != 8 {
                return Err(Error::InvalidArgument(format!(
                    "expected 8-byte INT8 at row {}",
                    row_no
                )));
            }
            let v = i64::from_be_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]);
            Ok(format_i64_ascii(v, num_scratch))
        }
        PgColKind::Uuid => {
            let arr: &[u8; 16] = raw.try_into().map_err(|_| {
                Error::InvalidArgument(format!("expected 16-byte UUID at row {}", row_no))
            })?;
            format_uuid_ascii(arr, uuid_scratch);
            Ok(&uuid_scratch[..])
        }
        PgColKind::Text => Ok(raw),
        other => Err(Error::InvalidArgument(format!(
            "unsupported vertex identifier column type {:?} at row {}",
            other, row_no
        ))),
    }
}

#[inline]
fn intern_mem_key(
    key: &[u8],
    map: &mut AHashMap<Vec<u8>, u32>,
    names: &mut Vec<String>,
) -> Result<u32> {
    if let Some(&id) = map.get(key) {
        return Ok(id);
    }
    let s = std::str::from_utf8(key)
        .map_err(|e| Error::InvalidArgument(format!("invalid UTF-8 vertex identifier: {}", e)))?;
    let id = u32::try_from(names.len())
        .map_err(|_| Error::InvalidArgument("vertex count exceeds u32::MAX".into()))?;
    names.push(s.to_owned());
    map.insert(key.to_vec(), id);
    Ok(id)
}

#[inline]
fn decode_weight_f32(kind: PgColKind, raw: &[u8], row_no: usize) -> Result<f32> {
    let w = match kind {
        PgColKind::Float4 => {
            if raw.len() != 4 {
                return Err(Error::InvalidArgument(format!(
                    "expected 4-byte FLOAT4 weight at row {}",
                    row_no
                )));
            }
            f32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]])
        }
        PgColKind::Float8 => {
            if raw.len() != 8 {
                return Err(Error::InvalidArgument(format!(
                    "expected 8-byte FLOAT8 weight at row {}",
                    row_no
                )));
            }
            f64::from_be_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]) as f32
        }
        PgColKind::Int2 => {
            if raw.len() != 2 {
                return Err(Error::InvalidArgument(format!(
                    "expected 2-byte INT2 weight at row {}",
                    row_no
                )));
            }
            i16::from_be_bytes([raw[0], raw[1]]) as f32
        }
        PgColKind::Int4 => {
            if raw.len() != 4 {
                return Err(Error::InvalidArgument(format!(
                    "expected 4-byte INT4 weight at row {}",
                    row_no
                )));
            }
            i32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]) as f32
        }
        PgColKind::Int8 => {
            if raw.len() != 8 {
                return Err(Error::InvalidArgument(format!(
                    "expected 8-byte INT8 weight at row {}",
                    row_no
                )));
            }
            i64::from_be_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]) as f32
        }
        PgColKind::Numeric => decode_pg_numeric_f32(raw)?,
        other => {
            return Err(Error::InvalidArgument(format!(
                "unsupported edge weight column type {:?} at row {}",
                other, row_no
            )));
        }
    };
    if !w.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "non-finite edge weight {} at PostgreSQL COPY row {}",
            w, row_no
        )));
    }
    Ok(w)
}

#[inline]
fn decode_timestamp_ms(kind: PgColKind, raw: &[u8], row_no: usize) -> Result<i64> {
    match kind {
        PgColKind::Int8 => {
            if raw.len() != 8 {
                return Err(Error::InvalidArgument(format!(
                    "expected 8-byte INT8 timestamp_ms at row {}",
                    row_no
                )));
            }
            Ok(i64::from_be_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]))
        }
        PgColKind::Int4 => {
            if raw.len() != 4 {
                return Err(Error::InvalidArgument(format!(
                    "expected 4-byte INT4 timestamp at row {}",
                    row_no
                )));
            }
            Ok(i32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]) as i64)
        }
        PgColKind::Timestamp => {
            if raw.len() != 8 {
                return Err(Error::InvalidArgument(format!(
                    "expected 8-byte TIMESTAMP at row {}",
                    row_no
                )));
            }
            let pg_us = i64::from_be_bytes([
                raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
            ]);
            Ok(PG_EPOCH_UNIX_OFFSET_MS.saturating_add(pg_us / 1_000))
        }
        other => Err(Error::InvalidArgument(format!(
            "unsupported timestamp column type {:?} at row {}",
            other, row_no
        ))),
    }
}

fn decode_vector_into_flat(
    kind: PgColKind,
    raw: &[u8],
    flat_out: &mut Vec<f32>,
    row_no: usize,
) -> Result<usize> {
    match kind {
        PgColKind::PgVector => {
            if raw.len() < 4 {
                return Err(Error::InvalidArgument(format!(
                    "truncated pgvector field ({} bytes) at row {}",
                    raw.len(),
                    row_no
                )));
            }
            let dim = u16::from_be_bytes([raw[0], raw[1]]) as usize;
            let unused = u16::from_be_bytes([raw[2], raw[3]]);
            if unused != 0 || dim == 0 || raw.len() != 4 + dim * 4 {
                return Err(Error::InvalidArgument(format!(
                    "invalid pgvector header (dim={}, unused={}, len={}) at row {}",
                    dim,
                    unused,
                    raw.len(),
                    row_no
                )));
            }
            flat_out.reserve(dim);
            for i in 0..dim {
                let off = 4 + i * 4;
                let v = f32::from_be_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                flat_out.push(v);
            }
            Ok(dim)
        }
        PgColKind::PgHalfVec => {
            if raw.len() < 4 {
                return Err(Error::InvalidArgument(format!(
                    "truncated halfvec field ({} bytes) at row {}",
                    raw.len(),
                    row_no
                )));
            }
            let dim = u16::from_be_bytes([raw[0], raw[1]]) as usize;
            let unused = u16::from_be_bytes([raw[2], raw[3]]);
            if unused != 0 || dim == 0 || raw.len() != 4 + dim * 2 {
                return Err(Error::InvalidArgument(format!(
                    "invalid halfvec header (dim={}, unused={}, len={}) at row {}",
                    dim,
                    unused,
                    raw.len(),
                    row_no
                )));
            }
            flat_out.reserve(dim);
            for i in 0..dim {
                let off = 4 + i * 2;
                let bits = u16::from_be_bytes([raw[off], raw[off + 1]]);
                flat_out.push(f16_bits_to_f32(bits));
            }
            Ok(dim)
        }
        PgColKind::Float4Array => {
            if raw.len() < 20 {
                return Err(Error::InvalidArgument(format!(
                    "truncated PostgreSQL float4[] header ({} bytes) at row {}",
                    raw.len(),
                    row_no
                )));
            }
            let ndim = i32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
            let dim_i32 = i32::from_be_bytes([raw[12], raw[13], raw[14], raw[15]]);
            if ndim != 1 || dim_i32 <= 0 {
                return Err(Error::InvalidArgument(format!(
                    "expected non-empty 1D float4[] array (ndim={}, dim={}) at row {}",
                    ndim, dim_i32, row_no
                )));
            }
            let dim = dim_i32 as usize;
            if raw.len() != 20 + dim * 8 {
                return Err(Error::InvalidArgument(format!(
                    "float4[] array contains NULL or mismatched byte length ({}) at row {}",
                    raw.len(),
                    row_no
                )));
            }
            flat_out.reserve(dim);
            for i in 0..dim {
                let off = 20 + i * 8;
                let elem_len =
                    i32::from_be_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                if elem_len != 4 {
                    return Err(Error::InvalidArgument(format!(
                        "NULL or non-4-byte float4[] element at row {}",
                        row_no
                    )));
                }
                let v =
                    f32::from_be_bytes([raw[off + 4], raw[off + 5], raw[off + 6], raw[off + 7]]);
                flat_out.push(v);
            }
            Ok(dim)
        }
        PgColKind::Float8Array => {
            if raw.len() < 20 {
                return Err(Error::InvalidArgument(format!(
                    "truncated PostgreSQL float8[] header ({} bytes) at row {}",
                    raw.len(),
                    row_no
                )));
            }
            let ndim = i32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]);
            let dim_i32 = i32::from_be_bytes([raw[12], raw[13], raw[14], raw[15]]);
            if ndim != 1 || dim_i32 <= 0 {
                return Err(Error::InvalidArgument(format!(
                    "expected non-empty 1D float8[] array (ndim={}, dim={}) at row {}",
                    ndim, dim_i32, row_no
                )));
            }
            let dim = dim_i32 as usize;
            if raw.len() != 20 + dim * 12 {
                return Err(Error::InvalidArgument(format!(
                    "float8[] array contains NULL or mismatched byte length ({}) at row {}",
                    raw.len(),
                    row_no
                )));
            }
            flat_out.reserve(dim);
            for i in 0..dim {
                let off = 20 + i * 12;
                let elem_len =
                    i32::from_be_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                if elem_len != 8 {
                    return Err(Error::InvalidArgument(format!(
                        "NULL or non-8-byte float8[] element at row {}",
                        row_no
                    )));
                }
                let v = f64::from_be_bytes([
                    raw[off + 4],
                    raw[off + 5],
                    raw[off + 6],
                    raw[off + 7],
                    raw[off + 8],
                    raw[off + 9],
                    raw[off + 10],
                    raw[off + 11],
                ]) as f32;
                flat_out.push(v);
            }
            Ok(dim)
        }
        other => Err(Error::InvalidArgument(format!(
            "unsupported vector column type {:?} (expected pgvector, halfvec, real[], or float8[])",
            other
        ))),
    }
}

/// Zero-allocation streaming cursor over a PostgreSQL `COPY TO STDOUT (FORMAT BINARY)` byte stream.
struct PgBinaryCopyCursor<R: Read> {
    rdr: BufReader<R>,
    has_oids: bool,
    eof: bool,
}

impl<R: Read> PgBinaryCopyCursor<R> {
    fn new(reader: R) -> Result<Self> {
        let mut rdr = BufReader::with_capacity(256 * 1024, reader);
        let mut sig = [0_u8; 11];
        rdr.read_exact(&mut sig).map_err(|e| {
            Error::InvalidArgument(format!(
                "failed to read PostgreSQL binary COPY signature: {}",
                e
            ))
        })?;
        if &sig != PG_COPY_BINARY_SIGNATURE {
            return Err(Error::InvalidArgument(
                "stream does not start with PostgreSQL PGCOPY binary header".into(),
            ));
        }
        let mut hdr = [0_u8; 8];
        rdr.read_exact(&mut hdr)?;
        let flags = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]);
        let ext_len = i32::from_be_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        if ext_len < 0 {
            return Err(Error::InvalidArgument(
                "negative header extension length in PostgreSQL binary COPY stream".into(),
            ));
        }
        if ext_len > 0 {
            std::io::copy(&mut (&mut rdr).take(ext_len as u64), &mut std::io::sink())?;
        }
        // Bit 16 indicates legacy per-tuple OID presence; bits 17..31 are critical unknown flags.
        if (flags & 0xFFFE_0000) != 0 {
            return Err(Error::InvalidArgument(format!(
                "unsupported critical flags 0x{:08x} in PostgreSQL binary COPY header",
                flags
            )));
        }
        Ok(Self {
            rdr,
            has_oids: (flags & (1 << 16)) != 0,
            eof: false,
        })
    }

    /// Read the field count of the next row (`None` at trailer `-1`).
    #[inline]
    fn next_row_fields(&mut self) -> Result<Option<usize>> {
        if self.eof {
            return Ok(None);
        }
        let mut fc_buf = [0_u8; 2];
        self.rdr.read_exact(&mut fc_buf)?;
        let fc = i16::from_be_bytes(fc_buf);
        if fc == -1 {
            self.eof = true;
            return Ok(None);
        }
        if fc < 0 {
            return Err(Error::InvalidArgument(format!(
                "invalid negative field count {} in PostgreSQL binary COPY row",
                fc
            )));
        }
        if self.has_oids {
            let mut oid_skip = [0_u8; 4];
            self.rdr.read_exact(&mut oid_skip)?;
        }
        Ok(Some(fc as usize))
    }

    /// Read the next field payload into `scratch`, returning `Ok(false)` when SQL `NULL` (`len == -1`).
    #[inline]
    fn read_field_into(&mut self, scratch: &mut Vec<u8>) -> Result<bool> {
        let mut len_buf = [0_u8; 4];
        self.rdr.read_exact(&mut len_buf)?;
        let len = i32::from_be_bytes(len_buf);
        if len == -1 {
            scratch.clear();
            return Ok(false);
        }
        if len < -1 {
            return Err(Error::InvalidArgument(format!(
                "invalid negative field byte length {} in PostgreSQL binary COPY stream",
                len
            )));
        }
        let n = len as usize;
        scratch.resize(n, 0);
        self.rdr.read_exact(&mut scratch[..n])?;
        Ok(true)
    }
}

/// Parse a single-column `COPY (SELECT node_id ...) TO STDOUT (FORMAT BINARY)` stream into distinct node names.
pub fn parse_pg_copy_nodes_binary<R: Read>(reader: R, col_kind: PgColKind) -> Result<Vec<String>> {
    let mut cur = PgBinaryCopyCursor::new(reader)?;
    let mut field_buf = Vec::with_capacity(64);
    let mut num_scratch = [0_u8; 40];
    let mut uuid_scratch = [0_u8; 36];
    let mut map: AHashMap<Vec<u8>, u32> = AHashMap::new();
    let mut names: Vec<String> = Vec::new();
    let mut row_no = 0_usize;

    while let Some(ncols) = cur.next_row_fields()? {
        row_no += 1;
        if ncols != 1 {
            return Err(Error::InvalidArgument(format!(
                "nodes_query must return exactly 1 column, got {} at row {}",
                ncols, row_no
            )));
        }
        if !cur.read_field_into(&mut field_buf)? {
            continue;
        }
        let key = decode_node_key_bytes(
            col_kind,
            &field_buf,
            &mut num_scratch,
            &mut uuid_scratch,
            row_no,
        )?;
        intern_mem_key(key, &mut map, &mut names)?;
    }
    Ok(names)
}

/// Parse a PostgreSQL `COPY (<edge_select>) TO STDOUT (FORMAT BINARY)` stream into an in-memory [`CsrGraph`].
///
/// Accepts 2 columns `(src, dst)`, 3 columns `(src, dst, weight)`, or 4 columns `(src, dst, weight, timestamp)`.
pub fn parse_pg_copy_edges_binary<R: Read>(
    reader: R,
    col_kinds: &[PgColKind],
    opts: &PgEdgeOpts,
    pre_interned_nodes: Option<Vec<String>>,
) -> Result<CsrGraph> {
    if !(2..=4).contains(&col_kinds.len()) {
        return Err(Error::InvalidArgument(format!(
            "PostgreSQL edge query must return 2, 3, or 4 columns (src, dst[, weight[, timestamp]]), got {}",
            col_kinds.len()
        )));
    }
    let expected_cols = col_kinds.len();
    let has_ts = expected_cols == 4;

    let mut cur = PgBinaryCopyCursor::new(reader)?;
    let mut f_src = Vec::with_capacity(64);
    let mut f_dst = Vec::with_capacity(64);
    let mut f_wt = Vec::with_capacity(16);
    let mut f_ts = Vec::with_capacity(16);
    let mut num_scratch = [0_u8; 40];
    let mut uuid_scratch = [0_u8; 36];

    let mut label_to_id: AHashMap<Vec<u8>, u32> = AHashMap::new();
    let mut node_names: Vec<String> = Vec::new();
    if !opts.direct_node_ids
        && let Some(seed_names) = pre_interned_nodes
    {
        for name in seed_names {
            intern_mem_key(name.as_bytes(), &mut label_to_id, &mut node_names)?;
        }
    }

    let mut edges: Vec<(u32, u32, f32)> = Vec::new();
    let mut temporal_edges: Vec<(u32, u32, f32, i64)> = Vec::new();
    let mut row_no = 0_usize;

    while let Some(ncols) = cur.next_row_fields()? {
        row_no += 1;
        if ncols != expected_cols {
            return Err(Error::InvalidArgument(format!(
                "expected {} columns in PostgreSQL binary COPY row {}, got {}",
                expected_cols, row_no, ncols
            )));
        }
        if !cur.read_field_into(&mut f_src)? {
            return Err(Error::InvalidArgument(format!(
                "NULL source vertex at PostgreSQL COPY row {}",
                row_no
            )));
        }
        if !cur.read_field_into(&mut f_dst)? {
            return Err(Error::InvalidArgument(format!(
                "NULL destination vertex at PostgreSQL COPY row {}",
                row_no
            )));
        }
        let weight = if expected_cols >= 3 {
            if cur.read_field_into(&mut f_wt)? {
                decode_weight_f32(col_kinds[2], &f_wt, row_no)?
            } else {
                1.0_f32
            }
        } else {
            1.0_f32
        };
        let ts_ms = if has_ts {
            if cur.read_field_into(&mut f_ts)? {
                decode_timestamp_ms(col_kinds[3], &f_ts, row_no)?
            } else {
                0_i64
            }
        } else {
            0_i64
        };

        let (u, v) = if opts.direct_node_ids {
            (
                decode_direct_u32(col_kinds[0], &f_src, row_no)?,
                decode_direct_u32(col_kinds[1], &f_dst, row_no)?,
            )
        } else {
            let u_id = {
                let uk = decode_node_key_bytes(
                    col_kinds[0],
                    &f_src,
                    &mut num_scratch,
                    &mut uuid_scratch,
                    row_no,
                )?;
                intern_mem_key(uk, &mut label_to_id, &mut node_names)?
            };
            let v_id = {
                let vk = decode_node_key_bytes(
                    col_kinds[1],
                    &f_dst,
                    &mut num_scratch,
                    &mut uuid_scratch,
                    row_no,
                )?;
                intern_mem_key(vk, &mut label_to_id, &mut node_names)?
            };
            (u_id, v_id)
        };

        if has_ts {
            temporal_edges.push((u, v, weight, ts_ms));
        } else {
            edges.push((u, v, weight));
        }
    }

    let hint = if opts.direct_node_ids {
        opts.num_nodes_hint
    } else {
        Some(node_names.len())
    };
    let csr = if has_ts {
        CsrGraph::from_temporal_edges(hint, &temporal_edges, opts.directed)?
    } else {
        CsrGraph::from_edges(hint, &edges, opts.directed)?
    };
    if opts.direct_node_ids {
        Ok(csr)
    } else {
        csr.with_node_names(Some(node_names))
    }
}

/// Stream a PostgreSQL `COPY (<edge_select>) TO STDOUT (FORMAT BINARY)` stream through `< 16 MiB`
/// bounded disk buckets into a `< 1 MB` [`DiskGraphCatalog`].
pub fn scan_pg_copy_edges_binary<R: Read>(
    reader: R,
    col_kinds: &[PgColKind],
    opts: &PgEdgeOpts,
    pre_interned_nodes: Option<Vec<String>>,
    cache_dir: &Path,
) -> Result<DiskGraphCatalog> {
    if !(2..=4).contains(&col_kinds.len()) {
        return Err(Error::InvalidArgument(format!(
            "PostgreSQL edge query must return 2, 3, or 4 columns, got {}",
            col_kinds.len()
        )));
    }
    let expected_cols = col_kinds.len();
    let chunk_nodes = opts.chunk_nodes.max(1);

    if cache_dir.exists() {
        let _ = fs::remove_dir_all(cache_dir);
    }
    let vertex_dir = cache_dir.join("vertex").join("node");
    let tmp_bucket_dir = cache_dir.join("_tmp_buckets");
    fs::create_dir_all(&vertex_dir)?;

    let mut cur = PgBinaryCopyCursor::new(reader)?;
    let mut f_src = Vec::with_capacity(64);
    let mut f_dst = Vec::with_capacity(64);
    let mut f_wt = Vec::with_capacity(16);
    let mut f_ts_skip = Vec::new();
    let mut num_scratch = [0_u8; 40];
    let mut uuid_scratch = [0_u8; 36];

    let total_nodes: usize;
    {
        let mut buckets = BoundedBucketWriter::new(tmp_bucket_dir.clone())?;
        let mut label_to_id: AHashMap<Vec<u8>, u32> = AHashMap::new();
        let mut names_writer = if opts.direct_node_ids {
            None
        } else {
            Some(BufWriter::with_capacity(
                64 * 1024,
                File::create(vertex_dir.join("names.txt"))?,
            ))
        };
        let mut next_id = 0_u32;
        let mut max_direct_node: Option<u32> = None;

        if let (Some(seed_names), Some(nw)) = (pre_interned_nodes, names_writer.as_mut()) {
            for name in seed_names {
                intern_stream_node(name.as_bytes(), &mut label_to_id, nw, &mut next_id)?;
            }
        }

        let mut row_no = 0_usize;
        while let Some(ncols) = cur.next_row_fields()? {
            row_no += 1;
            if ncols != expected_cols {
                return Err(Error::InvalidArgument(format!(
                    "expected {} columns in PostgreSQL binary COPY row {}, got {}",
                    expected_cols, row_no, ncols
                )));
            }
            if !cur.read_field_into(&mut f_src)? {
                return Err(Error::InvalidArgument(format!(
                    "NULL source vertex at PostgreSQL COPY row {}",
                    row_no
                )));
            }
            if !cur.read_field_into(&mut f_dst)? {
                return Err(Error::InvalidArgument(format!(
                    "NULL destination vertex at PostgreSQL COPY row {}",
                    row_no
                )));
            }
            let weight = if expected_cols >= 3 {
                if cur.read_field_into(&mut f_wt)? {
                    decode_weight_f32(col_kinds[2], &f_wt, row_no)?
                } else {
                    1.0_f32
                }
            } else {
                1.0_f32
            };
            if expected_cols == 4 {
                let _ = cur.read_field_into(&mut f_ts_skip)?;
            }

            let (u, v) = if opts.direct_node_ids {
                let u_id = decode_direct_u32(col_kinds[0], &f_src, row_no)?;
                let v_id = decode_direct_u32(col_kinds[1], &f_dst, row_no)?;
                let hi = u_id.max(v_id);
                max_direct_node = Some(max_direct_node.map_or(hi, |m| m.max(hi)));
                (u_id, v_id)
            } else {
                let nw = names_writer
                    .as_mut()
                    .ok_or_else(|| Error::Internal("missing names_writer".into()))?;
                let u_id = {
                    let uk = decode_node_key_bytes(
                        col_kinds[0],
                        &f_src,
                        &mut num_scratch,
                        &mut uuid_scratch,
                        row_no,
                    )?;
                    intern_stream_node(uk, &mut label_to_id, nw, &mut next_id)?
                };
                let v_id = {
                    let vk = decode_node_key_bytes(
                        col_kinds[1],
                        &f_dst,
                        &mut num_scratch,
                        &mut uuid_scratch,
                        row_no,
                    )?;
                    intern_stream_node(vk, &mut label_to_id, nw, &mut next_id)?
                };
                (u_id, v_id)
            };

            buckets.push((u as usize) / chunk_nodes, u, v, weight)?;
            if !opts.directed && u != v {
                buckets.push((v as usize) / chunk_nodes, v, u, weight)?;
            }
        }

        buckets.flush_all()?;
        if let Some(mut nw) = names_writer {
            nw.flush()?;
        }
        total_nodes = if opts.direct_node_ids {
            let inferred = max_direct_node.map_or(0_usize, |m| (m as usize) + 1);
            opts.num_nodes_hint.unwrap_or(0).max(inferred)
        } else {
            next_id as usize
        };
    }

    finalize_buckets_to_graphar_catalog(
        cache_dir,
        &tmp_bucket_dir,
        total_nodes,
        chunk_nodes,
        opts.directed,
        None,
    )
}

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

// ============================================================================
// BINARY `COPY ... FROM STDIN (FORMAT BINARY)` STREAM ENCODERS
// ============================================================================

#[inline]
fn write_pg_binary_header<W: Write>(w: &mut W) -> Result<()> {
    w.write_all(PG_COPY_BINARY_SIGNATURE)?;
    w.write_all(&0_i32.to_be_bytes())?; // flags
    w.write_all(&0_i32.to_be_bytes())?; // header extension length
    Ok(())
}

#[inline]
fn write_pg_binary_trailer<W: Write>(w: &mut W) -> Result<()> {
    w.write_all(&(-1_i16).to_be_bytes())?;
    Ok(())
}

#[inline]
fn write_pg_vertex_field<W: Write>(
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
fn write_pg_float_field<W: Write>(w: &mut W, kind: PgColKind, val: f32) -> Result<()> {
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
fn write_pg_label_field<W: Write>(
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

fn load_catalog_node_names(catalog: &DiskGraphCatalog) -> Result<Option<Vec<String>>> {
    if !catalog.is_graphar() {
        return Ok(None);
    }
    let names_txt = catalog
        .backing_path()
        .join("vertex")
        .join("node")
        .join("names.txt");
    if !names_txt.exists() {
        return Ok(None);
    }
    let file = File::open(&names_txt)?;
    let reader = BufReader::new(file);
    let mut names = Vec::with_capacity(catalog.num_nodes);
    for line in reader.lines() {
        names.push(line?);
    }
    if names.len() == catalog.num_nodes {
        Ok(Some(names))
    } else {
        Ok(None)
    }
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
    let catalog_names = load_catalog_node_names(catalog)?;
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

// ============================================================================
// LIVE POSTGRESQL WIRE CONNECTOR (`--features postgres`)
// ============================================================================

#[cfg(not(feature = "postgres"))]
fn pg_feature_unavailable_err() -> Error {
    Error::BackendNotAvailable {
        backend: "postgres".into(),
        reason: "PostgreSQL binary COPY connector requires Cargo feature 'postgres' (--features postgres)".into(),
    }
}

#[cfg(feature = "postgres")]
fn map_pg_err(err: postgres::Error) -> Error {
    Error::Runtime(format!("PostgreSQL connector error: {}", err))
}

#[cfg(feature = "postgres")]
fn connect_pg_client(dsn: &str) -> Result<postgres::Client> {
    if dsn.trim().is_empty() {
        return Err(Error::InvalidArgument(
            "PostgreSQL connection DSN must not be empty".into(),
        ));
    }
    postgres::Client::connect(dsn, postgres::NoTls).map_err(map_pg_err)
}

#[cfg(feature = "postgres")]
fn describe_query_columns(
    tx: &mut postgres::Transaction<'_>,
    select_sql: &str,
) -> Result<Vec<PgColKind>> {
    let stmt = tx.prepare(select_sql).map_err(map_pg_err)?;
    stmt.columns()
        .iter()
        .map(|col| PgColKind::from_oid_and_name(col.type_().oid(), col.type_().name()))
        .collect()
}

/// Import a graph into memory from PostgreSQL via `COPY (<query>) TO STDOUT (FORMAT BINARY)`.
pub fn import_graph_pg(dsn: &str, query: &str, directed: bool) -> Result<CsrGraph> {
    let opts = PgEdgeOpts::new().with_directed(directed);
    import_graph_pg_with(dsn, query, &opts)
}

/// Import a graph into memory from PostgreSQL with [`PgEdgeOpts`].
#[cfg(feature = "postgres")]
pub fn import_graph_pg_with(dsn: &str, query: &str, opts: &PgEdgeOpts) -> Result<CsrGraph> {
    let edge_sql = sanitize_pg_select_query(query)?;
    let mut client = connect_pg_client(dsn)?;
    let mut tx = client
        .build_transaction()
        .read_only(true)
        .start()
        .map_err(map_pg_err)?;

    let pre_nodes = if let Some(ref nq) = opts.nodes_query {
        let node_sql = sanitize_pg_select_query(nq)?;
        let node_cols = describe_query_columns(&mut tx, node_sql)?;
        if node_cols.len() != 1 {
            return Err(Error::InvalidArgument(format!(
                "nodes_query must select 1 column, got {}",
                node_cols.len()
            )));
        }
        let copy_nodes_sql = format!("COPY ({}) TO STDOUT (FORMAT BINARY)", node_sql);
        let reader = tx.copy_out(&copy_nodes_sql).map_err(map_pg_err)?;
        Some(parse_pg_copy_nodes_binary(reader, node_cols[0])?)
    } else {
        None
    };

    let col_kinds = describe_query_columns(&mut tx, edge_sql)?;
    let copy_sql = format!("COPY ({}) TO STDOUT (FORMAT BINARY)", edge_sql);
    let reader = tx.copy_out(&copy_sql).map_err(map_pg_err)?;
    let graph = parse_pg_copy_edges_binary(reader, &col_kinds, opts, pre_nodes)?;
    tx.commit().map_err(map_pg_err)?;
    Ok(graph)
}

/// Import a graph into memory from PostgreSQL with [`PgEdgeOpts`].
#[cfg(not(feature = "postgres"))]
pub fn import_graph_pg_with(_dsn: &str, query: &str, _opts: &PgEdgeOpts) -> Result<CsrGraph> {
    let _ = sanitize_pg_select_query(query)?;
    Err(pg_feature_unavailable_err())
}

/// Stream a larger-than-RAM PostgreSQL edge query through `< 16 MiB` disk buckets into a `< 1 MB`
/// [`DiskGraphCatalog`].
pub fn scan_graph_pg(
    dsn: &str,
    query: &str,
    cache_dir: Option<&Path>,
    directed: bool,
) -> Result<DiskGraphCatalog> {
    let mut opts = PgEdgeOpts::new().with_directed(directed);
    if let Some(dir) = cache_dir {
        opts.cache_dir = Some(dir.to_path_buf());
    }
    scan_graph_pg_with(dsn, query, &opts)
}

/// Stream a larger-than-RAM PostgreSQL edge query into a `< 1 MB` [`DiskGraphCatalog`] with [`PgEdgeOpts`].
#[cfg(feature = "postgres")]
pub fn scan_graph_pg_with(dsn: &str, query: &str, opts: &PgEdgeOpts) -> Result<DiskGraphCatalog> {
    let edge_sql = sanitize_pg_select_query(query)?;
    let cache_dir = match opts.cache_dir.as_ref() {
        Some(d) => d.clone(),
        None => {
            let mut hasher = DefaultHasher::new();
            edge_sql.hash(&mut hasher);
            opts.directed.hash(&mut hasher);
            opts.direct_node_ids.hash(&mut hasher);
            opts.chunk_nodes.hash(&mut hasher);
            std::env::temp_dir().join(format!(
                "tidegraph_pg_scan_{:016x}.graphar",
                hasher.finish()
            ))
        }
    };

    let mut client = connect_pg_client(dsn)?;
    let mut tx = client
        .build_transaction()
        .read_only(true)
        .start()
        .map_err(map_pg_err)?;

    let pre_nodes = if let Some(ref nq) = opts.nodes_query {
        let node_sql = sanitize_pg_select_query(nq)?;
        let node_cols = describe_query_columns(&mut tx, node_sql)?;
        if node_cols.len() != 1 {
            return Err(Error::InvalidArgument(format!(
                "nodes_query must select 1 column, got {}",
                node_cols.len()
            )));
        }
        let copy_nodes_sql = format!("COPY ({}) TO STDOUT (FORMAT BINARY)", node_sql);
        let reader = tx.copy_out(&copy_nodes_sql).map_err(map_pg_err)?;
        Some(parse_pg_copy_nodes_binary(reader, node_cols[0])?)
    } else {
        None
    };

    let col_kinds = describe_query_columns(&mut tx, edge_sql)?;
    let copy_sql = format!("COPY ({}) TO STDOUT (FORMAT BINARY)", edge_sql);
    let reader = tx.copy_out(&copy_sql).map_err(map_pg_err)?;
    let catalog = scan_pg_copy_edges_binary(reader, &col_kinds, opts, pre_nodes, &cache_dir)?;
    tx.commit().map_err(map_pg_err)?;
    Ok(catalog)
}

/// Stream a larger-than-RAM PostgreSQL edge query into a `< 1 MB` [`DiskGraphCatalog`] with [`PgEdgeOpts`].
#[cfg(not(feature = "postgres"))]
pub fn scan_graph_pg_with(_dsn: &str, query: &str, _opts: &PgEdgeOpts) -> Result<DiskGraphCatalog> {
    let _ = sanitize_pg_select_query(query)?;
    Err(pg_feature_unavailable_err())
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn push_pg_field(buf: &mut Vec<u8>, payload: Option<&[u8]>) {
        match payload {
            Some(bytes) => {
                buf.extend_from_slice(&(bytes.len() as i32).to_be_bytes());
                buf.extend_from_slice(bytes);
            }
            None => {
                buf.extend_from_slice(&(-1_i32).to_be_bytes());
            }
        }
    }

    fn build_pgvector_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(4 + vals.len() * 4);
        out.extend_from_slice(&(vals.len() as u16).to_be_bytes());
        out.extend_from_slice(&0_u16.to_be_bytes());
        for &v in vals {
            out.extend_from_slice(&v.to_be_bytes());
        }
        out
    }

    fn build_float4_array_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(20 + vals.len() * 8);
        out.extend_from_slice(&1_i32.to_be_bytes()); // ndim = 1
        out.extend_from_slice(&0_i32.to_be_bytes()); // flags = 0
        out.extend_from_slice(&700_u32.to_be_bytes()); // elem_oid = FLOAT4
        out.extend_from_slice(&(vals.len() as i32).to_be_bytes()); // dim
        out.extend_from_slice(&1_i32.to_be_bytes()); // lbound = 1
        for &v in vals {
            out.extend_from_slice(&4_i32.to_be_bytes());
            out.extend_from_slice(&v.to_be_bytes());
        }
        out
    }

    #[test]
    fn pg_copy_target_validation_blocks_injection() {
        let (sel, cpy) = parse_pg_copy_target("public.knn_edges (src_id, dst_id, score)").unwrap();
        assert_eq!(
            sel,
            "SELECT src_id, dst_id, score FROM public.knn_edges LIMIT 0"
        );
        assert_eq!(
            cpy,
            "COPY public.knn_edges (src_id, dst_id, score) FROM STDIN (FORMAT BINARY)"
        );

        let (sel2, cpy2) = parse_pg_copy_target("\"MySchema\".\"MyEdges\"").unwrap();
        assert_eq!(sel2, "SELECT * FROM \"MySchema\".\"MyEdges\" LIMIT 0");
        assert_eq!(
            cpy2,
            "COPY \"MySchema\".\"MyEdges\" FROM STDIN (FORMAT BINARY)"
        );

        for bad in [
            "",
            "edges; DROP TABLE users",
            "edges -- comment",
            "123_bad",
            "a.b.c",
            "edges ()",
            "edges (a, b; c)",
        ] {
            assert!(
                parse_pg_copy_target(bad).is_err(),
                "expected '{}' to be rejected",
                bad
            );
        }
    }

    #[test]
    fn pg_binary_copy_edges_vectors_and_out_of_core_catalog_roundtrip() {
        // 1. UUID vertex stream with isolated node + weighted edges:
        let u0: [u8; 16] = [
            0x55, 0x0e, 0x84, 0x00, 0xe2, 0x9b, 0x41, 0xd4, 0xa7, 0x16, 0x44, 0x66, 0x55, 0x44,
            0x00, 0x00,
        ];
        let u1: [u8; 16] = [
            0x55, 0x0e, 0x84, 0x00, 0xe2, 0x9b, 0x41, 0xd4, 0xa7, 0x16, 0x44, 0x66, 0x55, 0x44,
            0x00, 0x01,
        ];
        let u2_isolated: [u8; 16] = [
            0x55, 0x0e, 0x84, 0x00, 0xe2, 0x9b, 0x41, 0xd4, 0xa7, 0x16, 0x44, 0x66, 0x55, 0x44,
            0x00, 0x02,
        ];

        let mut nodes_stream = Vec::new();
        write_pg_binary_header(&mut nodes_stream).unwrap();
        for uuid in [&u0, &u1, &u2_isolated] {
            nodes_stream.extend_from_slice(&1_i16.to_be_bytes());
            push_pg_field(&mut nodes_stream, Some(uuid));
        }
        write_pg_binary_trailer(&mut nodes_stream).unwrap();
        let seed_names =
            parse_pg_copy_nodes_binary(nodes_stream.as_slice(), PgColKind::Uuid).unwrap();
        assert_eq!(seed_names.len(), 3);
        assert_eq!(seed_names[0], "550e8400-e29b-41d4-a716-446655440000");

        let mut edge_stream = Vec::new();
        write_pg_binary_header(&mut edge_stream).unwrap();
        edge_stream.extend_from_slice(&3_i16.to_be_bytes());
        push_pg_field(&mut edge_stream, Some(&u0));
        push_pg_field(&mut edge_stream, Some(&u1));
        push_pg_field(&mut edge_stream, Some(&0.875_f32.to_be_bytes()));
        write_pg_binary_trailer(&mut edge_stream).unwrap();

        let opts = PgEdgeOpts::new().with_directed(false).with_chunk_nodes(2);
        let col_kinds = [PgColKind::Uuid, PgColKind::Uuid, PgColKind::Float4];
        let csr = parse_pg_copy_edges_binary(
            edge_stream.as_slice(),
            &col_kinds,
            &opts,
            Some(seed_names.clone()),
        )
        .unwrap();
        assert_eq!(csr.num_nodes, 3, "isolated UUID vertex must be preserved");
        assert_eq!(csr.num_edges(), 2);
        assert_eq!(csr.edge_weight(0, 1).unwrap(), Some(0.875));

        // Round-trip UUID edge export (undirected emits canonical src <= dst = 1 row):
        let mut exported_bytes = Vec::new();
        let n_rows = encode_pg_copy_edges_binary(&mut exported_bytes, &csr, &col_kinds).unwrap();
        assert_eq!(n_rows, 1);
        let reloaded = parse_pg_copy_edges_binary(
            exported_bytes.as_slice(),
            &col_kinds,
            &opts,
            Some(seed_names.clone()),
        )
        .unwrap();
        assert_eq!(reloaded.indptr, csr.indptr);
        assert_eq!(reloaded.indices, csr.indices);

        // Out-of-core `scan_pg_copy_edges_binary` + Ping-Pong catalog export:
        let tmp_dir = std::env::temp_dir().join(format!(
            "tg_pg_scan_codec_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let catalog = scan_pg_copy_edges_binary(
            edge_stream.as_slice(),
            &col_kinds,
            &opts,
            Some(seed_names),
            &tmp_dir,
        )
        .unwrap();
        assert_eq!(catalog.num_nodes, 3);
        assert_eq!(catalog.num_edges, 2);
        let mut cat_export = Vec::new();
        let cat_rows =
            encode_pg_copy_catalog_edges_binary(&mut cat_export, &catalog, &col_kinds).unwrap();
        assert_eq!(cat_rows, 1);
        assert_eq!(cat_export, exported_bytes);
        let _ = fs::remove_dir_all(&tmp_dir);

        // 2. `pgvector` (`vector`), `halfvec`, and `float4[]` binary vector streams:
        let mut pgvec_stream = Vec::new();
        write_pg_binary_header(&mut pgvec_stream).unwrap();
        for (id, v) in [(1001_i64, [3.0_f32, 4.0]), (1002_i64, [0.0_f32, 5.0])] {
            pgvec_stream.extend_from_slice(&2_i16.to_be_bytes());
            push_pg_field(&mut pgvec_stream, Some(&id.to_be_bytes()));
            let vb = build_pgvector_bytes(&v);
            push_pg_field(&mut pgvec_stream, Some(&vb));
        }
        write_pg_binary_trailer(&mut pgvec_stream).unwrap();

        let vs = parse_pg_copy_vectors_binary(
            pgvec_stream.as_slice(),
            &[PgColKind::Int8, PgColKind::PgVector],
        )
        .unwrap();
        assert_eq!(vs.num_nodes, 2);
        assert_eq!(vs.dim, 2);
        assert_eq!(
            vs.node_names.as_deref(),
            Some(&["1001".to_string(), "1002".to_string()][..])
        );
        assert!((vs.normalized_data[0] - 0.6).abs() < 1e-6);
        assert!((vs.normalized_data[1] - 0.8).abs() < 1e-6);

        // `float4[]` (`real[]`):
        let mut arr_stream = Vec::new();
        write_pg_binary_header(&mut arr_stream).unwrap();
        arr_stream.extend_from_slice(&1_i16.to_be_bytes());
        let ab = build_float4_array_bytes(&[0.6, 0.8]);
        push_pg_field(&mut arr_stream, Some(&ab));
        write_pg_binary_trailer(&mut arr_stream).unwrap();
        let vs_arr =
            parse_pg_copy_vectors_binary(arr_stream.as_slice(), &[PgColKind::Float4Array]).unwrap();
        assert_eq!(vs_arr.num_nodes, 1);
        assert_eq!(vs_arr.dim, 2);

        // `halfvec` (`f16` 1.0 = 0x3C00, 0.0 = 0x0000):
        let mut hv_stream = Vec::new();
        write_pg_binary_header(&mut hv_stream).unwrap();
        hv_stream.extend_from_slice(&1_i16.to_be_bytes());
        let mut hvb = Vec::new();
        hvb.extend_from_slice(&2_u16.to_be_bytes());
        hvb.extend_from_slice(&0_u16.to_be_bytes());
        hvb.extend_from_slice(&0x3C00_u16.to_be_bytes());
        hvb.extend_from_slice(&0x0000_u16.to_be_bytes());
        push_pg_field(&mut hv_stream, Some(&hvb));
        write_pg_binary_trailer(&mut hv_stream).unwrap();
        let vs_hv =
            parse_pg_copy_vectors_binary(hv_stream.as_slice(), &[PgColKind::PgHalfVec]).unwrap();
        assert!((vs_hv.normalized_data[0] - 1.0).abs() < 1e-6);

        // 3. Score and label binary writeback encoders:
        let mut score_buf = Vec::new();
        let s_rows = encode_pg_copy_node_scores_binary(
            &mut score_buf,
            2,
            vs.node_names.as_deref(),
            &[0.42, 0.58],
            &[PgColKind::Int8, PgColKind::Float4],
        )
        .unwrap();
        assert_eq!(s_rows, 2);

        let mut label_buf = Vec::new();
        let l_rows = encode_pg_copy_node_labels_binary(
            &mut label_buf,
            2,
            vs.node_names.as_deref(),
            &[0, 1],
            &[PgColKind::Int8, PgColKind::Int4],
        )
        .unwrap();
        assert_eq!(l_rows, 2);
    }

    #[cfg(feature = "postgres")]
    mod mock_pg_wire {
        use super::*;
        use std::net::{TcpListener, TcpStream};
        use std::sync::{Arc, Mutex};
        use std::thread;

        fn write_msg(stream: &mut TcpStream, tag: u8, body: &[u8]) {
            let mut frame = Vec::with_capacity(5 + body.len());
            frame.push(tag);
            frame.extend_from_slice(&((body.len() + 4) as i32).to_be_bytes());
            frame.extend_from_slice(body);
            stream.write_all(&frame).unwrap();
        }

        fn send_row_description(stream: &mut TcpStream, cols: &[(&str, u32, i16)]) {
            let mut body = Vec::new();
            body.extend_from_slice(&(cols.len() as i16).to_be_bytes());
            for &(name, oid, typlen) in cols {
                body.extend_from_slice(name.as_bytes());
                body.push(0);
                body.extend_from_slice(&0_i32.to_be_bytes()); // table oid
                body.extend_from_slice(&0_i16.to_be_bytes()); // col attr
                body.extend_from_slice(&oid.to_be_bytes()); // type oid
                body.extend_from_slice(&typlen.to_be_bytes()); // type size
                body.extend_from_slice(&(-1_i32).to_be_bytes()); // type modifier
                body.extend_from_slice(&0_i16.to_be_bytes()); // format = text in metadata
            }
            write_msg(stream, b'T', &body);
        }

        fn handle_mock_pg_session(
            mut stream: TcpStream,
            edge_copy_data: Vec<u8>,
            vec_copy_data: Vec<u8>,
            received_copy_in: Arc<Mutex<Vec<Vec<u8>>>>,
        ) {
            // Read initial StartupMessage (4-byte len + protocol 3.0 payload):
            let mut len_buf = [0_u8; 4];
            if stream.read_exact(&mut len_buf).is_err() {
                return;
            }
            let startup_len = i32::from_be_bytes(len_buf) as usize;
            let mut startup_body = vec![0_u8; startup_len - 4];
            stream.read_exact(&mut startup_body).unwrap();
            // If SSLRequest (80877103), decline with 'N' and read real StartupMessage:
            if startup_len == 8 && startup_body == [0x04, 0xd2, 0x16, 0x2f] {
                stream.write_all(b"N").unwrap();
                stream.read_exact(&mut len_buf).unwrap();
                let real_len = i32::from_be_bytes(len_buf) as usize;
                startup_body.resize(real_len - 4, 0);
                stream.read_exact(&mut startup_body).unwrap();
            }

            // AuthenticationOk ('R', 0), ParameterStatus ('S'), ReadyForQuery ('Z', 'I'):
            write_msg(&mut stream, b'R', &0_i32.to_be_bytes());
            let mut param = Vec::new();
            param.extend_from_slice(b"client_encoding\0UTF8\0");
            write_msg(&mut stream, b'S', &param);
            write_msg(&mut stream, b'Z', b"I");
            stream.flush().unwrap();

            let mut last_parsed_sql = String::new();
            let mut tx_state = b'I';

            loop {
                let mut tag = [0_u8; 1];
                if stream.read_exact(&mut tag).is_err() {
                    break;
                }
                stream.read_exact(&mut len_buf).unwrap();
                let mlen = (i32::from_be_bytes(len_buf) as usize).saturating_sub(4);
                let mut payload = vec![0_u8; mlen];
                if mlen > 0 {
                    stream.read_exact(&mut payload).unwrap();
                }

                match tag[0] {
                    b'X' => break,
                    b'Q' => {
                        let sql = String::from_utf8_lossy(&payload)
                            .trim_end_matches('\0')
                            .to_string();
                        let upper = sql.to_ascii_uppercase();
                        if upper.starts_with("BEGIN") || upper.starts_with("START TRANSACTION") {
                            tx_state = b'T';
                            write_msg(&mut stream, b'C', b"BEGIN\0");
                            write_msg(&mut stream, b'Z', &[tx_state]);
                        } else if upper.starts_with("COMMIT") {
                            tx_state = b'I';
                            write_msg(&mut stream, b'C', b"COMMIT\0");
                            write_msg(&mut stream, b'Z', &[tx_state]);
                        } else if upper.starts_with("ROLLBACK") {
                            tx_state = b'I';
                            write_msg(&mut stream, b'C', b"ROLLBACK\0");
                            write_msg(&mut stream, b'Z', &[tx_state]);
                        } else if upper.starts_with("COPY ") && upper.contains("TO STDOUT") {
                            let data = if sql.contains("pg_embeddings") {
                                &vec_copy_data
                            } else {
                                &edge_copy_data
                            };
                            let ncols: i16 = if sql.contains("pg_embeddings") { 2 } else { 3 };
                            let mut hdr = vec![1_u8]; // overall binary
                            hdr.extend_from_slice(&ncols.to_be_bytes());
                            for _ in 0..ncols {
                                hdr.extend_from_slice(&1_i16.to_be_bytes());
                            }
                            write_msg(&mut stream, b'H', &hdr); // CopyOutResponse
                            write_msg(&mut stream, b'd', data); // CopyData
                            write_msg(&mut stream, b'c', &[]); // CopyDone
                            write_msg(&mut stream, b'C', b"COPY 2\0");
                            write_msg(&mut stream, b'Z', &[tx_state]);
                        } else if upper.starts_with("COPY ") && upper.contains("FROM STDIN") {
                            let ncols: i16 = if sql.contains("out_edges") { 3 } else { 2 };
                            let mut hdr = vec![1_u8];
                            hdr.extend_from_slice(&ncols.to_be_bytes());
                            for _ in 0..ncols {
                                hdr.extend_from_slice(&1_i16.to_be_bytes());
                            }
                            write_msg(&mut stream, b'G', &hdr); // CopyInResponse
                            stream.flush().unwrap();

                            let mut copy_in_buf = Vec::new();
                            loop {
                                let mut ctag = [0_u8; 1];
                                stream.read_exact(&mut ctag).unwrap();
                                stream.read_exact(&mut len_buf).unwrap();
                                let clen = (i32::from_be_bytes(len_buf) as usize).saturating_sub(4);
                                let mut cbody = vec![0_u8; clen];
                                if clen > 0 {
                                    stream.read_exact(&mut cbody).unwrap();
                                }
                                if ctag[0] == b'd' {
                                    copy_in_buf.extend_from_slice(&cbody);
                                } else if ctag[0] == b'c' {
                                    break;
                                }
                            }
                            received_copy_in.lock().unwrap().push(copy_in_buf);
                            write_msg(&mut stream, b'C', b"COPY 2\0");
                            write_msg(&mut stream, b'Z', &[tx_state]);
                        } else {
                            write_msg(&mut stream, b'C', b"OK\0");
                            write_msg(&mut stream, b'Z', &[tx_state]);
                        }
                        stream.flush().unwrap();
                    }
                    b'P' => {
                        // Parse: stmt_name\0 query\0 num_params(i16) ...
                        let first_nul = payload.iter().position(|&b| b == 0).unwrap_or(0);
                        let rest = &payload[first_nul + 1..];
                        let second_nul = rest.iter().position(|&b| b == 0).unwrap_or(rest.len());
                        last_parsed_sql = String::from_utf8_lossy(&rest[..second_nul]).to_string();
                        write_msg(&mut stream, b'1', &[]); // ParseComplete
                    }
                    b'D' => {
                        // Describe statement ('S') or portal ('P'):
                        if payload.first() == Some(&b'S') {
                            write_msg(&mut stream, b't', &0_i16.to_be_bytes()); // ParameterDescription (0 params)
                        }
                        if last_parsed_sql
                            .trim_start()
                            .to_ascii_uppercase()
                            .starts_with("COPY ")
                        {
                            write_msg(&mut stream, b'n', &[]); // NoData for COPY statements
                        } else if last_parsed_sql.contains("pg_embeddings") {
                            // OID 20 = INT8, OID 1021 = FLOAT4ARRAY (standard built-in OID so rust-postgres doesn't query pg_type!)
                            send_row_description(
                                &mut stream,
                                &[("doc_id", 20, 8), ("embedding", 1021, -1)],
                            );
                        } else if last_parsed_sql.contains("out_scores") {
                            send_row_description(
                                &mut stream,
                                &[("doc_id", 20, 8), ("score", 700, 4)],
                            );
                        } else if last_parsed_sql.contains("out_labels") {
                            send_row_description(
                                &mut stream,
                                &[("doc_id", 20, 8), ("community", 23, 4)],
                            );
                        } else {
                            send_row_description(
                                &mut stream,
                                &[("src", 20, 8), ("dst", 20, 8), ("weight", 700, 4)],
                            );
                        }
                    }
                    b'B' => write_msg(&mut stream, b'2', &[]), // BindComplete
                    b'E' => {
                        let upper = last_parsed_sql.trim_start().to_ascii_uppercase();
                        if upper.starts_with("COPY ") && upper.contains("TO STDOUT") {
                            let data = if last_parsed_sql.contains("pg_embeddings") {
                                &vec_copy_data
                            } else {
                                &edge_copy_data
                            };
                            let ncols: i16 = if last_parsed_sql.contains("pg_embeddings") {
                                2
                            } else {
                                3
                            };
                            let mut hdr = vec![1_u8];
                            hdr.extend_from_slice(&ncols.to_be_bytes());
                            for _ in 0..ncols {
                                hdr.extend_from_slice(&1_i16.to_be_bytes());
                            }
                            write_msg(&mut stream, b'H', &hdr);
                            write_msg(&mut stream, b'd', data);
                            write_msg(&mut stream, b'c', &[]);
                            write_msg(&mut stream, b'C', b"COPY 2\0");
                        } else if upper.starts_with("COPY ") && upper.contains("FROM STDIN") {
                            let ncols: i16 = if last_parsed_sql.contains("out_edges") {
                                3
                            } else {
                                2
                            };
                            let mut hdr = vec![1_u8];
                            hdr.extend_from_slice(&ncols.to_be_bytes());
                            for _ in 0..ncols {
                                hdr.extend_from_slice(&1_i16.to_be_bytes());
                            }
                            write_msg(&mut stream, b'G', &hdr);
                            stream.flush().unwrap();

                            let mut copy_in_buf = Vec::new();
                            loop {
                                let mut ctag = [0_u8; 1];
                                stream.read_exact(&mut ctag).unwrap();
                                stream.read_exact(&mut len_buf).unwrap();
                                let clen = (i32::from_be_bytes(len_buf) as usize).saturating_sub(4);
                                let mut cbody = vec![0_u8; clen];
                                if clen > 0 {
                                    stream.read_exact(&mut cbody).unwrap();
                                }
                                match ctag[0] {
                                    b'd' => copy_in_buf.extend_from_slice(&cbody),
                                    b'c' => break,
                                    _ => {}
                                }
                            }
                            received_copy_in.lock().unwrap().push(copy_in_buf);
                            write_msg(&mut stream, b'C', b"COPY 2\0");
                        } else {
                            write_msg(&mut stream, b'C', b"SELECT 0\0");
                        }
                    }
                    b'C' => write_msg(&mut stream, b'3', &[]), // CloseComplete
                    b'S' => {
                        write_msg(&mut stream, b'Z', &[tx_state]);
                        stream.flush().unwrap();
                    }
                    b'H' => stream.flush().unwrap(),
                    _ => {}
                }
            }
        }

        #[test]
        fn live_tcp_postgres_binary_copy_import_scan_vectors_and_export() {
            let mut edge_copy = Vec::new();
            write_pg_binary_header(&mut edge_copy).unwrap();
            for (u, v, w) in [(101_i64, 102_i64, 1.5_f32), (102_i64, 103_i64, 0.75_f32)] {
                edge_copy.extend_from_slice(&3_i16.to_be_bytes());
                push_pg_field(&mut edge_copy, Some(&u.to_be_bytes()));
                push_pg_field(&mut edge_copy, Some(&v.to_be_bytes()));
                push_pg_field(&mut edge_copy, Some(&w.to_be_bytes()));
            }
            write_pg_binary_trailer(&mut edge_copy).unwrap();

            let mut vec_copy = Vec::new();
            write_pg_binary_header(&mut vec_copy).unwrap();
            for (id, arr) in [
                (101_i64, [1.0_f32, 0.0]),
                (102_i64, [0.96_f32, 0.28]),
                (103_i64, [0.0_f32, 1.0]),
            ] {
                vec_copy.extend_from_slice(&2_i16.to_be_bytes());
                push_pg_field(&mut vec_copy, Some(&id.to_be_bytes()));
                let ab = build_float4_array_bytes(&arr);
                push_pg_field(&mut vec_copy, Some(&ab));
            }
            write_pg_binary_trailer(&mut vec_copy).unwrap();

            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let received = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
            let recv_clone = Arc::clone(&received);

            let server = thread::spawn(move || {
                // Serve 6 sequential client connections:
                for _ in 0..6 {
                    if let Ok((sock, _)) = listener.accept() {
                        handle_mock_pg_session(
                            sock,
                            edge_copy.clone(),
                            vec_copy.clone(),
                            Arc::clone(&recv_clone),
                        );
                    }
                }
            });

            let dsn = format!(
                "host=127.0.0.1 port={} user=tg dbname=graph sslmode=disable",
                port
            );

            // 1. Live `import_graph_pg`:
            let csr = import_graph_pg(
                &dsn,
                "SELECT src, dst, weight FROM tenant_edges WHERE tenant_id = 't1'",
                true,
            )
            .unwrap();
            assert_eq!(csr.num_nodes, 3);
            assert_eq!(csr.num_edges(), 2);
            assert_eq!(
                csr.node_names.as_deref(),
                Some(&["101".to_string(), "102".to_string(), "103".to_string()][..])
            );

            // 2. Live out-of-core `scan_graph_pg`:
            let scan_dir = std::env::temp_dir().join(format!("tg_pg_live_scan_{}", port));
            let cat = scan_graph_pg(
                &dsn,
                "SELECT src, dst, weight FROM tenant_edges",
                Some(&scan_dir),
                true,
            )
            .unwrap();
            assert_eq!(cat.num_nodes, 3);
            assert_eq!(cat.num_edges, 2);

            // 3. Live `load_vectors_pg`:
            let vecs = load_vectors_pg(
                &dsn,
                "SELECT doc_id, embedding FROM pg_embeddings WHERE tenant_id = 't1'",
            )
            .unwrap();
            assert_eq!(vecs.num_nodes, 3);
            assert_eq!(vecs.dim, 2);

            // 4. Live `export_graph_pg`, `export_node_scores_pg`, and `export_node_labels_pg`:
            assert_eq!(
                export_graph_pg(&csr, &dsn, "out_edges (src, dst, weight)").unwrap(),
                2
            );
            assert_eq!(
                export_node_scores_pg(
                    3,
                    csr.node_names.as_deref(),
                    &[0.5, 0.3, 0.2],
                    &dsn,
                    "out_scores (doc_id, score)",
                )
                .unwrap(),
                3
            );
            assert_eq!(
                export_node_labels_pg(
                    3,
                    csr.node_names.as_deref(),
                    &[0, 0, 1],
                    &dsn,
                    "out_labels (doc_id, community)",
                )
                .unwrap(),
                3
            );

            let _ = fs::remove_dir_all(&scan_dir);
            server.join().unwrap();

            let captured = received.lock().unwrap();
            assert_eq!(captured.len(), 3);
            for stream_bytes in captured.iter() {
                assert!(stream_bytes.starts_with(PG_COPY_BINARY_SIGNATURE));
            }
        }
    }
}
