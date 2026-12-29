use super::PgColKind;
use crate::{Error, Result};
/// Microsecond offset between Unix epoch (`1970-01-01`) and PostgreSQL epoch (`2000-01-01`) in ms.
const PG_EPOCH_UNIX_OFFSET_MS: i64 = 946_684_800_000;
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
pub(super) fn format_u32_ascii(mut val: u32, buf: &mut [u8; 40]) -> &[u8] {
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
pub(super) fn parse_uuid_ascii(s: &str) -> Result<[u8; 16]> {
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
pub(super) fn decode_direct_u32(kind: PgColKind, bytes: &[u8], row_no: usize) -> Result<u32> {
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
pub(super) fn decode_node_key_bytes<'a>(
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
pub(super) fn decode_weight_f32(kind: PgColKind, raw: &[u8], row_no: usize) -> Result<f32> {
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
pub(super) fn decode_timestamp_ms(kind: PgColKind, raw: &[u8], row_no: usize) -> Result<i64> {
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
            if matches!(pg_us, i64::MIN | i64::MAX) {
                return Err(Error::InvalidArgument(format!(
                    "infinite PG timestamp at row {row_no}"
                )));
            }
            // A sub-millisecond instant immediately before the epoch belongs
            // to the preceding millisecond, including for pre-2000 values.
            Ok(PG_EPOCH_UNIX_OFFSET_MS + pg_us.div_euclid(1_000))
        }
        other => Err(Error::InvalidArgument(format!(
            "unsupported timestamp column type {:?} at row {}",
            other, row_no
        ))),
    }
}

pub(super) fn decode_vector_into_flat(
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
