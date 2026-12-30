//! Canonical Arrow IPC stream for single-record Flight pages. The caller
//! validates metadata and chooses a fixed layout before decoding any arrays.
use super::{Payload, lists};
use arrow_array::{ArrayRef, RecordBatch};
use arrow_ipc::writer::StreamWriter;
use arrow_schema::DataType;
use bytes::Bytes;
use std::sync::Arc;
use tg_core::{Error, Result};

const END: [u8; 8] = [255, 255, 255, 255, 0, 0, 0, 0];
pub(crate) type Layout = &'static [(&'static str, DataType)];

fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(format!("IPC stream: {reason}"))
}

// Include aligned metadata and the Arrow validity bitmaps on both sides.
pub(crate) fn encoded_bound(raw: usize, limit: usize) -> usize {
    raw.saturating_add(raw.div_ceil(32)).saturating_add(limit)
}

pub(crate) fn encode_columns<const N: usize>(
    key: &str,
    limit: usize,
    page: &impl serde::Serialize,
    layout: Layout,
    arrays: [ArrayRef; N],
) -> Result<Payload> {
    encode(
        key,
        limit,
        page,
        layout,
        tg_core::workspace::staging::map(arrays.into_iter())?,
    )
}

pub(crate) fn encode(
    key: &str,
    limit: usize,
    page: &impl serde::Serialize,
    layout: Layout,
    arrays: Vec<ArrayRef>,
) -> Result<Payload> {
    let raw = layout
        .iter()
        .zip(&arrays)
        .fold(0usize, |sum, ((_, ty), a)| {
            let width = if matches!(ty, DataType::Int64 | DataType::UInt64 | DataType::Float64) {
                8
            } else {
                4
            };
            sum.saturating_add(a.len().saturating_mul(width))
        });
    let bound = encoded_bound(raw, limit);
    let header = serde_json::to_string(page)?;
    if header.len().saturating_add(layout.len() * 256 + 1024) > limit {
        return Err(invalid("IPC metadata exceeds limit"));
    }
    // Arrow's writer also holds a temporary aligned IPC buffer.
    let _scratch = crate::memory::reserve(bound)?;
    Payload::encode(bound, || {
        let schema = lists::schema(layout, key, header);
        let columns = arrays
            .into_iter()
            .map(lists::list)
            .collect::<Result<Vec<_>>>()?;
        let batch = RecordBatch::try_new(Arc::new(schema), columns)?;
        let mut bytes = Vec::with_capacity(bound);
        {
            let mut writer = StreamWriter::try_new(&mut bytes, batch.schema_ref())?;
            writer.write(&batch)?;
            writer.finish()?;
        }
        Ok(bytes)
    })
}

fn header(bytes: &mut Bytes, limit: usize) -> Result<Bytes> {
    let prefix = bytes
        .get(..8)
        .ok_or_else(|| invalid("missing IPC prefix"))?;
    let len =
        u32::from_le_bytes(prefix[4..].try_into().map_err(|_| invalid("IPC length"))?) as usize;
    if prefix[..4] != [255; 4] || !(1..=limit).contains(&len) || bytes.len() < 8 + len {
        return Err(invalid("invalid IPC length"));
    }
    let msg = bytes.slice(8..8 + len);
    *bytes = bytes.slice(8 + len..);
    Ok(msg)
}

pub(crate) fn read<T: serde::de::DeserializeOwned>(
    key: &str,
    limit: usize,
    bytes: Bytes,
    check: impl FnOnce(&T) -> Result<Layout>,
) -> Result<(T, RecordBatch)> {
    if !bytes.ends_with(&END) {
        return Err(invalid("missing IPC terminator"));
    }
    let mut rest = bytes.slice(..bytes.len() - 8);
    let meta = header(&mut rest, limit)?;
    let schema_msg = arrow_ipc::root_as_message(&meta).map_err(|_| invalid("IPC metadata"))?;
    let entry = schema_msg
        .header_as_schema()
        .and_then(|s| s.custom_metadata())
        .filter(|m| m.len() == 1)
        .ok_or_else(|| invalid("missing page identity"))?
        .get(0);
    let text = entry
        .value()
        .filter(|_| entry.key() == Some(key))
        .ok_or_else(|| invalid("bad identity"))?;
    let page: T = serde_json::from_str(text).map_err(|_| invalid("malformed page"))?;
    let layout = check(&page)?;
    let schema = lists::schema(layout, key, text.to_owned());
    // Compare against a known primitive schema. Never infer a nested Arrow
    // type from the peer or trust a peer-supplied allocation length.
    let mut expected = Vec::new();
    drop(StreamWriter::try_new(&mut expected, &schema)?);
    if !bytes.starts_with(&expected) || expected.len() != meta.len() + 8 {
        return Err(invalid("unexpected IPC schema"));
    }
    let record = header(&mut rest, limit)?;
    Ok((page, lists::decode(layout, schema, &record, rest)?))
}
