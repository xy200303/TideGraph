//! Accept only the fixed-width score layout before asking Arrow to read
//! any buffers. Flight and checkpoint pages share the same record decoder.
use super::{Column, META, PAGE_ROWS, VALUE, invalid, max_encoded_bytes};
use arrow_array::{Array, Float32Array};
use arrow_buffer::Buffer;
use arrow_ipc::{Message, Schema, root_as_message};
use tg_core::Result;

fn bad() -> tg_core::Error {
    invalid("invalid score IPC layout")
}

pub(in crate::ops::rank) fn validate_schema(schema: Schema<'_>) -> Result<()> {
    let field = schema
        .fields()
        .filter(|f| f.len() == 1)
        .ok_or_else(bad)?
        .get(0);
    if schema.endianness() != arrow_ipc::Endianness::Little
        || field.name() != Some(VALUE)
        || field.nullable()
        || field.dictionary().is_some()
        || field.children().is_some_and(|c| !c.is_empty())
        || field
            .type_as_floating_point()
            .is_none_or(|f| f.precision() != arrow_ipc::Precision::SINGLE)
    {
        return Err(bad());
    }
    Ok(())
}

// IPC continuation marker and padded FlatBuffer length. Never allocate
// from a declared size, even for a truncated stream.
fn message(data: &[u8]) -> Result<(Message<'_>, usize)> {
    let prefix = data.get(..8).ok_or_else(bad)?;
    let len = u32::from_le_bytes(prefix[4..].try_into().map_err(|_| bad())?) as usize;
    if prefix[..4] != [255; 4] || len == 0 || len > 64 << 10 {
        return Err(bad());
    }
    let end = 8 + len;
    let header = data.get(8..end).ok_or_else(bad)?;
    Ok((root_as_message(header).map_err(|_| bad())?, end))
}

pub(in crate::ops::rank) fn decode(data: Buffer) -> Result<(Column, Float32Array)> {
    const END: [u8; 8] = [255, 255, 255, 255, 0, 0, 0, 0];
    if data.len() > max_encoded_bytes(PAGE_ROWS) || !data.ends_with(&END) {
        return Err(bad());
    }
    let (msg, start) = message(&data[..data.len() - END.len()])?;
    if msg.bodyLength() != 0 {
        return Err(bad());
    }
    let schema = msg.header_as_schema().ok_or_else(bad)?;
    validate_schema(schema)?;
    let entry = schema
        .custom_metadata()
        .filter(|m| m.len() == 1)
        .ok_or_else(bad)?
        .get(0);
    let header = entry
        .value()
        .filter(|v| entry.key() == Some(META) && v.len() <= 48 * 1024)
        .ok_or_else(bad)?;
    let column = serde_json::from_str(header)?;
    let bytes = data.slice_with_length(start, data.len() - start - END.len());
    let values = decode_record(bytes, None)?;
    if values.values().iter().any(|v| !v.is_finite()) {
        return Err(invalid("invalid score values"));
    }
    Ok((column, values))
}

pub(in crate::ops::rank) fn decode_record(
    data: Buffer,
    expected: Option<(usize, usize)>,
) -> Result<Float32Array> {
    let (message, meta) = message(&data)?;
    let batch = message.header_as_record_batch().ok_or_else(bad)?;
    let rows = usize::try_from(batch.length()).map_err(|_| bad())?;
    let nodes = batch.nodes().filter(|n| n.len() == 1).ok_or_else(bad)?;
    let buffers = batch.buffers().filter(|b| b.len() == 2).ok_or_else(bad)?;
    let validity = buffers.get(0);
    let scores = buffers.get(1);
    if rows > PAGE_ROWS
        || expected.is_some_and(|shape| shape != (meta, rows))
        || message.bodyLength() != (data.len() - meta) as i64
        || batch.compression().is_some()
        || nodes.get(0).length() != rows as i64
        || nodes.get(0).null_count() != 0
        || validity.offset() != 0
        || ![0, rows.div_ceil(8) as i64].contains(&validity.length())
        || scores.offset() < validity.length()
        || scores.length() != (rows * 4) as i64
        || scores
            .offset()
            .checked_add(scores.length())
            .is_none_or(|end| end > message.bodyLength())
    {
        return Err(bad());
    }
    let record = arrow_ipc::reader::read_record_batch(
        &data.slice(meta),
        batch,
        super::schema(),
        &Default::default(),
        None,
        &message.version(),
    )?;
    let values = record
        .column(0)
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(bad)?;
    if values.null_count() != 0 {
        return Err(bad());
    }
    Ok(values.clone())
}
