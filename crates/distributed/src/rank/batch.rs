//! A score payload is one standard Arrow IPC stream inside the existing
//! Flight DoExchange body. No per-node IDs or private binary columns.
mod reader;
pub(super) use reader::{decode, decode_record, validate_schema};
use std::sync::Arc;

use arrow_array::{Float32Array, RecordBatch};
use arrow_buffer::Buffer;
use arrow_ipc::writer::StreamWriter;
use arrow_schema::{DataType, Field, Schema};
use tg_core::Result;

use super::{Column, invalid};
use crate::protocol::{MAX_FLIGHT_WORKER_MSG_BYTES, Payload};

const META: &str = "tg.pull";
const VALUE: &str = "score";

// One IPC score page carries at most 256 KiB of raw f32 values. The row
// limit is part of the pull version. Peers derive lengths independently.
pub(crate) const PAGE_ROWS: usize = 1 << 16;

pub(crate) fn page_range(rows: usize, page: usize) -> Result<std::ops::Range<usize>> {
    // Even an empty partition exports one authenticated, empty result page.
    if page >= rows.div_ceil(PAGE_ROWS).max(1) {
        return Err(invalid("score page outside column"));
    }
    let start = page * PAGE_ROWS;
    Ok(start..start.saturating_add(PAGE_ROWS).min(rows))
}

// The IPC writer emits a validity bitmap even for non-nullable
// Float32 scores. Allow one bit per row plus aligned schema and framing.
fn array_bytes(rows: usize) -> usize {
    rows.saturating_mul(size_of::<f32>())
        .saturating_add(rows.div_ceil(8))
}

pub(super) fn max_encoded_bytes(rows: usize) -> usize {
    array_bytes(rows).saturating_add(64 << 10)
}

pub(super) fn check_size(rows: usize) -> Result<()> {
    // Leave room for schema, Flight metadata and transport framing.
    if rows > PAGE_ROWS || max_encoded_bytes(rows) > MAX_FLIGHT_WORKER_MSG_BYTES {
        return Err(invalid("score page exceeds the row or message limit"));
    }
    Ok(())
}

pub(super) fn encode_flight(column: &Column, values: Vec<f32>) -> Result<Payload> {
    encode_array(column, Float32Array::from(values))
}

pub(super) fn encode_array(column: &Column, values: Float32Array) -> Result<Payload> {
    let (header, capacity_bytes) = layout(column, values.len())?;
    Payload::encode(capacity_bytes, || write(header, values, capacity_bytes))
}

#[cfg(test)]
pub(super) fn encode(column: &Column, values: Vec<f32>) -> Result<Vec<u8>> {
    let (header, capacity_bytes) = layout(column, values.len())?;
    write(header, Float32Array::from(values), capacity_bytes)
}

fn layout(column: &Column, rows: usize) -> Result<(String, usize)> {
    check_size(rows)?;
    let header = serde_json::to_string(column)?;
    if header.len() > 48 * 1024 {
        return Err(invalid("oversized pull metadata"));
    }
    let capacity_bytes = array_bytes(rows) + header.len() + 1024;
    Ok((header, capacity_bytes))
}

pub(super) fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![Field::new(
        VALUE,
        DataType::Float32,
        false,
    )]))
}

fn write(header: String, values: Float32Array, capacity_bytes: usize) -> Result<Vec<u8>> {
    let schema = Schema::new_with_metadata(
        vec![Field::new(VALUE, DataType::Float32, false)],
        [(META.to_owned(), header)].into(),
    );
    let mut bytes = Vec::with_capacity(capacity_bytes);
    let batch = RecordBatch::try_new(Arc::new(schema), vec![Arc::new(values)])?;
    {
        let mut writer = StreamWriter::try_new(&mut bytes, batch.schema_ref())?;
        writer.write(&batch)?;
        writer.finish()?;
    }
    Ok(bytes)
}

pub(super) fn receive(bytes: bytes::Bytes, expected: &Column, rows: usize) -> Result<Float32Array> {
    if rows > PAGE_ROWS || bytes.len() > max_encoded_bytes(rows) {
        return Err(invalid("oversized score page"));
    }
    let (column, values) = decode(Buffer::from(bytes))?;
    if &column != expected || values.len() != rows {
        return Err(invalid("wrong job, round, slots or score count"));
    }
    Ok(values)
}
