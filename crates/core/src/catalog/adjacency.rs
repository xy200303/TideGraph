//! Identical field handling for local and remote GraphAr partitions.

use crate::{Error, Result};
use arrow_array::{Array, Float32Array, Int64Array, RecordBatch, UInt16Array, UInt32Array};
use arrow_schema::{ArrowError, Schema};

pub(crate) struct Adjacency {
    pub indices: Vec<u32>,
    pub weights: Vec<f32>,
    pub edge_types: Option<Vec<u16>>,
    pub edge_seq_ids: Option<Vec<i64>>,
    pub timestamps_ms: Option<Vec<i64>>,
}

pub(super) fn column<'a, A: Array + 'static>(batch: &'a RecordBatch, name: &str) -> Result<&'a A> {
    batch
        .column_by_name(name)
        .filter(|arr| arr.null_count() == 0)
        .and_then(|arr| arr.as_any().downcast_ref::<A>())
        .ok_or_else(|| {
            Error::InvalidArgument(format!(
                "missing, null or incompatible GraphAr column {name}"
            ))
        })
}

/// Borrow typed columns for the lifetime of one Arrow batch. The same
/// checks apply to a full decode and a page that crosses a row boundary.
#[derive(Clone, Copy)]
pub(crate) struct Columns<'a> {
    pub indices: &'a [u32],
    pub weights: &'a [f32],
    pub edge_types: Option<&'a [u16]>,
    pub edge_seq_ids: Option<&'a [i64]>,
    pub timestamps_ms: Option<&'a [i64]>,
}

impl<'a> Columns<'a> {
    pub fn slice(self, span: std::ops::Range<usize>) -> Self {
        Self {
            indices: &self.indices[span.clone()],
            weights: &self.weights[span.clone()],
            edge_types: self.edge_types.map(|v| &v[span.clone()]),
            edge_seq_ids: self.edge_seq_ids.map(|v| &v[span.clone()]),
            timestamps_ms: self.timestamps_ms.map(|v| &v[span]),
        }
    }

    pub fn borrow(batch: &'a RecordBatch) -> Result<Self> {
        let optional = |name: &str| batch.column_by_name(name).map(|_| ());
        Ok(Self {
            indices: column::<UInt32Array>(batch, "destination")?.values(),
            weights: column::<Float32Array>(batch, "weight")?.values(),
            edge_types: optional("edge_type")
                .map(|_| column::<UInt16Array>(batch, "edge_type"))
                .transpose()?
                .map(|v| v.values().as_ref()),
            edge_seq_ids: optional("edge_seq_id")
                .map(|_| column::<Int64Array>(batch, "edge_seq_id"))
                .transpose()?
                .map(|v| v.values().as_ref()),
            timestamps_ms: optional("timestamp_ms")
                .map(|_| column::<Int64Array>(batch, "timestamp_ms"))
                .transpose()?
                .map(|v| v.values().as_ref()),
        })
    }
}

pub(crate) fn read_adjacency(
    schema: &Schema,
    batches: impl Iterator<Item = std::result::Result<RecordBatch, ArrowError>>,
) -> Result<Adjacency> {
    let mut result = Adjacency {
        indices: Vec::new(),
        weights: Vec::new(),
        edge_types: schema.index_of("edge_type").is_ok().then(Vec::new),
        edge_seq_ids: schema.index_of("edge_seq_id").is_ok().then(Vec::new),
        timestamps_ms: schema.index_of("timestamp_ms").is_ok().then(Vec::new),
    };
    for b in batches {
        let batch = b?;
        let data = Columns::borrow(&batch)?;
        result.indices.extend_from_slice(data.indices);
        result.weights.extend_from_slice(data.weights);
        if let (Some(values), Some(src)) = (&mut result.edge_types, data.edge_types) {
            values.extend_from_slice(src);
        }
        if let (Some(values), Some(src)) = (&mut result.edge_seq_ids, data.edge_seq_ids) {
            values.extend_from_slice(src);
        }
        if let (Some(values), Some(src)) = (&mut result.timestamps_ms, data.timestamps_ms) {
            values.extend_from_slice(src);
        }
    }
    Ok(result)
}
