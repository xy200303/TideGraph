//! Append targets the validated snapshot. Invalid columns fail before apply_delta.
#![allow(clippy::result_large_err)]
use super::PutEdgesSpec;
use crate::error::tg_err_to_status;
use arrow_array::{Array, Float32Array, Int64Array, RecordBatch, UInt16Array, UInt32Array};
use tg_core::DeltaEdgeRecord;
use tg_runtime::ArrowPages;
use tonic::Status;
type Checked<T> = std::result::Result<T, Status>;

fn column<'a, T: Array + 'static>(batch: &'a RecordBatch, name: &str) -> Checked<&'a T> {
    let idx = batch
        .schema_ref()
        .index_of(name)
        .map_err(|_| Status::invalid_argument(format!("missing append column '{name}'")))?;
    let array = batch
        .column(idx)
        .as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| Status::invalid_argument(format!("invalid append type for '{name}'")))?;
    if array.null_count() != 0 {
        return Err(Status::invalid_argument(format!(
            "nulls in append column '{name}'"
        )));
    }
    Ok(array)
}

pub(super) fn decode(spec: &PutEdgesSpec, pages: &mut ArrowPages) -> Checked<Vec<DeltaEdgeRecord>> {
    let rows = pages
        .as_slice()
        .iter()
        .try_fold(0usize, |n, b| n.checked_add(b.num_rows()))
        .ok_or_else(|| Status::resource_exhausted("append row count overflow"))?;
    let bytes = rows
        .checked_mul(size_of::<DeltaEdgeRecord>())
        .ok_or_else(|| Status::resource_exhausted("append records exceed host_limit_bytes"))?;
    pages.reserve_workspace(bytes).map_err(tg_err_to_status)?;
    let batches = pages.as_slice();
    let mut records = Vec::new();
    records
        .try_reserve_exact(rows)
        .map_err(|_| Status::resource_exhausted("append allocation failed"))?;
    for b in batches {
        let schema = b.schema_ref();
        let optional = |default: &'static str| schema.index_of(default).ok().map(|_| default);
        let src = spec.src_col.as_deref().unwrap_or("src");
        let dst = spec.dst_col.as_deref().unwrap_or("dst");
        let weight = spec.weight_col.as_deref().or_else(|| optional("weight"));
        let stamp = spec
            .timestamp_col
            .as_deref()
            .or_else(|| optional("timestamp_ms"));
        let kind = spec
            .edge_type_col
            .as_deref()
            .or_else(|| optional("edge_type"));
        let seq = spec
            .edge_seq_id_col
            .as_deref()
            .or_else(|| optional("edge_seq_id"));
        let names = [Some(src), Some(dst), weight, stamp, kind, seq];
        if names.iter().flatten().count() != b.num_columns()
            || names
                .iter()
                .enumerate()
                .any(|(i, name)| name.is_some() && names[..i].contains(name))
        {
            return Err(Status::invalid_argument(
                "append requires distinct graph columns and no extra properties",
            ));
        }
        let u = column::<UInt32Array>(b, src)?;
        let v = column::<UInt32Array>(b, dst)?;
        let w = weight
            .map(|name| column::<Float32Array>(b, name))
            .transpose()?;
        let ts = stamp
            .map(|name| column::<Int64Array>(b, name))
            .transpose()?;
        let et = kind
            .map(|name| column::<UInt16Array>(b, name))
            .transpose()?;
        let id = seq.map(|name| column::<Int64Array>(b, name)).transpose()?;
        for i in 0..b.num_rows() {
            let weight = w.map_or(1., |a| a.value(i));
            if !weight.is_finite() {
                return Err(Status::invalid_argument("non-finite append weight"));
            }
            records.push(DeltaEdgeRecord {
                src: u.value(i),
                dst: v.value(i),
                weight,
                timestamp_ms: ts.map(|a| a.value(i)),
                edge_type: et.map_or(0, |a| a.value(i)),
                edge_seq_id: id.map_or(spec.seq_id.unwrap_or_default(), |a| a.value(i)),
            });
        }
    }
    Ok(records)
}
