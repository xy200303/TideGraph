//! A single borrowed batch at the graph boundary. Disk and resident graphs
//! use the same endpoint and provenance semantics.
use crate::{DeltaEdgeRecord, EdgeIdentity, MicroDeltaSegment, Result, dynamic::FullDeltaEdge};

/// The column representation borrows the Arrow buffers until the batch
/// has been validated and sealed. No intermediate row array is required.
#[derive(Clone, Copy)]
pub struct EdgeTargets<'a>(Targets<'a>);

#[derive(Clone, Copy)]
enum Targets<'a> {
    Rows(&'a [EdgeIdentity]),
    Tuples(&'a [(u32, u32, i64)]),
    Columns(&'a [u32], &'a [u32], &'a [i64]),
}

impl<'a> EdgeTargets<'a> {
    pub fn rows(ids: &'a [EdgeIdentity]) -> Self {
        Self(Targets::Rows(ids))
    }

    /// Borrow row tuples supplied by a language binding without transposing.
    pub fn tuples(ids: &'a [(u32, u32, i64)]) -> Self {
        Self(Targets::Tuples(ids))
    }

    pub fn from_batch(batch: &'a crate::RecordBatch) -> Result<Self> {
        use arrow_array::{Int64Array, UInt32Array};
        let invalid = || {
            crate::Error::InvalidArgument("edge removal requires non-null src: UInt32, dst: UInt32, edge_seq_id: Int64 in that order".into())
        };
        if batch.num_columns() != 3
            || batch.columns().iter().any(|c| c.null_count() != 0)
            || !batch
                .schema_ref()
                .fields()
                .iter()
                .map(|f| f.name().as_str())
                .eq(["src", "dst", "edge_seq_id"])
        {
            return Err(invalid());
        }
        let u = batch
            .column(0)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(invalid)?;
        let v = batch
            .column(1)
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(invalid)?;
        let ids = batch
            .column(2)
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(invalid)?;
        Ok(Self(Targets::Columns(u.values(), v.values(), ids.values())))
    }

    pub(crate) fn iter(self) -> impl ExactSizeIterator<Item = EdgeIdentity> + 'a {
        let n = match self.0 {
            Targets::Rows(ids) => ids.len(),
            Targets::Tuples(ids) => ids.len(),
            Targets::Columns(_, _, ids) => ids.len(),
        };
        (0..n).map(move |i| match self.0 {
            Targets::Rows(ids) => ids[i],
            Targets::Tuples(ids) => {
                let (src, dst, edge_seq_id) = ids[i];
                EdgeIdentity {
                    src,
                    dst,
                    edge_seq_id,
                }
            }
            Targets::Columns(u, v, ids) => EdgeIdentity {
                src: u[i],
                dst: v[i],
                edge_seq_id: ids[i],
            },
        })
    }
}

#[derive(Clone, Copy)]
pub enum GraphEdit<'a> {
    Weighted(&'a [(u32, u32, f32)]),
    Temporal(&'a [(u32, u32, f32, i64)]),
    Typed(&'a [(u32, u32, f32, u16, i64)]),
    Full(&'a [FullDeltaEdge]),
    Remove(&'a [(u32, u32)]),
    RemoveById(EdgeTargets<'a>),
    NodeTypes(&'a [(u32, u16)]),
}

impl GraphEdit<'_> {
    pub fn entries(self) -> usize {
        match self {
            Self::Weighted(v) => v.len(),
            Self::Temporal(v) => v.len(),
            Self::Typed(v) => v.len(),
            Self::Full(v) => v.len(),
            Self::Remove(v) => v.len(),
            Self::RemoveById(v) => v.iter().len(),
            Self::NodeTypes(v) => v.len(),
        }
    }

    pub(crate) fn seal(self, seq: i64, directed: bool) -> Result<MicroDeltaSegment> {
        let record = |(src, dst, weight, timestamp_ms, edge_type, edge_seq_id): FullDeltaEdge| {
            DeltaEdgeRecord {
                src,
                dst,
                weight,
                timestamp_ms,
                edge_type,
                edge_seq_id,
            }
        };
        match self {
            Self::Weighted(v) => MicroDeltaSegment::build_records(
                seq,
                v.iter().map(|&(u, v, w)| record((u, v, w, None, 0, 0))),
                &[],
                &[],
                directed,
            ),
            Self::Temporal(v) => MicroDeltaSegment::build_records(
                seq,
                v.iter()
                    .map(|&(u, v, w, ts)| record((u, v, w, Some(ts), 0, 0))),
                &[],
                &[],
                directed,
            ),
            Self::Typed(v) => MicroDeltaSegment::build_records(
                seq,
                v.iter()
                    .map(|&(u, v, w, t, s)| record((u, v, w, None, t, s))),
                &[],
                &[],
                directed,
            ),
            Self::Full(v) => MicroDeltaSegment::build_records(
                seq,
                v.iter().copied().map(record),
                &[],
                &[],
                directed,
            ),
            Self::Remove(v) => MicroDeltaSegment::build(seq, &[], v, &[], directed),
            Self::RemoveById(v) => MicroDeltaSegment::seal_targets(seq, v, directed),
            Self::NodeTypes(v) => MicroDeltaSegment::build(seq, &[], &[], v, directed),
        }
    }
}
