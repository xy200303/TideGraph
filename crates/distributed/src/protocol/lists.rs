//! Bounded single-row List columns for typed Flight partitions and Top-K IPC.
//! Reject overlaps and malformed dimensions before Arrow allocates child arrays.
use arrow_array::{Array, ArrayRef, ListArray, RecordBatch};
use arrow_buffer::{Buffer, OffsetBuffer};
use arrow_schema::{DataType, Field, Schema};
use bytes::Bytes;
use std::{collections::HashMap, sync::Arc};
use tg_core::{Error, Result};

fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(format!("worker Arrow columns: {reason}"))
}

pub(crate) fn schema(columns: &[(&str, DataType)], key: &str, metadata: String) -> Schema {
    let fields = columns
        .iter()
        .map(|(name, ty)| {
            Field::new(
                *name,
                DataType::List(Arc::new(Field::new("item", ty.clone(), false))),
                false,
            )
        })
        .collect::<Vec<_>>();
    Schema::new_with_metadata(fields, HashMap::from([(key.to_owned(), metadata)]))
}

pub(crate) fn list(values: ArrayRef) -> Result<ArrayRef> {
    let len = i32::try_from(values.len()).map_err(|_| invalid("oversized column"))?;
    let child = Arc::new(Field::new("item", values.data_type().clone(), false));
    Ok(Arc::new(ListArray::try_new(
        child,
        OffsetBuffer::new(vec![0, len].into()),
        values,
        None,
    )?))
}

pub(crate) fn column<T: Array + 'static>(batch: &RecordBatch, index: usize) -> Result<&T> {
    let list = batch
        .column(index)
        .as_any()
        .downcast_ref::<ListArray>()
        .ok_or_else(|| invalid("expected list"))?;
    let data = list.values();
    if list.null_count() != 0
        || data.null_count() != 0
        || list.value_offsets() != [0, data.len() as i32]
    {
        return Err(invalid("invalid list bounds or nulls"));
    }
    data.as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| invalid("unexpected primitive type"))
}

pub(crate) fn decode(
    columns: &[(&str, DataType)],
    schema: Schema,
    header: &[u8],
    body: Bytes,
) -> Result<RecordBatch> {
    let m = arrow_ipc::root_as_message(header).map_err(|_| invalid("record header"))?;
    let b = m
        .header_as_record_batch()
        .ok_or_else(|| invalid("record batch"))?;
    if b.length() != 1 || b.compression().is_some() || m.bodyLength() != body.len() as i64 {
        return Err(invalid("record length or compression"));
    }
    // Check every region before Arrow slices the IPC body. Forbid
    // overlapping regions that could expand to many copies on unpack.
    let nodes = b
        .nodes()
        .filter(|n| n.len() == 2 * columns.len())
        .ok_or_else(|| invalid("nodes"))?;
    let buffers = b
        .buffers()
        .filter(|b| b.len() == 4 * columns.len())
        .ok_or_else(|| invalid("buffers"))?;
    let mut end = 0;
    for (i, (_, ty)) in columns.iter().enumerate() {
        let row = nodes.get(2 * i);
        let child = nodes.get(2 * i + 1);
        let n = child.length();
        if row.length() != 1
            || row.null_count() != 0
            || child.null_count() != 0
            || !(0..=i32::MAX as i64).contains(&n)
        {
            return Err(invalid("column shape"));
        }
        let width = if matches!(ty, DataType::Int64 | DataType::UInt64 | DataType::Float64) {
            8
        } else {
            4
        };
        for (j, expected) in [1, 8, (n + 7) / 8, n * width].into_iter().enumerate() {
            let buf = buffers.get(i * 4 + j);
            let len = buf.length();
            if buf.offset() < end || !(len == expected || (j % 2 == 0 && len == 0)) {
                return Err(invalid("overlap or invalid buffer length"));
            }
            end = buf
                .offset()
                .checked_add(len)
                .filter(|&x| x <= m.bodyLength())
                .ok_or_else(|| invalid("buffer outside body"))?;
        }
    }
    let batch = arrow_ipc::reader::read_record_batch(
        &Buffer::from(body),
        b,
        Arc::new(schema),
        &HashMap::new(),
        None,
        &m.version(),
    )
    .map_err(|_| invalid("invalid record batch"))?;
    Ok(batch)
}
