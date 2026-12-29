//! Arrow owns the typed gather and concatenation kernels. Ingestion uses
//! (batch, row) pairs directly and never builds a concatenated edge table.
use crate::{Error, Result};
use arrow_array::{Array, RecordBatch, UInt64Array, new_null_array};
use arrow_schema::Schema;
use arrow_select::{concat::concat_batches, interleave::interleave, take::take};
use std::sync::Arc;

pub(super) fn common_schema(batches: &[RecordBatch]) -> Result<()> {
    if let Some(first) = batches.first()
        && batches[1..]
            .iter()
            .any(|b| b.schema_ref().fields() != first.schema_ref().fields())
    {
        return Err(Error::InvalidArgument(
            "inconsistent Arrow batch fields or column order".into(),
        ));
    }
    Ok(())
}

/// Explicit table concatenation, independent of graph ingestion.
pub fn concat_record_batches(batches: &[RecordBatch]) -> Result<Option<RecordBatch>> {
    match batches {
        [] => Ok(None),
        [batch] => Ok(Some(batch.clone())),
        [first, ..] => {
            common_schema(batches)?;
            Ok(Some(concat_batches(first.schema_ref(), batches)?))
        }
    }
}

/// Slice properties during graph edits. A new node or edge may have no
/// source row. Represent that position as null, including on an empty table.
pub fn take_record_batch_rows(batch: &RecordBatch, rows: &[usize]) -> Result<RecordBatch> {
    let indices = UInt64Array::from_iter(
        rows.iter()
            .map(|&i| (i < batch.num_rows()).then_some(i as u64)),
    );
    let schema = if indices.null_count() == 0 {
        batch.schema()
    } else {
        let fields: Vec<_> = batch
            .schema_ref()
            .fields()
            .iter()
            .map(|f| f.as_ref().clone().with_nullable(true))
            .collect();
        Arc::new(Schema::new_with_metadata(
            fields,
            batch.schema_ref().metadata().clone(),
        ))
    };
    let columns = batch
        .columns()
        .iter()
        .map(|col| {
            if batch.num_rows() == 0 {
                Ok(new_null_array(col.data_type(), rows.len()))
            } else {
                take(col.as_ref(), &indices, None)
            }
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(RecordBatch::try_new(schema, columns)?)
}

pub(super) fn properties(
    batches: &[RecordBatch],
    layout: &super::Layout,
    order: &[(usize, usize)],
) -> Result<RecordBatch> {
    let schema = batches[0].schema_ref();
    let mut fields = Vec::new();
    let mut columns = Vec::new();
    let mut arrays: Vec<&dyn Array> = Vec::with_capacity(batches.len());
    for (i, field) in schema.fields().iter().enumerate() {
        if !layout.is_property(i) {
            continue;
        }
        arrays.clear();
        arrays.extend(batches.iter().map(|batch| batch.column(i).as_ref()));
        columns.push(interleave(&arrays, order)?);
        fields.push(Arc::clone(field));
    }
    let schema = Schema::new_with_metadata(fields, schema.metadata().clone());
    Ok(RecordBatch::try_new(Arc::new(schema), columns)?)
}
