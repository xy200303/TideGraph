//! Cross-language handoff. Only metadata uses JSON. Accept a single Arrow
//! range so adapters cannot accidentally collect a table or consume a stream.
use super::*;
use arrow_array::{
    Array, FixedSizeListArray, Float32Array, Int64Array, RecordBatch, UInt8Array, UInt32Array,
};

impl TrainingRevision {
    pub fn from_json(json: &str) -> Result<Self> {
        serde_json::from_str(json).map_err(|_| invalid("invalid training revision"))
    }
}

impl TrainingCheckpoint {
    pub fn from_json(json: &str) -> Result<Self> {
        serde_json::from_str(json).map_err(|_| invalid("invalid training checkpoint"))
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }
}

fn column<'a, T: Array + 'static>(batch: &'a RecordBatch, name: &str) -> Result<&'a T> {
    batch
        .column_by_name(name)
        .filter(|column| column.null_count() == 0)
        .and_then(|column| column.as_any().downcast_ref::<T>())
        .ok_or_else(|| {
            Error::InvalidArgument(format!(
                "missing, nullable or mistyped training column {name}"
            ))
        })
}

impl TrainingWriter {
    /// Exactly `node_id:u32` and `values:fixed_size_list<f32>`, plus
    /// label:i64 and split:u8 for supervised tables. No missing values.
    pub fn write_arrow(&mut self, v: &TrainingRevision, batch: &RecordBatch) -> Result<()> {
        let tables = v.kind == TrainingKind::Tables;
        if batch.num_columns() != if tables { 4 } else { 2 } {
            return Err(invalid("unexpected training columns"));
        }
        let ids = column::<UInt32Array>(batch, "node_id")?.values();
        let matrix = column::<FixedSizeListArray>(batch, "values")?;
        let values = matrix
            .values()
            .as_any()
            .downcast_ref::<Float32Array>()
            .filter(|data| data.null_count() == 0 && matrix.value_length() as usize == v.width)
            .ok_or_else(|| invalid("expected complete fixed-width f32 rows"))?
            .values();
        if tables {
            let labels = column::<Int64Array>(batch, "label")?.values();
            let split = column::<UInt8Array>(batch, "split")?.values();
            self.write_tables(v, ids, values, labels, split)
        } else {
            self.write_embeddings(v, ids, values)
        }
    }
}
