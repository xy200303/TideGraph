//! One bounded projection for local Arrow owners and streamed Flight pages.
use super::SbmFitResult;
use arrow_array::{Float64Array, RecordBatch};
use arrow_buffer::{BooleanBuffer, NullBuffer};
use arrow_schema::{DataType, Field, Schema};
use std::{ops::Range, sync::Arc};
use tg_core::{Error, Result};

impl SbmFitResult {
    /// Return a checked range of the packed group triangle. Buffers remain
    /// charged after the graph or the row-oriented result has been dropped.
    pub fn pair_batch(&self, rows: Range<usize>) -> Result<RecordBatch> {
        let pairs = self
            .pairs
            .get(rows)
            .ok_or_else(|| Error::InvalidArgument("SBM pair range out of bounds".into()))?;
        let budget = self._quota.budget();
        // The solver returns interleaved records. Reserve the column projection
        // while those records are still charged, including the validity bitmap.
        let n = pairs.len();
        let mut left = budget.allocate_output(n)?;
        let mut right = budget.allocate_output(n)?;
        let mut possible = budget.allocate_output(n)?;
        let mut observed = budget.allocate_output(n)?;
        let mut values = budget.allocate_output::<f64>(n)?;
        let mut valid = budget.allocate_output::<u8>(n.div_ceil(8))?;
        for (i, pair) in pairs.iter().enumerate() {
            left[i] = pair.left;
            right[i] = pair.right;
            possible[i] = pair.possible_dyads;
            observed[i] = pair.observed_edges;
            if let Some(p) = pair.probability {
                values[i] = p;
                valid[i / 8] |= 1 << (i % 8);
            }
        }
        let bits = valid.into_arrow().values().inner().clone();
        let probability = Float64Array::new(
            values.into_arrow().values().clone(),
            Some(NullBuffer::new(BooleanBuffer::new(bits, 0, n))),
        );
        Ok(RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("left", DataType::UInt32, false),
                Field::new("right", DataType::UInt32, false),
                Field::new("possible_dyads", DataType::UInt64, false),
                Field::new("observed_edges", DataType::UInt64, false),
                Field::new("probability", DataType::Float64, true),
            ])),
            vec![
                Arc::new(left.into_arrow()),
                Arc::new(right.into_arrow()),
                Arc::new(possible.into_arrow()),
                Arc::new(observed.into_arrow()),
                Arc::new(probability),
            ],
        )?)
    }
}
