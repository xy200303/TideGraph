//! Incremental dynamic CSR overlay (`DeltaOverlay`), temporal edge window slicing,
//! multi-column Apache Arrow property attachment & predicate filtering, and Arrow `RecordBatch`
//! graph ingestion.

use std::sync::Arc;

use ahash::{AHashMap, AHashSet};
use arrow_array::builder::{
    BooleanBuilder, Float32Builder, Float64Builder, Int8Builder, Int16Builder, Int32Builder,
    Int64Builder, LargeStringBuilder, StringBuilder, TimestampMicrosecondBuilder,
    TimestampMillisecondBuilder, TimestampNanosecondBuilder, TimestampSecondBuilder, UInt8Builder,
    UInt16Builder, UInt32Builder, UInt64Builder,
};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array,
    Int64Array, LargeStringArray, RecordBatch, StringArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema, TimeUnit};

use crate::error::{Error, Result};
use crate::graph::CsrGraph;

/// Typed column filter predicate evaluated against vertex or edge Arrow property tables.
#[derive(Debug, Clone, PartialEq)]
pub enum PropertyPredicate {
    /// Exact UTF-8 string equality (`column == value`).
    EqStr { column: String, value: String },
    /// UTF-8 string set membership (`column IN values`).
    InStrs { column: String, values: Vec<String> },
    /// Exact 64-bit integer equality (`column == value`).
    EqI64 { column: String, value: i64 },
    /// Inclusive 64-bit integer range (`min <= column <= max`).
    RangeI64 { column: String, min: i64, max: i64 },
    /// Inclusive 64-bit float range (`min <= column <= max`).
    RangeF64 { column: String, min: f64, max: f64 },
    /// Exact boolean match (`column == value`).
    EqBool { column: String, value: bool },
    /// Non-null check (`column IS NOT NULL`).
    NotNull { column: String },
}

impl PropertyPredicate {
    /// Construct `column == value` for a string column.
    pub fn eq_str(column: impl Into<String>, value: impl Into<String>) -> Self {
        Self::EqStr {
            column: column.into(),
            value: value.into(),
        }
    }

    /// Construct `column IN values` for a string column.
    pub fn in_strs<I, S>(column: impl Into<String>, values: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::InStrs {
            column: column.into(),
            values: values.into_iter().map(Into::into).collect(),
        }
    }

    /// Construct `column == value` for an integer column.
    pub fn eq_i64(column: impl Into<String>, value: i64) -> Self {
        Self::EqI64 {
            column: column.into(),
            value,
        }
    }

    /// Construct `min <= column <= max` for an integer or timestamp column.
    pub fn range_i64(column: impl Into<String>, min: i64, max: i64) -> Self {
        Self::RangeI64 {
            column: column.into(),
            min,
            max,
        }
    }

    /// Construct `min <= column <= max` for a floating-point or numeric column.
    pub fn range_f64(column: impl Into<String>, min: f64, max: f64) -> Self {
        Self::RangeF64 {
            column: column.into(),
            min,
            max,
        }
    }

    /// Construct `column == value` for a boolean column.
    pub fn eq_bool(column: impl Into<String>, value: bool) -> Self {
        Self::EqBool {
            column: column.into(),
            value,
        }
    }

    /// Construct `column IS NOT NULL`.
    pub fn not_null(column: impl Into<String>) -> Self {
        Self::NotNull {
            column: column.into(),
        }
    }

    /// Target column name referenced by this predicate.
    pub fn column_name(&self) -> &str {
        match self {
            Self::EqStr { column, .. }
            | Self::InStrs { column, .. }
            | Self::EqI64 { column, .. }
            | Self::RangeI64 { column, .. }
            | Self::RangeF64 { column, .. }
            | Self::EqBool { column, .. }
            | Self::NotNull { column } => column.as_str(),
        }
    }
}

/// Options controlling Arrow `RecordBatch` graph ingestion (`import_graph_arrow_batches`).
#[derive(Debug, Clone)]
pub struct ArrowEdgeOpts {
    /// Source endpoint column name (defaults to `"src"`).
    pub src_col: String,
    /// Destination endpoint column name (defaults to `"dst"`).
    pub dst_col: String,
    /// Optional edge weight column name (`None` assigns `1.0`).
    pub weight_col: Option<String>,
    /// Optional edge timestamp column name (`Int64` ms or Arrow `Timestamp`).
    pub timestamp_col: Option<String>,
    /// Whether edges are directed (`true` by default).
    pub directed: bool,
    /// Optional minimum vertex count hint (preserves trailing isolated vertices).
    pub num_nodes_hint: Option<usize>,
    /// Retain any non-endpoint/non-weight extra Arrow columns in `CsrGraph::edge_properties`.
    pub retain_extra_properties: bool,
}

impl Default for ArrowEdgeOpts {
    fn default() -> Self {
        Self {
            src_col: "src".to_string(),
            dst_col: "dst".to_string(),
            weight_col: None,
            timestamp_col: None,
            directed: true,
            num_nodes_hint: None,
            retain_extra_properties: true,
        }
    }
}

impl ArrowEdgeOpts {
    /// Construct default [`ArrowEdgeOpts`] (`src_col = "src"`, `dst_col = "dst"`, `directed = true`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Set source and destination column names.
    pub fn with_endpoints(
        mut self,
        src_col: impl Into<String>,
        dst_col: impl Into<String>,
    ) -> Self {
        self.src_col = src_col.into();
        self.dst_col = dst_col.into();
        self
    }

    /// Set optional weight column name.
    pub fn with_weight_col(mut self, col: Option<String>) -> Self {
        self.weight_col = col;
        self
    }

    /// Set optional timestamp column name.
    pub fn with_timestamp_col(mut self, col: Option<String>) -> Self {
        self.timestamp_col = col;
        self
    }

    /// Set graph directionality.
    pub fn with_directed(mut self, directed: bool) -> Self {
        self.directed = directed;
        self
    }

    /// Set explicit vertex count hint.
    pub fn with_num_nodes_hint(mut self, num_nodes: Option<usize>) -> Self {
        self.num_nodes_hint = num_nodes;
        self
    }

    /// Set whether extra columns are retained on `CsrGraph::edge_properties`.
    pub fn with_retain_extra_properties(mut self, retain: bool) -> Self {
        self.retain_extra_properties = retain;
        self
    }
}

/// Gather `row_indices` (or pad with nulls when `idx == usize::MAX`) from an Arrow [`ArrayRef`].
fn take_array_rows(col: &ArrayRef, row_indices: &[usize]) -> Result<ArrayRef> {
    let cap = row_indices.len();
    let max_len = col.len();
    let out: ArrayRef = match col.data_type() {
        DataType::Boolean => {
            let arr = col
                .as_any()
                .downcast_ref::<BooleanArray>()
                .ok_or_else(|| Error::Internal("BooleanArray downcast failed".into()))?;
            let mut b = BooleanBuilder::with_capacity(cap);
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::Int8 => {
            let arr = col
                .as_any()
                .downcast_ref::<Int8Array>()
                .ok_or_else(|| Error::Internal("Int8Array downcast failed".into()))?;
            let mut b = Int8Builder::with_capacity(cap);
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::Int16 => {
            let arr = col
                .as_any()
                .downcast_ref::<Int16Array>()
                .ok_or_else(|| Error::Internal("Int16Array downcast failed".into()))?;
            let mut b = Int16Builder::with_capacity(cap);
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::Int32 => {
            let arr = col
                .as_any()
                .downcast_ref::<Int32Array>()
                .ok_or_else(|| Error::Internal("Int32Array downcast failed".into()))?;
            let mut b = Int32Builder::with_capacity(cap);
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::Int64 => {
            let arr = col
                .as_any()
                .downcast_ref::<Int64Array>()
                .ok_or_else(|| Error::Internal("Int64Array downcast failed".into()))?;
            let mut b = Int64Builder::with_capacity(cap);
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::UInt8 => {
            let arr = col
                .as_any()
                .downcast_ref::<UInt8Array>()
                .ok_or_else(|| Error::Internal("UInt8Array downcast failed".into()))?;
            let mut b = UInt8Builder::with_capacity(cap);
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::UInt16 => {
            let arr = col
                .as_any()
                .downcast_ref::<UInt16Array>()
                .ok_or_else(|| Error::Internal("UInt16Array downcast failed".into()))?;
            let mut b = UInt16Builder::with_capacity(cap);
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::UInt32 => {
            let arr = col
                .as_any()
                .downcast_ref::<UInt32Array>()
                .ok_or_else(|| Error::Internal("UInt32Array downcast failed".into()))?;
            let mut b = UInt32Builder::with_capacity(cap);
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::UInt64 => {
            let arr = col
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| Error::Internal("UInt64Array downcast failed".into()))?;
            let mut b = UInt64Builder::with_capacity(cap);
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::Float32 => {
            let arr = col
                .as_any()
                .downcast_ref::<Float32Array>()
                .ok_or_else(|| Error::Internal("Float32Array downcast failed".into()))?;
            let mut b = Float32Builder::with_capacity(cap);
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::Float64 => {
            let arr = col
                .as_any()
                .downcast_ref::<Float64Array>()
                .ok_or_else(|| Error::Internal("Float64Array downcast failed".into()))?;
            let mut b = Float64Builder::with_capacity(cap);
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::Utf8 => {
            let arr = col
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| Error::Internal("StringArray downcast failed".into()))?;
            let mut b = StringBuilder::with_capacity(cap, cap * 8);
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::LargeUtf8 => {
            let arr = col
                .as_any()
                .downcast_ref::<LargeStringArray>()
                .ok_or_else(|| Error::Internal("LargeStringArray downcast failed".into()))?;
            let mut b = LargeStringBuilder::with_capacity(cap, cap * 8);
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::Timestamp(TimeUnit::Second, tz) => {
            let arr = col
                .as_any()
                .downcast_ref::<TimestampSecondArray>()
                .ok_or_else(|| Error::Internal("TimestampSecondArray downcast failed".into()))?;
            let mut b = TimestampSecondBuilder::with_capacity(cap).with_timezone_opt(tz.clone());
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::Timestamp(TimeUnit::Millisecond, tz) => {
            let arr = col
                .as_any()
                .downcast_ref::<TimestampMillisecondArray>()
                .ok_or_else(|| {
                    Error::Internal("TimestampMillisecondArray downcast failed".into())
                })?;
            let mut b =
                TimestampMillisecondBuilder::with_capacity(cap).with_timezone_opt(tz.clone());
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::Timestamp(TimeUnit::Microsecond, tz) => {
            let arr = col
                .as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .ok_or_else(|| {
                    Error::Internal("TimestampMicrosecondArray downcast failed".into())
                })?;
            let mut b =
                TimestampMicrosecondBuilder::with_capacity(cap).with_timezone_opt(tz.clone());
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => {
            let arr = col
                .as_any()
                .downcast_ref::<TimestampNanosecondArray>()
                .ok_or_else(|| {
                    Error::Internal("TimestampNanosecondArray downcast failed".into())
                })?;
            let mut b =
                TimestampNanosecondBuilder::with_capacity(cap).with_timezone_opt(tz.clone());
            for &idx in row_indices {
                if idx >= max_len || arr.is_null(idx) {
                    b.append_null();
                } else {
                    b.append_value(arr.value(idx));
                }
            }
            Arc::new(b.finish())
        }
        other => {
            return Err(Error::InvalidArgument(format!(
                "unsupported Arrow property column type {:?}",
                other
            )));
        }
    };
    Ok(out)
}

/// Gather `row_indices` from an Arrow [`RecordBatch`] (`idx >= batch.num_rows()` appends nulls).
pub fn take_record_batch_rows(batch: &RecordBatch, row_indices: &[usize]) -> Result<RecordBatch> {
    let mut cols = Vec::with_capacity(batch.num_columns());
    let mut fields = Vec::with_capacity(batch.num_columns());
    let has_oob = row_indices.iter().any(|&i| i >= batch.num_rows());
    let schema = batch.schema();
    for (col_idx, col) in batch.columns().iter().enumerate() {
        let arr = take_array_rows(col, row_indices)?;
        let orig_field = schema.field(col_idx);
        if has_oob && !orig_field.is_nullable() {
            fields.push(orig_field.clone().with_nullable(true));
        } else {
            fields.push(orig_field.clone());
        }
        cols.push(arr);
    }
    let out_schema = Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()));
    Ok(RecordBatch::try_new(out_schema, cols)?)
}

/// Vertically concatenate multiple Arrow [`RecordBatch`]es sharing the same schema.
pub fn concat_record_batches(batches: &[RecordBatch]) -> Result<Option<RecordBatch>> {
    if batches.is_empty() {
        return Ok(None);
    }
    if batches.len() == 1 {
        return Ok(Some(batches[0].clone()));
    }
    let schema = batches[0].schema();
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    let mut cols = Vec::with_capacity(schema.fields().len());

    for col_idx in 0..schema.fields().len() {
        let expected_type = schema.field(col_idx).data_type();
        for b in &batches[1..] {
            if b.num_columns() != schema.fields().len()
                || b.schema().field(col_idx).data_type() != expected_type
            {
                return Err(Error::InvalidArgument(
                    "Arrow RecordBatch stream has inconsistent column schemas across chunks".into(),
                ));
            }
        }
        let col_arr = concat_single_column(batches, col_idx, total_rows, expected_type)?;
        cols.push(col_arr);
    }
    Ok(Some(RecordBatch::try_new(schema, cols)?))
}

fn concat_single_column(
    batches: &[RecordBatch],
    col_idx: usize,
    cap: usize,
    dtype: &DataType,
) -> Result<ArrayRef> {
    macro_rules! concat_prim {
        ($arr_ty:ty, $builder_ty:ty) => {{
            let mut builder = <$builder_ty>::with_capacity(cap);
            for batch in batches {
                let arr = batch
                    .column(col_idx)
                    .as_any()
                    .downcast_ref::<$arr_ty>()
                    .ok_or_else(|| Error::Internal("Arrow column downcast failed".into()))?;
                for r in 0..arr.len() {
                    if arr.is_null(r) {
                        builder.append_null();
                    } else {
                        builder.append_value(arr.value(r));
                    }
                }
            }
            Ok(Arc::new(builder.finish()) as ArrayRef)
        }};
    }

    match dtype {
        DataType::Boolean => concat_prim!(BooleanArray, BooleanBuilder),
        DataType::Int8 => concat_prim!(Int8Array, Int8Builder),
        DataType::Int16 => concat_prim!(Int16Array, Int16Builder),
        DataType::Int32 => concat_prim!(Int32Array, Int32Builder),
        DataType::Int64 => concat_prim!(Int64Array, Int64Builder),
        DataType::UInt8 => concat_prim!(UInt8Array, UInt8Builder),
        DataType::UInt16 => concat_prim!(UInt16Array, UInt16Builder),
        DataType::UInt32 => concat_prim!(UInt32Array, UInt32Builder),
        DataType::UInt64 => concat_prim!(UInt64Array, UInt64Builder),
        DataType::Float32 => concat_prim!(Float32Array, Float32Builder),
        DataType::Float64 => concat_prim!(Float64Array, Float64Builder),
        DataType::Utf8 => {
            let mut builder = StringBuilder::with_capacity(cap, cap * 8);
            for batch in batches {
                let arr = batch
                    .column(col_idx)
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| Error::Internal("StringArray downcast failed".into()))?;
                for r in 0..arr.len() {
                    if arr.is_null(r) {
                        builder.append_null();
                    } else {
                        builder.append_value(arr.value(r));
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::LargeUtf8 => {
            let mut builder = LargeStringBuilder::with_capacity(cap, cap * 8);
            for batch in batches {
                let arr = batch
                    .column(col_idx)
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .ok_or_else(|| Error::Internal("LargeStringArray downcast failed".into()))?;
                for r in 0..arr.len() {
                    if arr.is_null(r) {
                        builder.append_null();
                    } else {
                        builder.append_value(arr.value(r));
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::Timestamp(TimeUnit::Second, tz) => {
            let mut builder =
                TimestampSecondBuilder::with_capacity(cap).with_timezone_opt(tz.clone());
            for batch in batches {
                let arr = batch
                    .column(col_idx)
                    .as_any()
                    .downcast_ref::<TimestampSecondArray>()
                    .ok_or_else(|| {
                        Error::Internal("TimestampSecondArray downcast failed".into())
                    })?;
                for r in 0..arr.len() {
                    if arr.is_null(r) {
                        builder.append_null();
                    } else {
                        builder.append_value(arr.value(r));
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::Timestamp(TimeUnit::Millisecond, tz) => {
            let mut builder =
                TimestampMillisecondBuilder::with_capacity(cap).with_timezone_opt(tz.clone());
            for batch in batches {
                let arr = batch
                    .column(col_idx)
                    .as_any()
                    .downcast_ref::<TimestampMillisecondArray>()
                    .ok_or_else(|| {
                        Error::Internal("TimestampMillisecondArray downcast failed".into())
                    })?;
                for r in 0..arr.len() {
                    if arr.is_null(r) {
                        builder.append_null();
                    } else {
                        builder.append_value(arr.value(r));
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::Timestamp(TimeUnit::Microsecond, tz) => {
            let mut builder =
                TimestampMicrosecondBuilder::with_capacity(cap).with_timezone_opt(tz.clone());
            for batch in batches {
                let arr = batch
                    .column(col_idx)
                    .as_any()
                    .downcast_ref::<TimestampMicrosecondArray>()
                    .ok_or_else(|| {
                        Error::Internal("TimestampMicrosecondArray downcast failed".into())
                    })?;
                for r in 0..arr.len() {
                    if arr.is_null(r) {
                        builder.append_null();
                    } else {
                        builder.append_value(arr.value(r));
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        DataType::Timestamp(TimeUnit::Nanosecond, tz) => {
            let mut builder =
                TimestampNanosecondBuilder::with_capacity(cap).with_timezone_opt(tz.clone());
            for batch in batches {
                let arr = batch
                    .column(col_idx)
                    .as_any()
                    .downcast_ref::<TimestampNanosecondArray>()
                    .ok_or_else(|| {
                        Error::Internal("TimestampNanosecondArray downcast failed".into())
                    })?;
                for r in 0..arr.len() {
                    if arr.is_null(r) {
                        builder.append_null();
                    } else {
                        builder.append_value(arr.value(r));
                    }
                }
            }
            Ok(Arc::new(builder.finish()))
        }
        other => Err(Error::InvalidArgument(format!(
            "unsupported Arrow column type {:?} in stream concatenation",
            other
        ))),
    }
}

fn read_i64_at(col: &ArrayRef, row: usize, col_name: &str) -> Result<Option<i64>> {
    if col.is_null(row) {
        return Ok(None);
    }
    let v = match col.data_type() {
        DataType::Int8 => col
            .as_any()
            .downcast_ref::<Int8Array>()
            .ok_or_else(|| Error::Internal("Int8Array".into()))?
            .value(row) as i64,
        DataType::Int16 => col
            .as_any()
            .downcast_ref::<Int16Array>()
            .ok_or_else(|| Error::Internal("Int16Array".into()))?
            .value(row) as i64,
        DataType::Int32 => col
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or_else(|| Error::Internal("Int32Array".into()))?
            .value(row) as i64,
        DataType::Int64 => col
            .as_any()
            .downcast_ref::<Int64Array>()
            .ok_or_else(|| Error::Internal("Int64Array".into()))?
            .value(row),
        DataType::UInt8 => col
            .as_any()
            .downcast_ref::<UInt8Array>()
            .ok_or_else(|| Error::Internal("UInt8Array".into()))?
            .value(row) as i64,
        DataType::UInt16 => col
            .as_any()
            .downcast_ref::<UInt16Array>()
            .ok_or_else(|| Error::Internal("UInt16Array".into()))?
            .value(row) as i64,
        DataType::UInt32 => col
            .as_any()
            .downcast_ref::<UInt32Array>()
            .ok_or_else(|| Error::Internal("UInt32Array".into()))?
            .value(row) as i64,
        DataType::UInt64 => {
            let raw = col
                .as_any()
                .downcast_ref::<UInt64Array>()
                .ok_or_else(|| Error::Internal("UInt64Array".into()))?
                .value(row);
            i64::try_from(raw).map_err(|_| {
                Error::InvalidArgument(format!("column '{}' value {} overflows i64", col_name, raw))
            })?
        }
        DataType::Timestamp(TimeUnit::Second, _) => col
            .as_any()
            .downcast_ref::<TimestampSecondArray>()
            .ok_or_else(|| Error::Internal("TimestampSecondArray".into()))?
            .value(row)
            .saturating_mul(1_000),
        DataType::Timestamp(TimeUnit::Millisecond, _) => col
            .as_any()
            .downcast_ref::<TimestampMillisecondArray>()
            .ok_or_else(|| Error::Internal("TimestampMillisecondArray".into()))?
            .value(row),
        DataType::Timestamp(TimeUnit::Microsecond, _) => {
            col.as_any()
                .downcast_ref::<TimestampMicrosecondArray>()
                .ok_or_else(|| Error::Internal("TimestampMicrosecondArray".into()))?
                .value(row)
                / 1_000
        }
        DataType::Timestamp(TimeUnit::Nanosecond, _) => {
            col.as_any()
                .downcast_ref::<TimestampNanosecondArray>()
                .ok_or_else(|| Error::Internal("TimestampNanosecondArray".into()))?
                .value(row)
                / 1_000_000
        }
        other => {
            return Err(Error::InvalidArgument(format!(
                "column '{}' has type {:?}, expected integer or timestamp",
                col_name, other
            )));
        }
    };
    Ok(Some(v))
}

fn read_f64_at(col: &ArrayRef, row: usize, col_name: &str) -> Result<Option<f64>> {
    if col.is_null(row) {
        return Ok(None);
    }
    let v = match col.data_type() {
        DataType::Float32 => col
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| Error::Internal("Float32Array".into()))?
            .value(row) as f64,
        DataType::Float64 => col
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or_else(|| Error::Internal("Float64Array".into()))?
            .value(row),
        _ => match read_i64_at(col, row, col_name)? {
            Some(iv) => iv as f64,
            None => return Ok(None),
        },
    };
    Ok(Some(v))
}

fn read_str_at<'a>(col: &'a ArrayRef, row: usize, col_name: &str) -> Result<Option<&'a str>> {
    if col.is_null(row) {
        return Ok(None);
    }
    match col.data_type() {
        DataType::Utf8 => Ok(Some(
            col.as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| Error::Internal("StringArray".into()))?
                .value(row),
        )),
        DataType::LargeUtf8 => Ok(Some(
            col.as_any()
                .downcast_ref::<LargeStringArray>()
                .ok_or_else(|| Error::Internal("LargeStringArray".into()))?
                .value(row),
        )),
        other => Err(Error::InvalidArgument(format!(
            "column '{}' has type {:?}, expected Utf8 or LargeUtf8 string",
            col_name, other
        ))),
    }
}

/// Evaluate a single [`PropertyPredicate`] against an Arrow [`ArrayRef`], AND-ing into `mask`.
pub fn apply_predicate_to_array(
    col: &ArrayRef,
    pred: &PropertyPredicate,
    mask: &mut [bool],
) -> Result<()> {
    if col.len() != mask.len() {
        return Err(Error::InvalidArgument(format!(
            "property column '{}' length {} != entity count {}",
            pred.column_name(),
            col.len(),
            mask.len()
        )));
    }
    let name = pred.column_name();
    match pred {
        PropertyPredicate::NotNull { .. } => {
            for (row, keep) in mask.iter_mut().enumerate() {
                if *keep && col.is_null(row) {
                    *keep = false;
                }
            }
        }
        PropertyPredicate::EqBool { value, .. } => {
            let arr = col.as_any().downcast_ref::<BooleanArray>().ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "column '{}' has type {:?}, expected Boolean",
                    name,
                    col.data_type()
                ))
            })?;
            for (row, keep) in mask.iter_mut().enumerate() {
                if *keep && (arr.is_null(row) || arr.value(row) != *value) {
                    *keep = false;
                }
            }
        }
        PropertyPredicate::EqStr { value, .. } => {
            for (row, keep) in mask.iter_mut().enumerate() {
                if *keep {
                    let matched = read_str_at(col, row, name)?.is_some_and(|s| s == value);
                    if !matched {
                        *keep = false;
                    }
                }
            }
        }
        PropertyPredicate::InStrs { values, .. } => {
            let allowed: AHashSet<&str> = values.iter().map(String::as_str).collect();
            for (row, keep) in mask.iter_mut().enumerate() {
                if *keep {
                    let matched = read_str_at(col, row, name)?.is_some_and(|s| allowed.contains(s));
                    if !matched {
                        *keep = false;
                    }
                }
            }
        }
        PropertyPredicate::EqI64 { value, .. } => {
            for (row, keep) in mask.iter_mut().enumerate() {
                if *keep {
                    let matched = read_i64_at(col, row, name)?.is_some_and(|v| v == *value);
                    if !matched {
                        *keep = false;
                    }
                }
            }
        }
        PropertyPredicate::RangeI64 { min, max, .. } => {
            if min > max {
                return Err(Error::InvalidArgument(format!(
                    "RangeI64 on '{}': min ({}) > max ({})",
                    name, min, max
                )));
            }
            for (row, keep) in mask.iter_mut().enumerate() {
                if *keep {
                    let matched =
                        read_i64_at(col, row, name)?.is_some_and(|v| v >= *min && v <= *max);
                    if !matched {
                        *keep = false;
                    }
                }
            }
        }
        PropertyPredicate::RangeF64 { min, max, .. } => {
            if min > max || min.is_nan() || max.is_nan() {
                return Err(Error::InvalidArgument(format!(
                    "RangeF64 on '{}': invalid range [{}..={}]",
                    name, min, max
                )));
            }
            for (row, keep) in mask.iter_mut().enumerate() {
                if *keep {
                    let matched =
                        read_f64_at(col, row, name)?.is_some_and(|v| v >= *min && v <= *max);
                    if !matched {
                        *keep = false;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Import a [`CsrGraph`] directly from in-memory Apache Arrow [`RecordBatch`]es.
///
/// Supports both integer (`UInt32`/`Int32`/`Int64`/`UInt64`) and string (`Utf8`/`LargeUtf8`)
/// vertex IDs, optional `weight_col`, optional `timestamp_col` (converted to epoch milliseconds),
/// and preserves all extra Arrow columns on `CsrGraph::edge_properties` aligned to CSR edge order.
pub fn import_graph_arrow_batches(
    batches: &[RecordBatch],
    opts: &ArrowEdgeOpts,
) -> Result<CsrGraph> {
    if opts.src_col == opts.dst_col {
        return Err(Error::InvalidArgument(format!(
            "src_col and dst_col must be distinct ('{}')",
            opts.src_col
        )));
    }
    let Some(merged) = concat_record_batches(batches)? else {
        return CsrGraph::new_with_direction(
            opts.num_nodes_hint.unwrap_or(0),
            vec![0; opts.num_nodes_hint.unwrap_or(0) + 1],
            Vec::new(),
            Vec::new(),
            opts.directed,
        );
    };

    let schema = merged.schema();
    let src_idx = schema.index_of(&opts.src_col).map_err(|_| {
        Error::InvalidArgument(format!(
            "missing src_col '{}' in Arrow schema",
            opts.src_col
        ))
    })?;
    let dst_idx = schema.index_of(&opts.dst_col).map_err(|_| {
        Error::InvalidArgument(format!(
            "missing dst_col '{}' in Arrow schema",
            opts.dst_col
        ))
    })?;
    let weight_idx = match opts.weight_col.as_deref() {
        Some(wname) => Some(schema.index_of(wname).map_err(|_| {
            Error::InvalidArgument(format!("missing weight_col '{}' in Arrow schema", wname))
        })?),
        None => None,
    };
    let ts_idx = match opts.timestamp_col.as_deref() {
        Some(tname) => Some(schema.index_of(tname).map_err(|_| {
            Error::InvalidArgument(format!("missing timestamp_col '{}' in Arrow schema", tname))
        })?),
        None => None,
    };

    let num_rows = merged.num_rows();
    let src_col = merged.column(src_idx);
    let dst_col = merged.column(dst_idx);

    let endpoints_are_strings = matches!(src_col.data_type(), DataType::Utf8 | DataType::LargeUtf8)
        || matches!(dst_col.data_type(), DataType::Utf8 | DataType::LargeUtf8);

    let mut node_names: Option<Vec<String>> = None;
    let mut raw_u = Vec::with_capacity(num_rows);
    let mut raw_v = Vec::with_capacity(num_rows);

    if endpoints_are_strings {
        let mut map: AHashMap<String, u32> = AHashMap::new();
        let mut names: Vec<String> = Vec::new();
        let mut intern = |s: &str| -> u32 {
            if let Some(&id) = map.get(s) {
                id
            } else {
                let id = names.len() as u32;
                names.push(s.to_string());
                map.insert(s.to_string(), id);
                id
            }
        };
        for r in 0..num_rows {
            let s_str = read_str_at(src_col, r, &opts.src_col)?.ok_or_else(|| {
                Error::InvalidArgument(format!("null source vertex at Arrow row {}", r))
            })?;
            let d_str = read_str_at(dst_col, r, &opts.dst_col)?.ok_or_else(|| {
                Error::InvalidArgument(format!("null destination vertex at Arrow row {}", r))
            })?;
            raw_u.push(intern(s_str));
            raw_v.push(intern(d_str));
        }
        node_names = Some(names);
    } else {
        for r in 0..num_rows {
            let su = read_i64_at(src_col, r, &opts.src_col)?.ok_or_else(|| {
                Error::InvalidArgument(format!("null source vertex at Arrow row {}", r))
            })?;
            let dv = read_i64_at(dst_col, r, &opts.dst_col)?.ok_or_else(|| {
                Error::InvalidArgument(format!("null destination vertex at Arrow row {}", r))
            })?;
            let u = u32::try_from(su).map_err(|_| {
                Error::InvalidArgument(format!(
                    "source vertex ID {} out of u32 range at row {}",
                    su, r
                ))
            })?;
            let v = u32::try_from(dv).map_err(|_| {
                Error::InvalidArgument(format!(
                    "destination vertex ID {} out of u32 range at row {}",
                    dv, r
                ))
            })?;
            raw_u.push(u);
            raw_v.push(v);
        }
    }

    let mut raw_w = Vec::with_capacity(num_rows);
    if let Some(wi) = weight_idx {
        let wcol = merged.column(wi);
        let wname = opts.weight_col.as_deref().unwrap_or("weight");
        for r in 0..num_rows {
            let wf = read_f64_at(wcol, r, wname)?.unwrap_or(1.0) as f32;
            raw_w.push(wf);
        }
    } else {
        raw_w.resize(num_rows, 1.0_f32);
    }

    let raw_ts: Option<Vec<i64>> = if let Some(ti) = ts_idx {
        let tcol = merged.column(ti);
        let tname = opts.timestamp_col.as_deref().unwrap_or("timestamp_ms");
        let mut ts_vec = Vec::with_capacity(num_rows);
        for r in 0..num_rows {
            let tv = read_i64_at(tcol, r, tname)?.ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "null timestamp in column '{}' at Arrow row {}",
                    tname, r
                ))
            })?;
            ts_vec.push(tv);
        }
        Some(ts_vec)
    } else {
        None
    };

    // Determine extra edge property columns.
    let mut extra_col_indices = Vec::new();
    if opts.retain_extra_properties {
        for idx in 0..merged.num_columns() {
            if idx != src_idx && idx != dst_idx && Some(idx) != weight_idx {
                extra_col_indices.push(idx);
            }
        }
    }

    // Build CSR while tracking each CSR entry's original Arrow row index so extra properties & timestamps
    // stay 1-to-1 aligned with `indices` and `weights`.
    let mut max_id: Option<u32> = None;
    for (&u, &v) in raw_u.iter().zip(raw_v.iter()) {
        let m = u.max(v);
        max_id = Some(max_id.map_or(m, |cur| cur.max(m)));
    }
    let inferred_nodes = node_names
        .as_ref()
        .map_or_else(|| max_id.map_or(0_usize, |m| (m as usize) + 1), Vec::len);
    let num_nodes = match opts.num_nodes_hint {
        Some(hint) => {
            if hint < inferred_nodes {
                return Err(Error::InvalidArgument(format!(
                    "num_nodes_hint {} is smaller than inferred vertex count {}",
                    hint, inferred_nodes
                )));
            }
            if let Some(ref mut names) = node_names {
                while names.len() < hint {
                    names.push(names.len().to_string());
                }
            }
            hint
        }
        None => inferred_nodes,
    };

    let extra_input_batch = if !extra_col_indices.is_empty() {
        let fields: Vec<Field> = extra_col_indices
            .iter()
            .map(|&i| schema.field(i).clone())
            .collect();
        let cols: Vec<ArrayRef> = extra_col_indices
            .iter()
            .map(|&i| Arc::clone(merged.column(i)))
            .collect();
        Some(RecordBatch::try_new(Arc::new(Schema::new(fields)), cols)?)
    } else {
        None
    };

    if num_nodes == 0 {
        let mut g =
            CsrGraph::new_with_direction(0, vec![0], Vec::new(), Vec::new(), opts.directed)?;
        if raw_ts.is_some() {
            g = g.with_timestamps_ms(Some(Vec::new()))?;
        }
        if let Some(ref eb) = extra_input_batch {
            g = g.with_edge_properties(Some(take_record_batch_rows(eb, &[])?))?;
        }
        return Ok(g);
    }

    let mut row_counts = vec![0_usize; num_nodes];
    for r in 0..num_rows {
        let u = raw_u[r] as usize;
        let v = raw_v[r] as usize;
        row_counts[u] += 1;
        if !opts.directed && u != v {
            row_counts[v] += 1;
        }
    }

    let mut indptr = Vec::with_capacity(num_nodes + 1);
    indptr.push(0_i64);
    let mut total_edges = 0_usize;
    for &c in &row_counts {
        total_edges += c;
        indptr.push(total_edges as i64);
    }

    let mut write_pos: Vec<usize> = indptr[..num_nodes]
        .iter()
        .map(|&off| off as usize)
        .collect();
    // `(dst, weight, input_row_idx)`
    let mut triples = vec![(0_u32, 0.0_f32, 0_usize); total_edges];
    for r in 0..num_rows {
        let u = raw_u[r];
        let v = raw_v[r];
        let w = raw_w[r];
        let pu = write_pos[u as usize];
        triples[pu] = (v, w, r);
        write_pos[u as usize] = pu + 1;
        if !opts.directed && u != v {
            let pv = write_pos[v as usize];
            triples[pv] = (u, w, r);
            write_pos[v as usize] = pv + 1;
        }
    }

    for u in 0..num_nodes {
        let s = indptr[u] as usize;
        let e = indptr[u + 1] as usize;
        if e - s > 1 {
            triples[s..e].sort_unstable_by_key(|a| (a.0, a.2));
        }
    }

    let mut indices = Vec::with_capacity(total_edges);
    let mut weights = Vec::with_capacity(total_edges);
    let mut perm = Vec::with_capacity(if raw_ts.is_some() || extra_input_batch.is_some() {
        total_edges
    } else {
        0
    });
    let track_perm = raw_ts.is_some() || extra_input_batch.is_some();
    for (dst, w, orig_row) in triples {
        indices.push(dst);
        weights.push(w);
        if track_perm {
            perm.push(orig_row);
        }
    }

    let mut graph =
        CsrGraph::new_with_direction(num_nodes, indptr, indices, weights, opts.directed)?
            .with_node_names(node_names)?;

    if let Some(ref ts_in) = raw_ts {
        let sorted_ts: Vec<i64> = perm.iter().map(|&r| ts_in[r]).collect();
        graph = graph.with_timestamps_ms(Some(sorted_ts))?;
    }
    if let Some(ref eb) = extra_input_batch {
        let sorted_props = take_record_batch_rows(eb, &perm)?;
        graph = graph.with_edge_properties(Some(sorted_props))?;
    }
    Ok(graph)
}

// ============================================================================
// INCREMENTAL DYNAMIC GRAPH OVERLAY (`DeltaOverlay`)
// ============================================================================

/// Lightweight incremental mutation buffer (`upserts` + `tombstones`) layered over an immutable
/// base [`CsrGraph`].
///
/// - Single-edge / small-batch insertions and deletions run in $O(1)$ per edge without rebuilding
///   the base CSR.
/// - Point and neighborhood queries (`has_edge`, `edge_weight`, `neighbors`, `out_degree`) merge
///   the base CSR row with the vertex's delta entries in $O(\log d_{\text{base}} + d_{\text{delta}})$.
/// - Compaction ([`DeltaOverlay::compact_with_base`]) performs a linear two-pointer sorted merge
///   across `0..effective_num_nodes` in $O(N + |E_{\text{base}}| + |E_{\text{delta}}| \log d_{\text{delta}})$
///   without re-sorting the base CSR.
#[derive(Debug, Clone, Default)]
pub struct DeltaOverlay {
    /// Per-source map of `dst -> (weight, optional_timestamp_ms)`.
    upserts: AHashMap<u32, AHashMap<u32, (f32, Option<i64>)>>,
    /// Per-source set of deleted `dst` endpoints.
    tombstones: AHashMap<u32, AHashSet<u32>>,
    /// High-water vertex count (`max_id + 1`) seen across inserted endpoints.
    min_num_nodes: usize,
    /// Total pending edge entries across `upserts` and `tombstones`.
    pending_entries: usize,
    /// Whether any inserted edge carried an explicit timestamp.
    has_timestamps: bool,
}

impl DeltaOverlay {
    /// Create an empty [`DeltaOverlay`].
    pub fn new() -> Self {
        Self::default()
    }

    /// True when no uncompacted insertions or deletions are buffered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pending_entries == 0 && self.min_num_nodes == 0
    }

    /// Total number of buffered delta upsert and tombstone entries.
    #[inline]
    pub fn pending_entries(&self) -> usize {
        self.pending_entries
    }

    /// Clear all buffered mutations.
    pub fn clear(&mut self) {
        self.upserts.clear();
        self.tombstones.clear();
        self.min_num_nodes = 0;
        self.pending_entries = 0;
        self.has_timestamps = false;
    }

    #[inline]
    fn upsert_directed_one(&mut self, src: u32, dst: u32, weight: f32, ts_ms: Option<i64>) {
        let req_nodes = (src.max(dst) as usize) + 1;
        if req_nodes > self.min_num_nodes {
            self.min_num_nodes = req_nodes;
        }
        if ts_ms.is_some() {
            self.has_timestamps = true;
        }
        if let Some(tset) = self.tombstones.get_mut(&src) {
            if tset.remove(&dst) {
                self.pending_entries = self.pending_entries.saturating_sub(1);
            }
        }
        let prev = self
            .upserts
            .entry(src)
            .or_default()
            .insert(dst, (weight, ts_ms));
        if prev.is_none() {
            self.pending_entries += 1;
        }
    }

    #[inline]
    fn remove_directed_one(&mut self, src: u32, dst: u32) {
        if let Some(umap) = self.upserts.get_mut(&src) {
            if umap.remove(&dst).is_some() {
                self.pending_entries = self.pending_entries.saturating_sub(1);
            }
        }
        if self.tombstones.entry(src).or_default().insert(dst) {
            self.pending_entries += 1;
        }
    }

    /// Insert or overwrite weighted edges `(src, dst, weight)` in $O(1)$ per edge.
    pub fn add_edges(&mut self, edges: &[(u32, u32, f32)], directed: bool) -> Result<()> {
        for &(u, v, w) in edges {
            if !w.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "non-finite edge weight {} on ({}, {})",
                    w, u, v
                )));
            }
            self.upsert_directed_one(u, v, w, None);
            if !directed && u != v {
                self.upsert_directed_one(v, u, w, None);
            }
        }
        Ok(())
    }

    /// Insert or overwrite timestamped edges `(src, dst, weight, timestamp_ms)` in $O(1)$ per edge.
    pub fn add_temporal_edges(
        &mut self,
        edges: &[(u32, u32, f32, i64)],
        directed: bool,
    ) -> Result<()> {
        for &(u, v, w, ts) in edges {
            if !w.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "non-finite edge weight {} on ({}, {})",
                    w, u, v
                )));
            }
            self.upsert_directed_one(u, v, w, Some(ts));
            if !directed && u != v {
                self.upsert_directed_one(v, u, w, Some(ts));
            }
        }
        Ok(())
    }

    /// Delete edges `(src, dst)` via tombstone marking in $O(1)$ per edge.
    pub fn remove_edges(&mut self, pairs: &[(u32, u32)], directed: bool) {
        for &(u, v) in pairs {
            self.remove_directed_one(u, v);
            if !directed && u != v {
                self.remove_directed_one(v, u);
            }
        }
    }

    /// Effective vertex count combining `base` and any newly introduced vertex IDs.
    #[inline]
    pub fn effective_num_nodes(&self, base: &CsrGraph) -> usize {
        base.num_nodes.max(self.min_num_nodes)
    }

    /// Exact stored CSR edge count accounting for base edges, delta upserts, and tombstones.
    pub fn effective_num_edges(&self, base: &CsrGraph) -> usize {
        if self.is_empty() {
            return base.num_edges();
        }
        let mut total = base.num_edges();
        for (&u, tset) in &self.tombstones {
            let u_idx = u as usize;
            if u_idx < base.num_nodes {
                for &v in tset {
                    if (v as usize) < base.num_nodes
                        && base.has_edge(u_idx, v as usize).unwrap_or(false)
                    {
                        total = total.saturating_sub(1);
                    }
                }
            }
        }
        for (&u, umap) in &self.upserts {
            let u_idx = u as usize;
            for &v in umap.keys() {
                let existed_in_base = u_idx < base.num_nodes
                    && (v as usize) < base.num_nodes
                    && base.has_edge(u_idx, v as usize).unwrap_or(false);
                if !existed_in_base {
                    total += 1;
                }
            }
        }
        total
    }

    /// Query `(src, dst)` edge weight in $O(\log d_{\text{base}})$ without compacting `base`.
    pub fn edge_weight(&self, base: &CsrGraph, src: usize, dst: usize) -> Result<Option<f32>> {
        let n = self.effective_num_nodes(base);
        if src >= n || dst >= n {
            return Err(Error::InvalidArgument(format!(
                "vertex ({}, {}) out of bounds for num_nodes {}",
                src, dst, n
            )));
        }
        let u = src as u32;
        let v = dst as u32;
        if let Some(umap) = self.upserts.get(&u) {
            if let Some(&(w, _)) = umap.get(&v) {
                return Ok(Some(w));
            }
        }
        if let Some(tset) = self.tombstones.get(&u) {
            if tset.contains(&v) {
                return Ok(None);
            }
        }
        if src < base.num_nodes && dst < base.num_nodes {
            return base.edge_weight(src, dst);
        }
        Ok(None)
    }

    /// Query `(src, dst)` edge timestamp in milliseconds without compacting `base`.
    pub fn edge_timestamp_ms(
        &self,
        base: &CsrGraph,
        src: usize,
        dst: usize,
    ) -> Result<Option<i64>> {
        let n = self.effective_num_nodes(base);
        if src >= n || dst >= n {
            return Err(Error::InvalidArgument(format!(
                "vertex ({}, {}) out of bounds for num_nodes {}",
                src, dst, n
            )));
        }
        let u = src as u32;
        let v = dst as u32;
        if let Some(umap) = self.upserts.get(&u) {
            if let Some(&(_, ts)) = umap.get(&v) {
                return Ok(ts);
            }
        }
        if let Some(tset) = self.tombstones.get(&u) {
            if tset.contains(&v) {
                return Ok(None);
            }
        }
        if src < base.num_nodes && dst < base.num_nodes {
            return base.edge_timestamp_ms(src, dst);
        }
        Ok(None)
    }

    /// Return merged, destination-sorted `(neighbors, weights)` for `node_id` without compacting `base`.
    pub fn neighbors(&self, base: &CsrGraph, node_id: usize) -> Result<(Vec<u32>, Vec<f32>)> {
        let n = self.effective_num_nodes(base);
        if node_id >= n {
            return Err(Error::InvalidArgument(format!(
                "node_id {} >= num_nodes {}",
                node_id, n
            )));
        }
        let u = node_id as u32;
        let tset = self.tombstones.get(&u);
        let umap = self.upserts.get(&u);

        let (base_idx, base_w) = if node_id < base.num_nodes {
            base.neighbors(node_id)?
        } else {
            (&[][..], &[][..])
        };

        if tset.is_none_or(|s| s.is_empty()) && umap.is_none_or(|m| m.is_empty()) {
            return Ok((base_idx.to_vec(), base_w.to_vec()));
        }

        let mut delta_sorted: Vec<(u32, f32)> = umap
            .map(|m| m.iter().map(|(&v, &(w, _))| (v, w)).collect())
            .unwrap_or_default();
        delta_sorted.sort_unstable_by_key(|&(v, _)| v);

        let mut out_idx = Vec::with_capacity(base_idx.len() + delta_sorted.len());
        let mut out_w = Vec::with_capacity(base_idx.len() + delta_sorted.len());

        let mut i = 0_usize;
        let mut j = 0_usize;
        while i < base_idx.len() || j < delta_sorted.len() {
            if i < base_idx.len() {
                let bv = base_idx[i];
                // Deduplicate or skip base entries removed by tombstones or superseded by upserts.
                if tset.is_some_and(|s| s.contains(&bv))
                    || umap.is_some_and(|m| m.contains_key(&bv))
                {
                    i += 1;
                    continue;
                }
                if j < delta_sorted.len() && delta_sorted[j].0 < bv {
                    out_idx.push(delta_sorted[j].0);
                    out_w.push(delta_sorted[j].1);
                    j += 1;
                } else {
                    out_idx.push(bv);
                    out_w.push(base_w[i]);
                    i += 1;
                }
            } else {
                out_idx.push(delta_sorted[j].0);
                out_w.push(delta_sorted[j].1);
                j += 1;
            }
        }
        Ok((out_idx, out_w))
    }

    /// Out-degree of `node_id` reflecting uncompacted delta insertions and deletions.
    pub fn out_degree(&self, base: &CsrGraph, node_id: usize) -> Result<u32> {
        let (nbrs, _) = self.neighbors(base, node_id)?;
        Ok(nbrs.len() as u32)
    }

    /// Merge `base` and `self` into a fresh row-sorted [`CsrGraph`] in one linear two-pointer scan.
    pub fn compact_with_base(&self, base: &CsrGraph) -> Result<CsrGraph> {
        if self.is_empty() {
            return Ok(base.clone());
        }
        let n = self.effective_num_nodes(base);
        let keep_ts = base.timestamps_ms.is_some() || self.has_timestamps;
        let keep_edge_props = base.edge_properties.is_some();

        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0_i64);
        let est_edges = base.num_edges() + self.pending_entries;
        let mut indices = Vec::with_capacity(est_edges);
        let mut weights = Vec::with_capacity(est_edges);
        let mut timestamps = if keep_ts {
            Some(Vec::with_capacity(est_edges))
        } else {
            None
        };
        let mut edge_prop_gather = if keep_edge_props {
            Some(Vec::with_capacity(est_edges))
        } else {
            None
        };

        let mut delta_buf: Vec<(u32, f32, Option<i64>)> = Vec::new();

        for u_idx in 0..n {
            let u = u_idx as u32;
            let tset = self.tombstones.get(&u);
            let umap = self.upserts.get(&u);

            let (b_start, b_end) = if u_idx < base.num_nodes {
                (base.indptr[u_idx] as usize, base.indptr[u_idx + 1] as usize)
            } else {
                (0, 0)
            };

            if tset.is_none_or(|s| s.is_empty()) && umap.is_none_or(|m| m.is_empty()) {
                indices.extend_from_slice(&base.indices[b_start..b_end]);
                weights.extend_from_slice(&base.weights[b_start..b_end]);
                if let Some(ref mut ts_out) = timestamps {
                    if let Some(ref b_ts) = base.timestamps_ms {
                        ts_out.extend_from_slice(&b_ts[b_start..b_end]);
                    } else {
                        ts_out.resize(ts_out.len() + (b_end - b_start), 0_i64);
                    }
                }
                if let Some(ref mut ep_out) = edge_prop_gather {
                    ep_out.extend(b_start..b_end);
                }
                indptr.push(indices.len() as i64);
                continue;
            }

            delta_buf.clear();
            if let Some(m) = umap {
                delta_buf.extend(m.iter().map(|(&v, &(w, ts))| (v, w, ts)));
                delta_buf.sort_unstable_by_key(|&(v, _, _)| v);
            }

            // If base row was not sorted, sort a temporary index list for this row only.
            let mut i = b_start;
            let mut j = 0_usize;
            while i < b_end || j < delta_buf.len() {
                if i < b_end {
                    let bv = base.indices[i];
                    if tset.is_some_and(|s| s.contains(&bv))
                        || umap.is_some_and(|m| m.contains_key(&bv))
                    {
                        i += 1;
                        continue;
                    }
                    if j < delta_buf.len() && delta_buf[j].0 < bv {
                        let (dv, dw, dts) = delta_buf[j];
                        indices.push(dv);
                        weights.push(dw);
                        if let Some(ref mut ts_out) = timestamps {
                            ts_out.push(dts.unwrap_or(0));
                        }
                        if let Some(ref mut ep_out) = edge_prop_gather {
                            ep_out.push(usize::MAX);
                        }
                        j += 1;
                    } else {
                        indices.push(bv);
                        weights.push(base.weights[i]);
                        if let Some(ref mut ts_out) = timestamps {
                            let bts = base.timestamps_ms.as_ref().map_or(0_i64, |t| t[i]);
                            ts_out.push(bts);
                        }
                        if let Some(ref mut ep_out) = edge_prop_gather {
                            ep_out.push(i);
                        }
                        i += 1;
                    }
                } else {
                    let (dv, dw, dts) = delta_buf[j];
                    indices.push(dv);
                    weights.push(dw);
                    if let Some(ref mut ts_out) = timestamps {
                        ts_out.push(dts.unwrap_or(0));
                    }
                    if let Some(ref mut ep_out) = edge_prop_gather {
                        ep_out.push(usize::MAX);
                    }
                    j += 1;
                }
            }
            indptr.push(indices.len() as i64);
        }

        let node_names = base.node_names.as_ref().map(|names| {
            let mut out = names.clone();
            while out.len() < n {
                out.push(out.len().to_string());
            }
            out
        });

        let node_props = match base.node_properties {
            Some(ref np) if np.num_rows() < n => {
                let mut gather: Vec<usize> = (0..np.num_rows()).collect();
                gather.resize(n, usize::MAX);
                Some(take_record_batch_rows(np, &gather)?)
            }
            Some(ref np) => Some(np.clone()),
            None => None,
        };

        let edge_props = match (&base.edge_properties, &edge_prop_gather) {
            (Some(ep), Some(gather)) => Some(take_record_batch_rows(ep, gather)?),
            _ => None,
        };

        CsrGraph::new_with_direction(n, indptr, indices, weights, base.directed)?
            .with_node_names(node_names)?
            .with_timestamps_ms(timestamps)?
            .with_node_properties(node_props)?
            .with_edge_properties(edge_props)
    }
}
