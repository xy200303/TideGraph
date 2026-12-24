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
    /// Optional compact 16-bit edge type column name (`UInt8`/`UInt16`/`Int16`/`Int32`/`Int64`).
    pub edge_type_col: Option<String>,
    /// Optional provenance sequence ID column name (`Int64`, e.g. PostgreSQL `kg_edges.seq_id`).
    pub edge_seq_id_col: Option<String>,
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
            edge_type_col: None,
            edge_seq_id_col: None,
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

    /// Set optional compact 16-bit edge type column name.
    pub fn with_edge_type_col(mut self, col: Option<String>) -> Self {
        self.edge_type_col = col;
        self
    }

    /// Set optional upstream provenance sequence ID column name (`seq_id`).
    pub fn with_edge_seq_id_col(mut self, col: Option<String>) -> Self {
        self.edge_seq_id_col = col;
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
    let edge_type_idx = match opts.edge_type_col.as_deref() {
        Some(etname) => Some(schema.index_of(etname).map_err(|_| {
            Error::InvalidArgument(format!(
                "missing edge_type_col '{}' in Arrow schema",
                etname
            ))
        })?),
        None => schema.index_of("edge_type").ok(),
    };
    let edge_seq_idx = match opts.edge_seq_id_col.as_deref() {
        Some(sname) => Some(schema.index_of(sname).map_err(|_| {
            Error::InvalidArgument(format!(
                "missing edge_seq_id_col '{}' in Arrow schema",
                sname
            ))
        })?),
        None => schema
            .index_of("edge_seq_id")
            .ok()
            .or_else(|| schema.index_of("seq_id").ok()),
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

    let raw_edge_types: Option<Vec<u16>> = if let Some(eti) = edge_type_idx {
        let ecol = merged.column(eti);
        let ename = opts.edge_type_col.as_deref().unwrap_or("edge_type");
        let mut et_vec = Vec::with_capacity(num_rows);
        for r in 0..num_rows {
            let v = read_i64_at(ecol, r, ename)?.unwrap_or(0);
            let code = u16::try_from(v).map_err(|_| {
                Error::InvalidArgument(format!(
                    "edge_type {} out of u16 range at Arrow row {}",
                    v, r
                ))
            })?;
            et_vec.push(code);
        }
        Some(et_vec)
    } else {
        None
    };

    let raw_edge_seqs: Option<Vec<i64>> = if let Some(esi) = edge_seq_idx {
        let scol = merged.column(esi);
        let sname = opts.edge_seq_id_col.as_deref().unwrap_or("seq_id");
        let mut seq_vec = Vec::with_capacity(num_rows);
        for r in 0..num_rows {
            let v = read_i64_at(scol, r, sname)?.unwrap_or(0);
            seq_vec.push(v);
        }
        Some(seq_vec)
    } else {
        None
    };

    // Determine extra edge property columns.
    let mut extra_col_indices = Vec::new();
    if opts.retain_extra_properties {
        for idx in 0..merged.num_columns() {
            if idx != src_idx
                && idx != dst_idx
                && Some(idx) != weight_idx
                && Some(idx) != edge_type_idx
                && Some(idx) != edge_seq_idx
            {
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
        if raw_edge_types.is_some() {
            g = g.with_edge_types(Some(Vec::new()))?;
        }
        if raw_edge_seqs.is_some() {
            g = g.with_edge_seq_ids(Some(Vec::new()))?;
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
    let track_perm = raw_ts.is_some()
        || raw_edge_types.is_some()
        || raw_edge_seqs.is_some()
        || extra_input_batch.is_some();
    let mut perm = Vec::with_capacity(if track_perm { total_edges } else { 0 });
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
    if let Some(ref et_in) = raw_edge_types {
        let sorted_et: Vec<u16> = perm.iter().map(|&r| et_in[r]).collect();
        graph = graph.with_edge_types(Some(sorted_et))?;
    }
    if let Some(ref seq_in) = raw_edge_seqs {
        let sorted_seq: Vec<i64> = perm.iter().map(|&r| seq_in[r]).collect();
        graph = graph.with_edge_seq_ids(Some(sorted_seq))?;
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

/// Full typed temporal provenance edge tuple `(src, dst, weight, timestamp_ms, edge_type, edge_seq_id)`.
pub type FullDeltaEdge = (u32, u32, f32, Option<i64>, u16, i64);

type DeltaEdgePayload = (f32, Option<i64>, u16, i64);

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
    /// Per-source map of `dst -> (weight, optional_timestamp_ms, edge_type, edge_seq_id)`.
    upserts: AHashMap<u32, AHashMap<u32, DeltaEdgePayload>>,
    /// Per-source set of deleted `dst` endpoints.
    tombstones: AHashMap<u32, AHashSet<u32>>,
    /// Per-vertex compact 16-bit type overrides (`node_id -> node_type`).
    node_types: AHashMap<u32, u16>,
    /// High-water vertex count (`max_id + 1`) seen across inserted endpoints.
    min_num_nodes: usize,
    /// Total pending edge entries across `upserts` and `tombstones`.
    pending_entries: usize,
    /// Whether any inserted edge carried an explicit timestamp.
    has_timestamps: bool,
    /// Whether any inserted edge carried a non-zero `edge_type`.
    has_edge_types: bool,
    /// Whether any inserted edge carried a non-zero `edge_seq_id`.
    has_edge_seq_ids: bool,
}

impl DeltaOverlay {
    /// Create an empty [`DeltaOverlay`].
    pub fn new() -> Self {
        Self::default()
    }

    /// True when no uncompacted insertions or deletions are buffered.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pending_entries == 0 && self.min_num_nodes == 0 && self.node_types.is_empty()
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
        self.node_types.clear();
        self.min_num_nodes = 0;
        self.pending_entries = 0;
        self.has_timestamps = false;
        self.has_edge_types = false;
        self.has_edge_seq_ids = false;
    }

    /// Merge all tombstones, upserts, and node type overrides from `other` into `self`.
    pub fn merge_from(&mut self, other: &Self) {
        for (&u, &nt) in &other.node_types {
            self.set_node_type(u, nt);
        }
        for (&src, tset) in &other.tombstones {
            for &dst in tset {
                self.remove_directed_one(src, dst);
            }
        }
        for (&src, umap) in &other.upserts {
            for (&dst, &(w, ts, et, seq)) in umap {
                self.upsert_directed_one(src, dst, w, ts, et, seq);
            }
        }
    }

    /// Override compact 16-bit vertex type for `node_id`.
    #[inline]
    pub fn set_node_type(&mut self, node_id: u32, node_type: u16) {
        let req = (node_id as usize) + 1;
        if req > self.min_num_nodes {
            self.min_num_nodes = req;
        }
        self.node_types.insert(node_id, node_type);
    }

    /// Batch-override compact 16-bit vertex types `(node_id, node_type)`.
    pub fn set_node_types(&mut self, updates: &[(u32, u16)]) {
        for &(u, nt) in updates {
            self.set_node_type(u, nt);
        }
    }

    /// Resolve compact 16-bit vertex type for `node_id` across `self` and `base`.
    #[inline]
    pub fn node_type(&self, base: &CsrGraph, node_id: usize) -> u16 {
        if let Some(&nt) = self.node_types.get(&(node_id as u32)) {
            return nt;
        }
        base.node_type(node_id)
    }

    /// Borrow all uncompacted `(src, dst, weight, ts_ms, edge_type, seq_id)` upserts.
    pub(crate) fn iter_upserts(
        &self,
    ) -> impl Iterator<Item = (u32, u32, f32, Option<i64>, u16, i64)> + '_ {
        self.upserts.iter().flat_map(|(&u, m)| {
            m.iter()
                .map(move |(&v, &(w, ts, et, seq))| (u, v, w, ts, et, seq))
        })
    }

    /// True if `(src, dst)` is deleted by tombstone or superseded by an upsert in `self`.
    #[inline]
    pub(crate) fn overrides_base_edge(&self, src: u32, dst: u32) -> bool {
        self.tombstones.get(&src).is_some_and(|s| s.contains(&dst))
            || self.upserts.get(&src).is_some_and(|m| m.contains_key(&dst))
    }

    #[inline]
    fn upsert_directed_one(
        &mut self,
        src: u32,
        dst: u32,
        weight: f32,
        ts_ms: Option<i64>,
        edge_type: u16,
        seq_id: i64,
    ) {
        let req_nodes = (src.max(dst) as usize) + 1;
        if req_nodes > self.min_num_nodes {
            self.min_num_nodes = req_nodes;
        }
        if ts_ms.is_some() {
            self.has_timestamps = true;
        }
        if edge_type != 0 {
            self.has_edge_types = true;
        }
        if seq_id != 0 {
            self.has_edge_seq_ids = true;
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
            .insert(dst, (weight, ts_ms, edge_type, seq_id));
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
            self.upsert_directed_one(u, v, w, None, 0, 0);
            if !directed && u != v {
                self.upsert_directed_one(v, u, w, None, 0, 0);
            }
        }
        Ok(())
    }

    /// Insert or overwrite typed provenance edges `(src, dst, weight, edge_type, edge_seq_id)` in $O(1)$ per edge.
    pub fn add_typed_edges(
        &mut self,
        edges: &[(u32, u32, f32, u16, i64)],
        directed: bool,
    ) -> Result<()> {
        for &(u, v, w, et, seq) in edges {
            if !w.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "non-finite edge weight {} on ({}, {})",
                    w, u, v
                )));
            }
            self.upsert_directed_one(u, v, w, None, et, seq);
            if !directed && u != v {
                self.upsert_directed_one(v, u, w, None, et, seq);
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
            self.upsert_directed_one(u, v, w, Some(ts), 0, 0);
            if !directed && u != v {
                self.upsert_directed_one(v, u, w, Some(ts), 0, 0);
            }
        }
        Ok(())
    }

    /// Insert or overwrite full typed temporal provenance edges
    /// `(src, dst, weight, timestamp_ms, edge_type, edge_seq_id)` in $O(1)$ per edge.
    pub fn add_full_edges(&mut self, edges: &[FullDeltaEdge], directed: bool) -> Result<()> {
        for &(u, v, w, ts, et, seq) in edges {
            if !w.is_finite() {
                return Err(Error::InvalidArgument(format!(
                    "non-finite edge weight {} on ({}, {})",
                    w, u, v
                )));
            }
            self.upsert_directed_one(u, v, w, ts, et, seq);
            if !directed && u != v {
                self.upsert_directed_one(v, u, w, ts, et, seq);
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
            if let Some(&(w, _, _, _)) = umap.get(&v) {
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
            if let Some(&(_, ts, _, _)) = umap.get(&v) {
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
            .map(|m| m.iter().map(|(&v, &(w, _, _, _))| (v, w)).collect())
            .unwrap_or_default();
        delta_sorted.sort_unstable_by_key(|&(v, _)| v);

        let mut out_idx = Vec::with_capacity(base_idx.len() + delta_sorted.len());
        let mut out_w = Vec::with_capacity(base_idx.len() + delta_sorted.len());

        let mut i = 0_usize;
        let mut j = 0_usize;
        while i < base_idx.len() || j < delta_sorted.len() {
            if i < base_idx.len() {
                let bv = base_idx[i];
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
        let keep_et = base.edge_types.is_some() || self.has_edge_types;
        let keep_seq = base.edge_seq_ids.is_some() || self.has_edge_seq_ids;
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
        let mut edge_types = if keep_et {
            Some(Vec::with_capacity(est_edges))
        } else {
            None
        };
        let mut edge_seqs = if keep_seq {
            Some(Vec::with_capacity(est_edges))
        } else {
            None
        };
        let mut edge_prop_gather = if keep_edge_props {
            Some(Vec::with_capacity(est_edges))
        } else {
            None
        };

        let mut delta_buf: Vec<(u32, f32, Option<i64>, u16, i64)> = Vec::new();

        for u_idx in 0..n {
            self.visit_merged_row_typed_with_scratch(
                base,
                u_idx,
                &mut delta_buf,
                |v, w, ts, et, seq, base_pos| {
                    indices.push(v);
                    weights.push(w);
                    if let Some(ref mut ts_out) = timestamps {
                        ts_out.push(ts.unwrap_or(0));
                    }
                    if let Some(ref mut et_out) = edge_types {
                        et_out.push(et);
                    }
                    if let Some(ref mut seq_out) = edge_seqs {
                        seq_out.push(seq);
                    }
                    if let Some(ref mut ep_out) = edge_prop_gather {
                        ep_out.push(base_pos);
                    }
                },
            );
            indptr.push(indices.len() as i64);
        }

        let node_names = base.node_names.as_ref().map(|names| {
            let mut out = names.clone();
            while out.len() < n {
                out.push(out.len().to_string());
            }
            out
        });

        let node_types = if base.node_types.is_some() || !self.node_types.is_empty() {
            let mut out = base.node_types.clone().unwrap_or_default();
            if out.len() < n {
                out.resize(n, 0);
            }
            for (&u, &nt) in &self.node_types {
                if (u as usize) < out.len() {
                    out[u as usize] = nt;
                }
            }
            Some(out)
        } else {
            None
        };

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
            .with_node_types(node_types)?
            .with_edge_types(edge_types)?
            .with_edge_seq_ids(edge_seqs)?
            .with_timestamps_ms(timestamps)?
            .with_node_properties(node_props)?
            .with_edge_properties(edge_props)
    }

    /// Visit merged destination-sorted `(dst, weight, timestamp_ms, edge_type, seq_id, base_edge_pos)`
    /// entries for `node_id` using a reusable `delta_buf` scratch vector.
    pub(crate) fn visit_merged_row_typed_with_scratch<F>(
        &self,
        base: &CsrGraph,
        node_id: usize,
        delta_buf: &mut Vec<(u32, f32, Option<i64>, u16, i64)>,
        mut f: F,
    ) where
        F: FnMut(u32, f32, Option<i64>, u16, i64, usize),
    {
        let u = node_id as u32;
        let tset = self.tombstones.get(&u);
        let umap = self.upserts.get(&u);

        let (b_start, b_end) = if node_id < base.num_nodes {
            (
                base.indptr[node_id] as usize,
                base.indptr[node_id + 1] as usize,
            )
        } else {
            (0, 0)
        };

        if tset.is_none_or(|s| s.is_empty()) && umap.is_none_or(|m| m.is_empty()) {
            for pos in b_start..b_end {
                let ts = base.timestamps_ms.as_ref().map(|t| t[pos]);
                f(
                    base.indices[pos],
                    base.weights[pos],
                    ts,
                    base.edge_type_at(pos),
                    base.edge_seq_id_at(pos),
                    pos,
                );
            }
            return;
        }

        delta_buf.clear();
        if let Some(m) = umap {
            delta_buf.extend(m.iter().map(|(&v, &(w, ts, et, seq))| (v, w, ts, et, seq)));
            delta_buf.sort_unstable_by_key(|&(v, _, _, _, _)| v);
        }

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
                    let (dv, dw, dts, det, dseq) = delta_buf[j];
                    f(dv, dw, dts, det, dseq, usize::MAX);
                    j += 1;
                } else {
                    let bts = base.timestamps_ms.as_ref().map(|t| t[i]);
                    f(
                        bv,
                        base.weights[i],
                        bts,
                        base.edge_type_at(i),
                        base.edge_seq_id_at(i),
                        i,
                    );
                    i += 1;
                }
            } else {
                let (dv, dw, dts, det, dseq) = delta_buf[j];
                f(dv, dw, dts, det, dseq, usize::MAX);
                j += 1;
            }
        }
    }

    /// Visit merged destination-sorted `(dst, weight, timestamp_ms, base_edge_pos)` entries for
    /// `node_id` using a reusable `delta_buf` scratch vector (zero allocation on clean base rows).
    pub(crate) fn visit_merged_row_with_scratch<F>(
        &self,
        base: &CsrGraph,
        node_id: usize,
        delta_buf: &mut Vec<(u32, f32, Option<i64>)>,
        mut f: F,
    ) where
        F: FnMut(u32, f32, Option<i64>, usize),
    {
        let u = node_id as u32;
        let tset = self.tombstones.get(&u);
        let umap = self.upserts.get(&u);

        let (b_start, b_end) = if node_id < base.num_nodes {
            (
                base.indptr[node_id] as usize,
                base.indptr[node_id + 1] as usize,
            )
        } else {
            (0, 0)
        };

        if tset.is_none_or(|s| s.is_empty()) && umap.is_none_or(|m| m.is_empty()) {
            for pos in b_start..b_end {
                let ts = base.timestamps_ms.as_ref().map(|t| t[pos]);
                f(base.indices[pos], base.weights[pos], ts, pos);
            }
            return;
        }

        delta_buf.clear();
        if let Some(m) = umap {
            delta_buf.extend(m.iter().map(|(&v, &(w, ts, _, _))| (v, w, ts)));
            delta_buf.sort_unstable_by_key(|&(v, _, _)| v);
        }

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
                    f(dv, dw, dts, usize::MAX);
                    j += 1;
                } else {
                    let bts = base.timestamps_ms.as_ref().map(|t| t[i]);
                    f(bv, base.weights[i], bts, i);
                    i += 1;
                }
            } else {
                let (dv, dw, dts) = delta_buf[j];
                f(dv, dw, dts, usize::MAX);
                j += 1;
            }
        }
    }

    /// Extract the induced subgraph over `keep_nodes` directly from `base` + `self` without
    /// compacting unvisited rows of `base` ($O(|V_{\text{keep}}| + \sum_{u \in V_{\text{keep}}} d(u))$).
    pub fn induced_subgraph(&self, base: &CsrGraph, keep_nodes: &[u32]) -> Result<CsrGraph> {
        if self.is_empty() {
            return base.induced_subgraph(keep_nodes);
        }
        let n = self.effective_num_nodes(base);
        let mut unique_nodes: Vec<u32> = Vec::with_capacity(keep_nodes.len());
        for &u in keep_nodes {
            if (u as usize) >= n {
                return Err(Error::InvalidArgument(format!(
                    "induced_subgraph vertex {} exceeds num_nodes {}",
                    u, n
                )));
            }
            unique_nodes.push(u);
        }
        unique_nodes.sort_unstable();
        unique_nodes.dedup();

        let sub_n = unique_nodes.len();
        if sub_n == 0 {
            return CsrGraph::new_with_direction(0, vec![0], Vec::new(), Vec::new(), base.directed);
        }

        let mut old_to_new: AHashMap<u32, u32> = AHashMap::with_capacity(sub_n);
        for (new_id, &old_id) in unique_nodes.iter().enumerate() {
            old_to_new.insert(old_id, new_id as u32);
        }

        let keep_ts = base.timestamps_ms.is_some() || self.has_timestamps;
        let keep_et = base.edge_types.is_some() || self.has_edge_types;
        let keep_seq = base.edge_seq_ids.is_some() || self.has_edge_seq_ids;
        let keep_edge_props = base.edge_properties.is_some();

        let mut indptr = Vec::with_capacity(sub_n + 1);
        indptr.push(0_i64);
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        let mut sub_ts = if keep_ts { Some(Vec::new()) } else { None };
        let mut sub_et = if keep_et { Some(Vec::new()) } else { None };
        let mut sub_seq = if keep_seq { Some(Vec::new()) } else { None };
        let mut edge_prop_gather = if keep_edge_props {
            Some(Vec::new())
        } else {
            None
        };
        let mut delta_buf: Vec<(u32, f32, Option<i64>, u16, i64)> = Vec::new();

        for &old_u in &unique_nodes {
            let start_out = indices.len();
            self.visit_merged_row_typed_with_scratch(
                base,
                old_u as usize,
                &mut delta_buf,
                |old_v, w, ts, et, seq, base_pos| {
                    if let Some(&new_v) = old_to_new.get(&old_v) {
                        indices.push(new_v);
                        weights.push(w);
                        if let Some(ref mut t_vec) = sub_ts {
                            t_vec.push(ts.unwrap_or(0));
                        }
                        if let Some(ref mut et_vec) = sub_et {
                            et_vec.push(et);
                        }
                        if let Some(ref mut s_vec) = sub_seq {
                            s_vec.push(seq);
                        }
                        if let Some(ref mut ep_vec) = edge_prop_gather {
                            ep_vec.push(base_pos);
                        }
                    }
                },
            );
            if !base.rows_sorted && indices.len() - start_out > 1 {
                let len = indices.len() - start_out;
                let mut perm: Vec<usize> = (0..len).collect();
                perm.sort_unstable_by_key(|&k| indices[start_out + k]);
                let orig_idx = indices[start_out..].to_vec();
                let orig_w = weights[start_out..].to_vec();
                let orig_ts = sub_ts.as_ref().map(|t| t[start_out..].to_vec());
                let orig_et = sub_et.as_ref().map(|e| e[start_out..].to_vec());
                let orig_seq = sub_seq.as_ref().map(|s| s[start_out..].to_vec());
                let orig_ep = edge_prop_gather.as_ref().map(|ep| ep[start_out..].to_vec());
                for (dst_k, src_k) in perm.into_iter().enumerate() {
                    indices[start_out + dst_k] = orig_idx[src_k];
                    weights[start_out + dst_k] = orig_w[src_k];
                    if let (Some(t_vec), Some(ot)) = (sub_ts.as_mut(), orig_ts.as_ref()) {
                        t_vec[start_out + dst_k] = ot[src_k];
                    }
                    if let (Some(et_vec), Some(oet)) = (sub_et.as_mut(), orig_et.as_ref()) {
                        et_vec[start_out + dst_k] = oet[src_k];
                    }
                    if let (Some(s_vec), Some(os)) = (sub_seq.as_mut(), orig_seq.as_ref()) {
                        s_vec[start_out + dst_k] = os[src_k];
                    }
                    if let (Some(ep_vec), Some(oep)) = (edge_prop_gather.as_mut(), orig_ep.as_ref())
                    {
                        ep_vec[start_out + dst_k] = oep[src_k];
                    }
                }
            }
            indptr.push(indices.len() as i64);
        }

        let sub_names = base.node_names.as_ref().map(|names| {
            unique_nodes
                .iter()
                .map(|&old_id| {
                    let idx = old_id as usize;
                    if idx < names.len() {
                        names[idx].clone()
                    } else {
                        idx.to_string()
                    }
                })
                .collect()
        });
        let sub_node_types = if base.node_types.is_some() || !self.node_types.is_empty() {
            Some(
                unique_nodes
                    .iter()
                    .map(|&old_id| self.node_type(base, old_id as usize))
                    .collect::<Vec<u16>>(),
            )
        } else {
            None
        };

        let sub_node_props = match base.node_properties {
            Some(ref np) => {
                let np_rows = np.num_rows();
                let node_rows: Vec<usize> = unique_nodes
                    .iter()
                    .map(|&id| {
                        let idx = id as usize;
                        if idx < np_rows { idx } else { usize::MAX }
                    })
                    .collect();
                Some(take_record_batch_rows(np, &node_rows)?)
            }
            None => None,
        };

        let sub_edge_props = match (&base.edge_properties, &edge_prop_gather) {
            (Some(ep), Some(gather)) => Some(take_record_batch_rows(ep, gather)?),
            _ => None,
        };

        CsrGraph::new_with_direction(sub_n, indptr, indices, weights, base.directed)?
            .with_node_names(sub_names)?
            .with_node_types(sub_node_types)?
            .with_edge_types(sub_et)?
            .with_edge_seq_ids(sub_seq)?
            .with_timestamps_ms(sub_ts)?
            .with_node_properties(sub_node_props)?
            .with_edge_properties(sub_edge_props)
    }

    /// Extract the $k$-hop outgoing neighborhood induced subgraph around `seeds` by merging
    /// `base` and `self` only on visited local vertices (zero full-graph compaction).
    pub fn subgraph(&self, base: &CsrGraph, seeds: &[u32], hops: usize) -> Result<CsrGraph> {
        if self.is_empty() {
            return base.subgraph(seeds, hops);
        }
        let n = self.effective_num_nodes(base);
        let mut visited = AHashMap::<u32, usize>::new();
        let mut queue = std::collections::VecDeque::<(u32, usize)>::new();

        for &s in seeds {
            if (s as usize) >= n {
                return Err(Error::InvalidArgument(format!(
                    "seed {} exceeds num_nodes {}",
                    s, n
                )));
            }
            if !visited.contains_key(&s) {
                visited.insert(s, 0);
                queue.push_back((s, 0));
            }
        }

        let mut delta_buf: Vec<(u32, f32, Option<i64>)> = Vec::new();
        while let Some((u, depth)) = queue.pop_front() {
            if depth >= hops {
                continue;
            }
            self.visit_merged_row_with_scratch(
                base,
                u as usize,
                &mut delta_buf,
                |v, _w, _ts, _pos| {
                    if !visited.contains_key(&v) {
                        visited.insert(v, depth + 1);
                        queue.push_back((v, depth + 1));
                    }
                },
            );
        }

        let keep: Vec<u32> = visited.into_keys().collect();
        self.induced_subgraph(base, &keep)
    }

    /// Stream a single-pass two-pointer linear merge of `base` + `self` directly into 64-byte
    /// aligned Arrow IPC files (`<path>.indptr.arrow`, `<path>.edges.arrow`, and optional
    /// `<path>.names.arrow`, `<path>.timestamps.arrow`, `<path>.node_types.arrow`,
    /// `<path>.edge_types.arrow`, `<path>.edge_seq_ids.arrow`) in bounded `1_048_576`-edge batches.
    pub fn compact_to_ipc(&self, base: &CsrGraph, path: &std::path::Path) -> Result<()> {
        if self.is_empty() {
            return crate::storage::export_graph_ipc(base, path);
        }
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        const EDGE_FLUSH_BATCH: usize = 1_048_576;
        let n = self.effective_num_nodes(base);
        let keep_ts = base.timestamps_ms.is_some() || self.has_timestamps;
        let keep_et = base.edge_types.is_some() || self.has_edge_types;
        let keep_seq = base.edge_seq_ids.is_some() || self.has_edge_seq_ids;

        let edges_schema = Arc::new(Schema::new(vec![
            Field::new("indices", DataType::UInt32, false),
            Field::new("weights", DataType::Float32, false),
        ]));
        let edges_file = std::fs::File::create(path.with_extension("edges.arrow"))?;
        let mut edges_writer = arrow_ipc::writer::FileWriter::try_new(edges_file, &edges_schema)?;

        let ts_path = path.with_extension("timestamps.arrow");
        let ts_schema = Arc::new(Schema::new(vec![Field::new(
            "timestamp_ms",
            DataType::Int64,
            false,
        )]));
        let mut ts_writer = if keep_ts {
            let f = std::fs::File::create(&ts_path)?;
            Some(arrow_ipc::writer::FileWriter::try_new(f, &ts_schema)?)
        } else {
            if ts_path.exists() {
                let _ = std::fs::remove_file(&ts_path);
            }
            None
        };

        let et_path = path.with_extension("edge_types.arrow");
        let et_schema = Arc::new(Schema::new(vec![Field::new(
            "edge_type",
            DataType::UInt16,
            false,
        )]));
        let mut et_writer = if keep_et {
            let f = std::fs::File::create(&et_path)?;
            Some(arrow_ipc::writer::FileWriter::try_new(f, &et_schema)?)
        } else {
            if et_path.exists() {
                let _ = std::fs::remove_file(&et_path);
            }
            None
        };

        let seq_path = path.with_extension("edge_seq_ids.arrow");
        let seq_schema = Arc::new(Schema::new(vec![Field::new(
            "edge_seq_id",
            DataType::Int64,
            false,
        )]));
        let mut seq_writer = if keep_seq {
            let f = std::fs::File::create(&seq_path)?;
            Some(arrow_ipc::writer::FileWriter::try_new(f, &seq_schema)?)
        } else {
            if seq_path.exists() {
                let _ = std::fs::remove_file(&seq_path);
            }
            None
        };

        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0_i64);
        let mut total_edges = 0_i64;

        let mut chunk_indices: Vec<u32> = Vec::with_capacity(EDGE_FLUSH_BATCH);
        let mut chunk_weights: Vec<f32> = Vec::with_capacity(EDGE_FLUSH_BATCH);
        let mut chunk_ts: Vec<i64> = if keep_ts {
            Vec::with_capacity(EDGE_FLUSH_BATCH)
        } else {
            Vec::new()
        };
        let mut chunk_et: Vec<u16> = if keep_et {
            Vec::with_capacity(EDGE_FLUSH_BATCH)
        } else {
            Vec::new()
        };
        let mut chunk_seq: Vec<i64> = if keep_seq {
            Vec::with_capacity(EDGE_FLUSH_BATCH)
        } else {
            Vec::new()
        };
        let mut delta_buf: Vec<(u32, f32, Option<i64>, u16, i64)> = Vec::new();
        let mut wrote_edge_batch = false;

        for u_idx in 0..n {
            let mut row_deg = 0_i64;
            self.visit_merged_row_typed_with_scratch(
                base,
                u_idx,
                &mut delta_buf,
                |v, w, ts, et, seq, _pos| {
                    chunk_indices.push(v);
                    chunk_weights.push(w);
                    if keep_ts {
                        chunk_ts.push(ts.unwrap_or(0));
                    }
                    if keep_et {
                        chunk_et.push(et);
                    }
                    if keep_seq {
                        chunk_seq.push(seq);
                    }
                    row_deg += 1;
                },
            );
            total_edges += row_deg;
            indptr.push(total_edges);

            if chunk_indices.len() >= EDGE_FLUSH_BATCH {
                let batch = RecordBatch::try_new(
                    Arc::clone(&edges_schema),
                    vec![
                        Arc::new(UInt32Array::from(std::mem::take(&mut chunk_indices))),
                        Arc::new(Float32Array::from(std::mem::take(&mut chunk_weights))),
                    ],
                )?;
                edges_writer.write(&batch)?;
                if let Some(ref mut tw) = ts_writer {
                    let tb = RecordBatch::try_new(
                        Arc::clone(&ts_schema),
                        vec![Arc::new(Int64Array::from(std::mem::take(&mut chunk_ts)))],
                    )?;
                    tw.write(&tb)?;
                    chunk_ts.reserve(EDGE_FLUSH_BATCH);
                }
                if let Some(ref mut etw) = et_writer {
                    let eb = RecordBatch::try_new(
                        Arc::clone(&et_schema),
                        vec![Arc::new(UInt16Array::from(std::mem::take(&mut chunk_et)))],
                    )?;
                    etw.write(&eb)?;
                    chunk_et.reserve(EDGE_FLUSH_BATCH);
                }
                if let Some(ref mut sqw) = seq_writer {
                    let sb = RecordBatch::try_new(
                        Arc::clone(&seq_schema),
                        vec![Arc::new(Int64Array::from(std::mem::take(&mut chunk_seq)))],
                    )?;
                    sqw.write(&sb)?;
                    chunk_seq.reserve(EDGE_FLUSH_BATCH);
                }
                wrote_edge_batch = true;
                chunk_indices.reserve(EDGE_FLUSH_BATCH);
                chunk_weights.reserve(EDGE_FLUSH_BATCH);
            }
        }

        if !chunk_indices.is_empty() || !wrote_edge_batch {
            let batch = RecordBatch::try_new(
                Arc::clone(&edges_schema),
                vec![
                    Arc::new(UInt32Array::from(std::mem::take(&mut chunk_indices))),
                    Arc::new(Float32Array::from(std::mem::take(&mut chunk_weights))),
                ],
            )?;
            edges_writer.write(&batch)?;
            if let Some(ref mut tw) = ts_writer {
                let tb = RecordBatch::try_new(
                    Arc::clone(&ts_schema),
                    vec![Arc::new(Int64Array::from(std::mem::take(&mut chunk_ts)))],
                )?;
                tw.write(&tb)?;
            }
            if let Some(ref mut etw) = et_writer {
                let eb = RecordBatch::try_new(
                    Arc::clone(&et_schema),
                    vec![Arc::new(UInt16Array::from(std::mem::take(&mut chunk_et)))],
                )?;
                etw.write(&eb)?;
            }
            if let Some(ref mut sqw) = seq_writer {
                let sb = RecordBatch::try_new(
                    Arc::clone(&seq_schema),
                    vec![Arc::new(Int64Array::from(std::mem::take(&mut chunk_seq)))],
                )?;
                sqw.write(&sb)?;
            }
        }
        edges_writer.finish()?;
        if let Some(mut tw) = ts_writer {
            tw.finish()?;
        }
        if let Some(mut etw) = et_writer {
            etw.finish()?;
        }
        if let Some(mut sqw) = seq_writer {
            sqw.finish()?;
        }

        let mut meta = std::collections::HashMap::new();
        meta.insert("directed".to_string(), base.directed.to_string());
        let indptr_schema = Arc::new(
            Schema::new(vec![Field::new("indptr", DataType::Int64, false)]).with_metadata(meta),
        );
        let indptr_batch = RecordBatch::try_new(
            Arc::clone(&indptr_schema),
            vec![Arc::new(Int64Array::from(indptr))],
        )?;
        {
            let file = std::fs::File::create(path.with_extension("indptr.arrow"))?;
            let mut writer = arrow_ipc::writer::FileWriter::try_new(file, &indptr_schema)?;
            writer.write(&indptr_batch)?;
            writer.finish()?;
        }

        let names_path = path.with_extension("names.arrow");
        if let Some(ref base_names) = base.node_names {
            let mut names = base_names.clone();
            while names.len() < n {
                names.push(names.len().to_string());
            }
            let names_schema =
                Arc::new(Schema::new(vec![Field::new("name", DataType::Utf8, false)]));
            let names_batch = RecordBatch::try_new(
                Arc::clone(&names_schema),
                vec![Arc::new(StringArray::from(names))],
            )?;
            let file = std::fs::File::create(&names_path)?;
            let mut writer = arrow_ipc::writer::FileWriter::try_new(file, &names_schema)?;
            writer.write(&names_batch)?;
            writer.finish()?;
        } else if names_path.exists() {
            let _ = std::fs::remove_file(&names_path);
        }

        let nt_path = path.with_extension("node_types.arrow");
        if base.node_types.is_some() || !self.node_types.is_empty() {
            let mut nt = base.node_types.clone().unwrap_or_default();
            if nt.len() < n {
                nt.resize(n, 0);
            }
            for (&u, &t) in &self.node_types {
                if (u as usize) < nt.len() {
                    nt[u as usize] = t;
                }
            }
            let nt_schema = Arc::new(Schema::new(vec![Field::new(
                "node_type",
                DataType::UInt16,
                false,
            )]));
            let nt_batch = RecordBatch::try_new(
                Arc::clone(&nt_schema),
                vec![Arc::new(UInt16Array::from(nt))],
            )?;
            let file = std::fs::File::create(&nt_path)?;
            let mut writer = arrow_ipc::writer::FileWriter::try_new(file, &nt_schema)?;
            writer.write(&nt_batch)?;
            writer.finish()?;
        } else if nt_path.exists() {
            let _ = std::fs::remove_file(&nt_path);
        }

        Ok(())
    }
}
