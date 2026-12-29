//! Columnar vertex and edge feature tables (`NodeFeatureTable`, `EdgeFeatureTable`) and Arrow extractors.

use ahash::AHashMap;
use arrow_array::{
    Array, BooleanArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
    LargeStringArray, RecordBatch, StringArray, TimestampMicrosecondArray,
    TimestampMillisecondArray, TimestampNanosecondArray, TimestampSecondArray, UInt8Array,
    UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, TimeUnit};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;
use tg_core::{BipartiteFeatureSet, DenseVectorSet, Error, Result};

/// Multi-modal columnar node feature store backing [`super::EdgeKernelSpec`] and [`super::PropagateSpec`].
///
/// Holds typed `f32` numeric columns, exact 64-bit `i64` integer/timestamp/dictionary-string columns,
/// optional dense embeddings (both raw unnormalized and L2-normalized), and optional sparse feature sets.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NodeFeatureTable {
    pub num_nodes: usize,
    #[serde(default)]
    pub node_names: Option<Vec<String>>,
    #[serde(default)]
    pub f32_cols: Vec<(String, Vec<f32>)>,
    #[serde(default)]
    pub i64_cols: Vec<(String, Vec<i64>)>,
    #[serde(default)]
    pub raw_vectors: Option<(usize, Vec<f32>)>,
    #[serde(skip)]
    pub norm_vectors: Option<Arc<DenseVectorSet>>,
    /// One owner across local rules, JSON and Flight. Only the incidence columns are sent.
    #[serde(default, rename = "raw_sparse", with = "super::sparse")]
    pub sparse_features: Option<Arc<BipartiteFeatureSet>>,
}

impl NodeFeatureTable {
    pub fn new(num_nodes: usize) -> Self {
        Self {
            num_nodes,
            ..Self::default()
        }
    }

    pub fn from_json(raw: &str) -> Result<Self> {
        let mut nt: Self = serde_json::from_str(raw)?;
        nt.ensure_derived_caches()?;
        Ok(nt)
    }

    /// Project a compact subset of rows (`allowed` 0-based vertex IDs) when executing masked operators.
    pub fn select_rows(&self, allowed: &[u32]) -> Result<Self> {
        self.validate_columns()?;
        if allowed.iter().any(|&u| u as usize >= self.num_nodes) {
            return Err(Error::InvalidArgument("node outside feature table".into()));
        }
        let n = allowed.len();
        let mut result = Self::new(n);
        result.node_names = self
            .node_names
            .as_ref()
            .map(|names| allowed.iter().map(|&u| names[u as usize].clone()).collect());
        result.f32_cols = self
            .f32_cols
            .iter()
            .map(|(name, col)| {
                (
                    name.clone(),
                    allowed.iter().map(|&u| col[u as usize]).collect(),
                )
            })
            .collect();
        result.i64_cols = self
            .i64_cols
            .iter()
            .map(|(name, col)| {
                (
                    name.clone(),
                    allowed.iter().map(|&u| col[u as usize]).collect(),
                )
            })
            .collect();
        if let Some((dim, values)) = self.raw_vectors.as_ref() {
            let size = n
                .checked_mul(*dim)
                .ok_or_else(|| Error::InvalidArgument("vector selection overflow".into()))?;
            let mut flat = Vec::with_capacity(size);
            for &u in allowed {
                let start = u as usize * dim;
                flat.extend_from_slice(&values[start..start + dim]);
            }
            result.raw_vectors = Some((*dim, flat));
        }
        if let Some(s) = self.sparse_features.as_ref() {
            let (ptr, features, idf) = (&s.indptr, &s.indices, &s.idf_weights);
            let mut indptr = Vec::with_capacity(n + 1);
            let mut indices = Vec::new();
            indptr.push(0);
            for &u in allowed {
                let i = u as usize;
                let range = ptr[i] as usize..ptr[i + 1] as usize;
                indices.extend_from_slice(features.get(range).ok_or_else(|| {
                    Error::InvalidArgument("invalid sparse feature range".into())
                })?);
                indptr.push(indices.len() as i64);
            }
            // A node mask changes the row count, not the entity dictionary.
            result.sparse_features = Some(Arc::new(BipartiteFeatureSet::new(
                n,
                idf.len(),
                indptr,
                indices,
                idf.clone(),
                None,
                None,
            )?));
        }
        Ok(result)
    }

    pub fn with_node_names(mut self, names: Vec<String>) -> Result<Self> {
        if names.len() != self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "node_names length {} != num_nodes {}",
                names.len(),
                self.num_nodes
            )));
        }
        self.node_names = Some(names);
        Ok(self)
    }

    pub fn with_f32_col(mut self, name: impl Into<String>, values: Vec<f32>) -> Result<Self> {
        let name = name.into();
        if values.len() != self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "f32 column '{}' length {} != num_nodes {}",
                name,
                values.len(),
                self.num_nodes
            )));
        }
        if let Some(slot) = self.f32_cols.iter_mut().find(|(n, _)| n == &name) {
            slot.1 = values;
        } else {
            self.f32_cols.push((name, values));
        }
        Ok(self)
    }

    pub fn with_i64_col(mut self, name: impl Into<String>, values: Vec<i64>) -> Result<Self> {
        let name = name.into();
        if values.len() != self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "i64 column '{}' length {} != num_nodes {}",
                name,
                values.len(),
                self.num_nodes
            )));
        }
        if let Some(slot) = self.i64_cols.iter_mut().find(|(n, _)| n == &name) {
            slot.1 = values;
        } else {
            self.i64_cols.push((name, values));
        }
        Ok(self)
    }

    /// Add a categorical UTF-8 string column by dictionary-encoding distinct strings into exact `i64` IDs.
    pub fn with_str_col<S: AsRef<str>>(
        self,
        name: impl Into<String>,
        values: &[S],
    ) -> Result<Self> {
        let name = name.into();
        if values.len() != self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "string column '{}' length {} != num_nodes {}",
                name,
                values.len(),
                self.num_nodes
            )));
        }
        let mut dict: AHashMap<&str, i64> = AHashMap::new();
        let mut next_id = 1_i64;
        let mut ids = Vec::with_capacity(values.len());
        for s in values {
            let key = s.as_ref();
            let id = *dict.entry(key).or_insert_with(|| {
                let cur = next_id;
                next_id += 1;
                cur
            });
            ids.push(id);
        }
        self.with_i64_col(name, ids)
    }

    /// Attach raw unnormalized `num_nodes x dim` embeddings (also builds L2-normalized cache for `SimCosine`).
    pub fn with_raw_vectors(mut self, dim: usize, flat_data: Vec<f32>) -> Result<Self> {
        if dim == 0 || flat_data.len() != self.num_nodes * dim {
            return Err(Error::InvalidArgument(format!(
                "raw_vectors length {} must equal num_nodes ({}) * dim ({})",
                flat_data.len(),
                self.num_nodes,
                dim
            )));
        }
        let norm_ds = DenseVectorSet::from_flat_f32(&flat_data, dim, None)?;
        self.raw_vectors = Some((dim, flat_data));
        self.norm_vectors = Some(Arc::new(norm_ds));
        Ok(self)
    }

    /// Attach an existing L2-normalized [`DenseVectorSet`].
    pub fn with_dense_vector_set(mut self, vecs: Arc<DenseVectorSet>) -> Result<Self> {
        if vecs.num_nodes != self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "VectorSet num_nodes {} != NodeFeatureTable num_nodes {}",
                vecs.num_nodes, self.num_nodes
            )));
        }
        if self.raw_vectors.is_none() {
            self.raw_vectors = Some((vecs.dim, vecs.normalized_data.clone()));
        }
        self.norm_vectors = Some(vecs);
        Ok(self)
    }

    /// Attach an existing sparse [`BipartiteFeatureSet`].
    pub fn with_sparse_feature_set(mut self, feats: Arc<BipartiteFeatureSet>) -> Result<Self> {
        if feats.num_nodes != self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "FeatureSet num_nodes {} != NodeFeatureTable num_nodes {}",
                feats.num_nodes, self.num_nodes
            )));
        }
        self.sparse_features = Some(feats);
        Ok(self)
    }

    /// Validate the table and prepare normalized vectors after decoding.
    pub fn ensure_derived_caches(&mut self) -> Result<()> {
        if self.norm_vectors.is_none()
            && let Some((dim, ref raw)) = self.raw_vectors
            && self.num_nodes > 0
        {
            self.norm_vectors = Some(Arc::new(DenseVectorSet::from_flat_f32(raw, dim, None)?));
        }
        self.validate_columns()
    }

    /// Convert one or more Arrow [`RecordBatch`]es into a [`NodeFeatureTable`].
    pub fn from_arrow_batches(
        batches: &[RecordBatch],
        node_name_col: Option<&str>,
    ) -> Result<Self> {
        if batches.is_empty() {
            return Ok(Self::new(0));
        }
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        let schema = batches[0].schema();
        let mut table = Self::new(total_rows);
        let mut string_dicts: HashMap<String, (AHashMap<String, i64>, i64)> = HashMap::new();

        for (col_idx, field) in schema.fields().iter().enumerate() {
            let col_name = field.name().as_str();
            if Some(col_name) == node_name_col {
                let mut names = Vec::with_capacity(total_rows);
                for b in batches {
                    let arr = b.column(col_idx);
                    extract_string_column(arr.as_ref(), &mut names)?;
                }
                table = table.with_node_names(names)?;
                continue;
            }

            match field.data_type() {
                DataType::Float32 | DataType::Float64 => {
                    let mut vals = Vec::with_capacity(total_rows);
                    for b in batches {
                        extract_f32_column(b.column(col_idx).as_ref(), &mut vals)?;
                    }
                    table = table.with_f32_col(col_name, vals)?;
                }
                DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Boolean
                | DataType::Timestamp(_, _) => {
                    let mut vals = Vec::with_capacity(total_rows);
                    for b in batches {
                        extract_i64_column(
                            b.column(col_idx).as_ref(),
                            field.data_type(),
                            &mut vals,
                        )?;
                    }
                    table = table.with_i64_col(col_name, vals)?;
                }
                DataType::Utf8 | DataType::LargeUtf8 => {
                    let entry = string_dicts
                        .entry(col_name.to_string())
                        .or_insert_with(|| (AHashMap::new(), 1));
                    let mut ids = Vec::with_capacity(total_rows);
                    for b in batches {
                        let mut strs = Vec::with_capacity(b.num_rows());
                        extract_string_column(b.column(col_idx).as_ref(), &mut strs)?;
                        for s in strs {
                            let id = *entry.0.entry(s).or_insert_with(|| {
                                let c = entry.1;
                                entry.1 += 1;
                                c
                            });
                            ids.push(id);
                        }
                    }
                    table = table.with_i64_col(col_name, ids)?;
                }
                other => {
                    return Err(Error::InvalidArgument(format!(
                        "unsupported Arrow column '{}' type {:?} in NodeFeatureTable",
                        col_name, other
                    )));
                }
            }
        }
        Ok(table)
    }

    pub fn find_f32_col(&self, name: &str) -> Option<(usize, &[f32])> {
        self.f32_cols
            .iter()
            .enumerate()
            .find(|(_, (n, _))| n == name)
            .map(|(i, (_, v))| (i, v.as_slice()))
    }

    pub fn find_i64_col(&self, name: &str) -> Option<(usize, &[i64])> {
        self.i64_cols
            .iter()
            .enumerate()
            .find(|(_, (n, _))| n == name)
            .map(|(i, (_, v))| (i, v.as_slice()))
    }
}

/// Columnar edge attribute view extracted from `CsrGraph::edge_properties` and `CsrGraph::timestamps`.
#[derive(Debug, Clone, Default)]
pub struct EdgeFeatureTable {
    pub num_edges: usize,
    pub timestamps_ms: Option<Vec<i64>>,
    pub f32_cols: Vec<(String, Vec<f32>)>,
}

impl EdgeFeatureTable {
    pub fn from_arrow_and_timestamps(
        num_edges: usize,
        timestamps_ms: Option<&[i64]>,
        batch: Option<&RecordBatch>,
    ) -> Result<Self> {
        Self::project(num_edges, timestamps_ms, batch, None)
    }

    pub fn project(
        num_edges: usize,
        timestamps_ms: Option<&[i64]>,
        batch: Option<&RecordBatch>,
        columns: Option<&std::collections::BTreeSet<&str>>,
    ) -> Result<Self> {
        if batch.is_some_and(|b| b.num_rows() != num_edges)
            || timestamps_ms.is_some_and(|ts| ts.len() != num_edges)
        {
            return Err(Error::InvalidArgument(
                "edge attribute length mismatch".into(),
            ));
        }
        let mut f32_cols = Vec::new();
        if let Some(rb) = batch {
            for (idx, field) in rb.schema().fields().iter().enumerate() {
                if columns.is_some_and(|set| !set.contains(field.name().as_str())) {
                    continue;
                }
                if f32_cols.len() > u16::MAX as usize {
                    return Err(Error::InvalidArgument("too many edge columns".into()));
                }
                let col = rb.column(idx).as_ref();
                match field.data_type() {
                    DataType::Float32 | DataType::Float64 => {
                        let mut v = Vec::with_capacity(rb.num_rows());
                        extract_f32_column(col, &mut v)?;
                        f32_cols.push((field.name().clone(), v));
                    }
                    DataType::Int8
                    | DataType::Int16
                    | DataType::Int32
                    | DataType::Int64
                    | DataType::UInt8
                    | DataType::UInt16
                    | DataType::UInt32
                    | DataType::UInt64
                    | DataType::Boolean
                    | DataType::Timestamp(_, _) => {
                        let mut iv = Vec::with_capacity(rb.num_rows());
                        extract_i64_column(col, field.data_type(), &mut iv)?;
                        f32_cols.push((
                            field.name().clone(),
                            iv.into_iter().map(|x| x as f32).collect(),
                        ));
                    }
                    _ => {}
                }
            }
        }
        Ok(Self {
            num_edges,
            timestamps_ms: timestamps_ms.map(<[i64]>::to_vec),
            f32_cols,
        })
    }

    pub fn find_f32_col(&self, name: &str) -> Option<(usize, &[f32])> {
        self.f32_cols
            .iter()
            .enumerate()
            .find(|(_, (n, _))| n == name)
            .map(|(i, (_, v))| (i, v.as_slice()))
    }
}

fn extract_f32_column(arr: &dyn Array, out: &mut Vec<f32>) -> Result<()> {
    if let Some(a) = arr.as_any().downcast_ref::<Float32Array>() {
        for i in 0..a.len() {
            out.push(if a.is_null(i) { 0.0 } else { a.value(i) });
        }
        return Ok(());
    }
    if let Some(a) = arr.as_any().downcast_ref::<Float64Array>() {
        for i in 0..a.len() {
            out.push(if a.is_null(i) { 0.0 } else { a.value(i) as f32 });
        }
        return Ok(());
    }
    Err(Error::InvalidArgument(
        "expected Float32 or Float64 Arrow array".into(),
    ))
}

fn extract_i64_column(arr: &dyn Array, dt: &DataType, out: &mut Vec<i64>) -> Result<()> {
    macro_rules! push_int {
        ($ty:ty) => {
            if let Some(a) = arr.as_any().downcast_ref::<$ty>() {
                for i in 0..a.len() {
                    out.push(if a.is_null(i) { 0 } else { a.value(i) as i64 });
                }
                return Ok(());
            }
        };
    }
    push_int!(Int64Array);
    push_int!(Int32Array);
    push_int!(Int16Array);
    push_int!(Int8Array);
    push_int!(UInt64Array);
    push_int!(UInt32Array);
    push_int!(UInt16Array);
    push_int!(UInt8Array);
    if let Some(a) = arr.as_any().downcast_ref::<BooleanArray>() {
        for i in 0..a.len() {
            out.push(if !a.is_null(i) && a.value(i) { 1 } else { 0 });
        }
        return Ok(());
    }
    if let DataType::Timestamp(unit, _) = dt {
        match unit {
            TimeUnit::Second => {
                if let Some(a) = arr.as_any().downcast_ref::<TimestampSecondArray>() {
                    for i in 0..a.len() {
                        out.push(if a.is_null(i) { 0 } else { a.value(i) * 1_000 });
                    }
                    return Ok(());
                }
            }
            TimeUnit::Millisecond => {
                if let Some(a) = arr.as_any().downcast_ref::<TimestampMillisecondArray>() {
                    for i in 0..a.len() {
                        out.push(if a.is_null(i) { 0 } else { a.value(i) });
                    }
                    return Ok(());
                }
            }
            TimeUnit::Microsecond => {
                if let Some(a) = arr.as_any().downcast_ref::<TimestampMicrosecondArray>() {
                    for i in 0..a.len() {
                        out.push(if a.is_null(i) { 0 } else { a.value(i) / 1_000 });
                    }
                    return Ok(());
                }
            }
            TimeUnit::Nanosecond => {
                if let Some(a) = arr.as_any().downcast_ref::<TimestampNanosecondArray>() {
                    for i in 0..a.len() {
                        out.push(if a.is_null(i) {
                            0
                        } else {
                            a.value(i) / 1_000_000
                        });
                    }
                    return Ok(());
                }
            }
        }
    }
    Err(Error::InvalidArgument(format!(
        "unsupported integer/timestamp Arrow column {:?}",
        dt
    )))
}

fn extract_string_column(arr: &dyn Array, out: &mut Vec<String>) -> Result<()> {
    if let Some(a) = arr.as_any().downcast_ref::<StringArray>() {
        for i in 0..a.len() {
            out.push(if a.is_null(i) {
                String::new()
            } else {
                a.value(i).to_string()
            });
        }
        return Ok(());
    }
    if let Some(a) = arr.as_any().downcast_ref::<LargeStringArray>() {
        for i in 0..a.len() {
            out.push(if a.is_null(i) {
                String::new()
            } else {
                a.value(i).to_string()
            });
        }
        return Ok(());
    }
    Err(Error::InvalidArgument(
        "expected Utf8 or LargeUtf8 Arrow array".into(),
    ))
}

// ============================================================================
