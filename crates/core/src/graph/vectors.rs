//! Row-major L2-normalized dense embedding matrix (`DenseVectorSet`) and tile shard (`VectorTileShard`).

use crate::error::{Error, Result};
use rayon::prelude::*;

/// L2-pre-normalized dense embedding matrix (`num_nodes x dim`) for `build_cosine_knn`.
#[derive(Debug, Clone)]
pub struct DenseVectorSet {
    /// Number of vectors (nodes).
    pub num_nodes: usize,
    /// Embedding dimensionality (`dim >= 1`).
    pub dim: usize,
    /// Row-major L2-normalized `f32` vector buffer (`length == num_nodes * dim`).
    pub normalized_data: Vec<f32>,
    /// True when a row's original L2 norm was zero (cannot match any neighbor).
    pub is_zero_vec: Vec<bool>,
    /// Optional external string identifiers for nodes.
    pub node_names: Option<Vec<String>>,
}

/// Contiguous row shard of L2-normalized dense embeddings for tiled / out-of-core / ring Cosine KNN.
#[derive(Debug, Clone)]
pub struct VectorTileShard {
    /// Global node ID of local row 0.
    pub start_node_id: u32,
    /// Number of vectors in this shard.
    pub num_nodes: usize,
    /// Embedding dimensionality.
    pub dim: usize,
    /// Row-major L2-normalized vectors (`num_nodes * dim`).
    pub normalized_data: Vec<f32>,
    /// Zero-vector flags (`num_nodes`).
    pub is_zero_vec: Vec<bool>,
}

impl DenseVectorSet {
    /// Construct and L2-normalize a row-major `num_nodes x dim` embedding buffer in parallel.
    pub fn from_flat_f32(
        data: &[f32],
        dim: usize,
        node_names: Option<Vec<String>>,
    ) -> Result<Self> {
        Self::check_shape(data.len(), dim, node_names.as_deref())?;
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(data.len())
            .map_err(|err| Error::Runtime(err.to_string()))?;
        owned.extend_from_slice(data);
        Self::normalize_validated(owned, dim, node_names)
    }

    fn check_shape(len: usize, dim: usize, names: Option<&[String]>) -> Result<()> {
        if dim == 0 || !len.is_multiple_of(dim) {
            return Err(Error::InvalidArgument("invalid dense vector shape".into()));
        }
        if names.is_some_and(|values| values.len() != len / dim) {
            return Err(Error::InvalidArgument(
                "node name count differs from vector rows".into(),
            ));
        }
        Ok(())
    }

    /// Construct directly from one owned, row-aligned block. No second float array.
    pub fn normalize_owned(
        normalized: Vec<f32>,
        dim: usize,
        node_names: Option<Vec<String>>,
    ) -> Result<Self> {
        Self::check_shape(normalized.len(), dim, node_names.as_deref())?;
        Self::normalize_validated(normalized, dim, node_names)
    }

    fn normalize_validated(
        mut normalized: Vec<f32>,
        dim: usize,
        node_names: Option<Vec<String>>,
    ) -> Result<Self> {
        let num_nodes = normalized.len() / dim;
        let mut is_zero = Vec::new();
        is_zero
            .try_reserve_exact(num_nodes)
            .map_err(|err| Error::Runtime(err.to_string()))?;
        is_zero.resize(num_nodes, false);

        if num_nodes > 0 {
            normalized
                .par_chunks_mut(dim)
                .zip(is_zero.par_iter_mut())
                .for_each(|(row, zero_flag)| {
                    let mut norm_sq = 0.0_f64;
                    for &x in row.iter() {
                        let xf = x as f64;
                        norm_sq += xf * xf;
                    }
                    if norm_sq <= 1e-24 || !norm_sq.is_finite() {
                        *zero_flag = true;
                        row.fill(0.0);
                    } else {
                        let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
                        for x in row.iter_mut() {
                            *x *= inv_norm;
                        }
                    }
                });
        }

        Ok(Self {
            num_nodes,
            dim,
            normalized_data: normalized,
            is_zero_vec: is_zero,
            node_names,
        })
    }

    /// Extract a contiguous row tile `[start_nodes .. start_nodes + count_nodes)`.
    pub fn slice_tile(&self, start_nodes: usize, count_nodes: usize) -> Result<VectorTileShard> {
        if start_nodes > self.num_nodes {
            return Err(Error::InvalidArgument(format!(
                "start_nodes {} exceeds num_nodes {}",
                start_nodes, self.num_nodes
            )));
        }
        let end_nodes = start_nodes.saturating_add(count_nodes).min(self.num_nodes);
        let actual = end_nodes - start_nodes;
        let data_slice =
            self.normalized_data[(start_nodes * self.dim)..(end_nodes * self.dim)].to_vec();
        let zero_slice = self.is_zero_vec[start_nodes..end_nodes].to_vec();
        Ok(VectorTileShard {
            start_node_id: start_nodes as u32,
            num_nodes: actual,
            dim: self.dim,
            normalized_data: data_slice,
            is_zero_vec: zero_slice,
        })
    }
}
