//! L2-normalized dense embedding store (`VectorSet`) and `load_vectors*` entry points.

use std::sync::Arc;
use tg_core::{
    DenseVectorSet, Result, VectorTileShard, core_load_vectors_pg,
    load_vectors as core_load_vectors,
};

#[derive(Debug, Clone)]
pub struct VectorSet {
    pub(crate) inner: Arc<DenseVectorSet>,
}

impl VectorSet {
    /// Wrap a [`DenseVectorSet`].
    pub fn from_raw(inner: DenseVectorSet) -> Self {
        crate::global_registry();
        Self {
            inner: Arc::new(inner),
        }
    }

    /// Number of vectors (nodes).
    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.inner.num_nodes
    }

    /// Vector dimensionality.
    #[inline]
    pub fn dim(&self) -> usize {
        self.inner.dim
    }

    /// Borrow underlying `Arc<DenseVectorSet>` in $O(1)$.
    #[inline]
    pub fn as_dense_arc(&self) -> Arc<DenseVectorSet> {
        Arc::clone(&self.inner)
    }

    /// Extract a contiguous L2-normalized vector tile `[start_nodes .. start_nodes + count_nodes)`.
    pub fn slice_tile(&self, start_nodes: usize, count_nodes: usize) -> Result<VectorTileShard> {
        self.inner.slice_tile(start_nodes, count_nodes)
    }
}

/// via binary `COPY` into an L2-normalized [`VectorSet`].
pub fn load_vectors_pg(dsn: &str, query: &str) -> Result<VectorSet> {
    Ok(VectorSet::from_raw(core_load_vectors_pg(dsn, query)?))
}

/// Load and L2-normalize an in-memory dense embedding matrix (`num_nodes x dim`) into a [`VectorSet`].
pub fn load_vectors(
    flat_data: &[f32],
    dim: usize,
    node_names: Option<Vec<String>>,
) -> Result<VectorSet> {
    Ok(VectorSet::from_raw(core_load_vectors(
        flat_data, dim, node_names,
    )?))
}
