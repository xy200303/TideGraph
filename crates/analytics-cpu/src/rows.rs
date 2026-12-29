//! A row borrow lasts until the next read. Static dispatch keeps storage
//! decisions outside the edge loop in both traversal and iterative kernels.
use tg_core::{CsrGraph, Result, catalog::ChunkWindow};

pub(super) trait Rows {
    fn row(&mut self, node: usize) -> Result<(&[u32], &[f32])>;
}
impl Rows for &CsrGraph {
    #[inline]
    fn row(&mut self, node: usize) -> Result<(&[u32], &[f32])> {
        let s = self.indptr[node] as usize;
        let e = self.indptr[node + 1] as usize;
        Ok((&self.indices[s..e], &self.weights[s..e]))
    }
}
impl Rows for ChunkWindow<'_> {
    #[inline]
    fn row(&mut self, node: usize) -> Result<(&[u32], &[f32])> {
        ChunkWindow::row(self, node)
    }
}
