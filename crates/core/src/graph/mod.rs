//! Core graph data structures: immutable CSR/CSC topology, Arrow views, sparse features, and dense vectors.

pub(crate) mod csc;
mod csr;
pub(crate) mod edges;
mod features;
pub(crate) mod pairing;
mod vectors;
mod view;

use crate::error::{Error, Result};
pub use csc::IncomingCscIndex;
pub use csr::CsrGraph;
pub use edges::EdgeColumns;
pub use features::{BipartiteFeatureSet, EntityTileShard};
pub use vectors::{DenseVectorSet, VectorTileShard};
pub use view::ArrowCsrView;

/// Test whether a compact 16-bit vertex or edge type passes a 64-bit register bitmask.
///
/// A mask of `0` or `u64::MAX` admits all types (`0..=u16::MAX`). For any other non-zero mask,
/// type `ty` is admitted iff `ty < 64 && ((mask >> ty) & 1) != 0`.
#[inline]
pub const fn type_mask_allows(ty: u16, mask: u64) -> bool {
    if mask == 0 || mask == u64::MAX {
        true
    } else if ty < 64 {
        ((mask >> ty) & 1) != 0
    } else {
        false
    }
}
