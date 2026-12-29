//! Opaque heap-allocated C99 handle wrappers and `tg_*_free` destructors.

use std::panic::{AssertUnwindSafe, catch_unwind};
use tg_runtime::{FeatureSet, Graph, ImplicitGraph, LocalMetaStore, VectorSet};

pub struct TgGraph {
    pub(crate) inner: Graph,
}

/// Opaque FFI handle wrapping rarity-ordered [`FeatureSet`].
pub struct TgFeatureSet {
    pub(crate) inner: FeatureSet,
}

/// Opaque FFI handle wrapping L2-normalized [`VectorSet`].
pub struct TgVectorSet {
    pub(crate) inner: VectorSet,
}

/// Opaque FFI handle wrapping zero-edge factorized [`ImplicitGraph`].
pub struct TgImplicitGraph {
    pub(crate) inner: ImplicitGraph,
}

/// Opaque FFI handle wrapping embedded pure-Rust `redb` [`LocalMetaStore`].
pub struct TgMetaStore {
    pub(crate) inner: LocalMetaStore,
}

/// Owned `u8` byte buffer allocated by Rust and freed via [`tg_byte_buffer_free`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_features_free(features: *mut TgFeatureSet) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !features.is_null() {
            unsafe {
                drop(Box::from_raw(features));
            }
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_vectors_free(vectors: *mut TgVectorSet) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !vectors.is_null() {
            unsafe {
                drop(Box::from_raw(vectors));
            }
        }
    }));
}

// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_free(graph: *mut TgGraph) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !graph.is_null() {
            unsafe {
                drop(Box::from_raw(graph));
            }
        }
    }));
}

// ============================================================================

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_implicit_graph_free(implicit_graph: *mut TgImplicitGraph) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !implicit_graph.is_null() {
            unsafe {
                drop(Box::from_raw(implicit_graph));
            }
        }
    }));
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_meta_store_free(store: *mut TgMetaStore) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !store.is_null() {
            unsafe {
                drop(Box::from_raw(store));
            }
        }
    }));
}
