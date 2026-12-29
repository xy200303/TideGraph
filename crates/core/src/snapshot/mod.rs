//! Tiered Micro-CSR lock-free MVCC graph snapshots (`ArcSwap`), Read-Your-Writes
//! `min_required_seq` watermark synchronization, automatic `u32` vertex hole compaction,
//! and multi-tenant idle space hibernation (`mmap` instant wakeup).
//!
//! Design:
//! - **L0 Base (`Arc<CsrGraph>`)**: Immutable 64B-aligned CSR holding bulk edges, optional
//!   `node_types`, `edge_types`, `edge_seq_ids`, and `timestamps_ms`. Never copied on delta writes.
//! - **L1 Micro-Segments (`Arc<Vec<Arc<MicroDeltaSegment>>>`)**: Each `apply_delta` batch seals its
//!   mutations into a tiny, immutable, destination-sorted [`MicroDeltaSegment`] (indexing both
//!   outgoing and incoming spans) and appends an `Arc` pointer to the segment list before swapping
//!   [`ArcSwap<GraphSnapshot>`]. Previous segments and `base` incur **zero byte copies**, and
//!   concurrent readers execute wait-free (`ArcSwap::load_full()`).
//! - **Background / Threshold Compaction & Hole Reclamation**: When `segments.len()` or total
//!   buffered delta edges reach threshold (or on explicit `compact`), `base + segments` merge into
//!   a fresh `Arc<CsrGraph>` without blocking active readers. When deleted vertices leave `> 50%`
//!   isolated internal `u32` holes, surviving vertices are optionally compacted back to `0..N_alive-1`
//!   and the space's `redb` dictionary is rewritten atomically.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

use ahash::{AHashMap, AHashSet};
use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};

use crate::EdgeCounts;
use crate::catalog::DiskGraphCatalog;

mod commit;
mod compact;
pub use commit::DeltaKeys;
mod counts;
#[cfg(test)]
mod edits_tests;
mod identity;
pub(crate) mod rows;
mod segment;
use crate::error::{Error, Result};
use crate::graph::CsrGraph;
use crate::meta_store::{LocalMetaStore, StoredSpaceManifest};
use crate::storage::{export_graph_ipc, import_graph_ipc_mmap};
pub use identity::EdgeIdentity;
mod removal_batch;
pub use removal_batch::RemovalBatch;
pub use segment::{DeltaEdgeRecord, MicroDeltaSegment};
mod hibernate;
mod manager;
mod pg_sync;
mod space;
mod view;

use manager::{ManagedSpaceEntry, SpaceResidency};
pub use manager::{ManagedSpaceInfo, SpaceManager};
use pg_sync::SpacePgSyncConfig;
pub use space::SnapshotSpace;
pub use view::{CompactionReport, GraphSnapshot, SnapshotRowScratch};

pub(super) fn now_unix_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}
