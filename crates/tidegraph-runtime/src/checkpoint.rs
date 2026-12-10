//! Atomic tile-level checkpoint manifest supporting crash-resilient resumption of long graph builds.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tidegraph_core::Result;

/// Persistent manifest recording completed anchor tiles during out-of-core / distributed graph construction.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointManifest {
    /// Total number of anchor tiles in the job.
    pub total_tiles: usize,
    /// Number of nodes per tile (`tile_nodes`).
    pub tile_nodes: usize,
    /// Configured Top-K neighbors per node.
    pub top_k: usize,
    /// Configured similarity threshold $\tau$.
    pub threshold_tau: f32,
    /// Indices of anchor tiles whose output CSR chunks have been durably flushed to disk.
    pub completed_tiles: BTreeSet<usize>,
    /// Cumulative bytes read from disk or network shards.
    pub cumulative_io_bytes: u64,
}

impl CheckpointManifest {
    /// Load an existing manifest if parameters match, or initialize a clean manifest at `manifest_path`.
    pub fn load_or_init(
        manifest_path: &Path,
        total_tiles: usize,
        tile_nodes: usize,
        top_k: usize,
        threshold_tau: f32,
    ) -> Result<Self> {
        if manifest_path.exists() {
            let content = fs::read_to_string(manifest_path)?;
            if let Ok(existing) = serde_json::from_str::<Self>(&content) {
                if existing.total_tiles == total_tiles
                    && existing.tile_nodes == tile_nodes
                    && existing.top_k == top_k
                    && (existing.threshold_tau - threshold_tau).abs() < 1e-6
                {
                    return Ok(existing);
                }
            }
        }

        let fresh = Self {
            total_tiles,
            tile_nodes,
            top_k,
            threshold_tau,
            completed_tiles: BTreeSet::new(),
            cumulative_io_bytes: 0,
        };
        fresh.save_atomic(manifest_path)?;
        Ok(fresh)
    }

    /// Pure boolean query checking whether `tile_idx` already finished in a prior run.
    #[inline]
    pub fn is_tile_completed(&self, tile_idx: usize) -> bool {
        self.completed_tiles.contains(&tile_idx)
    }

    /// Record completion of `tile_idx` and atomically persist via write-temp-and-rename.
    pub fn mark_tile_completed(
        &mut self,
        manifest_path: &Path,
        tile_idx: usize,
        io_bytes_delta: u64,
    ) -> Result<()> {
        self.completed_tiles.insert(tile_idx);
        self.cumulative_io_bytes = self.cumulative_io_bytes.saturating_add(io_bytes_delta);
        self.save_atomic(manifest_path)
    }

    /// Write JSON to a sibling `.tmp` file and atomically rename over `manifest_path`.
    pub fn save_atomic(&self, manifest_path: &Path) -> Result<()> {
        if let Some(parent) = manifest_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp_path: PathBuf = manifest_path.with_extension("json.tmp");
        let payload = serde_json::to_vec_pretty(self)?;
        fs::write(&tmp_path, payload)?;
        fs::rename(&tmp_path, manifest_path)?;
        Ok(())
    }
}
