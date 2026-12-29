use std::path::PathBuf;
use tg_backend::{DEFAULT_DOPH_SEED, VectorPrecision};

/// Options controlling streaming Top-K graph construction (`build_jaccard`, `build_minhash`, `build_cosine_knn`).
#[derive(Debug, Clone)]
pub struct BuildOpts {
    /// Maximum highest-similarity neighbors kept per node (`K`).
    pub top_k: usize,
    /// Combine completed per-source choices. Never changes candidate scoring.
    pub neighbors: tg_core::NeighborPolicy,
    /// Minimum similarity threshold $\tau$.
    pub threshold_tau: f32,
    /// Number of nodes per streaming tile (`tile_nodes`; defaults to `250_000`).
    pub tile_nodes: usize,
    /// Parent of content-addressed Arrow IPC checkpoints. For Flight GraphAr
    /// output, this must equal the granted shared output parent.
    pub work_dir: Option<PathBuf>,
    /// Optional Apache GraphAr output directory (`out_dir`) for persistent chunked Parquet output.
    pub out_dir: Option<PathBuf>,
    /// Write source ranges to a new GraphAr directory and return a disk-backed [`crate::Graph`].
    pub return_disk_scanned: bool,
    /// Numerical storage precision for `build_cosine_knn` (`VectorPrecision::F32` or `VectorPrecision::F16`).
    pub precision: VectorPrecision,
    /// DOPH seed used for local and shared MinHash builds.
    pub minhash_seed: u64,
}

impl Default for BuildOpts {
    fn default() -> Self {
        Self {
            top_k: 32,
            neighbors: tg_core::NeighborPolicy::Directed,
            threshold_tau: 0.30,
            tile_nodes: 250_000,
            work_dir: None,
            out_dir: None,
            return_disk_scanned: false,
            precision: VectorPrecision::F32,
            minhash_seed: DEFAULT_DOPH_SEED,
        }
    }
}

impl BuildOpts {
    /// Construct [`BuildOpts`] with `top_k` and `threshold_tau`.
    pub fn new(top_k: usize, threshold_tau: f32) -> Self {
        Self {
            top_k,
            threshold_tau,
            ..Self::default()
        }
    }

    /// Use the rule as the only source of scoring parameters. Add an output
    /// path and, optionally, a checkpoint root before submitting.
    pub fn from_rule(spec: &tg_backend::EdgeKernelSpec) -> Self {
        Self {
            top_k: spec.top_k,
            neighbors: if spec.direction == tg_backend::EdgeDirectionMode::Undirected {
                tg_core::NeighborPolicy::Union
            } else {
                tg_core::NeighborPolicy::Directed
            },
            threshold_tau: spec.threshold_tau,
            tile_nodes: spec.tile_nodes,
            return_disk_scanned: true,
            ..Self::default()
        }
    }

    /// Keep directed choices, the undirected union, or mutual choices only.
    pub fn with_neighbors(mut self, neighbors: tg_core::NeighborPolicy) -> Self {
        self.neighbors = neighbors;
        self
    }

    /// Configure tile shard size (`tile_nodes`).
    pub fn with_tile_nodes(mut self, tile_nodes: usize) -> Self {
        self.tile_nodes = tile_nodes.max(1);
        self
    }

    /// Select a deterministic DOPH seed for MinHash construction.
    pub fn with_minhash_seed(mut self, seed: u64) -> Self {
        self.minhash_seed = seed;
        self
    }

    /// Enable checkpoints in the given root. Other jobs and caller files are preserved.
    pub fn with_work_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.work_dir = Some(dir.into());
        self
    }

    /// Configure persistent Apache GraphAr chunked Parquet output directory.
    pub fn with_out_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.out_dir = Some(dir.into());
        self
    }

    /// Request a disk-backed [`crate::Graph`] without assembling the full CSR.
    /// Requires [`Self::with_out_dir`] and a backend that can publish source ranges.
    pub fn with_disk_scanned_output(mut self, disk_scanned: bool) -> Self {
        self.return_disk_scanned = disk_scanned;
        self
    }

    /// Select half-precision (`f16` packed storage, `f32` accumulation) or full `f32` for `build_cosine_knn`.
    pub fn with_precision(mut self, precision: VectorPrecision) -> Self {
        self.precision = precision;
        self
    }

    /// Convenience toggle for half-precision (`f16`) `build_cosine_knn`.
    pub fn with_f16(mut self, enable_f16: bool) -> Self {
        self.precision = if enable_f16 {
            VectorPrecision::F16
        } else {
            VectorPrecision::F32
        };
        self
    }
}
