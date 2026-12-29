//! Worker-local immutable Top-K inputs. A job installs its dictionary and
//! candidates once, then submits only the indices of the owned source tiles.
pub(crate) mod ipc;
mod worker;
use serde::{Deserialize, Serialize};
use std::ops::Range;
use tg_backend::{KernelOp, SimilarityMode, TopKInput, TopKRequest, VectorPrecision};
use tg_core::{Error, Result, artifact::Fingerprint};
pub(crate) use worker::Workers;

#[cfg(test)]
mod tests;

/// Logical traffic of acknowledged phases, independent of Flight retransmits.
/// One input page delivered to P workers is counted P times.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct TopKStats {
    pub candidate_pages: u64,
    pub dictionary_pages: u64,
    pub installed_bytes: u64,
    /// Anchor tiles actually evaluated, excluding restored IPC tiles.
    pub anchor_tasks: u64,
    pub checkpoint_hits: u64,
    pub task_bytes: u64,
    pub result_pages: u64,
    pub result_bytes: u64,
    pub partition_receipts: u64,
    pub receipt_bytes: u64,
}

pub(crate) const VERSION: u16 = 2;
pub(crate) const PAGE_ROWS: usize = 65536;

pub(crate) fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(format!("distributed Top-K: {reason}"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum Method {
    Jaccard,
    MinHash { seed: u64 },
    Cosine { precision: VectorPrecision },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Plan {
    pub version: u16,
    pub job: u64,
    pub nodes: usize,
    pub width: usize,
    pub tile_nodes: usize,
    pub page_nodes: usize,
    pub workers: usize,
    pub method: Method,
    pub top_k: usize,
    pub threshold_tau: f32,
}

impl Plan {
    pub fn new(job: u64, world: usize, request: TopKRequest<'_>) -> Result<Self> {
        let (nodes, width, method) = match request.input {
            TopKInput::Features { view, mode, seed } => (
                view.num_nodes(),
                view.idf_weights().len(),
                match mode {
                    SimilarityMode::Exact => Method::Jaccard,
                    SimilarityMode::ApproxDoph => Method::MinHash { seed },
                },
            ),
            TopKInput::Vectors { vectors, precision } => {
                (vectors.num_nodes, vectors.dim, Method::Cosine { precision })
            }
        };
        if world == 0 || request.tile_nodes == 0 {
            return Err(invalid("empty worker group or zero tile size"));
        }
        // Transport batches many small compute tiles. Keep the common
        // page near 4 MiB even for high-dimensional vector sets.
        let target = 4usize << 20;
        let page_limit = match request.input {
            TopKInput::Vectors { .. } => target / width.saturating_mul(4).saturating_add(4),
            TopKInput::Features {
                view: tg_model::FeatureView::InMemory(data),
                ..
            } => {
                let degree = data.degrees.iter().copied().max().unwrap_or(0) as usize;
                target / degree.saturating_mul(4).saturating_add(16)
            }
            TopKInput::Features {
                view: tg_model::FeatureView::DiskSharded(data),
                ..
            } => {
                // Batch small on-disk shards. A large shard is already the
                // indivisible read unit even when a shorter slice is requested.
                let largest = data.tile_read_bound(data.tile_nodes)?.max(1);
                (target / largest).max(1).saturating_mul(data.tile_nodes)
            }
        }
        .clamp(1, PAGE_ROWS);
        let tile_nodes = request
            .tile_nodes
            .min(nodes.div_ceil(world).max(1))
            .min(page_limit);
        let page_nodes = (page_limit / tile_nodes) * tile_nodes;
        let plan = Self {
            version: VERSION,
            job,
            nodes,
            width,
            tile_nodes,
            page_nodes,
            workers: world.min(nodes.div_ceil(tile_nodes)),
            method,
            top_k: request.top_k,
            threshold_tau: request.threshold_tau,
        };
        if nodes != 0 {
            plan.check()?;
        }
        Ok(plan)
    }

    fn check(&self) -> Result<()> {
        let dense = matches!(self.method, Method::Cosine { .. });
        let min = if dense { -1. } else { 0. };
        if self.version != VERSION
            || self.nodes == 0
            || self.nodes > u32::MAX as usize
            || self.width > u32::MAX as usize
            || (dense && self.width == 0)
            || self.top_k == 0
            || self.top_k > u32::MAX as usize
            || !(min..=1.).contains(&self.threshold_tau)
            || !(1..=PAGE_ROWS.min(self.nodes)).contains(&self.tile_nodes)
            || !(self.tile_nodes..=PAGE_ROWS).contains(&self.page_nodes)
            || !self.page_nodes.is_multiple_of(self.tile_nodes)
            || self.workers == 0
            || self.workers > self.tiles()
        {
            return Err(invalid("invalid plan dimensions or parameters"));
        }
        Ok(())
    }

    fn op(self) -> KernelOp {
        match self.method {
            Method::Jaccard => KernelOp::Jaccard,
            Method::MinHash { .. } => KernelOp::MinHash,
            Method::Cosine { .. } => KernelOp::CosineKnn,
        }
    }

    pub fn tiles(self) -> usize {
        self.nodes.div_ceil(self.tile_nodes)
    }

    pub fn range(self, index: usize) -> Result<Range<usize>> {
        if index >= self.tiles() {
            return Err(invalid("tile outside plan"));
        }
        let start = index * self.tile_nodes;
        Ok(start..start.saturating_add(self.tile_nodes).min(self.nodes))
    }

    pub fn pages(self) -> usize {
        self.nodes.div_ceil(self.page_nodes)
    }

    pub fn page(self, index: usize) -> Result<Range<usize>> {
        if index >= self.pages() {
            return Err(invalid("page outside plan"));
        }
        let start = index * self.page_nodes;
        Ok(start..start.saturating_add(self.page_nodes).min(self.nodes))
    }

    pub fn dictionary(self) -> usize {
        if matches!(self.method, Method::Cosine { .. }) {
            0
        } else {
            self.width.div_ceil(PAGE_ROWS)
        }
    }

    pub fn identity(&self) -> Result<String> {
        let mut hash = Fingerprint::new("tg/topk/plan/v1");
        hash.bytes(&serde_json::to_vec(self)?);
        Ok(hash.finish())
    }
}

// All workers must acknowledge the same ordered sequence of typed Arrow
// pages, including seed, mode, dictionary, partitioning and job generation.
pub(crate) fn page_id(bytes: &[u8]) -> String {
    let mut hash = Fingerprint::new("tg/topk/page/v1");
    hash.bytes(bytes);
    hash.finish()
}

pub(crate) fn advance(previous: &str, page: &str) -> String {
    let mut hash = Fingerprint::new("tg/topk/inputs/v1");
    hash.bytes(previous.as_bytes());
    hash.bytes(page.as_bytes());
    hash.finish()
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Start {
    pub plan: Plan,
    pub rank: usize,
    pub output: Option<tg_core::SharedOutput>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Task<'a> {
    pub version: u16,
    pub job: u64,
    pub index: usize,
    pub snapshot: &'a str,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Completion {
    pub kernel: String,
    pub checkpoint_hits: usize,
    pub snapshot: String,
    pub partition: tg_core::SealedPartition,
}

pub(crate) fn capacity<T>(entries: usize) -> Result<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(entries)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    Ok(data)
}
