//! Distributed construction borrows read-only inputs. Output directories,
//! credentials and local checkpoint paths stay with the runtime.
use crate::{
    AnalyticsPlugin, EdgeKernelSpec, Engine, NodeFeatureTable, SimilarityMode, VectorPrecision,
};
use std::{ops::Range, path::Path};
use tg_core::{
    CancellationToken, CsrGraph, DenseVectorSet, Error, PartitionReceipt, Result,
    StreamingGraphArWriter,
};
use tg_model::FeatureView;

/// Immutable inputs and numerical choices for a remote resident build.
/// The runtime owns any names, filesystem paths and result publication.
#[derive(Clone, Copy)]
pub enum TopKInput<'a> {
    Features {
        view: FeatureView<'a>,
        mode: SimilarityMode,
        seed: u64,
    },
    Vectors {
        vectors: &'a DenseVectorSet,
        precision: VectorPrecision,
    },
}

#[derive(Clone, Copy)]
pub struct TopKRequest<'a> {
    /// Only for GraphAr output. Workers use their own output grant, never a remote path.
    pub shared_checkpoints: bool,
    pub input: TopKInput<'a>,
    pub top_k: usize,
    pub threshold_tau: f32,
    pub tile_nodes: usize,
}

/// Assign one more tile to each of the first remainder ranks.
pub fn top_k_range(tiles: usize, workers: usize, rank: usize) -> Result<Range<usize>> {
    if rank >= workers || workers > tiles {
        return Err(Error::InvalidArgument(
            "unexpected Top-K worker rank".into(),
        ));
    }
    let per_worker = tiles / workers;
    let remainder = tiles % workers;
    let start = rank * per_worker + rank.min(remainder);
    Ok(start..start + per_worker + usize::from(rank < remainder))
}

/// A verified partition and the kernel that actually executed its tasks.
pub struct TopKReceipt {
    pub partition: PartitionReceipt,
    pub kernel: String,
    pub checkpoint_hits: usize,
}

pub struct TopKLayout {
    pub workers: usize,
    pub tile_nodes: usize,
}

/// Conservative scratch allowance per active Jaccard worker, independent of
/// the process hosting the kernel. The prefix index coexists with its input.
pub fn jaccard_scratch_bytes(
    kernel: &str,
    rows: usize,
    entities: usize,
    block_bytes: usize,
) -> Result<usize> {
    let workers = rayon::current_num_threads().min(rows);
    if kernel == "cpu_simd" {
        // One in-place CSR prefix index plus at most one mark and one
        // candidate per incoming row per active worker.
        return entities
            .saturating_add(1)
            .saturating_mul(size_of::<usize>())
            .saturating_add(block_bytes)
            .checked_add(workers.saturating_mul(rows.saturating_mul(8)))
            .ok_or_else(|| Error::InvalidArgument("Top-K build size overflow".into()));
    }
    let bytes = if kernel == "cpu_roaring" {
        entities
            .saturating_mul(128)
            .saturating_add(block_bytes.saturating_mul(16))
    } else {
        entities
            .saturating_mul(3 * size_of::<usize>())
            .saturating_add(size_of::<usize>())
            .saturating_add(block_bytes)
    };
    bytes
        .checked_add(workers.saturating_mul(1024usize.saturating_add(rows.saturating_mul(12))))
        .ok_or_else(|| Error::InvalidArgument("Top-K build size overflow".into()))
}

pub fn top_k_writer_bytes(rows: usize, top_k: usize) -> Result<usize> {
    (8usize << 20)
        .checked_add(rows.saturating_mul(top_k).saturating_mul(48))
        .and_then(|n| n.checked_add(rows.saturating_mul(32)))
        .ok_or_else(|| Error::InvalidArgument("Top-K build size overflow".into()))
}

/// One projected, ordered scalar RecordBatch per tile. The coordinator
/// consumes the reader once and never forwards a caller path to a worker.
pub struct RulePages<'a> {
    /// Allow owner-local tile recovery only under the leased output root.
    pub shared_checkpoints: bool,
    pub nodes: usize,
    pub spec: &'a EdgeKernelSpec,
    pub read: &'a dyn Fn(usize, usize) -> Result<arrow_array::RecordBatch>,
}

/// Pluggable multi-worker similarity & KNN graph construction hook (implemented by `tg-distributed`).
pub trait DistributedFeatureBuilder: AnalyticsPlugin {
    /// Shared-address workers may borrow inputs and publish into the same
    /// private output stage. A remote plugin has no access to these paths.
    fn shared_top_k(&self) -> Option<(usize, Engine)> {
        None
    }

    /// Join all partitions before returning, including on worker failure.
    fn dispatch_top_k(
        &self,
        _workers: usize,
        _run: &(dyn Fn(usize) -> Result<()> + Sync),
    ) -> Result<()> {
        Err(Error::BackendUnsupported {
            backend: self.name().into(),
            algorithm: "partitioned_top_k".into(),
            reason: "shared row partitions are unavailable".into(),
        })
    }

    /// Return a resident CSR. The builder must preserve the requested
    /// scoring algorithm and validate each result against its input job.
    fn build_top_k(&self, request: TopKRequest<'_>) -> Result<CsrGraph>;

    /// Preflight checks the coordinator path without contacting workers.
    fn top_k_layout(&self, request: TopKRequest<'_>, destination: &Path) -> Result<TopKLayout>;

    /// Each worker verifies its local write grant before candidate upload.
    fn write_top_k(
        &self,
        request: TopKRequest<'_>,
        writer: &mut StreamingGraphArWriter,
        cancel: &CancellationToken,
    ) -> Result<Vec<TopKReceipt>>;

    fn rule_workers(&self, _destination: &Path) -> Result<usize> {
        Err(Error::BackendUnsupported {
            backend: self.name().into(),
            algorithm: "rule_pages".into(),
            reason: "no shared rule output".into(),
        })
    }

    fn write_rule_pages(
        &self,
        _request: RulePages<'_>,
        _writer: &mut StreamingGraphArWriter,
        _cancel: &CancellationToken,
    ) -> Result<Vec<TopKReceipt>> {
        Err(Error::BackendUnsupported {
            backend: self.name().into(),
            algorithm: "rule_pages".into(),
            reason: "no shared rule output".into(),
        })
    }

    /// Return ordered, directed selections with global IDs. The coordinator
    /// owns final pairing, node names and computed properties.
    fn build_rule_choices(
        &self,
        nodes: &NodeFeatureTable,
        spec: &EdgeKernelSpec,
    ) -> Result<CsrGraph> {
        let _ = (nodes, spec);
        Err(Error::BackendUnsupported {
            backend: self.name().to_string(),
            algorithm: "build_edge_kernel".to_string(),
            reason: "programmable edge kernel is not supported on this distributed builder".into(),
        })
    }
}

/// Observed backing capacities of live buffers, independent of budget admission.
/// One counter update per prepared block or worker scratch, never per edge.
#[derive(Default)]
pub struct BufferPeak {
    live: std::sync::atomic::AtomicUsize,
    peak: std::sync::atomic::AtomicUsize,
}

#[must_use]
pub struct BufferLease<'a> {
    owner: &'a BufferPeak,
    bytes: usize,
}

impl BufferPeak {
    pub fn hold(&self, bytes: usize) -> BufferLease<'_> {
        use std::sync::atomic::Ordering::Relaxed;
        let live = self.live.fetch_add(bytes, Relaxed) + bytes;
        self.peak.fetch_max(live, Relaxed);
        BufferLease { owner: self, bytes }
    }

    pub fn peak_bytes(&self) -> usize {
        self.peak.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for BufferLease<'_> {
    fn drop(&mut self) {
        self.owner
            .live
            .fetch_sub(self.bytes, std::sync::atomic::Ordering::Relaxed);
    }
}
