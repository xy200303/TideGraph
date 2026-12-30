//! Streaming Top-K graph construction contracts, planner entry points, and submodule wiring.

use super::{
    BuildInput, BuildOpts, Error, FeatureSet, Graph, Inputs, Result, SimilarityMode,
    TopKHeapWorkspace, TopKInput, TopKPartition, TopKPlan, TopKRequest, VectorPrecision, VectorSet,
    compare_block, feature_op, plan::Admission, produce, shared, shared_checkpoints,
};
use crate::ExecutionPlanner;
use tg_backend::{Engine, KernelOp, KernelPlugin, update_row_topk_heap_inplace};
use tg_core::{CancellationToken, StreamingGraphArWriter, artifact::Fingerprint};

mod binding;
mod execute;
mod io;
mod pages;
mod publish;
mod remote_rules;
mod rules;

use binding::{Binding, BoundKernel, bind};
pub use pages::{RuleColumn, RulePageStats};
use publish::OutputJob;

pub(super) type VectorReader<'a> = dyn Fn(usize, &mut [f32]) -> Result<usize> + Sync + 'a;

/// Sources must be immutable for the duration of a build. IDs are contiguous
/// from zero. Reader-owned I/O buffers are outside the planner's allocations.
#[derive(Clone, Copy)]
pub enum TopKSource<'a> {
    /// Stream directed rule results from borrowed, immutable node columns.
    /// Use BuildOpts::from_rule to preserve the score threshold, K and tiling.
    Rule {
        nodes: &'a tg_backend::NodeFeatureTable,
        spec: &'a tg_backend::EdgeKernelSpec,
    },
    /// Single-pass scalar column readers. Stage immutable indexed pages
    /// next to the output, retaining only two pages and a block directory.
    RuleBlocks {
        num_nodes: usize,
        columns: &'a [RuleColumn<'a>],
        spec: &'a tg_backend::EdgeKernelSpec,
    },
    /// Existing resident or sharded feature rows for exact Jaccard or seeded MinHash.
    Features {
        features: &'a FeatureSet,
        mode: SimilarityMode,
    },
    /// Reuse normalized input without renormalization or a second dense matrix.
    Normalized(&'a VectorSet),
    /// Read every candidate for the requested source range. Without checkpoints
    /// each range is requested once. With checkpoints the reader must replay.
    Scores {
        num_nodes: usize,
        read: &'a dyn Fn(&mut ScoredRows<'_>) -> Result<()>,
    },
    /// Frozen raw vectors from a pinned revision. Copy the source node mapping
    /// and bind checkpoints to the exact training receipt.
    FrozenEmbeddings {
        graph: &'a Graph,
        snapshot: &'a crate::TrainingSnapshot,
    },
    /// Fill aligned, row-major, raw f32 vectors starting at a global row.
    /// Return the number of scalar values filled. Each block must be replayable.
    Cosine {
        num_nodes: usize,
        dim: usize,
        read: &'a VectorReader<'a>,
    },
}

pub struct ScoredRows<'a> {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) nodes: usize,
    pub(super) threshold: f32,
    pub(super) heap: Option<&'a mut TopKHeapWorkspace>,
    pub(super) fingerprint: Option<Fingerprint>,
    pub(super) cancel: &'a CancellationToken,
}

impl ScoredRows<'_> {
    pub fn source_range(&self) -> std::ops::Range<usize> {
        self.start..self.end
    }

    /// Retain at most one score per destination, preferring the best finite
    /// score, then the smaller destination ID. Self matches do not participate.
    #[inline]
    pub fn offer(&mut self, source: usize, destination: usize, score: f32) -> Result<()> {
        if !self.source_range().contains(&source) || destination >= self.nodes || !score.is_finite()
        {
            return Err(Error::InvalidArgument(
                "invalid candidate row, destination or score".into(),
            ));
        }
        self.cancel.check()?;
        if let Some(h) = &mut self.fingerprint {
            h.number(source as u64);
            h.number(destination as u64);
            h.number(u64::from(score.to_bits()));
        }
        if let Some(ws) = self.heap.as_deref_mut() {
            let row = source - self.start;
            let k = ws.top_k;
            update_row_topk_heap_inplace(
                k,
                &mut ws.entries[row * k..(row + 1) * k],
                &mut ws.lengths[row],
                source as u32,
                destination as u32,
                score,
                self.threshold,
            );
        }
        Ok(())
    }
}

pub struct TopKExecution {
    pub graph: Graph,
    pub plan: TopKPlan,
    pub partitions: Vec<TopKPartition>,
    pub written_tiles: usize,
    pub checkpoint_hits: usize,
    /// Directed choices before optional symmetrization.
    pub largest_tile_edges: usize,
    /// Largest combined forward and reverse bucket observed during pairing.
    pub pair_bucket_peak_entries: usize,
    /// Observed CSR payload of the largest locally committed partition.
    pub local_tile_peak_bytes: Option<usize>,
    /// Prepared comparison inputs, including a pending prefetched tile.
    /// Excludes caller storage, transient file decoding and resident source tables.
    pub local_input_peak_bytes: Option<usize>,
    /// Reusable candidate heap and occupied lengths, including spare capacity.
    pub local_heap_peak_bytes: Option<usize>,
    /// Private kernel arrays, when the kernel reports them. Zero is measured.
    pub local_kernel_peak_bytes: Option<usize>,
    pub rule_pages: Option<RulePageStats>,
}

pub(super) fn disk_graph(
    source: TopKSource<'_>,
    opts: &BuildOpts,
    engine: Engine,
) -> Result<Graph> {
    Ok(ExecutionPlanner::default()
        .build_top_k_stream(source, opts, Some(engine), &CancellationToken::default())?
        .graph)
}

impl ExecutionPlanner {
    /// Resolve a build without reading vectors, creating output or taking quota.
    pub fn plan_top_k_stream(
        &self,
        source: TopKSource<'_>,
        opts: &BuildOpts,
        engine: Option<Engine>,
    ) -> Result<TopKPlan> {
        Ok(bind(source, opts, engine)?.plan)
    }

    /// Run a Top-K build. A successful return owns a read-only disk catalog.
    /// Failed and cancelled jobs never publish a partially written graph.
    pub fn build_top_k_stream(
        &self,
        source: TopKSource<'_>,
        opts: &BuildOpts,
        engine: Option<Engine>,
        cancel: &CancellationToken,
    ) -> Result<TopKExecution> {
        cancel.check()?;
        let Binding {
            plan,
            projection,
            kernel,
            cluster,
            opts: effective,
        } = bind(source, opts, engine)?;
        let opts = &effective;
        let n = plan.num_nodes;
        let size = plan.tile_nodes;
        let admission = plan.admit(self.worker_budget(), opts)?;
        let path = opts
            .out_dir
            .as_deref()
            .ok_or_else(|| Error::InvalidArgument("missing output directory".into()))?;
        let output = StreamingGraphArWriter::new(path, n, size)?;
        let job = OutputJob {
            projection,
            embeddings: match source {
                TopKSource::FrozenEmbeddings { snapshot, .. } => Some(snapshot),
                _ => None,
            },
            cluster,
            output,
            admission,
            opts,
            cancel,
        };
        match kernel {
            BoundKernel::Remote(source) => job.remote(source),
            BoundKernel::Rule(program) => job.rules(program),
            BoundKernel::Pages(program) => job.rule_pages(program),
            BoundKernel::Features(features, mode, kernel) => {
                job.features(features, mode, kernel.as_ref())
            }
            BoundKernel::Normalized(vectors, kernel) => job.normalized(vectors, kernel.as_ref()),
            BoundKernel::Vectors(read, dim, kernel) => {
                job.vectors(read, dim, kernel.as_ref(), kernel.name())
            }
            BoundKernel::Embeddings(graph, snapshot, kernel) => {
                if let Some(catalog) = graph.as_disk_catalog_arc() {
                    job.output.write_catalog_names(&catalog, cancel)?;
                } else if let Some(names) = &graph.as_csr()?.node_names {
                    job.output.write_node_names(names)?;
                }
                job.output
                    .write_training_receipt(&serde_json::to_vec(snapshot.checkpoint())?)?;
                job.vectors(
                    &|first, out| snapshot.read_embeddings(first, out, cancel),
                    snapshot.checkpoint().revision.width,
                    kernel.as_ref(),
                    &snapshot.embedding_key(kernel.name()),
                )
            }
            BoundKernel::Scores(read) => job.scores(read),
        }
    }
}
