//! Replayable vector blocks and pre-scored candidates use the same partition
//! commits as the resident builders. One reader callback per block, never per edge.
use super::{BuildInput, FeatureSet, SimilarityMode, VectorSet, feature_op};
use super::{
    BuildOpts, Error, Graph, Inputs, Result, TopKHeapWorkspace, TopKPlan, VectorPrecision,
    compare_block, plan::Admission, produce,
};
use super::{TopKInput, TopKPartition, TopKRequest, shared};
use crate::{DistributedFeatureBuilder, ExecutionPlanner};
use std::sync::Arc;
use tg_backend::encode_doph_signatures;
use tg_backend::{Engine, KernelOp, KernelPlugin, update_row_topk_heap_inplace};
use tg_core::{
    CancellationToken, DenseVectorSet, StreamingGraphArWriter, VectorTileShard,
    artifact::Fingerprint,
};
use tg_model::FeatureView;

mod binding;
mod pages;
pub use pages::{RuleColumn, RulePageStats};
mod rules;
use binding::{Binding, BoundKernel, bind};

type VectorReader<'a> = dyn Fn(usize, &mut [f32]) -> Result<usize> + Sync + 'a;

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
    start: usize,
    end: usize,
    nodes: usize,
    threshold: f32,
    heap: Option<&'a mut TopKHeapWorkspace>,
    fingerprint: Option<Fingerprint>,
    cancel: &'a CancellationToken,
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

fn vector_block(
    start: usize,
    rows: usize,
    dim: usize,
    read: &VectorReader<'_>,
) -> Result<(Vec<f32>, String)> {
    let len = rows
        .checked_mul(dim)
        .ok_or_else(|| Error::InvalidArgument("vector block overflow".into()))?;
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    data.resize(len, 0.);
    if read(start, &mut data)? != len {
        return Err(Error::InvalidArgument(
            "short vector block or invalid element count".into(),
        ));
    }
    let mut h = Fingerprint::new("tg/raw-vector-block/v1");
    h.number(start as u64);
    h.number(rows as u64);
    h.number(dim as u64);
    for &value in &data {
        h.number(u64::from(value.to_bits()));
    }
    Ok((data, h.finish()))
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

impl<'a> TopKSource<'a> {
    pub(super) fn request(
        self,
        backend: &str,
        opts: &BuildOpts,
    ) -> Result<(TopKRequest<'a>, BuildInput<'a>)> {
        let shared_checkpoints = super::shared_checkpoints(backend, opts)?;
        let (input, labels) = match self {
            Self::Features { features, mode } => (
                TopKInput::Features {
                    view: features.view(),
                    mode,
                    seed: opts.minhash_seed,
                },
                BuildInput::Features(features),
            ),
            Self::Normalized(v) => (
                TopKInput::Vectors {
                    vectors: &v.inner,
                    precision: opts.precision,
                },
                BuildInput::Vectors(&v.inner),
            ),
            Self::FrozenEmbeddings { .. } => {
                return Err(tg_backend::unsupported_kernel_op(
                    backend,
                    KernelOp::CosineKnn,
                    "remote workers cannot access pinned training pages",
                ));
            }
            Self::Rule { .. } | Self::RuleBlocks { .. } => {
                return Err(tg_backend::unsupported_kernel_op(
                    backend,
                    KernelOp::StreamEdgeKernel,
                    "remote workers cannot commit rule partitions",
                ));
            }
            _ => {
                return Err(Error::BackendUnsupported {
                    backend: backend.into(),
                    algorithm: "stream_top_k".into(),
                    reason: "callback readers require local execution".into(),
                });
            }
        };
        Ok((
            TopKRequest {
                shared_checkpoints,
                input,
                top_k: opts.top_k,
                threshold_tau: opts.threshold_tau,
                tile_nodes: opts.tile_nodes,
            },
            labels,
        ))
    }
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

fn write_names(output: &StreamingGraphArWriter, input: BuildInput<'_>) -> Result<()> {
    let names = match input {
        BuildInput::Features(features) => match features.view() {
            FeatureView::InMemory(data) => data.node_names.as_deref(),
            FeatureView::DiskSharded(data) => {
                return output.copy_node_names_file(&data.cache_dir.join("node_names.txt"));
            }
        },
        BuildInput::Vectors(data) => data.node_names.as_deref(),
    };
    if let Some(names) = names {
        output.write_node_names(names)?;
    }
    Ok(())
}

/// Owns the only output stage and its reservation until commit or rollback.
struct OutputJob<'a> {
    embeddings: Option<&'a crate::TrainingSnapshot>,
    cluster: Option<Arc<dyn DistributedFeatureBuilder>>,
    output: StreamingGraphArWriter,
    admission: Admission,
    opts: &'a BuildOpts,
    cancel: &'a CancellationToken,
}

impl OutputJob<'_> {
    fn publish(
        mut self,
        partitions: Vec<TopKPartition>,
        pairs: Option<tg_core::PairBuckets>,
    ) -> Result<TopKExecution> {
        let cancel = self.cancel;
        cancel.check()?;
        if let Some(snapshot) = self.embeddings {
            snapshot.verify_embeddings(cancel)?;
        }
        let pair_bucket_peak_entries = pairs
            .as_ref()
            .map_or(0, tg_core::PairBuckets::largest_bucket_entries);
        let output = if let Some(pairs) = pairs {
            self.admission.admit_pairs(
                pair_bucket_peak_entries,
                pairs.sort_scratch_bytes()?,
                self.opts,
            )?;
            self.output.finish_pairs(pairs, cancel)?
        } else {
            self.output.finish_cancellable(true, cancel)?
        };
        let (catalog, plan) = self.admission.mount(output, self.opts)?;
        Ok(TopKExecution {
            graph: Graph::from_catalog(catalog),
            local_tile_peak_bytes: None,
            local_input_peak_bytes: None,
            local_heap_peak_bytes: None,
            local_kernel_peak_bytes: None,
            rule_pages: None,
            written_tiles: partitions.iter().map(|p| p.tiles).sum(),
            pair_bucket_peak_entries,
            largest_tile_edges: partitions
                .iter()
                .map(|p| p.largest_tile_edges)
                .max()
                .unwrap_or(0),
            checkpoint_hits: partitions.iter().map(|p| p.checkpoint_hits).sum(),
            partitions,
            plan,
        })
    }

    fn remote(mut self, source: TopKSource<'_>) -> Result<TopKExecution> {
        let builder = self
            .cluster
            .as_ref()
            .ok_or_else(|| Error::Internal("missing cluster".into()))?;
        let (request, labels) = source.request(builder.name(), self.opts)?;
        write_names(&self.output, labels)?;
        let receipts = builder.write_top_k(request, &mut self.output, self.cancel)?;
        let partitions = shared::accept(
            &self.admission.plan,
            &mut self.output,
            self.cancel,
            receipts,
        )?;
        self.publish(partitions, None)
    }

    fn pairs<T: Send>(
        self,
        inputs: &Inputs,
        prepare: impl Fn(usize) -> Result<T> + Sync,
        capacity: impl Fn(&T) -> usize + Sync,
        compare: impl Fn(&T, &T, &mut TopKHeapWorkspace) -> Result<()> + Sync,
    ) -> Result<TopKExecution> {
        let count = self.admission.plan.tiles;
        let cancel = self.cancel;
        if self.cluster.is_some() {
            return self.rows(inputs, |i, ws| {
                compare_block(i, count, &prepare, &compare, ws, cancel)
            });
        }
        let peak = tg_backend::build::BufferPeak::default();
        // The lease follows the prepared arrays through the rendezvous channel.
        // A comparison against the anchor itself borrows its one existing lease.
        let load = |index| {
            let tile = prepare(index)?;
            let held = peak.hold(capacity(&tile));
            Ok((tile, held))
        };
        let mut result = self.write(inputs, |i, ws| {
            compare_block(
                i,
                count,
                &load,
                &|a, b, heap| compare(&a.0, &b.0, heap),
                ws,
                cancel,
            )
        })?;
        result.local_input_peak_bytes = Some(peak.peak_bytes());
        Ok(result)
    }

    fn rows(
        mut self,
        inputs: &Inputs,
        fill: impl Fn(usize, &mut TopKHeapWorkspace) -> Result<()> + Sync,
    ) -> Result<TopKExecution> {
        let cancel = self.cancel;
        if let Some(builder) = &self.cluster {
            if self.opts.neighbors != tg_core::NeighborPolicy::Directed {
                let (partitions, pairs) = shared::write_pairs(
                    builder.as_ref(),
                    &self.admission.plan,
                    &self.output,
                    inputs,
                    self.opts,
                    cancel,
                    fill,
                )?;
                return self.publish(partitions, Some(pairs));
            }
            let partitions = shared::write(
                builder.as_ref(),
                &self.admission.plan,
                &mut self.output,
                inputs,
                self.opts,
                cancel,
                fill,
            )?;
            self.publish(partitions, None)
        } else {
            self.write(inputs, fill)
        }
    }

    fn features(
        self,
        features: &FeatureSet,
        mode: SimilarityMode,
        kernel: &dyn KernelPlugin,
    ) -> Result<TopKExecution> {
        let (opts, cancel, output) = (self.opts, self.cancel, &self.output);
        let (n, size) = (features.num_nodes(), opts.tile_nodes);
        let inputs = Inputs::open(
            BuildInput::Features(features),
            opts,
            feature_op(mode),
            kernel.name(),
        )?;
        write_names(output, BuildInput::Features(features))?;
        let load = |index: usize| {
            cancel.check()?;
            let start = index * size;
            let tile = features.slice_tile(start, size.min(n - start))?;
            inputs.verify(index, &tile)?;
            Ok(tile)
        };
        let idf = features.idf_weights();

        match mode {
            SimilarityMode::Exact => self.pairs(
                &inputs,
                load,
                |tile| {
                    tile.indptr.capacity() * size_of::<i64>()
                        + tile.indices.capacity() * size_of::<u32>()
                        + tile.degrees.capacity() * size_of::<u32>()
                        + tile.node_weight_sums.capacity() * size_of::<f32>()
                },
                |a, b, ws| kernel.jaccard_tile(a, b, idf, opts.threshold_tau, ws),
            ),
            SimilarityMode::ApproxDoph => self.pairs(
                &inputs,
                |i| encode_doph_signatures(&load(i)?, idf, opts.minhash_seed),
                |tile| {
                    tile.signatures.capacity() * size_of::<u64>()
                        + tile.is_empty_node.capacity() * size_of::<bool>()
                },
                |a, b, ws| kernel.minhash_tile(a, b, opts.threshold_tau, ws),
            ),
        }
    }

    fn normalized(self, vectors: &VectorSet, kernel: &dyn KernelPlugin) -> Result<TopKExecution> {
        let (opts, cancel, output) = (self.opts, self.cancel, &self.output);
        let (n, size) = (vectors.num_nodes(), opts.tile_nodes);
        let inputs = Inputs::open(
            BuildInput::Vectors(&vectors.inner),
            opts,
            KernelOp::CosineKnn,
            kernel.name(),
        )?;
        write_names(output, BuildInput::Vectors(&vectors.inner))?;
        let prepare = |i: usize| {
            cancel.check()?;
            vectors.slice_tile(i * size, size.min(n - i * size))
        };

        self.cosine(&inputs, prepare, kernel)
    }

    fn vectors(
        self,
        read: &VectorReader<'_>,
        dim: usize,
        kernel: &dyn KernelPlugin,
        source_key: &str,
    ) -> Result<TopKExecution> {
        let (opts, cancel) = (self.opts, self.cancel);
        let (n, size) = (self.admission.plan.num_nodes, opts.tile_nodes);
        let load = |i: usize| {
            cancel.check()?;
            let start = i * size;
            vector_block(start, size.min(n - start), dim, read)
        };
        let inputs = Inputs::replay(opts, n, dim, source_key, true, |i| Ok(load(i)?.1))?;
        let prepare = |index| {
            let (data, digest) = load(index)?;
            inputs.verify_digest(index, &digest)?;
            let vectors = DenseVectorSet::normalize_owned(data, dim, None)?;
            Ok(VectorTileShard {
                start_node_id: (index * size) as u32,
                num_nodes: vectors.num_nodes,
                dim,
                normalized_data: vectors.normalized_data,
                is_zero_vec: vectors.is_zero_vec,
            })
        };

        self.cosine(&inputs, prepare, kernel)
    }

    fn cosine(
        self,
        inputs: &Inputs,
        prepare: impl Fn(usize) -> Result<VectorTileShard> + Sync,
        kernel: &dyn KernelPlugin,
    ) -> Result<TopKExecution> {
        let opts = self.opts;
        let compare = match opts.precision {
            VectorPrecision::F32 => KernelPlugin::cosine_knn_tile,
            VectorPrecision::F16 => KernelPlugin::cosine_knn_f16_tile,
        };
        self.pairs(
            inputs,
            prepare,
            |tile| {
                tile.normalized_data.capacity() * size_of::<f32>()
                    + tile.is_zero_vec.capacity() * size_of::<bool>()
            },
            |a, b, ws| compare(kernel, a, b, opts.threshold_tau, ws),
        )
    }

    fn scores(self, read: &dyn Fn(&mut ScoredRows<'_>) -> Result<()>) -> Result<TopKExecution> {
        let (opts, cancel) = (self.opts, self.cancel);
        let (n, size) = (self.admission.plan.num_nodes, opts.tile_nodes);

        let load = |index: usize, heap: Option<&mut TopKHeapWorkspace>| -> Result<Option<String>> {
            cancel.check()?;
            let start = index * size;
            let mut block = ScoredRows {
                start,
                end: start.saturating_add(size).min(n),
                nodes: n,
                threshold: opts.threshold_tau,
                heap,
                cancel,
                fingerprint: opts
                    .work_dir
                    .as_ref()
                    .map(|_| Fingerprint::new("tg/scored-rows/v1")),
            };
            read(&mut block)?;
            cancel.check()?;
            Ok(block.fingerprint.map(Fingerprint::finish))
        };
        let inputs = Inputs::replay(opts, n, 0, &self.admission.plan.kernel, false, |i| {
            load(i, None)?.ok_or_else(|| Error::Internal("missing candidate digest".into()))
        })?;
        self.write(&inputs, |i, ws| {
            if let Some(digest) = load(i, Some(ws))? {
                inputs.verify_digest(i, &digest)?;
            }
            Ok(())
        })
    }

    fn write(
        self,
        inputs: &Inputs,
        mut fill: impl FnMut(usize, &mut TopKHeapWorkspace) -> Result<()>,
    ) -> Result<TopKExecution> {
        let mut job = self;
        let (opts, cancel) = (job.opts, job.cancel);
        let mut pairs = job.output.pair_buckets(opts.neighbors)?;
        let mut written_tiles = 0;
        let mut largest_tile_edges = 0;
        let mut tile_peak_bytes = 0;
        let mut heap_peak_bytes = 0;
        let mut kernel_peak_bytes = None;
        let checkpoint_hits = produce(
            0..job.admission.plan.tiles,
            job.admission.plan.num_nodes,
            inputs,
            opts,
            cancel,
            |index, ws| {
                fill(index, ws)?;
                heap_peak_bytes = heap_peak_bytes.max(ws.capacity_bytes());
                kernel_peak_bytes = kernel_peak_bytes.max(ws.kernel_peak_bytes());
                Ok(())
            },
            |index, tile| {
                if let Some(buckets) = &mut pairs {
                    buckets.push(&job.output, index, &tile, cancel)?;
                } else {
                    job.output.write_tile(index, &tile)?;
                }
                largest_tile_edges = largest_tile_edges.max(tile.num_edges());
                tile_peak_bytes = tile_peak_bytes.max(
                    tile.indptr.capacity() * size_of::<i64>()
                        + tile.indices.capacity() * size_of::<u32>()
                        + tile.weights.capacity() * size_of::<f32>(),
                );
                written_tiles += 1;
                Ok(())
            },
        )?;
        // The scorer owns prepared rules, page buffers and the staging
        // file. Drop them before publication can return quota to other jobs.
        drop(fill);
        let mut result = job.publish(Vec::new(), pairs)?;
        result.local_tile_peak_bytes = Some(tile_peak_bytes);
        result.local_heap_peak_bytes = Some(heap_peak_bytes);
        result.local_kernel_peak_bytes = kernel_peak_bytes;
        result.written_tiles = written_tiles;
        result.checkpoint_hits = checkpoint_hits;
        result.largest_tile_edges = largest_tile_edges;
        Ok(result)
    }
}
