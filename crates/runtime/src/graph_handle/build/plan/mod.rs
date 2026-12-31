//! Admission for a row-block Top-K build. The input owner is
//! responsible for allocations outside the buffers passed to the reader.
use super::{BuildInput, BuildOpts, Error, Result, SimilarityMode};
use serde::Serialize;
use std::sync::Arc;
use tg_backend::NeighborCandidate;
use tg_core::{CatalogSource, DiskGraphCatalog, Headroom, Reservation, Resource, ResourceBudget};
use tg_model::FeatureView;

#[cfg(test)]
mod tests;

fn overflow() -> Error {
    Error::InvalidArgument("Top-K build size overflow".into())
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b).ok_or_else(overflow)
}
fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b).ok_or_else(overflow)
}

pub(super) fn vector_bytes(rows: usize, dim: usize) -> Result<usize> {
    if dim == 0 {
        return Err(Error::InvalidArgument(
            "vector dimension must be positive".into(),
        ));
    }
    mul(rows, add(mul(dim, 4)?, 1)?)
}

pub(super) fn feature_bytes(
    input: BuildInput<'_>,
    rows: usize,
    mode: SimilarityMode,
) -> Result<usize> {
    let BuildInput::Features(features) = input else {
        return Err(Error::Internal("expected feature source".into()));
    };
    if rows == 0 {
        return Ok(0);
    }
    let sparse = match features.view() {
        FeatureView::InMemory(data) => {
            let mut largest = 0;
            for start in (0..data.num_nodes).step_by(rows) {
                let end = start.saturating_add(rows).min(data.num_nodes);
                let entries = usize::try_from(data.indptr[end] - data.indptr[start])
                    .map_err(|_| overflow())?;
                largest = largest.max(entries);
            }
            add(add(mul(rows, 16)?, 8)?, mul(largest, 4)?)?
        }
        // During a cross-shard slice, allow for the mapping, Arrow arrays,
        // decoded shard, and growing output buffers including spare capacity.
        FeatureView::DiskSharded(catalog) => mul(6, catalog.tile_read_bound(rows)?)?,
    };
    match mode {
        SimilarityMode::Exact => Ok(sparse),
        SimilarityMode::ApproxDoph => add(sparse, mul(rows, 65)?),
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TopKPlan {
    pub kernel: String,
    /// None for local streaming. Worker-local engine choice is in kernel.
    pub cluster: Option<String>,
    /// Number of non-empty source owners. Buffer sizes below are per owner,
    /// metadata and peak_host_bytes cover the entire shared job.
    pub partition_workers: usize,
    pub num_nodes: usize,
    pub tile_nodes: usize,
    pub tiles: usize,
    pub top_k: usize,
    pub neighbors: tg_core::NeighborPolicy,
    /// Both orientations of each choice, plus the actual spill file after scoring.
    pub pair_scratch_bytes: usize,
    /// Additional disk reservation for a disordered reverse bucket, shared across passes.
    pub pair_sort_bytes: usize,
    /// Predicted busiest range when planning, observed count after scoring.
    pub pair_bucket_entries: usize,
    pub input_slots: usize,
    pub input_bytes: usize,
    /// Per-page permutation and temporary file containing all indexed pages.
    pub index_bytes: usize,
    pub staged_input_bytes: usize,
    pub kernel_bytes: usize,
    pub heap_bytes: usize,
    pub tile_bytes: usize,
    pub writer_bytes: usize,
    pub checkpoint_bytes: usize,
    pub metadata_bytes: usize,
    /// Live capacity for scoring, including all workers and shared staging.
    pub scoring_host_bytes: usize,
    /// One coordinator merge. Predicted before scoring, observed bucket sizes after.
    pub merge_host_bytes: usize,
    /// Maximum of the stages, for reporting only.
    pub peak_host_bytes: usize,
    /// GraphAr staging and metadata, including the empty-graph case.
    pub output_estimate_bytes: usize,
    /// Space for one new IPC generation of every partition and its commit.
    pub checkpoint_estimate_bytes: usize,
}

impl TopKPlan {
    pub(super) fn new(
        opts: &BuildOpts,
        kernel: &str,
        num_nodes: usize,
        block_bytes: usize,
        digests: bool,
    ) -> Result<Self> {
        if num_nodes > u32::MAX as usize
            || opts.top_k == 0
            || opts.top_k > u32::MAX as usize
            || opts.tile_nodes == 0
        {
            return Err(Error::InvalidArgument("invalid Top-K shape".into()));
        }
        let tile_nodes = opts.tile_nodes;
        let rows = tile_nodes.min(num_nodes);
        let tiles = num_nodes.div_ceil(tile_nodes);
        let slots = mul(rows, opts.top_k)?;
        let heap_bytes = add(mul(slots, size_of::<NeighborCandidate>())?, mul(rows, 4)?)?;
        let tile_bytes = add(add(mul(slots, 8)?, mul(rows, 12)?)?, 8)?;
        // Bounded producer: one anchor, one comparison and one read in flight.
        let input_slots = if block_bytes == 0 { 0 } else { tiles.min(3) };
        let input_bytes = mul(input_slots, block_bytes)?;
        // Includes the copied Arrow columns and an allowance for Parquet pages,
        // compression and encoding. This allowance is not an OS RSS guarantee.
        let writer_bytes = tg_backend::top_k_writer_bytes(rows, opts.top_k)?;
        let checkpoint_bytes = if opts.work_dir.is_some() {
            add(2 << 20, mul(tile_bytes, 4)?)?
        } else {
            0
        };
        let metadata_bytes = add(1 << 20, if digests { mul(tiles, 128)? } else { 0 })?;
        // Paired owners only stage choices. The coordinator runs one encoder
        // after all heaps, prefetched inputs and scoring programs are gone.
        let tile_writer = if opts.neighbors == tg_core::NeighborPolicy::Directed {
            writer_bytes
        } else {
            0
        };
        let scoring_host_bytes = [
            heap_bytes,
            tile_bytes,
            metadata_bytes,
            input_bytes.max(tile_writer).max(checkpoint_bytes),
        ]
        .into_iter()
        .try_fold(0, add)?;
        let max_edges = mul(num_nodes, opts.top_k.min(num_nodes.saturating_sub(1)))?;
        let metadata_disk_bytes = add(64 << 10, mul(tiles, 32 << 10)?)?;
        let output_estimate_bytes = add(
            add(mul(max_edges, 16)?, mul(num_nodes, 24)?)?,
            metadata_disk_bytes,
        )?;
        // Each IPC partition has rows+1 i64 pointers, u32 indices and f32
        // weights. Existing generations already reduce filesystem headroom.
        let checkpoint_estimate_bytes = if opts.work_dir.is_some() {
            let entries = add(add(num_nodes, tiles)?, max_edges)?;
            add(mul(entries, 8)?, metadata_disk_bytes)?
        } else {
            0
        };
        Ok(Self {
            kernel: kernel.into(),
            cluster: None,
            partition_workers: usize::from(tiles != 0),
            num_nodes,
            tile_nodes,
            tiles,
            top_k: opts.top_k,
            neighbors: opts.neighbors,
            pair_scratch_bytes: 0,
            pair_sort_bytes: 0,
            pair_bucket_entries: 0,
            input_slots,
            input_bytes,
            index_bytes: 0,
            staged_input_bytes: 0,
            kernel_bytes: 0,
            heap_bytes,
            tile_bytes,
            writer_bytes,
            checkpoint_bytes,
            metadata_bytes,
            scoring_host_bytes,
            merge_host_bytes: 0,
            peak_host_bytes: scoring_host_bytes,
            output_estimate_bytes,
            checkpoint_estimate_bytes,
        })
    }

    /// Called once after applying all per-owner and shared input costs.
    pub(super) fn finish_stages(mut self) -> Result<Self> {
        self.peak_host_bytes = self.scoring_host_bytes;
        if self.neighbors == tg_core::NeighborPolicy::Directed {
            return Ok(self);
        }
        let choices = mul(
            self.num_nodes,
            self.top_k.min(self.num_nodes.saturating_sub(1)),
        )?;
        self.pair_scratch_bytes = tg_core::PairBuckets::scratch_bytes(self.tiles, choices)?;
        if self.neighbors == tg_core::NeighborPolicy::Union {
            self.output_estimate_bytes = add(self.output_estimate_bytes, mul(choices, 16)?)?;
        }
        self.scoring_host_bytes = add(
            self.scoring_host_bytes,
            tg_core::PairBuckets::staging_bytes(self.tiles)?,
        )?;
        let nominal = mul(self.tile_nodes.min(self.num_nodes), self.top_k)?.min(choices);
        self.pair_bucket_entries = mul(nominal, 2)?;
        self.merge_host_bytes = self.merge_peak(self.pair_bucket_entries)?;
        self.peak_host_bytes = self.scoring_host_bytes.max(self.merge_host_bytes);
        Ok(self)
    }

    fn merge_peak(&self, entries: usize) -> Result<usize> {
        let rows = self.tile_nodes.min(self.num_nodes);
        let labels = self
            .writer_bytes
            .saturating_sub(tg_backend::top_k_writer_bytes(rows, self.top_k)?);
        let work = tg_core::PairBuckets::merge_bytes(
            self.tiles,
            rows,
            self.top_k,
            entries,
            self.neighbors,
        )?;
        add(add(self.metadata_bytes, labels)?, work)
    }

    /// Only metadata, vertex labels and receipts live at the coordinator.
    /// Arrow pages are admitted separately by the transport as they arrive.
    pub(super) fn remote(mut self, name: &str, workers: usize) -> Result<Self> {
        if workers > self.tiles || (workers == 0 && self.tiles != 0) {
            return Err(Error::InvalidArgument("invalid worker count".into()));
        }
        self.partition_workers = workers;
        self.cluster = Some(name.to_owned());
        self.metadata_bytes = add(self.metadata_bytes, mul(workers, 64 << 10)?)?;
        self.heap_bytes = 0;
        self.tile_bytes = 0;
        self.writer_bytes = if self.tiles == 0 { 0 } else { 8 << 20 };
        self.scoring_host_bytes = add(self.metadata_bytes, self.writer_bytes)?;
        Ok(self)
    }

    pub(super) fn shared(mut self, name: &str, workers: usize) -> Result<Self> {
        let owners = self.tiles.min(workers);
        let per_owner = self.scoring_host_bytes - self.metadata_bytes;
        // Fixed space for verification, range assignment, and one sealed receipt.
        self.metadata_bytes = add(self.metadata_bytes, mul(owners, 64 << 10)?)?;
        self.scoring_host_bytes = add(self.metadata_bytes, mul(per_owner, owners.max(1))?)?;
        self.partition_workers = owners;
        self.cluster = Some(name.to_owned());
        Ok(self)
    }

    /// The prefix index lives alongside incoming blocks. SIMD uses per-worker
    /// marks and candidates. Roaring also maintains containers per feature.
    pub(super) fn with_feature_kernel(
        mut self,
        features: &crate::FeatureSet,
        mode: SimilarityMode,
        block_bytes: usize,
    ) -> Result<Self> {
        if mode == SimilarityMode::Exact {
            let rows = self.tile_nodes.min(self.num_nodes);
            self.kernel_bytes = tg_backend::jaccard_scratch_bytes(
                &self.kernel,
                rows,
                features.num_features(),
                block_bytes,
            )?;
            self.scoring_host_bytes = add(self.scoring_host_bytes, self.kernel_bytes)?;
        }
        Ok(self)
    }

    pub(super) fn with_labels(mut self, input: BuildInput<'_>) -> Result<Self> {
        let names = match input {
            BuildInput::Vectors(v) => v.node_names.as_deref(),
            BuildInput::Features(f) => match f.view() {
                FeatureView::InMemory(data) => data.node_names.as_deref(),
                FeatureView::DiskSharded(data) => {
                    let path = data.cache_dir.join("node_names.txt");
                    if path.try_exists()? {
                        let mut reader = std::fs::File::open(path)?;
                        use std::io::Read;
                        let mut buf = [0u8; 16384];
                        let mut row = 0;
                        let mut total = 0;
                        let mut block = 0;
                        let mut max = 0;
                        loop {
                            let n = reader.read(&mut buf)?;
                            if n == 0 {
                                break;
                            }
                            total = add(total, n)?;
                            for &byte in &buf[..n] {
                                block = add(block, 1)?;
                                if byte == b'\n' {
                                    row += 1;
                                    if row == self.tile_nodes {
                                        max = max.max(block);
                                        block = 0;
                                        row = 0;
                                    }
                                }
                            }
                        }
                        self.add_labels(total, max.max(block))?;
                    }
                    None
                }
            },
        };
        self.with_names(names)
    }

    pub(super) fn with_names(mut self, names: Option<&[String]>) -> Result<Self> {
        if let Some(labels) = names {
            let mut max = 0;
            let mut total = 0;
            for block in labels.chunks(self.tile_nodes) {
                let bytes = block
                    .iter()
                    .try_fold(block.len(), |sum, s| add(sum, s.len()))?;
                max = max.max(bytes);
                total = add(total, bytes)?;
            }
            self.add_labels(total, max)?;
        }
        Ok(self)
    }

    /// A single decoder feeds the owner's prepared vector slots. Account for
    /// its peak independently of output and carry the exact vertex names.
    pub(super) fn with_embedding_source(
        mut self,
        graph: &crate::Graph,
        window: usize,
    ) -> Result<Self> {
        self.input_bytes = add(self.input_bytes, window)?;
        self.scoring_host_bytes = add(self.scoring_host_bytes, window)?;
        self.output_estimate_bytes = add(self.output_estimate_bytes, 4096)?;
        let Some(catalog) = graph.as_disk_catalog_arc() else {
            return self.with_names(graph.as_csr()?.node_names.as_deref());
        };
        let (mut row, mut total, mut block, mut largest) = (0, 0, 0, 0);
        catalog.visit_node_names(&mut |name| {
            let bytes = add(name.len(), 1)?;
            total = add(total, bytes)?;
            block = add(block, bytes)?;
            row += 1;
            if row == self.tile_nodes {
                largest = largest.max(block);
                block = 0;
                row = 0;
            }
            Ok(())
        })?;
        self.add_labels(total, largest.max(block))?;
        Ok(self)
    }

    /// Prepared rules borrow the input table. Their immutable program and
    /// target index are shared by all partitions, unlike per-owner heaps.
    pub(super) fn with_shared_kernel(mut self, bytes: usize) -> Result<Self> {
        self.kernel_bytes = add(self.kernel_bytes, bytes)?;
        self.scoring_host_bytes = add(self.scoring_host_bytes, bytes)?;
        Ok(self)
    }

    fn add_labels(&mut self, total: usize, largest: usize) -> Result<()> {
        if largest > i32::MAX as usize {
            return Err(Error::InvalidArgument(
                "vertex labels exceed one Arrow Utf8 block".into(),
            ));
        }
        // Include the retained line buffer, variable-width column, and encoding.
        let extra = mul(8, largest)?;
        self.writer_bytes = add(self.writer_bytes, extra)?;
        self.scoring_host_bytes = add(self.scoring_host_bytes, extra)?;
        self.output_estimate_bytes = add(self.output_estimate_bytes, mul(3, total)?)?;
        Ok(())
    }

    /// Both source and target slots, the candidate permutation and page
    /// directory live across output commits. The writer cannot reuse them.
    pub(super) fn with_rule_pages(mut self, row_bytes: usize, schema_bytes: usize) -> Result<Self> {
        let rows = self.tile_nodes.min(self.num_nodes);
        self.input_slots = if rows == 0 { 0 } else { 2 };
        self.input_bytes = mul(mul(rows, row_bytes)?, self.input_slots)?;
        self.index_bytes = mul(rows, size_of::<u32>())?;
        self.staged_input_bytes = mul(self.num_nodes, add(row_bytes, size_of::<u32>())?)?;
        let directory = add(
            schema_bytes,
            mul(self.tiles, size_of::<tg_backend::RuleSpan>())?,
        )?;
        self.metadata_bytes = add(self.metadata_bytes, directory)?;
        self.scoring_host_bytes = add(
            self.scoring_host_bytes,
            add(directory, add(self.input_bytes, self.index_bytes)?)?,
        )?;
        Ok(self)
    }

    /// One sealed CSR tile, projected f32 columns, IPC encoder and footer.
    /// The output file coexists with the topology until atomic publication.
    pub(super) fn with_projection(
        mut self,
        columns: usize,
        names: usize,
        program: usize,
    ) -> Result<Self> {
        let width = mul(columns, size_of::<f32>())?;
        let batch_meta = add(1024, mul(columns, 128)?)?;
        let footer = add(add(names, batch_meta)?, mul(self.tiles, 64)?)?;
        let rows = self.tile_nodes.min(self.num_nodes);
        let tile = mul(mul(rows, self.top_k)?, add(32, mul(3, width)?)?)?;
        let reader = add(8 << 20, mul(rows, 16)?)?;
        let projection = add(add(reader, program)?, add(tile, footer)?)?;
        let data = mul(mul(self.num_nodes, self.top_k)?, width)?;
        let file = add(add(footer, data)?, mul(self.tiles.max(1), batch_meta)?)?;
        self.output_estimate_bytes = add(self.output_estimate_bytes, file)?;
        self.writer_bytes = add(self.writer_bytes, projection)?;
        self.scoring_host_bytes = add(self.scoring_host_bytes, projection)?;
        Ok(self)
    }

    /// Peak disk promise while GraphAr staging and resumable IPC files coexist.
    pub fn scratch_bytes(&self) -> Result<usize> {
        add(
            add(self.output_estimate_bytes, self.checkpoint_estimate_bytes)?,
            add(self.staged_input_bytes, self.pair_scratch_bytes)?,
        )
    }

    pub(super) fn admit(self, budget: &Arc<ResourceBudget>, opts: &BuildOpts) -> Result<Admission> {
        let path = opts
            .out_dir
            .as_deref()
            .ok_or_else(|| Error::InvalidArgument("missing output directory".into()))?;
        let scratch = Resource::Scratch(0);
        let quota = budget.reserve_measured(
            &[
                (Resource::Host, self.scoring_host_bytes),
                (scratch, self.scratch_bytes()?),
            ],
            || {
                let now = Headroom::local(Some(path));
                // One shared scratch pool, as for imports. Directories may be
                // aliases on the same volume. Never count its free space twice.
                let mut free = now.scratch_bytes.unwrap_or(0);
                if let Some(work) = opts.work_dir.as_deref() {
                    free = free.min(Headroom::local(Some(work)).scratch_bytes.unwrap_or(0));
                }
                [
                    (Resource::Host, now.default_host_bytes().unwrap_or(0)),
                    (scratch, free),
                ]
            },
        )?;
        Ok(Admission {
            plan: self,
            quota,
            budget: Arc::clone(budget),
        })
    }
}

pub(super) struct Admission {
    pub plan: TopKPlan,
    quota: Reservation,
    budget: Arc<ResourceBudget>,
}
impl Admission {
    pub fn account_pages(&mut self, input: usize, index: usize) -> Result<()> {
        let plan = &mut self.plan;
        let extra = add(
            input.saturating_sub(plan.input_bytes),
            index.saturating_sub(plan.index_bytes),
        )?;
        if extra != 0 {
            let scoring = add(plan.scoring_host_bytes, extra)?;
            self.quota
                .grow_measured(&[(Resource::Host, extra)], Headroom::measure_host)?;
            plan.input_bytes = plan.input_bytes.max(input);
            plan.index_bytes = plan.index_bytes.max(index);
            plan.scoring_host_bytes = scoring;
            plan.peak_host_bytes = plan.peak_host_bytes.max(scoring);
        }
        Ok(())
    }

    pub fn admit_pairs(
        &mut self,
        entries: usize,
        sort_bytes: usize,
        opts: &BuildOpts,
    ) -> Result<()> {
        // The observed range replaces the prediction in either direction.
        // Retain the live part across the handoff so a concurrent request
        // can take the released bytes but never the merge's working set.
        let merge = self.plan.merge_peak(entries)?;
        let scoring = self.plan.scoring_host_bytes;
        let extra = merge.saturating_sub(scoring);
        if merge < scoring {
            self.quota.shrink_host_to(merge)?;
        }
        let pair_scratch_bytes = add(self.plan.pair_scratch_bytes, sort_bytes)?;
        if sort_bytes > 0 {
            let path = opts
                .out_dir
                .as_deref()
                .ok_or_else(|| Error::InvalidArgument("missing output directory".into()))?;
            let scratch = Resource::Scratch(0);
            self.quota
                .grow_measured(&[(Resource::Host, extra), (scratch, sort_bytes)], || {
                    let now = Headroom::local(Some(path));
                    [
                        (Resource::Host, now.default_host_bytes().unwrap_or(0)),
                        (scratch, now.scratch_bytes.unwrap_or(0)),
                    ]
                })?;
        } else if extra > 0 {
            self.quota
                .grow_measured(&[(Resource::Host, extra)], Headroom::measure_host)?;
        }
        self.plan.merge_host_bytes = merge;
        self.plan.peak_host_bytes = scoring.max(merge);
        self.plan.pair_bucket_entries = entries;
        self.plan.pair_scratch_bytes = pair_scratch_bytes;
        self.plan.pair_sort_bytes = sort_bytes;
        Ok(())
    }

    pub fn mount(
        self,
        catalog: DiskGraphCatalog,
        opts: &BuildOpts,
    ) -> Result<(DiskGraphCatalog, TopKPlan)> {
        let src = CatalogSource::GraphAr {
            root_dir: opts
                .out_dir
                .as_deref()
                .ok_or_else(|| Error::Internal("missing output path".into()))?,
        };
        let bytes = src.mount_bytes(src.index_bytes()?)?;
        Ok((
            catalog.retain_mount(self.quota, bytes, self.budget)?,
            self.plan,
        ))
    }
}
