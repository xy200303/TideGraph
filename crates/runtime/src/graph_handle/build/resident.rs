//! One local owner or several shared workers write disjoint slices of the final CSR.
//! Each rank appends its rows, then the owner compacts unused capacity once.
use super::{
    BuildInput, ResidentOutput, TopKPlan,
    plan::{feature_bytes, vector_bytes},
};
use super::{
    BuildOpts, CancellationToken, CsrGraph, Error, Inputs, Result, TopKHeapWorkspace, produce,
    shared,
};
use std::sync::Mutex;
use tg_core::{Headroom, Reservation, Resource, process_budget};
use tg_model::FeatureView;

fn overflow() -> Error {
    Error::InvalidArgument("resident Top-K capacity overflow".into())
}

fn label_bytes(input: BuildInput<'_>, nodes: usize) -> Result<usize> {
    let names = match input {
        BuildInput::Vectors(v) => v.node_names.as_deref(),
        BuildInput::Features(f) => match f.view() {
            FeatureView::InMemory(b) => b.node_names.as_deref(),
            FeatureView::DiskSharded(catalog) => {
                let file = catalog.cache_dir.join("node_names.txt");
                if !file.try_exists()? {
                    return Ok(0);
                }
                let bytes = usize::try_from(file.metadata()?.len()).map_err(|_| overflow())?;
                // The reader retains a line buffer while copying the final labels.
                return nodes
                    .checked_mul(size_of::<String>())
                    .and_then(|v| v.checked_add(bytes.checked_mul(3)?))
                    .and_then(|v| v.checked_add(8192))
                    .ok_or_else(overflow);
            }
        },
    };
    names
        .unwrap_or_default()
        .iter()
        .try_fold(0usize, |bytes, name| {
            bytes
                .checked_add(size_of::<String>())
                .and_then(|n| n.checked_add(name.len()))
                .ok_or_else(overflow)
        })
}

impl ResidentOutput<'_> {
    // Resident sources may keep all prepared tiles. Replayed inputs instead
    // need an anchor, a comparison block and a pending read per owner.
    pub(super) fn admit(&self, streaming: bool) -> Result<Reservation> {
        let opts = self.opts;
        let n = self.total_nodes;
        let rows = n.min(opts.tile_nodes);
        let owners = self.team.as_ref().map_or(1, |team| team.workers);
        let block_bytes = match self.input {
            BuildInput::Features(_) => feature_bytes(self.input, rows, self.mode)?,
            BuildInput::Vectors(v) => vector_bytes(rows, v.dim)?,
        };
        let mut plan = TopKPlan::new(opts, self.kernel, n, block_bytes, opts.work_dir.is_some())?;
        if let BuildInput::Features(f) = self.input {
            plan = plan.with_feature_kernel(f, self.mode, block_bytes)?;
        }
        let slots = if streaming {
            plan.input_slots.checked_mul(owners).ok_or_else(overflow)?
        } else {
            plan.tiles
        };
        let workspace = plan
            .heap_bytes
            .checked_add(plan.tile_bytes)
            .and_then(|v| v.checked_add(plan.kernel_bytes))
            .and_then(|v| v.checked_add(plan.checkpoint_bytes))
            .and_then(|v| v.checked_mul(owners))
            .and_then(|v| v.checked_add(slots.checked_mul(block_bytes)?))
            .and_then(|v| v.checked_add(plan.metadata_bytes))
            .ok_or_else(overflow)?;
        let max_edges = n
            .checked_mul(opts.top_k.min(n.saturating_sub(1)))
            .ok_or_else(overflow)?;
        let labels = label_bytes(self.input, n)?;
        let result = n
            .checked_mul(12)
            .and_then(|v| v.checked_add(8))
            .and_then(|v| v.checked_add(max_edges.checked_mul(8)?))
            .and_then(|v| v.checked_add(labels))
            .ok_or_else(overflow)?;
        let (export, output) = if opts.out_dir.is_some() {
            // A union hub can receive every other row's choices. The encoder
            // then needs space for both the wider CSR and the incoming column.
            let incoming = if opts.neighbors == tg_core::NeighborPolicy::Union {
                max_edges
            } else {
                0
            };
            (
                plan.writer_bytes
                    .checked_add(incoming.checked_mul(56).ok_or_else(overflow)?)
                    .ok_or_else(overflow)?,
                plan.output_estimate_bytes
                    .checked_add(incoming.checked_mul(16).ok_or_else(overflow)?)
                    .ok_or_else(overflow)?
                    .checked_add(labels.checked_mul(3).ok_or_else(overflow)?)
                    .ok_or_else(overflow)?,
            )
        } else {
            (0, 0)
        };
        let pairing = match opts.neighbors {
            tg_core::NeighborPolicy::Directed => 0,
            policy => {
                let per_edge = if policy == tg_core::NeighborPolicy::Union {
                    28
                } else {
                    20
                };
                max_edges
                    .checked_mul(per_edge)
                    .and_then(|v| v.checked_add(n.checked_mul(12)?))
                    .and_then(|v| v.checked_add(8))
                    .ok_or_else(overflow)?
            }
        };
        let host = result
            .checked_add(workspace.max(export).max(pairing))
            .ok_or_else(overflow)?;
        let scratch = output
            .checked_add(plan.checkpoint_estimate_bytes)
            .ok_or_else(overflow)?;
        process_budget().reserve_measured(
            &[(Resource::Host, host), (Resource::Scratch(0), scratch)],
            || {
                let now = Headroom::local(opts.out_dir.as_deref().or(opts.work_dir.as_deref()));
                let free = if let (Some(_), Some(work)) = (&opts.out_dir, &opts.work_dir) {
                    now.scratch_bytes
                        .unwrap_or(0)
                        .min(Headroom::local(Some(work)).scratch_bytes.unwrap_or(0))
                } else {
                    now.scratch_bytes.unwrap_or(0)
                };
                [
                    (Resource::Host, now.default_host_bytes().unwrap_or(0)),
                    (Resource::Scratch(0), free),
                ]
            },
        )
    }
}

struct Segment<'a> {
    indptr: &'a mut [i64],
    indices: &'a mut [u32],
    weights: &'a mut [f32],
    rows: usize,
    edges: usize,
}

impl Segment<'_> {
    fn append(&mut self, tile: CsrGraph) -> Result<()> {
        let end = self.edges.saturating_add(tile.indices.len());
        if end > self.indices.len() || self.rows.saturating_add(tile.num_nodes) > self.indptr.len()
        {
            return Err(Error::InvalidArgument(
                "Top-K result exceeds its source range".into(),
            ));
        }
        self.indices[self.edges..end].copy_from_slice(&tile.indices);
        self.weights[self.edges..end].copy_from_slice(&tile.weights);
        for &ptr in &tile.indptr[1..] {
            self.indptr[self.rows] = self.edges as i64 + ptr;
            self.rows += 1;
        }
        self.edges = end;
        Ok(())
    }
}

fn empty<T: Default + Clone>(len: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|err| Error::Runtime(err.to_string()))?;
    v.resize(len, T::default());
    Ok(v)
}

pub(super) fn build(
    team: Option<&shared::Team>,
    nodes: usize,
    inputs: &Inputs,
    opts: &BuildOpts,
    cancel: &CancellationToken,
    fill: impl Fn(usize, &mut TopKHeapWorkspace) -> Result<()> + Sync,
) -> Result<CsrGraph> {
    let tiles = nodes.div_ceil(opts.tile_nodes);
    let workers = team.map_or(usize::from(tiles != 0), |team| team.workers);
    let k = opts.top_k.min(nodes.saturating_sub(1));
    let max_edges = nodes.checked_mul(k).ok_or_else(overflow)?;
    let mut indptr = empty::<i64>(nodes + 1)?;
    let mut indices = empty::<u32>(max_edges)?;
    let mut weights = empty::<f32>(max_edges)?;
    {
        let mut rows = &mut indptr[1..];
        let mut ids = indices.as_mut_slice();
        let mut scores = weights.as_mut_slice();
        let mut segments = Vec::with_capacity(workers);
        for rank in 0..workers {
            let chunks = shared::range(tiles, workers, rank)?;
            let start = chunks.start * opts.tile_nodes;
            let end = nodes.min(chunks.end.saturating_mul(opts.tile_nodes));
            let len = end - start;
            let (indptr, tail) = rows.split_at_mut(len);
            rows = tail;
            let (indices, tail) = ids.split_at_mut(len * k);
            ids = tail;
            let (weights, tail) = scores.split_at_mut(len * k);
            scores = tail;
            segments.push(Mutex::new(Segment {
                indptr,
                indices,
                weights,
                rows: 0,
                edges: 0,
            }));
        }
        let run = |rank| {
            let chunks = shared::range(tiles, workers, rank)?;
            // One acquisition per partition. No edge or row locks.
            let mut target = segments[rank]
                .try_lock()
                .map_err(|_| Error::InvalidArgument("duplicate Top-K owner".into()))?;
            if target.rows != 0 {
                return Err(Error::InvalidArgument("replayed Top-K owner".into()));
            }
            produce(chunks, nodes, inputs, opts, cancel, &fill, |_, tile| {
                target.append(tile)
            })?;
            Ok(())
        };
        if let Some(team) = team {
            team.builder.dispatch_top_k(workers, &run)?;
        } else if workers > 0 {
            run(0)?;
        }
        for slot in segments {
            let segment = slot
                .into_inner()
                .map_err(|_| Error::Internal("Top-K owner failed".into()))?;
            if segment.rows != segment.indptr.len() {
                return Err(Error::InvalidArgument(
                    "incomplete Top-K source range".into(),
                ));
            }
        }
    }
    let mut written = 0;
    for rank in 0..workers {
        let chunks = shared::range(tiles, workers, rank)?;
        let start = chunks.start * opts.tile_nodes;
        let end = nodes.min(chunks.end.saturating_mul(opts.tile_nodes));
        let len = indptr[end] as usize;
        let base = start * k;
        if base != written && len != 0 {
            indices.copy_within(base..base + len, written);
            weights.copy_within(base..base + len, written);
        }
        for ptr in &mut indptr[start + 1..=end] {
            *ptr += written as i64;
        }
        written += len;
    }
    indices.truncate(written);
    weights.truncate(written);
    indices.shrink_to_fit();
    weights.shrink_to_fit();
    CsrGraph::new(nodes, indptr, indices, weights)
}
