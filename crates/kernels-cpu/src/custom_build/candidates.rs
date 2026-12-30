//! CPU candidate enumeration over one source interval. Indexes cover all
//! targets. A task owns a flat output buffer and one reusable Top-K heap.

use super::{eval_pair_directed, index::OrderedIndex};
use rayon::prelude::*;
use std::ops::Range;
use tg_backend::{
    CandidateBlocking, CompiledExpr, EdgeKernelSpec, NeighborCandidate, NodeFeatureTable,
    update_row_topk_heap_inplace,
};
use tg_core::{CsrGraph, Error, Result};
use tg_core::{Workspace, WorkspaceBuffer};

pub(super) struct Rule<'a> {
    nodes: &'a NodeFeatureTable,
    spec: &'a EdgeKernelSpec,
    predicate: Option<CompiledExpr>,
    weight: CompiledExpr,
}

struct Block {
    indptr: WorkspaceBuffer<i64>,
    entries: WorkspaceBuffer<NeighborCandidate>,
}

struct Row<'a> {
    rule: &'a Rule<'a>,
    source: usize,
    heap: &'a mut [NeighborCandidate],
    len: u32,
    output: &'a mut WorkspaceBuffer<NeighborCandidate>,
}

impl Row<'_> {
    #[inline]
    fn consider(&mut self, dst: u32) -> Result<()> {
        let u = self.source;
        if let Some(weight) = self.rule.score(u, dst) {
            if self.heap.is_empty() {
                self.output.push(NeighborCandidate {
                    dst_node_id: dst,
                    weight,
                })?;
            } else {
                update_row_topk_heap_inplace(
                    self.heap.len(),
                    self.heap,
                    &mut self.len,
                    u as u32,
                    dst,
                    weight,
                    self.rule.spec.threshold_tau,
                );
            }
        }
        Ok(())
    }
}

impl<'a> Rule<'a> {
    pub(super) fn compile(nodes: &'a NodeFeatureTable, spec: &'a EdgeKernelSpec) -> Result<Self> {
        Ok(Self {
            nodes,
            spec,
            predicate: spec
                .where_expr
                .as_ref()
                .map(|expr| CompiledExpr::compile(expr, Some(nodes), None))
                .transpose()?,
            weight: CompiledExpr::compile(&spec.weight_expr, Some(nodes), None)?,
        })
    }

    #[inline]
    pub(super) fn score(&self, u: usize, dst: u32) -> Option<f32> {
        if dst as usize == u {
            return None;
        }
        eval_pair_directed(
            u,
            dst as usize,
            self.spec.direction,
            self.nodes,
            self.predicate.as_ref(),
            &self.weight,
        )
        .filter(|w| w.is_finite() && *w >= self.spec.threshold_tau)
    }

    /// The index emits each destination at most once. Sorting the retained
    /// suffix restores canonical CSR order without a second per-row vector.
    fn build_rows<S>(
        &self,
        anchors: Range<usize>,
        init: impl Fn() -> Result<S> + Sync,
        visit: impl Fn(usize, &mut S, &mut Row<'_>) -> Result<()> + Sync,
    ) -> Result<CsrGraph> {
        let rows = anchors.len();
        let n = self.nodes.num_nodes;
        let top_k = self.spec.top_k.min(n);
        let chunk_nodes = 256;
        let ws = Workspace::local();
        let mut blocks = ws.parallel((0..rows.div_ceil(chunk_nodes)).into_par_iter().map(
            |id| -> Result<Block> {
                let start = anchors.start + id * chunk_nodes;
                let end = anchors.end.min(start.saturating_add(chunk_nodes));
                let mut scratch = init()?;
                let mut heap = ws.alloc_filled(top_k, NeighborCandidate::default())?;
                let mut indptr = ws.with_capacity(end - start)?;
                let mut entries = ws.buffer()?;
                for u in start..end {
                    let base = entries.len();
                    let mut row = Row {
                        rule: self,
                        source: u,
                        heap: &mut heap,
                        len: 0,
                        output: &mut entries,
                    };
                    visit(u, &mut scratch, &mut row)?;
                    let kept = row.len as usize;
                    entries.extend_from_slice(&heap[..kept])?;
                    entries[base..].sort_unstable_by_key(|item| item.dst_node_id);
                    indptr.push(entries.len() as i64)?;
                }
                Ok(Block { indptr, entries })
            },
        ))?;
        if let Some(i) = blocks.iter().position(Result::is_err) {
            return Err(blocks
                .swap_remove(i)
                .err()
                .ok_or_else(|| Error::Internal("candidate block".into()))?);
        }
        let total_edges = blocks.iter().flatten().try_fold(0usize, |n, b| {
            n.checked_add(b.entries.len())
                .ok_or_else(|| Error::InvalidArgument("too many candidate edges".into()))
        })?;
        let mut indptr = ws.with_capacity(rows + 1)?;
        let mut indices = ws.with_capacity(total_edges)?;
        let mut weights = ws.with_capacity(total_edges)?;
        indptr.push(0)?;
        for result in blocks.drain() {
            let block = result?;
            let base = indices.len() as i64;
            for &pos in &block.indptr {
                indptr.push(base + pos)?;
            }
            for item in &block.entries {
                indices.push(item.dst_node_id)?;
                weights.push(item.weight)?;
            }
        }
        let (indptr, indices, weights) = (
            indptr.into_column(),
            indices.into_column(),
            weights.into_column(),
        );
        if rows == n {
            CsrGraph::new(n, indptr, indices, weights)
        } else {
            CsrGraph::new_tile(rows, indptr, indices, weights)
        }
    }

    fn ordered(&self, anchors: Range<usize>) -> Result<CsrGraph> {
        let index = OrderedIndex::build(self.nodes, self.spec)?;
        self.build_rows(
            anchors,
            || Ok(()),
            |u, _, row| {
                for &v in index.neighbors(u) {
                    row.consider(v)?;
                }
                Ok(())
            },
        )
    }

    fn shared(&self, anchors: Range<usize>, min_shared: u32) -> Result<CsrGraph> {
        let fs = self
            .nodes
            .sparse_features
            .as_ref()
            .ok_or_else(|| Error::InvalidArgument("missing sparse feature index".into()))?;
        let n = self.nodes.num_nodes;
        let features = |u: usize| &fs.indices[fs.indptr[u] as usize..fs.indptr[u + 1] as usize];
        let ws = Workspace::local();
        // A single posting array, in increasing node order for every entity.
        let mut indptr = ws.alloc_filled(fs.num_entities + 1, 0usize)?;
        for &id in fs.indices.iter() {
            indptr[id as usize + 1] += 1;
        }
        for id in 0..fs.num_entities {
            indptr[id + 1] += indptr[id];
        }
        let mut postings = ws.alloc_filled(fs.indices.len(), 0u32)?;
        for u in (0..n).rev() {
            for &id in features(u) {
                let pos = &mut indptr[id as usize + 1];
                *pos -= 1;
                postings[*pos] = u as u32;
            }
        }
        indptr.copy_within(1.., 0);
        indptr[fs.num_entities] = postings.len();
        self.build_rows(
            anchors,
            || Ok((ws.alloc_filled(n, 0u32)?, ws.with_capacity(n)?)),
            |u, (counts, touched), row| {
                for &id in features(u) {
                    let key = id as usize;
                    for &v in &postings[indptr[key]..indptr[key + 1]] {
                        let count = &mut counts[v as usize];
                        if *count == 0 {
                            touched.push(v)?;
                        }
                        *count += 1;
                    }
                }
                for v in touched.drain() {
                    if std::mem::take(&mut counts[v as usize]) >= min_shared {
                        row.consider(v)?;
                    }
                }
                Ok(())
            },
        )
    }

    fn simhash(
        &self,
        anchors: Range<usize>,
        num_tables: usize,
        bits_per_table: usize,
        seed: u64,
    ) -> Result<CsrGraph> {
        let nodes = self.nodes;
        let (dim, vec_slice): (usize, &[f32]) = if let Some(ref nv) = nodes.norm_vectors {
            (nv.dim, nv.normalized_data.as_slice())
        } else if let Some((d, ref raw)) = nodes.raw_vectors {
            (d, raw.as_slice())
        } else {
            return Err(Error::InvalidArgument(
                "SimHashLsh blocking requires dense vectors attached to NodeFeatureTable".into(),
            ));
        };

        let n = nodes.num_nodes;
        let plane_values = num_tables
            .checked_mul(bits_per_table)
            .and_then(|v| v.checked_mul(dim))
            .ok_or_else(|| Error::InvalidArgument("SimHash shape overflow".into()))?;
        n.checked_mul(num_tables)
            .ok_or_else(|| Error::InvalidArgument("SimHash index overflow".into()))?;
        let mut rng = seed ^ 0x9E37_79B9_7F4A_7C15;
        let ws = Workspace::local();
        let mut planes = ws.with_capacity(plane_values)?;
        for _ in 0..plane_values {
            // SplitMix64 uniform [-1.0, 1.0]:
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let unit = ((z >> 40) as f32) / ((1_u32 << 24) as f32);
            planes.push(unit * 2.0 - 1.0)?;
        }

        let planes_ref = planes.as_slice();
        let node_codes = ws.parallel((0..n * num_tables).into_par_iter().map(|slot| {
            let (u, t) = (slot / num_tables, slot % num_tables);
            let row = &vec_slice[(u * dim)..((u + 1) * dim)];
            let mut code = 0_u32;
            for b in 0..bits_per_table {
                let p_idx = (t * bits_per_table + b) * dim;
                let plane = &planes_ref[p_idx..(p_idx + dim)];
                let mut dot = 0.0_f32;
                for (&x, &w) in row.iter().zip(plane.iter()) {
                    dot += x * w;
                }
                if dot >= 0.0 {
                    code |= 1_u32 << b;
                }
            }
            code
        }))?;
        // Sorted runs replace a hash map of separately allocated buckets.
        let mut tables = ws.with_capacity(num_tables)?;
        for t in 0..num_tables {
            let mut table =
                ws.collect((0..n).map(|u| (node_codes[u * num_tables + t], u as u32)))?;
            table.par_sort_unstable();
            tables.push(table)?;
        }
        self.build_rows(
            anchors,
            || ws.alloc_filled(n, u32::MAX),
            |u, seen, row| {
                for (t, table) in tables.iter().enumerate() {
                    let code = node_codes[u * num_tables + t];
                    let start = table.partition_point(|&(k, _)| k < code);
                    for &(_, v) in table[start..].iter().take_while(|&&(k, _)| k == code) {
                        if seen[v as usize] != u as u32 {
                            seen[v as usize] = u as u32;
                            row.consider(v)?;
                        }
                    }
                }
                Ok(())
            },
        )
    }
}

pub(crate) fn build_candidate_rows_cpu(
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
    anchors: Range<usize>,
) -> Result<CsrGraph> {
    let n = nodes.num_nodes;
    if anchors.start > anchors.end || anchors.end > n || n > u32::MAX as usize {
        return Err(Error::InvalidArgument(
            "invalid rule source interval".into(),
        ));
    }
    spec.inputs(Some(nodes), None)?;
    if anchors.is_empty() {
        return CsrGraph::new(
            0,
            Workspace::local().alloc_filled(1, 0)?.into_column(),
            Default::default(),
            Default::default(),
        );
    }
    let rule = Rule::compile(nodes, spec)?;
    match &spec.blocking {
        CandidateBlocking::AllPairs => rule.build_rows(
            anchors,
            || Ok(()),
            |_, _, row| {
                for v in 0..n as u32 {
                    row.consider(v)?;
                }
                Ok(())
            },
        ),
        CandidateBlocking::BucketBy { .. } | CandidateBlocking::WindowBy { .. } => {
            rule.ordered(anchors)
        }
        CandidateBlocking::SharedFeatures { min_shared } => rule.shared(anchors, *min_shared),
        CandidateBlocking::SimHashLsh {
            num_tables,
            bits_per_table,
            seed,
        } => rule.simhash(anchors, *num_tables, *bits_per_table, *seed),
    }
}
