//! CPU candidate enumeration over one source interval. Indexes cover all
//! targets. A task owns a flat output buffer and one reusable Top-K heap.

use super::{eval_pair_directed, index::OrderedIndex};
use ahash::AHashMap;
use rayon::prelude::*;
use std::ops::Range;
use tg_backend::{
    CandidateBlocking, CompiledExpr, EdgeKernelSpec, NeighborCandidate, NodeFeatureTable,
    update_row_topk_heap_inplace,
};
use tg_core::{CsrGraph, Error, Result};

pub(super) struct Rule<'a> {
    nodes: &'a NodeFeatureTable,
    spec: &'a EdgeKernelSpec,
    predicate: Option<CompiledExpr>,
    weight: CompiledExpr,
}

struct Block {
    indptr: Vec<i64>,
    entries: Vec<NeighborCandidate>,
}

struct Row<'a> {
    rule: &'a Rule<'a>,
    source: usize,
    heap: &'a mut [NeighborCandidate],
    len: u32,
    output: &'a mut Vec<NeighborCandidate>,
}

impl Row<'_> {
    #[inline]
    fn consider(&mut self, dst: u32) {
        let u = self.source;
        if let Some(weight) = self.rule.score(u, dst) {
            if self.heap.is_empty() {
                self.output.push(NeighborCandidate {
                    dst_node_id: dst,
                    weight,
                });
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
    fn collect<S>(
        &self,
        anchors: Range<usize>,
        init: impl Fn() -> S + Sync,
        visit: impl Fn(usize, &mut S, &mut Row<'_>) + Sync,
    ) -> Result<CsrGraph> {
        let rows = anchors.len();
        let n = self.nodes.num_nodes;
        let top_k = self.spec.top_k.min(n);
        let chunk_nodes = 256;
        let blocks: Vec<Block> = (0..rows.div_ceil(chunk_nodes))
            .into_par_iter()
            .map(|id| {
                let start = anchors.start + id * chunk_nodes;
                let end = anchors.end.min(start.saturating_add(chunk_nodes));
                let mut scratch = init();
                let mut heap = vec![NeighborCandidate::default(); top_k];
                let mut indptr = Vec::with_capacity(end - start);
                let mut entries = Vec::new();
                for u in start..end {
                    let base = entries.len();
                    let mut row = Row {
                        rule: self,
                        source: u,
                        heap: &mut heap,
                        len: 0,
                        output: &mut entries,
                    };
                    visit(u, &mut scratch, &mut row);
                    let kept = row.len as usize;
                    entries.extend_from_slice(&heap[..kept]);
                    entries[base..].sort_unstable_by_key(|item| item.dst_node_id);
                    indptr.push(entries.len() as i64);
                }
                Block { indptr, entries }
            })
            .collect();
        let total_edges = blocks.iter().map(|b| b.entries.len()).sum();
        let mut indptr = Vec::with_capacity(rows + 1);
        let mut indices = Vec::with_capacity(total_edges);
        let mut weights = Vec::with_capacity(total_edges);
        indptr.push(0);
        for block in blocks {
            let base = indices.len() as i64;
            indptr.extend(block.indptr.into_iter().map(|pos| pos + base));
            for item in block.entries {
                indices.push(item.dst_node_id);
                weights.push(item.weight);
            }
        }
        if rows == n {
            CsrGraph::new(n, indptr, indices, weights)
        } else {
            CsrGraph::new_tile(rows, indptr, indices, weights)
        }
    }

    fn ordered(&self, anchors: Range<usize>) -> Result<CsrGraph> {
        let index = OrderedIndex::build(self.nodes, self.spec)?;
        self.collect(
            anchors,
            || (),
            |u, _, row| {
                for &v in index.neighbors(u) {
                    row.consider(v);
                }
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
        let mut lists = vec![Vec::new(); fs.num_entities];
        for u in 0..n {
            for &id in features(u) {
                lists[id as usize].push(u as u32);
            }
        }
        self.collect(
            anchors,
            || (vec![0_u32; n], Vec::with_capacity(256)),
            |u, (counts, touched), row| {
                for &id in features(u) {
                    for &v in &lists[id as usize] {
                        let count = &mut counts[v as usize];
                        if *count == 0 {
                            touched.push(v);
                        }
                        *count += 1;
                    }
                }
                for v in touched.drain(..) {
                    if std::mem::take(&mut counts[v as usize]) >= min_shared {
                        row.consider(v);
                    }
                }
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
        let mut planes = Vec::new();
        planes
            .try_reserve_exact(plane_values)
            .map_err(|err| Error::Runtime(err.to_string()))?;
        for _ in 0..plane_values {
            // SplitMix64 uniform [-1.0, 1.0]:
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let unit = ((z >> 40) as f32) / ((1_u32 << 24) as f32);
            planes.push(unit * 2.0 - 1.0);
        }

        let planes_ref = planes.as_slice();
        let node_codes: Vec<u32> = (0..n)
            .into_par_iter()
            .flat_map_iter(|u| {
                let row = &vec_slice[(u * dim)..((u + 1) * dim)];
                (0..num_tables).map(move |t| {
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
                })
            })
            .collect();

        // Sparse buckets avoid allocating 2^bits empty vectors per table.
        let mut tables = vec![AHashMap::<u32, Vec<u32>>::new(); num_tables];
        for (u, codes) in node_codes.chunks_exact(num_tables).enumerate() {
            for (table, &code) in tables.iter_mut().zip(codes) {
                table.entry(code).or_default().push(u as u32);
            }
        }
        self.collect(
            anchors,
            || vec![u32::MAX; n],
            |u, seen, row| {
                for (t, table) in tables.iter().enumerate() {
                    for &v in &table[&node_codes[u * num_tables + t]] {
                        if seen[v as usize] != u as u32 {
                            seen[v as usize] = u as u32;
                            row.consider(v);
                        }
                    }
                }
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
        return CsrGraph::new(0, vec![0], vec![], vec![]);
    }
    let rule = Rule::compile(nodes, spec)?;
    match &spec.blocking {
        CandidateBlocking::AllPairs => rule.collect(
            anchors,
            || (),
            |_, _, row| {
                for v in 0..n as u32 {
                    row.consider(v);
                }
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
