use super::{NeighborSampler, Snapshot, Workspace, access::Edge, memory::overflow};
use crate::Graph;
use tg_core::{Error, Result, ResultBuffer};

/// Weak in-process identity, independent of any output column.
#[derive(Debug, Clone)]
pub struct SampleSnapshot(Snapshot);

impl SampleSnapshot {
    pub fn matches_graph(&self, graph: &Graph) -> Result<bool> {
        Ok(self.0.matches(&Snapshot::of(graph)?))
    }
}

/// One compact directed multigraph, with original edge orientation. Repeated
/// supervision rows refer to the same local ID. Each hop owns a consecutive
/// interval of entries, including repeated draws and parallel edges.
pub struct NeighborBatch {
    pub snapshot: SampleSnapshot,
    pub rows: Option<super::SampledRows>,
    pub node_ids: ResultBuffer<i64>,
    pub seed_positions: ResultBuffer<i64>,
    pub hop_indptr: ResultBuffer<i64>,
    /// Row-major [2, entries], local IDs suitable for tensor index operations.
    pub edge_index: ResultBuffer<i64>,
    pub weights: ResultBuffer<f32>,
    pub timestamps_ms: Option<ResultBuffer<i64>>,
    pub peak_bytes: usize,
    pub chunk_reads: usize,
}

impl std::fmt::Debug for NeighborBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NeighborBatch")
            .field("nodes", &self.node_ids.len())
            .field("seeds", &self.seed_positions.len())
            .field("edges", &self.weights.len())
            .field("rows", &self.rows)
            .field("payload_bytes", &self.payload_bytes())
            .field("peak_bytes", &self.peak_bytes)
            .field("chunk_reads", &self.chunk_reads)
            .finish_non_exhaustive()
    }
}

impl NeighborBatch {
    /// Exact retained column bytes. All output vectors are allocated at their final length.
    pub fn payload_bytes(&self) -> usize {
        use std::mem::size_of_val;
        size_of_val(&*self.node_ids)
            + size_of_val(&*self.seed_positions)
            + size_of_val(&*self.hop_indptr)
            + size_of_val(&*self.edge_index)
            + size_of_val(&*self.weights)
            + self.timestamps_ms.as_deref().map_or(0, size_of_val)
            + self.rows.as_ref().map_or(0, |r| {
                size_of_val(&*r.features) + size_of_val(&*r.labels) + size_of_val(&*r.split)
            })
    }

    /// In-process identity only. Neither a cast of a pointer nor a node count
    /// can be persisted as a cross-process dataset version.
    pub fn matches_graph(&self, graph: &Graph) -> Result<bool> {
        self.snapshot.matches_graph(graph)
    }
}

impl NeighborSampler {
    pub(super) fn assemble(
        &self,
        seeds: &[u32],
        layers: Vec<Vec<Edge>>,
        work: &mut Workspace,
        tables: Option<&dyn super::BatchRows>,
    ) -> Result<NeighborBatch> {
        let mut indptr = work.vector(layers.len() + 1)?;
        indptr.push(0);
        let mut total = 0usize;
        for layer in &layers {
            total = total.checked_add(layer.len()).ok_or_else(overflow)?;
            indptr.push(i64::try_from(total).map_err(|_| overflow())?);
        }
        let mut ids = work.vector(seeds.len().checked_add(total).ok_or_else(overflow)?)?;
        ids.extend_from_slice(seeds);
        ids.extend(layers.iter().flatten().map(|e| self.neighbor(e)));
        ids.sort_unstable();
        ids.dedup();
        let mut nodes = work.vector(ids.len())?;
        nodes.extend(ids.iter().copied().map(i64::from));
        let local = |id: u32| {
            ids.binary_search(&id)
                .map(|i| i as i64)
                .map_err(|_| Error::Internal("sample endpoint missing from local map".into()))
        };
        let mut positions = work.vector(seeds.len())?;
        for &seed in seeds {
            positions.push(local(seed)?);
        }
        let count = total.checked_mul(2).ok_or_else(overflow)?;
        let mut index = work.vector(count)?;
        index.resize(count, 0);
        let mut weights = work.vector(total)?;
        let mut times = self.temporal.then(|| work.vector(total)).transpose()?;
        for (i, edge) in layers.iter().flatten().enumerate() {
            if i % 4096 == 0 {
                self.options.cancellation.check()?;
            }
            index[i] = local(edge.src)?;
            index[i + total] = local(edge.dst)?;
            weights.push(edge.weight);
            if let Some(ts) = &mut times {
                ts.push(edge.time_ms);
            }
        }
        self.options.cancellation.check()?;
        Ok(NeighborBatch {
            snapshot: SampleSnapshot(self.snapshot.clone()),
            rows: tables
                .map(|t| t.gather(&ids, work, &self.options.cancellation))
                .transpose()?,
            node_ids: work.output(nodes)?,
            seed_positions: work.output(positions)?,
            hop_indptr: work.output(indptr)?,
            edge_index: work.output(index)?,
            weights: work.output(weights)?,
            timestamps_ms: times.map(|ts| work.output(ts)).transpose()?,
            peak_bytes: work.peak_bytes,
            chunk_reads: work.chunk_reads,
        })
    }
}
