//! Adjacency belongs to a job, independently of the mutable state and
//! rule columns. Flight slots are owned rows first, then the requested mirrors.
use super::*;
use tg_core::workspace::staging;
use tg_core::{ResultBuffer, Workspace, WorkspaceBuffer};

struct Symmetric {
    indptr: WorkspaceBuffer<i64>,
    indices: WorkspaceBuffer<u32>,
    weights: WorkspaceBuffer<f32>,
}

fn incoming_gid(shard: &GraphPartitionShard, src: u32) -> u32 {
    let src = src as usize;
    if src < shard.num_local_nodes {
        (shard.start_node + src) as u32
    } else {
        shard.mirror_gids[src - shard.num_local_nodes]
    }
}

impl Symmetric {
    // Propagation needs max-weight adjacency only. Use one reusable row
    // instead of building community statistics, loops and a second CSR.
    fn build(shard: &GraphPartitionShard, max_edges: usize) -> Result<Self> {
        let ws = Workspace::local();
        let mut indptr = ws.with_capacity(shard.num_local_nodes + 1)?;
        let mut indices = ws.with_capacity(max_edges)?;
        let mut weights = ws.with_capacity(max_edges)?;
        let mut row = ws.buffer()?;
        indptr.push(0)?;
        for i in 0..shard.num_local_nodes {
            row.clear();
            let outgoing = shard.out_indptr[i + 1] - shard.out_indptr[i];
            let incoming = shard.in_indptr[i + 1] - shard.in_indptr[i];
            row.try_reserve((outgoing as usize).saturating_add(incoming as usize))?;
            for p in shard.out_indptr[i] as usize..shard.out_indptr[i + 1] as usize {
                row.push((shard.out_indices[p], shard.out_weights[p]))?;
            }
            for p in shard.in_indptr[i] as usize..shard.in_indptr[i + 1] as usize {
                let u = incoming_gid(shard, shard.in_local_or_mirror_srcs[p]);
                if u as usize != shard.start_node + i {
                    row.push((u, shard.in_raw_weights[p]))?;
                }
            }
            super::super::symmetric::sort_neighbors(&mut row);
            let mut last = None;
            for &(id, weight) in &row {
                if last == Some(id) {
                    continue;
                }
                last = Some(id);
                indices.push(id)?;
                weights.push(weight)?;
            }
            indptr.push(indices.len() as i64)?;
        }
        Ok(Self {
            indptr,
            indices,
            weights,
        })
    }
}

pub(super) struct Layout {
    pub direction: PropagateDirection,
    pub start: usize,
    pub boundary: ResultBuffer<u32>,
    compact: bool,
    outgoing: Option<WorkspaceBuffer<u32>>,
    sym: Option<Symmetric>,
}

pub(super) struct Rows<'a> {
    pub indptr: &'a [i64],
    pub indices: &'a [u32],
    pub weights: &'a [f32],
    pub incoming_global: bool,
}

impl Rows<'_> {
    pub fn gpu_indices(&self, shard: &GraphPartitionShard) -> Result<Cow<'_, [u32]>> {
        if self.incoming_global {
            Ok(Cow::Owned(staging::map(
                self.indices.iter().map(|&id| incoming_gid(shard, id)),
            )?))
        } else {
            Ok(Cow::Borrowed(self.indices))
        }
    }
    pub fn global(&self, shard: &GraphPartitionShard, pos: usize) -> (usize, f32) {
        (
            incoming_gid(shard, self.indices[pos]) as usize,
            self.weights[pos],
        )
    }
}

impl Layout {
    pub fn new(
        shard: &GraphPartitionShard,
        direction: PropagateDirection,
        compact: bool,
    ) -> Result<Self> {
        use PropagateDirection::*;
        let forward = shard.out_indices.len();
        let edges = forward.saturating_add(shard.in_local_or_mirror_srcs.len());
        let mut sym = (direction == Undirected)
            .then(|| Symmetric::build(shard, edges))
            .transpose()?;
        let mut outgoing = None;
        let boundary = if !compact {
            Default::default()
        } else if let Some(s) = &mut sym {
            let (indices, boundary) = shard.compact_neighbors(&s.indices)?;
            s.indices = indices;
            boundary
        } else if direction == InToOut {
            let (indices, boundary) = shard.compact_neighbors(&shard.out_indices)?;
            outgoing = Some(indices);
            boundary
        } else {
            Workspace::local().copy(&shard.mirror_gids)?.into_result()?
        };
        Ok(Self {
            direction,
            start: if compact { 0 } else { shard.start_node },
            boundary,
            compact,
            outgoing,
            sym,
        })
    }

    pub fn rows<'a>(&'a self, shard: &'a GraphPartitionShard) -> Rows<'a> {
        if let Some(s) = &self.sym {
            Rows {
                indptr: &s.indptr,
                indices: &s.indices,
                weights: &s.weights,
                incoming_global: false,
            }
        } else if self.direction == PropagateDirection::InToOut {
            Rows {
                indptr: &shard.out_indptr,
                indices: self.outgoing.as_deref().unwrap_or(&shard.out_indices),
                weights: &shard.out_weights,
                incoming_global: false,
            }
        } else {
            Rows {
                indptr: &shard.in_indptr,
                indices: &shard.in_local_or_mirror_srcs,
                weights: &shard.in_raw_weights,
                incoming_global: !self.compact,
            }
        }
    }
}
