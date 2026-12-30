//! Adjacency belongs to a job, independently of the mutable state and
//! rule columns. Flight slots are owned rows first, then the requested mirrors.
use super::*;
use tg_core::Resident;
use tg_core::workspace::staging;

struct Symmetric {
    indptr: Vec<i64>,
    indices: Vec<u32>,
    weights: Vec<f32>,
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
        let mut indptr = staging::column(shard.num_local_nodes + 1)?;
        let mut indices = staging::column(max_edges)?;
        let mut weights = staging::column(max_edges)?;
        let mut row = tg_core::Workspace::local().buffer()?;
        indptr.push(0);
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
                indices.push(id);
                weights.push(weight);
            }
            indptr.push(indices.len() as i64);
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
    pub boundary: Vec<u32>,
    compact: bool,
    outgoing: Option<Vec<u32>>,
    sym: Option<Symmetric>,
    _resident: Option<Resident>,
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
        let sym_bytes = if direction == Undirected {
            edges
                .saturating_add(shard.num_local_nodes + 1)
                .saturating_mul(8)
        } else {
            0
        };
        let slots = if compact {
            match direction {
                OutToIn => shard.mirror_gids.len(),
                InToOut => forward.saturating_mul(2),
                Undirected => edges.saturating_mul(2),
            }
        } else {
            0
        };
        let bound = sym_bytes.saturating_add(slots.saturating_mul(4));
        let memory = (bound != 0)
            .then(|| crate::memory::reserve(bound))
            .transpose()?;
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
            staging::copy(&shard.mirror_gids)?
        };
        let live = sym.as_ref().map_or(0, |s| {
            s.indptr.capacity() * 8 + (s.weights.capacity() + s.indices.capacity()) * 4
        }) + (boundary.capacity() + outgoing.as_ref().map_or(0, Vec::capacity)) * 4;
        Ok(Self {
            direction,
            start: if compact { 0 } else { shard.start_node },
            boundary,
            compact,
            outgoing,
            sym,
            _resident: memory.map(|m| m.into_resident(live)).transpose()?,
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
