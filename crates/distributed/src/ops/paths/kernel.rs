//! Bind one worker kernel during installation. Both device and host use
//! [owned | sorted destination mirrors] and return at most one value per slot.
use super::{Algorithm, GraphPartitionShard, invalid, reserve};
use std::sync::Arc;
use tg_backend::{Engine, OpaqueDeviceShard, ShardComputePlugin, symmetric::column};
use tg_core::Result;

pub(super) struct Pending {
    algorithm: Algorithm,
    pub best: Vec<u32>,
    pub touched: Vec<u32>,
}

impl Pending {
    pub fn new(slots: usize, algorithm: Algorithm) -> Result<Self> {
        let mut touched = column(slots, 0u32)?;
        touched.clear();
        Ok(Self {
            algorithm,
            touched,
            best: column(slots, algorithm.unreachable())?,
        })
    }

    pub fn bytes(&self) -> usize {
        4 * (self.touched.capacity() + self.best.capacity())
    }

    pub fn clear(&mut self) {
        for &slot in &self.touched {
            self.best[slot as usize] = self.algorithm.unreachable();
        }
        self.touched.clear();
    }

    #[inline]
    pub fn offer(&mut self, slot: u32, value: u32) {
        let current = &mut self.best[slot as usize];
        if value < *current {
            if *current == self.algorithm.unreachable() {
                self.touched.push(slot);
            }
            *current = value;
        }
    }
}

pub(super) enum Kernel {
    Cpu(Vec<u32>),
    Device(Arc<dyn ShardComputePlugin>, OpaqueDeviceShard),
}

impl Kernel {
    pub fn bind(
        s: &GraphPartitionShard,
        engine: &Engine,
        indices: Vec<u32>,
        targets: &[u32],
    ) -> Result<Self> {
        match tg_runtime::global_registry().resolve_shard_plugin(engine, s.edge_work_estimate())? {
            None => Ok(Self::Cpu(indices)),
            Some(gpu) => {
                let dev = gpu.upload_compact_shard(&s.as_view(), &indices, targets)?;
                Ok(Self::Device(gpu, dev))
            }
        }
    }

    pub fn index_bytes(&self) -> usize {
        match self {
            Self::Cpu(indices) => 4 * indices.capacity(),
            Self::Device(..) => 0,
        }
    }

    pub fn expand(
        &self,
        s: &GraphPartitionShard,
        active: &[u32],
        distance: &[u32],
        round: u32,
        pending: &mut Pending,
    ) -> Result<()> {
        if active.is_empty() || s.out_indices.is_empty() {
            return Ok(());
        }
        match (self, pending.algorithm) {
            (Self::Cpu(indices), Algorithm::Bfs) => {
                bfs_cpu(&s.out_indptr, indices, active, round, pending)
            }
            (Self::Cpu(indices), Algorithm::Sssp) => {
                sssp_cpu(s, indices, active, distance, pending)
            }
            (Self::Device(plugin, handle), Algorithm::Bfs) => {
                let words = distance.len().div_ceil(32);
                let _readback = reserve(4 * words)?;
                let bits = plugin.bfs_expand(handle, active)?;
                if bits.len() != words {
                    return Err(invalid("device bitmap length"));
                }
                for (word, mut mask) in bits.into_iter().enumerate() {
                    while mask != 0 {
                        let i = word * 32 + mask.trailing_zeros() as usize;
                        if i >= distance.len() {
                            return Err(invalid("device bitmap tail"));
                        }
                        pending.offer(i as u32, round);
                        mask &= mask - 1;
                    }
                }
            }
            (Self::Device(plugin, handle), Algorithm::Sssp) => {
                let _readback = reserve(4 * (active.len() + distance.len()))?;
                let mut costs = column(active.len(), 0f32)?;
                for (cost, &id) in costs.iter_mut().zip(active) {
                    *cost = f32::from_bits(distance[id as usize]);
                }
                let proposals = plugin.sssp_relax(handle, active, &costs)?;
                if proposals.len() != distance.len() {
                    return Err(invalid("device distance length"));
                }
                for (i, d) in proposals.into_iter().enumerate() {
                    if d.is_nan() || d.is_sign_negative() {
                        return Err(invalid("invalid device proposal"));
                    }
                    pending.offer(i as u32, d.to_bits());
                }
            }
        }
        Ok(())
    }
}

fn bfs_cpu(indptr: &[i64], indices: &[u32], active: &[u32], round: u32, pending: &mut Pending) {
    for &row in active {
        let i = row as usize;
        for &slot in &indices[indptr[i] as usize..indptr[i + 1] as usize] {
            pending.offer(slot, round);
        }
    }
}

fn sssp_cpu(
    s: &GraphPartitionShard,
    indices: &[u32],
    active: &[u32],
    distance: &[u32],
    pending: &mut Pending,
) {
    for &row in active {
        let i = row as usize;
        let base = f32::from_bits(distance[i]);
        let range = s.out_indptr[i] as usize..s.out_indptr[i + 1] as usize;
        for (&slot, &weight) in indices[range.clone()].iter().zip(&s.out_weights[range]) {
            pending.offer(slot, (base + weight).to_bits());
        }
    }
}
