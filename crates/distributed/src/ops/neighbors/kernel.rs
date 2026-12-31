//! Both kernels address [owned | mirrors]. Only the damping rule uses
//! the global row number. Self loops are absent from the core projection.
use super::{Algorithm, invalid};
use crate::{device::Device, ops::LocalSymShard};
use tg_core::Result;

fn lpa_cpu(
    sym: &LocalSymShard,
    iter: u32,
    values: &[u32],
    out: &mut [u32],
    votes: &mut [(u32, f32)],
) {
    for (i, (slot, p)) in out.iter_mut().zip(sym.sym_indptr.windows(2)).enumerate() {
        let votes = &mut votes[..p[1] - p[0]];
        for (vote, j) in votes.iter_mut().zip(p[0]..p[1]) {
            *vote = (values[sym.sym_indices[j] as usize], sym.sym_weights[j]);
        }
        *slot = tg_backend::lpa::vote_cpu(votes, values[i], (sym.start_node + i) as u32, iter);
    }
}

pub(super) struct Kernel {
    pub sym: LocalSymShard,
    pub device: Option<Device>,
    pub algorithm: Algorithm,
}

impl Kernel {
    pub fn step(
        &self,
        iter: u32,
        values: &[u32],
        out: &mut [u32],
        votes: &mut [(u32, f32)],
        peel: Option<&mut super::peel::Peel>,
    ) -> Result<u64> {
        if let Some((gpu, handle)) = &self.device {
            let (next, changed) = match self.algorithm {
                Algorithm::Core => gpu.kcore_hindex_step(handle, values)?,
                Algorithm::Labels => gpu.lpa_step(handle, iter, values)?,
            };
            if next.len() != out.len() || changed > out.len() as u64 {
                return Err(invalid("invalid device output"));
            }
            out.copy_from_slice(&next);
            return Ok(changed);
        }
        match self.algorithm {
            Algorithm::Core => peel
                .ok_or_else(|| invalid("missing core buckets"))?
                .run_cpu(&self.sym, values, out)?,
            Algorithm::Labels => lpa_cpu(&self.sym, iter, values, out, votes),
        }
        Ok(out.iter().zip(values).filter(|(a, b)| a != b).count() as u64)
    }

    pub fn internal(&self, values: &[u32]) -> Result<f64> {
        let sym = &self.sym;
        let off_diagonal = if let Some((gpu, handle)) = &self.device {
            gpu.modularity_shard(handle, values)?
        } else {
            let mut sum = 0.;
            for (i, p) in sym.mod_indptr.windows(2).enumerate() {
                for j in p[0]..p[1] {
                    if values[i] == values[sym.mod_indices[j] as usize] {
                        sum += sym.mod_weights[j];
                    }
                }
            }
            sum
        };
        let sum = off_diagonal + sym.mod_self_loops.iter().sum::<f64>();
        if !sum.is_finite() {
            return Err(invalid("non-finite internal weight"));
        }
        Ok(sum)
    }
}
