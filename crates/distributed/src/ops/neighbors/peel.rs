//! Solve the entire owned subgraph for a frozen set of mirror bounds.
//! At threshold k, a mirror with bound k ceases to support its incident
//! vertices for k+1. Process that event before advancing to a higher key.
//! As remote bounds decrease, local solutions decrease toward the same
//! greatest fixed point as synchronous h-index steps.
use crate::ops::LocalSymShard;
use tg_backend::k_core::Buckets;
use tg_core::{Error, Result};

#[derive(Default)]
pub(super) struct Peel {
    buckets: Buckets,
    cuts: Vec<(u32, u32)>,
}

impl Peel {
    pub fn new(sym: &LocalSymShard) -> Result<Self> {
        let mut cuts = Vec::new();
        let count = sym
            .sym_indices
            .iter()
            .filter(|&&i| i as usize >= sym.num_local_nodes)
            .count();
        cuts.try_reserve_exact(count)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        let buckets = Buckets::new(
            sym.num_local_nodes,
            sym.simple_deg.iter().copied().max().unwrap_or_default(),
        )?;
        Ok(Self { buckets, cuts })
    }

    pub fn bytes(&self) -> usize {
        self.buckets.bytes() + self.cuts.capacity() * 8
    }

    pub fn run_cpu(&mut self, sym: &LocalSymShard, values: &[u32], out: &mut [u32]) {
        let m = out.len();
        out.copy_from_slice(&sym.simple_deg);
        self.buckets.reset(out);
        self.cuts.clear();
        for (i, p) in sym.sym_indptr.windows(2).enumerate() {
            for &v in &sym.sym_indices[p[0]..p[1]] {
                if v as usize >= m && values[v as usize] < out[i] {
                    self.cuts.push((values[v as usize], i as u32));
                }
            }
        }
        self.cuts.sort_unstable_by_key(|p| p.0);
        let mut cuts = self.cuts.iter().peekable();
        let mut i = 0;
        while i < m {
            let u = self.buckets.at(i);
            let k = out[u];
            if let Some(&(cap, v)) = cuts.next_if(|&&(cap, _)| cap < k) {
                self.buckets.remove_neighbor(out, v as usize, cap);
                continue;
            }
            for &v in &sym.sym_indices[sym.sym_indptr[u]..sym.sym_indptr[u + 1]] {
                if (v as usize) < m {
                    self.buckets.remove_neighbor(out, v as usize, k);
                }
            }
            i += 1;
        }
    }
}
