//! Reusable degree buckets for simple-graph core decomposition.
//! Owned rows occupy a permutation partitioned by current degree.
use tg_core::{Error, Result};

#[derive(Default)]
pub struct Buckets {
    order: Vec<u32>,
    positions: Vec<u32>,
    starts: Vec<u32>,
}

fn zeros(n: usize) -> Result<Vec<u32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    v.resize(n, 0);
    Ok(v)
}

impl Buckets {
    pub fn new(nodes: usize, max_degree: u32) -> Result<Self> {
        if nodes > u32::MAX as usize || max_degree == u32::MAX {
            return Err(Error::InvalidArgument(
                "invalid simple degree domain".into(),
            ));
        }
        Ok(Self {
            order: zeros(nodes)?,
            positions: zeros(nodes)?,
            starts: zeros(max_degree as usize + 1)?,
        })
    }

    pub fn bytes(&self) -> usize {
        4 * (self.order.capacity() + self.positions.capacity() + self.starts.capacity())
    }

    pub fn reset(&mut self, degrees: &[u32]) {
        if degrees.is_empty() {
            return;
        }
        let max_d = degrees.iter().copied().max().unwrap_or(0) as usize;
        let starts = &mut self.starts[..=max_d];
        starts.fill(0);
        for &d in degrees {
            starts[d as usize] += 1;
        }
        let mut start = 0;
        for slot in starts.iter_mut() {
            let count = *slot;
            *slot = start;
            start += count;
        }
        for (u, &d) in degrees.iter().enumerate() {
            let pos = &mut starts[d as usize];
            self.order[*pos as usize] = u as u32;
            self.positions[u] = *pos;
            *pos += 1;
        }
        starts.rotate_right(1);
        starts[0] = 0;
    }

    pub fn at(&self, index: usize) -> usize {
        self.order[index] as usize
    }

    /// A vertex at the current peeling threshold keeps its final core value.
    pub fn remove_neighbor(&mut self, degrees: &mut [u32], v: usize, threshold: u32) {
        let d = degrees[v];
        if d <= threshold {
            return;
        }
        let pos = self.positions[v] as usize;
        let first = self.starts[d as usize] as usize;
        let w = self.at(first);
        self.order.swap(pos, first);
        self.positions.swap(v, w);
        self.starts[d as usize] += 1;
        degrees[v] -= 1;
    }
}
