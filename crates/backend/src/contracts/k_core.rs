//! Reusable degree buckets for simple-graph core decomposition.
//! Owned rows occupy a permutation partitioned by current degree.
use tg_core::{Error, Result, Workspace, WorkspaceBuffer};

#[derive(Default)]
pub struct Buckets {
    order: Vec<u32>,
    positions: Vec<u32>,
    starts: Vec<u32>,
}

/// Dynamically admitted degree buckets sized to the observed maximum simple degree (`max_degree + 1`).
pub struct WorkspaceBuckets {
    order: WorkspaceBuffer<u32>,
    positions: WorkspaceBuffer<u32>,
    starts: WorkspaceBuffer<u32>,
}

fn zeros(n: usize) -> Result<Vec<u32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    v.resize(n, 0);
    Ok(v)
}

fn populate_buckets(
    degrees: &[u32],
    max_d: usize,
    order: &mut [u32],
    positions: &mut [u32],
    starts: &mut [u32],
) {
    if degrees.is_empty() {
        return;
    }
    let active_starts = &mut starts[..=max_d];
    active_starts.fill(0);
    for &d in degrees {
        active_starts[d as usize] += 1;
    }
    let mut start = 0;
    for slot in active_starts.iter_mut() {
        let count = *slot;
        *slot = start;
        start += count;
    }
    for (u, &d) in degrees.iter().enumerate() {
        let pos = &mut active_starts[d as usize];
        order[*pos as usize] = u as u32;
        positions[u] = *pos;
        *pos += 1;
    }
    active_starts.rotate_right(1);
    active_starts[0] = 0;
}

#[inline]
fn peel_neighbor(
    degrees: &mut [u32],
    order: &mut [u32],
    positions: &mut [u32],
    starts: &mut [u32],
    v: usize,
    threshold: u32,
) {
    let d = degrees[v];
    if d <= threshold {
        return;
    }
    let pos = positions[v] as usize;
    let first = starts[d as usize] as usize;
    let w = order[first] as usize;
    order.swap(pos, first);
    positions.swap(v, w);
    starts[d as usize] += 1;
    degrees[v] -= 1;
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
        populate_buckets(
            degrees,
            max_d,
            &mut self.order,
            &mut self.positions,
            &mut self.starts,
        );
    }

    #[inline]
    pub fn at(&self, index: usize) -> usize {
        self.order[index] as usize
    }

    /// A vertex at the current peeling threshold keeps its final core value.
    #[inline]
    pub fn remove_neighbor(&mut self, degrees: &mut [u32], v: usize, threshold: u32) {
        peel_neighbor(
            degrees,
            &mut self.order,
            &mut self.positions,
            &mut self.starts,
            v,
            threshold,
        );
    }
}

impl WorkspaceBuckets {
    /// Allocate `order` (`N`), `positions` (`N`), and `starts` (`max_degree + 1`) from `ws`
    /// and initialize radix bins in a single linear pass over `degrees`.
    pub fn build(ws: &Workspace, degrees: &[u32], max_degree: u32) -> Result<Self> {
        let nodes = degrees.len();
        if nodes > u32::MAX as usize || max_degree == u32::MAX {
            return Err(Error::InvalidArgument(
                "invalid simple degree domain".into(),
            ));
        }
        let mut order = ws.alloc_filled(nodes, 0u32)?;
        let mut positions = ws.alloc_filled(nodes, 0u32)?;
        let mut starts = ws.alloc_filled(max_degree as usize + 1, 0u32)?;
        populate_buckets(
            degrees,
            max_degree as usize,
            &mut order,
            &mut positions,
            &mut starts,
        );
        Ok(Self {
            order,
            positions,
            starts,
        })
    }

    #[inline]
    pub fn at(&self, index: usize) -> usize {
        self.order[index] as usize
    }

    /// A vertex at the current peeling threshold keeps its final core value.
    #[inline]
    pub fn remove_neighbor(&mut self, degrees: &mut [u32], v: usize, threshold: u32) {
        peel_neighbor(
            degrees,
            &mut self.order,
            &mut self.positions,
            &mut self.starts,
            v,
            threshold,
        );
    }
}
