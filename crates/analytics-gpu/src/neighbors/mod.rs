//! One voting rule and one h-index rule. Resident and distributed inputs
//! use indexed reads. A streamed batch receives the already gathered value
//! for each edge, so it never needs a full vertex column on the device.
mod kernel;
pub(super) mod resident;
pub(super) mod stream;

use crate::resident::memory;
use tg_core::{Error, Result};
use tg_model::{BackendCache, CacheLayout, CacheScope};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Core,
    Labels,
}

impl Kind {
    fn op(self) -> &'static str {
        match self {
            Self::Core => "k_core",
            Self::Labels => "lpa",
        }
    }

    fn scope(self) -> CacheScope {
        let policy = match self {
            Self::Core => "simple-loopless/v1",
            Self::Labels => "incident-max-or-parallel/v1",
        };
        CacheScope {
            layout: CacheLayout::Undirected { policy },
            ..crate::CSR_SCOPE
        }
    }

    pub(crate) fn cached(self, cache: &BackendCache) -> bool {
        cache.get_scoped::<resident::Layout>(self.scope()).is_some()
    }

    fn unsupported(self, reason: impl Into<String>) -> Error {
        Error::BackendUnsupported {
            backend: "wgpu".into(),
            algorithm: self.op().into(),
            reason: reason.into(),
        }
    }

    fn projection(self, directed: bool) -> fn(usize, &mut Vec<(u32, f32)>) {
        match self {
            Self::Core => simple,
            Self::Labels if directed => |_, row| {
                let n = tg_backend::symmetric::max_by_neighbor(row);
                row.truncate(n);
            },
            Self::Labels => |_, _| {},
        }
    }
}

fn simple(u: usize, row: &mut Vec<(u32, f32)>) {
    row.retain(|&(v, _)| u != v as usize);
    if !row.is_sorted_by_key(|x| x.0) {
        row.sort_unstable_by_key(|x| x.0);
    }
    row.dedup_by_key(|x| x.0);
}

struct Topology {
    indptr: wgpu::Buffer,
    neighbors: wgpu::Buffer,
    weights: Option<wgpu::Buffer>,
}

/// Fixed-capacity columns allocated once per job. No per-row heap growth.
struct Columns {
    indptr: Vec<u32>,
    neighbors: Vec<u32>,
    weights: Option<Vec<f32>>,
}

impl Columns {
    fn new(kind: Kind, rows: usize, edges: usize) -> Result<Self> {
        let mut indptr = memory::staging(rows + 1)?;
        indptr.push(0);
        Ok(Self {
            indptr,
            neighbors: memory::staging(edges)?,
            weights: (kind == Kind::Labels)
                .then(|| memory::staging(edges))
                .transpose()?,
        })
    }

    fn append(&mut self, row: &[(u32, f32)], map: impl Fn(u32) -> u32) {
        self.neighbors.extend(row.iter().map(|p| map(p.0)));
        if let Some(weights) = &mut self.weights {
            weights.extend(row.iter().map(|p| p.1));
        }
        self.indptr.push(self.neighbors.len() as u32);
    }
}
