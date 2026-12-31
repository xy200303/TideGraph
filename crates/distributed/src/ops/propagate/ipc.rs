//! Flight propagation starts with an ordered mirror receipt. The following
//! input page binds that exact order to global degree and feature values.
use crate::protocol::{Payload, ipc, lists};
use arrow_array::{ArrayRef, Float32Array, Int64Array, UInt32Array};
use arrow_schema::DataType::{Float32, Int64, UInt32};
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tg_backend::{NodeFeatureTable, PropagateDirection, PropagateSpec};
use tg_core::{BipartiteFeatureSet, Error, Result, artifact::Fingerprint};

const KEY: &str = "tg.propagation";
const HEADER: usize = 64 << 10;
const MIRRORS: ipc::Layout = &[("mirror_gids", UInt32)];
const INPUTS: ipc::Layout = &[
    ("initial", Float32),
    ("out_degrees", UInt32),
    ("in_degrees", UInt32),
    ("out_weight_sums", Float32),
    ("features", Float32),
    ("integers", Int64),
    ("vectors", Float32),
    ("indptr", Int64),
    ("indices", UInt32),
    ("idf", Float32),
];

pub(super) fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(format!("propagation: {reason}"))
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Scope {
    version: u16,
    pub job: u64,
    pub rank: usize,
    pub direction: PropagateDirection,
    pub channels: usize,
    pub nodes: usize,
    pub world: usize,
    pub snapshot: Option<String>,
}
impl Scope {
    pub fn new(
        job: u64,
        rank: usize,
        spec: &PropagateSpec,
        nodes: usize,
        world: usize,
        snapshot: Option<String>,
    ) -> Self {
        Self {
            version: 2,
            job,
            rank,
            direction: spec.direction,
            channels: spec.channels,
            nodes,
            world,
            snapshot,
        }
    }

    pub fn check(&self, job: u64, s: &crate::GraphPartitionShard) -> Result<()> {
        if self.version != 2
            || self.job != job
            || self.rank != s.rank
            || self.channels == 0
            || self.nodes != s.global_num_nodes
            || self.world != s.world_size
            || self.snapshot != s.snapshot
        {
            return Err(invalid("wrong job, snapshot or partition"));
        }
        Ok(())
    }

    pub fn owner(&self, rank: usize) -> Self {
        Self {
            rank,
            ..self.clone()
        }
    }

    pub fn receipt(&self, ids: &[u32]) -> Result<Bytes> {
        let _scratch = crate::memory::reserve(size_of_val(ids))?;
        ipc::encode(
            KEY,
            8192,
            self,
            MIRRORS,
            vec![Arc::new(UInt32Array::from(ids.to_vec()))],
        )
        .map(Payload::into_bytes)
    }

    pub fn mirrors(&self, bytes: Bytes, start: usize, owned: usize, n: usize) -> Result<Mirrors> {
        let (_, batch) = ipc::read(KEY, 8192, bytes, |s: &Scope| {
            if s != self {
                return Err(invalid("wrong mirror receipt"));
            }
            Ok(MIRRORS)
        })?;
        let ids = lists::column::<UInt32Array>(&batch, 0)?.values();
        if start > n
            || owned > n - start
            || ids.len() > n - owned
            || ids
                .iter()
                .any(|&id| id as usize >= n || (start..start + owned).contains(&(id as usize)))
        {
            return Err(invalid("mirror outside remote domain"));
        }
        if ids.is_empty() {
            return Ok(Mirrors {
                ids: Vec::new(),
                _resident: None,
            });
        }
        let size = ids.len() * 4;
        let memory = crate::memory::reserve(size * 2)?;
        let mut sorted = ids.to_vec();
        sorted.sort_unstable();
        if sorted.windows(2).any(|p| p[0] == p[1]) {
            return Err(invalid("duplicate mirror"));
        }
        drop(sorted);
        Ok(Mirrors {
            ids: ids.to_vec(),
            _resident: Some(memory.into_resident(size)?),
        })
    }
}

pub(crate) struct Mirrors {
    pub ids: Vec<u32>,
    _resident: Option<tg_core::Resident>,
}

fn order(start: usize, owned: usize, ids: &[u32]) -> String {
    let mut h = Fingerprint::new("tg.propagate.slots.v1");
    h.number(start as u64);
    h.number(owned as u64);
    for &id in ids {
        h.number(u64::from(id));
    }
    h.finish()
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    scope: Scope,
    owners: Vec<(usize, String)>,
    order: String,
    spec: PropagateSpec,
    floats: Vec<String>,
    integers: Vec<String>,
    dim: usize,
    sparse: bool,
}

pub(crate) struct Inputs<'a> {
    pub spec: &'a PropagateSpec,
    pub out_degrees: &'a [u32],
    pub in_degrees: &'a [u32],
    pub sums: &'a [f32],
}

type Sparse<'a> = (&'a [i64], &'a [u32], &'a [f32]);

fn sparse_row(indptr: &[i64], indices: &[u32], id: usize) -> Result<std::ops::Range<usize>> {
    let ptr = indptr
        .get(id..=id + 1)
        .ok_or_else(|| invalid("missing feature row"))?;
    if ptr[0] < 0 || ptr[1] < ptr[0] || ptr[1] as usize > indices.len() {
        return Err(invalid("invalid feature row"));
    }
    Ok(ptr[0] as usize..ptr[1] as usize)
}

impl Inputs<'_> {
    pub fn encode(
        &self,
        scope: Scope,
        start: usize,
        owned: usize,
        ids: &[u32],
        peers: &[String],
    ) -> Result<Payload> {
        let n = scope.nodes;
        let spec = self.spec;
        let needs = spec.inputs(n, false)?;
        if start > n
            || owned > n - start
            || ids.len() > n - owned
            || ids.iter().any(|&id| id as usize >= n)
            || scope.world == 0
            || scope.channels != spec.channels
            || self.out_degrees.len() != n * usize::from(needs.out_degree)
            || self.in_degrees.len() != n * usize::from(needs.in_degree)
            || self.sums.len() != n * usize::from(needs.out_weight_sum)
            || scope.direction != spec.direction
        {
            return Err(invalid("inconsistent owner dimensions"));
        }
        let mut owners = Vec::new();
        if needs.neighbor_state && spec.max_iters > 1 {
            let width = n.div_ceil(scope.world).max(1);
            let ranks = ids
                .iter()
                .map(|&id| id as usize / width)
                .collect::<std::collections::BTreeSet<_>>();
            for rank in ranks {
                let addr = peers
                    .get(rank)
                    .ok_or_else(|| invalid("missing propagation peer"))?;
                owners.push((rank, addr.clone()));
            }
        }
        let rows = owned + ids.len();
        let positions = || (start..start + owned).chain(ids.iter().map(|&i| i as usize));
        let empty = NodeFeatureTable::default();
        let table = spec.node_features.as_ref().unwrap_or(&empty);
        table.validate_columns()?;
        let selected = |name: &String| needs.node_columns.contains(name.as_str());
        let floats = table
            .f32_cols
            .iter()
            .filter(|(k, _)| selected(k))
            .collect::<Vec<_>>();
        let integers = table
            .i64_cols
            .iter()
            .filter(|(k, _)| selected(k))
            .collect::<Vec<_>>();
        let dense = table.raw_vectors.as_ref().filter(|_| needs.dense);
        let dim = dense.map_or(0, |(dim, _)| *dim);
        let sparse: Option<Sparse<'_>> = table
            .sparse_features
            .as_ref()
            .filter(|_| needs.sparse)
            .map(|s| {
                (
                    s.indptr.as_slice(),
                    s.indices.as_slice(),
                    s.idf_weights.as_slice(),
                )
            });
        let mut nnz = 0usize;
        if let Some((ptr, idx, _)) = sparse {
            for id in positions() {
                nnz = nnz.saturating_add(sparse_row(ptr, idx, id)?.len());
            }
        }
        let width = spec.channels.saturating_add(dim).saturating_add(
            usize::from(needs.in_degree)
                + usize::from(needs.out_degree)
                + usize::from(needs.out_weight_sum)
                + floats.len()
                + integers.len() * 2,
        );
        let mut bytes = rows.saturating_mul(width).saturating_mul(4);
        if sparse.is_some() {
            bytes = bytes
                .saturating_add((rows + 1) * 8)
                .saturating_add(nnz.saturating_mul(12));
        }
        if bytes > crate::protocol::MAX_FLIGHT_WORKER_MSG_BYTES {
            return Err(invalid("input page too large"));
        }
        let _scratch = crate::memory::reserve(bytes)?;
        let gather = |values: &[f32], d: usize| {
            let mut out = Vec::with_capacity(rows * d);
            for id in positions() {
                out.extend_from_slice(&values[id * d..(id + 1) * d]);
            }
            out
        };
        let f32s = |v: Vec<f32>| Arc::new(Float32Array::from(v)) as ArrayRef;
        let i64s = |v: Vec<i64>| Arc::new(Int64Array::from(v)) as ArrayRef;
        let u32s = |v: Vec<u32>| Arc::new(UInt32Array::from(v)) as ArrayRef;
        let mut ptr = Vec::new();
        let mut idx = Vec::with_capacity(nnz);
        let mut weights = Vec::new();
        if let Some((indptr, indices, idf)) = sparse {
            ptr.reserve_exact(rows + 1);
            ptr.push(0);
            for id in positions() {
                idx.extend_from_slice(&indices[sparse_row(indptr, indices, id)?]);
                ptr.push(idx.len() as i64);
            }
            // Preserve sorted intersections while omitting dictionary entries
            // not referenced anywhere on this worker.
            let mut keys = idx.clone();
            keys.sort_unstable();
            keys.dedup();
            weights.reserve_exact(keys.len());
            for &key in &keys {
                weights.push(
                    *idf.get(key as usize)
                        .ok_or_else(|| invalid("feature outside dictionary"))?,
                );
            }
            for key in &mut idx {
                *key = keys
                    .binary_search(key)
                    .map_err(|_| invalid("missing feature"))? as u32;
            }
        }
        let mut scalar = Vec::with_capacity(rows * floats.len());
        for (_, v) in &floats {
            scalar.extend(positions().map(|i| v[i]));
        }
        let mut exact = Vec::with_capacity(rows * integers.len());
        for (_, v) in &integers {
            exact.extend(positions().map(|i| v[i]));
        }
        let arrays = vec![
            f32s(gather(&spec.init_state, spec.channels)),
            u32s(if needs.out_degree {
                positions().map(|id| self.out_degrees[id]).collect()
            } else {
                Vec::new()
            }),
            u32s(if needs.in_degree {
                positions().map(|id| self.in_degrees[id]).collect()
            } else {
                Vec::new()
            }),
            f32s(if needs.out_weight_sum {
                gather(self.sums, 1)
            } else {
                Vec::new()
            }),
            f32s(scalar),
            i64s(exact),
            f32s(dense.map_or_else(Vec::new, |(_, v)| gather(v, dim))),
            i64s(ptr),
            u32s(idx),
            f32s(weights),
        ];
        let header = Header {
            scope,
            owners,
            order: order(start, owned, ids),
            spec: spec.without_inputs(),
            floats: floats.iter().map(|(name, _)| name.clone()).collect(),
            integers: integers.iter().map(|(name, _)| name.clone()).collect(),
            dim,
            sparse: sparse.is_some(),
        };
        ipc::encode(KEY, HEADER, &header, INPUTS, arrays)
    }
}

pub(super) struct Installed {
    pub program: super::Program<'static>,
    pub memory: tg_core::Reservation,
    pub bytes: usize,
    pub owners: Vec<(usize, String)>,
}

pub(super) fn decode(
    scope: &Scope,
    start: usize,
    owned: usize,
    ids: &[u32],
    bytes: Bytes,
) -> Result<Installed> {
    let (h, batch) = ipc::read(KEY, HEADER, bytes, |h: &Header| {
        if h.scope != *scope
            || h.order != order(start, owned, ids)
            || h.spec.direction != scope.direction
            || h.spec.channels != scope.channels
            || h.owners.len() >= scope.world
            || !h.spec.init_state.is_empty()
            || h.spec.node_features.is_some()
        {
            return Err(invalid("wrong job, order or embedded input"));
        }
        Ok(INPUTS)
    })?;
    let n = owned + ids.len();
    let f = |i| Ok::<_, Error>(lists::column::<Float32Array>(&batch, i)?.values().as_ref());
    let u = |i| Ok::<_, Error>(lists::column::<UInt32Array>(&batch, i)?.values().as_ref());
    let l = |i| Ok::<_, Error>(lists::column::<Int64Array>(&batch, i)?.values().as_ref());
    let (initial, out_degrees, in_degrees, sums) = (f(0)?, u(1)?, u(2)?, f(3)?);
    let (floats, integers, vectors) = (f(4)?, l(5)?, f(6)?);
    let (indptr, indices, idf) = (l(7)?, u(8)?, f(9)?);
    if n.checked_mul(h.spec.channels) != Some(initial.len())
        || [out_degrees.len(), in_degrees.len(), sums.len()]
            .iter()
            .any(|&l| l != 0 && l != n)
        || n.checked_mul(h.floats.len()) != Some(floats.len())
        || n.checked_mul(h.integers.len()) != Some(integers.len())
        || n.checked_mul(h.dim) != Some(vectors.len())
        || (!h.sparse && !(indptr.is_empty() && indices.is_empty() && idf.is_empty()))
    {
        return Err(invalid("input column length"));
    }
    // Only after Arrow validates the buffer spans do we know the actual
    // number of values. Reserve both generations before copying any arrays.
    let bytes = initial.len() * 8
        + floats.len() * 4
        + integers.len() * 8
        + vectors.len() * 8
        + if h.dim > 0 { n } else { 0 }
        + indptr.len() * 8
        + (indices.len() + idf.len()) * 4
        + if h.sparse { n * 8 } else { 0 };
    let mut memory = crate::memory::reserve(bytes)?;
    let mut spec = h.spec;
    spec.init_state = initial.to_vec();
    if h.sparse || h.dim != 0 || !h.floats.is_empty() || !h.integers.is_empty() {
        let mut nt = NodeFeatureTable::new(n);
        nt.f32_cols = h
            .floats
            .into_iter()
            .enumerate()
            .map(|(i, k)| (k, floats[i * n..(i + 1) * n].to_vec()))
            .collect();
        nt.i64_cols = h
            .integers
            .into_iter()
            .enumerate()
            .map(|(i, k)| (k, integers[i * n..(i + 1) * n].to_vec()))
            .collect();
        nt.raw_vectors = (h.dim != 0).then(|| (h.dim, vectors.to_vec()));
        if h.sparse {
            nt.sparse_features = Some(Arc::new(BipartiteFeatureSet::new(
                n,
                idf.len(),
                indptr.to_vec(),
                indices.to_vec(),
                idf.to_vec(),
                None,
                None,
            )?));
        }
        nt.validate_columns()?;
        spec.node_features = Some(nt);
    }
    let program_bytes = spec.inputs(n, false)?.vm_program_bytes();
    memory.grow_measured(
        &[(tg_core::Resource::Host, program_bytes)],
        tg_core::Headroom::measure_host,
    )?;
    let program = super::Program::new(
        std::borrow::Cow::Owned(spec),
        n,
        tg_core::Workspace::local()
            .copy(out_degrees)?
            .into_result()?,
        tg_core::Workspace::local()
            .copy(in_degrees)?
            .into_result()?,
        tg_core::Workspace::local().copy(sums)?.into_result()?,
    )?;
    Ok(Installed {
        program,
        memory,
        bytes: bytes + program_bytes,
        owners: h.owners,
    })
}
