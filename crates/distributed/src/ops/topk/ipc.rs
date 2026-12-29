//! One canonical Arrow IPC stream per page. Job metadata is carried in the
//! schema. Unequal length arrays use the same List layout as graph partitions.
use super::{Method, Plan, VERSION, invalid};
use crate::protocol::ipc;
use crate::protocol::{Payload, lists};
use arrow_array::{ArrayRef, Float32Array, Int64Array, RecordBatch, UInt32Array};
use arrow_schema::DataType;
use bytes::Bytes;
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tg_core::{CsrGraph, EntityTileShard, Result, VectorTileShard};

const KEY: &str = "tg.topk";
const HEADER: usize = 8192;

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
enum Kind {
    Dictionary,
    Features,
    Vectors,
    Rows { snapshot: String },
}

type Layout = &'static [(&'static str, DataType)];
impl Kind {
    fn layout(&self) -> Layout {
        use DataType::{Float32, Int64, UInt32};
        match self {
            Self::Dictionary => &[("idf", Float32)],
            Self::Features => &[
                ("indptr", Int64),
                ("indices", UInt32),
                ("sums", Float32),
                ("degrees", UInt32),
            ],
            Self::Vectors => &[("vectors", Float32), ("zero", UInt32)],
            Self::Rows { .. } => &[("indptr", Int64), ("indices", UInt32), ("weights", Float32)],
        }
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Page {
    version: u16,
    job: String,
    index: usize,
    kind: Kind,
}

pub(crate) enum Data {
    Dictionary(Vec<f32>),
    Features(EntityTileShard),
    Vectors(VectorTileShard),
    Rows(Vec<i64>, Vec<u32>, Vec<f32>, String),
}

impl Data {
    pub fn rows(tile: CsrGraph, snapshot: String) -> Self {
        Self::Rows(tile.indptr, tile.indices, tile.weights, snapshot)
    }

    fn arrays(self) -> (Kind, Vec<ArrayRef>) {
        match self {
            Self::Dictionary(weights) => (
                Kind::Dictionary,
                vec![Arc::new(Float32Array::from(weights))],
            ),
            Self::Features(t) => (
                Kind::Features,
                vec![
                    Arc::new(Int64Array::from(t.indptr)),
                    Arc::new(UInt32Array::from(t.indices)),
                    Arc::new(Float32Array::from(t.node_weight_sums)),
                    Arc::new(UInt32Array::from(t.degrees)),
                ],
            ),
            Self::Vectors(t) => (
                Kind::Vectors,
                vec![
                    Arc::new(Float32Array::from(t.normalized_data)),
                    Arc::new(UInt32Array::from(
                        t.is_zero_vec.into_iter().map(u32::from).collect::<Vec<_>>(),
                    )),
                ],
            ),
            Self::Rows(indptr, indices, weights, snapshot) => (
                Kind::Rows { snapshot },
                vec![
                    Arc::new(Int64Array::from(indptr)),
                    Arc::new(UInt32Array::from(indices)),
                    Arc::new(Float32Array::from(weights)),
                ],
            ),
        }
    }
}

pub(crate) fn encode(job: u64, index: usize, data: Data) -> Result<Payload> {
    let (kind, arrays) = data.arrays();
    let layout = kind.layout();
    let page = Page {
        version: VERSION,
        job: format!("{job:016x}"),
        index,
        kind,
    };
    ipc::encode(KEY, HEADER, &page, layout, arrays)
}

fn read(job: u64, bytes: Bytes) -> Result<(Page, RecordBatch)> {
    ipc::read(KEY, HEADER, bytes, |page: &Page| {
        if page.job != format!("{job:016x}") || page.version != VERSION {
            return Err(invalid("wrong page job or version"));
        }
        Ok(page.kind.layout())
    })
}

pub(crate) fn input(plan: Plan, seq: usize, body: Bytes) -> Result<Data> {
    let (page, batch) = read(plan.job, body)?;
    if page.index != seq {
        return Err(invalid("unexpected input page"));
    }
    if seq < plan.dictionary() {
        if page.kind != Kind::Dictionary {
            return Err(invalid("expected dictionary"));
        }
        let idf = lists::column::<Float32Array>(&batch, 0)?.values();
        if idf.len() != super::PAGE_ROWS.min(plan.width - seq * super::PAGE_ROWS)
            || idf.iter().any(|x| !x.is_finite() || *x < 0.)
        {
            return Err(invalid("invalid IDF weights"));
        }
        return Ok(Data::Dictionary(idf.to_vec()));
    }
    let range = plan.page(seq - plan.dictionary())?;
    let start_node_id = range.start as u32;
    let num_nodes = range.len();
    match (plan.method, page.kind) {
        (Method::Cosine { .. }, Kind::Vectors) => {
            let data = lists::column::<Float32Array>(&batch, 0)?.values();
            let zero = lists::column::<UInt32Array>(&batch, 1)?.values();
            if num_nodes.checked_mul(plan.width) != Some(data.len())
                || zero.len() != num_nodes
                || zero
                    .iter()
                    .zip(data.chunks_exact(plan.width))
                    .any(|(&flag, row)| flag > 1 || (flag == 1) != row.iter().all(|&x| x == 0.))
                || data.iter().any(|x| !x.is_finite())
            {
                return Err(invalid("invalid normalized vector tile"));
            }
            Ok(Data::Vectors(VectorTileShard {
                start_node_id,
                num_nodes,
                dim: plan.width,
                normalized_data: data.to_vec(),
                is_zero_vec: zero.iter().map(|&x| x == 1).collect(),
            }))
        }
        (Method::Jaccard | Method::MinHash { .. }, Kind::Features) => {
            let tile = EntityTileShard {
                start_node_id,
                num_nodes,
                num_entities: plan.width,
                indptr: lists::column::<Int64Array>(&batch, 0)?.values().to_vec(),
                indices: lists::column::<UInt32Array>(&batch, 1)?.values().to_vec(),
                node_weight_sums: lists::column::<Float32Array>(&batch, 2)?.values().to_vec(),
                degrees: lists::column::<UInt32Array>(&batch, 3)?.values().to_vec(),
            };
            if tile.indptr.len() != num_nodes + 1
                || tile.degrees.len() != num_nodes
                || tile.node_weight_sums.len() != num_nodes
                || tile.indptr[0] != 0
                || tile.indptr[num_nodes] != tile.indices.len() as i64
                || tile
                    .indptr
                    .windows(2)
                    .zip(&tile.degrees)
                    .any(|(row, &d)| row[0].checked_add(i64::from(d)) != Some(row[1]))
                || tile.indices.iter().any(|&i| i as usize >= plan.width)
                || tile
                    .node_weight_sums
                    .iter()
                    .any(|x| !x.is_finite() || *x < 0.)
                || (0..num_nodes).any(|i| {
                    tile.row_entities(i)
                        .windows(2)
                        .any(|pair| pair[0] >= pair[1])
                })
            {
                return Err(invalid("invalid feature tile"));
            }
            Ok(Data::Features(tile))
        }
        _ => Err(invalid("candidate method mismatch")),
    }
}

pub(crate) fn result(plan: Plan, index: usize, snapshot: &str, body: Bytes) -> Result<CsrGraph> {
    let (page, batch) = read(plan.job, body)?;
    if page.index != index || !matches!(page.kind, Kind::Rows{snapshot: ref s} if s == snapshot) {
        return Err(invalid("result identity mismatch"));
    }
    let rows = plan.range(index)?;
    let indptr = lists::column::<Int64Array>(&batch, 0)?.values();
    let indices = lists::column::<UInt32Array>(&batch, 1)?.values();
    let weights = lists::column::<Float32Array>(&batch, 2)?.values();
    if indptr.len() != rows.len() + 1
        || indices.len() != weights.len()
        || indptr[0] != 0
        || indptr[rows.len()] != indices.len() as i64
        || indptr
            .windows(2)
            .any(|p| p[1] < p[0] || p[1] - p[0] > plan.top_k as i64)
        || indices.iter().any(|&id| id as usize >= plan.nodes)
        || weights
            .iter()
            .any(|w| !w.is_finite() || *w < plan.threshold_tau)
    {
        return Err(invalid("invalid result rows"));
    }
    for (u, ptr) in rows.clone().zip(indptr.windows(2)) {
        let ids = &indices[ptr[0] as usize..ptr[1] as usize];
        if ids.contains(&(u as u32)) || ids.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err(invalid("unsorted, duplicate or self edge"));
        }
    }
    CsrGraph::new_tile(
        rows.len(),
        indptr.to_vec(),
        indices.to_vec(),
        weights.to_vec(),
    )
}
