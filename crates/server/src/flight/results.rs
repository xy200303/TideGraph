//! Arrow `RecordBatch` column encoders for Flight `DoGet` query responses.
#![allow(clippy::result_large_err)]

use crate::error::tg_err_to_status;
use arrow_array::{ArrayRef, Float32Array, RecordBatch, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use std::collections::HashMap;
use std::sync::Arc;
use tg_runtime::Graph;
use tonic::Status;

pub(crate) fn build_indexed_score_batch(
    node_ids: &[u32],
    scores: &[f32],
    only_nonzero: bool,
    top_k: Option<usize>,
    metadata: HashMap<String, String>,
) -> std::result::Result<RecordBatch, Status> {
    let mut pairs: Vec<(u32, f32)> = node_ids
        .iter()
        .copied()
        .zip(scores.iter().copied())
        .filter(|&(_, s)| !only_nonzero || s != 0.0)
        .collect();
    if let Some(k) = top_k {
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if pairs.len() > k {
            pairs.truncate(k);
        }
    }
    let mut ids = Vec::with_capacity(pairs.len());
    let mut vals = Vec::with_capacity(pairs.len());
    for (u, s) in pairs {
        ids.push(u);
        vals.push(s);
    }
    let schema = Arc::new(
        Schema::new(vec![
            Field::new("node_id", DataType::UInt32, false),
            Field::new("score", DataType::Float32, false),
        ])
        .with_metadata(metadata),
    );
    let cols: Vec<ArrayRef> = vec![
        Arc::new(UInt32Array::from(ids)),
        Arc::new(Float32Array::from(vals)),
    ];
    RecordBatch::try_new(schema, cols)
        .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
}

pub(crate) fn build_hits_batch(
    node_ids_opt: Option<&[u32]>,
    hubs: &[f32],
    authorities: &[f32],
    only_nonzero: bool,
    top_k: Option<usize>,
    metadata: HashMap<String, String>,
) -> std::result::Result<RecordBatch, Status> {
    let n = hubs.len().min(authorities.len());
    let mut rows: Vec<(u32, f32, f32)> = Vec::with_capacity(n);
    for i in 0..n {
        let uid = node_ids_opt.map_or(i as u32, |ids| ids[i]);
        let h = hubs[i];
        let a = authorities[i];
        if only_nonzero && h == 0.0 && a == 0.0 {
            continue;
        }
        rows.push((uid, h, a));
    }
    if let Some(k) = top_k {
        rows.sort_unstable_by(|x, y| {
            y.1.total_cmp(&x.1)
                .then_with(|| y.2.total_cmp(&x.2))
                .then_with(|| x.0.cmp(&y.0))
        });
        if rows.len() > k {
            rows.truncate(k);
        }
    }
    let mut ids = Vec::with_capacity(rows.len());
    let mut h_col = Vec::with_capacity(rows.len());
    let mut a_col = Vec::with_capacity(rows.len());
    for (u, h, a) in rows {
        ids.push(u);
        h_col.push(h);
        a_col.push(a);
    }
    let schema = Arc::new(
        Schema::new(vec![
            Field::new("node_id", DataType::UInt32, false),
            Field::new("hub", DataType::Float32, false),
            Field::new("authority", DataType::Float32, false),
        ])
        .with_metadata(metadata),
    );
    let cols: Vec<ArrayRef> = vec![
        Arc::new(UInt32Array::from(ids)),
        Arc::new(Float32Array::from(h_col)),
        Arc::new(Float32Array::from(a_col)),
    ];
    RecordBatch::try_new(schema, cols)
        .map_err(|e| Status::internal(format!("HITS RecordBatch construction failed: {}", e)))
}

pub(crate) fn build_propagate_batch(
    node_ids_opt: Option<&[u32]>,
    num_rows: usize,
    channels: usize,
    states: &[f32],
    only_nonzero: bool,
    top_k: Option<usize>,
    metadata: HashMap<String, String>,
) -> std::result::Result<RecordBatch, Status> {
    let c = channels.max(1);
    let mut selected: Vec<usize> = Vec::with_capacity(num_rows);
    for row_idx in 0..num_rows {
        let start = row_idx * c;
        let slice = &states[start..(start + c)];
        if only_nonzero && slice.iter().all(|&v| v == 0.0) {
            continue;
        }
        selected.push(row_idx);
    }
    if let Some(k) = top_k {
        selected.sort_unstable_by(|&a, &b| {
            let sa = states[a * c];
            let sb = states[b * c];
            sb.total_cmp(&sa).then_with(|| {
                let ua = node_ids_opt.map_or(a as u32, |ids| ids[a]);
                let ub = node_ids_opt.map_or(b as u32, |ids| ids[b]);
                ua.cmp(&ub)
            })
        });
        if selected.len() > k {
            selected.truncate(k);
        }
    }

    let out_len = selected.len();
    let mut ids = Vec::with_capacity(out_len);
    let mut chan_vecs: Vec<Vec<f32>> = (0..c).map(|_| Vec::with_capacity(out_len)).collect();
    for &row_idx in &selected {
        let uid = node_ids_opt.map_or(row_idx as u32, |ids_slice| ids_slice[row_idx]);
        ids.push(uid);
        let base = row_idx * c;
        for (ch, dst) in chan_vecs.iter_mut().enumerate() {
            dst.push(states[base + ch]);
        }
    }

    let mut fields = Vec::with_capacity(1 + c);
    fields.push(Field::new("node_id", DataType::UInt32, false));
    for ch in 0..c {
        fields.push(Field::new(format!("ch_{}", ch), DataType::Float32, false));
    }
    let schema = Arc::new(Schema::new(fields).with_metadata(metadata));

    let mut cols: Vec<ArrayRef> = Vec::with_capacity(1 + c);
    cols.push(Arc::new(UInt32Array::from(ids)));
    for col_data in chan_vecs {
        cols.push(Arc::new(Float32Array::from(col_data)));
    }
    RecordBatch::try_new(schema, cols)
        .map_err(|e| Status::internal(format!("propagate RecordBatch construction failed: {}", e)))
}

pub(crate) fn build_score_batch(
    scores: &[f32],
    only_nonzero: bool,
    top_k: Option<usize>,
    metadata: HashMap<String, String>,
) -> std::result::Result<RecordBatch, Status> {
    let mut pairs: Vec<(u32, f32)> = if only_nonzero || top_k.is_some() {
        scores
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, s)| !only_nonzero || s != 0.0)
            .map(|(i, s)| (i as u32, s))
            .collect()
    } else {
        let ids: Vec<u32> = (0..(scores.len() as u32)).collect();
        let schema = Arc::new(
            Schema::new(vec![
                Field::new("node_id", DataType::UInt32, false),
                Field::new("score", DataType::Float32, false),
            ])
            .with_metadata(metadata),
        );
        let cols: Vec<ArrayRef> = vec![
            Arc::new(UInt32Array::from(ids)),
            Arc::new(Float32Array::from(scores.to_vec())),
        ];
        return RecordBatch::try_new(schema, cols)
            .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)));
    };

    if let Some(k) = top_k {
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if pairs.len() > k {
            pairs.truncate(k);
        }
    }

    let mut ids = Vec::with_capacity(pairs.len());
    let mut vals = Vec::with_capacity(pairs.len());
    for (u, s) in pairs {
        ids.push(u);
        vals.push(s);
    }
    let schema = Arc::new(
        Schema::new(vec![
            Field::new("node_id", DataType::UInt32, false),
            Field::new("score", DataType::Float32, false),
        ])
        .with_metadata(metadata),
    );
    let cols: Vec<ArrayRef> = vec![
        Arc::new(UInt32Array::from(ids)),
        Arc::new(Float32Array::from(vals)),
    ];
    RecordBatch::try_new(schema, cols)
        .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
}

pub(crate) fn build_owned_column_batch(
    graph: &Graph,
    name: &str,
    values: ArrayRef,
    metadata: HashMap<String, String>,
) -> std::result::Result<RecordBatch, Status> {
    let mut ids = graph
        .resource_budget()
        .allocate_output::<u32>(values.len())
        .map_err(tg_err_to_status)?;
    for (i, value) in ids.iter_mut().enumerate() {
        *value = i as u32;
    }
    build_node_columns(name, ids.into_arrow(), values, metadata)
}

pub(crate) fn build_u32_column_batch(
    col_name: &str,
    values: &[u32],
    metadata: HashMap<String, String>,
) -> std::result::Result<RecordBatch, Status> {
    let ids: Vec<u32> = (0..(values.len() as u32)).collect();
    build_node_columns(
        col_name,
        UInt32Array::from(ids),
        Arc::new(UInt32Array::from(values.to_vec())),
        metadata,
    )
}

pub(crate) fn build_node_columns(
    col_name: &str,
    ids: UInt32Array,
    values: ArrayRef,
    metadata: HashMap<String, String>,
) -> std::result::Result<RecordBatch, Status> {
    let schema = Arc::new(
        Schema::new(vec![
            Field::new("node_id", DataType::UInt32, false),
            Field::new(col_name, values.data_type().clone(), false),
        ])
        .with_metadata(metadata),
    );
    let cols: Vec<ArrayRef> = vec![Arc::new(ids), values];
    RecordBatch::try_new(schema, cols)
        .map_err(|e| Status::internal(format!("RecordBatch construction failed: {}", e)))
}

pub(crate) fn build_edge_batch_from_graph(g: &Graph) -> std::result::Result<RecordBatch, Status> {
    let csr = g.as_csr().map_err(tg_err_to_status)?;
    let num_edges = csr.num_edges();
    let mut srcs = Vec::with_capacity(num_edges);
    for u in 0..csr.num_nodes {
        let s = csr.indptr[u] as usize;
        let e = csr.indptr[u + 1] as usize;
        let count = e.saturating_sub(s);
        srcs.resize(srcs.len() + count, u as u32);
    }
    let mut meta = HashMap::new();
    meta.insert("num_nodes".to_string(), csr.num_nodes.to_string());
    meta.insert("num_edges".to_string(), num_edges.to_string());
    meta.insert("directed".to_string(), csr.directed.to_string());

    let schema = Arc::new(
        Schema::new(vec![
            Field::new("src", DataType::UInt32, false),
            Field::new("dst", DataType::UInt32, false),
            Field::new("weight", DataType::Float32, false),
        ])
        .with_metadata(meta),
    );
    let cols: Vec<ArrayRef> = vec![
        Arc::new(UInt32Array::from(srcs)),
        Arc::new(UInt32Array::from(csr.indices.clone())),
        Arc::new(Float32Array::from(csr.weights.clone())),
    ];
    RecordBatch::try_new(schema, cols)
        .map_err(|e| Status::internal(format!("edge RecordBatch construction failed: {}", e)))
}
