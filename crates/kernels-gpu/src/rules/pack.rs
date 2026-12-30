//! Flat storage-buffer column packing (`PackedGpuNodeColumns`) for GPU rule evaluation.

use tg_backend::NodeFeatureTable;

/// Flattened GPU column layout packing all `f32` node columns, optional `[out_deg, in_deg, out_wsum]` stats,
/// and optional raw embeddings into one `f32` buffer, plus all `i64` node columns and optional edge timestamps
/// into one `(lo32, biased_hi32)` `u32` buffer so WebGPU stays strictly `<= 8` storage buffers!
pub struct PackedGpuNodeColumns {
    pub num_nodes: usize,
    pub num_f32_cols: usize,
    pub num_i64_cols: usize,
    pub deg_offset: u32,
    pub vec_offset: u32,
    pub vec_dim: u32,
    pub edge_ts_offset: u32,
    /// Column-major `[col_idx * num_nodes + vid]`, followed by `deg_stats` (`num_nodes.saturating_mul(3)`) and `raw_vecs` (`num_nodes * vec_dim`).
    pub flat_f32: Vec<f32>,
    /// Column-major `[2 * (col_idx * num_nodes + vid)] = lo32`, `[+1] = biased_hi32` (`(val as u64) ^ (1u64 << 63)`),
    /// followed by optional edge timestamps at `edge_ts_offset`.
    pub flat_i64_u32x2: Vec<u32>,
}

impl PackedGpuNodeColumns {
    /// Node values, resident timestamps and streamed timestamps use the
    /// same word order and sign bias for exact signed integer comparisons.
    pub fn append_i64(words: &mut Vec<u32>, values: &[i64]) {
        for &value in values {
            let biased = (value as u64) ^ (1u64 << 63);
            words.extend_from_slice(&[biased as u32, (biased >> 32) as u32]);
        }
    }

    pub fn pack(
        nodes: Option<&NodeFeatureTable>,
        num_nodes: usize,
        deg_stats: Option<(&[u32], &[u32], &[f32])>,
        edge_timestamps_ms: Option<&[i64]>,
    ) -> tg_core::Result<Self> {
        let nf = nodes.map_or(0, |nt| nt.f32_cols.len());
        let ni = nodes.map_or(0, |nt| nt.i64_cols.len());
        let (vec_dim, raw_slice): (usize, &[f32]) = nodes
            .and_then(|nt| {
                if let Some((d, ref raw)) = nt.raw_vectors {
                    Some((d, raw.as_slice()))
                } else if let Some(ref nv) = nt.norm_vectors {
                    Some((nv.dim, nv.normalized_data.as_slice()))
                } else {
                    None
                }
            })
            .unwrap_or((0, &[]));

        let deg_len = if deg_stats.is_some() {
            num_nodes.saturating_mul(3)
        } else {
            0
        };
        let mut flat_f32 = tg_core::workspace::staging::column(
            nf.saturating_add(vec_dim)
                .saturating_mul(num_nodes)
                .saturating_add(deg_len)
                .max(1),
        )?;
        if let Some(nt) = nodes {
            for (_, col) in &nt.f32_cols {
                flat_f32.extend_from_slice(&col[..num_nodes]);
            }
        }
        let deg_offset = flat_f32.len() as u32;
        if let Some((out_d, in_d, out_ws)) = deg_stats {
            for v in 0..num_nodes {
                // Keep the shader's three-word stride when a validated
                // propagation rule needs only a subset of these columns.
                flat_f32.push(out_d.get(v).copied().unwrap_or(0) as f32);
                flat_f32.push(in_d.get(v).copied().unwrap_or(0) as f32);
                flat_f32.push(out_ws.get(v).copied().unwrap_or(0.));
            }
        }
        let vec_offset = flat_f32.len() as u32;
        if vec_dim > 0 && raw_slice.len() >= num_nodes * vec_dim {
            flat_f32.extend_from_slice(&raw_slice[..(num_nodes * vec_dim)]);
        }
        if flat_f32.is_empty() {
            flat_f32.push(0.0);
        }

        let ts_len = edge_timestamps_ms.map_or(0, |t| t.len() * 2);
        let mut flat_i64_u32x2 = tg_core::workspace::staging::column(
            ni.saturating_mul(num_nodes)
                .saturating_mul(2)
                .saturating_add(ts_len)
                .max(2),
        )?;
        if let Some(nt) = nodes {
            for (_, col) in &nt.i64_cols {
                Self::append_i64(&mut flat_i64_u32x2, &col[..num_nodes]);
            }
        }
        let edge_ts_offset = flat_i64_u32x2.len() as u32;
        if let Some(ts_slice) = edge_timestamps_ms {
            Self::append_i64(&mut flat_i64_u32x2, ts_slice);
        }
        if flat_i64_u32x2.is_empty() {
            flat_i64_u32x2.extend_from_slice(&[0, 0]);
        }

        Ok(Self {
            num_nodes,
            num_f32_cols: nf,
            num_i64_cols: ni,
            deg_offset,
            vec_offset,
            vec_dim: vec_dim as u32,
            edge_ts_offset,
            flat_f32,
            flat_i64_u32x2,
        })
    }
}
