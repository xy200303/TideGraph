//! Zero-JSON, bounds-checked little-endian binary wire codec for `tg-distributed`.
//!
//! Bulk numeric arrays (`i64`, `u32`, `f32`, `f64`) are encoded and decoded as contiguous
//! little-endian byte blocks via `bytemuck` on little-endian hosts, eliminating ASCII decimal
//! formatting overhead and shrinking network payloads by ~3x compared to JSON.

use tg_backend::programmable::RawSparseColumns;
use tg_backend::{EdgeKernelSpec, NodeFeatureTable, PropagateSpec, SimilarityMode};
use tg_core::{EntityTileShard, Error, Result, VectorTileShard};

use crate::ops::LocalBipartiteShard;
use crate::partitioner::GraphPartitionShard;
use crate::protocol::{
    BuildTileReq, CsrTileWire, FeatureShardWire, PullStepMode, PullStepReq, PullStepResp, ShardMeta,
};

/// Contiguous binary frame payload writer.
pub struct WireWriter {
    buf: Vec<u8>,
}

impl WireWriter {
    /// Allocate a writer with `capacity_bytes` initial reservation.
    pub fn with_capacity(capacity_bytes: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity_bytes),
        }
    }

    /// Consume writer and return raw payload bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    pub fn write_bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }

    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    #[inline]
    pub fn write_f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn write_f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn write_str(&mut self, s: &str) {
        let bytes = s.as_bytes();
        self.write_u64(bytes.len() as u64);
        self.buf.extend_from_slice(bytes);
    }

    pub fn write_u32_slice(&mut self, slice: &[u32]) {
        self.write_u64(slice.len() as u64);
        #[cfg(target_endian = "little")]
        {
            self.buf.extend_from_slice(bytemuck::cast_slice(slice));
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &x in slice {
                self.write_u32(x);
            }
        }
    }

    pub fn write_i64_slice(&mut self, slice: &[i64]) {
        self.write_u64(slice.len() as u64);
        #[cfg(target_endian = "little")]
        {
            self.buf.extend_from_slice(bytemuck::cast_slice(slice));
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &x in slice {
                self.buf.extend_from_slice(&x.to_le_bytes());
            }
        }
    }

    pub fn write_f32_slice(&mut self, slice: &[f32]) {
        self.write_u64(slice.len() as u64);
        #[cfg(target_endian = "little")]
        {
            self.buf.extend_from_slice(bytemuck::cast_slice(slice));
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &x in slice {
                self.write_f32(x);
            }
        }
    }

    pub fn write_u32_pairs(&mut self, pairs: &[(u32, u32)]) {
        self.write_u64(pairs.len() as u64);
        self.buf.reserve(pairs.len() * 8);
        for &(a, b) in pairs {
            self.buf.extend_from_slice(&a.to_le_bytes());
            self.buf.extend_from_slice(&b.to_le_bytes());
        }
    }

    pub fn write_peer_u32_lists(&mut self, lists: &[(usize, Vec<u32>)]) {
        self.write_u64(lists.len() as u64);
        for (peer, vec) in lists {
            self.write_usize(*peer);
            self.write_u32_slice(vec);
        }
    }
}

/// Bounds-checked binary frame payload reader.
pub struct WireReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> WireReader<'a> {
    /// Wrap a received byte slice for sequential decoding.
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| Error::Runtime("wire decode offset overflow".into()))?;
        if end > self.data.len() {
            return Err(Error::Runtime(format!(
                "truncated binary wire frame: needed {} bytes at offset {}, total {}",
                n,
                self.pos,
                self.data.len()
            )));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    pub fn read_u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    #[inline]
    pub fn read_bool(&mut self) -> Result<bool> {
        Ok(self.read_u8()? != 0)
    }

    #[inline]
    pub fn read_u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    pub fn read_u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    pub fn read_usize(&mut self) -> Result<usize> {
        Ok(self.read_u64()? as usize)
    }

    #[inline]
    pub fn read_f32(&mut self) -> Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    pub fn read_f64(&mut self) -> Result<f64> {
        let b = self.take(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub fn read_string(&mut self) -> Result<String> {
        let len = self.read_usize()?;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_owned)
            .map_err(|e| Error::Runtime(format!("invalid UTF-8 in binary wire string: {}", e)))
    }

    pub fn read_u32_vec(&mut self) -> Result<Vec<u32>> {
        let len = self.read_usize()?;
        let byte_len = len
            .checked_mul(4)
            .ok_or_else(|| Error::Runtime("u32 slice byte length overflow".into()))?;
        let raw = self.take(byte_len)?;
        let mut out = vec![0_u32; len];
        #[cfg(target_endian = "little")]
        {
            bytemuck::cast_slice_mut::<u32, u8>(&mut out).copy_from_slice(raw);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for (i, chunk) in raw.chunks_exact(4).enumerate() {
                out[i] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        Ok(out)
    }

    pub fn read_i64_vec(&mut self) -> Result<Vec<i64>> {
        let len = self.read_usize()?;
        let byte_len = len
            .checked_mul(8)
            .ok_or_else(|| Error::Runtime("i64 slice byte length overflow".into()))?;
        let raw = self.take(byte_len)?;
        let mut out = vec![0_i64; len];
        #[cfg(target_endian = "little")]
        {
            bytemuck::cast_slice_mut::<i64, u8>(&mut out).copy_from_slice(raw);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for (i, chunk) in raw.chunks_exact(8).enumerate() {
                out[i] = i64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
            }
        }
        Ok(out)
    }

    pub fn read_f32_vec(&mut self) -> Result<Vec<f32>> {
        let len = self.read_usize()?;
        let byte_len = len
            .checked_mul(4)
            .ok_or_else(|| Error::Runtime("f32 slice byte length overflow".into()))?;
        let raw = self.take(byte_len)?;
        let mut out = vec![0.0_f32; len];
        #[cfg(target_endian = "little")]
        {
            bytemuck::cast_slice_mut::<f32, u8>(&mut out).copy_from_slice(raw);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for (i, chunk) in raw.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        Ok(out)
    }

    pub fn read_u32_pairs(&mut self) -> Result<Vec<(u32, u32)>> {
        let len = self.read_usize()?;
        let byte_len = len
            .checked_mul(8)
            .ok_or_else(|| Error::Runtime("u32 pair slice byte length overflow".into()))?;
        let raw = self.take(byte_len)?;
        let mut out = Vec::with_capacity(len);
        for chunk in raw.chunks_exact(8) {
            let a = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let b = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            out.push((a, b));
        }
        Ok(out)
    }

    pub fn read_peer_u32_lists(&mut self) -> Result<Vec<(usize, Vec<u32>)>> {
        let count = self.read_usize()?;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            let peer = self.read_usize()?;
            let vec = self.read_u32_vec()?;
            out.push((peer, vec));
        }
        Ok(out)
    }
}

// ============================================================================
// TYPED BINARY CODECS FOR DISTRIBUTED MESSAGES
// ============================================================================

pub(crate) fn encode_partition_shard(sh: &GraphPartitionShard) -> Vec<u8> {
    let approx = 128 + (sh.out_indices.len() + sh.in_local_or_mirror_srcs.len()) * 12;
    let mut w = WireWriter::with_capacity(approx);
    w.write_usize(sh.rank);
    w.write_usize(sh.world_size);
    w.write_usize(sh.global_num_nodes);
    w.write_usize(sh.start_node);
    w.write_usize(sh.num_local_nodes);
    w.write_i64_slice(&sh.out_indptr);
    w.write_u32_slice(&sh.out_indices);
    w.write_f32_slice(&sh.out_weights);
    w.write_f32_slice(&sh.local_out_weight_sums);
    w.write_i64_slice(&sh.in_indptr);
    w.write_u32_slice(&sh.in_local_or_mirror_srcs);
    w.write_f32_slice(&sh.in_raw_weights);
    w.write_f32_slice(&sh.in_norm_weights);
    w.write_u32_slice(&sh.mirror_gids);
    w.write_peer_u32_lists(&sh.pull_requests_by_peer);
    w.write_peer_u32_lists(&sh.pull_mirror_slots_by_peer);
    w.into_bytes()
}

pub(crate) fn decode_partition_shard(bytes: &[u8]) -> Result<GraphPartitionShard> {
    let mut r = WireReader::new(bytes);
    Ok(GraphPartitionShard {
        rank: r.read_usize()?,
        world_size: r.read_usize()?,
        global_num_nodes: r.read_usize()?,
        start_node: r.read_usize()?,
        num_local_nodes: r.read_usize()?,
        out_indptr: r.read_i64_vec()?,
        out_indices: r.read_u32_vec()?,
        out_weights: r.read_f32_vec()?,
        local_out_weight_sums: r.read_f32_vec()?,
        in_indptr: r.read_i64_vec()?,
        in_local_or_mirror_srcs: r.read_u32_vec()?,
        in_raw_weights: r.read_f32_vec()?,
        in_norm_weights: r.read_f32_vec()?,
        mirror_gids: r.read_u32_vec()?,
        pull_requests_by_peer: r.read_peer_u32_lists()?,
        pull_mirror_slots_by_peer: r.read_peer_u32_lists()?,
        device_cache: std::sync::Arc::new(std::sync::OnceLock::new()),
    })
}

pub(crate) fn encode_load_disk_shard_req(
    backing_path: &str,
    is_graphar: bool,
    chunk_nodes: usize,
    rank: usize,
    world_size: usize,
) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(backing_path.len() + 40);
    w.write_str(backing_path);
    w.write_bool(is_graphar);
    w.write_usize(chunk_nodes);
    w.write_usize(rank);
    w.write_usize(world_size);
    w.into_bytes()
}

pub(crate) fn decode_load_disk_shard_req(
    bytes: &[u8],
) -> Result<(String, bool, usize, usize, usize)> {
    let mut r = WireReader::new(bytes);
    Ok((
        r.read_string()?,
        r.read_bool()?,
        r.read_usize()?,
        r.read_usize()?,
        r.read_usize()?,
    ))
}

pub(crate) fn encode_shard_meta(meta: &ShardMeta) -> Vec<u8> {
    let approx = 48 + (meta.mirror_gids.len() + meta.dangling_local_nodes.len()) * 4;
    let mut w = WireWriter::with_capacity(approx);
    w.write_usize(meta.global_num_nodes);
    w.write_usize(meta.start_node);
    w.write_usize(meta.num_local_nodes);
    w.write_u32_slice(&meta.mirror_gids);
    w.write_u32_slice(&meta.dangling_local_nodes);
    w.into_bytes()
}

pub(crate) fn decode_shard_meta(bytes: &[u8]) -> Result<ShardMeta> {
    let mut r = WireReader::new(bytes);
    Ok(ShardMeta {
        global_num_nodes: r.read_usize()?,
        start_node: r.read_usize()?,
        num_local_nodes: r.read_usize()?,
        mirror_gids: r.read_u32_vec()?,
        dangling_local_nodes: r.read_u32_vec()?,
    })
}

pub(crate) fn encode_degree_req(weighted: bool, global_n: usize) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(16);
    w.write_bool(weighted);
    w.write_usize(global_n);
    w.into_bytes()
}

pub(crate) fn decode_degree_req(bytes: &[u8]) -> Result<(bool, usize)> {
    let mut r = WireReader::new(bytes);
    Ok((r.read_bool()?, r.read_usize()?))
}

pub(crate) fn encode_f32_slice_payload(values: &[f32]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(8 + values.len() * 4);
    w.write_f32_slice(values);
    w.into_bytes()
}

pub(crate) fn decode_f32_vec_payload(bytes: &[u8]) -> Result<Vec<f32>> {
    let mut r = WireReader::new(bytes);
    r.read_f32_vec()
}

pub(crate) fn encode_u32_slice_payload(values: &[u32]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(8 + values.len() * 4);
    w.write_u32_slice(values);
    w.into_bytes()
}

pub(crate) fn decode_u32_vec_payload(bytes: &[u8]) -> Result<Vec<u32>> {
    let mut r = WireReader::new(bytes);
    r.read_u32_vec()
}

pub(crate) fn encode_u32_pairs_payload(pairs: &[(u32, u32)]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(8 + pairs.len() * 8);
    w.write_u32_pairs(pairs);
    w.into_bytes()
}

pub(crate) fn decode_u32_pairs_payload(bytes: &[u8]) -> Result<Vec<(u32, u32)>> {
    let mut r = WireReader::new(bytes);
    r.read_u32_pairs()
}

pub(crate) fn encode_bfs_req(depth: u32, frontier: &[u32]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(16 + frontier.len() * 4);
    w.write_u32(depth);
    w.write_u32_slice(frontier);
    w.into_bytes()
}

pub(crate) fn decode_bfs_req(bytes: &[u8]) -> Result<(u32, Vec<u32>)> {
    let mut r = WireReader::new(bytes);
    Ok((r.read_u32()?, r.read_u32_vec()?))
}

pub(crate) fn encode_pull_checkpoint(
    completed_iter: u32,
    dangling_sum: f64,
    scores: &[f32],
) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(32 + scores.len() * 4);
    w.write_u32(0x5447_4350); // "TGCP" checkpoint magic
    w.write_u32(completed_iter);
    w.write_f64(dangling_sum);
    w.write_f32_slice(scores);
    w.into_bytes()
}

pub(crate) fn decode_pull_checkpoint(
    bytes: &[u8],
    expected_nodes: usize,
) -> Result<(u32, f64, Vec<f32>)> {
    let mut r = WireReader::new(bytes);
    let magic = r.read_u32()?;
    if magic != 0x5447_4350 {
        return Err(Error::Runtime(
            "invalid distributed checkpoint header".into(),
        ));
    }
    let iter = r.read_u32()?;
    let dangling_sum = r.read_f64()?;
    let scores = r.read_f32_vec()?;
    if scores.len() != expected_nodes {
        return Err(Error::Runtime(format!(
            "checkpoint vertex count mismatch: expected {}, got {}",
            expected_nodes,
            scores.len()
        )));
    }
    Ok((iter, dangling_sum, scores))
}

pub(crate) fn encode_pull_step_req(req: &PullStepReq) -> Vec<u8> {
    let approx = 64 + (req.mirror_values.len() + req.owned_values.len()) * 4;
    let mut w = WireWriter::with_capacity(approx);
    w.write_u64(req.job_id);
    w.write_u8(match req.mode {
        PullStepMode::PageRank => 0,
        PullStepMode::Eigenvector => 1,
        PullStepMode::Katz => 2,
    });
    w.write_f32(req.alpha);
    w.write_f32(req.beta_base);
    w.write_f32_slice(&req.mirror_values);
    w.write_f32_slice(&req.owned_values);
    match &req.owned_teleport {
        Some(tp) => {
            w.write_bool(true);
            w.write_f32_slice(tp);
        }
        None => w.write_bool(false),
    }
    w.into_bytes()
}

pub(crate) fn decode_pull_step_req(bytes: &[u8]) -> Result<PullStepReq> {
    let mut r = WireReader::new(bytes);
    let job_id = r.read_u64()?;
    let mode = match r.read_u8()? {
        0 => PullStepMode::PageRank,
        1 => PullStepMode::Eigenvector,
        2 => PullStepMode::Katz,
        other => {
            return Err(Error::Runtime(format!(
                "invalid PullStepMode tag {}",
                other
            )));
        }
    };
    let alpha = r.read_f32()?;
    let beta_base = r.read_f32()?;
    let mirror_values = r.read_f32_vec()?;
    let owned_values = r.read_f32_vec()?;
    let owned_teleport = if r.read_bool()? {
        Some(r.read_f32_vec()?)
    } else {
        None
    };
    Ok(PullStepReq {
        job_id,
        mode,
        alpha,
        beta_base,
        mirror_values,
        owned_values,
        owned_teleport,
    })
}

pub(crate) fn encode_pull_step_resp(resp: &PullStepResp) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(32 + resp.next_owned.len() * 4);
    w.write_f32_slice(&resp.next_owned);
    w.write_f64(resp.local_l1_diff);
    w.write_f64(resp.local_l2_sq);
    w.write_f64(resp.local_dangling_sum);
    w.into_bytes()
}

pub(crate) fn decode_pull_step_resp(bytes: &[u8]) -> Result<PullStepResp> {
    let mut r = WireReader::new(bytes);
    Ok(PullStepResp {
        next_owned: r.read_f32_vec()?,
        local_l1_diff: r.read_f64()?,
        local_l2_sq: r.read_f64()?,
        local_dangling_sum: r.read_f64()?,
    })
}

fn write_feature_shard(w: &mut WireWriter, sh: &FeatureShardWire) {
    w.write_u32(sh.start_node_id);
    w.write_usize(sh.num_nodes);
    w.write_usize(sh.num_entities);
    w.write_i64_slice(&sh.indptr);
    w.write_u32_slice(&sh.indices);
    w.write_f32_slice(&sh.node_weight_sums);
    w.write_u32_slice(&sh.degrees);
}

fn read_feature_shard(r: &mut WireReader<'_>) -> Result<EntityTileShard> {
    Ok(EntityTileShard {
        start_node_id: r.read_u32()?,
        num_nodes: r.read_usize()?,
        num_entities: r.read_usize()?,
        indptr: r.read_i64_vec()?,
        indices: r.read_u32_vec()?,
        node_weight_sums: r.read_f32_vec()?,
        degrees: r.read_u32_vec()?,
    })
}

pub(crate) fn encode_build_tile_req(req: &BuildTileReq) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(256 + req.idf_weights.len() * 4);
    w.write_usize(req.top_k);
    w.write_f32(req.threshold_tau);
    w.write_u8(match req.mode {
        SimilarityMode::Exact => 0,
        SimilarityMode::ApproxDoph => 1,
    });
    w.write_f32_slice(&req.idf_weights);
    write_feature_shard(&mut w, &req.anchor_shard);
    w.write_usize(req.all_shards.len());
    for s in &req.all_shards {
        write_feature_shard(&mut w, s);
    }
    w.into_bytes()
}

pub(crate) struct DecodedBuildTileReq {
    pub top_k: usize,
    pub threshold_tau: f32,
    pub mode: SimilarityMode,
    pub idf_weights: Vec<f32>,
    pub anchor: EntityTileShard,
    pub all_shards: Vec<EntityTileShard>,
}

pub(crate) fn decode_build_tile_req(bytes: &[u8]) -> Result<DecodedBuildTileReq> {
    let mut r = WireReader::new(bytes);
    let top_k = r.read_usize()?;
    let threshold_tau = r.read_f32()?;
    let mode = match r.read_u8()? {
        0 => SimilarityMode::Exact,
        1 => SimilarityMode::ApproxDoph,
        other => {
            return Err(Error::Runtime(format!(
                "invalid SimilarityMode tag {}",
                other
            )));
        }
    };
    let idf_weights = r.read_f32_vec()?;
    let anchor = read_feature_shard(&mut r)?;
    let count = r.read_usize()?;
    let mut all_shards = Vec::with_capacity(count);
    for _ in 0..count {
        all_shards.push(read_feature_shard(&mut r)?);
    }
    Ok(DecodedBuildTileReq {
        top_k,
        threshold_tau,
        mode,
        idf_weights,
        anchor,
        all_shards,
    })
}

pub(crate) fn encode_csr_tile_wire(tile: &CsrTileWire) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(32 + tile.indptr.len() * 8 + tile.indices.len() * 8);
    w.write_usize(tile.num_nodes);
    w.write_i64_slice(&tile.indptr);
    w.write_u32_slice(&tile.indices);
    w.write_f32_slice(&tile.weights);
    w.into_bytes()
}

pub(crate) fn decode_csr_tile_wire(bytes: &[u8]) -> Result<CsrTileWire> {
    let mut r = WireReader::new(bytes);
    Ok(CsrTileWire {
        num_nodes: r.read_usize()?,
        indptr: r.read_i64_vec()?,
        indices: r.read_u32_vec()?,
        weights: r.read_f32_vec()?,
    })
}

pub(crate) fn encode_f32_slice_and_f64(values: &[f32], scalar: f64) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(16 + values.len() * 4);
    w.write_f32_slice(values);
    w.write_f64(scalar);
    w.into_bytes()
}

pub(crate) fn decode_f32_vec_and_f64(bytes: &[u8]) -> Result<(Vec<f32>, f64)> {
    let mut r = WireReader::new(bytes);
    Ok((r.read_f32_vec()?, r.read_f64()?))
}

pub(crate) fn encode_u32_f32_pairs(pairs: &[(u32, f32)]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(8 + pairs.len() * 8);
    w.write_u64(pairs.len() as u64);
    for &(u, val) in pairs {
        w.write_u32(u);
        w.write_f32(val);
    }
    w.into_bytes()
}

pub(crate) fn decode_u32_f32_pairs(bytes: &[u8]) -> Result<Vec<(u32, f32)>> {
    let mut r = WireReader::new(bytes);
    let len = r.read_usize()?;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push((r.read_u32()?, r.read_f32()?));
    }
    Ok(out)
}

pub(crate) fn encode_u32_slice_and_u64(values: &[u32], count: u64) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(16 + values.len() * 4);
    w.write_u32_slice(values);
    w.write_u64(count);
    w.into_bytes()
}

pub(crate) fn decode_u32_vec_and_u64(bytes: &[u8]) -> Result<(Vec<u32>, u64)> {
    let mut r = WireReader::new(bytes);
    Ok((r.read_u32_vec()?, r.read_u64()?))
}

pub(crate) fn encode_modularity_resp(
    internal_w: &[f64],
    tot_strength: &[f64],
    local_total: f64,
) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(24 + (internal_w.len() + tot_strength.len()) * 8);
    w.write_usize(internal_w.len());
    for &x in internal_w {
        w.write_f64(x);
    }
    w.write_usize(tot_strength.len());
    for &x in tot_strength {
        w.write_f64(x);
    }
    w.write_f64(local_total);
    w.into_bytes()
}

pub(crate) fn decode_modularity_resp(bytes: &[u8]) -> Result<(Vec<f64>, Vec<f64>, f64)> {
    let mut r = WireReader::new(bytes);
    let n1 = r.read_usize()?;
    let mut internal_w = Vec::with_capacity(n1);
    for _ in 0..n1 {
        internal_w.push(r.read_f64()?);
    }
    let n2 = r.read_usize()?;
    let mut tot_strength = Vec::with_capacity(n2);
    for _ in 0..n2 {
        tot_strength.push(r.read_f64()?);
    }
    let local_total = r.read_f64()?;
    Ok((internal_w, tot_strength, local_total))
}

pub(crate) fn encode_dag_export_resp(
    dag_indptr: &[usize],
    dag_indices: &[u32],
    mirror_vids: &[u32],
) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(
        32 + dag_indptr.len() * 8 + (dag_indices.len() + mirror_vids.len()) * 4,
    );
    w.write_usize(dag_indptr.len());
    for &p in dag_indptr {
        w.write_usize(p);
    }
    w.write_u32_slice(dag_indices);
    w.write_u32_slice(mirror_vids);
    w.into_bytes()
}

pub(crate) fn decode_dag_export_resp(bytes: &[u8]) -> Result<(Vec<usize>, Vec<u32>, Vec<u32>)> {
    let mut r = WireReader::new(bytes);
    let ip_len = r.read_usize()?;
    let mut dag_indptr = Vec::with_capacity(ip_len);
    for _ in 0..ip_len {
        dag_indptr.push(r.read_usize()?);
    }
    let dag_indices = r.read_u32_vec()?;
    let mirror_vids = r.read_u32_vec()?;
    Ok((dag_indptr, dag_indices, mirror_vids))
}

pub(crate) fn encode_triangles_req(
    global_num_nodes: usize,
    mirror_dag_indptr: &[usize],
    mirror_dag_indices: &[u32],
) -> Vec<u8> {
    let mut w =
        WireWriter::with_capacity(24 + mirror_dag_indptr.len() * 8 + mirror_dag_indices.len() * 4);
    w.write_usize(global_num_nodes);
    w.write_usize(mirror_dag_indptr.len());
    for &p in mirror_dag_indptr {
        w.write_usize(p);
    }
    w.write_u32_slice(mirror_dag_indices);
    w.into_bytes()
}

pub(crate) fn decode_triangles_req(bytes: &[u8]) -> Result<(usize, Vec<usize>, Vec<u32>)> {
    let mut r = WireReader::new(bytes);
    let global_n = r.read_usize()?;
    let ip_len = r.read_usize()?;
    let mut mirror_dag_indptr = Vec::with_capacity(ip_len);
    for _ in 0..ip_len {
        mirror_dag_indptr.push(r.read_usize()?);
    }
    let mirror_dag_indices = r.read_u32_vec()?;
    Ok((global_n, mirror_dag_indptr, mirror_dag_indices))
}

pub(crate) fn encode_triangles_resp(local_total: u64, node_increments: &[(u32, u64)]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(16 + node_increments.len() * 12);
    w.write_u64(local_total);
    w.write_usize(node_increments.len());
    for &(vid, cnt) in node_increments {
        w.write_u32(vid);
        w.write_u64(cnt);
    }
    w.into_bytes()
}

pub(crate) fn decode_triangles_resp(bytes: &[u8]) -> Result<(u64, Vec<(u32, u64)>)> {
    let mut r = WireReader::new(bytes);
    let local_total = r.read_u64()?;
    let len = r.read_usize()?;
    let mut inc = Vec::with_capacity(len);
    for _ in 0..len {
        inc.push((r.read_u32()?, r.read_u64()?));
    }
    Ok((local_total, inc))
}

pub(crate) fn encode_install_bipartite_req(
    tile: &EntityTileShard,
    idf_weights: &[f32],
    seed_slice: &[f32],
) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(
        128 + tile.size_bytes() + (idf_weights.len() + seed_slice.len()) * 4,
    );
    let fw = FeatureShardWire::from_tile(tile);
    write_feature_shard(&mut w, &fw);
    w.write_f32_slice(idf_weights);
    w.write_f32_slice(seed_slice);
    w.into_bytes()
}

pub(crate) fn decode_install_bipartite_req(bytes: &[u8]) -> Result<LocalBipartiteShard> {
    let mut r = WireReader::new(bytes);
    let tile = read_feature_shard(&mut r)?;
    let idf_weights = r.read_f32_vec()?;
    let seed_slice = r.read_f32_vec()?;
    Ok(LocalBipartiteShard {
        tile,
        idf_weights,
        seed_slice,
        device_cache: std::sync::Arc::new(std::sync::OnceLock::new()),
    })
}

pub(crate) fn encode_bipartite_gather_req(
    restart_coeff: f32,
    alpha: f32,
    cur_x_owned: &[f32],
    z_scaled: &[f32],
) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(24 + (cur_x_owned.len() + z_scaled.len()) * 4);
    w.write_f32(restart_coeff);
    w.write_f32(alpha);
    w.write_f32_slice(cur_x_owned);
    w.write_f32_slice(z_scaled);
    w.into_bytes()
}

pub(crate) fn decode_bipartite_gather_req(bytes: &[u8]) -> Result<(f32, f32, Vec<f32>, Vec<f32>)> {
    let mut r = WireReader::new(bytes);
    Ok((
        r.read_f32()?,
        r.read_f32()?,
        r.read_f32_vec()?,
        r.read_f32_vec()?,
    ))
}

fn write_vector_shard(w: &mut WireWriter, sh: &VectorTileShard) {
    w.write_u32(sh.start_node_id);
    w.write_usize(sh.num_nodes);
    w.write_usize(sh.dim);
    w.write_f32_slice(&sh.normalized_data);
    w.write_usize(sh.is_zero_vec.len());
    for &z in &sh.is_zero_vec {
        w.write_bool(z);
    }
}

fn read_vector_shard(r: &mut WireReader<'_>) -> Result<VectorTileShard> {
    let start_node_id = r.read_u32()?;
    let num_nodes = r.read_usize()?;
    let dim = r.read_usize()?;
    let normalized_data = r.read_f32_vec()?;
    let zlen = r.read_usize()?;
    let mut is_zero_vec = Vec::with_capacity(zlen);
    for _ in 0..zlen {
        is_zero_vec.push(r.read_bool()?);
    }
    Ok(VectorTileShard {
        start_node_id,
        num_nodes,
        dim,
        normalized_data,
        is_zero_vec,
    })
}

pub(crate) struct DecodedBuildCosineReq {
    pub top_k: usize,
    pub threshold_tau: f32,
    pub anchor: VectorTileShard,
    pub all_shards: Vec<VectorTileShard>,
}

pub(crate) fn encode_build_cosine_req(
    top_k: usize,
    threshold_tau: f32,
    anchor: &VectorTileShard,
    all_shards: &[VectorTileShard],
) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(128 + anchor.normalized_data.len() * 4);
    w.write_usize(top_k);
    w.write_f32(threshold_tau);
    write_vector_shard(&mut w, anchor);
    w.write_usize(all_shards.len());
    for s in all_shards {
        write_vector_shard(&mut w, s);
    }
    w.into_bytes()
}

pub(crate) fn decode_build_cosine_req(bytes: &[u8]) -> Result<DecodedBuildCosineReq> {
    let mut r = WireReader::new(bytes);
    let top_k = r.read_usize()?;
    let threshold_tau = r.read_f32()?;
    let anchor = read_vector_shard(&mut r)?;
    let count = r.read_usize()?;
    let mut all_shards = Vec::with_capacity(count);
    for _ in 0..count {
        all_shards.push(read_vector_shard(&mut r)?);
    }
    Ok(DecodedBuildCosineReq {
        top_k,
        threshold_tau,
        anchor,
        all_shards,
    })
}

fn write_node_feature_table(w: &mut WireWriter, nt: &NodeFeatureTable) {
    w.write_usize(nt.num_nodes);
    if let Some(ref names) = nt.node_names {
        w.write_bool(true);
        w.write_usize(names.len());
        for s in names {
            w.write_str(s);
        }
    } else {
        w.write_bool(false);
    }
    w.write_usize(nt.f32_cols.len());
    for (name, col) in &nt.f32_cols {
        w.write_str(name);
        w.write_f32_slice(col);
    }
    w.write_usize(nt.i64_cols.len());
    for (name, col) in &nt.i64_cols {
        w.write_str(name);
        w.write_i64_slice(col);
    }
    if let Some((dim, ref raw)) = nt.raw_vectors {
        w.write_bool(true);
        w.write_usize(dim);
        w.write_f32_slice(raw);
    } else if let Some(ref nv) = nt.norm_vectors {
        w.write_bool(true);
        w.write_usize(nv.dim);
        w.write_f32_slice(&nv.normalized_data);
    } else {
        w.write_bool(false);
    }
    if let Some(ref fs) = nt.sparse_features {
        w.write_bool(true);
        w.write_usize(fs.num_entities);
        w.write_i64_slice(&fs.indptr);
        w.write_u32_slice(&fs.indices);
        w.write_f32_slice(&fs.idf_weights);
    } else if let Some(ref rs) = nt.raw_sparse {
        w.write_bool(true);
        w.write_usize(rs.num_entities);
        w.write_i64_slice(&rs.indptr);
        w.write_u32_slice(&rs.indices);
        w.write_f32_slice(&rs.idf_weights);
    } else {
        w.write_bool(false);
    }
}

fn read_node_feature_table(r: &mut WireReader<'_>) -> Result<NodeFeatureTable> {
    let num_nodes = r.read_usize()?;
    let node_names = if r.read_bool()? {
        let len = r.read_usize()?;
        let mut v = Vec::with_capacity(len);
        for _ in 0..len {
            v.push(r.read_string()?);
        }
        Some(v)
    } else {
        None
    };
    let nf = r.read_usize()?;
    let mut f32_cols = Vec::with_capacity(nf);
    for _ in 0..nf {
        let name = r.read_string()?;
        let col = r.read_f32_vec()?;
        f32_cols.push((name, col));
    }
    let ni = r.read_usize()?;
    let mut i64_cols = Vec::with_capacity(ni);
    for _ in 0..ni {
        let name = r.read_string()?;
        let col = r.read_i64_vec()?;
        i64_cols.push((name, col));
    }
    let raw_vectors = if r.read_bool()? {
        let dim = r.read_usize()?;
        let raw = r.read_f32_vec()?;
        Some((dim, raw))
    } else {
        None
    };
    let raw_sparse = if r.read_bool()? {
        let num_entities = r.read_usize()?;
        let indptr = r.read_i64_vec()?;
        let indices = r.read_u32_vec()?;
        let idf_weights = r.read_f32_vec()?;
        Some(RawSparseColumns {
            num_entities,
            indptr,
            indices,
            idf_weights,
        })
    } else {
        None
    };
    let mut nt = NodeFeatureTable {
        num_nodes,
        node_names,
        f32_cols,
        i64_cols,
        raw_vectors,
        raw_sparse,
        norm_vectors: None,
        sparse_features: None,
    };
    nt.ensure_derived_caches()?;
    Ok(nt)
}

pub(crate) struct DecodedBuildKernelTileReq {
    pub anchor_start: usize,
    pub anchor_count: usize,
    pub nodes: NodeFeatureTable,
    pub spec: EdgeKernelSpec,
}

pub(crate) fn encode_build_kernel_tile_req(
    anchor_start: usize,
    anchor_count: usize,
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
) -> Result<Vec<u8>> {
    let spec_json = spec.to_json()?;
    let mut w = WireWriter::with_capacity(256 + spec_json.len());
    w.write_usize(anchor_start);
    w.write_usize(anchor_count);
    w.write_str(&spec_json);
    write_node_feature_table(&mut w, nodes);
    Ok(w.into_bytes())
}

pub(crate) fn decode_build_kernel_tile_req(bytes: &[u8]) -> Result<DecodedBuildKernelTileReq> {
    let mut r = WireReader::new(bytes);
    let anchor_start = r.read_usize()?;
    let anchor_count = r.read_usize()?;
    let spec_json = r.read_string()?;
    let spec = EdgeKernelSpec::from_json(&spec_json)?;
    let nodes = read_node_feature_table(&mut r)?;
    Ok(DecodedBuildKernelTileReq {
        anchor_start,
        anchor_count,
        nodes,
        spec,
    })
}

pub(crate) struct DecodedInstallPropagateReq {
    pub spec: PropagateSpec,
    pub global_out_degs: Vec<u32>,
    pub global_in_degs: Vec<u32>,
    pub global_out_wsums: Vec<f32>,
}

pub(crate) fn encode_install_propagate_req(
    spec: &PropagateSpec,
    global_out_degs: &[u32],
    global_in_degs: &[u32],
    global_out_wsums: &[f32],
) -> Result<Vec<u8>> {
    let mut stripped = spec.clone();
    stripped.init_state = Vec::new();
    stripped.node_features = None;
    let ast_json = stripped.to_json()?;

    let mut w = WireWriter::with_capacity(256 + ast_json.len() + spec.init_state.len() * 4);
    w.write_str(&ast_json);
    w.write_f32_slice(&spec.init_state);
    if let Some(ref nt) = spec.node_features {
        w.write_bool(true);
        write_node_feature_table(&mut w, nt);
    } else {
        w.write_bool(false);
    }
    w.write_u32_slice(global_out_degs);
    w.write_u32_slice(global_in_degs);
    w.write_f32_slice(global_out_wsums);
    Ok(w.into_bytes())
}

pub(crate) fn decode_install_propagate_req(bytes: &[u8]) -> Result<DecodedInstallPropagateReq> {
    let mut r = WireReader::new(bytes);
    let ast_json = r.read_string()?;
    let mut spec = PropagateSpec::from_json(&ast_json)?;
    spec.init_state = r.read_f32_vec()?;
    spec.node_features = if r.read_bool()? {
        Some(read_node_feature_table(&mut r)?)
    } else {
        None
    };
    let global_out_degs = r.read_u32_vec()?;
    let global_in_degs = r.read_u32_vec()?;
    let global_out_wsums = r.read_f32_vec()?;
    Ok(DecodedInstallPropagateReq {
        spec,
        global_out_degs,
        global_in_degs,
        global_out_wsums,
    })
}

pub(crate) fn encode_propagate_step_req(iter: u32, boundary_states: &[f32]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(16 + boundary_states.len() * 4);
    w.write_u32(iter);
    w.write_f32_slice(boundary_states);
    w.into_bytes()
}

pub(crate) fn decode_propagate_step_req(bytes: &[u8]) -> Result<(u32, Vec<f32>)> {
    let mut r = WireReader::new(bytes);
    let iter = r.read_u32()?;
    let boundary_states = r.read_f32_vec()?;
    Ok((iter, boundary_states))
}

// ============================================================================
// 10B-EDGE SHUFFLE, OBJECT-STORE URI SHARD, FRONTIER NEIGHBORS & MULTILEVEL LEIDEN
// ============================================================================

pub(crate) fn encode_load_uri_shard_req(uri: &str, rank: usize, world_size: usize) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(uri.len() + 32);
    w.write_str(uri);
    w.write_usize(rank);
    w.write_usize(world_size);
    w.into_bytes()
}

pub(crate) fn decode_load_uri_shard_req(bytes: &[u8]) -> Result<(String, usize, usize)> {
    let mut r = WireReader::new(bytes);
    Ok((r.read_string()?, r.read_usize()?, r.read_usize()?))
}

fn write_weighted_triples(w: &mut WireWriter, edges: &[(u32, u32, f32)]) {
    w.write_usize(edges.len());
    for &(u, v, wt) in edges {
        w.write_u32(u);
        w.write_u32(v);
        w.write_f32(wt);
    }
}

fn read_weighted_triples(r: &mut WireReader<'_>) -> Result<Vec<(u32, u32, f32)>> {
    let len = r.read_usize()?;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push((r.read_u32()?, r.read_u32()?, r.read_f32()?));
    }
    Ok(out)
}

pub(crate) type DecodedShuffleStage1Req = (
    usize,
    usize,
    usize,
    Vec<(u32, u32, f32)>,
    Vec<(u32, u32, f32)>,
);

pub(crate) fn encode_shuffle_stage1_req(
    global_num_nodes: usize,
    rank: usize,
    world_size: usize,
    out_edges: &[(u32, u32, f32)],
    in_edges: &[(u32, u32, f32)],
) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(48 + (out_edges.len() + in_edges.len()) * 12);
    w.write_usize(global_num_nodes);
    w.write_usize(rank);
    w.write_usize(world_size);
    write_weighted_triples(&mut w, out_edges);
    write_weighted_triples(&mut w, in_edges);
    w.into_bytes()
}

pub(crate) fn decode_shuffle_stage1_req(bytes: &[u8]) -> Result<DecodedShuffleStage1Req> {
    let mut r = WireReader::new(bytes);
    Ok((
        r.read_usize()?,
        r.read_usize()?,
        r.read_usize()?,
        read_weighted_triples(&mut r)?,
        read_weighted_triples(&mut r)?,
    ))
}

pub(crate) fn encode_shuffle_stage1_resp(
    start_node: usize,
    local_out_sums: &[f32],
    mirror_gids: &[u32],
) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(32 + (local_out_sums.len() + mirror_gids.len()) * 4);
    w.write_usize(start_node);
    w.write_f32_slice(local_out_sums);
    w.write_u32_slice(mirror_gids);
    w.into_bytes()
}

pub(crate) fn decode_shuffle_stage1_resp(bytes: &[u8]) -> Result<(usize, Vec<f32>, Vec<u32>)> {
    let mut r = WireReader::new(bytes);
    Ok((r.read_usize()?, r.read_f32_vec()?, r.read_u32_vec()?))
}

#[derive(Debug, Clone)]
pub(crate) struct ShardVertexNeighborhood {
    pub vid: u32,
    pub total_deg: u32,
    pub out_edges: Vec<(u32, f32)>,
    pub in_edges: Vec<(u32, f32)>,
}

pub(crate) fn encode_shard_neighbors_req(include_incoming: bool, frontier: &[u32]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(16 + frontier.len() * 4);
    w.write_bool(include_incoming);
    w.write_u32_slice(frontier);
    w.into_bytes()
}

pub(crate) fn decode_shard_neighbors_req(bytes: &[u8]) -> Result<(bool, Vec<u32>)> {
    let mut r = WireReader::new(bytes);
    Ok((r.read_bool()?, r.read_u32_vec()?))
}

pub(crate) fn encode_shard_neighbors_resp(rows: &[ShardVertexNeighborhood]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(16 + rows.len() * 32);
    w.write_usize(rows.len());
    for row in rows {
        w.write_u32(row.vid);
        w.write_u32(row.total_deg);
        w.write_usize(row.out_edges.len());
        for &(v, wt) in &row.out_edges {
            w.write_u32(v);
            w.write_f32(wt);
        }
        w.write_usize(row.in_edges.len());
        for &(u, wt) in &row.in_edges {
            w.write_u32(u);
            w.write_f32(wt);
        }
    }
    w.into_bytes()
}

pub(crate) fn decode_shard_neighbors_resp(bytes: &[u8]) -> Result<Vec<ShardVertexNeighborhood>> {
    let mut r = WireReader::new(bytes);
    let count = r.read_usize()?;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let vid = r.read_u32()?;
        let total_deg = r.read_u32()?;
        let olen = r.read_usize()?;
        let mut out_edges = Vec::with_capacity(olen);
        for _ in 0..olen {
            out_edges.push((r.read_u32()?, r.read_f32()?));
        }
        let ilen = r.read_usize()?;
        let mut in_edges = Vec::with_capacity(ilen);
        for _ in 0..ilen {
            in_edges.push((r.read_u32()?, r.read_f32()?));
        }
        out.push(ShardVertexNeighborhood {
            vid,
            total_deg,
            out_edges,
            in_edges,
        });
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub(crate) struct LeidenLevelShard {
    pub start_node: usize,
    pub num_local_nodes: usize,
    pub mod_indptr: Vec<usize>,
    pub mod_indices: Vec<u32>,
    pub mod_weights: Vec<f64>,
    pub mod_self_loops: Vec<f64>,
    pub mod_node_strengths: Vec<f64>,
    pub node_sizes: Vec<f64>,
    pub local_total_weight: f64,
}

pub(crate) fn encode_leiden_level_shard(sh: &LeidenLevelShard) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(64 + sh.mod_indices.len() * 12);
    w.write_usize(sh.start_node);
    w.write_usize(sh.num_local_nodes);
    w.write_usize(sh.mod_indptr.len());
    for &p in &sh.mod_indptr {
        w.write_usize(p);
    }
    w.write_u32_slice(&sh.mod_indices);
    w.write_usize(sh.mod_weights.len());
    for &wt in &sh.mod_weights {
        w.write_f64(wt);
    }
    w.write_usize(sh.mod_self_loops.len());
    for &sl in &sh.mod_self_loops {
        w.write_f64(sl);
    }
    w.write_usize(sh.mod_node_strengths.len());
    for &st in &sh.mod_node_strengths {
        w.write_f64(st);
    }
    w.write_usize(sh.node_sizes.len());
    for &sz in &sh.node_sizes {
        w.write_f64(sz);
    }
    w.write_f64(sh.local_total_weight);
    w.into_bytes()
}

pub(crate) fn decode_leiden_level_shard(bytes: &[u8]) -> Result<LeidenLevelShard> {
    let mut r = WireReader::new(bytes);
    let start_node = r.read_usize()?;
    let num_local_nodes = r.read_usize()?;
    let ip_len = r.read_usize()?;
    let mut mod_indptr = Vec::with_capacity(ip_len);
    for _ in 0..ip_len {
        mod_indptr.push(r.read_usize()?);
    }
    let mod_indices = r.read_u32_vec()?;
    let mw_len = r.read_usize()?;
    let mut mod_weights = Vec::with_capacity(mw_len);
    for _ in 0..mw_len {
        mod_weights.push(r.read_f64()?);
    }
    let sl_len = r.read_usize()?;
    let mut mod_self_loops = Vec::with_capacity(sl_len);
    for _ in 0..sl_len {
        mod_self_loops.push(r.read_f64()?);
    }
    let ns_len = r.read_usize()?;
    let mut mod_node_strengths = Vec::with_capacity(ns_len);
    for _ in 0..ns_len {
        mod_node_strengths.push(r.read_f64()?);
    }
    let sz_len = r.read_usize()?;
    let mut node_sizes = Vec::with_capacity(sz_len);
    for _ in 0..sz_len {
        node_sizes.push(r.read_f64()?);
    }
    let local_total_weight = r.read_f64()?;
    Ok(LeidenLevelShard {
        start_node,
        num_local_nodes,
        mod_indptr,
        mod_indices,
        mod_weights,
        mod_self_loops,
        mod_node_strengths,
        node_sizes,
        local_total_weight,
    })
}

pub(crate) struct DecodedLeidenMoveReq {
    pub penalty_scale: f64,
    pub is_cpm: bool,
    pub color_bucket: u32,
    pub color_mod: u32,
    pub labels: Vec<u32>,
    pub comm_mass: Vec<f64>,
}

pub(crate) fn encode_leiden_move_req(
    penalty_scale: f64,
    is_cpm: bool,
    color_bucket: u32,
    color_mod: u32,
    labels: &[u32],
    comm_mass: &[f64],
) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(40 + labels.len() * 4 + comm_mass.len() * 8);
    w.write_f64(penalty_scale);
    w.write_bool(is_cpm);
    w.write_u32(color_bucket);
    w.write_u32(color_mod);
    w.write_u32_slice(labels);
    w.write_usize(comm_mass.len());
    for &m in comm_mass {
        w.write_f64(m);
    }
    w.into_bytes()
}

pub(crate) fn decode_leiden_move_req(bytes: &[u8]) -> Result<DecodedLeidenMoveReq> {
    let mut r = WireReader::new(bytes);
    let penalty_scale = r.read_f64()?;
    let is_cpm = r.read_bool()?;
    let color_bucket = r.read_u32()?;
    let color_mod = r.read_u32()?;
    let labels = r.read_u32_vec()?;
    let mlen = r.read_usize()?;
    let mut comm_mass = Vec::with_capacity(mlen);
    for _ in 0..mlen {
        comm_mass.push(r.read_f64()?);
    }
    Ok(DecodedLeidenMoveReq {
        penalty_scale,
        is_cpm,
        color_bucket,
        color_mod,
        labels,
        comm_mass,
    })
}

pub(crate) fn encode_leiden_intra_wcc_req(comm_labels: &[u32], comp_labels: &[u32]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(24 + (comm_labels.len() + comp_labels.len()) * 4);
    w.write_u32_slice(comm_labels);
    w.write_u32_slice(comp_labels);
    w.into_bytes()
}

pub(crate) fn decode_leiden_intra_wcc_req(bytes: &[u8]) -> Result<(Vec<u32>, Vec<u32>)> {
    let mut r = WireReader::new(bytes);
    Ok((r.read_u32_vec()?, r.read_u32_vec()?))
}

pub(crate) type CoarsenedShardPart = (Vec<f64>, Vec<f64>, Vec<(u32, u32, f64)>);

pub(crate) fn encode_leiden_coarsen_resp(
    self_loops: &[f64],
    super_sizes: &[f64],
    super_edges: &[(u32, u32, f64)],
) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(
        32 + (self_loops.len() + super_sizes.len()) * 8 + super_edges.len() * 16,
    );
    w.write_usize(self_loops.len());
    for &x in self_loops {
        w.write_f64(x);
    }
    w.write_usize(super_sizes.len());
    for &x in super_sizes {
        w.write_f64(x);
    }
    w.write_usize(super_edges.len());
    for &(cu, cv, wt) in super_edges {
        w.write_u32(cu);
        w.write_u32(cv);
        w.write_f64(wt);
    }
    w.into_bytes()
}

pub(crate) fn decode_leiden_coarsen_resp(bytes: &[u8]) -> Result<CoarsenedShardPart> {
    let mut r = WireReader::new(bytes);
    let n1 = r.read_usize()?;
    let mut self_loops = Vec::with_capacity(n1);
    for _ in 0..n1 {
        self_loops.push(r.read_f64()?);
    }
    let n2 = r.read_usize()?;
    let mut super_sizes = Vec::with_capacity(n2);
    for _ in 0..n2 {
        super_sizes.push(r.read_f64()?);
    }
    let ne = r.read_usize()?;
    let mut super_edges = Vec::with_capacity(ne);
    for _ in 0..ne {
        super_edges.push((r.read_u32()?, r.read_u32()?, r.read_f64()?));
    }
    Ok((self_loops, super_sizes, super_edges))
}

pub(crate) type LeidenQualityPart = (Vec<f64>, Vec<f64>, Vec<f64>, f64);

pub(crate) fn encode_leiden_quality_resp(
    internal_w: &[f64],
    tot_strength: &[f64],
    tot_size: &[f64],
    local_total_2m: f64,
) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(
        32 + (internal_w.len() + tot_strength.len() + tot_size.len()) * 8,
    );
    w.write_usize(internal_w.len());
    for &x in internal_w {
        w.write_f64(x);
    }
    w.write_usize(tot_strength.len());
    for &x in tot_strength {
        w.write_f64(x);
    }
    w.write_usize(tot_size.len());
    for &x in tot_size {
        w.write_f64(x);
    }
    w.write_f64(local_total_2m);
    w.into_bytes()
}

pub(crate) fn decode_leiden_quality_resp(bytes: &[u8]) -> Result<LeidenQualityPart> {
    let mut r = WireReader::new(bytes);
    let n1 = r.read_usize()?;
    let mut internal_w = Vec::with_capacity(n1);
    for _ in 0..n1 {
        internal_w.push(r.read_f64()?);
    }
    let n2 = r.read_usize()?;
    let mut tot_strength = Vec::with_capacity(n2);
    for _ in 0..n2 {
        tot_strength.push(r.read_f64()?);
    }
    let n3 = r.read_usize()?;
    let mut tot_size = Vec::with_capacity(n3);
    for _ in 0..n3 {
        tot_size.push(r.read_f64()?);
    }
    let local_total_2m = r.read_f64()?;
    Ok((internal_w, tot_strength, tot_size, local_total_2m))
}
