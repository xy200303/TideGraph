//! Zero-JSON, bounds-checked little-endian binary wire codec for `tg-distributed`.
//!
//! Bulk numeric arrays (`i64`, `u32`, `f32`, `f64`) are encoded and decoded as contiguous
//! little-endian byte blocks via `bytemuck` on little-endian hosts, eliminating ASCII decimal
//! formatting overhead and shrinking network payloads by ~3x compared to JSON.

use tg_backend::{EdgeKernelSpec, NodeFeatureTable};
use tg_core::{Error, Result};

use crate::protocol::CsrTileWire;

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
        usize::try_from(self.read_u64()?)
            .map_err(|_| Error::Runtime("wire size exceeds addressable memory".into()))
    }

    // A count must fit the received payload before it can drive an allocation.
    // For nested arrays each item's minimum includes its length prefixes.
    fn read_list<T>(
        &mut self,
        min_item_bytes: usize,
        mut read: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<Vec<T>> {
        let count = self.read_usize()?;
        if count > (self.data.len() - self.pos) / min_item_bytes {
            return Err(Error::Runtime("truncated wire list".into()));
        }
        let mut result = Vec::new();
        result
            .try_reserve_exact(count)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        for _ in 0..count {
            result.push(read(self)?);
        }
        Ok(result)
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
        let mut out = tg_backend::symmetric::column(len, 0f32)?;
        #[cfg(target_endian = "little")]
        bytemuck::cast_slice_mut::<f32, u8>(&mut out).copy_from_slice(raw);
        #[cfg(target_endian = "big")]
        for (value, bytes) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*bytes);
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
        for chunk in raw.as_chunks::<8>().0 {
            let a = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let b = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            out.push((a, b));
        }
        Ok(out)
    }
}

// ============================================================================
// TYPED BINARY CODECS FOR DISTRIBUTED MESSAGES
// ============================================================================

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

pub(crate) fn encode_u32_pairs_payload(pairs: &[(u32, u32)]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(8 + pairs.len() * 8);
    w.write_u32_pairs(pairs);
    w.into_bytes()
}

pub(crate) fn decode_u32_pairs_payload(bytes: &[u8]) -> Result<Vec<(u32, u32)>> {
    let mut r = WireReader::new(bytes);
    r.read_u32_pairs()
}

pub(crate) fn encode_leiden_labels(num_communities: u32, labels: &[u32]) -> Vec<u8> {
    let mut w = WireWriter::with_capacity(16 + labels.len() * 4);
    w.write_u32(num_communities);
    w.write_u32_slice(labels);
    w.into_bytes()
}

pub(crate) fn decode_leiden_labels(bytes: &[u8]) -> Result<(u32, Vec<u32>)> {
    let mut r = WireReader::new(bytes);
    Ok((r.read_u32()?, r.read_u32_vec()?))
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

/// The coordinator retains labels and output-only attributes. Do not
/// clone an entire feature table to make a projection for a single peer.
fn write_node_feature_table(
    w: &mut WireWriter,
    nt: &NodeFeatureTable,
    used: &tg_backend::RuleInputs<'_>,
) {
    w.write_usize(nt.num_nodes);
    w.write_bool(false);
    let floats = nt
        .f32_cols
        .iter()
        .filter(|(name, _)| used.node_columns.contains(name.as_str()));
    w.write_usize(floats.clone().count());
    for (name, col) in floats {
        w.write_str(name);
        w.write_f32_slice(col);
    }
    let ints = nt
        .i64_cols
        .iter()
        .filter(|(name, _)| used.node_columns.contains(name.as_str()));
    w.write_usize(ints.clone().count());
    for (name, col) in ints {
        w.write_str(name);
        w.write_i64_slice(col);
    }
    if used.dense
        && let Some((dim, raw)) = &nt.raw_vectors
    {
        w.write_bool(true);
        w.write_usize(*dim);
        w.write_f32_slice(raw);
    } else {
        w.write_bool(false);
    }
    if used.sparse
        && let Some(fs) = &nt.sparse_features
    {
        w.write_bool(true);
        w.write_usize(fs.num_entities);
        w.write_i64_slice(&fs.indptr);
        w.write_u32_slice(&fs.indices);
        w.write_f32_slice(&fs.idf_weights);
    } else {
        w.write_bool(false);
    }
}

fn read_node_feature_table(r: &mut WireReader<'_>) -> Result<NodeFeatureTable> {
    let num_nodes = r.read_usize()?;
    let node_names = if r.read_bool()? {
        Some(r.read_list(8, WireReader::read_string)?)
    } else {
        None
    };
    let f32_cols = r.read_list(16, |r| Ok((r.read_string()?, r.read_f32_vec()?)))?;
    let i64_cols = r.read_list(16, |r| Ok((r.read_string()?, r.read_i64_vec()?)))?;
    let raw_vectors = if r.read_bool()? {
        let dim = r.read_usize()?;
        let raw = r.read_f32_vec()?;
        Some((dim, raw))
    } else {
        None
    };
    let sparse_features = if r.read_bool()? {
        let num_entities = r.read_usize()?;
        let indptr = r.read_i64_vec()?;
        let indices = r.read_u32_vec()?;
        let idf_weights = r.read_f32_vec()?;
        Some(std::sync::Arc::new(tg_core::BipartiteFeatureSet::new(
            num_nodes,
            num_entities,
            indptr,
            indices,
            idf_weights,
            None,
            None,
        )?))
    } else {
        None
    };
    let mut nt = NodeFeatureTable {
        num_nodes,
        node_names,
        f32_cols,
        i64_cols,
        raw_vectors,
        sparse_features,
        norm_vectors: None,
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
) -> Result<super::Payload> {
    let used = spec.inputs(Some(nodes), None)?;
    let spec_json = spec.to_json()?;
    // Three size fields, node count, two column counts and three flags.
    let mut size = 51usize.saturating_add(spec_json.len());
    for (name, col) in &nodes.f32_cols {
        if used.node_columns.contains(name.as_str()) {
            size = size
                .saturating_add(16 + name.len())
                .saturating_add(size_of_val(col.as_slice()));
        }
    }
    for (name, col) in &nodes.i64_cols {
        if used.node_columns.contains(name.as_str()) {
            size = size
                .saturating_add(16 + name.len())
                .saturating_add(size_of_val(col.as_slice()));
        }
    }
    if used.dense
        && let Some((_, raw)) = &nodes.raw_vectors
    {
        size = size
            .saturating_add(16)
            .saturating_add(size_of_val(raw.as_slice()));
    }
    if used.sparse
        && let Some(fs) = &nodes.sparse_features
    {
        size = size
            .saturating_add(32)
            .saturating_add(size_of_val(fs.indptr.as_slice()))
            .saturating_add(size_of_val(fs.indices.as_slice()))
            .saturating_add(size_of_val(fs.idf_weights.as_slice()));
    }
    super::Payload::encode(size, || {
        let mut w = WireWriter::with_capacity(size);
        w.write_usize(anchor_start);
        w.write_usize(anchor_count);
        w.write_str(&spec_json);
        write_node_feature_table(&mut w, nodes, &used);
        Ok(w.into_bytes())
    })
}

pub(crate) fn decode_build_kernel_tile_req(bytes: &[u8]) -> Result<DecodedBuildKernelTileReq> {
    let mut r = WireReader::new(bytes);
    let anchor_start = r.read_usize()?;
    let anchor_count = r.read_usize()?;
    let spec_json = r.read_string()?;
    let spec = EdgeKernelSpec::from_json(&spec_json)?;
    let nodes = read_node_feature_table(&mut r)?;
    if r.pos != bytes.len() {
        return Err(Error::InvalidArgument("trailing rule input bytes".into()));
    }
    nodes.validate_columns()?;
    spec.inputs(Some(&nodes), None)?;
    Ok(DecodedBuildKernelTileReq {
        anchor_start,
        anchor_count,
        nodes,
        spec,
    })
}

// ============================================================================
// 10B-EDGE SHUFFLE, FRONTIER NEIGHBORS & MULTILEVEL LEIDEN
// ============================================================================

fn write_weighted_triples(w: &mut WireWriter, edges: &[(u32, u32, f32)]) {
    w.write_usize(edges.len());
    for &(u, v, wt) in edges {
        w.write_u32(u);
        w.write_u32(v);
        w.write_f32(wt);
    }
}

fn read_weighted_triples(r: &mut WireReader<'_>) -> Result<Vec<(u32, u32, f32)>> {
    r.read_list(12, |r| Ok((r.read_u32()?, r.read_u32()?, r.read_f32()?)))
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
    r.read_list(24, |r| {
        Ok(ShardVertexNeighborhood {
            vid: r.read_u32()?,
            total_deg: r.read_u32()?,
            out_edges: r.read_list(8, |r| Ok((r.read_u32()?, r.read_f32()?)))?,
            in_edges: r.read_list(8, |r| Ok((r.read_u32()?, r.read_f32()?)))?,
        })
    })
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
    let mod_indptr = r.read_list(8, WireReader::read_usize)?;
    let mod_indices = r.read_u32_vec()?;
    let mod_weights = r.read_list(8, WireReader::read_f64)?;
    let mod_self_loops = r.read_list(8, WireReader::read_f64)?;
    let mod_node_strengths = r.read_list(8, WireReader::read_f64)?;
    let node_sizes = r.read_list(8, WireReader::read_f64)?;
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
    let comm_mass = r.read_list(8, WireReader::read_f64)?;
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
    let self_loops = r.read_list(8, WireReader::read_f64)?;
    let super_sizes = r.read_list(8, WireReader::read_f64)?;
    let super_edges = r.read_list(16, |r| Ok((r.read_u32()?, r.read_u32()?, r.read_f64()?)))?;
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
    let internal_w = r.read_list(8, WireReader::read_f64)?;
    let tot_strength = r.read_list(8, WireReader::read_f64)?;
    let tot_size = r.read_list(8, WireReader::read_f64)?;
    let local_total_2m = r.read_f64()?;
    Ok((internal_w, tot_strength, tot_size, local_total_2m))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_lists_check_received_bytes_before_decoding() {
        let max = u64::MAX.to_le_bytes();
        assert!(decode_shard_neighbors_resp(&max).is_err());
        let mut bytes = 1u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(&[0; 8]);
        bytes.extend_from_slice(&max);
        bytes.extend_from_slice(&[0; 8]);
        assert!(decode_shard_neighbors_resp(&bytes).is_err());
        bytes[16..24].fill(0);
        assert_eq!(
            decode_shard_neighbors_resp(&bytes)
                .map(|rows| rows.len())
                .ok(),
            Some(1)
        );
    }
}
