//! Source-ordered disk partitioning. The first scan counts exact column
//! sizes. The second scan computes the source sum on its current row and
//! writes only the local CSR, local CSC and one ID per remote source.
use super::*;
use std::sync::Arc;
use tg_core::Headroom;
use tg_core::{
    CsrChunk, Resource, ResourceBudget, artifact::Fingerprint, catalog::CatalogMeta,
    object_store_io::RemoteGraphAr, process_budget,
};

pub(crate) enum Input<'a> {
    Disk(&'a DiskGraphCatalog),
    Object(&'a RemoteGraphAr),
}

fn changed() -> Error {
    Error::InvalidArgument("partition source changed or differs from the requested snapshot".into())
}

impl Input<'_> {
    fn meta(&self) -> &CatalogMeta {
        match self {
            Self::Disk(cat) => cat,
            Self::Object(obj) => obj.meta(),
        }
    }

    fn budget(&self) -> &Arc<ResourceBudget> {
        match self {
            Self::Disk(cat) => cat.resource_budget(),
            Self::Object(_) => process_budget(),
        }
    }

    fn window_bytes(&self) -> Result<usize> {
        match self {
            Self::Disk(cat) => cat.single_window_bytes(),
            Self::Object(obj) => obj.meta().graphar_window_bytes(),
        }
    }

    /// The caller holds one required read window. Prefetch is optional,
    /// and must never displace another task's active state.
    fn scan(
        &self,
        window_bytes: usize,
        mut visit: impl FnMut(&CsrChunk) -> Result<()>,
    ) -> Result<String> {
        let meta = self.meta();
        let mut hash = Fingerprint::new("tg/partition-source/v1");
        match self {
            Self::Disk(cat) => cat.snapshot_header(&mut hash)?,
            Self::Object(obj) => obj.snapshot_header(&mut hash)?,
        }
        hash.number(u64::from(cfg!(target_endian = "little")));
        let mut rows = 0;
        let mut edges = 0usize;
        let mut blocks = 0;
        let mut consume = |c: CsrChunk| -> Result<()> {
            if c.chunk_idx != blocks
                || c.start_node != rows
                || c.num_nodes != meta.chunk_nodes.min(meta.num_nodes - rows)
            {
                return Err(changed());
            }
            blocks += 1;
            rows += c.num_nodes;
            edges = edges
                .checked_add(c.indices.len())
                .filter(|n| *n <= meta.num_edges)
                .ok_or_else(changed)?;
            hash.number(c.chunk_idx as u64);
            hash.bytes(bytemuck::cast_slice(&c.indptr));
            hash.bytes(bytemuck::cast_slice(&c.indices));
            hash.bytes(bytemuck::cast_slice(&c.weights));
            if let Some(values) = &c.edge_types {
                hash.bytes(bytemuck::cast_slice(values));
            }
            if let Some(values) = &c.edge_seq_ids {
                hash.bytes(bytemuck::cast_slice(values));
            }
            if let Some(values) = &c.timestamps_ms {
                hash.bytes(bytemuck::cast_slice(values));
            }
            visit(&c)
        };
        match self {
            Self::Disk(cat) => {
                let extra = if meta.num_chunks > 1 {
                    match self
                        .budget()
                        .reserve_spare(&[(Resource::Host, window_bytes)], Headroom::measure_host)
                    {
                        Ok(permit) => Some(permit),
                        Err(Error::BudgetExceeded { .. }) => None,
                        Err(e) => return Err(e),
                    }
                } else {
                    None
                };
                if extra.is_some() {
                    cat.stream_chunks_ping_pong(consume)?;
                } else {
                    for index in 0..meta.num_chunks {
                        consume(cat.read_chunk(index)?)?;
                    }
                }
            }
            Self::Object(obj) => {
                for index in 0..meta.num_chunks {
                    consume(obj.read_chunk(index)?)?;
                }
            }
        }
        if rows != meta.num_nodes || edges != meta.num_edges || blocks != meta.num_chunks {
            return Err(changed());
        }
        Ok(hash.finish())
    }

    pub(crate) fn fingerprint(&self) -> Result<String> {
        let window = self.window_bytes()?;
        let _quota = self
            .budget()
            .reserve_measured(&[(Resource::Host, window)], Headroom::measure_host)?;
        self.scan(window, |_| Ok(()))
    }

    pub(crate) fn build(
        &self,
        rank: usize,
        world_size: usize,
        expected: Option<&str>,
    ) -> Result<GraphPartitionShard> {
        self.build_observed(rank, world_size, expected, |_| {})
    }

    pub(crate) fn build_observed(
        &self,
        rank: usize,
        world_size: usize,
        expected: Option<&str>,
        observe: impl Fn(&CsrChunk),
    ) -> Result<GraphPartitionShard> {
        let n = self.meta().num_nodes;
        if rank >= world_size || n > u32::MAX as usize {
            return Err(Error::InvalidArgument(
                "invalid disk partition domain".into(),
            ));
        }
        let width = n.div_ceil(world_size).max(1);
        let start = rank.saturating_mul(width).min(n);
        let end = start.saturating_add(width).min(n);
        let local = end - start;
        let owned = start..end;
        let window = self.window_bytes()?;
        let base = local.saturating_mul(20).saturating_add(16);
        let mut quota = self.budget().reserve_measured(
            &[(Resource::Host, window), (Resource::Host, base)],
            Headroom::measure_host,
        )?;
        let mut out_indptr = vec![0i64; local + 1];
        let mut in_indptr = vec![0i64; local + 1];
        let mut mirrors = 0usize;
        let digest = self.scan(window, |c| {
            observe(c);
            for (u, row) in c.indptr.windows(2).enumerate() {
                let src = c.start_node + u;
                let own = owned.contains(&src);
                if own {
                    out_indptr[src - start + 1] = row[1] - row[0];
                }
                let mut incoming = false;
                for &dst in &c.indices[row[0] as usize..row[1] as usize] {
                    if owned.contains(&(dst as usize)) {
                        in_indptr[dst as usize - start + 1] += 1;
                        incoming = true;
                    }
                }
                mirrors += usize::from(!own && incoming);
            }
            Ok(())
        })?;
        if expected.is_some_and(|key| key != digest) {
            return Err(changed());
        }
        for i in 0..local {
            out_indptr[i + 1] += out_indptr[i];
            in_indptr[i + 1] += in_indptr[i];
        }
        let incoming = in_indptr[local] as usize;
        let outgoing = out_indptr[local] as usize;
        let arrays = incoming
            .saturating_mul(12)
            .saturating_add(outgoing.saturating_mul(8))
            .saturating_add(mirrors.saturating_mul(4));
        quota.grow_measured(&[(Resource::Host, arrays)], Headroom::measure_host)?;
        let mut out_indices = Vec::with_capacity(outgoing);
        let mut out_weights = Vec::with_capacity(outgoing);
        let mut local_out_weight_sums = vec![0.; local];
        let mut in_local_or_mirror_srcs = vec![0; incoming];
        let mut in_raw_weights = vec![0.; incoming];
        let mut in_norm_weights = vec![0.; incoming];
        let mut mirror_gids = Vec::with_capacity(mirrors);
        let second = self.scan(window, |c| {
            observe(c);
            for (u, row) in c.indptr.windows(2).enumerate() {
                let src = c.start_node + u;
                let own = owned.contains(&src);
                let span = row[0] as usize..row[1] as usize;
                let sum = c.weights[span.clone()].iter().fold(0f32, |s, w| s + w);
                if own {
                    if out_indices.len().checked_add(span.len())
                        != Some(out_indptr[src - start + 1] as usize)
                    {
                        return Err(changed());
                    }
                    local_out_weight_sums[src - start] = sum;
                    out_indices.extend_from_slice(&c.indices[span.clone()]);
                    out_weights.extend_from_slice(&c.weights[span.clone()]);
                }
                let inverse = if sum > 0. { 1. / sum } else { 0. };
                for pos in span {
                    let dst = c.indices[pos] as usize;
                    if !owned.contains(&dst) {
                        continue;
                    }
                    let cursor = &mut in_indptr[dst - start];
                    let index = *cursor as usize;
                    if index >= incoming {
                        return Err(changed());
                    }
                    *cursor += 1;
                    let slot = if own {
                        src - start
                    } else {
                        if mirror_gids.last() != Some(&(src as u32)) {
                            if mirror_gids.len() >= mirrors {
                                return Err(changed());
                            }
                            mirror_gids.push(src as u32);
                        }
                        local + mirror_gids.len() - 1
                    };
                    in_local_or_mirror_srcs[index] = slot as u32;
                    in_raw_weights[index] = c.weights[pos];
                    in_norm_weights[index] = c.weights[pos] * inverse;
                }
            }
            Ok(())
        })?;
        if second != digest || mirrors != mirror_gids.len() {
            return Err(changed());
        }
        in_indptr.rotate_right(1);
        in_indptr[0] = 0;
        let s = GraphPartitionShard {
            rank,
            world_size,
            global_num_nodes: n,
            start_node: start,
            num_local_nodes: local,
            out_indptr,
            out_indices,
            out_weights,
            local_out_weight_sums,
            in_indptr,
            in_local_or_mirror_srcs,
            in_raw_weights,
            in_norm_weights,
            mirror_gids,
            snapshot: Some(digest),
            _resident: Some(quota.into_resident(base.saturating_add(arrays))?),
            #[cfg(feature = "flight")]
            installation: None,
            device_cache: Default::default(),
        };
        s.validate_shape()?;
        Ok(s)
    }
}

pub(crate) fn consistent(shards: Vec<GraphPartitionShard>) -> Result<Vec<GraphPartitionShard>> {
    if shards.windows(2).any(|p| p[0].snapshot != p[1].snapshot) {
        return Err(changed());
    }
    Ok(shards)
}

#[cfg(test)]
mod tests;
