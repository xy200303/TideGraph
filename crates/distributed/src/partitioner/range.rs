//! Build incoming columns in two source-ordered passes. Each destination
//! sees equal source IDs consecutively, so the last ID suffices to allocate
//! a mirror slot. No temporary edge buckets or per-vertex hash tables.
use super::{CsrGraph, Error, GraphPartitionShard, Result};
use std::sync::Arc;
use tg_core::Headroom;
use tg_core::{Resource, ResourceBudget};

pub(super) fn build(
    graph: &CsrGraph,
    world: usize,
    budget: &Arc<ResourceBudget>,
) -> Result<Vec<GraphPartitionShard>> {
    let n = graph.num_nodes;
    if world == 0 || n > u32::MAX as usize {
        return Err(Error::InvalidArgument(
            "invalid range partition domain".into(),
        ));
    }
    let width = n.div_ceil(world).max(1);
    with_owners(
        graph,
        world,
        budget,
        |rank| rank.saturating_mul(width).min(n),
        |id| id / width,
    )
}

// Both partition policies use identical two-pass construction. Keep the
// division-only mapping monomorphized for the regular range path.
fn with_owners(
    graph: &CsrGraph,
    world: usize,
    budget: &Arc<ResourceBudget>,
    boundary: impl Fn(usize) -> usize,
    owner_of: impl Fn(usize) -> usize,
) -> Result<Vec<GraphPartitionShard>> {
    let n = graph.num_nodes;
    let edges = graph.indices.len();
    // CSR, outgoing sums and incoming indptr. Per-rank counters are
    // temporary. The exact mirror count is only known after the first scan.
    let fixed =
        n.saturating_mul(20)
            .saturating_add(edges.saturating_mul(8))
            .saturating_add(world.saturating_mul(
                16 + size_of::<(usize, usize)>() + size_of::<GraphPartitionShard>(),
            ));
    let mut quota = budget.reserve_measured(&[(Resource::Host, fixed)], Headroom::measure_host)?;
    let mut shards = Vec::with_capacity(world);
    for rank in 0..world {
        let start_node = boundary(rank);
        let end = boundary(rank + 1);
        let rows = end - start_node;
        let base = graph.indptr[start_node];
        let range = base as usize..graph.indptr[end] as usize;
        shards.push(GraphPartitionShard {
            rank,
            world_size: world,
            global_num_nodes: n,
            start_node,
            num_local_nodes: rows,
            out_indptr: graph.indptr[start_node..=end]
                .iter()
                .map(|x| x - base)
                .collect(),
            out_indices: graph.indices[range.clone()].to_vec(),
            out_weights: graph.weights[range].to_vec(),
            local_out_weight_sums: vec![0.; rows],
            in_indptr: vec![0; rows + 1],
            in_local_or_mirror_srcs: Vec::new(),
            in_raw_weights: Vec::new(),
            in_norm_weights: Vec::new(),
            mirror_gids: Vec::new(),
            snapshot: None,
            _resident: None,
            #[cfg(feature = "flight")]
            installation: None,
            device_cache: Default::default(),
        });
    }
    let mut mirrors = vec![(usize::MAX, 0usize); world];
    let mut total = 0usize;
    for (source, row) in graph.indptr.windows(2).enumerate() {
        let owner = owner_of(source);
        let local = source - shards[owner].start_node;
        let mut sum = 0.;
        for pos in row[0] as usize..row[1] as usize {
            let dst = graph.indices[pos] as usize;
            if dst >= n {
                return Err(Error::InvalidArgument(
                    "range destination outside graph".into(),
                ));
            }
            sum += graph.weights[pos];
            let rank = owner_of(dst);
            let s = &mut shards[rank];
            s.in_indptr[dst - s.start_node + 1] += 1;
            let (last, count) = &mut mirrors[rank];
            if rank != owner && *last != source {
                *last = source;
                *count += 1;
                total += 1;
            }
        }
        shards[owner].local_out_weight_sums[local] = sum;
    }
    let incoming = edges
        .saturating_mul(12)
        .saturating_add(total.saturating_mul(4));
    quota.grow_measured(&[(Resource::Host, incoming)], Headroom::measure_host)?;
    for (s, (_, count)) in shards.iter_mut().zip(mirrors) {
        for i in 0..s.num_local_nodes {
            s.in_indptr[i + 1] += s.in_indptr[i];
        }
        let entries = s.in_indptr[s.num_local_nodes] as usize;
        s.in_local_or_mirror_srcs = vec![0; entries];
        s.in_raw_weights = vec![0.; entries];
        s.in_norm_weights = vec![0.; entries];
        s.mirror_gids = Vec::with_capacity(count);
    }
    for (source, row) in graph.indptr.windows(2).enumerate() {
        let owner = owner_of(source);
        let local = source - shards[owner].start_node;
        let sum = shards[owner].local_out_weight_sums[local];
        let inverse = if sum > 0. { 1. / sum } else { 0. };
        for pos in row[0] as usize..row[1] as usize {
            let dst = graph.indices[pos] as usize;
            let s = &mut shards[owner_of(dst)];
            let cursor = &mut s.in_indptr[dst - s.start_node];
            let index = *cursor as usize;
            *cursor += 1;
            s.in_local_or_mirror_srcs[index] = if s.rank == owner {
                (local) as u32
            } else {
                if s.mirror_gids.last() != Some(&(source as u32)) {
                    s.mirror_gids.push(source as u32);
                }
                (s.num_local_nodes + s.mirror_gids.len() - 1) as u32
            };
            s.in_raw_weights[index] = graph.weights[pos];
            s.in_norm_weights[index] = graph.weights[pos] * inverse;
        }
    }
    for s in &mut shards {
        // Cursors now point to row ends. Restore the leading zero in place.
        s.in_indptr.rotate_right(1);
        s.in_indptr[0] = 0;
        let bytes = s.data_bytes();
        s._resident = Some(quota.split(Resource::Host, bytes)?.into_resident(bytes)?);
    }
    Ok(shards)
}

/// Private to the in-process pull path. Remote messages and shared mounts
/// carry uniform ownership and must never receive these shards. Each bin
/// costs one unit per incoming edge and one per output row. Cap the table
/// at 256 bins per worker; a single row is never split across owners.
pub(crate) fn pull_shards(graph: &CsrGraph, world: usize) -> Result<Vec<GraphPartitionShard>> {
    let budget = tg_core::process_budget();
    let n = graph.num_nodes;
    if world <= 1 || world >= n || n > u32::MAX as usize || graph.indices.is_empty() {
        return build(graph, world, budget);
    }
    let width = n.div_ceil(world.saturating_mul(256));
    let bins = n.div_ceil(width);
    let _quota = crate::memory::reserve((bins + world + 2).saturating_mul(size_of::<usize>()))?;
    let mut counts = vec![0usize; bins];
    for &id in graph.indices.iter() {
        let bin = counts
            .get_mut(id as usize / width)
            .filter(|_| (id as usize) < n)
            .ok_or_else(|| Error::InvalidArgument("pull destination outside graph".into()))?;
        *bin += 1;
    }
    let mut cuts = Vec::with_capacity(world + 1);
    cuts.push(0);
    let mut cost = 0usize;
    let mut at = 0;
    for rank in 1..world {
        let target = ((graph.indices.len() as u128 + n as u128) * rank as u128)
            .div_ceil(world as u128) as usize;
        let limit = bins - (world - rank);
        // Keep at least one nonempty row interval per owner.
        while at < limit && (cost < target || cuts[rank - 1] == at * width) {
            cost += counts[at] + width;
            counts[at] = rank - 1;
            at += 1;
        }
        cuts.push(at * width);
    }
    counts[at..].fill(world - 1);
    cuts.push(n);
    with_owners(
        graph,
        world,
        budget,
        |rank| cuts[rank],
        |id| counts[id / width],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incoming_counts_deduplicate_per_owner_and_release_per_shard() -> Result<()> {
        let graph = CsrGraph::new(
            6,
            vec![0, 4, 4, 5, 6, 8, 8],
            vec![2, 2, 3, 4, 0, 3, 0, 2],
            vec![1., 2., 1., 4., 0., 2., 3., 1.],
        )?;
        let budget = ResourceBudget::new("range", [(Resource::Host, 1 << 20)]);
        let mut all = build(&graph, 3, &budget)?;
        assert_eq!(all[1].mirror_gids, [0, 4]);
        assert_eq!(all[1].in_indptr, [0, 3, 5]);
        assert_eq!(all[1].in_local_or_mirror_srcs, [2, 2, 3, 2, 1]);
        assert_eq!(all[1].in_raw_weights, [1., 2., 1., 1., 2.]);
        assert_eq!(all[1].in_norm_weights, [0.125, 0.25, 0.25, 0.125, 1.]);
        assert_eq!(all[0].in_norm_weights, [0., 0.75]);
        let bytes = 20 * 6 + 16 * 3 + 20 * 8 + 4 * 5;
        let used = || budget.usage(Resource::Host).map(|u| u.resident_bytes);
        assert_eq!(used()?, bytes);
        let second = all.remove(1);
        drop(all);
        assert_eq!(used()?, second.data_bytes());
        drop(second);
        assert_eq!(used()?, 0);
        let peak = budget.usage(Resource::Host)?.peak_bytes;
        let small = ResourceBudget::new("range", [(Resource::Host, (peak * 5).div_ceil(4) - 1)]);
        assert!(matches!(
            build(&graph, 3, &small),
            Err(Error::BudgetExceeded { .. })
        ));
        assert_eq!(small.usage(Resource::Host)?.reserved_bytes, 0);
        assert_eq!(small.usage(Resource::Host)?.resident_bytes, 0);
        Ok(())
    }

    #[test]
    fn zero_rows_and_empty_owners_have_one_indptr() -> Result<()> {
        let budget = ResourceBudget::new("range", [(Resource::Host, 1 << 20)]);
        for n in 0..=2 {
            let graph = CsrGraph::new(n, vec![0; n + 1], vec![], vec![])?;
            let parts = build(&graph, 4, &budget)?;
            for s in &parts {
                s.validate_shape()?;
                assert_eq!(s.in_indptr, vec![0; s.num_local_nodes + 1]);
                assert_eq!(s.out_indptr, s.in_indptr);
            }
        }
        assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);
        Ok(())
    }
}
