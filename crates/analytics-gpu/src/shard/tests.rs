use super::WgpuShardComputePlugin;
use super::upload::MATRIX_UPLOADS;
use tg_backend::{PartitionShardView, ShardComputePlugin, ShardPullMode};
use tg_core::{Error, Result};

fn shard() -> PartitionShardView<'static> {
    // Owner 1 has both local and remote targets. Incoming and outgoing
    // boundary sets differ, even though they use the same device handle.
    PartitionShardView {
        global_num_nodes: 3,
        start_node: 1,
        num_local_nodes: 1,
        out_indptr: &[0, 3],
        out_indices: &[0, 1, 2],
        out_weights: &[1., 2., 3.],
        local_out_weight_sums: &[6.],
        in_indptr: &[0, 2],
        in_local_or_mirror_srcs: &[1, 0],
        in_raw_weights: &[1., 2.],
        in_norm_weights: &[1., 2. / 6.],
        mirror_gids: &[0],
    }
}

#[test]
fn malformed_slots_and_domains_fail_before_upload() {
    let plugin = WgpuShardComputePlugin;
    let invalid = |view: &PartitionShardView<'_>, slots: &[u32], ids: &[u32]| {
        assert!(matches!(
            plugin.upload_compact_shard(view, slots, ids),
            Err(Error::InvalidArgument(_))
        ));
    };
    let good = shard();
    let slots = &[1, 0, 2];
    let ids = &[0, 2];
    invalid(&good, &[2, 0, 1], ids);
    invalid(&good, &[0, 1, 2], ids);
    invalid(&good, &[1, 0], ids);
    invalid(&good, slots, &[0]);
    invalid(&good, &[2, 0, 1], &[2, 0]);
    invalid(&good, &[1, 0, 3], &[0, 0, 2]);
    invalid(&good, &[1, 0, 3], &[0, 1, 2]);
    invalid(&good, slots, &[0, 2, 3]);
    invalid(
        &PartitionShardView {
            mirror_gids: &[1],
            ..shard()
        },
        slots,
        ids,
    );
    invalid(
        &PartitionShardView {
            mirror_gids: &[3],
            ..shard()
        },
        slots,
        ids,
    );
    invalid(
        &PartitionShardView {
            in_indptr: &[1, 2],
            ..shard()
        },
        slots,
        ids,
    );
    invalid(
        &PartitionShardView {
            in_local_or_mirror_srcs: &[2, 0],
            ..shard()
        },
        slots,
        ids,
    );
    for view in [
        PartitionShardView {
            start_node: usize::MAX,
            ..shard()
        },
        PartitionShardView {
            start_node: 3,
            ..shard()
        },
        PartitionShardView {
            out_indices: &[3, 1, 2],
            ..shard()
        },
    ] {
        assert!(matches!(
            plugin.upload_partition_shard(&view),
            Err(Error::InvalidArgument(_))
        ));
    }
}

#[test]
fn traversal_buffers_follow_destination_slots_even_on_a_huge_domain() -> Result<()> {
    let plugin = WgpuShardComputePlugin;
    if let Err(reason) = plugin.check_available() {
        eprintln!("physical wgpu path slots unmeasured: {reason}");
        return Ok(());
    }
    let view = PartitionShardView {
        global_num_nodes: u32::MAX as usize,
        out_indices: &[0, 1, u32::MAX - 1],
        ..shard()
    };
    let handle = plugin.upload_compact_shard(&view, &[1, 0, 2], &[0, u32::MAX - 1])?;
    assert_eq!(plugin.bfs_expand(&handle, &[0])?, [0b111]);
    assert_eq!(plugin.sssp_relax(&handle, &[0], &[0.5])?, [2.5, 1.5, 3.5]);
    assert_eq!(plugin.bfs_expand(&handle, &[])?, [0]);
    assert_eq!(plugin.sssp_relax(&handle, &[], &[])?, [f32::INFINITY; 3]);
    assert!(plugin.bfs_expand(&handle, &[1]).is_err());
    assert!(plugin.sssp_relax(&handle, &[0], &[]).is_err());
    assert!(plugin.sssp_relax(&handle, &[0], &[f32::NAN]).is_err());
    let global = plugin.upload_partition_shard(&view)?;
    assert!(plugin.bfs_expand(&global, &[0]).is_err());
    assert!(plugin.sssp_relax(&global, &[0], &[1.]).is_err());
    Ok(())
}

#[test]
fn physical_hits_reuses_one_matrix_across_both_directions() -> Result<()> {
    let plugin = WgpuShardComputePlugin;
    if let Err(reason) = plugin.check_available() {
        eprintln!("physical wgpu HITS reuse unmeasured: {reason}");
        return Ok(());
    }
    let before = MATRIX_UPLOADS.with(|n| n.get());
    let handle = plugin.upload_compact_shard(&shard(), &[1, 0, 2], &[0, 2])?;
    let pull = |remote: &[f32]| {
        plugin.pull_step(
            &handle,
            ShardPullMode::Eigenvector,
            1.,
            0.,
            &[1.],
            remote,
            None,
        )
    };
    assert!(matches!(pull(&[]), Err(Error::InvalidArgument(_))));
    assert!(matches!(pull(&[1., 2.]), Err(Error::InvalidArgument(_))));
    assert!(matches!(
        plugin.forward_spmv_step(&handle, &[1.], &[1.]),
        Err(Error::InvalidArgument(_))
    ));
    assert!(plugin.degree_shard(&handle, false, 3).is_err());
    for iteration in 1..=100 {
        let i = iteration as f32;
        let auth = pull(&[i])?;
        assert_eq!(auth.next_owned, [i + 2.]);
        assert_eq!(auth.local_l2_sq, f64::from(i + 2.).powi(2));
        let (hub, norm) = plugin.forward_spmv_step(&handle, &[1.], &[i, 2. * i])?;
        assert_eq!(hub, [7. * i + 2.]);
        assert_eq!(norm, f64::from(7. * i + 2.).powi(2));
    }
    assert_eq!(MATRIX_UPLOADS.with(|n| n.get()) - before, 1);
    eprintln!("physical wgpu HITS: 100 pull + 100 forward steps, 1 matrix upload");
    Ok(())
}
