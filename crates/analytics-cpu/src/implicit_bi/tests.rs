use super::*;
use std::io::Write;
use tg_core::{
    BipartiteFeatureSet, CancellationToken, Error, FeatureFormat, FeatureLoadOpts, LoadMode,
    LoadedFeatures, Resource, ResourceBudget, Result, Workspace, read_features,
};

fn raw_limit_for_usable(usable_bytes: usize) -> usize {
    (usable_bytes * 5).div_ceil(4)
}

struct LocalTempDir(std::path::PathBuf);

impl LocalTempDir {
    fn new(tag: &str) -> Result<Self> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!("tg_{tag}_{}_{nanos}", std::process::id()));
        std::fs::create_dir_all(&path)?;
        Ok(Self(path))
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for LocalTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn synthetic_bipartite(
    num_nodes: usize,
    num_entities: usize,
    deg: usize,
) -> Result<BipartiteFeatureSet> {
    let mut indptr = Vec::with_capacity(num_nodes + 1);
    let mut indices = Vec::with_capacity(num_nodes * deg);
    indptr.push(0);
    for u in 0..num_nodes {
        if num_entities > 0 && deg > 0 && u % 7 != 0 {
            let mut row = Vec::with_capacity(deg);
            for j in 0..deg {
                let eid = ((u * 131 + j * 17) % num_entities) as u32;
                row.push(eid);
            }
            row.sort_unstable();
            row.dedup();
            indices.extend_from_slice(&row);
        }
        indptr.push(indices.len() as i64);
    }
    let idf: Vec<f32> = (0..num_entities)
        .map(|e| 1.0 + ((e % 19) as f32) * 0.125)
        .collect();
    BipartiteFeatureSet::new(num_nodes, num_entities, indptr, indices, idf, None, None)
}

#[test]
fn resident_n_gt_m_and_m_gt_n_bounds_growth_invariance_and_output_lifetime() -> Result<()> {
    // 1. N >> M (N = 256, M = 16): `M <= nnz` -> admits reusable `z_scaled` (`12N + 12M`),
    //    and under exact tight `12N + 8M` budget falls back to bit-identical fused gather.
    let n = 256usize;
    let m = 16usize;
    let bi = synthetic_bipartite(n, m, 6)?;
    let min_ws_bytes = (3 * n + 2 * m) * size_of::<f32>();
    let full_ws_bytes = (3 * n + 3 * m) * size_of::<f32>();
    let out_node_bytes = n * size_of::<f32>();
    let out_ent_bytes = m * size_of::<f32>();

    // One byte below `12N + 8M` must fail with `BudgetExceeded` and leave 0 B held.
    let too_small = ResourceBudget::new(
        "ippr-too-small",
        [(Resource::Host, raw_limit_for_usable(min_ws_bytes - 1))],
    );
    assert!(matches!(
        compute_implicit_ppr_with_stats(
            &bi,
            &Workspace::new(&too_small),
            &[0, 3, 19],
            0.85,
            20,
            0.0,
            None,
        ),
        Err(Error::BudgetExceeded {
            resource: Resource::Host,
            ..
        })
    ));
    assert_eq!(too_small.usage(Resource::Host)?.reserved_bytes, 0);

    // Exact `12N + 8M` budget succeeds via fused gather (`reused_z_scaled == false`).
    let tight_budget = ResourceBudget::new(
        "ippr-tight",
        [(Resource::Host, raw_limit_for_usable(min_ws_bytes))],
    );
    let (res_tight, stats_tight) = compute_implicit_ppr_with_stats(
        &bi,
        &Workspace::new(&tight_budget),
        &[0, 3, 19],
        0.85,
        25,
        0.0,
        None,
    )?;
    assert!(!stats_tight.reused_z_scaled);
    assert_eq!(stats_tight.steady_state_growths, 0);
    assert_eq!(tight_budget.usage(Resource::Host)?.peak_bytes, min_ws_bytes);
    assert_eq!(
        tight_budget.usage(Resource::Host)?.reserved_bytes,
        out_node_bytes + out_ent_bytes
    );

    // Ample budget admits `z_scaled` once (`reused_z_scaled == true`), with identical
    // `capacity_growths` between 1 round and 25 rounds and bit-identical IEEE-754 output!
    let ample_budget = ResourceBudget::new("ippr-ample", [(Resource::Host, 1 << 20)]);
    let (res_1, stats_1) = compute_implicit_ppr_with_stats(
        &bi,
        &Workspace::new(&ample_budget),
        &[0, 3, 19],
        0.85,
        1,
        0.0,
        None,
    )?;
    assert!(stats_1.reused_z_scaled);
    assert_eq!(stats_1.steady_state_growths, 0);
    drop(res_1);
    assert_eq!(ample_budget.usage(Resource::Host)?.reserved_bytes, 0);

    let (res_25, stats_25) = compute_implicit_ppr_with_stats(
        &bi,
        &Workspace::new(&ample_budget),
        &[0, 3, 19],
        0.85,
        25,
        0.0,
        None,
    )?;
    assert!(stats_25.reused_z_scaled);
    assert_eq!(stats_25.capacity_growths, stats_1.capacity_growths);
    assert_eq!(stats_25.steady_state_growths, 0);
    assert_eq!(
        ample_budget.usage(Resource::Host)?.peak_bytes,
        full_ws_bytes
    );
    assert_eq!(res_25.node_scores.as_ref(), res_tight.node_scores.as_ref());
    assert_eq!(
        res_25.entity_scores.as_ref(),
        res_tight.entity_scores.as_ref()
    );

    // Independent output ownership: drop `entity_scores` first on `res_tight`, `node_scores` first on `res_25`.
    let ImplicitPprResult {
        node_scores: tight_nodes,
        entity_scores: tight_ents,
        ..
    } = res_tight;
    drop(tight_ents);
    assert_eq!(
        tight_budget.usage(Resource::Host)?.reserved_bytes,
        out_node_bytes
    );
    drop(tight_nodes);
    assert_eq!(tight_budget.usage(Resource::Host)?.reserved_bytes, 0);

    let ImplicitPprResult {
        node_scores: ample_nodes,
        entity_scores: ample_ents,
        ..
    } = res_25;
    drop(ample_nodes);
    assert_eq!(
        ample_budget.usage(Resource::Host)?.reserved_bytes,
        out_ent_bytes
    );
    drop(ample_ents);
    assert_eq!(ample_budget.usage(Resource::Host)?.reserved_bytes, 0);

    // 2. M >> N (N = 32, M = 2048, nnz <= 128 < M): skips `z_scaled` even under ample budget!
    let bi_wide = synthetic_bipartite(32, 2048, 4)?;
    let wide_budget = ResourceBudget::new("ippr-wide", [(Resource::Host, 1 << 20)]);
    let (res_wide_1, stats_wide_1) = compute_implicit_ppr_with_stats(
        &bi_wide,
        &Workspace::new(&wide_budget),
        &[1, 5],
        0.85,
        1,
        0.0,
        None,
    )?;
    assert!(!stats_wide_1.reused_z_scaled);
    assert_eq!(stats_wide_1.steady_state_growths, 0);
    drop(res_wide_1);
    let (res_wide_20, stats_wide_20) = compute_implicit_ppr_with_stats(
        &bi_wide,
        &Workspace::new(&wide_budget),
        &[1, 5],
        0.85,
        20,
        0.0,
        None,
    )?;
    assert!(!stats_wide_20.reused_z_scaled);
    assert_eq!(
        stats_wide_20.capacity_growths,
        stats_wide_1.capacity_growths
    );
    assert_eq!(stats_wide_20.steady_state_growths, 0);
    assert_eq!(
        wide_budget.usage(Resource::Host)?.peak_bytes,
        (3 * 32 + 2 * 2048) * size_of::<f32>()
    );
    assert!((res_wide_20.node_scores.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    drop(res_wide_20);
    assert_eq!(wide_budget.usage(Resource::Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn isolated_seeds_early_convergence_hook_order_and_failure_cleanup_across_resident_and_disk()
-> Result<()> {
    // 1. All-isolated feature table (`num_nodes = 6, num_entities = 0`) converges in 1 step.
    let empty_feats = BipartiteFeatureSet::new(6, 0, vec![0; 7], vec![], vec![], None, None)?;
    let budget = ResourceBudget::new("ippr-edge", [(Resource::Host, 1 << 20)]);
    let (iso_res, _) = compute_implicit_ppr_with_stats(
        &empty_feats,
        &Workspace::new(&budget),
        &[1, 4, 4],
        0.85,
        50,
        1e-6,
        None,
    )?;
    assert_eq!(iso_res.iterations, 1);
    assert_eq!(iso_res.residual_l1, 0.0);
    assert_eq!(iso_res.entity_scores.len(), 0);
    assert!((iso_res.node_scores[1] - 1.0 / 3.0).abs() < 1e-6);
    assert!((iso_res.node_scores[4] - 2.0 / 3.0).abs() < 1e-6);
    drop(iso_res);
    assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, 0);

    // Out-of-bounds seed is rejected before allocating workspace buffers.
    let oob_budget = ResourceBudget::new("ippr-oob", [(Resource::Host, 1 << 20)]);
    assert!(matches!(
        compute_implicit_ppr(
            &empty_feats,
            &Workspace::new(&oob_budget),
            &[6],
            0.85,
            10,
            1e-6,
            None
        ),
        Err(Error::InvalidArgument(_))
    ));
    assert_eq!(oob_budget.usage(Resource::Host)?.peak_bytes, 0);

    // 2. Resident vs DiskSharded equivalence, hook ordering, hook failure cleanup,
    //    tight sequential shard window fallback, tiny budget rejection, and cancellation.
    let dir = LocalTempDir::new("ippr_unit")?;
    let csv_path = dir.path().join("feats.csv");
    let cache_dir = dir.path().join("cache");
    {
        let mut f = std::fs::File::create(&csv_path)?;
        writeln!(f, "node,features")?;
        for u in 0..48u32 {
            if u % 6 == 0 {
                writeln!(f, "n{u},")?;
            } else {
                writeln!(
                    f,
                    "n{u},f{}|f{}|f{}",
                    u % 9,
                    (u * 3 + 1) % 11,
                    (u * 5 + 2) % 13
                )?;
            }
        }
    }
    let opts = FeatureLoadOpts::new()
        .with_tile_nodes(10)
        .with_cache_dir(&cache_dir);
    let LoadedFeatures::Full(mem_bi) = read_features(
        &csv_path,
        FeatureFormat::Csv,
        &opts.clone().with_mode(LoadMode::Full),
        &budget,
    )?
    else {
        panic!("expected Full features");
    };
    let disk_budget = ResourceBudget::new(
        "ippr-disk",
        [(Resource::Host, 1 << 22), (Resource::Scratch(0), 64 << 20)],
    );
    let LoadedFeatures::Lazy(disk_cat) = read_features(
        &csv_path,
        FeatureFormat::Csv,
        &opts.with_mode(LoadMode::Lazy),
        &disk_budget,
    )?
    else {
        panic!("expected Lazy catalog");
    };
    let base_disk_reserved = disk_budget.usage(Resource::Host)?.reserved_bytes;

    // Early convergence equivalence (`max_iters = 100, tol_l1 = 1e-6` stops well before 100).
    let (mem_conv, _) = compute_implicit_ppr_with_stats(
        &mem_bi,
        &Workspace::new(&budget),
        &[0, 1, 13],
        0.80,
        100,
        1e-6,
        None,
    )?;
    let (disk_conv, disk_stats) = compute_implicit_ppr_disk_sharded_with_stats(
        &disk_cat,
        &Workspace::new(&disk_budget),
        &[0, 1, 13],
        0.80,
        100,
        1e-6,
        None,
    )?;
    assert!(mem_conv.iterations < 100);
    assert_eq!(mem_conv.iterations, disk_conv.iterations);
    assert!(disk_stats.double_buffered_shards);
    assert_eq!(disk_stats.steady_state_growths, 0);
    for (&a, &b) in mem_conv
        .node_scores
        .iter()
        .zip(disk_conv.node_scores.iter())
    {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }
    for (&a, &b) in mem_conv
        .entity_scores
        .iter()
        .zip(disk_conv.entity_scores.iter())
    {
        assert!((a - b).abs() < 1e-6, "{a} != {b}");
    }
    drop((mem_conv, disk_conv));
    assert_eq!(
        disk_budget.usage(Resource::Host)?.reserved_bytes,
        base_disk_reserved
    );

    // `all_reduce_hook` transforms `entity_z` BEFORE gather AND delivers the reduced `entity_z`;
    // mid-iteration failure releases 100% of temporary workspace & shard leases.
    let mut mem_hook_rounds = 0u32;
    let mut mem_hook = |z: &mut [f32]| -> Result<()> {
        mem_hook_rounds += 1;
        for v in z.iter_mut() {
            *v *= 0.5;
        }
        z[0] += 0.125;
        Ok(())
    };
    let (mem_reduced, _) = compute_implicit_ppr_with_stats(
        &mem_bi,
        &Workspace::new(&budget),
        &[1, 7],
        0.75,
        4,
        0.0,
        Some(&mut mem_hook),
    )?;
    let mut disk_hook_rounds = 0u32;
    let mut disk_hook = |z: &mut [f32]| -> Result<()> {
        disk_hook_rounds += 1;
        for v in z.iter_mut() {
            *v *= 0.5;
        }
        z[0] += 0.125;
        Ok(())
    };
    let (disk_reduced, _) = compute_implicit_ppr_disk_sharded_with_stats(
        &disk_cat,
        &Workspace::new(&disk_budget),
        &[1, 7],
        0.75,
        4,
        0.0,
        Some(&mut disk_hook),
    )?;
    assert_eq!(mem_hook_rounds, 4);
    assert_eq!(disk_hook_rounds, 4);
    assert!(mem_reduced.entity_scores[0] >= 0.125);
    for (&a, &b) in mem_reduced
        .node_scores
        .iter()
        .zip(disk_reduced.node_scores.iter())
    {
        assert!((a - b).abs() < 1e-6);
    }
    for (&a, &b) in mem_reduced
        .entity_scores
        .iter()
        .zip(disk_reduced.entity_scores.iter())
    {
        assert!((a - b).abs() < 1e-6);
    }
    drop((mem_reduced, disk_reduced));

    let mut fail_step = 0u32;
    let mut failing_hook = |_z: &mut [f32]| -> Result<()> {
        fail_step += 1;
        if fail_step == 2 {
            return Err(Error::Runtime(
                "simulated all_reduce transport error".into(),
            ));
        }
        Ok(())
    };
    assert!(matches!(
        compute_implicit_ppr_disk_sharded(
            &disk_cat,
            &Workspace::new(&disk_budget),
            &[1, 7],
            0.75,
            5,
            0.0,
            Some(&mut failing_hook),
        ),
        Err(Error::Runtime(_))
    ));
    assert_eq!(
        disk_budget.usage(Resource::Host)?.reserved_bytes,
        base_disk_reserved
    );

    // Tight budget admitting 1-shard sequential window (`2 * tile_ipc`) but not 2-shard ping-pong (`3 * tile_ipc`)
    // automatically degrades to sequential streaming with identical output, while tiny budget rejects cleanly.
    let tile_ipc = disk_cat.tile_read_bound(disk_cat.tile_nodes)?;
    let seq_total = base_disk_reserved
        + (3 * disk_cat.num_nodes + 2 * disk_cat.num_entities) * size_of::<f32>()
        + 2 * tile_ipc;
    disk_budget.set_limit(Resource::Host, Some(raw_limit_for_usable(seq_total)))?;
    let (seq_res, seq_stats) = compute_implicit_ppr_disk_sharded_with_stats(
        &disk_cat,
        &Workspace::new(&disk_budget),
        &[0, 1, 13],
        0.80,
        6,
        0.0,
        None,
    )?;
    assert!(!seq_stats.double_buffered_shards);
    assert!(!seq_stats.reused_z_scaled);
    assert_eq!(seq_stats.shard_window_bytes, 2 * tile_ipc);
    drop(seq_res);
    assert_eq!(
        disk_budget.usage(Resource::Host)?.reserved_bytes,
        base_disk_reserved
    );

    // Tiny budget rejects without implicit full materialization.
    disk_budget.set_limit(
        Resource::Host,
        Some(raw_limit_for_usable(seq_total.saturating_sub(1))),
    )?;
    assert!(matches!(
        compute_implicit_ppr_disk_sharded(
            &disk_cat,
            &Workspace::new(&disk_budget),
            &[0, 1, 13],
            0.80,
            6,
            0.0,
            None,
        ),
        Err(Error::BudgetExceeded {
            resource: Resource::Host,
            ..
        })
    ));
    assert_eq!(
        disk_budget.usage(Resource::Host)?.reserved_bytes,
        base_disk_reserved
    );

    // Cancellation during multi-iteration disk streaming releases all leases cleanly.
    disk_budget.set_limit(Resource::Host, Some(1 << 22))?;
    let cancel = CancellationToken::default();
    let cancel_in_hook = cancel.clone();
    let mut cancel_hook = |_z: &mut [f32]| -> Result<()> {
        cancel_in_hook.cancel();
        Ok(())
    };
    assert!(matches!(
        compute_implicit_ppr_disk_sharded(
            &disk_cat,
            &Workspace::with_cancellation(&disk_budget, cancel),
            &[1, 7],
            0.85,
            10,
            0.0,
            Some(&mut cancel_hook),
        ),
        Err(Error::Cancelled)
    ));
    assert_eq!(
        disk_budget.usage(Resource::Host)?.reserved_bytes,
        base_disk_reserved
    );
    Ok(())
}

#[test]
fn plain_and_observed_calls_share_the_math_but_not_the_counter() -> Result<()> {
    let bi = synthetic_bipartite(64, 8, 3)?;
    let ws = Workspace::local().observed();
    let plain = compute_implicit_ppr(&bi, &ws, &[1], 0.85, 5, 0., None)?;
    let count = ws.capacity_growths();
    assert!(count > 0);
    let (measured, stats) = compute_implicit_ppr_with_stats(&bi, &ws, &[1], 0.85, 5, 0., None)?;
    assert_eq!(stats.capacity_growths, count);
    assert_eq!(ws.capacity_growths(), count);
    assert_eq!(plain.node_scores, measured.node_scores);
    assert_eq!(plain.entity_scores, measured.entity_scores);
    Ok(())
}
