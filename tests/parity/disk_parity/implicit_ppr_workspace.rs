use std::io::Write;
use tidegraph::{
    self as tg, CancellationToken, Engine, Error, ExecutionPlanner, FeatureFormat, FeatureLoadOpts,
    LoadMode, Resource, ResourceBudget, Result,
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

#[test]
fn implicit_ppr_resident_disk_and_distributed_parity_with_workspace_bounds_and_output_lifetime()
-> Result<()> {
    let dir = LocalTempDir::new("ippr_parity")?;

    // 1. N >> M dataset (N = 144, M = 15, every 8th node isolated with empty feature list).
    let tall_csv = dir.path().join("tall_features.csv");
    let tall_cache = dir.path().join("tall_cache");
    {
        let mut f = std::fs::File::create(&tall_csv)?;
        writeln!(f, "node,features")?;
        for u in 0..144u32 {
            if u % 8 == 0 {
                writeln!(f, "u{u},")?;
            } else {
                writeln!(
                    f,
                    "u{u},t{}|t{}|t{}|t{}",
                    u % 5,
                    5 + (u * 3) % 5,
                    10 + (u * 7) % 5,
                    u % 15
                )?;
            }
        }
    }

    let mem_budget = ResourceBudget::new("ippr-parity-mem", [(Resource::Host, 16 << 20)]);
    let mem_planner = ExecutionPlanner::new(mem_budget.clone());
    let base_opts = FeatureLoadOpts::new()
        .with_tile_nodes(24)
        .with_cache_dir(&tall_cache);
    let fs_full = mem_planner.load_features(
        &tall_csv,
        FeatureFormat::Csv,
        &base_opts.clone().with_mode(LoadMode::Full),
    )?;
    assert!(!fs_full.is_disk_scanned());
    let mem_base = mem_budget.usage(Resource::Host)?.reserved_bytes;

    let disk_budget = ResourceBudget::new(
        "ippr-parity-disk",
        [(Resource::Host, 16 << 20), (Resource::Scratch(0), 64 << 20)],
    );
    let disk_planner = ExecutionPlanner::new(disk_budget.clone());
    let fs_lazy = disk_planner.load_features(
        &tall_csv,
        FeatureFormat::Csv,
        &base_opts.with_mode(LoadMode::Lazy),
    )?;
    assert!(fs_lazy.is_disk_scanned());
    let disk_base = disk_budget.usage(Resource::Host)?.reserved_bytes;

    let seeds = [0u32, 1, 9, 9, 33];
    // Cancellation in the reduction must win over the iteration limit and convergence.
    for (features, budget, base) in [
        (&fs_full, &mem_budget, mem_base),
        (&fs_lazy, &disk_budget, disk_base),
    ] {
        for (iterations, tolerance) in [(1, 0.0), (60, f32::MAX)] {
            let token = CancellationToken::default();
            let mut calls = 0;
            let mut hook = |_: &mut [f32]| -> Result<()> {
                calls += 1;
                token.cancel();
                Ok(())
            };
            let outcome = features.implicit_ppr_with_hook(
                &seeds,
                0.85,
                iterations,
                tolerance,
                Engine::Cpu,
                &token,
                Some(&mut hook),
            );
            assert!(matches!(outcome, Err(Error::Cancelled)));
            assert_eq!(calls, 1);
            assert_eq!(budget.usage(Resource::Host)?.reserved_bytes, base);
        }
    }
    let cancel = CancellationToken::default();
    let (res_full_1, stats_full_1) =
        fs_full.implicit_ppr_with_stats(&seeds, 0.85, 1, 0.0, Engine::Cpu, &cancel)?;
    drop(res_full_1);
    let (res_full, stats_full) =
        fs_full.implicit_ppr_with_stats(&seeds, 0.85, 60, 1e-6, Engine::Cpu, &cancel)?;
    assert!(stats_full.reused_z_scaled);
    assert_eq!(stats_full.capacity_growths, stats_full_1.capacity_growths);
    assert_eq!(stats_full.steady_state_growths, 0);
    assert!(res_full.iterations < 60, "expected early convergence");

    let (res_lazy, stats_lazy) =
        fs_lazy.implicit_ppr_with_stats(&seeds, 0.85, 60, 1e-6, Engine::Cpu, &cancel)?;
    assert!(stats_lazy.reused_z_scaled);
    assert!(stats_lazy.double_buffered_shards);
    assert_eq!(stats_lazy.steady_state_growths, 0);
    assert_eq!(res_full.iterations, res_lazy.iterations);

    let cluster =
        tg::register_inproc_cluster_with_engine(3, Some("ippr-parity-dist"), Engine::Cpu)?;
    let res_dist = fs_lazy.implicit_ppr_on(&seeds, 0.85, 60, 1e-6, cluster.engine())?;
    assert!(cluster.unregister());

    for (&a, &b) in res_full.node_scores.iter().zip(res_lazy.node_scores.iter()) {
        assert!((a - b).abs() < 1e-6, "full vs lazy node score {a} != {b}");
    }
    for (&a, &b) in res_full
        .entity_scores
        .iter()
        .zip(res_lazy.entity_scores.iter())
    {
        assert!((a - b).abs() < 1e-6, "full vs lazy entity score {a} != {b}");
    }
    for (&a, &b) in res_full.node_scores.iter().zip(res_dist.node_scores.iter()) {
        assert!((a - b).abs() < 2e-6, "full vs dist node score {a} != {b}");
    }
    for (&a, &b) in res_full
        .entity_scores
        .iter()
        .zip(res_dist.entity_scores.iter())
    {
        assert!((a - b).abs() < 2e-6, "full vs dist entity score {a} != {b}");
    }
    drop((res_lazy, res_dist));
    assert_eq!(disk_budget.usage(Resource::Host)?.reserved_bytes, disk_base);

    // Output quota retention: `res_full` keeps `4*N + 4*M` alive even after dropping `fs_full`.
    let n_bytes = fs_full.num_nodes() * size_of::<f32>();
    let m_bytes = fs_full.num_features() * size_of::<f32>();
    assert_eq!(
        mem_budget.usage(Resource::Host)?.reserved_bytes,
        mem_base + n_bytes + m_bytes
    );
    drop(fs_full);
    assert_eq!(
        mem_budget.usage(Resource::Host)?.reserved_bytes,
        n_bytes + m_bytes
    );
    let tg::ImplicitPprResult {
        node_scores,
        entity_scores,
        ..
    } = res_full;
    drop(node_scores);
    assert_eq!(mem_budget.usage(Resource::Host)?.reserved_bytes, m_bytes);
    drop(entity_scores);
    assert_eq!(mem_budget.usage(Resource::Host)?.reserved_bytes, 0);

    // Tiny budget on `fs_lazy` rejects with `BudgetExceeded` and NEVER implicitly materializes full features.
    disk_budget.set_limit(Resource::Host, Some(raw_limit_for_usable(disk_base + 256)))?;
    assert!(matches!(
        fs_lazy.implicit_ppr_on(&seeds, 0.85, 10, 1e-6, Engine::Cpu),
        Err(Error::BudgetExceeded {
            resource: Resource::Host,
            ..
        })
    ));
    assert!(fs_lazy.is_disk_scanned());
    assert_eq!(disk_budget.usage(Resource::Host)?.reserved_bytes, disk_base);

    // 2. M >> N dataset (N = 20, M = 400 unique tokens -> `M > nnz`, fused gather skips `z_scaled`).
    let wide_csv = dir.path().join("wide_features.csv");
    let wide_cache = dir.path().join("wide_cache");
    {
        let mut f = std::fs::File::create(&wide_csv)?;
        writeln!(f, "node,features")?;
        for u in 0..20u32 {
            let mut toks = Vec::with_capacity(20);
            for k in 0..20u32 {
                toks.push(format!("w{}", u * 20 + k));
            }
            // Add one shared bridge feature across consecutive rows so random walks diffuse.
            if u > 0 {
                toks[0] = format!("w{}", (u - 1) * 20 + 19);
            }
            writeln!(f, "v{u},{}", toks.join("|"))?;
        }
    }
    let wide_budget = ResourceBudget::new(
        "ippr-parity-wide",
        [(Resource::Host, 16 << 20), (Resource::Scratch(0), 64 << 20)],
    );
    let wide_planner = ExecutionPlanner::new(wide_budget.clone());
    let wide_opts = FeatureLoadOpts::new()
        .with_tile_nodes(7)
        .with_cache_dir(&wide_cache);
    let wide_full = wide_planner.load_features(
        &wide_csv,
        FeatureFormat::Csv,
        &wide_opts.clone().with_mode(LoadMode::Full),
    )?;
    let wide_lazy = wide_planner.load_features(
        &wide_csv,
        FeatureFormat::Csv,
        &wide_opts.with_mode(LoadMode::Lazy),
    )?;
    assert!(wide_full.num_features() > wide_full.num_nodes() * 10);

    let (w_res_full, w_stats_full) =
        wide_full.implicit_ppr_with_stats(&[0, 10], 0.85, 25, 1e-6, Engine::Cpu, &cancel)?;
    let (w_res_lazy, w_stats_lazy) =
        wide_lazy.implicit_ppr_with_stats(&[0, 10], 0.85, 25, 1e-6, Engine::Cpu, &cancel)?;
    assert!(!w_stats_full.reused_z_scaled);
    assert!(!w_stats_lazy.reused_z_scaled);
    assert_eq!(w_stats_full.steady_state_growths, 0);
    assert_eq!(w_stats_lazy.steady_state_growths, 0);
    for (&a, &b) in w_res_full
        .node_scores
        .iter()
        .zip(w_res_lazy.node_scores.iter())
    {
        assert!((a - b).abs() < 1e-6);
    }
    for (&a, &b) in w_res_full
        .entity_scores
        .iter()
        .zip(w_res_lazy.entity_scores.iter())
    {
        assert!((a - b).abs() < 1e-6);
    }

    Ok(())
}
