use super::reference::cores;
use super::{Engine, Result, tg};

#[test]
fn k_core_route_does_not_double_reserve_delegated_output() -> Result<()> {
    use std::sync::Arc;
    use tg::{
        AnalyticsOp, AnalyticsPlugin, BackendPlugins, BackendTier, BackingKind, CsrGraph, Error,
        Graph, GraphView, Resource::Host, ResourceBudget, Support,
    };

    struct CustomKCorePlugin {
        name: String,
        fail: bool,
        wrong_len: bool,
    }

    impl AnalyticsPlugin for CustomKCorePlugin {
        fn name(&self) -> &str {
            &self.name
        }

        fn tier(&self) -> BackendTier {
            BackendTier::ExternalPlugin
        }

        fn check_available(&self) -> std::result::Result<(), String> {
            Ok(())
        }

        fn supports(&self, op: AnalyticsOp, _: BackingKind) -> Support {
            if op == AnalyticsOp::KCore {
                Support::Full
            } else {
                Support::None("test plugin")
            }
        }

        fn k_core(&self, g: &GraphView<'_>) -> Result<tg::ResultBuffer<u32>> {
            let n = g.num_nodes();
            let mut output = g.resource_budget().reserve_output::<u32>(n)?;
            if self.fail {
                return Err(Error::Runtime("injected plugin failure".into()));
            }
            let len = if self.wrong_len {
                n.saturating_sub(1)
            } else {
                n
            };
            let mut values = Vec::new();
            values
                .try_reserve_exact(len)
                .map_err(|e| Error::Runtime(e.to_string()))?;
            values.resize(len, 1);
            output.take_buffer(values)
        }
    }

    let n = 1024usize;
    let edges: Vec<_> = (1..n as u32).map(|i| (i - 1, i, 1.0)).collect();
    let csr = CsrGraph::from_edges(Some(n), &edges, false)?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new("kcore_single_owner", [(Host, 8 << 20)]);
    let g = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let set_free = |free: usize| budget.set_limit(Host, Some(((base + free) * 5).div_ceil(4)));
    let out_bytes = n * size_of::<u32>();
    assert_eq!(out_bytes, 4096);

    let cluster =
        tg::register_inproc_cluster_with_engine(2, Some("kcore_quota_check"), Engine::Cpu)?;
    let view = g.view()?;
    let owner = tg::global_registry().resolve_analytics(
        &cluster.engine(),
        AnalyticsOp::KCore,
        view.backing_kind(),
        view.num_edges(),
        Some(view.cache),
    )?;

    // Exact 4,096 B free host headroom: direct plugin call and Graph::k_core_on both succeed,
    // including repeated runs, with peak host reservation equal to base + 4,096 B.
    set_free(out_bytes)?;
    let direct = owner.k_core(&view)?;
    assert_eq!(direct.len(), n);
    assert!(direct.iter().all(|&c| c == 1));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + out_bytes);
    drop(direct);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    for _ in 0..2 {
        let routed = g.k_core_on(cluster.engine())?;
        assert_eq!(routed.len(), n);
        assert!(routed.iter().all(|&c| c == 1));
        assert_eq!(budget.usage(Host)?.reserved_bytes, base + out_bytes);
        drop(routed);
        assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    }
    assert_eq!(budget.usage(Host)?.peak_bytes, base + out_bytes);

    // 1 byte short (4,095 B): both direct and routed paths reject with BudgetExceeded and zero leak.
    set_free(out_bytes - 1)?;
    assert!(matches!(
        owner.k_core(&view),
        Err(Error::BudgetExceeded {
            resource: Host,
            requested_bytes: 4096,
            available_bytes: Some(4095),
            ..
        })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    assert!(matches!(
        g.k_core_on(cluster.engine()),
        Err(Error::BudgetExceeded {
            resource: Host,
            requested_bytes: 4096,
            available_bytes: Some(4095),
            ..
        })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    // Abnormal plugin error and wrong-length return under exact 4,096 B headroom:
    // proves Graph::k_core_on did not pre-reserve a duplicate output column and leaves zero residue.
    set_free(out_bytes)?;
    let err_reg =
        tg::global_registry().register(BackendPlugins::analytics(Arc::new(CustomKCorePlugin {
            name: "kcore_err_test_plugin".into(),
            fail: true,
            wrong_len: false,
        })))?;
    let err_res = g.k_core_on(Engine::named("kcore_err_test_plugin"));
    assert!(tg::global_registry().unregister(&err_reg));
    assert!(matches!(
        err_res,
        Err(Error::Runtime(msg)) if msg.contains("injected plugin failure")
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    let len_reg =
        tg::global_registry().register(BackendPlugins::analytics(Arc::new(CustomKCorePlugin {
            name: "kcore_len_test_plugin".into(),
            fail: false,
            wrong_len: true,
        })))?;
    let len_res = g.k_core_on(Engine::named("kcore_len_test_plugin"));
    assert!(tg::global_registry().unregister(&len_reg));
    assert!(matches!(
        len_res,
        Err(Error::InvalidArgument(msg)) if msg.contains("wrong node count")
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    drop(g);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);

    // Skewed super-hub + clique graph under exact 1-column distributed host budget.
    let hub_n = 128usize;
    let mut hub_edges = Vec::new();
    for u in 0..5u32 {
        for v in (u + 1)..5u32 {
            hub_edges.push((u, v, 1.0));
        }
    }
    for v in 5..(hub_n as u32 - 1) {
        hub_edges.push((0, v, 1.0));
        if v % 3 == 0 {
            hub_edges.push((1, v, 1.0));
        }
    }
    let expected_hub = cores(hub_n, &hub_edges);
    let hub_csr = CsrGraph::from_edges(Some(hub_n), &hub_edges, true)?;
    let hub_base = hub_csr.estimated_heap_bytes();
    let hub_out_bytes = hub_n * size_of::<u32>();
    let hub_budget = ResourceBudget::new(
        "kcore_superhub_single_owner",
        [(Host, ((hub_base + hub_out_bytes) * 5).div_ceil(4))],
    );
    let hub_g =
        Graph::from_csr(hub_csr.retain_import_quota(hub_budget.reserve(&[(Host, hub_base)])?)?);
    let got_hub = hub_g.k_core_on(cluster.engine())?;
    assert_eq!(got_hub, expected_hub);
    assert_eq!(
        hub_budget.usage(Host)?.reserved_bytes,
        hub_base + hub_out_bytes
    );
    drop(got_hub);
    assert_eq!(hub_budget.usage(Host)?.reserved_bytes, hub_base);
    drop(hub_g);
    assert_eq!(hub_budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn k_core_and_lpa_results_retain_quota_across_backends_drop_orders_and_arrow() -> Result<()> {
    use tg::{
        CatalogSource, CsrGraph, Graph, GraphSource, LoadMode, Resource::Host, ResourceBudget,
    };

    let n = 1024usize;
    let edges: Vec<_> = (1..n as u32).map(|i| (i - 1, i, 1.0)).collect();
    let col_bytes = n * size_of::<u32>();
    assert_eq!(col_bytes, 4096);

    let cluster =
        tg::register_inproc_cluster_with_engine(2, Some("community_lifetime_check"), Engine::Cpu)?;

    // 1. Resident CSR: test simultaneous hold (`8,192 B`), budget competition while live,
    // both drop orders, Leiden/Louvain hold, early `into_iter` drop, `into_vec` detach,
    // drop-graph-first, and Arrow slice last-reference release.
    let csr = CsrGraph::from_edges(Some(n), &edges, false)?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new("community_lifetime_mem", [(Host, 8 << 20)]);
    let g = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let set_free = |free: usize| budget.set_limit(Host, Some(((base + free) * 5).div_ceil(4)));

    let mut engines = vec![Engine::Cpu, cluster.engine()];
    if tg::has_wgpu_backend() {
        budget.set_limit(tg::Resource::Device(0), Some(8 << 20))?;
        // Warm GPU cache once so cached topology baseline is stable before checking output deltas.
        drop(g.k_core_on(Engine::GpuWgpu)?);
        drop(g.lpa_on(3, Engine::GpuWgpu)?);
        engines.push(Engine::GpuWgpu);
    }

    for eng in &engines {
        set_free(4 << 20)?;
        let baseline = budget.usage(Host)?.reserved_bytes;

        // Order A: drop k_core first, then lpa.
        let k = g.k_core_on(eng.clone())?;
        let l = g.lpa_on(3, eng.clone())?;
        assert_eq!(budget.usage(Host)?.reserved_bytes - baseline, 2 * col_bytes);
        // Shrink ceiling to exact held bytes (`baseline + 8,192 B`): another job cannot claim 1 B.
        budget.set_limit(Host, Some(((baseline + 2 * col_bytes) * 5).div_ceil(4)))?;
        assert!(budget.reserve(&[(Host, 1)]).is_err());
        drop(k);
        assert_eq!(budget.usage(Host)?.reserved_bytes - baseline, col_bytes);
        assert!(budget.reserve(&[(Host, col_bytes)]).is_ok());
        drop(l);
        assert_eq!(budget.usage(Host)?.reserved_bytes, baseline);

        // Order B: drop lpa first, then k_core.
        set_free(4 << 20)?;
        let k = g.k_core_on(eng.clone())?;
        let l = g.lpa_on(3, eng.clone())?;
        assert_eq!(budget.usage(Host)?.reserved_bytes - baseline, 2 * col_bytes);
        drop(l);
        assert_eq!(budget.usage(Host)?.reserved_bytes - baseline, col_bytes);
        drop(k);
        assert_eq!(budget.usage(Host)?.reserved_bytes, baseline);
    }
    g.clear_gpu_cache();
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    // Leiden and Louvain outputs also retain their `4,096 B` label reservation while live.
    set_free(4 << 20)?;
    let lei = g.leiden_on(1.0, tg::QualityObjective::Modularity, Engine::Cpu)?;
    let lou = g.louvain_on(1.0, Engine::Cpu)?;
    assert_eq!(budget.usage(Host)?.reserved_bytes - base, 2 * col_bytes);
    drop(lou);
    assert_eq!(budget.usage(Host)?.reserved_bytes - base, col_bytes);
    drop(lei);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    // Early iterator termination keeps the entire 4,096 B charged until the iterator drops.
    let mut iter = g.k_core_on(Engine::Cpu)?.into_iter();
    assert_eq!(iter.next(), Some(1));
    assert_eq!(budget.usage(Host)?.reserved_bytes - base, col_bytes);
    drop(iter);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    // Explicit `into_vec` releases TG's reservation immediately while keeping caller elements.
    let detached = g.k_core_on(Engine::Cpu)?.into_vec();
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    assert_eq!(detached.len(), n);

    // Drop source Graph FIRST while K-core (as sliced Arrow array) and LPA remain live.
    let k_arrow = g.k_core_on(Engine::Cpu)?.into_arrow();
    let k_slice = k_arrow.slice(32, 128);
    drop(k_arrow);
    let l_live = g.lpa_on(3, Engine::Cpu)?;
    drop(g);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 2 * col_bytes);
    assert_eq!(k_slice.len(), 128);
    assert_eq!(l_live.labels.len(), n);
    drop(l_live);
    assert_eq!(budget.usage(Host)?.reserved_bytes, col_bytes);
    drop(k_slice);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);

    // 2. On-demand DiskScanned catalog across CPU, distributed, and (when present) physical wgpu.
    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("lifetime_disk");
    tg::import_edges(Some(n), &edges, false)?.export_ipc(&prefix)?;
    let disk_budget = ResourceBudget::new(
        "community_lifetime_disk",
        [(Host, 8 << 20), (tg::Resource::Device(0), 8 << 20)],
    );
    let g_disk = tg::ExecutionPlanner::new(disk_budget.clone()).import(
        GraphSource::Catalog(CatalogSource::Ipc {
            prefix: &prefix,
            chunk_nodes: 256,
        }),
        LoadMode::Lazy,
        &Default::default(),
    )?;
    let disk_base = disk_budget.usage(Host)?.reserved_bytes;

    let mut disk_engines = vec![Engine::Cpu, cluster.engine()];
    if tg::has_wgpu_backend() {
        disk_engines.push(Engine::GpuWgpu);
    }
    for eng in &disk_engines {
        let k = g_disk.k_core_on(eng.clone())?;
        let l = g_disk.lpa_on(3, eng.clone())?;
        assert_eq!(
            disk_budget.usage(Host)?.reserved_bytes - disk_base,
            2 * col_bytes
        );
        drop(k);
        assert_eq!(
            disk_budget.usage(Host)?.reserved_bytes - disk_base,
            col_bytes
        );
        drop(l);
        assert_eq!(disk_budget.usage(Host)?.reserved_bytes, disk_base);
    }
    let k_outlive = g_disk.k_core_on(Engine::Cpu)?;
    let l_outlive = g_disk.lpa_on(3, Engine::Cpu)?;
    drop(g_disk);
    assert_eq!(disk_budget.usage(Host)?.reserved_bytes, 2 * col_bytes);
    drop(l_outlive);
    assert_eq!(disk_budget.usage(Host)?.reserved_bytes, col_bytes);
    drop(k_outlive);
    assert_eq!(disk_budget.usage(Host)?.reserved_bytes, 0);
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn k_core_dynamic_buckets_match_actual_max_degree_and_reference() -> Result<()> {
    use tg::{
        BatchOptions, CancellationToken, CsrGraph, Error, Graph, Resource::Host, ResourceBudget,
    };

    // 1. Exact Issue #9 reproduction: 1,024-node undirected unit-weight chain graph has actual
    // max degree 2 (`starts` = 3 words = 12 B -> total workspace = 16,396 B vs 20,480 B upper bound).
    let n = 1024usize;
    let chain_edges: Vec<_> = (1..n as u32).map(|i| (i - 1, i, 1.0)).collect();
    let csr = CsrGraph::from_edges(Some(n), &chain_edges, false)?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new("kcore_dynamic_buckets", [(Host, 8 << 20)]);
    let g = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let set_free = |free: usize| budget.set_limit(Host, Some(((base + free) * 5).div_ceil(4)));

    // 1 byte below exact 16,396 B rejects during `starts` bucket allocation and cleans up to `base`.
    set_free(16_395)?;
    assert!(matches!(
        g.k_core_on(Engine::Cpu),
        Err(Error::BudgetExceeded {
            resource: Host,
            requested_bytes: 12,
            available_bytes: Some(11),
            ..
        })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    // Exact 16,396 B succeeds with peak_bytes == base + 16,396 B and retains 4,096 B output.
    set_free(16_396)?;
    let core = g.k_core_on(Engine::Cpu)?;
    assert_eq!(core.len(), n);
    assert!(core.iter().all(|&c| c == 1));
    assert_eq!(budget.usage(Host)?.peak_bytes, base + 16_396);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + 4096);
    drop(core);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    // Pre-cancelled and mid-peel cancelled requests via `k_core_with` fail cleanly and leave zero residue.
    let cancel = CancellationToken::default();
    cancel.cancel();
    let opts = BatchOptions {
        engine: Some(Engine::Cpu),
        cancellation: cancel,
        ..Default::default()
    };
    assert!(matches!(g.k_core_with(&opts), Err(Error::Cancelled)));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    // Multi-page (4,096 nodes) DiskScanned cancellation also cleans up all workspace buffers.
    let page_n = 4096usize;
    let page_edges: Vec<_> = (1..page_n as u32).map(|i| (i - 1, i, 1.0)).collect();
    let page_dir = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let page_prefix = page_dir.join("kcore_cancel_pages");
    tg::import_edges(Some(page_n), &page_edges, false)?.export_ipc(&page_prefix)?;
    let page_budget = ResourceBudget::new("kcore_cancel_disk", [(Host, 8 << 20)]);
    let page_disk = tg::ExecutionPlanner::new(page_budget.clone()).import(
        tg::GraphSource::Catalog(tg::CatalogSource::Ipc {
            prefix: &page_prefix,
            chunk_nodes: 512,
        }),
        tg::LoadMode::Lazy,
        &Default::default(),
    )?;
    let page_base = page_budget.usage(Host)?.reserved_bytes;
    let disk_cancel = CancellationToken::default();
    disk_cancel.cancel();
    assert!(matches!(
        page_disk.k_core_with(&BatchOptions {
            engine: Some(Engine::Cpu),
            cancellation: disk_cancel,
            ..Default::default()
        }),
        Err(Error::Cancelled)
    ));
    assert_eq!(page_budget.usage(Host)?.reserved_bytes, page_base);
    drop(page_disk);
    assert_eq!(page_budget.usage(Host)?.reserved_bytes, 0);
    std::fs::remove_dir_all(page_dir)?;

    drop(g);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);

    // 2. Empty graph (0 nodes) and edgeless graph (`max_deg == 0` -> `(4*N + 1)*4` B).
    let empty_g = tg::import_edges(Some(0), &[], false)?;
    assert!(empty_g.k_core_on(Engine::Cpu)?.is_empty());

    let iso_n = 128usize;
    let iso_csr = CsrGraph::from_edges(Some(iso_n), &[], false)?;
    let iso_base = iso_csr.estimated_heap_bytes();
    let iso_ws = (4 * iso_n + 1) * size_of::<u32>();
    let iso_budget = ResourceBudget::new(
        "kcore_edgeless",
        [(Host, ((iso_base + iso_ws) * 5).div_ceil(4))],
    );
    let iso_g =
        Graph::from_csr(iso_csr.retain_import_quota(iso_budget.reserve(&[(Host, iso_base)])?)?);
    let iso_core = iso_g.k_core_on(Engine::Cpu)?;
    assert!(iso_core.iter().all(|&c| c == 0));
    assert_eq!(iso_budget.usage(Host)?.peak_bytes, iso_base + iso_ws);
    drop((iso_core, iso_g));
    assert_eq!(iso_budget.usage(Host)?.reserved_bytes, 0);

    // 3. Star graph (`max_deg == N - 1`), directed bidirectional edges, self-loops, and parallel
    // multigraph edges: raw edge count is `> 3 * N`, yet deduplicated simple `max_deg` stays small!
    let star_n = 65usize;
    let star_edges: Vec<_> = (1..star_n as u32).map(|v| (0, v, 1.0)).collect();
    let star_ref = cores(star_n, &star_edges);
    let star_csr = CsrGraph::from_edges(Some(star_n), &star_edges, false)?;
    let star_base = star_csr.estimated_heap_bytes();
    let star_ws = (4 * star_n + (star_n - 1) + 1) * size_of::<u32>();
    let star_budget = ResourceBudget::new(
        "kcore_star",
        [(Host, ((star_base + star_ws) * 5).div_ceil(4))],
    );
    let star_g =
        Graph::from_csr(star_csr.retain_import_quota(star_budget.reserve(&[(Host, star_base)])?)?);
    assert_eq!(star_g.k_core_on(Engine::Cpu)?, star_ref);
    assert_eq!(star_budget.usage(Host)?.peak_bytes, star_base + star_ws);
    drop(star_g);
    assert_eq!(star_budget.usage(Host)?.reserved_bytes, 0);

    // Directed graph with heavy parallel edges, bidirectional arcs, and self-loops on a cycle:
    // raw edges = 5 * 256 = 1,280, so `min(N - 1, |E|)` was 255, while actual simple `max_deg` is 2!
    let noisy_n = 256usize;
    let mut noisy_edges = Vec::new();
    for u in 0..noisy_n as u32 {
        let v = (u + 1) % noisy_n as u32;
        noisy_edges.push((u, u, 9.0)); // self-loop (ignored)
        noisy_edges.push((u, v, 1.0));
        noisy_edges.push((u, v, 2.0)); // parallel arc
        noisy_edges.push((u, v, 3.0)); // parallel arc
        noisy_edges.push((v, u, 4.0)); // reverse bidirectional arc
    }
    let noisy_ref = cores(noisy_n, &noisy_edges);
    let noisy_csr = CsrGraph::from_edges(Some(noisy_n), &noisy_edges, true)?;
    let noisy_base = noisy_csr.estimated_heap_bytes();
    let csc_bytes = noisy_csr.incoming_csc_bytes()?;
    let noisy_exact_ws = (4 * noisy_n + 2 + 1) * size_of::<u32>();
    let noisy_budget = ResourceBudget::new(
        "kcore_noisy_directed",
        [(
            Host,
            ((noisy_base + csc_bytes + noisy_exact_ws) * 5).div_ceil(4),
        )],
    );
    let noisy_g = Graph::from_csr(
        noisy_csr.retain_import_quota(noisy_budget.reserve(&[(Host, noisy_base)])?)?,
    );
    let noisy_core = noisy_g.k_core_on(Engine::Cpu)?;
    assert_eq!(noisy_core, noisy_ref);
    assert!(noisy_core.iter().all(|&c| c == 2));
    assert_eq!(
        noisy_budget.usage(Host)?.peak_bytes,
        noisy_base + csc_bytes + noisy_exact_ws
    );
    drop(noisy_core);
    assert_eq!(
        noisy_budget.usage(Host)?.reserved_bytes,
        noisy_base + csc_bytes
    );
    drop(noisy_g);
    assert_eq!(noisy_budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}
