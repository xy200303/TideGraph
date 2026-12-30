//! Independent small-graph references. Run with a zero materialization
//! limit so a passing disk result cannot hide an import of the entire graph.
use super::{Engine, Result, tg};
use std::collections::{BTreeMap, BTreeSet};

type Edge = (u32, u32, f32);

fn cores(n: usize, edges: &[Edge]) -> Vec<u32> {
    let mut adj = vec![BTreeSet::new(); n];
    for &(u, v, _) in edges {
        if u != v {
            adj[u as usize].insert(v as usize);
            adj[v as usize].insert(u as usize);
        }
    }
    let mut active = vec![true; n];
    let mut out = vec![0; n];
    for k in 1..=n {
        while let Some(u) =
            (0..n).find(|&u| active[u] && adj[u].iter().filter(|&&v| active[v]).count() < k)
        {
            out[u] = k as u32 - 1;
            active[u] = false;
        }
    }
    out
}

pub(super) fn labels(n: usize, edges: &[Edge], directed: bool, rounds: u32) -> (Vec<u32>, f64) {
    let mut adj = vec![BTreeMap::<usize, f32>::new(); n];
    let mut arcs = Vec::new();
    for &(u, v, w) in edges {
        let (a, b) = (u as usize, v as usize);
        arcs.push((a, b, f64::from(w)));
        if !directed && u != v {
            arcs.push((b, a, f64::from(w)));
        }
        for (x, y) in [(a, b), (b, a)] {
            let vote = adj[x].entry(y).or_default();
            if directed {
                *vote = vote.max(w);
            } else {
                *vote += w;
            }
            if a == b {
                break;
            }
        }
    }
    let mut cur: Vec<_> = (0..n).collect();
    for r in 0..rounds {
        cur = adj
            .iter()
            .enumerate()
            .map(|(i, row)| {
                let mut votes = BTreeMap::<usize, f32>::new();
                for (&v, &w) in row {
                    *votes.entry(cur[v]).or_default() += w;
                }
                let best = votes
                    .into_iter()
                    .max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))
                    .map_or(cur[i], |v| v.0);
                if (i + r as usize).is_multiple_of(2) {
                    best
                } else {
                    best.min(cur[i])
                }
            })
            .collect();
    }
    let mut groups = Vec::new();
    let ids = cur
        .iter()
        .map(|&x| {
            groups.iter().position(|&y| x == y).unwrap_or_else(|| {
                groups.push(x);
                groups.len() - 1
            }) as u32
        })
        .collect();
    let total: f64 = arcs.iter().map(|v| v.2).sum();
    let q = groups
        .into_iter()
        .map(|g| {
            let mut inside = 0.;
            let mut incident = 0.;
            for &(u, v, w) in &arcs {
                if cur[u] == g {
                    incident += w;
                }
                if cur[v] == g {
                    incident += w;
                }
                if cur[u] == g && cur[v] == g {
                    inside += w;
                }
            }
            inside / total - (incident / (2. * total)).powi(2)
        })
        .sum();
    (ids, q)
}

// Enumerate triples in vertex-ID order, independently of the DAG and its joins.
pub(super) fn triangles(n: usize, edges: &[Edge]) -> (Vec<u64>, Vec<f32>) {
    let mut adj = vec![BTreeSet::new(); n];
    for &(u, v, _) in edges {
        let (a, b) = (u as usize, v as usize);
        if a != b {
            adj[a].insert(b);
            adj[b].insert(a);
        }
    }
    let mut counts = vec![0; n];
    for a in 0..n {
        for b in a + 1..n {
            if !adj[a].contains(&b) {
                continue;
            }
            for c in b + 1..n {
                if adj[b].contains(&c) && adj[a].contains(&c) {
                    for v in [a, b, c] {
                        counts[v] += 1;
                    }
                }
            }
        }
    }
    let coefficients = adj
        .iter()
        .zip(&counts)
        .map(|(row, &t)| {
            let d = row.len();
            if d < 2 {
                0.
            } else {
                (2 * t) as f32 / (d * (d - 1)) as f32
            }
        })
        .collect();
    (counts, coefficients)
}

pub(super) fn check(dir: &std::path::Path, mesh: &Engine) -> Result<()> {
    let n = 73;
    let mut edges = vec![(0, 0, 4.), (7, 7, 9.), (2, 3, 8.), (2, 3, 7.), (3, 2, 9.)];
    for u in 1..72 {
        edges.push((u, 0, 2.));
        edges.push((0, u, 1.));
        if u > 1 {
            edges.push((u, (u - 1) / 2, 3.));
        }
        if u % 4 == 0 {
            edges.push((u / 4, u, 5.));
        }
    }
    let expected = cores(n, &edges);
    let (counts, coefficients) = triangles(n, &edges);
    for directed in [false, true] {
        let graph = tg::import_edges(Some(n), &edges, directed)?;
        let root = dir.join(if directed {
            "neighbors-directed"
        } else {
            "neighbors-undirected"
        });
        graph.export_graphar(&root, 13)?;
        let ipc = root.join("snapshot");
        graph.export_ipc(&ipc)?;
        let disk = [
            tg::import_graphar(&root, tg::LoadMode::Lazy)?,
            tg::import_ipc(&ipc, 11, tg::LoadMode::Lazy)?,
        ];
        if tg::has_wgpu_backend() {
            for g in &disk {
                let start = tg::ExecutionWork::current();
                assert_eq!(g.k_core_on(Engine::GpuWgpu)?, expected);
                let tri = g.triangles_on(Engine::GpuWgpu)?;
                assert_eq!(tri.per_node_triangles, counts);
                assert_eq!(tri.local_clustering, coefficients);
                for rounds in [1, 6] {
                    let (want, q) = labels(n, &edges, directed, rounds);
                    let got = g.lpa_on(rounds, Engine::GpuWgpu)?;
                    assert_eq!(got.labels, want);
                    assert!((got.modularity - q).abs() < 1e-6);
                }
                let work = start.since();
                assert_eq!(
                    (
                        work.full_materializations,
                        work.full_transposes,
                        work.full_csc_builds,
                        work.cpu_kernel_calls
                    ),
                    (0, 0, 0, 0)
                );
                assert!(work.gpu_upload_bytes > 0);
                assert!(!g.has_gpu_cache());
            }
        }
        for (g, engine) in [
            (&graph, Engine::Cpu),
            (&graph, mesh.clone()),
            (&disk[0], Engine::Cpu),
            (&disk[1], Engine::Cpu),
            (&disk[1], mesh.clone()),
        ]
        .into_iter()
        .chain(tg::has_wgpu_backend().then_some((&graph, Engine::GpuWgpu)))
        {
            assert_eq!(
                g.k_core_on(engine.clone())?,
                expected,
                "{engine:?} directed={directed}"
            );
            let tri = g.triangles_on(engine.clone())?;
            assert_eq!(
                tri.per_node_triangles, counts,
                "{engine:?} directed={directed}"
            );
            assert_eq!(tri.local_clustering, coefficients);
            assert_eq!(tri.total_triangles, counts.iter().sum::<u64>() / 3);
            for rounds in [1, 6] {
                let (want, q) = labels(n, &edges, directed, rounds);
                let got = g.lpa_on(rounds, engine.clone())?;
                assert_eq!(
                    got.labels, want,
                    "{engine:?} directed={directed} round={rounds}"
                );
                assert!(
                    (q - got.modularity).abs() < 1e-6,
                    "{engine:?} directed={directed}: {q} vs {}",
                    got.modularity
                );
            }
        }
    }
    Ok(())
}

#[test]
fn triangle_source_window_splits_and_outputs_outlive_mount() -> Result<()> {
    use tg_core::{CatalogSource, Resource::Host, ResourceBudget};
    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("clique");
    let n = 6;
    let edges: Vec<_> = (0..n as u32)
        .flat_map(|u| (u + 1..n as u32).map(move |v| (u, v, 1.)))
        .collect();
    tg::import_edges(Some(n), &edges, false)?.export_ipc(&prefix)?;
    let source = CatalogSource::Ipc {
        prefix: &prefix,
        chunk_nodes: n,
    };
    let index = source.mount_bytes(source.index_bytes()?)?;
    let catalog = source.open()?;
    // Keep a single source row of five forward IDs and five candidate pairs.
    // The single physical chunk must be split across several join windows.
    let needed = index
        + catalog.single_window_bytes()?
        + 16 * n
        + 4 * 5
        + (n + 1) * size_of::<usize>()
        + 12 * 5;
    let budget = ResourceBudget::new("triangle-split", [(Host, ((needed - 1) * 5).div_ceil(4))]);
    let mounted = tg::Graph::from_catalog(catalog.retain_mount(
        budget.reserve(&[(Host, index)])?,
        index,
        budget.clone(),
    )?);
    assert!(matches!(
        mounted.triangles_on(Engine::Cpu),
        Err(tg::Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, index);
    budget.set_limit(Host, Some((needed * 5).div_ceil(4)))?;
    let tri = mounted.triangles_on(Engine::Cpu)?;
    assert_eq!(tri.total_triangles, 20);
    assert_eq!(tri.per_node_triangles, vec![10; n]);
    assert_eq!(tri.local_clustering, vec![1.; n]);
    assert_eq!(budget.usage(Host)?.peak_bytes, needed);
    drop(mounted);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 12 * n);
    let arrow = tri.per_node_triangles.into_arrow();
    drop(tri.local_clustering);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 8 * n);
    drop(arrow);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    std::fs::remove_dir_all(root)?;
    Ok(())
}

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

fn oracle_modularity_and_cpm(
    n: usize,
    edges: &[Edge],
    directed: bool,
    labels: &[u32],
    gamma: f64,
) -> (f64, f64) {
    let num_comm = labels.iter().copied().max().map_or(0, |m| m as usize + 1);
    if n == 0 || num_comm == 0 {
        return (0.0, 0.0);
    }
    let mut arcs = Vec::new();
    for &(u, v, w) in edges {
        if w <= 0.0 || !w.is_finite() {
            continue;
        }
        arcs.push((u as usize, v as usize, w as f64));
        if !directed && u != v {
            arcs.push((v as usize, u as usize, w as f64));
        }
    }
    let total_w: f64 = arcs.iter().map(|a| a.2).sum();
    if total_w <= 0.0 {
        return (0.0, 0.0);
    }
    let mut internal_w = vec![0.0_f64; num_comm];
    let mut tot_strength = vec![0.0_f64; num_comm];
    let mut sizes = vec![0.0_f64; num_comm];
    for u in 0..n {
        sizes[labels[u] as usize] += 1.0;
    }
    for &(u, v, w) in &arcs {
        let cu = labels[u] as usize;
        let cv = labels[v] as usize;
        tot_strength[cu] += 0.5 * w;
        tot_strength[cv] += 0.5 * w;
        if cu == cv {
            internal_w[cu] += w;
        }
    }
    let mut q = 0.0_f64;
    let mut cpm = 0.0_f64;
    for c in 0..num_comm {
        let e_c = internal_w[c] / total_w;
        let a_c = tot_strength[c] / total_w;
        q += e_c - gamma * a_c * a_c;
        let s = sizes[c];
        cpm += 0.5 * internal_w[c] - 0.5 * gamma * s * (s - 1.0);
    }
    (q, cpm)
}

#[test]
fn leiden_and_louvain_respect_host_budget_coarsening_peaks_and_quality_oracles() -> Result<()> {
    use tg::{CsrGraph, Error, Graph, QualityObjective, Resource::Host, ResourceBudget};

    // 1. Exact Issue #11 reproduction: 1,024-node chain graph with 0 B free headroom MUST reject
    //    both Louvain and Leiden with `BudgetExceeded`, and retain 4,096 B per live output column
    //    under normal budget.
    let n = 1024usize;
    let chain_edges: Vec<_> = (1..n as u32).map(|i| (i - 1, i, 1.0)).collect();
    let csr = CsrGraph::from_edges(Some(n), &chain_edges, false)?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new("community-chain", [(Host, 8 << 20)]);
    let g = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let set_free = |free: usize| budget.set_limit(Host, Some(((base + free) * 5).div_ceil(4)));

    set_free(0)?;
    assert!(budget.reserve(&[(Host, 1)]).is_err());
    assert!(matches!(
        g.louvain_on(1.0, Engine::Cpu),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert!(matches!(
        g.leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert!(matches!(
        g.leiden_on(0.05, QualityObjective::Cpm, Engine::Cpu),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);

    // Restore normal ceiling: temporary symmetrization & coarsening buffers release upon return,
    // while both live results retain their exact `1024 * 4 = 4096 B` output reservations.
    budget.set_limit(Host, Some(8 << 20))?;
    let a = g.louvain_on(1.0, Engine::Cpu)?;
    let b = g.leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu)?;
    assert_eq!((a.labels.len(), b.labels.len()), (n, n));
    let out_bytes = n * size_of::<u32>();
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + 2 * out_bytes);
    assert_eq!(budget.usage(Host)?.resident_bytes, base + 2 * out_bytes);
    assert!(budget.usage(Host)?.peak_bytes > base + 2 * out_bytes);
    drop(a);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + out_bytes);
    drop(b);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    drop(g);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);

    // 2. Mid-coarsening rejection (where Level 0 `from_csr` fits, but Level 0 + Level 1 coexistence
    //    exceeds the cap), clean rollback to `base`, and idle CSC cache eviction recovery!
    let pairs = 96usize;
    let dense_n = pairs * 2;
    let mut dense_edges = Vec::new();
    // Strong matched pairs `(2i, 2i+1)` form `pairs` communities at Level 0, plus a dense
    // inter-pair background mesh so `coarsen` (`cur_graph` + `next_graph` simultaneously live)
    // requires strictly more workspace than Level 0 `SymGraph::from_csr` alone!
    for i in 0..pairs as u32 {
        dense_edges.push((2 * i, 2 * i + 1, 50.0));
        for j in (i + 1)..pairs as u32 {
            if ((i * 7 + j * 13) % 3) != 0 {
                dense_edges.push((2 * i, 2 * j, 0.25));
                dense_edges.push((2 * i + 1, 2 * j + 1, 0.25));
            }
        }
    }
    let probe_csr = CsrGraph::from_edges(Some(dense_n), &dense_edges, true)?;
    let dense_base = probe_csr.estimated_heap_bytes();
    let csc_bytes = probe_csr.incoming_csc_bytes()?;
    let probe_budget = ResourceBudget::new("community-probe", [(Host, 16 << 20)]);
    let probe_g = Graph::from_csr(
        probe_csr.retain_import_quota(probe_budget.reserve(&[(Host, dense_base)])?)?,
    );
    let full_leiden = probe_g.leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu)?;
    let full_ws_peak = probe_budget.usage(Host)?.peak_bytes - dense_base;
    drop(full_leiden);

    // Mid-coarsening budget (`65%` of full coexistence peak): rejects cleanly and restores `dense_base`.
    let mid_free = (full_ws_peak * 65) / 100;
    probe_budget.set_limit(Host, Some(((dense_base + mid_free) * 5).div_ceil(4)))?;
    assert!(matches!(
        probe_g.leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert!(matches!(
        probe_g.louvain_on(1.0, Engine::Cpu),
        Err(Error::BudgetExceeded { resource: Host, .. })
    ));
    assert_eq!(probe_budget.usage(Host)?.reserved_bytes, dense_base);

    // Warm an idle CSC cache on `probe_g` and set usable budget to `dense_base + full_ws_peak`
    // (which only fits once `Workspace` evicts the idle `csc_bytes` cache!).
    probe_budget.set_limit(
        Host,
        Some(((dense_base + csc_bytes.max(full_ws_peak) + 4096) * 5).div_ceil(4)),
    )?;
    let csc_handle = probe_g.as_csr()?.incoming_csc()?;
    drop(csc_handle);
    assert!(probe_g.as_csr()?.cached_incoming_csc().is_some());
    probe_budget.set_limit(Host, Some(((dense_base + full_ws_peak) * 5).div_ceil(4)))?;
    let recovered = probe_g.leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu)?;
    assert!(probe_g.as_csr()?.cached_incoming_csc().is_none());
    assert_eq!(recovered.labels.len(), dense_n);
    drop(recovered);
    assert_eq!(probe_budget.usage(Host)?.reserved_bytes, dense_base);
    drop(probe_g);
    assert_eq!(probe_budget.usage(Host)?.reserved_bytes, 0);

    // 3. Quality & structural invariants on weighted, parallel-edge, self-loop, isolated-node,
    //    and skewed hub+clique graphs across Leiden (Modularity & CPM) and Louvain.
    let empty_g = tg::import_edges(Some(0), &[], false)?;
    assert_eq!(empty_g.leiden(1.0)?.num_communities, 0);
    assert_eq!(empty_g.louvain(1.0)?.num_communities, 0);

    let iso_g = tg::import_edges(Some(16), &[], false)?;
    let iso_res = iso_g.leiden(1.0)?;
    assert_eq!(iso_res.num_communities, 16);
    assert_eq!(iso_res.modularity, 0.0);

    // Skewed graph: 4 weighted cliques (sizes 6, 8, 10, 12) + parallel edges + self-loops +
    // weak hub bridges + 5 isolated vertices.
    let clique_sizes = [6usize, 8, 10, 12];
    let mut skew_edges = Vec::new();
    let mut starts = Vec::new();
    let mut cur_v = 0u32;
    for &sz in &clique_sizes {
        starts.push(cur_v);
        for a in 0..sz as u32 {
            skew_edges.push((cur_v + a, cur_v + a, 2.5)); // self-loop
            for b in (a + 1)..sz as u32 {
                skew_edges.push((cur_v + a, cur_v + b, 3.0));
                if a == 0 && b == 1 {
                    skew_edges.push((cur_v + a, cur_v + b, 1.5)); // parallel edge
                }
            }
        }
        cur_v += sz as u32;
    }
    let hub_id = cur_v;
    cur_v += 1;
    // Hub connects weakly to one representative of each clique.
    for &st in &starts {
        skew_edges.push((hub_id, st, 0.1));
    }
    let total_skew_nodes = (cur_v as usize) + 5; // +5 isolated nodes
    let skew_g = tg::import_edges(Some(total_skew_nodes), &skew_edges, false)?;

    let louv = skew_g.louvain_on(1.0, Engine::Cpu)?;
    let leid_mod = skew_g.leiden_on(1.0, QualityObjective::Modularity, Engine::Cpu)?;
    let leid_cpm = skew_g.leiden_on(0.2, QualityObjective::Cpm, Engine::Cpu)?;

    let (q_louv, _) =
        oracle_modularity_and_cpm(total_skew_nodes, &skew_edges, false, &louv.labels, 1.0);
    let (q_leid, _) =
        oracle_modularity_and_cpm(total_skew_nodes, &skew_edges, false, &leid_mod.labels, 1.0);
    let (_, cpm_leid) = oracle_modularity_and_cpm(
        total_skew_nodes,
        &skew_edges,
        false,
        &leid_cpm.labels,
        0.2_f32 as f64,
    );
    assert!((louv.modularity - q_louv).abs() < 1e-10);
    assert!((leid_mod.modularity - q_leid).abs() < 1e-10);
    assert!((leid_cpm.modularity - cpm_leid).abs() < 1e-10);
    assert!(leid_mod.modularity > 0.55);

    // Each of the 4 cliques stays cohesive, and each of the 5 isolated nodes forms its own singleton.
    for (&st, &sz) in starts.iter().zip(&clique_sizes) {
        let c0 = leid_mod.labels[st as usize];
        for off in 1..sz {
            assert_eq!(leid_mod.labels[st as usize + off], c0);
        }
    }
    for iso in (cur_v as usize)..total_skew_nodes {
        let my_c = leid_mod.labels[iso];
        assert_eq!(
            leid_mod.labels.iter().filter(|&&c| c == my_c).count(),
            1,
            "isolated vertex {iso} must remain a singleton community"
        );
    }

    // Verify every Leiden community induces a connected component on the undirected simple projection.
    for c_id in 0..leid_mod.num_communities as u32 {
        let members: Vec<usize> = (0..total_skew_nodes)
            .filter(|&u| leid_mod.labels[u] == c_id)
            .collect();
        if members.len() <= 1 {
            continue;
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut q = vec![members[0]];
        seen.insert(members[0]);
        while let Some(u) = q.pop() {
            for &(a, b, w) in &skew_edges {
                if w <= 0.0 || a == b {
                    continue;
                }
                let nbr = if a as usize == u {
                    Some(b as usize)
                } else if b as usize == u {
                    Some(a as usize)
                } else {
                    None
                };
                if let Some(v) = nbr
                    && leid_mod.labels[v] == c_id
                    && seen.insert(v)
                {
                    q.push(v);
                }
            }
        }
        assert_eq!(
            seen.len(),
            members.len(),
            "Leiden community {c_id} must be internally connected"
        );
    }

    Ok(())
}
