//! Check physical execution as well as results. A child process isolates the
//! zero-byte limit from Rayon and parallel tests without mutating the test environment.
mod bfs_pages;
mod bfs_workspace;
mod context_window;
mod csc_workspace;
mod delta_versions;
mod edge_counts;
mod export_stream;
#[cfg(feature = "gpu")]
mod gpu_budget;
mod implicit_ppr_workspace;
mod learning;
mod mst_reference;
mod neighbor_reference;
mod pagerank_workspace;
mod revisions;
mod rules;
mod shared_topk;
mod shortest_paths;
mod spectral;
mod stream_topk;
mod wcc_workspace;

use std::fs;
use std::process::Command;
use tidegraph::{self as tg, Engine, Error, Result};

fn assert_statistics_reject_materialization(graph: &tg::Graph) -> Result<()> {
    let terms = vec![tg::ErgmTerm::Edges];
    let fit = tg::ErgmFitOpts::new(terms.clone(), tg::ErgmMethod::Mple);
    let simulate = tg::ErgmSimulateOpts::new(terms.clone(), vec![0.]);
    let gof = tg::ErgmGofOpts::new(terms, vec![0.]);
    let all = tg::encode_roaring(&(0..graph.num_nodes() as u32).collect::<Vec<_>>())?;
    for (name, result) in [
        (
            "ergm_fit",
            graph
                .ergm_fit_masked_on(fit.clone(), &all, Engine::Cpu)
                .map(|_| ()),
        ),
        (
            "ergm_gof",
            graph
                .ergm_gof_masked_on(gof.clone(), &all, Engine::Cpu)
                .map(|_| ()),
        ),
        (
            "ergm_fit",
            graph.ergm_fit_on(&fit, Engine::Auto).map(|_| ()),
        ),
        (
            "ergm_simulate",
            graph.ergm_simulate_on(&simulate, Engine::Cpu).map(|_| ()),
        ),
        ("ergm_gof", graph.ergm_gof_on(&gof, Engine::Cpu).map(|_| ())),
    ] {
        assert!(
            matches!(
                &result,Err(Error::BackendUnsupported{algorithm,reason,..})
                    if algorithm==name && reason.contains("TIDEGRAPH_MAX_MATERIALIZE_BYTES=0")
            ),
            "{name}: {result:?}"
        );
    }
    Ok(())
}

fn check_traversal_windows(dir: &std::path::Path, mesh: &Engine) -> Result<()> {
    // A hub has shortcuts to every vertex. A cheaper chain crosses block
    // boundaries on each step and fixes a unique topological order.
    let sequence: Vec<u32> = (0..67).map(|i| (i * 23) % 67).collect();
    let mut edges: Vec<_> = sequence.windows(2).map(|s| (s[0], s[1], 1.)).collect();
    edges.extend(sequence[2..].iter().map(|&v| (0, v, 100.)));
    let mut expected = vec![0f32; sequence.len()];
    for (step, &id) in sequence.iter().enumerate() {
        expected[id as usize] = step as f32;
    }
    for cycle in [false, true] {
        if cycle {
            edges.push((sequence[66], 0, 1.));
        }
        let mem = tg::import_edges(Some(sequence.len()), &edges, true)?;
        let root = dir.join(if cycle { "cycle" } else { "dag" });
        mem.export_graphar(&root, 11)?;
        let ipc = root.join("snapshot");
        mem.export_ipc(&ipc)?;
        assert_eq!(mem.sssp_on(0, 0., mesh.clone())?, expected);
        for graph in [
            mem,
            tg::import_graphar(&root, tg::LoadMode::Lazy)?,
            tg::import_ipc(&ipc, 8, tg::LoadMode::Lazy)?,
        ] {
            assert_eq!(graph.sssp_on(0, 0., Engine::Cpu)?, expected);
            if cycle {
                assert!(matches!(
                    graph.toposort_on(Engine::Cpu),
                    Err(Error::InvalidArgument(_))
                ));
            } else {
                assert_eq!(graph.toposort_on(Engine::Cpu)?, sequence);
            }
            for unsupported in [Engine::Gpu, mesh.clone()] {
                assert!(matches!(
                    graph.toposort_on(unsupported),
                    Err(Error::BackendUnsupported { .. } | Error::BackendNotAvailable { .. })
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn disk_execution_without_implicit_csr() -> Result<()> {
    if std::env::var_os("TG_DISK_PARITY_CHILD").is_none() {
        let result = Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                "disk_execution_without_implicit_csr",
                "--nocapture",
            ])
            .env("TG_DISK_PARITY_CHILD", "1")
            .env("TIDEGRAPH_MAX_MATERIALIZE_BYTES", "0")
            .status()?;
        assert!(result.success());
        return Ok(());
    }
    let dir = std::env::temp_dir().join(format!("tg_disk_parity_{}", std::process::id()));
    fs::create_dir_all(&dir)?;
    let _cluster = tg::register_inproc_cluster(3, Some("disk_mesh"))?;
    let mesh = Engine::named("disk_mesh");
    check_traversal_windows(&dir, &mesh)?;
    neighbor_reference::check(&dir, &mesh)?;
    learning::sample_files(&dir)?;
    rules::temporal_rules(&dir)?;
    for directed in [false, true] {
        // Deterministic power-law graph with a super-hub, isolated vertex,
        // disconnected component, equal costs and a partial final partition.
        let n = 37;
        let mut edges = Vec::new();
        for v in 1u32..34 {
            edges.push(((v & (v - 1)) / 2, v, 1.0));
            if v > 1 {
                edges.push((v - 1, v, (v % 3 + 1) as f32));
            }
            if v > 2 && v % 2 == 0 {
                edges.push((0, v, 2.0));
            }
        }
        edges.push((34, 35, -1.0));
        edges.sort_by_key(|&(u, v, _)| (u, v));
        edges.dedup_by_key(|e| (e.0, e.1));
        let mem = tg::import_edges(Some(n), &edges, directed)?;
        let root = dir.join(if directed { "directed" } else { "symmetric" });
        mem.export_graphar(&root, 11)?;
        let prefix = root.join("snapshot");
        mem.export_ipc(&prefix)?;
        let graphar = tg::import_graphar(&root, tg::LoadMode::Lazy)?;
        let ipc = tg::import_ipc(&prefix, 9, tg::LoadMode::Lazy)?;
        for disk in [&ipc, &graphar] {
            assert_eq!(disk.is_directed(), directed);
            assert_statistics_reject_materialization(disk)?;
            // The negative edge in the disconnected component invalidates
            // Dijkstra even when no relaxation reaches its source.
            for source in [0, 34] {
                assert!(matches!(
                    disk.sssp_on(source, 0., Engine::Cpu),
                    Err(Error::InvalidArgument(_))
                ));
            }
            let kruskal = tg::MstOptions {
                algorithm: Some(tg::MstAlgorithm::Kruskal),
                engine: Some(Engine::Auto),
            };
            // Even with no available memory the conversion ceiling wins first.
            // Neither explaining nor rejecting the call may mutate the cache or quota.
            let budget = tg::ResourceBudget::new("zero", [(tg::Resource::Host, 0)]);
            let planner = tg::ExecutionPlanner::new(budget.clone());
            let usage = budget.usage(tg::Resource::Host)?;
            let before = tg::ExecutionWork::current();
            let plan = planner.explain_mst(disk, kruskal.clone())?;
            let conversion = plan
                .conversion
                .ok_or_else(|| Error::Internal("missing conversion plan".into()))?;
            assert_eq!(plan.access, tg::MstAccess::Materialize);
            assert_eq!(plan.binding.kernel, "mst_kruskal_cpu_rayon");
            assert_eq!(plan.requested_algorithm, Some(tg::MstAlgorithm::Kruskal));
            assert_eq!(conversion.required_bytes, 12 * n + 8 + 8 * disk.num_edges());
            assert_eq!(conversion.limit_bytes, Some(0));
            assert_eq!(conversion.rejection, Some("exceeds_materialization_limit"));
            assert!(plan.to_json()?.contains("exceeds_materialization_limit"));
            assert_eq!(before.since(), tg::ExecutionWork::default());
            assert!(matches!(
                planner.run_mst(disk, kruskal.clone()),
                Err(Error::BackendUnsupported { reason, .. })
                    if reason.contains("TIDEGRAPH_MAX_MATERIALIZE_BYTES=0")
                       && reason.contains(&conversion.required_bytes.to_string())
            ));
            assert!(matches!(
                disk.mst_with(kruskal),
                Err(Error::BackendUnsupported { .. })
            ));
            assert_eq!(before.since(), tg::ExecutionWork::default());
            assert_eq!(usage, budget.usage(tg::Resource::Host)?);
            let opts = tg::MstOptions {
                algorithm: Some(tg::MstAlgorithm::Boruvka),
                engine: Some(Engine::Cpu),
            };
            let plan = disk.explain_mst(opts.clone())?;
            assert_eq!(plan.conversion, None);
            assert_eq!(before.since(), tg::ExecutionWork::default());
            let result = disk.mst_with(opts.clone())?;
            assert_eq!(plan.requested_algorithm, Some(plan.algorithm));
            assert_eq!(plan.algorithm, result.execution.actual_algorithm);
            assert_eq!(plan.binding.kernel, "mst_boruvka_ooc_stream");
            assert_eq!(result.execution.actual_kernel, plan.binding.kernel);
            assert_eq!(
                result.execution.work,
                tg::ExecutionWork {
                    kernel_calls: 1,
                    cpu_kernel_calls: 1,
                    ..Default::default()
                }
            );
            let reject_gpu = tg::ExecutionWork::current();
            assert!(matches!(
                disk.mst_with(tg::MstOptions {
                    engine: Some(Engine::Gpu),
                    ..opts
                }),
                Err(Error::BackendUnsupported { .. } | Error::BackendNotAvailable { .. })
            ));
            assert_eq!(reject_gpu.since(), tg::ExecutionWork::default());
            assert_eq!(disk.degrees()?, mem.degrees()?);
            assert_eq!(&*result, &*mem.mst_on(Engine::Cpu)?);
            drop(result);
            assert_eq!(disk.bfs_on(0, Engine::Cpu)?, mem.bfs_on(0, Engine::Cpu)?);
            assert_eq!(
                disk.degree_centrality_on(true, Engine::Cpu)?,
                mem.degree_centrality_on(true, Engine::Cpu)?
            );
            assert_eq!(
                disk.degree_centrality_on(true, mesh.clone())?,
                mem.degree_centrality_on(true, Engine::Cpu)?
            );
            for k in [Some(4), None] {
                let check = |a: &[f32], b: &[f32]| {
                    assert_eq!(a.len(), b.len());
                    for (&x, &y) in a.iter().zip(b) {
                        assert!((x - y).abs() < 1e-5, "{x} != {y}");
                    }
                };
                check(
                    &disk.betweenness_centrality_on(k, true, Engine::Cpu)?,
                    &mem.betweenness_centrality_on(k, true, Engine::Cpu)?,
                );
                check(
                    &disk.closeness_centrality_on(k, Engine::Cpu)?,
                    &mem.closeness_centrality_on(k, Engine::Cpu)?,
                );
                check(
                    &disk.harmonic_centrality_on(k, Engine::Cpu)?,
                    &mem.harmonic_centrality_on(k, Engine::Cpu)?,
                );
            }
            let expected = mem.triangles_on(Engine::Cpu)?;
            assert!(expected.total_triangles > 0);
            for engine in [Engine::Cpu, mesh.clone()]
                .into_iter()
                .chain(tg::has_wgpu_backend().then_some(Engine::GpuWgpu))
            {
                let start = tg::ExecutionWork::current();
                let actual = disk.triangles_on(engine.clone())?;
                assert_eq!(actual.per_node_triangles, expected.per_node_triangles);
                assert_eq!(actual.total_triangles, expected.total_triangles);
                assert_eq!(actual.local_clustering, expected.local_clustering);
                assert_eq!(actual.average_clustering, expected.average_clustering);
                assert_eq!(actual.transitivity, expected.transitivity);
                assert_eq!(
                    disk.clustering_coefficient_on(engine.clone())?,
                    expected.local_clustering
                );
                let work = start.since();
                assert_eq!(work.full_materializations, 0);
                if engine == Engine::GpuWgpu {
                    assert_eq!(
                        (
                            work.full_transposes,
                            work.full_csc_builds,
                            work.cpu_kernel_calls
                        ),
                        (0, 0, 0)
                    );
                    assert!(work.gpu_upload_bytes > 0);
                    assert!(!disk.has_gpu_cache());
                }
            }
            assert!(matches!(
                disk.mst_on(Engine::Gpu),
                Err(Error::BackendUnsupported { .. })
            ));
            assert!(matches!(
                disk.mst_on(mesh.clone()),
                Err(Error::BackendUnsupported { .. })
            ));
            assert!(
                matches!(disk.scc_on(Engine::Auto), Err(Error::BackendUnsupported{algorithm,reason,..}) if algorithm=="scc" && reason.contains("TIDEGRAPH_MAX_MATERIALIZE_BYTES=0"))
            );
        }
        assert_eq!(
            tg::import_graphar(&root, tg::LoadMode::Full)?.num_edges(),
            mem.num_edges()
        );
        assert_eq!(
            tg::import_ipc(&prefix, tg::DEFAULT_IPC_CHUNK_NODES, tg::LoadMode::Full)?.num_edges(),
            mem.num_edges()
        );
        drop(ipc);
        fs::remove_file(prefix.with_extension("edges.arrow"))?;
        let index_only = tg::import_ipc(&prefix, 3, tg::LoadMode::Lazy)?;
        assert_eq!(index_only.degrees()?, mem.degrees()?);
        assert_eq!(index_only.degree(0)?, mem.degree(0)?);
        assert!(matches!(
            index_only.scc_on(Engine::Cpu),
            Err(Error::BackendUnsupported { .. })
        ));
        assert_statistics_reject_materialization(&index_only)?;
        assert!(index_only.neighbors(0).is_err());
    }
    fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn malformed_indptr_returns_errors() {
    for indptr in [vec![0, 5, 1], vec![1, 1, 1], vec![0, -1, 1]] {
        assert!(matches!(
            tg::import_csr(2, indptr, vec![0], vec![1.]),
            Err(Error::InvalidArgument(_))
        ));
    }
}

#[test]
fn clone_mutations_publish_separate_cache_namespaces() -> Result<()> {
    use std::sync::Arc;
    use tidegraph::Graph;
    let count = |graph: &Graph| {
        graph
            .backend_cache()
            .get_or_try_init::<usize, _>(|| Ok(Arc::new(graph.as_csr()?.num_edges())))
    };
    for edited_first in [true, false] {
        let original = tidegraph::import_edges(Some(3), &[(0, 1, 1.0)], true)?;
        let pinned = original.shared_csr()?;
        let mut copy = original.clone();
        let handle = count(&original)?;
        assert!(Arc::ptr_eq(&handle, &count(&copy)?));
        copy.add_edges(&[(1, 2, 1.0)])?;
        if edited_first {
            assert_eq!(*count(&copy)?, 2);
        }
        assert_eq!(*count(&original)?, 1);
        assert_eq!(*count(&copy)?, 2);
        assert!(Arc::ptr_eq(&count(&original)?, &handle));
        assert!(!Arc::ptr_eq(&count(&original)?, &count(&copy)?));
        let mut sibling = original.clone();
        sibling.remove_edges(&[(0, 1)])?;
        assert_eq!(*count(&sibling)?, 0);
        assert_eq!(*count(&copy)?, 2);
        assert_eq!(pinned.indices, vec![1]);
    }
    Ok(())
}

#[test]
fn invalid_batch_does_not_modify_graph_or_cached_snapshot() -> Result<()> {
    let mut graph = tidegraph::import_edges(Some(3), &[(0, 1, 1.0)], true)?;
    let check = |g: &tidegraph::Graph| -> Result<()> {
        assert_eq!(g.pending_delta_edges(), 0);
        assert_eq!(g.as_indices()?, &[1]);
        Ok(())
    };
    assert!(graph.set_node_types(&[(1, 3), (u32::MAX, 4)]).is_err());
    assert_eq!(graph.node_type(1)?, 0);
    assert_eq!(graph.num_nodes(), 3);
    assert!(graph.add_edges(&[(1, 2, 2.), (2, 0, f32::NAN)]).is_err());
    check(&graph)?;
    assert!(
        graph
            .add_temporal_edges(&[(1, 2, 2., 41), (2, 0, f32::INFINITY, 42)])
            .is_err()
    );
    check(&graph)?;
    assert!(
        graph
            .add_typed_edges(&[(1, 2, 2., 1, 100), (2, 0, f32::NAN, 1, 101)])
            .is_err()
    );
    check(&graph)
}

#[test]
fn explicit_gpu_respects_snapshot_and_device() -> Result<()> {
    let graph = tg::import_edges(Some(3), &[(0, 1, 1.)], true)?;
    let mut edited = graph.clone();
    edited.add_edges(&[(1, 2, 1.)])?;
    assert!(matches!(
        graph.bfs_on(0, Engine::GpuCuda),
        Err(Error::BackendUnsupported { .. })
    ));
    if tg::has_gpu_backend() {
        // Two indptr arrays, five edge columns, two empty hub lists (one word each).
        // The second visit to each snapshot must avoid uploading the graph.
        for (g, bytes) in [(&graph, 60), (&edited, 80), (&graph, 0), (&edited, 0)] {
            let start = tg::ExecutionWork::current();
            let result = g.bfs_on(0, Engine::GpuWgpu)?;
            let work = start.since();
            assert_eq!(work.gpu_upload_bytes, bytes);
            assert_eq!(work.backend_cache_writes, u64::from(bytes > 0));
            assert_eq!(result, g.bfs_on(0, Engine::Cpu)?);
            assert!(g.has_gpu_cache());
        }
        eprintln!("physical wgpu BFS checked on both snapshots");
    } else {
        assert!(matches!(
            edited.bfs_on(0, Engine::GpuWgpu),
            Err(Error::BackendNotAvailable { .. } | Error::BackendUnsupported { .. })
        ));
        eprintln!("no physical GPU detected, checked explicit errors only");
    }
    Ok(())
}

#[test]
fn undirected_pull_reuses_csr_across_two_hubs() -> Result<()> {
    // Two wide layers force Pull twice. The disconnected vertex must remain unreachable.
    let mut edges = Vec::with_capacity(2048);
    for v in 1..=512 {
        edges.push((0, v, 1.));
        edges.push((v, 513, 1.));
        edges.push((513, 513 + v, 1.));
    }
    let g = tg::import_edges(Some(1027), &edges, false)?;
    let before = g.as_csr()?.estimated_heap_bytes();
    let expected: Vec<_> = (0..1027)
        .map(|v| match v {
            0 => 0,
            1..=512 => 1,
            513 => 2,
            514..=1025 => 3,
            _ => u32::MAX,
        })
        .collect();
    for _ in 0..2 {
        assert_eq!(g.bfs_on(0, Engine::Cpu)?, expected);
        assert_eq!(g.as_csr()?.estimated_heap_bytes(), before);
    }
    if tg::has_gpu_backend() {
        assert_eq!(g.bfs_on(0, Engine::GpuWgpu)?, expected);
    }
    Ok(())
}
