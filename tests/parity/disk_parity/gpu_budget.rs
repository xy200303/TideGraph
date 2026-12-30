//! Exercise the real cache and real readback with a small injected device quota.
use tidegraph::{
    self as tg, CsrGraph, Engine, Error, ExecutionWork, Graph,
    Resource::{Device, Host},
    ResourceBudget, Result,
};

#[test]
fn gpu_quota_separates_upload_and_execution() -> Result<()> {
    if !tg::has_gpu_backend() {
        eprintln!("no physical adapter, GPU quota case not run");
        return Ok(());
    }
    let budget = ResourceBudget::new("worker-7", [(Host, 1 << 20)]);
    let csr = CsrGraph::from_edges(Some(3), &[(0, 1, 1.)], true)?;
    let base = csr.estimated_heap_bytes();
    let graph = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let expected = graph.bfs_on(0, Engine::Cpu)?;
    let fail = |algorithm: &str, available: &str, upload: u64| -> Result<()> {
        let before = ExecutionWork::current();
        let result = graph.bfs_on(0, Engine::GpuWgpu);
        let work = before.since();
        let Err(Error::BackendUnsupported {
            backend,
            algorithm: actual,
            reason,
        }) = result
        else {
            panic!("unexpected GPU result {result:?}");
        };
        assert_eq!(backend, "wgpu");
        assert_eq!(actual, algorithm);
        assert!(
            reason.contains("worker-7")
                && reason.contains("Device(0)")
                && reason.contains(available),
            "{reason}"
        );
        assert_eq!(work.gpu_upload_bytes, upload);
        assert_eq!(work.backend_cache_writes, u64::from(upload > 0));
        Ok(())
    };
    // Two indptr, five edge words and two dummy hub slots need 60 bytes.
    fail("upload_csr", "None", 0)?;
    budget.set_limit(Device(0), Some(74))?;
    fail("upload_csr", "Some(59)", 0)?;
    assert!(!graph.has_gpu_cache());
    assert_eq!(budget.usage(Device(0))?.reserved_bytes, 0);
    // 75 raw admits exactly 60. The two distance buffers, flags and
    // parameter block need another 48 at the step's peak.
    budget.set_limit(Device(0), Some(75))?;
    fail("bfs", "Some(0)", 60)?;
    assert!(graph.has_gpu_cache());
    assert_eq!(budget.usage(Device(0))?.reserved_bytes, 60);
    let cached_host = budget.usage(Host)?.reserved_bytes;
    budget.set_limit(Device(0), Some(134))?;
    fail("bfs", "Some(47)", 0)?;
    budget.set_limit(Device(0), Some(135))?;
    for _ in 0..2 {
        let before = ExecutionWork::current();
        assert_eq!(graph.bfs_on(0, Engine::GpuWgpu)?, expected);
        assert_eq!(before.since().gpu_upload_bytes, 0);
        assert_eq!(budget.usage(Device(0))?.reserved_bytes, 60);
        assert_eq!(budget.usage(Device(0))?.peak_bytes, 108);
        assert_eq!(budget.usage(Host)?.reserved_bytes, cached_host);
    }
    // Same cached graph for every operator. Rejected calls must also
    // release the host result quota that ranking methods reserve first.
    let run = |op| -> Result<()> {
        let gpu = Engine::GpuWgpu;
        match op {
            "wcc" => drop(graph.wcc_on(gpu)?),
            "sssp" => drop(graph.sssp_on(0, 0.5, gpu)?),
            "pagerank" => drop(graph.pagerank_on(0.85, 2, 0., gpu)?),
            "ppr" => drop(graph.ppr_on(&[0], 0.85, 2, 0., gpu)?),
            "hits" => drop(graph.hits_on(2, 0., gpu)?),
            "katz" => drop(graph.katz_centrality_on(0.05, 1., 2, 0., gpu)?),
            "eigenvector" => drop(graph.eigenvector_centrality_on(2, 0., gpu)?),
            _ => unreachable!(),
        }
        Ok(())
    };
    for (op, required) in [
        ("wcc", 44_usize),
        ("sssp", 56),
        ("pagerank", 92),
        ("hits", 108),
        ("eigenvector", 84),
        ("katz", 84),
        ("ppr", 100),
    ] {
        let start = ExecutionWork::current();
        let raw = ((60 + required) * 5).div_ceil(4);
        budget.set_limit(Device(0), Some(raw - 1))?;
        let denial = run(op);
        assert!(
            matches!(&denial, Err(Error::BackendUnsupported { algorithm, reason, .. })
            if algorithm == op && reason.contains(&format!("Some({})", required - 1))),
            "{op}: {denial:?}"
        );
        assert_eq!(budget.usage(Host)?.reserved_bytes, cached_host);
        assert_eq!(budget.usage(Device(0))?.reserved_bytes, 60);
        budget.set_limit(Device(0), Some(raw))?;
        run(op)?;
        assert_eq!(start.since().gpu_upload_bytes, 0);
        assert_eq!(budget.usage(Host)?.reserved_bytes, cached_host);
        assert_eq!(budget.usage(Device(0))?.reserved_bytes, 60);
    }
    graph.clear_gpu_cache();
    assert_eq!(budget.usage(Device(0))?.reserved_bytes, 0);
    drop(graph);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 3 * size_of::<u32>());
    drop(expected);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    eprintln!("physical wgpu verified 60-byte cache and 48-byte BFS workspace");
    Ok(())
}

#[test]
fn disk_wcc_charges_the_actual_chunk_and_output_at_disjoint_peaks() -> Result<()> {
    if !tg::has_gpu_backend() {
        eprintln!("no physical adapter, disk WCC quota case not run");
        return Ok(());
    }
    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("wcc");
    tg::import_edges(Some(3), &[(1, 0, 1.)], true)?.export_ipc(&prefix)?;
    let budget = ResourceBudget::new("wcc-worker", [(Host, 1 << 23)]);
    let graph = tg::ExecutionPlanner::new(budget.clone()).import(
        tg::GraphSource::Catalog(tg_core::CatalogSource::Ipc {
            prefix: &prefix,
            chunk_nodes: 2,
        }),
        tg::LoadMode::Lazy,
        &Default::default(),
    )?;
    let base = budget.usage(Host)?.reserved_bytes;
    // Readback: 3 parents, 3 outputs, 4 uniform words and one mapped flag.
    // Hook: 3 parents, 2 flags, two 4-word uniforms, 3 indptr, 1 index.
    for raw in [54, 84] {
        budget.set_limit(Device(0), Some(raw))?;
        let failed = graph.wcc_on(Engine::GpuWgpu);
        assert!(
            matches!(failed, Err(Error::BackendUnsupported {ref backend,ref algorithm,..})
            if backend=="wgpu" && algorithm=="wcc"),
            "{failed:?}"
        );
        assert_eq!(budget.usage(Host)?.reserved_bytes, base);
        assert_eq!(budget.usage(Device(0))?.reserved_bytes, 0);
    }
    budget.set_limit(Device(0), Some(85))?;
    let result = graph.wcc_on(Engine::GpuWgpu)?;
    assert_eq!(result, [0, 0, 1]);
    assert_eq!(budget.usage(Device(0))?.peak_bytes, 68);
    assert_eq!(budget.usage(Device(0))?.reserved_bytes, 0);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base + 12);
    drop(result);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    drop(graph);
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn disk_sssp_counts_weights_and_releases_failed_uploads() -> Result<()> {
    if !tg::has_wgpu_backend() {
        eprintln!("no physical adapter, disk SSSP quota case not run");
        return Ok(());
    }
    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("distance");
    tg::import_edges(Some(3), &[(1, 0, 2.)], true)?.export_ipc(&prefix)?;
    let budget = ResourceBudget::new("distance-worker", [(Host, 1 << 23)]);
    let graph = tg::ExecutionPlanner::new(budget.clone()).import(
        tg::GraphSource::Catalog(tg_core::CatalogSource::Ipc {
            prefix: &prefix,
            chunk_nodes: 2,
        }),
        tg::LoadMode::Lazy,
        &Default::default(),
    )?;
    let base = budget.usage(Host)?.reserved_bytes;
    // Readback needs 28 bytes. A step needs 3 distances, 2 flags,
    // 4 parameter words, 3 pointers, one neighbor and one weight (56 B).
    for raw in [34, 69] {
        budget.set_limit(Device(0), Some(raw))?;
        let result = graph.sssp_on(1, 1., Engine::GpuWgpu);
        assert!(
            matches!(result,Err(Error::BackendUnsupported{ref backend,ref algorithm,..}) if backend=="wgpu" && algorithm=="sssp"),
            "{result:?}"
        );
        assert_eq!(budget.usage(Host)?.reserved_bytes, base);
        assert_eq!(budget.usage(Device(0))?.reserved_bytes, 0);
    }
    budget.set_limit(Device(0), Some(70))?;
    assert_eq!(
        graph.sssp_on(1, 1., Engine::GpuWgpu)?,
        [2., 0., f32::INFINITY]
    );
    assert_eq!(budget.usage(Device(0))?.peak_bytes, 56);
    assert_eq!(budget.usage(Device(0))?.reserved_bytes, 0);
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    drop(graph);
    std::fs::remove_dir_all(root)?;
    Ok(())
}

fn neighborhood() -> Vec<(u32, u32, f32)> {
    let mut edges = vec![(0, 0, 2.), (2, 2, 1.)];
    for v in 1..72 {
        edges.extend([(0, v, 5.), (v, 0, 3.), (0, v, 2.)]);
    }
    edges
}

#[test]
fn neighbor_tiles_fit_one_row_or_reject_without_fallback() -> Result<()> {
    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("neighbors");
    let edges = neighborhood();
    let n = 73;
    let reference = super::neighbor_reference::labels(n, &edges, true, 1);
    tg::import_edges(Some(n), &edges, true)?.export_ipc(&prefix)?;
    let budget = ResourceBudget::new(
        "single-row",
        [(Host, 1 << 23), (tg::Resource::Scratch(0), 1 << 23)],
    );
    let g = tg::ExecutionPlanner::new(budget.clone()).import(
        tg::GraphSource::Catalog(tg_core::CatalogSource::Ipc {
            prefix: &prefix,
            chunk_nodes: 13,
        }),
        tg::LoadMode::Lazy,
        &Default::default(),
    )?;
    let base = budget.usage(Host)?.reserved_bytes;
    if !tg::has_wgpu_backend() {
        assert!(matches!(
            g.k_core_on(Engine::GpuWgpu),
            Err(Error::BackendNotAvailable { .. })
        ));
        assert!(matches!(
            g.lpa_on(1, Engine::GpuWgpu),
            Err(Error::BackendNotAvailable { .. })
        ));
        drop(g);
        std::fs::remove_dir_all(root)?;
        return Ok(());
    }
    // Pointers, two state columns, result plus counter, params and changed:
    // 4*rows+7 words. One word per simple neighbor, four per weighted vote.
    for (op, required) in [("k_core", 4 * (11 + 71)), ("lpa", 4 * (11 + 4 * 72))] {
        let raw = required * 5 / 4;
        budget.set_limit(Device(0), Some(raw - 1))?;
        let start = ExecutionWork::current();
        let err = if op == "lpa" {
            g.lpa_on(1, Engine::GpuWgpu).map(drop)
        } else {
            g.k_core_on(Engine::GpuWgpu).map(drop)
        };
        assert!(
            matches!(&err,Err(Error::BackendUnsupported{algorithm,backend,reason})
            if algorithm==op&&backend=="wgpu"&&reason.contains(&format!("Some({})",required-1))),
            "{err:?}"
        );
        let work = start.since();
        assert_eq!(
            (
                work.gpu_upload_bytes,
                work.full_materializations,
                work.cpu_kernel_calls
            ),
            (0, 0, 0)
        );
        assert_eq!(budget.usage(Host)?.reserved_bytes, base);
        assert_eq!(budget.usage(tg::Resource::Scratch(0))?.reserved_bytes, 0);
        assert_eq!(budget.usage(Device(0))?.reserved_bytes, 0);
        budget.set_limit(Device(0), Some(raw))?;
        let start = ExecutionWork::current();
        let adjacency_bytes = if op == "lpa" {
            let result = g.lpa_on(1, Engine::GpuWgpu)?;
            assert_eq!(result.labels, reference.0);
            assert!((result.modularity - reference.1).abs() < 1e-8);
            4 * (2 * n + 2 * 144)
        } else {
            let result = g.k_core_on(Engine::GpuWgpu)?;
            assert!(result[..72].iter().all(|&v| v == 1));
            assert_eq!(result[72], 0);
            2 * 4 * (2 * n + 142)
        };
        let work = start.since();
        assert_eq!(work.gpu_upload_bytes, adjacency_bytes as u64);
        assert_eq!((work.full_materializations, work.cpu_kernel_calls), (0, 0));
        assert_eq!(budget.usage(Device(0))?.peak_bytes, required);
        assert_eq!(budget.usage(Device(0))?.reserved_bytes, 0);
        assert_eq!(budget.usage(Host)?.reserved_bytes, base);
        assert_eq!(budget.usage(tg::Resource::Scratch(0))?.reserved_bytes, 0);
        assert!(!g.has_gpu_cache());
        eprintln!(
            "physical wgpu {op}: {n} rows, {required} device bytes, {adjacency_bytes} adjacency bytes"
        );
    }
    drop(g);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn resident_projection_cache_preserves_only_requested_columns() -> Result<()> {
    if !tg::has_wgpu_backend() {
        return Ok(());
    }
    let budget = ResourceBudget::new(
        "resident-neighbors",
        [(Host, 1 << 23), (Device(0), 1 << 20)],
    );
    let g = CsrGraph::from_edges(Some(73), &neighborhood(), true)?;
    let bytes = g.estimated_heap_bytes();
    let g = Graph::from_csr(g.retain_import_quota(budget.reserve(&[(Host, bytes)])?)?);
    let start = ExecutionWork::current();
    let cores = g.k_core_on(Engine::GpuWgpu)?;
    let simple_bytes = 4 * (74 + 142);
    assert_eq!(start.since().gpu_upload_bytes, simple_bytes as u64);
    assert_eq!(budget.usage(Device(0))?.reserved_bytes, simple_bytes);
    let start = ExecutionWork::current();
    let labels = g.lpa_on(3, Engine::GpuWgpu)?;
    let voting_bytes = 4 * (74 + 2 * 144);
    assert_eq!(start.since().gpu_upload_bytes, voting_bytes as u64);
    assert_eq!(
        budget.usage(Device(0))?.reserved_bytes,
        simple_bytes + voting_bytes
    );
    let start = ExecutionWork::current();
    assert_eq!(g.triangles_on(Engine::GpuWgpu)?.total_triangles, 0);
    let dag_bytes = 4 * (74 + 2 * 71);
    assert_eq!(start.since().gpu_upload_bytes, dag_bytes as u64);
    assert_eq!(
        budget.usage(Device(0))?.reserved_bytes,
        simple_bytes + voting_bytes + dag_bytes
    );
    let start = ExecutionWork::current();
    assert_eq!(g.triangles_on(Engine::GpuWgpu)?.total_triangles, 0);
    assert_eq!(g.k_core_on(Engine::GpuWgpu)?, cores);
    assert_eq!(g.lpa_on(3, Engine::GpuWgpu)?.labels, labels.labels);
    assert_eq!(start.since().gpu_upload_bytes, 0);
    g.clear_gpu_cache();
    assert!(!g.has_gpu_cache());
    assert_eq!(budget.usage(Device(0))?.reserved_bytes, 0);
    drop(g);
    assert_eq!(
        budget.usage(Host)?.reserved_bytes,
        2 * 73 * size_of::<u32>()
    );
    drop(cores);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 73 * size_of::<u32>());
    drop(labels);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    Ok(())
}

#[test]
fn triangle_batches_reuse_rows_and_fit_one_pair() -> Result<()> {
    if !tg::has_wgpu_backend() {
        return Ok(());
    }
    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("triangles");
    let ids = [0, 2, 5, 11, 72];
    let n = 74;
    let mut edges = vec![(2, 2, 7.), (0, 5, 4.), (5, 0, 3.)];
    for (i, &u) in ids.iter().enumerate() {
        for &v in &ids[i + 1..] {
            edges.push((v, u, 1.));
        }
    }
    let reference = super::neighbor_reference::triangles(n, &edges);
    tg::import_edges(Some(n), &edges, true)?.export_ipc(&prefix)?;
    let budget = ResourceBudget::new(
        "triangle-tiles",
        [(Host, 1 << 23), (tg::Resource::Scratch(0), 1 << 23)],
    );
    let g = tg::ExecutionPlanner::new(budget.clone()).import(
        tg::GraphSource::Catalog(tg_core::CatalogSource::Ipc {
            prefix: &prefix,
            chunk_nodes: 3,
        }),
        tg::LoadMode::Lazy,
        &Default::default(),
    )?;
    let base = budget.usage(Host)?.reserved_bytes;
    // Two forward rows bounded by degree 4, one pair, readback and uniforms.
    let min_bytes = 4 * (3 * 8 + 6 + 4);
    budget.set_limit(Device(0), Some(min_bytes * 5 / 4 - 1))?;
    let start = ExecutionWork::current();
    assert!(
        matches!(g.triangles_on(Engine::GpuWgpu),Err(Error::BackendUnsupported{algorithm,..}) if algorithm=="triangles")
    );
    let work = start.since();
    assert_eq!(
        (
            work.full_materializations,
            work.gpu_upload_bytes,
            work.cpu_kernel_calls
        ),
        (0, 0, 0)
    );
    assert_eq!(budget.usage(Host)?.reserved_bytes, base);
    assert_eq!(budget.usage(tg::Resource::Scratch(0))?.reserved_bytes, 0);
    // Six productive edges of K5. Each row is uploaded once in a wide
    // batch. At one pair per batch each of the four rows is read three times.
    for (bytes, entries) in [(min_bytes, 30), (4 * (3 * 10 + 6 * 10 + 4), 10)] {
        budget.set_limit(Device(0), Some(bytes * 5 / 4))?;
        let start = ExecutionWork::current();
        let tri = g.triangles_on(Engine::GpuWgpu)?;
        let work = start.since();
        assert_eq!(tri.total_triangles, 10);
        assert_eq!(tri.per_node_triangles, reference.0);
        assert_eq!(tri.local_clustering, reference.1);
        assert_eq!(budget.usage(Host)?.reserved_bytes, base + n * 12);
        drop(tri.per_node_triangles);
        assert_eq!(budget.usage(Host)?.reserved_bytes, base + n * 4);
        drop(tri.local_clustering);
        assert_eq!(work.gpu_upload_bytes, 4 * (6 * 4 + entries));
        assert_eq!(
            (
                work.full_materializations,
                work.full_transposes,
                work.cpu_kernel_calls
            ),
            (0, 0, 0)
        );
        assert_eq!(budget.usage(Device(0))?.peak_bytes, bytes);
        assert_eq!(budget.usage(Device(0))?.reserved_bytes, 0);
        assert_eq!(budget.usage(Host)?.reserved_bytes, base);
        assert_eq!(budget.usage(tg::Resource::Scratch(0))?.reserved_bytes, 0);
        eprintln!(
            "physical wgpu triangles: {bytes} device bytes, {} adjacency bytes",
            work.gpu_upload_bytes
        );
    }
    drop(g);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn k_core_gpu_resident_and_stream_do_not_double_reserve_host_output() -> Result<()> {
    let n = 1024usize;
    let edges: Vec<_> = (1..n as u32).map(|i| (i - 1, i, 1.0)).collect();

    // Explicit CUDA must always fail fast without CPU fallback.
    let probe = tg::import_edges(Some(n), &edges, false)?;
    assert!(matches!(
        probe.k_core_on(Engine::GpuCuda),
        Err(Error::BackendUnsupported { .. })
    ));

    if !tg::has_wgpu_backend() {
        assert!(matches!(
            probe.k_core_on(Engine::GpuWgpu),
            Err(Error::BackendNotAvailable { .. })
        ));
        eprintln!("no physical wgpu adapter, GPU K-core host output ownership check not run");
        return Ok(());
    }

    // 1. Resident GPU path: warm topology cache once, then measure the exact per-run Host peak
    // via direct plugin call (`owner.k_core`) and verify `Graph::k_core_on(Engine::GpuWgpu)`
    // admits at that exact single-output budget and rejects at 1 byte less.
    let csr = CsrGraph::from_edges(Some(n), &edges, false)?;
    let base = csr.estimated_heap_bytes();
    let budget = ResourceBudget::new(
        "kcore_gpu_resident_host",
        [(Host, 8 << 20), (Device(0), 8 << 20)],
    );
    let g = Graph::from_csr(csr.retain_import_quota(budget.reserve(&[(Host, base)])?)?);
    let warm = g.k_core_on(Engine::GpuWgpu)?;
    assert_eq!(warm.len(), n);
    assert!(warm.iter().all(|&c| c == 1));
    drop(warm);
    assert!(g.has_gpu_cache());

    // Cached Layout retains `degrees` (`4 * n` Host bytes), plus `cached_device` when the physical
    // adapter uses unified host memory (`shared_memory == true`). Each steady-state run reserves
    // one output column (`4 * n` Host bytes) plus per-invocation readback or shared device buffers.
    let cached_host = budget.usage(Host)?.reserved_bytes;
    let cached_device = budget.usage(Device(0))?.reserved_bytes;
    let shared_memory = cached_host == base + 4 * n + cached_device;
    let run_workspace_host = if shared_memory {
        4 * (n + n + (n + 1) + 1 + 4)
    } else {
        4 * (n + 1)
    };
    let exact_resident_host = cached_host + 4 * n + run_workspace_host;
    let set_host_cap = |bytes: usize| budget.set_limit(Host, Some((bytes * 5).div_ceil(4)));

    let view = g.view()?;
    let owner = tg::global_registry().resolve_analytics(
        &Engine::GpuWgpu,
        tg::AnalyticsOp::KCore,
        view.backing_kind(),
        view.num_edges(),
        Some(view.cache),
    )?;

    // 1 byte short rejects both direct and routed calls with zero Host/Device leak.
    set_host_cap(exact_resident_host - 1)?;
    assert!(owner.k_core(&view).is_err());
    assert_eq!(budget.usage(Host)?.reserved_bytes, cached_host);
    assert_eq!(budget.usage(Device(0))?.reserved_bytes, cached_device);
    assert!(g.k_core_on(Engine::GpuWgpu).is_err());
    assert_eq!(budget.usage(Host)?.reserved_bytes, cached_host);
    assert_eq!(budget.usage(Device(0))?.reserved_bytes, cached_device);

    // Exact single-output budget admits BOTH direct plugin call and `Graph::k_core_on`!
    set_host_cap(exact_resident_host)?;
    let direct_out = owner.k_core(&view)?;
    assert_eq!(direct_out.len(), n);
    assert_eq!(budget.usage(Host)?.reserved_bytes, cached_host + 4 * n);
    drop(direct_out);
    assert_eq!(budget.usage(Host)?.reserved_bytes, cached_host);
    for _ in 0..2 {
        let out = g.k_core_on(Engine::GpuWgpu)?;
        assert_eq!(out.len(), n);
        assert!(out.iter().all(|&c| c == 1));
        assert_eq!(budget.usage(Host)?.reserved_bytes, cached_host + 4 * n);
        drop(out);
        assert_eq!(budget.usage(Host)?.reserved_bytes, cached_host);
    }
    g.clear_gpu_cache();
    drop(g);
    assert_eq!(budget.usage(Host)?.reserved_bytes, 0);

    // 2. Disk-streamed GPU path (`k_core_ooc_gpu_wgpu`): measure exact Host peak of direct
    // `owner.k_core(&disk_view)` (1 output column + 1 `_next` ping-pong column + projection + tile),
    // then verify `g_disk.k_core_on(Engine::GpuWgpu)` succeeds under that exact Host ceiling!
    let root = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
    let prefix = root.join("kcore_stream_host");
    probe.export_ipc(&prefix)?;
    let disk_budget = ResourceBudget::new(
        "kcore_gpu_stream_host",
        [(Host, 8 << 20), (Device(0), 8 << 20)],
    );
    let g_disk = tg::ExecutionPlanner::new(disk_budget.clone()).import(
        tg::GraphSource::Catalog(tg_core::CatalogSource::Ipc {
            prefix: &prefix,
            chunk_nodes: 256,
        }),
        tg::LoadMode::Lazy,
        &Default::default(),
    )?;
    let disk_base = disk_budget.usage(Host)?.reserved_bytes;
    let disk_view = g_disk.view()?;
    let disk_owner = tg::global_registry().resolve_analytics(
        &Engine::GpuWgpu,
        tg::AnalyticsOp::KCore,
        disk_view.backing_kind(),
        disk_view.num_edges(),
        Some(disk_view.cache),
    )?;
    assert_eq!(disk_owner.k_core(&disk_view)?.len(), n);
    let owner_stream_peak = disk_budget.usage(Host)?.peak_bytes;
    assert_eq!(disk_budget.usage(Host)?.reserved_bytes, disk_base);

    // Under `owner_stream_peak`, `g_disk.k_core_on(Engine::GpuWgpu)` must succeed without needing
    // an extra 4,096 B duplicate output reservation!
    disk_budget.set_limit(Host, Some((owner_stream_peak * 5).div_ceil(4)))?;
    let stream_out = g_disk.k_core_on(Engine::GpuWgpu)?;
    assert_eq!(stream_out.len(), n);
    assert!(stream_out.iter().all(|&c| c == 1));
    assert_eq!(disk_budget.usage(Host)?.peak_bytes, owner_stream_peak);
    assert_eq!(disk_budget.usage(Host)?.reserved_bytes, disk_base + 4 * n);
    drop(stream_out);
    assert_eq!(disk_budget.usage(Host)?.reserved_bytes, disk_base);

    // Constraining below the minimum 1-row tile + output + `_next` ping-pong budget must reject cleanly.
    let min_host_needed = disk_base + 2 * 4 * n;
    disk_budget.set_limit(Host, Some(((min_host_needed - 1) * 5).div_ceil(4)))?;
    assert!(g_disk.k_core_on(Engine::GpuWgpu).is_err());
    assert_eq!(disk_budget.usage(Host)?.reserved_bytes, disk_base);
    assert_eq!(disk_budget.usage(Device(0))?.reserved_bytes, 0);

    drop(g_disk);
    assert_eq!(disk_budget.usage(Host)?.reserved_bytes, 0);
    std::fs::remove_dir_all(root)?;
    eprintln!(
        "physical wgpu K-core single-output host quota verified (shared_memory={shared_memory}, resident_host={exact_resident_host}, stream_peak={owner_stream_peak})"
    );
    Ok(())
}

#[test]
fn gpu_iteration_reduces_multiple_groups() -> Result<()> {
    if !tg::has_gpu_backend() {
        return Ok(());
    }
    // Three reduction groups, an incomplete tail, dangling nodes and a hub.
    let edges: Vec<_> = (1..515).map(|u| (u, 0, 1. + (u % 5) as f32)).collect();
    let g = tg::import_edges(Some(517), &edges, true)?;
    let compare = |cpu: &[f32], gpu: &[f32]| {
        assert_eq!(cpu.len(), gpu.len());
        for (i, (&x, &y)) in cpu.iter().zip(gpu).enumerate() {
            assert!((x - y).abs() < 1e-4, "node {i}: {x} vs {y}");
        }
    };
    // Both ping-pong buffers must be usable as the final output.
    for steps in [2, 3] {
        let rank = |engine| g.pagerank_on(0.85, steps, 0., engine);
        compare(&rank(Engine::Cpu)?.scores, &rank(Engine::GpuWgpu)?.scores);
        let cpu = g.hits_on(steps, 0., Engine::Cpu)?;
        let gpu = g.hits_on(steps, 0., Engine::GpuWgpu)?;
        compare(&cpu.hubs, &gpu.hubs);
        compare(&cpu.authorities, &gpu.authorities);
    }
    Ok(())
}
