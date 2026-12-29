//! Real Flight requests and independent edge-list PageRank and HITS references.
mod bipartite;
mod checkpoint;
mod neighbors;
mod propagation;
mod shortest_paths;
mod topk;
mod triangles;
mod wcc;
use std::fs;
use std::path::PathBuf;
use tidegraph::{self as tg, ClusterOptions, Engine, Result, WorkerServer};

const EDGES: [(u32, u32, f32); 5] = [(0, 2, 1.), (0, 3, 1.), (1, 2, 1.), (3, 0, 1.), (4, 5, 1.)];

struct Mesh {
    cluster: tg::ClusterHandle,
    workers: Vec<WorkerServer>,
    root: PathBuf,
}

impl Mesh {
    fn new(name: &str, checkpoints: bool) -> Result<Self> {
        Self::with_engines(name, checkpoints, [Engine::Cpu, Engine::Cpu, Engine::Cpu])
    }

    fn with_engines(name: &str, checkpoints: bool, engines: [Engine; 3]) -> Result<Self> {
        let workers = engines
            .into_iter()
            .map(|engine| WorkerServer::spawn_with_token("127.0.0.1:0", engine, Some(name.into())))
            .collect::<Result<Vec<_>>>()?;
        let root = std::env::temp_dir().join(format!("tg-pull-{}-{name}", std::process::id()));
        fs::create_dir(&root)?;
        let cluster = tg::connect_cluster_with_options(ClusterOptions {
            name: Some(name.into()),
            peers: workers.iter().map(|w| w.local_addr().to_string()).collect(),
            auth_token: Some(name.into()),
            checkpoint_dir: checkpoints.then(|| root.clone()),
            shared_root: None,
            checkpoint_interval: 2,
        })?;
        Ok(Self {
            cluster,
            workers,
            root,
        })
    }

    fn verify_traffic(&self) {
        let coordinator = self.cluster.stats();
        let pull = self.cluster.pull_stats();
        let stats: Vec<_> = self.workers.iter().map(|w| w.stats()).collect();
        assert_eq!(
            stats.iter().map(|s| s.messages_sent).sum::<u64>(),
            coordinator.messages_sent + pull.peer_requests
        );
        assert_eq!(
            stats.iter().map(|s| s.rx_bytes).sum::<u64>(),
            coordinator.tx_bytes + pull.peer_tx_bytes
        );
        assert_eq!(
            stats.iter().map(|s| s.tx_bytes).sum::<u64>(),
            coordinator.rx_bytes + pull.peer_rx_bytes
        );
        eprintln!("coordinator={coordinator:?}, direct and payload counters={pull:?}");
    }
}

impl Drop for Mesh {
    fn drop(&mut self) {
        self.cluster.unregister();
        for worker in &mut self.workers {
            worker.shutdown();
        }
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn reference(edges: &[(u32, u32, f32)], seeds: &[u32], steps: u32) -> [f64; 6] {
    let mut initial = [0.; 6];
    if seeds.is_empty() {
        initial.fill(1. / 6.);
    } else {
        for &v in seeds {
            initial[v as usize] += 1. / seeds.len() as f64;
        }
    }
    let mut sums = [0.; 6];
    for &(u, _, w) in edges {
        sums[u as usize] += f64::from(w);
    }
    let mut current = initial;
    for _ in 0..steps {
        let dangling: f64 = (0..6).filter(|&u| sums[u] == 0.).map(|u| current[u]).sum();
        let mut next = initial.map(|v| v * (0.15 + 0.85 * dangling));
        for &(u, v, w) in edges {
            next[v as usize] += 0.85 * current[u as usize] * f64::from(w) / sums[u as usize];
        }
        current = next;
    }
    current
}

fn compare(out: &tg::PageRankResult, edges: &[(u32, u32, f32)], seeds: &[u32]) {
    let expected = reference(edges, seeds, out.iterations);
    assert_eq!(out.scores.len(), expected.len());
    for (&got, want) in out.scores.iter().zip(expected) {
        assert!((f64::from(got) - want).abs() < 1e-6, "{got} vs {want}");
    }
}

#[test]
fn six_nodes_send_three_slots_per_round() -> Result<()> {
    let mesh = Mesh::new("rank-direct", false)?;
    let c = &mesh.cluster;
    let g = tg::import_edges(Some(6), &EDGES, true)?;
    let score = g.pagerank_on(0.85, 7, 0., c.engine())?;
    compare(&score, &EDGES, &[]);
    assert_eq!(score.iterations, 7);
    let stats = c.pull_stats();
    assert_eq!(
        (
            stats.rounds,
            stats.boundary_batches,
            stats.boundary_value_bytes
        ),
        (7, 14, 84)
    );
    assert_eq!(
        (
            stats.teleport_bytes,
            stats.result_bytes,
            stats.peer_requests
        ),
        (0, 24, 14)
    );
    mesh.verify_traffic();
    let seeds = [0, 0, 4];
    let ppr = g.ppr_on(&seeds, 0.85, 5, 0., c.engine())?;
    compare(&ppr, &EDGES, &seeds);
    let stats = c.pull_stats();
    assert_eq!(
        (
            stats.rounds,
            stats.boundary_batches,
            stats.boundary_value_bytes
        ),
        (12, 24, 144)
    );
    assert_eq!(
        (
            stats.teleport_bytes,
            stats.result_bytes,
            stats.peer_requests
        ),
        (24, 48, 24)
    );
    mesh.verify_traffic();
    let mut edges = EDGES;
    edges.reverse();
    let shuffled = c.pagerank_shuffled_edges(6, &edges, 0.85, 3, 0.)?;
    compare(&shuffled, &edges, &[]);
    mesh.verify_traffic();
    let isolated = tg::import_edges(Some(2), &[(0, 0, 1.)], true)?;
    let before = c.pull_stats();
    isolated.pagerank_on(0.85, 4, 0., c.engine())?;
    let after = c.pull_stats();
    assert_eq!(before.peer_requests, after.peer_requests);
    assert_eq!(before.boundary_value_bytes, after.boundary_value_bytes);
    mesh.verify_traffic();
    Ok(())
}

#[test]
fn remote_checkpoint_binds_topology_seeds_and_parameters() -> Result<()> {
    let mesh = Mesh::new("rank-resume", true)?;
    let c = &mesh.cluster;
    let g = tg::import_edges(Some(6), &EDGES, true)?;
    let mut altered = EDGES;
    altered[0].2 = 3.;
    let second = tg::import_edges(Some(6), &altered, true)?;
    let part = g.ppr_on(&[0, 4], 0.85, 2, 0., c.engine())?;
    compare(&part, &EDGES, &[0, 4]);
    assert_eq!(c.pull_stats().checkpoint_bytes, 24);
    let foreign = mesh.root.join("caller.txt");
    fs::write(&foreign, "keep")?;
    let changed = second.ppr_on(&[0, 4], 0.85, 3, 0., c.engine())?;
    compare(&changed, &altered, &[0, 4]);
    let other = g.ppr_on(&[1, 5], 0.85, 3, 0., c.engine())?;
    compare(&other, &EDGES, &[1, 5]);
    g.ppr_on(&[0, 4], 0.65, 3, 0., c.engine())?;
    g.ppr_on(&[0, 4], 0.85, 3, 1e-7, c.engine())?;
    assert_eq!(c.pull_stats().restored_bytes, 0);
    let before = c.pull_stats();
    let resumed = g.ppr_on(&[0, 4], 0.85, 7, 0., c.engine())?;
    compare(&resumed, &EDGES, &[0, 4]);
    let after = c.pull_stats();
    assert_eq!(after.rounds - before.rounds, 5);
    assert_eq!(after.restored_bytes, 24);
    assert_eq!(
        after.boundary_value_bytes - before.boundary_value_bytes,
        5 * 12
    );
    assert_eq!(fs::read_to_string(foreign)?, "keep");
    mesh.verify_traffic();
    Ok(())
}

#[test]
fn unequal_owner_pages_keep_score_order_and_partial_tail() -> Result<()> {
    let mesh = Mesh::new("rank-paged", false)?;
    let cluster = &mesh.cluster;
    // Rank 1 reads one value from rank 0 and two pages from rank 2.
    // Removing rank 0 after the first page must not change peer indices.
    let width = 65_537_u32;
    let n = 3 * width as usize;
    let mut edges = vec![(0, width, 3.)];
    edges.extend((0..width).map(|i| {
        let weight = if i == width - 1 {
            71.
        } else {
            (1 + i % 7) as f32
        };
        (2 * width + i, 2 * width - 1 - i, weight)
    }));
    let graph = tg::import_edges(Some(n), &edges, true)?;
    let result = graph.hits_on(2, 0., cluster.engine())?;
    assert_eq!(result.iterations, 2);
    compare_hits(&result, &hits_reference(n, &edges, 2));
    let stats = cluster.pull_stats();
    assert_eq!(stats.boundary_batches, 12);
    assert_eq!(stats.peer_requests, 12);
    assert_eq!(stats.boundary_value_bytes, 4 * (u64::from(width) + 1) * 4);
    assert_eq!(stats.result_bytes, 8 * n as u64);
    mesh.verify_traffic();
    Ok(())
}

// Accumulate raw edges in f64 without using TG's CSR, transpose or partitions.
fn hits_reference(n: usize, edges: &[(u32, u32, f32)], steps: u32) -> (Vec<f64>, Vec<f64>, f64) {
    let normalize = |values: &mut [f64]| {
        let norm = values.iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in values {
            *x = if norm > 1e-12 { *x / norm } else { 0. };
        }
    };
    let mut h = vec![1. / (n as f64).sqrt(); n];
    let mut a = h.clone();
    let mut next_a = vec![0.; n];
    let mut next_h = vec![0.; n];
    let mut diff = 0.;
    for _ in 0..steps {
        next_a.fill(0.);
        next_h.fill(0.);
        for &(u, v, w) in edges {
            next_a[v as usize] += h[u as usize] * f64::from(w);
        }
        normalize(&mut next_a);
        for &(u, v, w) in edges {
            next_h[u as usize] += next_a[v as usize] * f64::from(w);
        }
        normalize(&mut next_h);
        diff = h
            .iter()
            .chain(&a)
            .zip(next_h.iter().chain(&next_a))
            .map(|(x, y)| (x - y).abs())
            .sum();
        std::mem::swap(&mut h, &mut next_h);
        std::mem::swap(&mut a, &mut next_a);
    }
    (h, a, diff)
}

fn compare_hits(got: &tg::HitsResult, expected: &(Vec<f64>, Vec<f64>, f64)) {
    assert_eq!(got.hubs.len(), expected.0.len());
    assert_eq!(got.authorities.len(), expected.1.len());
    for (&v, &want) in got
        .hubs
        .iter()
        .chain(&got.authorities)
        .zip(expected.0.iter().chain(&expected.1))
    {
        assert!((f64::from(v) - want).abs() < 2e-6, "{v} vs {want}");
    }
    assert!(
        (f64::from(got.residual_l1) - expected.2).abs() < 2e-5,
        "residual {} vs {}",
        got.residual_l1,
        expected.2
    );
}

#[test]
fn hits_uses_independent_source_and_destination_slots() -> Result<()> {
    let mesh = Mesh::new("hits-two-directions", false)?;
    let local = tg::register_inproc_cluster(3, Some("hits-local-directions"))?;
    // A -> B has two distinct sources and three destinations. B -> C has
    // one source, two destinations. B -> A has one of each. C never sends hubs.
    let edges = [
        (0, 3, 1.),
        (0, 4, 2.),
        (0, 5, 3.),
        (1, 3, 4.),
        (4, 2, 1.),
        (5, 8, 0.3),
        (5, 6, 0.7),
        (7, 7, 1.),
        (0, 3, 0.5),
    ];
    let g = tg::import_edges(Some(9), &edges, true)?;
    for steps in [1, 6] {
        let expected = hits_reference(9, &edges, steps);
        compare_hits(&g.hits_on(steps, 0., Engine::Cpu)?, &expected);
        for c in [&local, &mesh.cluster] {
            let before = c.pull_stats();
            let result = g.hits_on(steps, 0., c.engine())?;
            assert_eq!(result.iterations, steps);
            compare_hits(&result, &expected);
            let after = c.pull_stats();
            let rounds = u64::from(steps);
            assert_eq!(after.rounds - before.rounds, rounds);
            assert_eq!(after.boundary_batches - before.boundary_batches, 6 * rounds);
            assert_eq!(
                after.boundary_value_bytes - before.boundary_value_bytes,
                40 * rounds
            );
        }
    }
    assert_eq!(local.stats().messages_sent, 0);
    assert_eq!(local.pull_stats().peer_requests, 0);
    let c = &mesh.cluster;
    assert_eq!(c.pull_stats().peer_requests, 6 * 7);
    assert_eq!(c.pull_stats().result_bytes, 2 * 9 * 8);
    mesh.verify_traffic();

    // A zero norm clears each column, including with an empty final partition.
    for edges in [vec![], vec![(0, 0, 1e-16)]] {
        let graph = tg::import_edges(Some(2), &edges, true)?;
        let expected = hits_reference(2, &edges, 2);
        for cluster in [&local, c] {
            let out = graph.hits_on(8, 1e-6, cluster.engine())?;
            assert_eq!(out.iterations, 2);
            compare_hits(&out, &expected);
        }
    }
    assert_eq!(c.pull_stats().peer_requests, 6 * 7);
    mesh.verify_traffic();
    assert!(local.unregister());
    Ok(())
}

struct MountRoot(PathBuf);

impl MountRoot {
    fn new() -> Result<Self> {
        tg_core::artifact::staging_dir(&std::env::temp_dir()).map(Self)
    }
}

impl Drop for MountRoot {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// Run a WorkerServer in a separate OS process so process-local listener
// registration cannot satisfy the worker's explicit peer allowlist.
struct ChildWorker(std::process::Child);
impl Drop for ChildWorker {
    fn drop(&mut self) {
        drop(self.0.stdin.take());
        let _ = self.0.wait();
    }
}

#[test]
fn separate_processes_keep_scores_local() -> Result<()> {
    use std::{
        net::TcpListener,
        process::{Command, Stdio},
        time::{Duration, Instant},
    };
    const BIND: &str = "TG_TEST_PULL_BIND";
    const LIMITED: &str = "TG_TEST_FLIGHT_REFUSE";
    if let Ok(bind) = std::env::var(BIND) {
        let constrained = std::env::var("TG_TEST_TOPK_LOW").as_deref() == Ok("1");
        let host_bytes = if constrained { 17 } else { 64 } << 20;
        let budget = tg::process_budget();
        budget.set_limit(tg::Resource::Host, Some(host_bytes))?;
        budget.set_limit(tg::Resource::Scratch(0), Some(22 << 20))?;
        let limit = budget.usage(tg::Resource::Flight)?.limit_bytes;
        let limited = std::env::var_os(LIMITED).is_some();
        if limited {
            budget.set_limit(tg::Resource::Flight, Some(2))?;
        }
        let mut worker =
            WorkerServer::spawn_with_token(&bind, Engine::Cpu, Some("pull-process-test".into()))?;
        if limited {
            let mut command = String::new();
            std::io::stdin().read_line(&mut command)?;
            assert_eq!(command.trim(), "restore");
            assert_eq!(budget.usage(tg::Resource::Flight)?.reserved_bytes, 0);
            budget.set_limit(tg::Resource::Flight, limit)?;
        }
        std::io::stdin().read_line(&mut String::new())?;
        worker.shutdown();
        let io = worker.top_k_io();
        let usage = budget.usage(tg::Resource::Host)?;
        eprintln!("Top-K worker {bind} cap={host_bytes} usage={usage:?} io={io:?}");
        assert_eq!((usage.resident_bytes, usage.reserved_bytes), (0, 0));
        assert!(usage.peak_bytes <= usage.usable_bytes(host_bytes));
        assert!(io.hits > 0);
        if constrained {
            assert!(usage.peak_bytes < topk::CANDIDATE_BYTES);
            assert!(io.writes > 0 && io.reads > 0);
            assert!(io.written_bytes <= topk::CANDIDATE_BYTES as u64);
        } else {
            assert_eq!((io.writes, io.reads), (0, 0));
        }
        assert_eq!(budget.usage(tg::Resource::Scratch(0))?.reserved_bytes, 0);
        let scratch = std::env::var_os("TIDEGRAPH_WORKER_SCRATCH_DIR")
            .ok_or_else(|| tg::Error::Internal("missing scratch directory".into()))?;
        assert_eq!(fs::read_dir(scratch)?.count(), 0);
        assert_eq!(
            worker.mount_stats(),
            tg::MountStats {
                chunks: 6,
                decoded_bytes: 224,
                ..Default::default()
            }
        );
        assert_eq!(worker.installed_partitions()?, 0);
        return Ok(());
    }
    let sockets = (0..3)
        .map(|_| TcpListener::bind("127.0.0.1:0"))
        .collect::<std::io::Result<Vec<_>>>()?;
    let peers = sockets
        .iter()
        .map(|s| Ok(s.local_addr()?.to_string()))
        .collect::<std::io::Result<Vec<_>>>()?;
    let tmp = MountRoot::new()?;
    let fixture = tg::import_edges(Some(6), &EDGES, true)?;
    let controller = tmp.0.join("controller");
    fs::create_dir(&controller)?;
    fixture.export_graphar(&controller.join("fixture"), 2)?;
    let mut workers = Vec::new();
    for (rank, (endpoint, socket)) in peers.iter().zip(sockets).enumerate() {
        let scratch = tmp.0.join(format!("scratch-{rank}"));
        fs::create_dir(&scratch)?;
        let dir = tmp.0.join(format!("worker-{rank}"));
        fs::create_dir(&dir)?;
        fixture.export_graphar(&dir.join("fixture"), 2)?;
        drop(socket);
        let mut cmd = Command::new(std::env::current_exe()?);
        cmd.env_remove(LIMITED);
        if rank == 2 {
            cmd.env(LIMITED, "1");
        }
        let child = cmd
            .args([
                "--exact",
                "remote_pull::separate_processes_keep_scores_local",
                "--nocapture",
            ])
            .env(BIND, endpoint)
            .env("TG_TEST_TOPK_LOW", if rank == 2 { "0" } else { "1" })
            .env("TIDEGRAPH_WORKER_SCRATCH_DIR", scratch)
            .env("TIDEGRAPH_WORKER_SHARED_ROOT", dir)
            .env("TIDEGRAPH_WORKER_OUTPUT_ROOT", &controller)
            .env_remove("TIDEGRAPH_WORKER_GRAPHAR_URIS")
            .env("TIDEGRAPH_WORKER_PEERS", peers.join(","))
            .env("RAYON_NUM_THREADS", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()?;
        workers.push(ChildWorker(child));
    }
    let limited_peer = peers[2].clone();
    let name = "rank-separate";
    let cluster = tg::connect_cluster_with_options(ClusterOptions {
        name: Some(name.into()),
        peers,
        auth_token: Some("pull-process-test".into()),
        shared_root: Some(controller.clone()),
        ..Default::default()
    })?;
    // The last peer is the only process with a 2-byte Flight cap. Two
    // independent 3-byte replies must succeed before it refuses the probe.
    let started = Instant::now();
    let mut restored = false;
    while let Err(e) = cluster.ping_all() {
        if let tg::Error::BudgetExceeded {
            worker,
            resource,
            requested_bytes,
            available_bytes,
        } = &e
        {
            assert_eq!(worker, &limited_peer);
            assert_eq!(*resource, tg::Resource::Flight);
            assert_eq!((*requested_bytes, *available_bytes), (3, Some(2)));
            if !restored {
                use std::io::Write;
                let input = workers[2]
                    .0
                    .stdin
                    .as_mut()
                    .ok_or_else(|| tg::Error::Internal("missing worker command pipe".into()))?;
                input.write_all(b"restore\n")?;
                restored = true;
            }
        }
        if started.elapsed() > Duration::from_secs(15)
            || workers
                .iter_mut()
                .any(|c| matches!(c.0.try_wait(), Ok(Some(_))))
        {
            return Err(e);
        }
        std::thread::sleep(Duration::from_millis(30));
    }
    assert!(restored, "the limited worker must refuse before recovery");
    for width in [2_u32, 8192] {
        let n = 3 * width;
        // Exactly three source slots for both sizes, regardless of the
        // number of edges touching local destinations.
        let mut edges = vec![
            (0, width, 1.),
            (0, width + 1, 1.),
            (1, width, 1.),
            (width + 1, 0, 1.),
        ];
        for u in 0..n {
            let base = u / width * width;
            edges.push((u, base + (u + 1) % width, 1.));
            if u > base + 1 {
                edges.push((u, base, 2.));
            }
        }
        let graph = tg::import_edges(Some(n as usize), &edges, true)?;
        let before = cluster.pull_stats();
        let expected = graph.pagerank_on(0.85, 5, 0., Engine::Cpu)?;
        let result = graph.pagerank_on(0.85, 5, 0., cluster.engine())?;
        assert_eq!(result.iterations, 5);
        assert_eq!(result.scores.len(), n as usize);
        for (&a, &b) in result.scores.iter().zip(&expected.scores) {
            assert!((a - b).abs() < 1e-6);
        }
        let stats = cluster.pull_stats();
        assert_eq!(stats.boundary_batches - before.boundary_batches, 10);
        assert_eq!(stats.boundary_value_bytes - before.boundary_value_bytes, 60);
        assert_eq!(stats.peer_requests - before.peer_requests, 10);
        assert_eq!(stats.result_bytes - before.result_bytes, 4 * u64::from(n));
        eprintln!(
            "separate processes: {n} vertices, {} edges, {} peer request bytes, {} peer response bytes",
            edges.len(),
            stats.peer_tx_bytes - before.peer_tx_bytes,
            stats.peer_rx_bytes - before.peer_rx_bytes
        );
        let expected = hits_reference(n as usize, &edges, 3);
        let after_install = cluster.stats();
        let hits = graph.hits_on(3, 0., cluster.engine())?;
        assert_eq!(hits.iterations, 3);
        compare_hits(&hits, &expected);
        let after = cluster.pull_stats();
        assert_eq!(after.rounds - stats.rounds, 3);
        assert_eq!(after.peer_requests - stats.peer_requests, 12);
        assert_eq!(after.boundary_value_bytes - stats.boundary_value_bytes, 72);
        assert_eq!(after.result_bytes - stats.result_bytes, 8 * u64::from(n));
        let controller = cluster.stats();
        eprintln!(
            "HITS {n} vertices: 3 iterations, {} peer request bytes, {} peer response bytes, controller bytes {} / {}",
            after.peer_tx_bytes - stats.peer_tx_bytes,
            after.peer_rx_bytes - stats.peer_rx_bytes,
            controller.tx_bytes - after_install.tx_bytes,
            controller.rx_bytes - after_install.rx_bytes
        );
        // Disentangle shard installation and final output from regular steps.
        let longer = graph.hits_on(5, 0., cluster.engine())?;
        assert_eq!(longer.iterations, 5);
        compare_hits(&longer, &hits_reference(n as usize, &edges, 5));
        let last = cluster.stats();
        let growth_tx = (last.tx_bytes - controller.tx_bytes)
            .abs_diff(controller.tx_bytes - after_install.tx_bytes);
        let growth_rx = (last.rx_bytes - controller.rx_bytes)
            .abs_diff(controller.rx_bytes - after_install.rx_bytes);
        // Two more iterations have 24 scalar RPCs and no topology or result
        // columns. Permit 512 bytes of metadata per request/response.
        assert!(growth_tx < 24 * 512 && growth_rx < 24 * 512);
        eprintln!(
            "HITS {n} vertices: two additional iterations, controller bytes {growth_tx} / {growth_rx}"
        );
        wcc::check_processes(&cluster, &graph, width)?;
        neighbors::check_processes(&cluster, &graph)?;
        triangles::check_cut(&cluster, width)?;
    }
    shortest_paths::check_cut(&cluster, true)?;
    propagation::check_directions(&cluster)?;
    bipartite::check(&cluster)?;
    topk::check_output(&cluster, &controller, ["cpu_simd"; 3])?;
    topk::check_spill(&cluster, &controller)?;
    let lazy = tg::import_graphar(&controller.join("fixture"), tg::LoadMode::Lazy)?;
    compare(
        &lazy.pagerank_on(0.85, 7, 0., cluster.engine())?,
        &EDGES,
        &[],
    );
    assert!(cluster.unregister());
    drop(cluster);
    for worker in &mut workers {
        drop(worker.0.stdin.take());
        assert!(worker.0.wait()?.success());
    }
    Ok(())
}

#[test]
fn hits_superhub_wgpu_and_mixed_workers() -> Result<()> {
    use std::collections::HashSet;
    let width = 257_u32;
    let n = 3 * width;
    let mut edges = Vec::with_capacity(2 * n as usize);
    for v in 1..n {
        edges.push((0, v, if v % 3 == 1 { 0.5 } else { 1. }));
        edges.push((v, 2 * width, 0.25));
    }
    edges.push((2 * width, 3, 0.75));
    let graph = tg::import_edges(Some(n as usize), &edges, true)?;
    let gpu = tg::register_inproc_cluster_with_engine(3, Some("hits-wgpu"), Engine::GpuWgpu)?;
    if !tg::has_wgpu_backend() {
        assert!(matches!(
            graph.hits_on(1, 0., gpu.engine()),
            Err(tg::Error::BackendNotAvailable { .. })
        ));
        assert!(gpu.unregister());
        eprintln!("no physical wgpu adapter, explicit HITS request rejected");
        return Ok(());
    }
    let remote = Mesh::with_engines(
        "hits-mixed",
        false,
        [Engine::GpuWgpu, Engine::Cpu, Engine::GpuWgpu],
    )?;
    let mut sources = HashSet::new();
    let mut destinations = HashSet::new();
    let mut pairs = HashSet::new();
    for &(u, v, _) in &edges {
        if u / width != v / width {
            sources.insert((u, v / width));
            destinations.insert((v, u / width));
            pairs.insert((u / width, v / width));
        }
    }
    let expected = hits_reference(n as usize, &edges, 4);
    for c in [&gpu, &remote.cluster] {
        let result = graph.hits_on(4, 0., c.engine())?;
        assert_eq!(result.iterations, 4);
        compare_hits(&result, &expected);
        let stats = c.pull_stats();
        assert_eq!(stats.rounds, 4);
        assert_eq!(stats.boundary_batches, 8 * pairs.len() as u64);
        assert_eq!(
            stats.boundary_value_bytes,
            16 * (sources.len() + destinations.len()) as u64
        );
        eprintln!(
            "physical wgpu HITS {}: {n} vertices, {} edges, {} source slots, {} destination slots, {stats:?}",
            c.name(),
            edges.len(),
            sources.len(),
            destinations.len()
        );
    }
    assert_eq!(gpu.stats().messages_sent, 0);
    assert_eq!(
        remote.cluster.pull_stats().peer_requests,
        8 * pairs.len() as u64
    );
    remote.verify_traffic();
    assert!(gpu.unregister());
    Ok(())
}

#[test]
fn rejected_peer_cannot_prevent_other_workers_from_releasing() -> Result<()> {
    let name = "rank-rejected-peer";
    let workers = [name, "different-join-token", name]
        .into_iter()
        .map(|token| WorkerServer::spawn_with_token("127.0.0.1:0", Engine::Cpu, Some(token.into())))
        .collect::<Result<Vec<_>>>()?;
    let cluster = tg::connect_cluster_with_options(ClusterOptions {
        name: Some(name.into()),
        peers: workers.iter().map(|w| w.local_addr().to_string()).collect(),
        auth_token: Some(name.into()),
        ..Default::default()
    })?;
    let graph = tg::import_edges(Some(6), &EDGES, true)?;
    assert!(graph.pagerank_on(0.85, 7, 0., cluster.engine()).is_err());
    // The registered operator probes availability before installing data.
    assert_eq!(cluster.pull_stats().rounds, 0);
    assert_eq!(cluster.release_failures(), 0);
    // The cluster subgraph API starts an actual installation. The middle
    // worker rejects both the installation and the release RPC.
    let before = workers[2].stats().messages_sent;
    assert!(
        cluster
            .distributed_subgraph(&graph.view()?, &[0], 1)
            .is_err()
    );
    assert_eq!(cluster.release_failures(), 1);
    assert!(workers[2].stats().messages_sent >= before + 2);
    for worker in &workers {
        assert_eq!(worker.installed_partitions()?, 0);
    }
    assert!(cluster.unregister());
    Ok(())
}

#[test]
fn shared_mount_has_to_match_on_every_worker_and_never_falls_back() -> Result<()> {
    let token = "tg-shared-snapshot";
    let tmp = MountRoot::new()?;
    let root = &tmp.0;
    let original = tg::import_edges(Some(6), &EDGES, true)?;
    let mut wrong = EDGES;
    wrong[0].2 = 4.;
    let other = tg::import_edges(Some(6), &wrong, true)?;
    let local = root.join("controller");
    let mut workers = Vec::new();
    for rank in 0..4 {
        let dir = if rank == 3 {
            local.clone()
        } else {
            root.join(format!("peer-{rank}"))
        };
        fs::create_dir(&dir)?;
        original.export_graphar(&dir.join("same"), 2)?;
        original.export_ipc(&dir.join("ipc"))?;
        let graph = if rank == 2 { &other } else { &original };
        graph.export_graphar(&dir.join("different"), 2)?;
        graph.export_ipc(&dir.join("stale"))?;
        if rank != 3 {
            let storage = tg::WorkerStorage::new(Some(&dir), vec![])?;
            workers.push(WorkerServer::spawn_with_storage(
                "127.0.0.1:0",
                Engine::Cpu,
                Some(token.into()),
                storage,
            )?);
        }
    }
    let connect = |name: &str, shared_root| {
        tg::connect_cluster_with_options(ClusterOptions {
            peers: workers.iter().map(|w| w.local_addr().to_string()).collect(),
            name: Some(name.into()),
            auth_token: Some(token.into()),
            shared_root,
            ..Default::default()
        })
    };
    let direct = connect("mount-checked", Some(local.clone()))?;
    let shipment = connect("mount-shipped", None)?;
    let clean = || -> Result<()> {
        for w in &workers {
            assert_eq!(w.installed_partitions()?, 0);
        }
        Ok(())
    };
    for graph in [
        tg::import_graphar(&local.join("same"), tg::LoadMode::Lazy)?,
        tg::import_ipc(&local.join("ipc"), 2, tg::LoadMode::Lazy)?,
    ] {
        let run = |c: &tg::ClusterHandle| -> Result<_> {
            let before = c.stats();
            let scores = graph.pagerank_on(0.85, 7, 0., c.engine())?;
            compare(&scores, &EDGES, &[]);
            clean()?;
            let after = c.stats();
            Ok((
                after.messages_sent - before.messages_sent,
                after.tx_bytes - before.tx_bytes,
            ))
        };
        let mounts = || {
            workers
                .iter()
                .map(WorkerServer::mount_stats)
                .collect::<Vec<_>>()
        };
        let before = mounts();
        let a = run(&direct)?;
        let after = mounts();
        // Each of two scans reads 9 i64 pointers, 5 u32 IDs and 5 f32 weights.
        for (now, prior) in after.iter().zip(before) {
            assert_eq!(now.chunks - prior.chunks, 6);
            assert_eq!(now.decoded_bytes - prior.decoded_bytes, 224);
        }
        let b = run(&shipment)?;
        assert_eq!(after, mounts());
        eprintln!("verified mount and upload: frames/bytes {a:?} and {b:?}");
        assert_eq!(a.0 + 3, b.0);
        assert!(a.1 < b.1);
        assert_eq!(
            graph.bfs_on(0, direct.engine())?,
            original.bfs_on(0, Engine::Cpu)?
        );
        clean()?;
    }
    for graph in [
        tg::import_graphar(&local.join("different"), tg::LoadMode::Lazy)?,
        tg::import_ipc(&local.join("stale"), 2, tg::LoadMode::Lazy)?,
    ] {
        let before = direct.pull_stats();
        let error = graph
            .pagerank_on(0.85, 7, 0., direct.engine())
            .expect_err("a stale worker must stop the job");
        assert!(
            error
                .to_string()
                .contains("differs from the requested snapshot"),
            "{error}"
        );
        assert_eq!(before.rounds, direct.pull_stats().rounds);
        clean()?;
        compare(
            &graph.pagerank_on(0.85, 7, 0., shipment.engine())?,
            &EDGES,
            &[],
        );
        clean()?;
    }
    let outside = tg::import_graphar(&root.join("peer-0/same"), tg::LoadMode::Lazy)?;
    assert!(outside.bfs_on(0, direct.engine()).is_err());
    clean()?;
    assert_eq!(direct.release_failures(), 0);
    assert_eq!(shipment.release_failures(), 0);
    direct.unregister();
    shipment.unregister();
    drop(outside);
    drop(workers);
    Ok(())
}

#[cfg(feature = "object-store")]
#[test]
fn worker_uri_mount_requires_the_exact_configured_dataset() -> Result<()> {
    fn stage(dir: &std::path::Path, uri: &str) -> Result<()> {
        for entry in fs::read_dir(dir)? {
            let item = entry?;
            let key = format!("{uri}/{}", item.file_name().to_string_lossy());
            if item.file_type()?.is_dir() {
                stage(&item.path(), &key)?;
            } else {
                tg::put_memory_object(&key, fs::read(item.path())?)?;
            }
        }
        Ok(())
    }
    let name = "rank-worker-objects";
    let tmp = MountRoot::new()?;
    let root = tmp.0.join("objects");
    let uri = format!("memory://rank-objects-{}/graph", std::process::id());
    let graph = tg::import_edges(Some(6), &EDGES, true)?;
    graph.export_graphar(&root, 2)?;
    stage(&root, &uri)?;
    let manifest_bytes = fs::metadata(root.join("tidegraph.graph.yml"))?.len();
    let mut parquet_bytes = 0;
    for name in ["adj_list", "offset"] {
        for idx in 0..3 {
            let file = format!("edge/node_sim_node/ordered_by_source/{name}/chunk{idx}.parquet");
            parquet_bytes += fs::metadata(root.join(file))?.len();
        }
    }
    // One open, then two validated scans. Every pass uses one manifest
    // for both layout checks and content fingerprinting.
    let object_body_bytes = 3 * manifest_bytes + 2 * parquet_bytes;
    eprintln!(
        "object mount per worker: 15 GETs, {object_body_bytes} body bytes ({manifest_bytes} manifest, {parquet_bytes} per graph)"
    );
    let policy = tg::WorkerStorage::new(None, vec![uri.clone()])?;
    let workers = (0..3)
        .map(|_| {
            WorkerServer::spawn_with_storage(
                "127.0.0.1:0",
                Engine::Cpu,
                Some(name.into()),
                policy.clone(),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let cluster = tg::connect_cluster_with_options(ClusterOptions {
        name: Some(name.into()),
        peers: workers.iter().map(|w| w.local_addr().to_string()).collect(),
        auth_token: Some(name.into()),
        ..Default::default()
    })?;
    let scores = cluster.pagerank_graphar_uri(&uri, 0.85, 7, 0.)?;
    compare(&scores, &EDGES, &[]);
    let lookalike = format!("{uri}-other");
    stage(&root, &lookalike)?;
    let err = cluster
        .pagerank_graphar_uri(&lookalike, 0.85, 7, 0.)
        .expect_err("uri prefix must not grant access");
    assert!(err.to_string().contains("not authorized"), "{err}");
    for w in &workers {
        assert_eq!(w.installed_partitions()?, 0);
        assert_eq!(
            w.mount_stats(),
            tg::MountStats {
                chunks: 6,
                decoded_bytes: 224,
                object_gets: 15,
                object_body_bytes,
            }
        );
    }
    cluster.unregister();
    tg::clear_memory_objects(&uri)?;
    tg::clear_memory_objects(&lookalike)?;
    Ok(())
}
