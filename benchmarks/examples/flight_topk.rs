//! Measure three fresh Flight workers on the same inputs with different
//! host limits. The coordinator's allocations never enter a worker's RSS.
#[path = "support/rss.rs"]
mod rss;
use serde_json::{Value, json};
use std::{
    env, fs,
    io::{self, BufRead, BufReader, Write},
    path::PathBuf,
    process::{Child, ChildStdout, Command, Stdio},
    time::Instant,
};
use tidegraph::{
    self as tg,
    Resource::{Host, Scratch},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const DIM: usize = 600_000;
const LIMITS_MIB: [usize; 3] = [17, 24, 64];
const TOKEN: &str = "local-topk-measurement";

fn worker(nodes: usize, limit_mib: usize) -> Result<()> {
    let limit_bytes = limit_mib << 20;
    let candidate_bytes = nodes * (DIM * size_of::<f32>() + 1);
    let budget = tg::process_budget();
    budget.set_limit(Host, Some(limit_bytes))?;
    budget.set_limit(Scratch(0), Some(candidate_bytes))?;
    let root = env::current_dir()?;
    let scratch = root.join(format!("scratch-{limit_mib}"));
    fs::create_dir(&scratch)?;
    let storage = tg::WorkerStorage::default()
        .with_scratch_dir(&scratch)?
        .with_output_root(&root)?;
    let mut server = tg::WorkerServer::spawn_with_storage(
        "127.0.0.1:0",
        tg::Engine::Cpu,
        Some(TOKEN.into()),
        storage,
    )?;
    let baseline = rss::peak_working_set_bytes().ok_or("missing baseline RSS")?;
    println!("{}", server.local_addr());
    io::stdout().flush()?;
    let mut command = String::new();
    io::stdin().read_line(&mut command)?;
    if command.trim() != "report" {
        server.shutdown();
        return Ok(());
    }
    let peak = rss::peak_working_set_bytes().ok_or("missing peak RSS")?;
    let usage = budget.usage(Host)?;
    let disk = budget.usage(Scratch(0))?;
    let io = server.top_k_io();
    let active = server.installed_partitions()?;
    server.shutdown();
    if active != 0
        || usage.reserved_bytes != 0
        || disk.reserved_bytes != 0
        || fs::read_dir(&scratch)?.next().is_some()
    {
        return Err("worker retained job resources".into());
    }
    let usable_bytes = usage.usable_bytes(limit_bytes);
    if usage.peak_bytes > usable_bytes
        || peak < baseline
        || io.written_bytes > candidate_bytes as u64
        || io.written_bytes != disk.peak_bytes as u64
        || io.hits + io.reads != (nodes * nodes / 3) as u64
    {
        return Err("invalid worker counters".into());
    }
    if limit_mib == 64 && (io.reads > 0 || io.writes > 0)
        || limit_mib != 64 && (io.reads == 0 || io.writes == 0)
    {
        return Err("unexpected residency regime, check available host memory".into());
    }
    println!(
        "{}",
        json!({
            "limit_bytes":limit_bytes, "usable_bytes":usable_bytes,
            "host_peak_bytes":usage.peak_bytes, "scratch_peak_bytes":disk.peak_bytes,
            "startup_peak_rss_bytes":baseline, "peak_rss_bytes":peak, "io":io
        })
    );
    Ok(())
}

struct Process(Child);
impl Drop for Process {
    fn drop(&mut self) {
        drop(self.0.stdin.take());
        let _ = self.0.wait();
    }
}

struct Worker(Process, BufReader<ChildStdout>);

impl Worker {
    fn start(root: &std::path::Path, nodes: usize, limit: usize) -> Result<(Self, String)> {
        let mut child = Process(
            Command::new(env::current_exe()?)
                .current_dir(root)
                .arg(nodes.to_string())
                .arg(limit.to_string())
                .env("RAYON_NUM_THREADS", "1")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()?,
        );
        let mut output = BufReader::new(child.0.stdout.take().ok_or("missing worker stdout")?);
        let mut addr = String::new();
        output.read_line(&mut addr)?;
        let peer = addr.trim().parse::<std::net::SocketAddr>()?;
        Ok((Self(child, output), peer.to_string()))
    }

    fn report(self) -> Result<Value> {
        let Self(mut process, mut output) = self;
        process
            .0
            .stdin
            .take()
            .ok_or("missing worker stdin")?
            .write_all(b"report\n")?;
        let mut line = String::new();
        output.read_line(&mut line)?;
        if !process.0.wait()?.success() {
            return Err("worker failed".into());
        }
        Ok(serde_json::from_str(&line)?)
    }
}

struct Root(PathBuf);
impl Drop for Root {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn main() -> Result<()> {
    let mut args = env::args().skip(1);
    let nodes = args.next().as_deref().unwrap_or("9").parse::<usize>()?;
    if !matches!(nodes, 9 | 18) {
        return Err("expected 9 or 18 vectors".into());
    }
    if let Some(limit) = args.next() {
        return worker(nodes, limit.parse()?);
    }
    let root = env::temp_dir().join(format!("tg-flight-topk-{}", std::process::id()));
    fs::create_dir(&root)?;
    let root = Root(root);
    let mut peers = Vec::new();
    let mut workers = Vec::new();
    for limit in LIMITS_MIB {
        let (worker, peer) = Worker::start(&root.0, nodes, limit)?;
        peers.push(peer);
        workers.push(worker);
    }
    let cluster = tg::connect_cluster_with_options(tg::ClusterOptions {
        peers,
        auth_token: Some(TOKEN.into()),
        shared_root: Some(root.0.clone()),
        ..Default::default()
    })?;
    cluster.ping_all()?;
    let mut data = vec![0.; nodes * DIM];
    for u in 0..nodes {
        data[u * DIM + u % 3] = 1.;
    }
    let vectors = tg::load_vectors(&data, DIM, None)?;
    drop(data);
    let opts = tg::BuildOpts::new(2, 0.5)
        .with_tile_nodes(1)
        .with_out_dir(root.0.join("knn"))
        .with_disk_scanned_output(true);
    let start = Instant::now();
    let graph = vectors.build_cosine_knn_on(&opts, cluster.engine())?;
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
    let traffic = cluster.top_k_stats();
    if cluster.release_failures() != 0
        || traffic.result_bytes != 0
        || traffic.partition_receipts != 3
        || traffic.candidate_pages != 3 * nodes as u64
        || traffic.anchor_tasks != nodes as u64
    {
        return Err("unexpected Flight traffic".into());
    }
    cluster.unregister();
    drop(cluster);
    let reports = workers
        .into_iter()
        .map(Worker::report)
        .collect::<Result<Vec<_>>>()?;
    let catalog = graph
        .as_disk_catalog_arc()
        .ok_or("missing GraphAr catalog")?;
    if (catalog.num_nodes, catalog.num_edges, catalog.num_chunks) != (nodes, nodes * 2, nodes) {
        return Err("incorrect result shape".into());
    }
    for u in 0..nodes {
        let block = catalog.read_chunk(u)?;
        if (block.start_node, block.num_nodes) != (u, 1) {
            return Err("incorrect partition ownership".into());
        }
        let (ids, weights) = block.neighbors_of_global(u);
        let expected = (u % 3..nodes)
            .step_by(3)
            .filter(|&v| v != u)
            .take(2)
            .map(|v| v as u32);
        if !ids.iter().copied().eq(expected) || weights != [1.; 2] {
            return Err(format!("incorrect Top-K row {u}").into());
        }
    }
    println!(
        "{}",
        json!({"nodes":nodes,"dim":DIM,"os":env::consts::OS,"arch":env::consts::ARCH,
        "debug_assertions":cfg!(debug_assertions),"elapsed_ms":elapsed_ms,
        "traffic":traffic,"workers":reports})
    );
    Ok(())
}
