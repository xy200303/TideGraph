//! `tidegraphd`: Standalone lightweight Arrow Flight ring worker daemon with token-bucket QoS limiting.

use std::net::SocketAddr;
use std::path::PathBuf;

use tidegraph_core::{load_tile_arrow_ipc_mmap, Result, TideGraphError};
use tidegraph_runtime::RingFlightService;

struct CliArgs {
    listen_addr: String,
    max_net_bw_bps: u64,
    preload_shards: Vec<(u32, PathBuf)>,
}

fn parse_args() -> Result<CliArgs> {
    let mut listen_addr = "127.0.0.1:9000".to_string();
    let mut max_net_bw_bps: u64 = 150 * 1024 * 1024; // 150 MiB/s default
    let mut preload_shards = Vec::new();

    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--listen" => {
                listen_addr = args.next().ok_or_else(|| {
                    TideGraphError::InvalidArgument("--listen requires <host:port>".into())
                })?;
            }
            "--max-net-bw-bps" => {
                let raw = args.next().ok_or_else(|| {
                    TideGraphError::InvalidArgument("--max-net-bw-bps requires <u64>".into())
                })?;
                max_net_bw_bps = raw.parse::<u64>().map_err(|e| {
                    TideGraphError::InvalidArgument(format!("invalid --max-net-bw-bps: {}", e))
                })?;
            }
            "--shard" => {
                let spec = args.next().ok_or_else(|| {
                    TideGraphError::InvalidArgument(
                        "--shard requires <tile_id>=<ipc_prefix>".into(),
                    )
                })?;
                let (id_str, path_str) = spec.split_once('=').ok_or_else(|| {
                    TideGraphError::InvalidArgument("--shard must match <id>=<path>".into())
                })?;
                let tile_id = id_str.parse::<u32>().map_err(|e| {
                    TideGraphError::InvalidArgument(format!("invalid shard tile_id: {}", e))
                })?;
                preload_shards.push((tile_id, PathBuf::from(path_str)));
            }
            "--help" | "-h" => {
                println!(
                    "tidegraphd — TideGraph Arrow Flight Ring Worker\n\
                     Usage: tidegraphd [--listen 0.0.0.0:9000] [--max-net-bw-bps 157286400] [--shard 0=./shard_0]"
                );
                std::process::exit(0);
            }
            other => {
                return Err(TideGraphError::InvalidArgument(format!(
                    "unrecognized argument '{}'",
                    other
                )));
            }
        }
    }

    Ok(CliArgs {
        listen_addr,
        max_net_bw_bps,
        preload_shards,
    })
}

#[tokio::main]
async fn main() {
    if let Err(err) = run_daemon().await {
        eprintln!("tidegraphd fatal error: {}", err);
        std::process::exit(1);
    }
}

async fn run_daemon() -> Result<()> {
    let cli = parse_args()?;
    let addr: SocketAddr = cli
        .listen_addr
        .parse()
        .map_err(|e| TideGraphError::InvalidArgument(format!("invalid socket address: {}", e)))?;

    let service = RingFlightService::new(cli.max_net_bw_bps);
    for (tile_id, path) in &cli.preload_shards {
        let shard = load_tile_arrow_ipc_mmap(path)?;
        service.insert_shard(*tile_id, shard)?;
    }

    println!(
        "tidegraphd listening on {} (max_net_bw_bps={} B/s, preloaded_shards={})",
        addr,
        cli.max_net_bw_bps,
        cli.preload_shards.len()
    );

    tonic::transport::Server::builder()
        .add_service(service.into_server())
        .serve(addr)
        .await
        .map_err(|e| TideGraphError::Runtime(format!("Flight server error: {}", e)))?;

    Ok(())
}
