//! `tidegraphd`: Single-process lightweight peer-to-peer distributed worker (`TGD1` raw TCP)
//! and standard `Apache Arrow Flight` (gRPC) graph analytics server (`--flight-listen`).

use std::path::PathBuf;

use tg_core::{Error, LocalMetaStore, Result};
use tg_distributed::WorkerServer;
use tg_runtime::{Engine, ensure_builtin_backends};

struct CliArgs {
    listen_addr: Option<String>,
    flight_listen_addr: Option<String>,
    meta_db_path: Option<PathBuf>,
    local_engine: Engine,
    auth_token: Option<String>,
}

fn parse_args() -> Result<CliArgs> {
    ensure_builtin_backends();
    let mut listen_addr: Option<String> = None;
    let mut flight_listen_addr: Option<String> = None;
    let mut meta_db_path: Option<PathBuf> = None;
    let mut local_engine = Engine::Auto;
    let mut auth_token = std::env::var("TIDEGRAPH_CLUSTER_TOKEN")
        .ok()
        .filter(|s| !s.is_empty());

    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--listen" | "-l" => {
                listen_addr = Some(args.next().ok_or_else(|| {
                    Error::InvalidArgument("--listen requires <host:port>".into())
                })?);
            }
            "--flight-listen" | "-f" => {
                flight_listen_addr = Some(args.next().ok_or_else(|| {
                    Error::InvalidArgument("--flight-listen requires <host:port>".into())
                })?);
            }
            "--meta-db" => {
                let raw = args.next().ok_or_else(|| {
                    Error::InvalidArgument("--meta-db requires <redb_path>".into())
                })?;
                meta_db_path = Some(PathBuf::from(raw));
            }
            "--engine" | "-e" => {
                let raw = args.next().ok_or_else(|| {
                    Error::InvalidArgument("--engine requires <auto|cpu|gpu|cuda|wgpu>".into())
                })?;
                local_engine = Engine::parse_str(&raw)?;
            }
            "--token" | "-t" => {
                let tok = args
                    .next()
                    .ok_or_else(|| Error::InvalidArgument("--token requires <secret>".into()))?;
                auth_token = Some(tok);
            }
            "--version" | "-V" => {
                println!("tidegraphd {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "--help" | "-h" => {
                println!(
                    "tidegraphd {} — TideGraph Distributed Worker & Apache Arrow Flight Server\n\
                     Usage: tidegraphd [--listen 0.0.0.0:7687] [--flight-listen 0.0.0.0:8815] [--meta-db ./meta.redb] [--engine auto|cpu|gpu|cuda|wgpu] [--token <secret>]\n\
                     Flags: --listen, -l         Bind peer-to-peer distributed superstep worker (default 0.0.0.0:7687 when --flight-listen is omitted)\n\
                            --flight-listen, -f  Bind standard Apache Arrow Flight gRPC service (`--features flight`)\n\
                            --meta-db <path>     Open embedded pure-Rust redb store for vertex ID dictionary & delta log (`--features redb`)\n\
                            --engine, -e         Default compute backend (auto|cpu|gpu|cuda|wgpu)\n\
                            --token, -t          Shared authentication token (also checks Authorization: Bearer <token>)\n\
                            --version, -V        Print version and exit\n\
                            --help, -h           Print usage and exit\n\
                     Env:   TIDEGRAPH_CLUSTER_TOKEN=<secret>",
                    env!("CARGO_PKG_VERSION")
                );
                std::process::exit(0);
            }
            other => {
                return Err(Error::InvalidArgument(format!(
                    "unrecognized argument '{}'",
                    other
                )));
            }
        }
    }

    if listen_addr.is_none() && flight_listen_addr.is_none() {
        listen_addr = Some("0.0.0.0:7687".to_string());
    }

    Ok(CliArgs {
        listen_addr,
        flight_listen_addr,
        meta_db_path,
        local_engine,
        auth_token,
    })
}

fn run_daemon(cli: CliArgs) -> Result<()> {
    let meta_store = match cli.meta_db_path {
        Some(ref path) => Some(LocalMetaStore::open(path)?),
        None => None,
    };

    if let Some(flight_addr) = cli.flight_listen_addr {
        #[cfg(feature = "flight")]
        {
            if let Some(peer_addr) = cli.listen_addr {
                let peer_engine = cli.local_engine.clone();
                let peer_token = cli.auth_token.clone();
                std::thread::spawn(move || {
                    if let Err(err) =
                        WorkerServer::serve_blocking_with_token(&peer_addr, peer_engine, peer_token)
                    {
                        eprintln!("tidegraphd peer worker error: {}", err);
                    }
                });
            }
            let svc = tg_server::flight_service::TideGraphFlightService::new(
                cli.local_engine,
                meta_store,
                cli.auth_token,
            );
            return tg_server::flight_service::serve_flight_blocking(&flight_addr, svc);
        }
        #[cfg(not(feature = "flight"))]
        {
            let _ = (&flight_addr, &meta_store);
            return Err(Error::BackendNotAvailable {
                backend: "flight".into(),
                reason: "tidegraphd was compiled without `--features flight`".into(),
            });
        }
    }

    let _ = meta_store;
    let peer_addr = cli
        .listen_addr
        .unwrap_or_else(|| "0.0.0.0:7687".to_string());
    WorkerServer::serve_blocking_with_token(&peer_addr, cli.local_engine, cli.auth_token)
}

fn main() {
    if let Err(err) = parse_args().and_then(run_daemon) {
        eprintln!("tidegraphd fatal error: {}", err);
        std::process::exit(1);
    }
}
