//! `tidegraphd`: Single-port native graph retrieval & distributed compute daemon (`mimalloc` + `tonic`)
//! co-hosting `TideGraphService` gRPC, `Apache Arrow Flight` (`FlightService` + peer `DoExchange`),
//! and HTTP `/readyz` & `/healthz` probes.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::time::Duration;

use tg_core::{Error, LocalMetaStore, Result};
use tg_distributed::normalize_peer_addr;
use tg_runtime::{Engine, ensure_builtin_backends};

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

enum CliCommand {
    Serve(ServeArgs),
    Healthcheck { addr: String },
    Ping { addr: String, token: Option<String> },
}

struct ServeArgs {
    listen_addr: String,
    secondary_listen_addr: Option<String>,
    cache_dir: PathBuf,
    meta_db_path: Option<PathBuf>,
    max_resident_spaces: usize,
    idle_ttl_sec: u64,
    local_engine: Engine,
    auth_token: Option<String>,
}

fn print_help() {
    println!(
        "tidegraphd {} — TideGraph Unified gRPC & Apache Arrow Flight Compute Server\n\
         Usage:\n\
           tidegraphd [--listen 0.0.0.0:7687] [--meta-db ./meta.redb] [--cache-dir ./cache] [--engine auto|cpu|gpu|cuda|wgpu] [--token <secret>]\n\
           tidegraphd healthcheck [--addr 127.0.0.1:7687]\n\
           tidegraphd ping [--addr 127.0.0.1:7687] [--token <secret>]\n\n\
           Flags (and equivalent environment variables):\n\
             --listen, -l <host:port>         Bind unified TideGraphService gRPC + Arrow Flight + /readyz port [env: TIDEGRAPH_LISTEN, default: 0.0.0.0:7687]\n\
             --flight-listen, -f <host:port>  Alias for --listen (binds secondary port if both differ)\n\
             --meta-db <path>                 Embedded redb store for space UUID<->u32 dictionaries & watermarks [env: TIDEGRAPH_META_DB]\n\
             --cache-dir <dir>                Directory for hibernated Arrow IPC space snapshots [env: TIDEGRAPH_CACHE_DIR]\n\
             --max-resident-spaces <N>        Max resident hot graph spaces before LRU mmap hibernation [env: TIDEGRAPH_MAX_RESIDENT_SPACES, default: 128]\n\
             --idle-ttl-sec <seconds>         Idle seconds before resident spaces hibernate to Arrow IPC [env: TIDEGRAPH_IDLE_TTL_SEC, default: 1800]\n\
             --engine, -e <backend>           Default compute backend (auto|cpu|gpu|cuda|wgpu) [env: TIDEGRAPH_ENGINE, default: auto]\n\
             --token, -t <secret>             Shared Bearer authentication token [env: TIDEGRAPH_CLUSTER_TOKEN / TIDEGRAPH_TOKEN]\n\
             --version, -V                    Print version and exit\n\
             --help, -h                       Print usage and exit",
        env!("CARGO_PKG_VERSION")
    );
}

fn parse_cli() -> Result<CliCommand> {
    ensure_builtin_backends();
    let mut args = std::env::args().skip(1).peekable();

    let mut auth_token = std::env::var("TIDEGRAPH_CLUSTER_TOKEN")
        .or_else(|_| std::env::var("TIDEGRAPH_TOKEN"))
        .ok()
        .filter(|s| !s.is_empty());

    let default_probe_addr = || -> String {
        if let Ok(a) = std::env::var("TIDEGRAPH_HEALTHCHECK_ADDR")
            && !a.trim().is_empty()
        {
            return a;
        }
        if let Ok(listen) = std::env::var("TIDEGRAPH_LISTEN") {
            let clean = normalize_peer_addr(&listen);
            if let Some((_, port)) = clean.rsplit_once(':') {
                return format!("127.0.0.1:{}", port);
            }
        }
        "127.0.0.1:7687".to_string()
    };

    if let Some(sub) = args.peek().map(String::as_str)
        && (sub == "healthcheck" || sub == "ping")
    {
        let mode = args.next().unwrap_or_default();
        let mut addr = default_probe_addr();
        while let Some(flag) = args.next() {
            match flag.as_str() {
                "--addr" | "-a" | "--listen" | "-l" | "--flight-listen" | "-f" => {
                    addr = args.next().ok_or_else(|| {
                        Error::InvalidArgument("--addr requires <host:port>".into())
                    })?;
                }
                "--token" | "-t" => {
                    auth_token = Some(args.next().ok_or_else(|| {
                        Error::InvalidArgument("--token requires <secret>".into())
                    })?);
                }
                "--help" | "-h" => {
                    print_help();
                    std::process::exit(0);
                }
                other => {
                    return Err(Error::InvalidArgument(format!(
                        "unrecognized {} argument '{}'",
                        mode, other
                    )));
                }
            }
        }
        return Ok(if mode == "healthcheck" {
            CliCommand::Healthcheck { addr }
        } else {
            CliCommand::Ping {
                addr,
                token: auth_token,
            }
        });
    }

    let mut listen_addr: Option<String> = std::env::var("TIDEGRAPH_LISTEN")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let mut flight_listen_addr: Option<String> = None;
    let mut cache_dir = std::env::var("TIDEGRAPH_CACHE_DIR")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("tidegraphd_spaces"));
    let mut meta_db_path: Option<PathBuf> = std::env::var("TIDEGRAPH_META_DB")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let mut max_resident_spaces = match std::env::var("TIDEGRAPH_MAX_RESIDENT_SPACES") {
        Ok(raw) if !raw.trim().is_empty() => raw.trim().parse::<usize>().map_err(|e| {
            Error::InvalidArgument(format!("invalid TIDEGRAPH_MAX_RESIDENT_SPACES: {}", e))
        })?,
        _ => 128_usize,
    };
    let mut idle_ttl_sec = match std::env::var("TIDEGRAPH_IDLE_TTL_SEC") {
        Ok(raw) if !raw.trim().is_empty() => raw.trim().parse::<u64>().map_err(|e| {
            Error::InvalidArgument(format!("invalid TIDEGRAPH_IDLE_TTL_SEC: {}", e))
        })?,
        _ => 1800_u64,
    };
    let mut local_engine = match std::env::var("TIDEGRAPH_ENGINE") {
        Ok(raw) if !raw.trim().is_empty() => Engine::parse_str(raw.trim())?,
        _ => Engine::Auto,
    };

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
            "--cache-dir" => {
                let raw = args.next().ok_or_else(|| {
                    Error::InvalidArgument("--cache-dir requires <dir_path>".into())
                })?;
                cache_dir = PathBuf::from(raw);
            }
            "--meta-db" => {
                let raw = args.next().ok_or_else(|| {
                    Error::InvalidArgument("--meta-db requires <redb_path>".into())
                })?;
                meta_db_path = Some(PathBuf::from(raw));
            }
            "--max-resident-spaces" => {
                let raw = args.next().ok_or_else(|| {
                    Error::InvalidArgument("--max-resident-spaces requires <N>".into())
                })?;
                max_resident_spaces = raw.parse::<usize>().map_err(|e| {
                    Error::InvalidArgument(format!("invalid --max-resident-spaces: {}", e))
                })?;
            }
            "--idle-ttl-sec" => {
                let raw = args.next().ok_or_else(|| {
                    Error::InvalidArgument("--idle-ttl-sec requires <seconds>".into())
                })?;
                idle_ttl_sec = raw.parse::<u64>().map_err(|e| {
                    Error::InvalidArgument(format!("invalid --idle-ttl-sec: {}", e))
                })?;
            }
            "--engine" | "-e" => {
                let raw = args.next().ok_or_else(|| {
                    Error::InvalidArgument("--engine requires <auto|cpu|gpu|cuda|wgpu>".into())
                })?;
                local_engine = Engine::parse_str(&raw)?;
            }
            "--token" | "-t" => {
                auth_token =
                    Some(args.next().ok_or_else(|| {
                        Error::InvalidArgument("--token requires <secret>".into())
                    })?);
            }
            "--version" | "-V" => {
                println!("tidegraphd {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "--help" | "-h" => {
                print_help();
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

    let (primary, secondary) = match (listen_addr, flight_listen_addr) {
        (Some(a), Some(b)) if normalize_peer_addr(&a) != normalize_peer_addr(&b) => (
            normalize_peer_addr(&a).to_string(),
            Some(normalize_peer_addr(&b).to_string()),
        ),
        (Some(a), _) => (normalize_peer_addr(&a).to_string(), None),
        (None, Some(b)) => (normalize_peer_addr(&b).to_string(), None),
        (None, None) => ("0.0.0.0:7687".to_string(), None),
    };

    Ok(CliCommand::Serve(ServeArgs {
        listen_addr: primary,
        secondary_listen_addr: secondary,
        cache_dir,
        meta_db_path,
        max_resident_spaces,
        idle_ttl_sec,
        local_engine,
        auth_token,
    }))
}

fn run_healthcheck(addr: &str) -> Result<()> {
    let clean = normalize_peer_addr(addr);
    let sock_addr: std::net::SocketAddr = clean.parse().map_err(|e| {
        Error::InvalidArgument(format!("invalid healthcheck address '{}': {}", clean, e))
    })?;
    let mut stream = TcpStream::connect_timeout(&sock_addr, Duration::from_secs(3))?;
    stream.set_read_timeout(Some(Duration::from_secs(3)))?;
    stream.set_write_timeout(Some(Duration::from_secs(3)))?;
    let req = format!(
        "GET /readyz HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n\r\n",
        clean
    );
    stream.write_all(req.as_bytes())?;
    let mut resp = String::new();
    stream.read_to_string(&mut resp)?;
    if !resp.starts_with("HTTP/1.1 200") && !resp.starts_with("HTTP/1.0 200") {
        return Err(Error::Runtime(format!(
            "readyz probe returned non-200 response: {}",
            resp.lines().next().unwrap_or_default()
        )));
    }
    let body = resp
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.trim())
        .unwrap_or(resp.trim());
    println!("{}", body);
    Ok(())
}

#[cfg(feature = "flight")]
fn run_grpc_ping(addr: &str, token: Option<String>) -> Result<()> {
    use tg_server::grpc_service::pb::{PingRequest, PingResponse};
    use tonic::client::Grpc;
    use tonic::codec::ProstCodec;
    use tonic::metadata::MetadataValue;
    use tonic::transport::Endpoint;

    let clean = normalize_peer_addr(addr).to_string();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| Error::Runtime(e.to_string()))?;

    rt.block_on(async move {
        let ep = Endpoint::from_shared(format!("http://{}", clean))
            .map_err(|e| Error::InvalidArgument(e.to_string()))?;
        let channel = ep
            .connect()
            .await
            .map_err(|e| Error::Runtime(format!("connect '{}' failed: {}", clean, e)))?;
        let mut grpc = Grpc::new(channel);
        grpc.ready()
            .await
            .map_err(|e| Error::Runtime(format!("gRPC channel not ready: {}", e)))?;
        let mut req = tonic::Request::new(PingRequest {});
        if let Some(tok) = token {
            if let Ok(v) = MetadataValue::try_from(format!("Bearer {}", tok)) {
                req.metadata_mut().insert("authorization", v);
            }
        }
        let path = http::uri::PathAndQuery::from_static("/tidegraph.v1.TideGraphService/Ping");
        let resp: PingResponse = grpc
            .unary(req, path, ProstCodec::default())
            .await
            .map_err(|st| Error::Runtime(format!("Ping RPC failed: {}", st)))?
            .into_inner();
        let json = serde_json::json!({
            "status": resp.status,
            "version": resp.version,
            "engine": resp.engine,
            "spaces": resp.spaces,
            "graphs": resp.graphs,
            "has_postgres": resp.has_postgres,
            "has_redb": resp.has_redb,
            "has_object_store": resp.has_object_store,
            "has_meta_store": resp.has_meta_store,
        });
        println!("{}", json);
        Ok(())
    })
}

#[cfg(not(feature = "flight"))]
fn run_grpc_ping(_addr: &str, _token: Option<String>) -> Result<()> {
    Err(Error::BackendNotAvailable {
        backend: "flight".into(),
        reason: "tidegraphd was compiled without `--features flight`".into(),
    })
}

fn run_serve(cli: ServeArgs) -> Result<()> {
    let meta_store = match cli.meta_db_path {
        Some(ref path) => {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            Some(LocalMetaStore::open(path)?)
        }
        None => None,
    };

    #[cfg(feature = "flight")]
    {
        let svc = tg_server::flight_service::TideGraphFlightService::with_space_config(
            cli.local_engine.clone(),
            meta_store,
            cli.auth_token.clone(),
            cli.cache_dir,
            cli.max_resident_spaces,
            (cli.idle_ttl_sec as i64).saturating_mul(1_000),
        );
        let _secondary_handle = match cli.secondary_listen_addr {
            Some(ref sec_addr) => Some(tg_server::flight_service::start_flight_server(
                sec_addr,
                svc.clone(),
            )?),
            None => None,
        };
        println!(
            "tidegraphd {} listening on {} (gRPC + Arrow Flight + /readyz, engine={}, auth={})",
            env!("CARGO_PKG_VERSION"),
            cli.listen_addr,
            cli.local_engine.as_str(),
            if cli.auth_token.is_some() {
                "bearer"
            } else {
                "open"
            }
        );
        tg_server::flight_service::serve_flight_blocking(&cli.listen_addr, svc)
    }

    #[cfg(not(feature = "flight"))]
    {
        let _ = (
            cli.listen_addr,
            cli.secondary_listen_addr,
            cli.cache_dir,
            cli.max_resident_spaces,
            cli.idle_ttl_sec,
            cli.local_engine,
            cli.auth_token,
            meta_store,
        );
        Err(Error::BackendNotAvailable {
            backend: "flight".into(),
            reason: "tidegraphd requires `--features flight` (enabled by default on tg-server)"
                .into(),
        })
    }
}

fn main() {
    let res = parse_cli().and_then(|cmd| match cmd {
        CliCommand::Serve(args) => run_serve(args),
        CliCommand::Healthcheck { addr } => run_healthcheck(&addr),
        CliCommand::Ping { addr, token } => run_grpc_ping(&addr, token),
    });
    if let Err(err) = res {
        eprintln!("tidegraphd error: {}", err);
        std::process::exit(1);
    }
}
