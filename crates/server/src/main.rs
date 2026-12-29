//! `tidegraphd`: Single-port native graph retrieval & distributed compute daemon (`mimalloc` + `tonic`)
//! co-hosting `TideGraphService` gRPC, `Apache Arrow Flight` (`FlightService` + peer `DoExchange`),
//! and HTTP `/readyz`, `/healthz`, & Prometheus `/metrics` endpoints.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::time::Duration;

use tg_core::{Error, Result};
use tg_distributed::normalize_peer_addr;
use tg_runtime::{Engine, ensure_builtin_backends};

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL_MIMALLOC: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(feature = "flight")]
enum TokenSubcommand {
    Create {
        addr: String,
        master_token: Option<String>,
        name: String,
        role: String,
        spaces: Vec<String>,
        ttl_sec: u64,
    },
    List {
        addr: String,
        master_token: Option<String>,
    },
    Revoke {
        addr: String,
        master_token: Option<String>,
        token_id: String,
    },
}

enum CliCommand {
    Serve(Box<ServeArgs>),
    Healthcheck {
        addr: String,
    },
    Ping {
        addr: String,
        token: Option<String>,
    },
    JoinToken,
    #[cfg(feature = "flight")]
    Token(TokenSubcommand),
}

struct ServeArgs {
    listen_addr: String,
    explicit_listen: bool,
    cache_dir: PathBuf,
    data_dir: Option<PathBuf>,
    meta_db_path: Option<PathBuf>,
    max_resident_spaces: usize,
    max_resident_bytes: Option<usize>,
    max_flight_bytes: Option<usize>,
    max_host_bytes: Option<usize>,
    max_scratch_bytes: Option<usize>,
    idle_ttl_sec: u64,
    local_engine: Engine,
    master_token: Option<String>,
    readonly_token: Option<String>,
    join_token: Option<String>,
    insecure_no_auth: bool,
}

fn print_help() {
    println!(
        "tidegraphd {} — TideGraph Unified gRPC & Apache Arrow Flight Compute Server\n\
         Usage:\n\
           tidegraphd [--listen 0.0.0.0:7687] [--token <master>] [--join-token <tgj_...>] [--meta-db ./meta.redb] [--cache-dir ./spaces]\n\
           tidegraphd token create [--role read|write|admin] [--space <glob>...] [--name <label>] [--ttl-sec <sec>] [--addr 127.0.0.1:7687] [--token <master>]\n\
           tidegraphd token list [--addr 127.0.0.1:7687] [--token <master>]\n\
           tidegraphd token revoke <token_id> [--addr 127.0.0.1:7687] [--token <master>]\n\
           tidegraphd join-token\n\
           tidegraphd healthcheck [--addr 127.0.0.1:7687]\n\
           tidegraphd ping [--addr 127.0.0.1:7687] [--token <secret>]\n\n\
           Flags (and equivalent environment variables):\n\
             --listen, -l <host:port>         Bind unified gRPC + Arrow Flight + /readyz + /metrics port\n\
                                              [env: TIDEGRAPH_LISTEN; defaults to 0.0.0.0:7687 with token, or 127.0.0.1:7687 without token]\n\
             --token, -t <secret>             Primary Master API Token (administers all spaces & mints scoped tg_... keys)\n\
                                              [env: TIDEGRAPH_TOKEN]\n\
             --readonly-token <secret>        Optional static global read-only token for zero-command Docker setups\n\
                                              [env: TIDEGRAPH_READONLY_TOKEN]\n\
             --join-token <tgj_secret>        Independent cluster worker mesh token dedicated strictly to Flight DoExchange\n\
                                              [env: TIDEGRAPH_JOIN_TOKEN]\n\
                                              [env: TIDEGRAPH_WORKER_PEERS=ip:port,ip:port for cross-process pull]\n\
             --insecure-no-auth               Explicitly allow unauthenticated binding on non-loopback interfaces (not recommended)\n\
                                              [env: TIDEGRAPH_INSECURE_NO_AUTH=1]\n\
             --meta-db <path>                 Embedded redb store for space dictionaries, watermarks, space manifests & hashed tokens\n\
                                              [env: TIDEGRAPH_META_DB]\n\
             --cache-dir <dir>                Directory for hibernated Arrow IPC space snapshots [env: TIDEGRAPH_CACHE_DIR]\n\
             --data-dir <dir>                 Filesystem sandbox root constraining RPC local file paths [env: TIDEGRAPH_DATA_DIR, default: --cache-dir]\n\
                                              [env: TIDEGRAPH_WORKER_SHARED_ROOT under --data-dir for direct worker reads]\n\
                                              [env: TIDEGRAPH_WORKER_OUTPUT_ROOT under --data-dir for new shared Top-K output chunks]\n\
                                              [env: TIDEGRAPH_WORKER_SCRATCH_DIR under --data-dir for private candidate spill files]\n\
                                              [env: TIDEGRAPH_WORKER_GRAPHAR_URIS JSON array of exact permitted object URIs]\n\
             --max-resident-spaces <N>        Max hot resident graph spaces before LRU mmap hibernation [env: TIDEGRAPH_MAX_RESIDENT_SPACES, default: 128]\n\
             --max-resident-bytes <size>      Max resident CSR heap budget (e.g. 4GB, 512MB) before LRU mmap hibernation [env: TIDEGRAPH_MAX_RESIDENT_BYTES]\n\
             --max-host-bytes <size>          Raw process budget for tracked allocations, 80% usable [env: TIDEGRAPH_MAX_HOST_BYTES]\n\
             --max-scratch-bytes <size>       Process scratch budget, 0 disables spilling [env: TIDEGRAPH_MAX_SCRATCH_BYTES]\n\
             --max-flight-bytes <size>        Process-wide worker DoExchange payload budget [env: TIDEGRAPH_MAX_FLIGHT_BYTES, default: 512MiB]\n\
             --idle-ttl-sec <seconds>         Idle seconds before resident spaces hibernate to Arrow IPC [env: TIDEGRAPH_IDLE_TTL_SEC, default: 1800]\n\
             --engine, -e <backend>           Default compute backend (auto|cpu|gpu|cuda|wgpu) [env: TIDEGRAPH_ENGINE, default: auto]\n\
             --version, -V                    Print version and exit\n\
             --help, -h                       Print usage and exit",
        env!("CARGO_PKG_VERSION")
    );
}

fn non_empty_env(var: &str) -> Option<String> {
    std::env::var(var)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn parse_cli() -> Result<CliCommand> {
    ensure_builtin_backends()?;
    let mut args = std::env::args().skip(1).peekable();

    let mut master_token = non_empty_env("TIDEGRAPH_TOKEN");
    let mut readonly_token = non_empty_env("TIDEGRAPH_READONLY_TOKEN");
    let mut join_token = non_empty_env("TIDEGRAPH_JOIN_TOKEN");

    let default_probe_addr = || -> Result<String> {
        if let Some(listen) = non_empty_env("TIDEGRAPH_LISTEN") {
            let clean = normalize_peer_addr(&listen)?;
            if let Some((_, port)) = clean.rsplit_once(':') {
                return Ok(format!("127.0.0.1:{}", port));
            }
        }
        Ok("127.0.0.1:7687".to_string())
    };

    if let Some(sub) = args.peek().map(String::as_str) {
        match sub {
            "join-token" => {
                let _ = args.next();
                if let Some(flag) = args.next() {
                    if flag == "--help" || flag == "-h" {
                        print_help();
                        std::process::exit(0);
                    }
                    return Err(Error::InvalidArgument(format!(
                        "unrecognized join-token argument '{}'",
                        flag
                    )));
                }
                return Ok(CliCommand::JoinToken);
            }
            "healthcheck" | "ping" => {
                let mode = args.next().unwrap_or_default();
                let mut addr = default_probe_addr()?;
                while let Some(flag) = args.next() {
                    match flag.as_str() {
                        "--addr" | "-a" | "--listen" | "-l" => {
                            addr = args.next().ok_or_else(|| {
                                Error::InvalidArgument("--addr requires <host:port>".into())
                            })?;
                        }
                        "--token" | "-t" => {
                            master_token = Some(args.next().ok_or_else(|| {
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
                        token: master_token.or(readonly_token).or(join_token),
                    }
                });
            }
            "token" => {
                let _ = args.next();
                let action = args.next().ok_or_else(|| {
                    Error::InvalidArgument(
                        "usage: tidegraphd token <create|list|revoke> [options]".into(),
                    )
                })?;
                if action == "--help" || action == "-h" {
                    print_help();
                    std::process::exit(0);
                }
                #[cfg(not(feature = "flight"))]
                return Err(Error::BackendNotAvailable {
                    backend: "flight".into(),
                    reason: "tidegraphd was compiled without `--features flight`".into(),
                });
                #[cfg(feature = "flight")]
                let mut addr = default_probe_addr()?;
                #[cfg(feature = "flight")]
                match action.as_str() {
                    "create" => {
                        let mut name = String::new();
                        let mut role = "read".to_string();
                        let mut spaces: Vec<String> = Vec::new();
                        let mut ttl_sec = 0_u64;
                        while let Some(flag) = args.next() {
                            match flag.as_str() {
                                "--addr" | "-a" => {
                                    addr = args.next().ok_or_else(|| {
                                        Error::InvalidArgument("--addr requires <host:port>".into())
                                    })?;
                                }
                                "--token" | "-t" => {
                                    master_token = Some(args.next().ok_or_else(|| {
                                        Error::InvalidArgument(
                                            "--token requires <master_secret>".into(),
                                        )
                                    })?);
                                }
                                "--name" | "-n" => {
                                    name = args.next().ok_or_else(|| {
                                        Error::InvalidArgument("--name requires <label>".into())
                                    })?;
                                }
                                "--role" | "-r" => {
                                    role = args.next().ok_or_else(|| {
                                        Error::InvalidArgument(
                                            "--role requires <read|write|admin>".into(),
                                        )
                                    })?;
                                }
                                "--space" | "--prefix" | "-s" => {
                                    let pat = args.next().ok_or_else(|| {
                                        Error::InvalidArgument(
                                            "--space requires <glob_pattern>".into(),
                                        )
                                    })?;
                                    for part in pat.split(',') {
                                        let trimmed = part.trim();
                                        if !trimmed.is_empty() {
                                            spaces.push(trimmed.to_string());
                                        }
                                    }
                                }
                                "--ttl-sec" | "--ttl" => {
                                    let raw = args.next().ok_or_else(|| {
                                        Error::InvalidArgument(
                                            "--ttl-sec requires <seconds>".into(),
                                        )
                                    })?;
                                    ttl_sec = raw.parse::<u64>().map_err(|e| {
                                        Error::InvalidArgument(format!("invalid --ttl-sec: {}", e))
                                    })?;
                                }
                                "--help" | "-h" => {
                                    print_help();
                                    std::process::exit(0);
                                }
                                other => {
                                    return Err(Error::InvalidArgument(format!(
                                        "unrecognized 'token create' argument '{}'",
                                        other
                                    )));
                                }
                            }
                        }
                        return Ok(CliCommand::Token(TokenSubcommand::Create {
                            addr,
                            master_token,
                            name,
                            role,
                            spaces,
                            ttl_sec,
                        }));
                    }
                    "list" | "ls" => {
                        while let Some(flag) = args.next() {
                            match flag.as_str() {
                                "--addr" | "-a" => {
                                    addr = args.next().ok_or_else(|| {
                                        Error::InvalidArgument("--addr requires <host:port>".into())
                                    })?;
                                }
                                "--token" | "-t" => {
                                    master_token = Some(args.next().ok_or_else(|| {
                                        Error::InvalidArgument(
                                            "--token requires <master_secret>".into(),
                                        )
                                    })?);
                                }
                                "--help" | "-h" => {
                                    print_help();
                                    std::process::exit(0);
                                }
                                other => {
                                    return Err(Error::InvalidArgument(format!(
                                        "unrecognized 'token list' argument '{}'",
                                        other
                                    )));
                                }
                            }
                        }
                        return Ok(CliCommand::Token(TokenSubcommand::List {
                            addr,
                            master_token,
                        }));
                    }
                    "revoke" | "rm" | "delete" => {
                        let mut token_id = String::new();
                        while let Some(flag) = args.next() {
                            match flag.as_str() {
                                "--addr" | "-a" => {
                                    addr = args.next().ok_or_else(|| {
                                        Error::InvalidArgument("--addr requires <host:port>".into())
                                    })?;
                                }
                                "--token" | "-t" => {
                                    master_token = Some(args.next().ok_or_else(|| {
                                        Error::InvalidArgument(
                                            "--token requires <master_secret>".into(),
                                        )
                                    })?);
                                }
                                "--id" => {
                                    token_id = args.next().ok_or_else(|| {
                                        Error::InvalidArgument("--id requires <token_id>".into())
                                    })?;
                                }
                                "--help" | "-h" => {
                                    print_help();
                                    std::process::exit(0);
                                }
                                positional
                                    if !positional.starts_with('-') && token_id.is_empty() =>
                                {
                                    token_id = positional.to_string();
                                }
                                other => {
                                    return Err(Error::InvalidArgument(format!(
                                        "unrecognized 'token revoke' argument '{}'",
                                        other
                                    )));
                                }
                            }
                        }
                        if token_id.trim().is_empty() {
                            return Err(Error::InvalidArgument(
                                "usage: tidegraphd token revoke <token_id> [--token <master>]"
                                    .into(),
                            ));
                        }
                        return Ok(CliCommand::Token(TokenSubcommand::Revoke {
                            addr,
                            master_token,
                            token_id,
                        }));
                    }
                    other => {
                        return Err(Error::InvalidArgument(format!(
                            "unknown token subcommand '{}' (expected create, list, or revoke)",
                            other
                        )));
                    }
                }
            }
            _ => {}
        }
    }

    let mut listen_addr: Option<String> = non_empty_env("TIDEGRAPH_LISTEN");
    let mut cache_dir = non_empty_env("TIDEGRAPH_CACHE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("tidegraphd_spaces"));
    let mut data_dir: Option<PathBuf> = non_empty_env("TIDEGRAPH_DATA_DIR").map(PathBuf::from);
    let mut meta_db_path: Option<PathBuf> = non_empty_env("TIDEGRAPH_META_DB").map(PathBuf::from);
    let mut max_resident_spaces = match non_empty_env("TIDEGRAPH_MAX_RESIDENT_SPACES") {
        Some(raw) => raw.parse::<usize>().map_err(|e| {
            Error::InvalidArgument(format!("invalid TIDEGRAPH_MAX_RESIDENT_SPACES: {}", e))
        })?,
        None => 128_usize,
    };
    let mut max_resident_bytes_raw = non_empty_env("TIDEGRAPH_MAX_RESIDENT_BYTES");
    let mut max_host_bytes_raw = non_empty_env("TIDEGRAPH_MAX_HOST_BYTES");
    let mut max_scratch_bytes_raw = non_empty_env("TIDEGRAPH_MAX_SCRATCH_BYTES");
    let mut max_flight_bytes_raw = non_empty_env("TIDEGRAPH_MAX_FLIGHT_BYTES");
    let mut idle_ttl_sec = match non_empty_env("TIDEGRAPH_IDLE_TTL_SEC") {
        Some(raw) => raw.parse::<u64>().map_err(|e| {
            Error::InvalidArgument(format!("invalid TIDEGRAPH_IDLE_TTL_SEC: {}", e))
        })?,
        None => 1800_u64,
    };
    let mut local_engine = match non_empty_env("TIDEGRAPH_ENGINE") {
        Some(raw) => Engine::parse_str(&raw)?,
        None => Engine::Auto,
    };
    let mut insecure_no_auth = matches!(
        non_empty_env("TIDEGRAPH_INSECURE_NO_AUTH").as_deref(),
        Some("1" | "true" | "TRUE" | "yes")
    );

    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--listen" | "-l" => {
                listen_addr = Some(args.next().ok_or_else(|| {
                    Error::InvalidArgument("--listen requires <host:port>".into())
                })?);
            }
            "--cache-dir" => {
                let raw = args.next().ok_or_else(|| {
                    Error::InvalidArgument("--cache-dir requires <dir_path>".into())
                })?;
                cache_dir = PathBuf::from(raw);
            }
            "--data-dir" => {
                let raw = args.next().ok_or_else(|| {
                    Error::InvalidArgument("--data-dir requires <dir_path>".into())
                })?;
                data_dir = Some(PathBuf::from(raw));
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
            "--max-resident-bytes" => {
                max_resident_bytes_raw = Some(args.next().ok_or_else(|| {
                    Error::InvalidArgument(
                        "--max-resident-bytes requires <size> (e.g. 4GB or 512MB)".into(),
                    )
                })?);
            }
            "--max-flight-bytes" | "--max-host-bytes" | "--max-scratch-bytes" => {
                let raw = args
                    .next()
                    .ok_or_else(|| Error::InvalidArgument(format!("{flag} requires <size>")))?;
                match flag.as_str() {
                    "--max-host-bytes" => max_host_bytes_raw = Some(raw),
                    "--max-scratch-bytes" => max_scratch_bytes_raw = Some(raw),
                    _ => max_flight_bytes_raw = Some(raw),
                }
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
                master_token =
                    Some(args.next().ok_or_else(|| {
                        Error::InvalidArgument("--token requires <secret>".into())
                    })?);
            }
            "--readonly-token" => {
                readonly_token = Some(args.next().ok_or_else(|| {
                    Error::InvalidArgument("--readonly-token requires <secret>".into())
                })?);
            }
            "--join-token" => {
                join_token = Some(args.next().ok_or_else(|| {
                    Error::InvalidArgument("--join-token requires <tgj_secret>".into())
                })?);
            }
            "--insecure-no-auth" => {
                insecure_no_auth = true;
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

    #[cfg(feature = "flight")]
    let parse_limit = |raw: Option<String>| {
        raw.as_deref()
            .map(tg_server::auth::parse_byte_budget)
            .transpose()
    };
    #[cfg(not(feature = "flight"))]
    let parse_limit = |_: Option<String>| -> Result<Option<usize>> { Ok(None) };
    let max_flight_bytes = parse_limit(max_flight_bytes_raw)?;
    let max_host_bytes = parse_limit(max_host_bytes_raw)?;
    let max_scratch_bytes = parse_limit(max_scratch_bytes_raw)?;
    let max_resident_bytes = parse_limit(max_resident_bytes_raw)?.filter(|&b| b > 0);

    let has_any_token = master_token.is_some() || readonly_token.is_some() || join_token.is_some();
    let explicit_listen = listen_addr.is_some();
    let default_bind = if has_any_token || insecure_no_auth {
        "0.0.0.0:7687"
    } else {
        "127.0.0.1:7687"
    };
    let primary = normalize_peer_addr(listen_addr.as_deref().unwrap_or(default_bind))?.to_string();

    Ok(CliCommand::Serve(Box::new(ServeArgs {
        listen_addr: primary,
        explicit_listen,
        cache_dir,
        data_dir,
        meta_db_path,
        max_resident_spaces,
        max_resident_bytes,
        max_flight_bytes,
        max_host_bytes,
        max_scratch_bytes,
        idle_ttl_sec,
        local_engine,
        master_token,
        readonly_token,
        join_token,
        insecure_no_auth,
    })))
}

fn run_healthcheck(addr: &str) -> Result<()> {
    let clean = normalize_peer_addr(addr)?;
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

    let clean = normalize_peer_addr(addr)?.to_string();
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
        if let Some(tok) = token
            && let Ok(v) = MetadataValue::try_from(format!("Bearer {}", tok))
        {
            req.metadata_mut().insert("authorization", v);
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

#[cfg(feature = "flight")]
fn run_token_cli(cmd: TokenSubcommand) -> Result<()> {
    use tg_server::grpc_service::pb::{
        CreateTokenRequest, CreateTokenResponse, ListTokensRequest, ListTokensResponse,
        RevokeTokenRequest, RevokeTokenResponse,
    };
    use tonic::client::Grpc;
    use tonic::codec::ProstCodec;
    use tonic::metadata::MetadataValue;
    use tonic::transport::Endpoint;

    let (addr_raw, master_opt) = match &cmd {
        TokenSubcommand::Create {
            addr, master_token, ..
        }
        | TokenSubcommand::List {
            addr, master_token, ..
        }
        | TokenSubcommand::Revoke {
            addr, master_token, ..
        } => (addr.as_str(), master_token.clone()),
    };
    let clean = normalize_peer_addr(addr_raw)?.to_string();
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

        let attach_auth = |meta: &mut tonic::metadata::MetadataMap| {
            if let Some(ref tok) = master_opt
                && let Ok(v) = MetadataValue::try_from(format!("Bearer {}", tok))
            {
                meta.insert("authorization", v);
            }
        };

        match cmd {
            TokenSubcommand::Create {
                name,
                role,
                spaces,
                ttl_sec,
                ..
            } => {
                let mut req = tonic::Request::new(CreateTokenRequest {
                    name,
                    role,
                    space_patterns: spaces,
                    ttl_sec,
                });
                attach_auth(req.metadata_mut());
                let path = http::uri::PathAndQuery::from_static(
                    "/tidegraph.v1.TideGraphService/CreateToken",
                );
                let resp: CreateTokenResponse = grpc
                    .unary(req, path, ProstCodec::default())
                    .await
                    .map_err(|st| Error::Runtime(format!("CreateToken RPC failed: {}", st)))?
                    .into_inner();
                let info = resp.info.unwrap_or_default();
                println!(
                    "{}",
                    serde_json::json!({
                        "token": resp.token,
                        "id": info.id,
                        "name": info.name,
                        "preview": info.token_preview,
                        "role": info.role,
                        "space_patterns": info.space_patterns,
                        "created_at_ms": info.created_at_ms,
                        "expires_at_ms": info.has_expiry.then_some(info.expires_at_ms),
                    })
                );
            }
            TokenSubcommand::List { .. } => {
                let mut req = tonic::Request::new(ListTokensRequest {});
                attach_auth(req.metadata_mut());
                let path = http::uri::PathAndQuery::from_static(
                    "/tidegraph.v1.TideGraphService/ListTokens",
                );
                let resp: ListTokensResponse = grpc
                    .unary(req, path, ProstCodec::default())
                    .await
                    .map_err(|st| Error::Runtime(format!("ListTokens RPC failed: {}", st)))?
                    .into_inner();
                let items: Vec<serde_json::Value> = resp
                    .tokens
                    .into_iter()
                    .map(|t| {
                        serde_json::json!({
                            "id": t.id,
                            "name": t.name,
                            "preview": t.token_preview,
                            "role": t.role,
                            "space_patterns": t.space_patterns,
                            "created_at_ms": t.created_at_ms,
                            "expires_at_ms": t.has_expiry.then_some(t.expires_at_ms),
                        })
                    })
                    .collect();
                println!("{}", serde_json::json!({ "tokens": items }));
            }
            TokenSubcommand::Revoke { token_id, .. } => {
                let mut req = tonic::Request::new(RevokeTokenRequest { token_id });
                attach_auth(req.metadata_mut());
                let path = http::uri::PathAndQuery::from_static(
                    "/tidegraph.v1.TideGraphService/RevokeToken",
                );
                let resp: RevokeTokenResponse = grpc
                    .unary(req, path, ProstCodec::default())
                    .await
                    .map_err(|st| Error::Runtime(format!("RevokeToken RPC failed: {}", st)))?
                    .into_inner();
                println!(
                    "{}",
                    serde_json::json!({
                        "token_id": resp.token_id,
                        "revoked": resp.revoked,
                    })
                );
            }
        }
        Ok(())
    })
}

fn run_join_token_gen() -> Result<()> {
    #[cfg(feature = "flight")]
    {
        let tok = tg_server::auth::generate_join_token()?;
        println!("{}", tok);
        Ok(())
    }
    #[cfg(not(feature = "flight"))]
    {
        Err(Error::BackendNotAvailable {
            backend: "flight".into(),
            reason: "tidegraphd was compiled without `--features flight`".into(),
        })
    }
}

fn run_serve(cli: ServeArgs) -> Result<()> {
    #[cfg(feature = "flight")]
    {
        use tg_server::auth::{AuthConfig, AuthManager, is_loopback_listen_addr};

        use tg_core::Resource::{Flight, Host, Scratch};
        for (resource, limit) in [
            (Host, cli.max_host_bytes),
            (Scratch(0), cli.max_scratch_bytes),
            (Flight, cli.max_flight_bytes),
        ] {
            if limit.is_some() {
                tg_core::process_budget().set_limit(resource, limit)?;
            }
        }
        let has_any_token =
            cli.master_token.is_some() || cli.readonly_token.is_some() || cli.join_token.is_some();

        // Guard against accidental unauthenticated exposure on non-loopback network interfaces:
        if !has_any_token && !is_loopback_listen_addr(&cli.listen_addr) {
            if !cli.insecure_no_auth {
                let hint = if cli.explicit_listen {
                    format!(
                        "refusing to bind non-loopback address '{}' without authentication",
                        cli.listen_addr
                    )
                } else {
                    "refusing to expose non-loopback interface without authentication".to_string()
                };
                return Err(Error::InvalidArgument(format!(
                    "{}: set TIDEGRAPH_TOKEN (--token <secret>), bind loopback (--listen 127.0.0.1:7687), or pass --insecure-no-auth",
                    hint
                )));
            }
            eprintln!(
                "tidegraphd WARNING: listening on non-loopback '{}' with --insecure-no-auth (ALL RPCs are unauthenticated!)",
                cli.listen_addr
            );
        }

        let meta_store = match cli.meta_db_path {
            Some(ref path) => {
                if let Some(parent) = path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    std::fs::create_dir_all(parent)?;
                }
                Some(tg_core::LocalMetaStore::open(path)?)
            }
            None => None,
        };

        let sandbox_dir = cli
            .data_dir
            .clone()
            .unwrap_or_else(|| cli.cache_dir.clone());
        let storage = tg_distributed::WorkerStorage::from_env(Some(&sandbox_dir))?;
        let auth = AuthManager::new(
            AuthConfig {
                master_token: cli.master_token.clone(),
                readonly_token: cli.readonly_token.clone(),
                join_token: cli.join_token.clone(),
                data_sandbox_dir: Some(sandbox_dir),
                block_ssrf_metadata: true,
            },
            meta_store.clone(),
        )?;

        let svc = tg_server::flight_service::TideGraphFlightService::with_production_config(
            cli.local_engine.clone(),
            meta_store,
            auth,
            cli.join_token.clone(),
            cli.cache_dir,
            cli.max_resident_spaces,
            cli.max_resident_bytes,
            (cli.idle_ttl_sec as i64).saturating_mul(1_000),
        )
        .with_worker_storage(storage)?;
        println!(
            "tidegraphd {} listening on {} (gRPC + Arrow Flight + /readyz + /metrics, engine={}, auth={})",
            env!("CARGO_PKG_VERSION"),
            cli.listen_addr,
            cli.local_engine.as_str(),
            svc.auth_manager().mode_summary(),
        );
        tg_server::flight_service::serve_flight_blocking(&cli.listen_addr, svc)
    }

    #[cfg(not(feature = "flight"))]
    {
        let _ = (
            cli.listen_addr,
            cli.explicit_listen,
            cli.cache_dir,
            cli.data_dir,
            cli.meta_db_path,
            cli.max_resident_spaces,
            cli.max_resident_bytes,
            cli.max_flight_bytes,
            cli.max_host_bytes,
            cli.max_scratch_bytes,
            cli.idle_ttl_sec,
            cli.local_engine,
            cli.master_token,
            cli.readonly_token,
            cli.join_token,
            cli.insecure_no_auth,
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
        CliCommand::Serve(args) => run_serve(*args),
        CliCommand::Healthcheck { addr } => run_healthcheck(&addr),
        CliCommand::Ping { addr, token } => run_grpc_ping(&addr, token),
        CliCommand::JoinToken => run_join_token_gen(),
        #[cfg(feature = "flight")]
        CliCommand::Token(sub) => run_token_cli(sub),
    });
    if let Err(err) = res {
        eprintln!("tidegraphd error: {}", err);
        std::process::exit(1);
    }
}
