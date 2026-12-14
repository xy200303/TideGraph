//! `tidegraphd`: Single-process, zero-daemon peer-to-peer distributed worker (`std::net` raw TCP).

use tg_core::{Error, Result};
use tg_distributed::WorkerServer;
use tg_runtime::{Engine, ensure_builtin_backends};

struct CliArgs {
    listen_addr: String,
    local_engine: Engine,
}

fn parse_args() -> Result<CliArgs> {
    ensure_builtin_backends();
    let mut listen_addr = "0.0.0.0:7687".to_string();
    let mut local_engine = Engine::Auto;

    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--listen" | "-l" => {
                listen_addr = args.next().ok_or_else(|| {
                    Error::InvalidArgument("--listen requires <host:port>".into())
                })?;
            }
            "--engine" | "-e" => {
                let raw = args.next().ok_or_else(|| {
                    Error::InvalidArgument("--engine requires <auto|cpu|gpu|cuda|wgpu>".into())
                })?;
                local_engine = Engine::parse_str(&raw)?;
            }
            "--help" | "-h" => {
                println!(
                    "tidegraphd — TideGraph Single-Process Distributed Worker\n\
                     Usage: tidegraphd [--listen 0.0.0.0:7687] [--engine auto|cpu|gpu|cuda|wgpu]"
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

    Ok(CliArgs {
        listen_addr,
        local_engine,
    })
}

fn main() {
    if let Err(err) = parse_args()
        .and_then(|cli| WorkerServer::serve_blocking(&cli.listen_addr, cli.local_engine))
    {
        eprintln!("tidegraphd fatal error: {}", err);
        std::process::exit(1);
    }
}
