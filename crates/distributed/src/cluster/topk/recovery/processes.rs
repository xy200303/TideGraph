//! Local runs create isolated loopback processes. In an external run each
//! host starts its own supervisor. Only fixed phase markers, port numbers
//! and counters use the administrator's private shared directory.
use super::{PHASES, TILES, build, commits, serve};
use crate::TransportStats;
use std::{
    env, fs,
    net::SocketAddr,
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};
use tg_core::{
    Error, Result,
    artifact::{check_entry, staging_dir, write_new},
};

const ROLE: &str = "TG_TEST_RECOVERY_ROLE";
const ROOT: &str = "TG_TEST_RECOVERY_ROOT";
const PEERS: &str = "TG_TEST_RECOVERY_PEERS";
const CHILD: &str = "TG_TEST_RECOVERY_CHILD";
const TEST: &str = "cluster::topk::recovery::flight_partition_restart";
const LIMIT: Duration = Duration::from_secs(120);

fn invalid(reason: &str) -> Error {
    Error::InvalidArgument(format!("recovery test: {reason}"))
}

pub(super) fn mark(root: &Path, name: &str) -> Result<()> {
    fs::create_dir(root.join(name))?;
    Ok(())
}

pub(super) fn wait(root: &Path, path: &Path) -> Result<()> {
    let started = Instant::now();
    while !path.try_exists()? {
        if root.join("failed").try_exists()? || started.elapsed() > LIMIT {
            return Err(invalid("peer failed or phase timed out"));
        }
        thread::sleep(Duration::from_millis(40));
    }
    check_entry(path, true)
}

pub(super) struct Session {
    pub root: PathBuf,
    peers: Option<[SocketAddr; 2]>,
}

fn external_peers(raw: &str) -> Result<[SocketAddr; 2]> {
    let parse = |s: &str| {
        s.parse::<SocketAddr>()
            .map_err(|_| invalid("expected two numeric endpoints"))
    };
    let (a, b) = raw
        .split_once(',')
        .ok_or_else(|| invalid("missing worker pair"))?;
    let pair = [parse(a)?, parse(b)?];
    let ip = |peer: SocketAddr| peer.ip().to_canonical();
    if ip(pair[0]) == ip(pair[1])
        || pair.iter().any(|&p| {
            let addr = ip(p);
            addr.is_unspecified() || addr.is_loopback() || addr.is_multicast() || p.port() == 0
        })
    {
        return Err(invalid(
            "external workers need distinct non-loopback IPs and fixed ports",
        ));
    }
    Ok(pair)
}

#[test]
fn external_configuration_cannot_default_to_loopback_or_duplicate_peers() -> Result<()> {
    for raw in [
        "",
        "localhost:123,example:456",
        "127.0.0.1:1,127.0.0.2:2",
        "192.0.2.1:1,192.0.2.1:2",
        "192.0.2.1:1,[::ffff:192.0.2.1]:2",
        "192.0.2.1:1,0.0.0.0:3",
        "192.0.2.1:1,[::1]:4",
        "192.0.2.1:1,192.0.2.2:0",
    ] {
        assert!(external_peers(raw).is_err());
    }
    // Parse documentation addresses only. Never contact them.
    assert_eq!(external_peers("192.0.2.1:5,192.0.2.2:6")?[1].port(), 6);
    Ok(())
}

impl Session {
    fn mode(&self) -> &'static str {
        if self.peers.is_some() {
            "external"
        } else {
            "loopback"
        }
    }

    pub fn token(&self) -> Result<String> {
        if self.peers.is_none() {
            return Ok("isolated-loopback-test".into());
        }
        env::var("TIDEGRAPH_JOIN_TOKEN")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| invalid("set a dedicated test join token on each participant"))
    }
    pub fn bind(&self, rank: usize) -> String {
        self.peers
            .map_or_else(|| "127.0.0.1:0".to_owned(), |pair| pair[rank].to_string())
    }
    pub fn endpoints(&self, dir: &Path) -> Result<Vec<String>> {
        if let Some(peers) = self.peers {
            return Ok(peers.map(|p| p.to_string()).to_vec());
        }
        (0..2)
            .map(|rank| {
                let port = fs::read_to_string(dir.join(format!("port-{rank}")))?
                    .parse::<u16>()
                    .map_err(|_| invalid("invalid test port"))?;
                Ok(format!("127.0.0.1:{port}"))
            })
            .collect()
    }

    fn launch(&self, role: &str, phase: &str) -> Result<()> {
        let crash = role == "worker-1" && phase == "tile";
        let mut cmd = Command::new(env::current_exe()?);
        cmd.args(["--exact", TEST, "--nocapture"])
            .env(ROOT, &self.root)
            .env(ROLE, role)
            .env(CHILD, phase)
            .env_remove("TG_TEST_PARTITION_COMMIT_EXIT")
            .env_remove("TG_TEST_PARTITION_COMMIT_ROOT");
        if self.peers.is_none() {
            cmd.env_remove(PEERS);
        }
        if crash {
            cmd.env("TG_TEST_PARTITION_COMMIT_EXIT", "tile");
        }
        let mut child = cmd.spawn()?;
        let started = Instant::now();
        let code = loop {
            if let Some(status) = child.try_wait()? {
                break status.code();
            }
            if started.elapsed() > LIMIT || self.root.join("failed").try_exists()? {
                let _ = child.kill();
                child.wait()?;
                return Err(invalid("test child stopped or timed out"));
            }
            thread::sleep(Duration::from_millis(40));
        };
        let expected = if crash {
            41
        } else if phase == "manifest" && role == "controller" {
            42
        } else {
            0
        };
        if code != Some(expected) {
            return Err(Error::Runtime(format!(
                "{role}/{phase}: exit {code:?}, expected {expected}"
            )));
        }
        Ok(())
    }

    fn worker(&self, role: &str) -> Result<()> {
        mark(&self.root, role)?;
        for phase in PHASES {
            let dir = self.root.join(phase);
            wait(&self.root, &dir)?;
            self.launch(role, phase)?;
            mark(&dir, &format!("{role}-exited"))?;
        }
        Ok(())
    }

    fn controller(&self) -> Result<()> {
        let output = self.root.join("output");
        fs::create_dir(&output)?;
        let mut previous = super::Commits::new();
        let mut reports = Vec::new();
        for phase in PHASES {
            let dir = self.root.join(phase);
            fs::create_dir(&dir)?;
            for rank in 0..2 {
                wait(&self.root, &dir.join(format!("ready-{rank}")))?;
                if fs::read_to_string(dir.join(format!("bind-{rank}")))? != self.mode() {
                    return Err(invalid("incorrect worker address class"));
                }
            }
            self.launch("controller", phase)?;
            mark(&dir, "stop")?;
            for rank in 0..2 {
                wait(&self.root, &dir.join(format!("worker-{rank}-exited")))?;
            }
            let report: serde_json::Value =
                serde_json::from_slice(&fs::read(dir.join("controller.json"))?)?;
            if phase != "tile" {
                let mut sum = TransportStats::default();
                for rank in 0..2 {
                    let stats: TransportStats = serde_json::from_slice(&fs::read(
                        dir.join(format!("worker-{rank}.json")),
                    )?)?;
                    sum.tx_bytes += stats.rx_bytes;
                    sum.rx_bytes += stats.tx_bytes;
                    sum.messages_sent += stats.messages_sent;
                }
                assert_eq!(report["transport"], serde_json::to_value(sum)?);
            }
            let expected = TILES - usize::from(phase == "tile");
            assert_eq!(output.join("graph").try_exists()?, phase == "finish");
            let saved = commits(&output, expected)?;
            for (i, data) in previous {
                assert_eq!(saved.get(&i), Some(&data), "changed commit {i}");
            }
            previous = saved;
            eprintln!("Flight recovery {phase} commits={expected} {report}");
            reports.push(serde_json::json!({"controller":report,
                "committed":previous.len(),"published":output.join("graph").try_exists()?}));
        }
        let summary = serde_json::json!({
            "transport":self.mode(),
            "package":env!("CARGO_PKG_VERSION"),"os":env::consts::OS,"arch":env::consts::ARCH,
            "nodes":super::NODES,"edges":(super::NODES-1)*super::K,"tiles":TILES,"tile_nodes":super::TILE,"top_k":super::K,
            "last_worker_exit":41,"pre_publish_controller_exit":42,"phases":reports
        });
        let bytes = serde_json::to_vec_pretty(&summary)?;
        write_new(&self.root.join("evidence.json"), &bytes)?;
        Ok(())
    }

    fn supervise(&self, role: &str) -> Result<()> {
        let result = match role {
            "controller" => self.controller(),
            "worker-0" | "worker-1" => self.worker(role),
            _ => Err(invalid("unknown participant")),
        };
        if result.is_err() {
            let _ = mark(&self.root, "failed");
        }
        result
    }
}

pub(super) fn run() -> Result<()> {
    if let Ok(role) = env::var(ROLE) {
        let root = PathBuf::from(
            env::var_os(ROOT).ok_or_else(|| invalid("missing shared test directory"))?,
        );
        check_entry(&root, true)?;
        let child = env::var(CHILD).ok();
        let peers = if child.is_some() && env::var_os(PEERS).is_none() {
            None
        } else {
            Some(external_peers(
                &env::var(PEERS).map_err(|_| invalid("missing worker endpoints"))?,
            )?)
        };
        let session = Session { root, peers };
        session.token()?;
        if let Some(phase) = child {
            if !PHASES.contains(&phase.as_str()) {
                return Err(invalid("unknown phase"));
            }
            return match role.as_str() {
                "controller" => build(&session, &phase),
                "worker-0" => serve(&session, &phase, 0),
                "worker-1" => serve(&session, &phase, 1),
                _ => Err(invalid("unknown child")),
            };
        }
        if !matches!(role.as_str(), "controller" | "worker-0" | "worker-1") {
            return Err(invalid("unknown recovery participant"));
        }
        if session.root.join("failed").try_exists()?
            || session.root.join("evidence.json").try_exists()?
        {
            return Err(invalid("use a fresh test directory"));
        }
        return session.supervise(&role);
    }
    if [ROOT, PEERS, CHILD]
        .iter()
        .any(|name| env::var_os(name).is_some())
    {
        return Err(invalid("incomplete external recovery configuration"));
    }
    let retain = env::var_os("TG_TEST_RECOVERY_LOCAL_DIR");
    let root = if let Some(ref destination) = retain {
        fs::create_dir(destination)?;
        PathBuf::from(destination).canonicalize()?
    } else {
        staging_dir(&env::temp_dir())?
    };
    let local = Session { root, peers: None };
    thread::scope(|scope| {
        let a = scope.spawn(|| local.supervise("worker-0"));
        let b = scope.spawn(|| local.supervise("worker-1"));
        let control = local.supervise("controller");
        a.join()
            .map_err(|_| invalid("first worker supervisor failed"))??;
        b.join()
            .map_err(|_| invalid("second worker supervisor failed"))??;
        control
    })?;
    if retain.is_none() {
        fs::remove_dir_all(local.root)?;
    }
    Ok(())
}
