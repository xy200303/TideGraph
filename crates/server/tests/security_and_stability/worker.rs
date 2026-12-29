//! Exercise the production listener, including CLI overrides and real I/O.
use super::{
    ClusterOptions, TempTestDir, TestResult, connect_cluster_with_options, generate_join_token,
    http_get_raw,
};
use std::{
    fs,
    net::TcpListener,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

struct Daemon(Child);

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn daemon_enforces_top_k_spill_limits_and_reports_cleanup() -> TestResult {
    tg_runtime::ensure_builtin_backends()?;
    let dim = 600_000;
    let mut data = vec![0.; 6 * dim];
    for u in 0..6 {
        data[u * dim + u % 2] = 1.;
    }
    let vectors = tg_runtime::load_vectors(&data, dim, None)?;
    drop(data);
    for allow in [false, true] {
        let root = TempTestDir::new("worker_budget")?;
        let scratch = root.path.join("scratch");
        let output = root.path.join("output");
        fs::create_dir(&output)?;
        fs::create_dir(&scratch)?;
        let token = generate_join_token()?;
        let addr = TcpListener::bind("127.0.0.1:0")?.local_addr()?;
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_tidegraphd"));
        for (key, _) in std::env::vars_os() {
            if key
                .to_string_lossy()
                .to_ascii_uppercase()
                .starts_with("TIDEGRAPH_")
            {
                cmd.env_remove(key);
            }
        }
        let mut server = Daemon(
            cmd.args(["--listen", &addr.to_string(), "--engine", "cpu"])
                .arg("--data-dir")
                .arg(&root.path)
                .arg("--cache-dir")
                .arg(root.path.join("cache"))
                .args(["--max-host-bytes", "17MiB"])
                .env("TIDEGRAPH_MAX_HOST_BYTES", "64MiB")
                .env(
                    "TIDEGRAPH_MAX_SCRATCH_BYTES",
                    if allow { "16MiB" } else { "0" },
                )
                .env("TIDEGRAPH_WORKER_OUTPUT_ROOT", &output)
                .env("TIDEGRAPH_WORKER_SCRATCH_DIR", &scratch)
                .env("TIDEGRAPH_JOIN_TOKEN", &token)
                .env("RAYON_NUM_THREADS", "1")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .spawn()?,
        );
        let start = Instant::now();
        while !http_get_raw(addr, "/readyz").is_ok_and(|s| s.contains("HTTP/1.1 200")) {
            if start.elapsed() > Duration::from_secs(15) || server.0.try_wait()?.is_some() {
                return Err("test daemon did not start".into());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let cluster = connect_cluster_with_options(ClusterOptions {
            peers: vec![addr.to_string()],
            name: Some(format!("daemon-budget-{allow}")),
            shared_root: Some(output.clone()),
            auth_token: Some(token),
            ..Default::default()
        })?;
        let opts = tg_runtime::BuildOpts::new(2, 0.5)
            .with_tile_nodes(1)
            .with_out_dir(output.join("knn"))
            .with_disk_scanned_output(true);
        let result = vectors.build_cosine_knn_on(&opts, cluster.engine());
        assert_eq!(cluster.release_failures(), 0);
        assert!(cluster.unregister());
        let metrics = http_get_raw(addr, "/metrics")?;
        let get = |name: &str| -> TestResult {
            let sample = format!("tidegraph_worker_{name}");
            if !metrics.lines().any(|l| l == sample) {
                return Err(format!("missing {sample}").into());
            }
            Ok(())
        };
        get("host_limit_bytes 17825792")?;
        get("host_usable_limit_bytes 14260633")?;
        get("host_reserved_bytes 0")?;
        get("scratch_reserved_bytes 0")?;
        get("installed_partitions 0")?;
        assert_eq!(fs::read_dir(&scratch)?.count(), 0);
        if allow {
            let graph = result?;
            assert_eq!(graph.num_edges(), 12);
            get("scratch_limit_bytes 16777216")?;
            get("top_k_candidate_writes_total 6")?;
            get("top_k_candidate_written_bytes_total 14400006")?;
            get("top_k_candidate_reads_total 36")?;
            get("top_k_candidate_read_bytes_total 86400036")?;
        } else {
            let Err(error) = result else {
                return Err("unexpected success without scratch".into());
            };
            assert!(
                error.to_string().to_ascii_lowercase().contains("scratch"),
                "{error}"
            );
            get("scratch_limit_bytes 0")?;
            get("top_k_candidate_writes_total 0")?;
            assert_eq!(fs::read_dir(&output)?.count(), 0);
        }
    }
    Ok(())
}
