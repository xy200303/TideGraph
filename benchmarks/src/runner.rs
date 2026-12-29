//! Shared JSON report writers and ephemeral local worker-cluster test harnesses.

use serde::Serialize;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::Path;
use tidegraph::{self as tg, ClusterHandle, ClusterOptions, Engine, Error, Result, WorkerServer};

pub struct EphemeralCluster {
    pub workers: Vec<WorkerServer>,
    pub cluster: Option<ClusterHandle>,
}

impl EphemeralCluster {
    pub fn boot_three_worker(name: &str, token: &str) -> Result<Self> {
        let mut workers = Vec::new();
        let cluster = if tg::has_flight_transport() {
            for _ in 0..3 {
                workers.push(WorkerServer::spawn_with_token(
                    "127.0.0.1:0",
                    Engine::Cpu,
                    Some(token.into()),
                )?);
            }
            let peers = workers.iter().map(|w| w.local_addr().to_string()).collect();
            Some(tg::connect_cluster_with_options(ClusterOptions {
                peers,
                name: Some(name.into()),
                auth_token: Some(token.into()),
                ..ClusterOptions::default()
            })?)
        } else {
            Some(tg::register_inproc_cluster(3, Some(name))?)
        };
        Ok(Self { workers, cluster })
    }

    pub fn engine(&self) -> Option<Engine> {
        self.cluster.as_ref().map(|c| c.engine())
    }

    pub fn shutdown(&mut self) {
        if let Some(ref c) = self.cluster {
            c.unregister();
        }
        for w in &mut self.workers {
            w.shutdown();
        }
    }
}

pub fn write_json_pretty<T: Serialize>(out_path: &Path, payload: &T) -> Result<()> {
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    let writer = BufWriter::new(File::create(out_path)?);
    serde_json::to_writer_pretty(writer, payload)
        .map_err(|e| Error::Runtime(format!("JSON write failed: {e}")))
}
