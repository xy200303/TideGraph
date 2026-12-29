//! Pure-CPU fallback stubs when `tg-distributed` is compiled without `--features flight`.

use super::*;

fn flight_disabled_err() -> Error {
    Error::BackendNotAvailable {
        backend: "flight".into(),
        reason: "enable Cargo feature `flight` on tidegraph / tg-distributed for remote Arrow Flight workers, or use register_inproc_cluster".into(),
    }
}

pub(crate) struct PeerConnectionPool {
    peers: Vec<String>,
}

impl PeerConnectionPool {
    pub fn new(peers: Vec<String>, _auth_token: Option<String>) -> Result<Self> {
        let _ = peers;
        Err(flight_disabled_err())
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.peers.len()
    }

    #[inline]
    pub fn peers(&self) -> &[String] {
        &self.peers
    }

    pub fn install_shard(
        &self,
        _peer: usize,
        _job: u64,
        _shard: GraphPartitionShard,
        _tx: &AtomicU64,
        _rx: &AtomicU64,
        _messages: &AtomicU64,
    ) -> Result<()> {
        Err(flight_disabled_err())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn call_prepared(
        &self,
        _peer_idx: usize,
        _op_code: u32,
        _job_id: u64,
        _payload: Payload,
        _tx_counter: &AtomicU64,
        _rx_counter: &AtomicU64,
        _msg_counter: &AtomicU64,
    ) -> Result<bytes::Bytes> {
        Err(flight_disabled_err())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn call(
        &self,
        _peer_idx: usize,
        _op_code: u32,
        _job_id: u64,
        _payload: bytes::Bytes,
        _tx_counter: &AtomicU64,
        _rx_counter: &AtomicU64,
        _msg_counter: &AtomicU64,
    ) -> Result<bytes::Bytes> {
        Err(flight_disabled_err())
    }
}

/// Stub handle when `tg-distributed` is built without `--features flight`.
pub struct WorkerServer {
    local_addr: SocketAddr,
}

impl WorkerServer {
    pub fn spawn(bind_addr: &str, local_engine: Engine) -> Result<Self> {
        Self::spawn_with_token(bind_addr, local_engine, None)
    }

    pub fn spawn_with_token(
        _bind_addr: &str,
        _local_engine: Engine,
        _auth_token: Option<String>,
    ) -> Result<Self> {
        Err(flight_disabled_err())
    }

    pub fn spawn_with_storage(
        _bind_addr: &str,
        _local_engine: Engine,
        _auth_token: Option<String>,
        _storage: WorkerStorage,
    ) -> Result<Self> {
        Err(flight_disabled_err())
    }

    pub fn serve_blocking(bind_addr: &str, local_engine: Engine) -> Result<()> {
        Self::serve_blocking_with_token(bind_addr, local_engine, None)
    }

    pub fn serve_blocking_with_token(
        _bind_addr: &str,
        _local_engine: Engine,
        _auth_token: Option<String>,
    ) -> Result<()> {
        Err(flight_disabled_err())
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn top_k_io(&self) -> tg_core::workspace::BlockIo {
        tg_core::workspace::BlockIo::default()
    }

    pub fn mount_stats(&self) -> MountStats {
        MountStats::default()
    }

    pub fn installed_partitions(&self) -> Result<usize> {
        Err(flight_disabled_err())
    }

    pub fn stats(&self) -> TransportStats {
        TransportStats::default()
    }

    pub fn shutdown(&mut self) {}
}
