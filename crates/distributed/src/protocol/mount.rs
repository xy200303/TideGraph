//! Worker file access is opt-in. Requests contain portable path components
//! under an administrator-owned root or an exact, pre-authorized object URI.
//! One request and one receipt per worker. No path-error retry via upload.
use super::{GraphPartitionShard, Ordering, Payload, ShardMeta, WorkerState, summary::valid_key};
use crate::partitioner::disk::Input;
use serde::{Deserialize, Serialize};
use std::{
    path::{Component, Path, PathBuf},
    sync::atomic::AtomicU64,
};
use tg_core::{
    CatalogSource, DiskGraphCatalog, Error, Result, artifact::check_entry,
    object_store_io::RemoteGraphAr, process_budget,
};

/// Logical CSR columns consumed during shared and object mounts, including
/// work done on rejected or cancelled requests. Excludes file and RPC headers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MountStats {
    pub chunks: u64,
    pub decoded_bytes: u64,
    /// Application-level GETs including missing objects.
    pub object_gets: u64,
    /// Completed object bodies, including manifests and metadata sidecars.
    pub object_body_bytes: u64,
}

#[derive(Default)]
pub(super) struct MountCounters {
    chunks: AtomicU64,
    decoded_bytes: AtomicU64,
    objects: std::sync::Arc<tg_core::object_store_io::ObjectReadCounters>,
}

impl MountCounters {
    fn read(&self, c: &tg_core::CsrChunk) {
        let bytes = size_of_val(c.indptr.as_slice())
            + size_of_val(c.indices.as_slice())
            + size_of_val(c.weights.as_slice())
            + c.edge_types.as_deref().map_or(0, size_of_val)
            + c.edge_seq_ids.as_deref().map_or(0, size_of_val)
            + c.timestamps_ms.as_deref().map_or(0, size_of_val);
        self.decoded_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
        self.chunks.fetch_add(1, Ordering::Relaxed);
    }
}

const MAX_REQUEST_BYTES: usize = 16 * 1024;

fn denied() -> Error {
    Error::InvalidArgument("worker storage is not authorized for this source".into())
}

pub(crate) fn directory(root: &Path) -> Result<PathBuf> {
    if root.as_os_str().is_empty() {
        return Err(denied());
    }
    check_entry(root, true)?;
    Ok(root.canonicalize()?)
}

fn component(value: &str) -> Result<()> {
    if value.is_empty()
        || value.ends_with(['.', ' '])
        || value.contains(['/', '\\', ':', '\0'])
        || !matches!(
            Path::new(value).components().next(),
            Some(Component::Normal(_))
        )
    {
        return Err(denied());
    }
    #[cfg(windows)]
    {
        let base = value
            .split('.')
            .next()
            .unwrap_or_default()
            .trim_end()
            .to_ascii_uppercase();
        if matches!(
            base.as_str(),
            "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
        ) || base
            .strip_prefix("COM")
            .or_else(|| base.strip_prefix("LPT"))
            .is_some_and(|n| {
                matches!(
                    n,
                    "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
                )
            })
        {
            return Err(denied());
        }
    }
    Ok(())
}

/// Explicit capabilities of one worker. No client supplied local filename
/// is opened when the worker has no shared root.
#[derive(Debug, Default, Clone)]
pub struct WorkerStorage {
    shared_root: Option<PathBuf>,
    pub(crate) output_root: Option<PathBuf>,
    pub(crate) scratch_dir: Option<PathBuf>,
    uris: Vec<String>,
}

impl WorkerStorage {
    pub fn new(shared_root: Option<&Path>, uris: Vec<String>) -> Result<Self> {
        for uri in &uris {
            if uri.len() > 8192
                || uri.contains(['?', '#', '@', '\0'])
                || uri.trim() != uri
                || ![
                    "s3://",
                    "oss://",
                    "cos://",
                    "https://",
                    "http://",
                    "memory://",
                ]
                .iter()
                .any(|prefix| {
                    uri.strip_prefix(prefix)
                        .is_some_and(|tail| !tail.is_empty() && !tail.starts_with('/'))
                })
            {
                return Err(denied());
            }
        }
        Ok(Self {
            shared_root: shared_root.map(directory).transpose()?,
            output_root: None,
            scratch_dir: None,
            uris,
        })
    }

    /// Independent grant to create new files in coordinator-owned Top-K stages.
    pub fn with_output_root(mut self, root: &Path) -> Result<Self> {
        self.output_root = Some(directory(root)?);
        Ok(self)
    }

    /// Private temporary blocks only. The controller never selects a worker's
    /// scratch path and cannot open it through the shared mount API.
    pub fn with_scratch_dir(mut self, root: &Path) -> Result<Self> {
        self.scratch_dir = Some(directory(root)?);
        Ok(self)
    }

    /// Parse once at worker startup. A service sandbox further constrains
    /// the configured directory. It never grants implicit worker access.
    pub fn from_env(sandbox: Option<&Path>) -> Result<Self> {
        let root = std::env::var_os("TIDEGRAPH_WORKER_SHARED_ROOT").map(PathBuf::from);
        let uris = match std::env::var("TIDEGRAPH_WORKER_GRAPHAR_URIS") {
            Ok(raw) => serde_json::from_str(&raw).map_err(|_| denied())?,
            Err(std::env::VarError::NotPresent) => Vec::new(),
            Err(_) => return Err(denied()),
        };
        let mut policy = Self::new(root.as_deref(), uris)?;
        if let Some(output) = std::env::var_os("TIDEGRAPH_WORKER_OUTPUT_ROOT") {
            policy = policy.with_output_root(Path::new(&output))?;
        }
        if let Some(path) = std::env::var_os("TIDEGRAPH_WORKER_SCRATCH_DIR") {
            policy = policy.with_scratch_dir(Path::new(&path))?;
        }
        if let Some(sandbox) = sandbox {
            for root in [
                &policy.shared_root,
                &policy.output_root,
                &policy.scratch_dir,
            ]
            .into_iter()
            .flatten()
            {
                if !root.starts_with(directory(sandbox)?) {
                    return Err(denied());
                }
            }
        }
        if policy.scratch_dir.is_none() {
            policy.scratch_dir = sandbox.map(Path::to_owned);
        }
        Ok(policy)
    }

    fn local_path(&self, key: &[String], ipc: bool) -> Result<PathBuf> {
        let root = self.shared_root.as_ref().ok_or_else(denied)?;
        check_entry(root, true)?;
        if ipc && key.is_empty() {
            return Err(denied());
        }
        let mut path = root.clone();
        for (i, name) in key.iter().enumerate() {
            component(name)?;
            path.push(name);
            if !ipc || i + 1 != key.len() {
                check_entry(&path, true)?;
            }
        }
        Ok(path)
    }

    fn build(
        &self,
        job: u64,
        payload: &[u8],
        counters: &MountCounters,
    ) -> Result<GraphPartitionShard> {
        if payload.len() > MAX_REQUEST_BYTES {
            return Err(denied());
        }
        let request: Mount = serde_json::from_slice(payload).map_err(|_| denied())?;
        let Mount {
            version,
            job: binding,
            rank,
            world,
            source,
        } = request;
        if version != 1 || binding != job || rank >= world {
            return Err(denied());
        }
        match source {
            Source::Object { uri } => {
                if !self.uris.contains(&uri) {
                    return Err(denied());
                }
                let obj = RemoteGraphAr::open_observed(&uri, Some(counters.objects.clone()))?;
                Input::Object(&obj).build_observed(rank, world, None, |c| counters.read(c))
            }
            Source::Shared {
                key,
                ipc_chunk_nodes,
                snapshot,
            } => {
                if !valid_key(&snapshot) || ipc_chunk_nodes == Some(0) {
                    return Err(denied());
                }
                let path = self.local_path(&key, ipc_chunk_nodes.is_some())?;
                let src = match ipc_chunk_nodes {
                    Some(chunk_nodes) => CatalogSource::Ipc {
                        prefix: &path,
                        chunk_nodes,
                    },
                    None => CatalogSource::GraphAr { root_dir: &path },
                };
                // Check every known sidecar and intermediate directory
                // before mounting. GraphAr checks each chunk before opening.
                let version = src.version()?;
                let bytes = src.mount_bytes(src.index_bytes()?)?;
                let quota = crate::memory::reserve(bytes)?;
                let cat = src
                    .open()?
                    .retain_mount(quota, bytes, process_budget().clone())?;
                let shard =
                    Input::Disk(&cat)
                        .build_observed(rank, world, Some(&snapshot), |c| counters.read(c))?;
                src.verify(&version)?;
                Ok(shard)
            }
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Source {
    Shared {
        key: Vec<String>,
        ipc_chunk_nodes: Option<usize>,
        snapshot: String,
    },
    Object {
        uri: String,
    },
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Mount {
    version: u16,
    job: u64,
    rank: usize,
    world: usize,
    source: Source,
}

impl Source {
    pub(crate) fn shared(root: &Path, cat: &DiskGraphCatalog) -> Result<Self> {
        if cat.has_pending_changes() {
            return Err(Error::InvalidArgument("shared worker paths require a persisted graph version, export the edited graph first".into()));
        }
        let path = cat.backing_path();
        let canonical = if cat.is_graphar() {
            directory(path)?
        } else {
            let absolute = std::path::absolute(path)?;
            directory(absolute.parent().ok_or_else(denied)?)?
                .join(absolute.file_name().ok_or_else(denied)?)
        };
        let relative = canonical.strip_prefix(root).map_err(|_| denied())?;
        let mut key = Vec::new();
        for part in relative.components() {
            let name = part.as_os_str().to_str().ok_or_else(denied)?;
            component(name)?;
            key.push(name.to_owned());
        }
        let snapshot = Input::Disk(cat).fingerprint()?;
        Ok(Self::Shared {
            key,
            ipc_chunk_nodes: (!cat.is_graphar()).then_some(cat.chunk_nodes),
            snapshot,
        })
    }

    pub(crate) fn encode(&self, job: u64, rank: usize, world: usize) -> Result<Vec<u8>> {
        let bytes = serde_json::to_vec(&Mount {
            version: 1,
            job,
            rank,
            world,
            source: self.clone(),
        })?;
        if bytes.len() > MAX_REQUEST_BYTES {
            return Err(denied());
        }
        Ok(bytes)
    }

    pub(crate) fn verify(&self, metas: &[ShardMeta]) -> Result<()> {
        let first = metas.first().ok_or_else(denied)?;
        let key = first.snapshot.as_ref().ok_or_else(denied)?;
        if matches!(self,Self::Shared{snapshot,..} if snapshot!=key)
            || metas.iter().any(|m| {
                m.snapshot.as_ref() != Some(key) || m.global_num_nodes != first.global_num_nodes
            })
        {
            return Err(Error::InvalidArgument(
                "workers mounted different graph snapshots".into(),
            ));
        }
        Ok(())
    }
}

/// Decoding and disk I/O run on the blocking pool. A cancelled stream
/// can drop the prepared value without publishing a late partition.
pub(super) struct Prepared {
    shard: GraphPartitionShard,
    receipt: bytes::Bytes,
}

impl WorkerState {
    /// Concurrent reads may observe the counters at different instants.
    pub fn mount_stats(&self) -> MountStats {
        MountStats {
            chunks: self.mounts.chunks.load(Ordering::Relaxed),
            decoded_bytes: self.mounts.decoded_bytes.load(Ordering::Relaxed),
            object_gets: self.mounts.objects.gets(),
            object_body_bytes: self.mounts.objects.body_bytes(),
        }
    }

    pub(super) fn prepare_mount(&self, job: u64, data: Payload) -> Result<Prepared> {
        let bytes = data.into_bytes();
        self.rx_bytes
            .fetch_add(12 + bytes.len() as u64, Ordering::Relaxed);
        self.messages_handled.fetch_add(1, Ordering::Relaxed);
        let shard = self.storage.build(job, &bytes, &self.mounts)?;
        let meta = ShardMeta::from_shard(&shard, job);
        let bound = meta.owners.len().saturating_mul(21).saturating_add(512);
        let receipt = Payload::encode(bound, || {
            let mut out = Vec::with_capacity(bound);
            serde_json::to_writer(&mut out, &meta)?;
            Ok(out)
        })?
        .into_bytes();
        Ok(Prepared { shard, receipt })
    }

    pub(super) fn finish_mount(
        &self,
        job: u64,
        result: Result<Prepared>,
    ) -> Result<(u32, bytes::Bytes)> {
        self.response(result.and_then(|ready| {
            self.publish_local(job, ready.shard)?;
            Ok(ready.receipt)
        }))
    }
}

#[cfg(test)]
mod tests;
