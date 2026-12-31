//! Exact, immutable training revisions on a local filesystem. There is no
//! "latest" lookup: a training application saves the receipt with its model.
use super::{
    BatchRows, Graph, NeighborBatch, NeighborSampler, SampledRows, Snapshot, TableVersion,
    TrainingVersions, Workspace, memory::overflow,
};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};
use tg_core::{
    CancellationToken, Error, Reservation, ResourceBudget, Result,
    artifact::{Fingerprint, WorkDir, check_entry, sync_directory, write_new},
    storage::training::Decoded,
};

mod bridge;
mod embedding;

mod publish;
mod read;
pub use publish::TrainingWriter;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrainingKind {
    Tables,
    /// The features, labels and split in `TrainingRevision` identify the
    /// training inputs. This version describes the frozen vectors themselves.
    FrozenEmbeddings(TableVersion),
}

/// Dataset and revision form a write-once key. All versions are exact, including
/// the model checkpoint supplied by the external training application.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingRevision {
    pub dataset: u64,
    pub revision: u64,
    pub topology: u64,
    pub id_mapping: u64,
    pub partitioning: u64,
    pub model_checkpoint: u64,
    pub versions: TrainingVersions,
    pub kind: TrainingKind,
    pub cutoff_ms: Option<i64>,
    pub partition_nodes: usize,
    pub width: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrainingCheckpoint {
    pub revision: TrainingRevision,
    num_nodes: usize,
    digest: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    revision: TrainingRevision,
    num_nodes: usize,
    graph: String,
    pages: Vec<String>,
}

fn invalid(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}

fn digest(data: &[u8]) -> String {
    let mut h = Fingerprint::new("tg/training-manifest/v1");
    h.bytes(data);
    h.finish()
}

fn page_path(dir: &Path, index: usize) -> PathBuf {
    dir.join(format!("part-{index}.arrow"))
}

impl TrainingRevision {
    fn key(&self) -> String {
        let mut h = Fingerprint::new("tg/training-key/v1");
        h.number(self.dataset);
        h.number(self.revision);
        h.finish()
    }

    fn unavailable(&self, reason: &'static str) -> Error {
        Error::VersionUnavailable {
            dataset: self.dataset,
            revision: self.revision,
            reason,
        }
    }

    fn validate(&self, nodes: usize) -> Result<()> {
        if self.width == 0
            || self.width > i32::MAX as usize
            || self.partition_nodes == 0
            || nodes == 0
            || nodes > u32::MAX as usize
        {
            return Err(invalid("invalid training dimensions or partition size"));
        }
        if let Some(cutoff) = self.cutoff_ms {
            let v = self.versions;
            let visible = |t: TableVersion| t.through_ms.is_some_and(|ms| ms <= cutoff);
            if ![v.features, v.labels, v.split].into_iter().all(visible)
                || matches!(self.kind, TrainingKind::FrozenEmbeddings(t) if !visible(t))
            {
                return Err(invalid("unknown or future training inputs at cutoff"));
            }
        }
        Ok(())
    }

    fn manifest_bytes(&self, nodes: usize) -> Result<usize> {
        nodes
            .div_ceil(self.partition_nodes)
            .checked_mul(128)
            .and_then(|n| n.checked_add(4096))
            .ok_or_else(overflow)
    }

    fn page_bytes(&self, rows: usize) -> Result<usize> {
        self.width
            .checked_mul(4)
            .and_then(|bytes| {
                bytes.checked_add(if self.kind == TrainingKind::Tables {
                    9
                } else {
                    0
                })
            })
            .and_then(|row| row.checked_mul(rows))
            .and_then(|bytes| bytes.checked_add(4096))
            .ok_or_else(overflow)
    }

    /// Input or encoded bytes, Arrow buffers, row permutation and one output
    /// page can overlap. Caller-owned source arrays are accounted separately.
    fn window_bytes(&self, nodes: usize) -> Result<usize> {
        self.page_bytes(nodes.min(self.partition_nodes))?
            .checked_mul(5)
            .and_then(|n| n.checked_add(64 << 10))
            .ok_or_else(overflow)
    }
}

impl Manifest {
    fn binding(&self, index: usize) -> Result<String> {
        let mut h = Fingerprint::new("tg/training-partition/v1");
        h.bytes(&serde_json::to_vec(&self.revision)?);
        h.bytes(self.graph.as_bytes());
        h.number(self.num_nodes as u64);
        h.number(index as u64);
        Ok(h.finish())
    }

    fn page_nodes(&self, index: usize) -> Result<usize> {
        let n = self.revision.partition_nodes;
        let first = index
            .checked_mul(n)
            .filter(|&i| i < self.num_nodes)
            .ok_or_else(|| invalid("training partition out of range"))?;
        Ok(n.min(self.num_nodes - first))
    }

    fn verify(&self, dir: &Path, cancel: &CancellationToken) -> Result<()> {
        let v = &self.revision;
        check_entry(dir, true).map_err(|_| v.unavailable("missing partition directory"))?;
        if self.pages.len() != self.num_nodes.div_ceil(v.partition_nodes) {
            return Err(v.unavailable("incomplete partition set"));
        }
        for (index, expected) in self.pages.iter().enumerate() {
            cancel.check()?;
            let path = page_path(dir, index);
            let limit = v.page_bytes(self.page_nodes(index)?)?;
            check_entry(&path, false).map_err(|_| v.unavailable("missing partition"))?;
            if fs::metadata(&path)?.len() > limit as u64 {
                return Err(v.unavailable("oversized partition"));
            }
            let mut hash = Fingerprint::new("tg/training-ipc/v1");
            hash.file_checked(&path, Some(cancel))
                .map_err(|err| match err {
                    Error::Cancelled => err,
                    _ => v.unavailable("partition read failed"),
                })?;
            if &hash.finish() != expected {
                return Err(v.unavailable("partition identity mismatch"));
            }
        }
        Ok(())
    }

    fn decode(&self, dir: &Path, index: usize) -> Result<Decoded> {
        let v = &self.revision;
        let nodes = self.page_nodes(index)?;
        let checksum = self
            .pages
            .get(index)
            .ok_or_else(|| v.unavailable("missing partition"))?;
        check_entry(dir, true).map_err(|_| v.unavailable("missing partition directory"))?;
        Decoded::read(
            &page_path(dir, index),
            v.page_bytes(nodes)?,
            checksum,
            &self.binding(index)?,
            nodes,
            v.width,
            v.kind == TrainingKind::Tables,
        )
        .map_err(|_| v.unavailable("partition read or identity check failed"))
    }
}

impl TrainingCheckpoint {
    fn load(
        &self,
        work: &WorkDir,
        budget: &Arc<ResourceBudget>,
        cancel: &CancellationToken,
    ) -> Result<(Manifest, Reservation)> {
        let v = &self.revision;
        v.validate(self.num_nodes)?;
        let dir = work.path().join("data");
        if work.path().join("retired").try_exists()? {
            return Err(v.unavailable("retired"));
        }
        let path = dir.join("manifest.json");
        check_entry(&dir, true)
            .and_then(|_| check_entry(&path, false))
            .map_err(|_| v.unavailable("missing manifest"))?;
        let bound = v.manifest_bytes(self.num_nodes)?;
        let mut file = fs::File::open(&path)?;
        let len = file.metadata()?.len();
        if len > bound as u64 {
            return Err(v.unavailable("oversized manifest"));
        }
        let mut data = tg_core::Workspace::new(budget).alloc_filled(len as usize, 0u8)?;
        std::io::Read::read_exact(&mut file, &mut data)?;
        if file.metadata()?.len() != len || digest(&data) != self.digest {
            return Err(v.unavailable("manifest checksum mismatch"));
        }
        let manifest: Manifest = serde_json::from_slice(&data)?;
        if manifest.num_nodes != self.num_nodes || manifest.revision != *v {
            return Err(v.unavailable("revision mismatch"));
        }
        let retained = manifest.pages.iter().try_fold(
            manifest
                .pages
                .capacity()
                .checked_mul(size_of::<String>())
                .and_then(|n| n.checked_add(manifest.graph.capacity()))
                .ok_or_else(overflow)?,
            |bytes, page| bytes.checked_add(page.capacity()).ok_or_else(overflow),
        )?;
        let quota = budget.reserve_measured(
            &[(tg_core::Resource::Host, retained)],
            tg_core::Headroom::measure_host,
        )?;
        drop((data, file));
        manifest.verify(&dir, cancel)?;
        Ok((manifest, quota))
    }

    /// Fail while any reader or returned training rows hold this version.
    /// Leave the owner, lock and retirement marker to prevent key reuse.
    pub fn retire(&self, root: &Path, cancel: &CancellationToken) -> Result<()> {
        cancel.check()?;
        let work = WorkDir::exclusive_existing(root, &self.revision.key()).map_err(|_| {
            self.revision
                .unavailable("revision is pinned or inaccessible")
        })?;
        let (manifest, _quota) = self.load(&work, tg_core::process_budget(), cancel)?;
        let dir = work.path().join("data");
        if fs::read_dir(&dir)?.count() != manifest.pages.len() + 1 {
            return Err(invalid("unexpected file in training revision"));
        }
        cancel.check()?;
        write_new(&work.path().join("retired"), self.digest.as_bytes())?;
        sync_directory(work.path())?;
        // No recursive deletion and no caller-controlled names. Once retired,
        // readers cannot open even if a filesystem error interrupts cleanup.
        for i in 0..manifest.pages.len() {
            fs::remove_file(page_path(&dir, i))?;
        }
        fs::remove_file(dir.join("manifest.json"))?;
        fs::remove_dir(&dir)?;
        sync_directory(work.path())
    }
}

pub(super) struct Pin {
    pub(super) checkpoint: TrainingCheckpoint,
    _work: WorkDir,
}

impl std::fmt::Debug for Pin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("PinnedTraining")
            .field(&self.checkpoint.revision)
            .finish()
    }
}

pub struct TrainingSnapshot {
    snapshot: Snapshot,
    manifest: Manifest,
    dir: PathBuf,
    pin: Arc<Pin>,
    _quota: Reservation,
}
