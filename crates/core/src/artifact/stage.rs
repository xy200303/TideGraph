//! Atomic staging directories, scan cache publication, and private per-job scratch files.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::workdir::{
    check_tree, check_tree_cancel, ensure_new, ensure_real_directory, staging_dir, sync_directory,
};
use super::{Fingerprint, WorkDir};
use crate::{CancellationToken, Error, Result};

/// A graph becomes visible in one rename. Existing snapshots must remain readable
/// throughout publication, so the output path must be new.
pub(crate) struct OutputStage {
    stage: ScanStage,
    destination: PathBuf,
}

impl OutputStage {
    pub(crate) fn new(destination: &Path) -> Result<Self> {
        let name = destination
            .file_name()
            .ok_or_else(|| Error::InvalidArgument("expected a new graph directory name".into()))?;
        let parent = destination
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let parent = ensure_real_directory(parent)?;
        let destination = parent.join(name);
        ensure_new(&destination)?;
        let stage = ScanStage::new(&parent)?;
        Ok(Self { stage, destination })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.stage.dir
    }

    pub(crate) fn publish(mut self, cancel: &crate::CancellationToken) -> Result<PathBuf> {
        check_tree_cancel(&self.stage.dir, true, Some(cancel))?;
        drop(crate::DiskGraphCatalog::scan_graphar(&self.stage.dir)?);
        ensure_new(&self.destination)?;
        // Rename is the commit point. Cancellation after it cannot roll back
        // a snapshot another reader may already have opened.
        cancel.check()?;
        fs::rename(&self.stage.dir, &self.destination)?;
        self.stage.published = true;
        if let Some(parent) = self.destination.parent() {
            sync_directory(parent)?;
        }
        Ok(self.destination)
    }
}

pub(super) struct ScanStage {
    pub(super) dir: PathBuf,
    pub(super) published: bool,
}

impl ScanStage {
    pub(super) fn new(parent: &Path) -> Result<Self> {
        Ok(Self {
            dir: staging_dir(parent)?,
            published: false,
        })
    }
}

impl Drop for ScanStage {
    fn drop(&mut self) {
        // The stage was atomically created by this process, never accepted
        // from a manifest. A link inside the stage or a redirected parent
        // would change the target of cleanup. Retain such stages for inspection.
        if !self.published
            && self.dir.canonicalize().is_ok_and(|path| path == self.dir)
            && check_tree(&self.dir, false).is_ok()
        {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}

/// One immutable set of training partitions. Do not reuse a retired revision.
pub struct TrainingStage {
    stage: ScanStage,
    work: WorkDir,
}

impl TrainingStage {
    pub fn create(root: &Path, key: &str) -> Result<Self> {
        let work = WorkDir::acquire(root, key)?;
        ensure_new(&work.path.join("retired"))?;
        ensure_new(&work.path.join("data"))?;
        let stage = ScanStage::new(work.path())?;
        Ok(Self { stage, work })
    }

    pub fn path(&self) -> &Path {
        &self.stage.dir
    }

    pub fn publish(mut self, cancel: &CancellationToken) -> Result<()> {
        let destination = self.work.path.join("data");
        ensure_new(&destination)?;
        check_tree_cancel(self.path(), true, Some(cancel))?;
        cancel.check()?;
        fs::rename(self.path(), destination)?;
        self.stage.published = true;
        sync_directory(self.work.path())
    }
}

/// Per-job scratch. Only the private stage is removed and only after its
/// file has closed (including on Windows). No directory is reused.
#[doc(hidden)]
pub struct ScratchFile {
    pub file: File,
    _stage: ScanStage,
}

impl ScratchFile {
    pub fn create(root: &Path) -> Result<Self> {
        let parent = ensure_real_directory(root)?;
        let stage = ScanStage::new(&parent)?;
        let mut options = OpenOptions::new();
        options.create_new(true).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options.open(stage.dir.join("state"))?;
        Ok(Self {
            file,
            _stage: stage,
        })
    }
}

/// Serialize cache misses per input. Readers retain immutable paths after the
/// writer lock is released. Do not reuse PostgreSQL queries without a snapshot.
pub(crate) fn scan_cache<T>(
    root: &Path,
    identity: &str,
    cancel: &CancellationToken,
    build: impl FnOnce(&Path) -> Result<()>,
    mount: impl Fn(&Path) -> Result<T>,
) -> Result<T> {
    cancel.check()?;
    let work = WorkDir::open(root, identity, Some(cancel))?;
    cancel.check()?;
    let data = work.path().join("data");
    match fs::symlink_metadata(&data) {
        Ok(_) => {
            check_tree_cancel(&data, false, Some(cancel))?;
            let mounted = mount(&data)?;
            cancel.check()?;
            return Ok(mounted);
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(err.into()),
    }
    let stage = PendingScan::new(work)?;
    build(stage.dir())?;
    stage.publish(mount, cancel)
}

fn transient_work(root: &Path) -> Result<WorkDir> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut h = Fingerprint::new("tg/transient-scan/v1");
    h.number(std::process::id().into());
    h.number(NEXT.fetch_add(1, Ordering::Relaxed));
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| Error::Internal(e.to_string()))?;
    h.number(now.as_secs());
    h.number(now.subsec_nanos().into());
    WorkDir::acquire(root, &h.finish())
}

/// A reusable scan locks its cache key before decoding. One-shot imports
/// allocate a permanent generation only after EOF and validation, so aborted
/// inputs leave no empty workspaces behind.
pub(crate) struct PendingScan {
    stage: ScanStage,
    work: Option<WorkDir>,
}

impl PendingScan {
    pub(crate) fn transient(root: &Path) -> Result<Self> {
        let root = ensure_real_directory(root)?;
        Ok(Self {
            stage: ScanStage::new(&root)?,
            work: None,
        })
    }

    fn new(work: WorkDir) -> Result<Self> {
        let stage = ScanStage::new(work.path())?;
        Ok(Self {
            stage,
            work: Some(work),
        })
    }

    pub(crate) fn dir(&self) -> &Path {
        &self.stage.dir
    }

    pub(crate) fn publish<T>(
        mut self,
        mount: impl Fn(&Path) -> Result<T>,
        cancel: &CancellationToken,
    ) -> Result<T> {
        cancel.check()?;
        check_tree_cancel(self.dir(), true, Some(cancel))?;
        drop(mount(self.dir())?);
        cancel.check()?;
        let root = self
            .stage
            .dir
            .parent()
            .ok_or_else(|| Error::Internal("missing scan stage parent".into()))?;
        let work = match self.work {
            Some(work) => work,
            None => transient_work(root)?,
        };
        let data = work.path().join("data");
        ensure_new(&data)?;
        cancel.check()?;
        fs::rename(&self.stage.dir, &data)?;
        self.stage.published = true;
        sync_directory(work.path())?;
        if root != work.path() {
            sync_directory(root)?;
        }
        mount(&data)
    }
}
