//! Content-addressed work directories shared by scan caches and graph builders.
//! The caller owns the root. Only directories created by this module are writable.
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

use crate::{CancellationToken, Error, Result};

/// Stable, length-delimited hashing. Integers use a platform-independent byte order.
#[derive(Clone)]
pub struct Fingerprint(Sha256);

impl Fingerprint {
    pub fn new(domain: &str) -> Self {
        let mut h = Self(Sha256::new());
        h.bytes(domain.as_bytes());
        h
    }

    pub fn bytes(&mut self, bytes: &[u8]) {
        self.number(bytes.len() as u64);
        self.0.update(bytes);
    }

    pub fn number(&mut self, value: u64) {
        self.0.update(value.to_le_bytes());
    }

    /// Feed consecutive chunks of an already length-prefixed input.
    pub(crate) fn file_bytes(&mut self, data: &[u8]) {
        self.0.update(data);
    }

    pub fn file(&mut self, path: &Path) -> Result<()> {
        self.file_checked(path, None)
    }

    pub fn file_checked(&mut self, path: &Path, cancel: Option<&CancellationToken>) -> Result<()> {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        self.number(len);
        let mut buffer = [0_u8; 32 * 1024];
        let mut read = 0_u64;
        loop {
            if let Some(token) = cancel {
                token.check()?;
            }
            let count = file.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            read += count as u64;
            self.0.update(&buffer[..count]);
        }
        if read != len {
            return Err(Error::InvalidArgument(
                "input length changed during fingerprinting".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn finish_bytes(self) -> [u8; 32] {
        self.0.finalize().into()
    }

    pub fn finish(self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let digest = self.finish_bytes();
        let mut text = String::with_capacity(64);
        for v in digest {
            text.push(HEX[(v >> 4) as usize] as char);
            text.push(HEX[(v & 15) as usize] as char);
        }
        text
    }
}

fn is_link(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // FILE_ATTRIBUTE_REPARSE_POINT also covers directory junctions.
        if meta.file_attributes() & 0x400 != 0 {
            return true;
        }
    }
    meta.is_symlink()
}

/// Validate even components that already existed, before following them.
pub fn check_entry(path: &Path, directory: bool) -> Result<()> {
    let meta = fs::symlink_metadata(path)?;
    if is_link(&meta)
        || (if directory {
            !meta.is_dir()
        } else {
            !meta.is_file()
        })
    {
        return Err(Error::InvalidArgument(format!(
            "unexpected file type or link at {}",
            path.display()
        )));
    }
    Ok(())
}

pub fn sync_directory(path: &Path) -> Result<()> {
    #[cfg(unix)]
    File::open(path)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

pub fn write_new(path: &Path, contents: &[u8]) -> Result<()> {
    let mut file = File::create_new(path)?;
    file.write_all(contents)?;
    file.sync_all()?;
    Ok(())
}

/// Create a private, never reused staging directory on the destination filesystem.
pub fn staging_dir(parent: &Path) -> Result<PathBuf> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let name = format!(
            ".stage-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let path = parent.join(name);
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err.into()),
        }
    }
}

fn ensure_real_directory(root: &Path) -> Result<PathBuf> {
    for ancestor in root.ancestors().filter(|p| !p.as_os_str().is_empty()) {
        match fs::symlink_metadata(ancestor) {
            Ok(meta) if is_link(&meta) || !meta.is_dir() => {
                return Err(Error::InvalidArgument(format!(
                    "workspace ancestor is not a regular directory: {}",
                    ancestor.display()
                )));
            }
            Err(err) if err.kind() != io::ErrorKind::NotFound => return Err(err.into()),
            _ => {}
        }
    }
    fs::create_dir_all(root)?;
    Ok(root.canonicalize()?)
}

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

fn ensure_new(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e.into()),
        Ok(_) => Err(Error::InvalidArgument(format!(
            "graph destination already exists: {}. Choose a new snapshot directory",
            path.display()
        ))),
    }
}

/// One publisher per immutable job. The OS releases the lock even on process death.
pub struct WorkDir {
    path: PathBuf,
    _lock: File,
}

impl WorkDir {
    pub fn acquire(root: &Path, key: &str) -> Result<Self> {
        Self::open(root, key, None)
    }

    /// Open an already published workspace without creating a missing revision.
    /// The shared file handle stays live in readers and every outstanding batch.
    pub fn pin(root: &Path, key: &str) -> Result<Self> {
        let path = existing(root, key)?;
        let file = File::open(path.join("writer.lock"))?;
        file.try_lock_shared().map_err(io::Error::from)?;
        Ok(Self { path, _lock: file })
    }

    /// Retirement and publication use the same lock as the shared readers.
    pub fn exclusive_existing(root: &Path, key: &str) -> Result<Self> {
        let path = existing(root, key)?;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path.join("writer.lock"))?;
        file.try_lock().map_err(io::Error::from)?;
        Ok(Self { path, _lock: file })
    }

    fn open(root: &Path, key: &str, wait: Option<&CancellationToken>) -> Result<Self> {
        if root.as_os_str().is_empty()
            || key.len() != 64
            || !key.bytes().all(|c| c.is_ascii_hexdigit())
        {
            return Err(Error::InvalidArgument(
                "invalid workspace root or digest".into(),
            ));
        }
        let root = ensure_real_directory(root)?;
        let path = root.join(format!("tg-{key}"));
        let marker = format!("tidegraph-work-v1\n{key}\n");
        match fs::symlink_metadata(&path) {
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                // Retain cleanup ownership until the rename succeeds, including
                // a short write of either marker or a competing first opener.
                let mut stage = ScanStage::new(&root)?;
                write_new(&stage.dir.join("owner"), marker.as_bytes())?;
                write_new(&stage.dir.join("writer.lock"), &[])?;
                sync_directory(&stage.dir)?;
                match fs::rename(&stage.dir, &path) {
                    Ok(()) => stage.published = true,
                    Err(err) if fs::symlink_metadata(&path).is_err() => return Err(err.into()),
                    Err(_) => {}
                }
                sync_directory(&root)?;
            }
            Err(err) => return Err(err.into()),
        }
        validate_owner(&path, &marker)?;
        let lock_path = path.join("writer.lock");
        let lock = OpenOptions::new().read(true).write(true).open(lock_path)?;
        if let Some(cancel) = wait {
            loop {
                cancel.check()?;
                match lock.try_lock() {
                    Ok(()) => break,
                    Err(fs::TryLockError::WouldBlock) => {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    Err(fs::TryLockError::Error(err)) => return Err(err.into()),
                }
            }
        } else {
            lock.try_lock()
                .map_err(|err| Error::Io(io::Error::from(err)))?;
        }
        Ok(Self { path, _lock: lock })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

fn existing(root: &Path, key: &str) -> Result<PathBuf> {
    if root.as_os_str().is_empty() || key.len() != 64 || !key.bytes().all(|c| c.is_ascii_hexdigit())
    {
        return Err(Error::InvalidArgument(
            "invalid workspace root or digest".into(),
        ));
    }
    for parent in root.ancestors().filter(|p| !p.as_os_str().is_empty()) {
        check_entry(parent, true)?;
    }
    let path = root.canonicalize()?.join(format!("tg-{key}"));
    validate_owner(&path, &format!("tidegraph-work-v1\n{key}\n"))?;
    Ok(path)
}

fn validate_owner(path: &Path, marker: &str) -> Result<()> {
    check_entry(path, true)?;
    let owner = path.join("owner");
    check_entry(&owner, false)?;
    if fs::metadata(&owner)?.len() != marker.len() as u64 || fs::read_to_string(&owner)? != marker {
        return Err(Error::InvalidArgument(
            "work directory ownership mismatch".into(),
        ));
    }
    check_entry(&path.join("writer.lock"), false)
}

mod files;
pub(crate) use files::FileStage;

struct ScanStage {
    dir: PathBuf,
    published: bool,
}

impl ScanStage {
    fn new(parent: &Path) -> Result<Self> {
        Ok(Self {
            dir: staging_dir(parent)?,
            published: false,
        })
    }
}

fn check_tree(path: &Path, flush: bool) -> Result<()> {
    check_tree_cancel(path, flush, None)
}

fn check_tree_cancel(
    path: &Path,
    flush: bool,
    cancel: Option<&crate::CancellationToken>,
) -> Result<()> {
    check_entry(path, true)?;
    for entry in fs::read_dir(path)? {
        if let Some(cancel) = cancel {
            cancel.check()?;
        }
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            check_tree_cancel(&entry.path(), flush, cancel)?;
        } else {
            check_entry(&entry.path(), false)?;
            if flush {
                OpenOptions::new()
                    .write(true)
                    .open(entry.path())?
                    .sync_all()?;
            }
        }
    }
    if flush {
        sync_directory(path)?;
    }
    Ok(())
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

#[cfg(test)]
mod tests;
