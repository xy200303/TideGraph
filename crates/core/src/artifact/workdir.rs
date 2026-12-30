//! Symlink/reparse-safe directory validation, staging allocation, and OS-locked [`WorkDir`].

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::ScanStage;
use crate::{CancellationToken, Error, Result};

pub(super) fn is_link(meta: &fs::Metadata) -> bool {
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

pub(super) fn ensure_real_directory(root: &Path) -> Result<PathBuf> {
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

pub(super) fn ensure_new(path: &Path) -> Result<()> {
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
    pub(super) path: PathBuf,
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

    pub(super) fn open(root: &Path, key: &str, wait: Option<&CancellationToken>) -> Result<Self> {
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

pub(super) fn check_tree(path: &Path, flush: bool) -> Result<()> {
    check_tree_cancel(path, flush, None)
}

pub(super) fn check_tree_cancel(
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
