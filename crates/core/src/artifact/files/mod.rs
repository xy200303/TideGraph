//! Immutable CSV and scalar IPC outputs. Sidecars are linked first.
//! The last link (the IPC index, or the single CSV file) makes a result readable.
use super::{ScanStage, check_entry, ensure_new, ensure_real_directory, sync_directory};
use crate::{CancellationToken, Error, Result};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
};

pub(crate) struct FileStage {
    stage: ScanStage,
    target: PathBuf,
}

impl FileStage {
    fn destination(target: &Path, name: &str) -> PathBuf {
        if name == "data" {
            target.to_path_buf()
        } else {
            target.with_extension(name)
        }
    }

    /// Reject occupied names, including optional columns, before scanning.
    /// Publication repeats these checks and uses no-replace links for races.
    pub(crate) fn preflight(target: &Path, names: &[(&str, bool)]) -> Result<()> {
        for (name, _) in names {
            ensure_new(&Self::destination(target, name))?;
        }
        Ok(())
    }

    pub(crate) fn new(path: &Path) -> Result<Self> {
        let name = path
            .file_name()
            .ok_or_else(|| Error::InvalidArgument("expected output file name".into()))?;
        let parent = ensure_real_directory(
            path.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new(".")),
        )?;
        Ok(Self {
            stage: ScanStage::new(&parent)?,
            target: parent.join(name),
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.stage.dir
    }

    pub(crate) fn publish(&self, names: &[(&str, bool)]) -> Result<()> {
        self.publish_with_sync(names, None, sync_directory)
    }

    pub(crate) fn publish_cancellable(
        &self,
        names: &[(&str, bool)],
        cancel: &CancellationToken,
    ) -> Result<()> {
        self.publish_with_sync(names, Some(cancel), sync_directory)
    }

    fn publish_with_sync(
        &self,
        names: &[(&str, bool)],
        cancel: Option<&CancellationToken>,
        sync: impl Fn(&Path) -> Result<()>,
    ) -> Result<()> {
        let check = || cancel.map_or(Ok(()), CancellationToken::check);
        let parent = self
            .stage
            .dir
            .parent()
            .ok_or_else(|| Error::Internal("missing file stage parent".into()))?;
        let mut files = Vec::with_capacity(names.len());
        for &(name, present) in names {
            check()?;
            let path = self.stage.dir.join(name);
            let dest = Self::destination(&self.target, name);
            ensure_new(&dest)?;
            if path.try_exists()? != present {
                return Err(Error::InvalidArgument(format!(
                    "unexpected or missing staged export column {name}"
                )));
            }
            if present {
                check_entry(&path, false)?;
                File::options().write(true).open(&path)?.sync_all()?;
                files.push((path, dest));
            }
        }
        let (commit, columns) = files
            .split_last()
            .ok_or_else(|| Error::InvalidArgument("empty export".into()))?;
        let mut linked = 0;
        let mut install = || -> Result<()> {
            for (path, dest) in columns {
                check()?;
                fs::hard_link(path, dest)?;
                linked += 1;
            }
            // Persist the column names before exposing the index where the OS
            // supports directory sync. Cancellation may arrive during a flush.
            if !columns.is_empty() {
                sync(parent)?;
            }
            check()?;
            fs::hard_link(&commit.0, &commit.1)?;
            Ok(())
        };
        if let Err(err) = install() {
            for (_, made) in columns[..linked].iter().rev() {
                fs::remove_file(made)?;
            }
            return Err(err);
        }
        // A reader may already have opened the index. Never undo a complete
        // generation, even when the final directory flush reports an error.
        sync(parent)
    }
}

#[cfg(test)]
mod tests;
