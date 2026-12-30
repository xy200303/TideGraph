//! Content-addressed work directories, SHA-256 fingerprinting, and atomic publication stages.

mod files;
mod fingerprint;
mod stage;
#[cfg(test)]
mod tests;
mod workdir;

#[cfg(test)]
use std::fs;
#[cfg(test)]
use std::io;
#[cfg(test)]
use std::path::Path;

#[cfg(test)]
use crate::{CancellationToken, Error, Result};
pub(crate) use files::FileStage;
pub use fingerprint::Fingerprint;
use stage::ScanStage;
pub(crate) use stage::{OutputStage, PendingScan, scan_cache};
pub use stage::{ScratchFile, TrainingStage};
#[cfg(test)]
use workdir::is_link;
pub use workdir::{WorkDir, check_entry, staging_dir, sync_directory, write_new};
use workdir::{ensure_new, ensure_real_directory};
