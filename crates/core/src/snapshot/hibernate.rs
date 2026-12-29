//! Each hibernation gets an immutable IPC prefix inside a per-space work directory.
//! Scan and serialization hold only the space writer lock. Recheck the mount
//! before publishing its recovery pointer and allowing the old CSR to go away.
use super::*;
use crate::artifact::{Fingerprint, WorkDir};
use std::{fs, sync::atomic::AtomicU64};

fn key(sid: &str) -> String {
    let mut id = Fingerprint::new("tidegraph.hibernate.v1");
    id.bytes(sid.as_bytes());
    id.finish()
}

fn prefix(work: &WorkDir) -> PathBuf {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    work.path().join(format!(
        "snapshot-{}-{}-{}",
        now_unix_ms(),
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ))
}

// Never accept a path supplied solely by a stored manifest for deletion.
fn owned(work: &WorkDir, prefix: &Path) -> bool {
    prefix.parent() == Some(work.path())
        && prefix
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_prefix("snapshot-"))
            .is_some_and(|name| {
                let mut ids = name.split('-');
                (0..3).all(|_| ids.next().is_some_and(|v| v.parse::<u64>().is_ok()))
                    && ids.next().is_none()
            })
}

fn retire(work: &WorkDir, prefix: &Path) {
    if owned(work, prefix) {
        for (suffix, _) in crate::storage::ipc_files(true, true, true, true, true)
            .into_iter()
            .rev()
        {
            let file = prefix.with_extension(suffix);
            if crate::artifact::check_entry(&file, false).is_ok() {
                let _ = fs::remove_file(file);
            }
        }
    }
}

impl SpaceManager {
    pub(super) fn retire_snapshot(&self, sid: &str, entry: &ManagedSpaceEntry) {
        let previous = match &entry.residency {
            SpaceResidency::Resident(sp) => sp.restored_from.as_deref(),
            SpaceResidency::Hibernated { ipc_prefix, .. } => Some(ipc_prefix.as_path()),
            SpaceResidency::DiskScanned { .. } => None,
        };
        if let Some(path) = previous
            && let Ok(work) = WorkDir::exclusive_existing(&self.cache_dir, &key(sid))
        {
            retire(&work, path);
        }
    }

    pub(super) fn owns_snapshot(cache_dir: &Path, sid: &str, path: &Path) -> bool {
        WorkDir::pin(cache_dir, &key(sid)).is_ok_and(|work| owned(&work, path))
    }

    /// Persist a uniquely named IPC snapshot before moving the recovery pointer.
    /// Readers of old snapshots stay valid. A writer must reacquire a woken space.
    pub fn hibernate_space(&self, space_id: &str) -> Result<bool> {
        let sid = space_id.trim();
        let sp = {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            match guard.get(sid).map(|e| &e.residency) {
                Some(SpaceResidency::Resident(sp)) => Arc::clone(sp),
                _ => return Ok(false),
            }
        };
        let mut retired = sp
            .retired
            .lock()
            .map_err(|_| Error::Internal("SnapshotSpace writer lock poisoned".into()))?;
        if *retired {
            return Ok(false);
        }
        let current = sp.current.load_full();
        let graph = current.materialize_csr_arc()?;
        let work = WorkDir::acquire(&self.cache_dir, &key(sid))?;
        let ipc_prefix = prefix(&work);
        let path = ipc_prefix
            .to_str()
            .ok_or_else(|| Error::InvalidArgument("snapshot path must be UTF-8".into()))?;
        export_graph_ipc(&graph, &ipc_prefix)?;
        let _publication = self.begin_publication()?;
        let mut guard = self
            .spaces
            .write()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        let Some(entry) = guard.get_mut(sid).filter(|entry|matches!(&entry.residency, SpaceResidency::Resident(active) if Arc::ptr_eq(active,&sp))) else {
            drop(guard);
            retire(&work,&ipc_prefix);
            return Ok(false);
        };
        if let Some(store) = &self.meta_store {
            store.publish_hibernation(&StoredSpaceManifest {
                space_id: sid.to_owned(),
                ipc_prefix: path.to_owned(),
                applied_seq: current.applied_seq,
                num_nodes: graph.num_nodes,
                num_edges: graph.num_edges(),
                directed: graph.directed,
                updated_at_ms: now_unix_ms(),
            })?;
        }
        entry.residency = SpaceResidency::Hibernated {
            ipc_prefix,
            applied_seq: current.applied_seq,
            num_nodes: graph.num_nodes,
            counts: graph.edge_counts(),
            directed: graph.directed,
        };
        *retired = true;
        drop(guard);
        if let Some(old) = &sp.restored_from {
            retire(&work, old);
        }
        Ok(true)
    }
}
