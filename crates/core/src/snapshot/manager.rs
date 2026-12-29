//! Multi-tenant space registry, disk hibernation budget, and node ID resolution (`SpaceManager`).

use super::*;

/// Summary status of a multi-tenant graph space managed by [`SpaceManager`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManagedSpaceInfo {
    pub space_id: String,
    pub num_nodes: usize,
    /// Visible adjacency entries at applied_seq. Buffered edits are counted separately.
    pub num_edges: usize,
    pub logical_num_edges: usize,
    pub num_self_loops: usize,
    pub pending_segments: usize,
    pub pending_delta_entries: usize,
    pub applied_seq: i64,
    pub directed: bool,
    pub hibernated: bool,
    pub has_pg_sync: bool,
    #[serde(default)]
    pub disk_scanned: bool,
    #[serde(default)]
    pub resident_bytes: usize,
}

pub(super) enum SpaceResidency {
    Resident(Arc<SnapshotSpace>),
    Hibernated {
        ipc_prefix: PathBuf,
        applied_seq: i64,
        num_nodes: usize,
        counts: EdgeCounts,
        directed: bool,
    },
    DiskScanned {
        catalog: Arc<DiskGraphCatalog>,
        applied_seq: i64,
    },
}

pub(super) struct ManagedSpaceEntry {
    pub(super) residency: SpaceResidency,
    pub(super) pg_sync: Option<SpacePgSyncConfig>,
    pipeline_lock: Arc<Mutex<()>>,
}

/// Multi-tenant graph space manager with `ArcSwap` lock-free reads, Read-Your-Writes PG delta
/// catch-up, single-flight per-space pipeline locks, byte-budgeted LRU `mmap` hibernation,
/// and automatic restart manifest recovery from `redb`.
pub struct SpaceManager {
    pub(super) spaces: RwLock<BTreeMap<String, ManagedSpaceEntry>>,
    // Serialize the redb commit with its in-memory swap. Readers do not
    // take this lock while a mount streams a dictionary into redb.
    pub(super) publication: Arc<Mutex<()>>,
    pub(super) cache_dir: PathBuf,
    pub(super) meta_store: Option<LocalMetaStore>,
    max_resident_spaces: usize,
    max_resident_bytes: Option<usize>,
    idle_ttl_ms: i64,
}

impl SpaceManager {
    /// Construct a [`SpaceManager`] storing hibernated Arrow IPC snapshots under `cache_dir`.
    pub fn new(
        cache_dir: PathBuf,
        meta_store: Option<LocalMetaStore>,
        max_resident_spaces: usize,
        idle_ttl_ms: i64,
    ) -> Self {
        Self::with_memory_budget(
            cache_dir,
            meta_store,
            max_resident_spaces,
            None,
            idle_ttl_ms,
        )
    }

    /// Construct a [`SpaceManager`] with an optional hard resident heap byte budget (`max_resident_bytes`)
    /// and automatically recover any previously hibernated spaces recorded in `meta_store`.
    pub fn with_memory_budget(
        cache_dir: PathBuf,
        meta_store: Option<LocalMetaStore>,
        max_resident_spaces: usize,
        max_resident_bytes: Option<usize>,
        idle_ttl_ms: i64,
    ) -> Self {
        let mut recovered = BTreeMap::new();
        if let Some(ref store) = meta_store
            && let Ok(manifests) = store.list_space_manifests()
        {
            for m in manifests {
                let prefix = PathBuf::from(&m.ipc_prefix);
                // Read just the immutable IPC index. A mismatched manifest
                // cannot supply counts for a different snapshot.
                if Self::owns_snapshot(&cache_dir, &m.space_id, &prefix)
                    && prefix.with_extension("edges.arrow").exists()
                    && let Ok(index) = crate::ipc::IpcGraph::open(&prefix)
                    && index.directed == m.directed
                    && index.counts.entries == m.num_edges
                    && index.num_nodes() == m.num_nodes
                {
                    recovered.insert(
                        m.space_id,
                        ManagedSpaceEntry {
                            residency: SpaceResidency::Hibernated {
                                ipc_prefix: prefix,
                                applied_seq: m.applied_seq,
                                num_nodes: m.num_nodes,
                                counts: index.counts,
                                directed: m.directed,
                            },
                            pg_sync: None,
                            pipeline_lock: Arc::new(Mutex::new(())),
                        },
                    );
                }
            }
        }
        Self {
            spaces: RwLock::new(recovered),
            publication: Arc::new(Mutex::new(())),
            cache_dir,
            meta_store,
            max_resident_spaces: max_resident_spaces.max(1),
            max_resident_bytes: max_resident_bytes.filter(|&b| b > 0),
            idle_ttl_ms: idle_ttl_ms.max(1_000),
        }
    }

    /// Configured cache directory root for hibernated Arrow IPC space files.
    #[inline]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Configured maximum resident byte budget, if any.
    #[inline]
    pub fn max_resident_bytes(&self) -> Option<usize> {
        self.max_resident_bytes
    }

    /// Total estimated heap memory currently occupied by all resident graph spaces in bytes.
    pub fn resident_memory_bytes(&self) -> usize {
        let Ok(guard) = self.spaces.read() else {
            return 0;
        };
        guard
            .values()
            .map(|e| match e.residency {
                SpaceResidency::Resident(ref sp) => sp.load().estimated_heap_bytes(),
                SpaceResidency::Hibernated { .. } | SpaceResidency::DiskScanned { .. } => 0,
            })
            .sum()
    }

    /// Borrow the optional embedded `redb` [`LocalMetaStore`].
    #[inline]
    pub fn meta_store(&self) -> Option<&LocalMetaStore> {
        self.meta_store.as_ref()
    }

    fn detach(entry: Option<&ManagedSpaceEntry>) {
        if let Some(SpaceResidency::Resident(space)) = entry.map(|e| &e.residency) {
            space.detached.store(true, Ordering::Release);
        }
    }

    pub(super) fn begin_publication(&self) -> Result<std::sync::MutexGuard<'_, ()>> {
        self.publication
            .lock()
            .map_err(|_| Error::Internal("space publication lock poisoned".into()))
    }

    /// Publish a resident graph with its sequence and optional upstream query.
    pub fn mount_space(
        &self,
        space_id: &str,
        base_csr: CsrGraph,
        applied_seq: i64,
        pg_dsn: Option<String>,
        pg_delta_query_template: Option<String>,
    ) -> Result<ManagedSpaceInfo> {
        let sid = space_id.trim();
        if sid.is_empty() {
            return Err(Error::InvalidArgument("space_id must not be empty".into()));
        }

        let publication = self.begin_publication()?;
        // Two graphs of equal size may have unrelated ID maps. A fresh
        // numeric mount cannot inherit external labels from the old snapshot.
        if let Some(store) = &self.meta_store {
            store.publish_dictionary(sid, Some((applied_seq, None)), |insert| {
                for name in base_csr.node_names.as_deref().unwrap_or_default() {
                    insert(name)?;
                }
                Ok(())
            })?;
        }

        let snap = GraphSnapshot::from_base(Arc::new(base_csr), applied_seq);
        let space = Arc::new(SnapshotSpace::new(sid, snap).managed(self));
        let pg_sync = match (pg_dsn, pg_delta_query_template) {
            (Some(dsn), Some(tpl)) if !dsn.trim().is_empty() && !tpl.trim().is_empty() => {
                Some(SpacePgSyncConfig {
                    dsn,
                    delta_query_template: tpl,
                })
            }
            _ => None,
        };

        let info = Self::info_from_resident(sid, &space, pg_sync.is_some());
        let previous = {
            let mut guard = self
                .spaces
                .write()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            guard.insert(
                sid.to_string(),
                ManagedSpaceEntry {
                    residency: SpaceResidency::Resident(space),
                    pg_sync,
                    pipeline_lock: Arc::new(Mutex::new(())),
                },
            )
        };
        Self::detach(previous.as_ref());
        drop(publication);
        if let Some(previous) = previous {
            self.retire_snapshot(sid, &previous);
        }
        let _ = self.enforce_resident_cap(Some(sid));
        Ok(info)
    }

    /// Mount a named read-only [`DiskGraphCatalog`] without copying its adjacency arrays.
    pub fn mount_disk_catalog(
        &self,
        space_id: &str,
        catalog: Arc<DiskGraphCatalog>,
        applied_seq: i64,
    ) -> Result<ManagedSpaceInfo> {
        let sid = space_id.trim();
        if sid.is_empty() {
            return Err(Error::InvalidArgument("space_id must not be empty".into()));
        }
        let publication = self.begin_publication()?;
        if let Some(ref store) = self.meta_store {
            store.publish_dictionary(sid, Some((applied_seq, None)), |insert| {
                catalog.visit_node_names(insert)
            })?;
        }
        let info = ManagedSpaceInfo {
            space_id: sid.to_string(),
            num_nodes: catalog.num_nodes,
            num_edges: catalog.num_edges,
            logical_num_edges: catalog.edge_counts().logical,
            num_self_loops: catalog.edge_counts().self_loops,
            pending_segments: 0,
            pending_delta_entries: 0,
            applied_seq,
            directed: catalog.directed,
            hibernated: false,
            has_pg_sync: false,
            disk_scanned: true,
            resident_bytes: 0,
        };
        let mut guard = self
            .spaces
            .write()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        let previous = guard.insert(
            sid.to_string(),
            ManagedSpaceEntry {
                residency: SpaceResidency::DiskScanned {
                    catalog,
                    applied_seq,
                },
                pg_sync: None,
                pipeline_lock: Arc::new(Mutex::new(())),
            },
        );
        drop(guard);
        Self::detach(previous.as_ref());
        drop(publication);
        if let Some(previous) = previous {
            self.retire_snapshot(sid, &previous);
        }
        Ok(info)
    }

    /// If `space_id` is mounted as an out-of-core `< 1 MB` [`DiskGraphCatalog`], return `(catalog, applied_seq)`.
    pub fn get_disk_catalog(&self, space_id: &str) -> Result<Option<(Arc<DiskGraphCatalog>, i64)>> {
        let sid = space_id.trim();
        let guard = self
            .spaces
            .read()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        Ok(guard.get(sid).and_then(|e| match e.residency {
            SpaceResidency::DiskScanned {
                ref catalog,
                applied_seq,
            } => Some((Arc::clone(catalog), applied_seq)),
            _ => None,
        }))
    }

    /// Unmount and drop `space_id` (removing any hibernated Arrow IPC cache files and persisted manifest).
    pub fn unmount_space(&self, space_id: &str) -> Result<bool> {
        let sid = space_id.trim();
        let publication = self.begin_publication()?;
        let mut guard = self
            .spaces
            .write()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        if let Some(store) = &self.meta_store {
            store.delete_space_manifest(sid)?;
        }
        let removed_entry = guard.remove(sid);
        let existed = removed_entry.is_some();
        drop(guard);
        Self::detach(removed_entry.as_ref());
        drop(publication);
        if let Some(entry) = removed_entry {
            self.retire_snapshot(sid, &entry);
        }
        Ok(existed)
    }

    /// Acquire the single-flight pipeline lock for `space_id` (returns `None` if another heavy
    /// pipeline is already running on `space_id`, preventing duplicate concurrent PG rebuilds).
    pub fn try_acquire_pipeline_lock(&self, space_id: &str) -> Result<Arc<Mutex<()>>> {
        let mut guard = self
            .spaces
            .write()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        if let Some(entry) = guard.get(space_id.trim()) {
            return Ok(Arc::clone(&entry.pipeline_lock));
        }
        let empty = CsrGraph::new_with_direction(0, vec![0], Vec::new(), Vec::new(), true)?;
        let space = Arc::new(
            SnapshotSpace::new(
                space_id.trim(),
                GraphSnapshot::from_base(Arc::new(empty), 0),
            )
            .managed(self),
        );
        let lock = Arc::new(Mutex::new(()));
        guard.insert(
            space_id.trim().to_string(),
            ManagedSpaceEntry {
                residency: SpaceResidency::Resident(space),
                pg_sync: None,
                pipeline_lock: Arc::clone(&lock),
            },
        );
        Ok(lock)
    }

    /// Get the resident [`SnapshotSpace`] for `space_id`, transparently waking it via Arrow IPC
    /// `mmap` in milliseconds if it was hibernated.
    pub fn get_or_wake_space(&self, space_id: &str) -> Result<Arc<SnapshotSpace>> {
        let sid = space_id.trim();
        {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            let entry = guard
                .get(sid)
                .ok_or_else(|| Error::InvalidArgument(format!("space '{}' is not mounted", sid)))?;
            if let SpaceResidency::Resident(ref sp) = entry.residency {
                return Ok(Arc::clone(sp));
            }
            if matches!(entry.residency, SpaceResidency::DiskScanned { .. }) {
                return Err(Error::InvalidArgument(format!(
                    "space '{}' is mounted in read-only out-of-core scan_* mode",
                    sid
                )));
            }
        }

        // Wake hibernated space under write lock via Arrow IPC `mmap`:
        let mut guard = self
            .spaces
            .write()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        let entry = guard
            .get_mut(sid)
            .ok_or_else(|| Error::InvalidArgument(format!("space '{}' is not mounted", sid)))?;
        match entry.residency {
            SpaceResidency::Resident(ref sp) => Ok(Arc::clone(sp)),
            SpaceResidency::DiskScanned { .. } => Err(Error::InvalidArgument(format!(
                "space '{}' is mounted in read-only out-of-core scan_* mode",
                sid
            ))),
            SpaceResidency::Hibernated {
                ref ipc_prefix,
                applied_seq,
                ..
            } => {
                let csr = import_graph_ipc_mmap(ipc_prefix)?;
                let mut space =
                    SnapshotSpace::new(sid, GraphSnapshot::from_base(Arc::new(csr), applied_seq))
                        .managed(self);
                space.restored_from = Some(ipc_prefix.clone());
                let sp = Arc::new(space);
                entry.residency = SpaceResidency::Resident(Arc::clone(&sp));
                Ok(sp)
            }
        }
    }

    fn info_from_resident(
        space_id: &str,
        space: &SnapshotSpace,
        has_pg_sync: bool,
    ) -> ManagedSpaceInfo {
        Self::info_from_snapshot(space_id, &space.current.load(), has_pg_sync)
    }

    pub(super) fn info_from_snapshot(
        space_id: &str,
        snap: &GraphSnapshot,
        has_pg_sync: bool,
    ) -> ManagedSpaceInfo {
        ManagedSpaceInfo {
            space_id: space_id.to_string(),
            num_nodes: snap.effective_num_nodes,
            num_edges: snap.counts.entries,
            logical_num_edges: snap.counts.logical,
            num_self_loops: snap.counts.self_loops,
            pending_segments: snap.segments.len(),
            pending_delta_entries: snap.pending_delta_entries(),
            applied_seq: snap.applied_seq,
            directed: snap.base.directed,
            hibernated: false,
            has_pg_sync,
            disk_scanned: false,
            resident_bytes: snap.estimated_heap_bytes(),
        }
    }

    /// Batch-resolve dense `u32` vertex IDs back to external `UUID`/string keys for `space_id` in
    /// $O(K)$ (resident in-memory names) or $O(K \log N)$ (`redb` dictionary without waking disk).
    /// Unmapped or out-of-bounds IDs resolve to `""`, preserving 1:1 positional alignment with `ids`.
    pub fn resolve_space_nodes(&self, space_id: &str, ids: &[u32]) -> Result<Vec<String>> {
        let sid = space_id.trim();
        if sid.is_empty() {
            return Err(Error::InvalidArgument("space_id must not be empty".into()));
        }
        if ids.is_empty() {
            return Ok(Vec::new());
        }

        // A resident generation owns all of its names. Filling gaps from
        // another dictionary can leak labels from a later live head.
        let resolve = |snap: &GraphSnapshot| {
            ids.iter()
                .map(|&id| snap.node_name(id as usize).unwrap_or_default().to_owned())
                .collect()
        };
        let publication = self.begin_publication()?;
        let spaces = self
            .spaces
            .read()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        let Some(entry) = spaces.get(sid) else {
            // InternSpaceNodes also supports standalone metadata dictionaries.
            return self
                .meta_store
                .as_ref()
                .ok_or_else(|| Error::InvalidArgument(format!("space '{sid}' is not mounted")))?
                .resolve_space_nodes(sid, ids);
        };
        let dictionary = |store: &LocalMetaStore, n: usize| -> Result<Vec<String>> {
            let mut names = store.resolve_space_nodes(sid, ids)?;
            for (&id, name) in ids.iter().zip(&mut names) {
                if id as usize >= n {
                    name.clear();
                }
            }
            Ok(names)
        };
        match &entry.residency {
            SpaceResidency::Resident(sp) => {
                let snap = sp.load();
                drop(spaces);
                drop(publication);
                Ok(resolve(&snap))
            }
            SpaceResidency::DiskScanned { catalog, .. } => {
                if let Some(store) = &self.meta_store {
                    return dictionary(store, catalog.num_nodes);
                }
                let catalog = Arc::clone(catalog);
                drop(spaces);
                drop(publication);
                let names = catalog.load_node_names()?;
                Ok(ids
                    .iter()
                    .map(|&id| {
                        names
                            .as_ref()
                            .and_then(|ns| ns.get(id as usize))
                            .cloned()
                            .unwrap_or_default()
                    })
                    .collect())
            }
            SpaceResidency::Hibernated {
                ipc_prefix,
                applied_seq,
                num_nodes,
                ..
            } => {
                if let Some(store) = &self.meta_store
                    && let Some(wm) = store.get_watermark(sid)?
                    && wm.last_seq_id == *applied_seq
                    && wm.snapshot_path.as_deref().map(Path::new) == Some(ipc_prefix.as_path())
                {
                    return dictionary(store, *num_nodes);
                }
                // A later live head may have appended keys beyond this checkpoint.
                drop(spaces);
                drop(publication);
                Ok(resolve(&self.get_or_wake_space(sid)?.load()))
            }
        }
    }

    /// Return metadata for a single `space_id`.
    pub fn space_info(&self, space_id: &str) -> Result<ManagedSpaceInfo> {
        let sid = space_id.trim();
        let guard = self
            .spaces
            .read()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        let entry = guard
            .get(sid)
            .ok_or_else(|| Error::InvalidArgument(format!("space '{}' is not mounted", sid)))?;
        Ok(Self::describe_space(sid, entry))
    }

    fn describe_space(sid: &str, entry: &ManagedSpaceEntry) -> ManagedSpaceInfo {
        let has_pg = entry.pg_sync.is_some();
        let (num_nodes, counts, applied_seq, directed, hibernated) = match entry.residency {
            SpaceResidency::Resident(ref sp) => return Self::info_from_resident(sid, sp, has_pg),
            SpaceResidency::Hibernated {
                applied_seq,
                num_nodes,
                counts,
                directed,
                ..
            } => (num_nodes, counts, applied_seq, directed, true),
            SpaceResidency::DiskScanned {
                ref catalog,
                applied_seq,
            } => (
                catalog.num_nodes,
                catalog.edge_counts(),
                applied_seq,
                catalog.directed,
                false,
            ),
        };
        ManagedSpaceInfo {
            space_id: sid.to_string(),
            num_nodes,
            num_edges: counts.entries,
            logical_num_edges: counts.logical,
            num_self_loops: counts.self_loops,
            pending_segments: 0,
            pending_delta_entries: 0,
            applied_seq,
            directed,
            hibernated,
            has_pg_sync: has_pg,
            disk_scanned: !hibernated,
            resident_bytes: 0,
        }
    }

    /// List all mounted and hibernated graph spaces.
    pub fn list_spaces(&self) -> Result<Vec<ManagedSpaceInfo>> {
        let guard = self
            .spaces
            .read()
            .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
        Ok(guard
            .iter()
            .map(|(sid, entry)| Self::describe_space(sid, entry))
            .collect())
    }

    /// Hibernate spaces idle longer than `self.idle_ttl_ms` onto local Arrow IPC files, freeing RAM.
    pub fn evict_idle_spaces(&self) -> Result<usize> {
        let cutoff = now_unix_ms() - self.idle_ttl_ms;
        let candidates: Vec<String> = {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            guard
                .iter()
                .filter_map(|(sid, entry)| match entry.residency {
                    SpaceResidency::Resident(ref sp) if sp.last_access_unix_ms() <= cutoff => {
                        Some(sid.clone())
                    }
                    _ => None,
                })
                .collect()
        };
        let mut count = 0;
        for sid in candidates {
            if self.hibernate_space(&sid)? {
                count += 1;
            }
        }
        Ok(count)
    }

    /// Enforce both `max_resident_spaces` count limit and `max_resident_bytes` memory budget
    /// by hibernating the least-recently-accessed resident spaces onto `mmap`-ready Arrow IPC files.
    pub fn enforce_memory_budget(&self, pin_space_id: Option<&str>) -> Result<()> {
        self.enforce_resident_cap(pin_space_id)
    }

    fn enforce_resident_cap(&self, pin_space_id: Option<&str>) -> Result<()> {
        let mut resident_lru: Vec<(i64, usize, String)> = {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            guard
                .iter()
                .filter_map(|(sid, entry)| match entry.residency {
                    SpaceResidency::Resident(ref sp) => Some((
                        sp.last_access_unix_ms(),
                        sp.load().estimated_heap_bytes(),
                        sid.clone(),
                    )),
                    SpaceResidency::Hibernated { .. } | SpaceResidency::DiskScanned { .. } => None,
                })
                .collect()
        };
        let mut cur_count = resident_lru.len();
        let mut cur_bytes: usize = resident_lru.iter().map(|&(_, b, _)| b).sum();
        let over_count = cur_count > self.max_resident_spaces;
        let over_bytes = self.max_resident_bytes.is_some_and(|cap| cur_bytes > cap);
        if !over_count && !over_bytes {
            return Ok(());
        }
        resident_lru.sort_unstable_by_key(|&(ts, _, _)| ts);
        for (_, bytes, sid) in resident_lru {
            let still_over_count = cur_count > self.max_resident_spaces;
            let still_over_bytes = self.max_resident_bytes.is_some_and(|cap| cur_bytes > cap);
            if !still_over_count && !still_over_bytes {
                break;
            }
            if pin_space_id == Some(sid.as_str()) {
                continue;
            }
            if self.hibernate_space(&sid)? {
                cur_count = cur_count.saturating_sub(1);
                cur_bytes = cur_bytes.saturating_sub(bytes);
            }
        }
        Ok(())
    }
}
