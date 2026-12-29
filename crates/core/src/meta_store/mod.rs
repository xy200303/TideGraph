//! Pure-Rust embedded CoW B+ tree (`redb`) store for space-scoped bidirectional vertex ID
//! dictionaries (`external_key <-> u32`) and PostgreSQL `last_seq_id` snapshot watermarks
//! (`--features redb`).

use std::path::Path;
#[cfg(feature = "redb")]
use std::sync::Arc;
#[cfg(feature = "redb")]
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Default space name used by unscoped single-graph convenience dictionary helpers.
pub const DEFAULT_META_SPACE_ID: &str = "default";

/// True when `tg-core` was compiled with `--features redb`.
#[inline]
pub const fn has_redb_store() -> bool {
    cfg!(feature = "redb")
}

/// Persisted watermark recording the latest upstream change sequence (`last_seq_id`) reflected
/// in a named graph snapshot or space.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotWatermark {
    pub graph_name: String,
    pub last_seq_id: i64,
    pub snapshot_path: Option<String>,
    pub updated_at_ms: i64,
}

/// Persisted scoped API token metadata stored in `redb` (only the SHA-256 digest of the secret
/// portion is persisted; the raw `tg_<id>_<secret>` token is never written to disk).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredApiToken {
    pub id: String,
    pub name: String,
    pub secret_sha256_hex: String,
    pub token_preview: String,
    /// `"read"`, `"write"`, or `"admin"`.
    pub role: String,
    /// Allowed `globset` space patterns (`["*"]`, `["tenant_a:*"]`, or `["acme:cmdb", "shared:*"]`).
    pub space_patterns: Vec<String>,
    pub created_at_ms: i64,
    pub expires_at_ms: Option<i64>,
}

/// Persisted local Arrow IPC hibernated space manifest enabling instant `< 1 ms` auto-remount
/// when `tidegraphd` restarts (never stores plaintext database DSNs or credentials).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredSpaceManifest {
    pub space_id: String,
    pub ipc_prefix: String,
    pub applied_seq: i64,
    pub num_nodes: usize,
    pub num_edges: usize,
    pub directed: bool,
    pub updated_at_ms: i64,
}

#[cfg(feature = "redb")]
mod imp {
    use super::*;
    use redb::{Database, ReadableTable, TableDefinition};

    const SPACE_KEY_TO_ID: TableDefinition<(&str, &str), u32> =
        TableDefinition::new("space_vertex_key_to_id");
    const SPACE_ID_TO_KEY: TableDefinition<(&str, u32), &str> =
        TableDefinition::new("space_vertex_id_to_key");
    const SPACE_NEXT_ID: TableDefinition<&str, u32> = TableDefinition::new("space_next_vertex_id");
    const WATERMARKS: TableDefinition<&str, &[u8]> = TableDefinition::new("graph_watermarks");
    const API_TOKENS: TableDefinition<&str, &[u8]> = TableDefinition::new("api_tokens");
    const SPACE_MANIFESTS: TableDefinition<&str, &[u8]> = TableDefinition::new("space_manifests");

    fn redb_err(err: impl std::fmt::Display) -> Error {
        Error::Io(std::io::Error::other(format!("redb error: {}", err)))
    }

    fn now_epoch_ms() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0)
    }

    fn watermark_payload(
        graph_name: &str,
        last_seq_id: i64,
        snapshot_path: Option<&str>,
    ) -> Result<Vec<u8>> {
        Ok(serde_json::to_vec(&SnapshotWatermark {
            graph_name: graph_name.to_owned(),
            last_seq_id,
            snapshot_path: snapshot_path.map(ToOwned::to_owned),
            updated_at_ms: now_epoch_ms(),
        })?)
    }

    /// ACID, MVCC read-lock-free embedded metadata store backed by pure-Rust `redb`.
    #[derive(Clone, Debug)]
    pub struct LocalMetaStore {
        db: Arc<Database>,
    }

    impl LocalMetaStore {
        /// Create or open a `redb` database file at `db_path`.
        pub fn open(db_path: &Path) -> Result<Self> {
            if let Some(parent) = db_path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let db = Database::create(db_path).map_err(redb_err)?;
            {
                let write_txn = db.begin_write().map_err(redb_err)?;
                let _ = write_txn.open_table(SPACE_KEY_TO_ID).map_err(redb_err)?;
                let _ = write_txn.open_table(SPACE_ID_TO_KEY).map_err(redb_err)?;
                let _ = write_txn.open_table(SPACE_NEXT_ID).map_err(redb_err)?;
                let _ = write_txn.open_table(WATERMARKS).map_err(redb_err)?;
                let _ = write_txn.open_table(API_TOKENS).map_err(redb_err)?;
                let _ = write_txn.open_table(SPACE_MANIFESTS).map_err(redb_err)?;
                write_txn.commit().map_err(redb_err)?;
            }
            Ok(Self { db: Arc::new(db) })
        }

        /// Intern external string/UUID vertex keys into dense `0..N-1` `u32` IDs inside [`DEFAULT_META_SPACE_ID`].
        pub fn intern_nodes(&self, keys: &[&str]) -> Result<Vec<u32>> {
            self.intern_space_nodes(DEFAULT_META_SPACE_ID, keys)
        }

        /// Resolve an external vertex key to its dense `u32` ID inside [`DEFAULT_META_SPACE_ID`].
        pub fn lookup_id(&self, key: &str) -> Result<Option<u32>> {
            self.lookup_space_id(DEFAULT_META_SPACE_ID, key)
        }

        /// Resolve a dense `u32` vertex ID back to its external key inside [`DEFAULT_META_SPACE_ID`].
        pub fn lookup_key(&self, id: u32) -> Result<Option<String>> {
            self.lookup_space_key(DEFAULT_META_SPACE_ID, id)
        }

        /// Total number of unique vertices currently interned inside [`DEFAULT_META_SPACE_ID`].
        pub fn num_interned_nodes(&self) -> Result<u32> {
            self.num_space_nodes(DEFAULT_META_SPACE_ID)
        }

        /// Intern external string/UUID vertex keys scoped to multi-tenant `space_id`.
        /// Existing keys reuse their assigned ID via a lock-free MVCC read check before opening a write transaction.
        pub fn intern_space_nodes(&self, space_id: &str, keys: &[&str]) -> Result<Vec<u32>> {
            let sid = space_id.trim();
            if sid.is_empty() {
                return Err(Error::InvalidArgument("space_id must not be empty".into()));
            }
            if keys.is_empty() {
                return Ok(Vec::new());
            }
            let mut out = vec![u32::MAX; keys.len()];
            let mut any_missing = false;
            {
                let read_txn = self.db.begin_read().map_err(redb_err)?;
                let k2i = read_txn.open_table(SPACE_KEY_TO_ID).map_err(redb_err)?;
                for (idx, &k) in keys.iter().enumerate() {
                    if let Some(guard) = k2i.get((sid, k)).map_err(redb_err)? {
                        out[idx] = guard.value();
                    } else {
                        any_missing = true;
                    }
                }
            }
            if !any_missing {
                return Ok(out);
            }

            let write_txn = self.db.begin_write().map_err(redb_err)?;
            {
                let mut k2i = write_txn.open_table(SPACE_KEY_TO_ID).map_err(redb_err)?;
                let mut i2k = write_txn.open_table(SPACE_ID_TO_KEY).map_err(redb_err)?;
                let mut next_tbl = write_txn.open_table(SPACE_NEXT_ID).map_err(redb_err)?;
                let mut next_id = next_tbl
                    .get(sid)
                    .map_err(redb_err)?
                    .map(|g| g.value())
                    .unwrap_or(0);

                for (idx, &k) in keys.iter().enumerate() {
                    if out[idx] != u32::MAX {
                        continue;
                    }
                    let assigned = if let Some(guard) = k2i.get((sid, k)).map_err(redb_err)? {
                        guard.value()
                    } else {
                        if next_id == u32::MAX {
                            return Err(Error::InvalidArgument(
                                "space vertex dictionary exceeded u32::MAX entries".into(),
                            ));
                        }
                        let id = next_id;
                        next_id += 1;
                        k2i.insert((sid, k), id).map_err(redb_err)?;
                        i2k.insert((sid, id), k).map_err(redb_err)?;
                        id
                    };
                    out[idx] = assigned;
                }
                next_tbl.insert(sid, next_id).map_err(redb_err)?;
            }
            write_txn.commit().map_err(redb_err)?;
            Ok(out)
        }

        /// Lookup `u32` vertex ID for `key` inside `space_id`.
        pub fn lookup_space_id(&self, space_id: &str, key: &str) -> Result<Option<u32>> {
            let sid = space_id.trim();
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let k2i = read_txn.open_table(SPACE_KEY_TO_ID).map_err(redb_err)?;
            Ok(k2i.get((sid, key)).map_err(redb_err)?.map(|g| g.value()))
        }

        /// Lookup external `UUID`/string key for `id` inside `space_id`.
        pub fn lookup_space_key(&self, space_id: &str, id: u32) -> Result<Option<String>> {
            let sid = space_id.trim();
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let i2k = read_txn.open_table(SPACE_ID_TO_KEY).map_err(redb_err)?;
            Ok(i2k
                .get((sid, id))
                .map_err(redb_err)?
                .map(|g| g.value().to_string()))
        }

        /// Batch-resolve `ids` (`u32`) back to external `UUID`/string keys inside `space_id` in a
        /// single lock-free MVCC read transaction ($O(K \log N)$ time, $O(K)$ memory).
        /// Unmapped IDs resolve to `""`, preserving 1:1 positional alignment with `ids`.
        pub fn resolve_space_nodes(&self, space_id: &str, ids: &[u32]) -> Result<Vec<String>> {
            let sid = space_id.trim();
            if sid.is_empty() {
                return Err(Error::InvalidArgument("space_id must not be empty".into()));
            }
            if ids.is_empty() {
                return Ok(Vec::new());
            }
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let i2k = read_txn.open_table(SPACE_ID_TO_KEY).map_err(redb_err)?;
            let mut out = Vec::with_capacity(ids.len());
            for &id in ids {
                let key = i2k
                    .get((sid, id))
                    .map_err(redb_err)?
                    .map(|g| g.value().to_string())
                    .unwrap_or_default();
                out.push(key);
            }
            Ok(out)
        }

        /// Current high-water vertex count allocated inside `space_id`.
        pub fn num_space_nodes(&self, space_id: &str) -> Result<u32> {
            let sid = space_id.trim();
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let next_tbl = read_txn.open_table(SPACE_NEXT_ID).map_err(redb_err)?;
            Ok(next_tbl
                .get(sid)
                .map_err(redb_err)?
                .map(|g| g.value())
                .unwrap_or(0))
        }

        /// Export dense `0..num_space_nodes` external vertex keys for `space_id`.
        pub fn export_space_names(&self, space_id: &str) -> Result<Vec<String>> {
            let sid = space_id.trim();
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let next_tbl = read_txn.open_table(SPACE_NEXT_ID).map_err(redb_err)?;
            let n = next_tbl
                .get(sid)
                .map_err(redb_err)?
                .map(|g| g.value())
                .unwrap_or(0) as usize;
            if n == 0 {
                return Ok(Vec::new());
            }
            let mut out: Vec<String> = (0..n).map(|i| i.to_string()).collect();
            let i2k = read_txn.open_table(SPACE_ID_TO_KEY).map_err(redb_err)?;
            for item in i2k
                .range((sid, 0_u32)..=(sid, u32::MAX))
                .map_err(redb_err)?
            {
                let (k_g, v_g) = item.map_err(redb_err)?;
                let (_, id) = k_g.value();
                if (id as usize) < out.len() {
                    out[id as usize] = v_g.value().to_string();
                }
            }
            Ok(out)
        }

        /// Atomically rewrite the `space_id` vertex dictionary after hole-reclaiming compaction
        /// (`ordered_keys[new_id]` becomes the canonical `0..N_alive-1` mapping).
        pub fn replace_space_dictionary(
            &self,
            space_id: &str,
            ordered_keys: &[String],
        ) -> Result<()> {
            self.publish_dictionary(space_id, None, |insert| {
                for key in ordered_keys {
                    insert(key)?;
                }
                Ok(())
            })
        }

        /// Both directions of the dictionary and the mount watermark share a
        /// transaction. A truncated stream or a duplicate key aborts the replacement.
        pub(crate) fn publish_dictionary(
            &self,
            space_id: &str,
            progress: Option<(i64, Option<&str>)>,
            stream: impl FnOnce(&mut dyn FnMut(&str) -> Result<()>) -> Result<()>,
        ) -> Result<()> {
            let sid = space_id.trim();
            if sid.is_empty() {
                return Err(Error::InvalidArgument("space_id must not be empty".into()));
            }
            let txn = self.db.begin_write().map_err(redb_err)?;
            {
                let mut k2i = txn.open_table(SPACE_KEY_TO_ID).map_err(redb_err)?;
                let mut i2k = txn.open_table(SPACE_ID_TO_KEY).map_err(redb_err)?;
                // Drain only this space. Borrow the removed key before advancing
                // so the replacement needs no in-memory copy of the old dictionary.
                for pair in i2k
                    .extract_from_if((sid, 0_u32)..=(sid, u32::MAX), |_, _| true)
                    .map_err(redb_err)?
                {
                    let (_, key) = pair.map_err(redb_err)?;
                    k2i.remove((sid, key.value())).map_err(redb_err)?;
                }
                let mut next = 0_u32;
                stream(&mut |key| {
                    let id = next;
                    next = next
                        .checked_add(1)
                        .ok_or_else(|| Error::InvalidArgument("dictionary exceeds u32".into()))?;
                    if k2i.insert((sid, key), id).map_err(redb_err)?.is_some() {
                        return Err(Error::InvalidArgument("duplicate external node key".into()));
                    }
                    i2k.insert((sid, id), key).map_err(redb_err)?;
                    Ok(())
                })?;
                txn.open_table(SPACE_NEXT_ID)
                    .map_err(redb_err)?
                    .insert(sid, next)
                    .map_err(redb_err)?;
                if let Some((seq, path)) = progress {
                    let payload = watermark_payload(sid, seq, path)?;
                    txn.open_table(WATERMARKS)
                        .map_err(redb_err)?
                        .insert(sid, payload.as_slice())
                        .map_err(redb_err)?;
                    txn.open_table(SPACE_MANIFESTS)
                        .map_err(redb_err)?
                        .remove(sid)
                        .map_err(redb_err)?;
                }
            }
            txn.commit().map_err(redb_err)?;
            Ok(())
        }

        /// Append assigned keys and advance the live head in one transaction.
        /// The last hibernation manifest remains a separate durable checkpoint.
        pub(crate) fn publish_delta(
            &self,
            sid: &str,
            seq: i64,
            parent_nodes: usize,
            names: Option<&[String]>,
        ) -> Result<()> {
            let payload = watermark_payload(sid, seq, None)?;
            let txn = self.db.begin_write().map_err(redb_err)?;
            if let Some(names) = names {
                let mut next = txn.open_table(SPACE_NEXT_ID).map_err(redb_err)?;
                let start = next
                    .get(sid)
                    .map_err(redb_err)?
                    .map_or(0, |v| v.value() as usize);
                let end = u32::try_from(names.len())
                    .map_err(|_| Error::InvalidArgument("dictionary exceeds u32".into()))?;
                let mut k2i = txn.open_table(SPACE_KEY_TO_ID).map_err(redb_err)?;
                let mut i2k = txn.open_table(SPACE_ID_TO_KEY).map_err(redb_err)?;
                if start > names.len() {
                    return Err(Error::InvalidArgument(
                        "dictionary ahead of replay, replay all outstanding keys".into(),
                    ));
                }
                // After recovery, the durable key prefix can extend beyond
                // the restored IPC snapshot. Every replayed assignment must match.
                let from = parent_nodes.saturating_sub(1).min(start);
                for (id, key) in names[..start].iter().enumerate().skip(from) {
                    if i2k
                        .get((sid, id as u32))
                        .map_err(redb_err)?
                        .is_none_or(|v| v.value() != key)
                        || k2i
                            .get((sid, key.as_str()))
                            .map_err(redb_err)?
                            .is_none_or(|v| v.value() != id as u32)
                    {
                        return Err(Error::InvalidArgument(
                            "space dictionary differs from delta parent".into(),
                        ));
                    }
                }
                for (id, key) in names.iter().enumerate().skip(start) {
                    if k2i
                        .insert((sid, key.as_str()), id as u32)
                        .map_err(redb_err)?
                        .is_some()
                        || i2k
                            .insert((sid, id as u32), key.as_str())
                            .map_err(redb_err)?
                            .is_some()
                    {
                        return Err(Error::InvalidArgument(
                            "duplicate external node key or ID".into(),
                        ));
                    }
                }
                next.insert(sid, end).map_err(redb_err)?;
            }
            txn.open_table(WATERMARKS)
                .map_err(redb_err)?
                .insert(sid, payload.as_slice())
                .map_err(redb_err)?;
            txn.commit().map_err(redb_err)?;
            Ok(())
        }

        /// Persist the latest upstream sequence ID (`last_seq_id`) and optional snapshot file path for `graph_name`.
        pub fn set_watermark(
            &self,
            graph_name: &str,
            last_seq_id: i64,
            snapshot_path: Option<&str>,
        ) -> Result<()> {
            let gname = graph_name.trim();
            if gname.is_empty() {
                return Err(Error::InvalidArgument(
                    "graph_name must not be empty".into(),
                ));
            }
            let payload = watermark_payload(gname, last_seq_id, snapshot_path)?;
            let write_txn = self.db.begin_write().map_err(redb_err)?;
            {
                let mut tbl = write_txn.open_table(WATERMARKS).map_err(redb_err)?;
                tbl.insert(gname, payload.as_slice()).map_err(redb_err)?;
            }
            write_txn.commit().map_err(redb_err)?;
            Ok(())
        }

        /// Read the persisted [`SnapshotWatermark`] for `graph_name`.
        pub fn get_watermark(&self, graph_name: &str) -> Result<Option<SnapshotWatermark>> {
            let gname = graph_name.trim();
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let tbl = read_txn.open_table(WATERMARKS).map_err(redb_err)?;
            let Some(guard) = tbl.get(gname).map_err(redb_err)? else {
                return Ok(None);
            };
            let wm: SnapshotWatermark = serde_json::from_slice(guard.value()).map_err(|e| {
                Error::InvalidArgument(format!("corrupted watermark JSON in redb: {}", e))
            })?;
            Ok(Some(wm))
        }

        /// Persist or update a hashed [`StoredApiToken`] record in `redb`.
        pub fn save_api_token(&self, token: &StoredApiToken) -> Result<()> {
            let tid = token.id.trim();
            if tid.is_empty() {
                return Err(Error::InvalidArgument("token id must not be empty".into()));
            }
            let payload = serde_json::to_vec(token).map_err(|e| {
                Error::InvalidArgument(format!("failed to serialize API token: {}", e))
            })?;
            let write_txn = self.db.begin_write().map_err(redb_err)?;
            {
                let mut tbl = write_txn.open_table(API_TOKENS).map_err(redb_err)?;
                tbl.insert(tid, payload.as_slice()).map_err(redb_err)?;
            }
            write_txn.commit().map_err(redb_err)?;
            Ok(())
        }

        /// List all persisted [`StoredApiToken`] records ordered by token ID.
        pub fn list_api_tokens(&self) -> Result<Vec<StoredApiToken>> {
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let tbl = read_txn.open_table(API_TOKENS).map_err(redb_err)?;
            let mut out = Vec::new();
            for item in tbl.iter().map_err(redb_err)? {
                let (_, vg) = item.map_err(redb_err)?;
                let tok: StoredApiToken = serde_json::from_slice(vg.value()).map_err(|e| {
                    Error::InvalidArgument(format!("corrupted API token JSON in redb: {}", e))
                })?;
                out.push(tok);
            }
            Ok(out)
        }

        /// Remove a persisted [`StoredApiToken`] by `token_id`, returning `true` if it existed.
        pub fn delete_api_token(&self, token_id: &str) -> Result<bool> {
            let tid = token_id.trim();
            if tid.is_empty() {
                return Ok(false);
            }
            let write_txn = self.db.begin_write().map_err(redb_err)?;
            let existed = {
                let mut tbl = write_txn.open_table(API_TOKENS).map_err(redb_err)?;
                let prev = tbl.remove(tid).map_err(redb_err)?;
                prev.is_some()
            };
            write_txn.commit().map_err(redb_err)?;
            Ok(existed)
        }

        /// Persist or update a local Arrow IPC [`StoredSpaceManifest`] for restart auto-recovery.
        pub fn save_space_manifest(&self, manifest: &StoredSpaceManifest) -> Result<()> {
            let sid = manifest.space_id.trim();
            if sid.is_empty() {
                return Err(Error::InvalidArgument("space_id must not be empty".into()));
            }
            let payload = serde_json::to_vec(manifest).map_err(|e| {
                Error::InvalidArgument(format!("failed to serialize space manifest: {}", e))
            })?;
            let write_txn = self.db.begin_write().map_err(redb_err)?;
            {
                let mut tbl = write_txn.open_table(SPACE_MANIFESTS).map_err(redb_err)?;
                tbl.insert(sid, payload.as_slice()).map_err(redb_err)?;
            }
            write_txn.commit().map_err(redb_err)?;
            Ok(())
        }

        /// Recovery must see the watermark and the matching generation together.
        pub(crate) fn publish_hibernation(&self, manifest: &StoredSpaceManifest) -> Result<()> {
            let sid = manifest.space_id.as_str();
            let progress =
                watermark_payload(sid, manifest.applied_seq, Some(&manifest.ipc_prefix))?;
            let payload = serde_json::to_vec(manifest)?;
            let txn = self.db.begin_write().map_err(redb_err)?;
            txn.open_table(WATERMARKS)
                .map_err(redb_err)?
                .insert(sid, progress.as_slice())
                .map_err(redb_err)?;
            txn.open_table(SPACE_MANIFESTS)
                .map_err(redb_err)?
                .insert(sid, payload.as_slice())
                .map_err(redb_err)?;
            txn.commit().map_err(redb_err)?;
            Ok(())
        }

        /// List all persisted [`StoredSpaceManifest`] records for automatic startup re-registration.
        pub fn list_space_manifests(&self) -> Result<Vec<StoredSpaceManifest>> {
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let tbl = read_txn.open_table(SPACE_MANIFESTS).map_err(redb_err)?;
            let mut out = Vec::new();
            for item in tbl.iter().map_err(redb_err)? {
                let (_, vg) = item.map_err(redb_err)?;
                let m: StoredSpaceManifest = serde_json::from_slice(vg.value()).map_err(|e| {
                    Error::InvalidArgument(format!("corrupted space manifest JSON in redb: {}", e))
                })?;
                out.push(m);
            }
            Ok(out)
        }

        /// Delete a persisted [`StoredSpaceManifest`] when a space is explicitly unmounted.
        pub fn delete_space_manifest(&self, space_id: &str) -> Result<bool> {
            let sid = space_id.trim();
            if sid.is_empty() {
                return Ok(false);
            }
            let write_txn = self.db.begin_write().map_err(redb_err)?;
            let existed = {
                let mut tbl = write_txn.open_table(SPACE_MANIFESTS).map_err(redb_err)?;
                let prev = tbl.remove(sid).map_err(redb_err)?;
                if let Some(value) = prev {
                    let old: StoredSpaceManifest = serde_json::from_slice(value.value())?;
                    let mut progress = write_txn.open_table(WATERMARKS).map_err(redb_err)?;
                    let current = progress
                        .get(sid)
                        .map_err(redb_err)?
                        .map(|v| serde_json::from_slice::<SnapshotWatermark>(v.value()))
                        .transpose()?;
                    if let Some(wm) = current
                        && wm.snapshot_path.as_deref() == Some(old.ipc_prefix.as_str())
                    {
                        let data = watermark_payload(sid, wm.last_seq_id, None)?;
                        progress.insert(sid, data.as_slice()).map_err(redb_err)?;
                    }
                    true
                } else {
                    false
                }
            };
            write_txn.commit().map_err(redb_err)?;
            Ok(existed)
        }
    }
}

#[cfg(not(feature = "redb"))]
mod imp {
    use super::*;

    fn not_enabled() -> Error {
        Error::BackendNotAvailable {
            backend: "redb".into(),
            reason: "LocalMetaStore requires compiling TideGraph with `--features redb`".into(),
        }
    }

    #[derive(Clone, Debug)]
    pub struct LocalMetaStore {
        _priv: (),
    }

    impl LocalMetaStore {
        pub fn open(_db_path: &Path) -> Result<Self> {
            Err(not_enabled())
        }

        pub fn intern_nodes(&self, _keys: &[&str]) -> Result<Vec<u32>> {
            Err(not_enabled())
        }

        pub fn lookup_id(&self, _key: &str) -> Result<Option<u32>> {
            Err(not_enabled())
        }

        pub fn lookup_key(&self, _id: u32) -> Result<Option<String>> {
            Err(not_enabled())
        }

        pub fn num_interned_nodes(&self) -> Result<u32> {
            Err(not_enabled())
        }

        pub fn intern_space_nodes(&self, _space_id: &str, _keys: &[&str]) -> Result<Vec<u32>> {
            Err(not_enabled())
        }

        pub fn lookup_space_id(&self, _space_id: &str, _key: &str) -> Result<Option<u32>> {
            Err(not_enabled())
        }

        pub fn lookup_space_key(&self, _space_id: &str, _id: u32) -> Result<Option<String>> {
            Err(not_enabled())
        }

        pub fn resolve_space_nodes(&self, _space_id: &str, _ids: &[u32]) -> Result<Vec<String>> {
            Err(not_enabled())
        }

        pub fn num_space_nodes(&self, _space_id: &str) -> Result<u32> {
            Err(not_enabled())
        }

        pub fn export_space_names(&self, _space_id: &str) -> Result<Vec<String>> {
            Err(not_enabled())
        }

        pub fn replace_space_dictionary(
            &self,
            _space_id: &str,
            _ordered_keys: &[String],
        ) -> Result<()> {
            Err(not_enabled())
        }

        pub(crate) fn publish_dictionary(
            &self,
            _space_id: &str,
            _progress: Option<(i64, Option<&str>)>,
            _stream: impl FnOnce(&mut dyn FnMut(&str) -> Result<()>) -> Result<()>,
        ) -> Result<()> {
            Err(not_enabled())
        }

        pub(crate) fn publish_delta(
            &self,
            _sid: &str,
            _seq: i64,
            _parent_nodes: usize,
            _names: Option<&[String]>,
        ) -> Result<()> {
            Err(not_enabled())
        }

        pub fn set_watermark(
            &self,
            _graph_name: &str,
            _last_seq_id: i64,
            _snapshot_path: Option<&str>,
        ) -> Result<()> {
            Err(not_enabled())
        }

        pub fn get_watermark(&self, _graph_name: &str) -> Result<Option<SnapshotWatermark>> {
            Err(not_enabled())
        }

        pub fn save_api_token(&self, _token: &StoredApiToken) -> Result<()> {
            Err(not_enabled())
        }

        pub fn list_api_tokens(&self) -> Result<Vec<StoredApiToken>> {
            Err(not_enabled())
        }

        pub fn delete_api_token(&self, _token_id: &str) -> Result<bool> {
            Err(not_enabled())
        }

        pub(crate) fn publish_hibernation(&self, _manifest: &StoredSpaceManifest) -> Result<()> {
            Err(not_enabled())
        }

        pub fn save_space_manifest(&self, _manifest: &StoredSpaceManifest) -> Result<()> {
            Err(not_enabled())
        }

        pub fn list_space_manifests(&self) -> Result<Vec<StoredSpaceManifest>> {
            Err(not_enabled())
        }

        pub fn delete_space_manifest(&self, _space_id: &str) -> Result<bool> {
            Err(not_enabled())
        }
    }
}

pub use imp::LocalMetaStore;

#[cfg(all(test, feature = "redb"))]
mod mount_tests;
