//! Pure-Rust embedded CoW B+ tree (`redb`) store for bidirectional vertex ID dictionaries
//! (`external_key <-> u32`), PostgreSQL `last_seq_id` snapshot watermarks, and crash-safe
//! uncompacted [`DeltaOverlay`] journals (`--features redb`).

use std::path::Path;
#[cfg(feature = "redb")]
use std::sync::Arc;
#[cfg(feature = "redb")]
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::dynamic::DeltaOverlay;
use crate::error::{Error, Result};

/// True when `tg-core` was compiled with `--features redb`.
#[inline]
pub const fn has_redb_store() -> bool {
    cfg!(feature = "redb")
}

/// Persisted watermark recording the latest upstream change sequence (`last_seq_id`) reflected
/// in a named graph snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotWatermark {
    pub graph_name: String,
    pub last_seq_id: i64,
    pub snapshot_path: Option<String>,
    pub updated_at_ms: i64,
}

#[cfg(feature = "redb")]
mod imp {
    use super::*;
    use redb::{Database, ReadableTable, ReadableTableMetadata, TableDefinition};

    const KEY_TO_ID: TableDefinition<&str, u32> = TableDefinition::new("vertex_key_to_id");
    const ID_TO_KEY: TableDefinition<u32, &str> = TableDefinition::new("vertex_id_to_key");
    const SPACE_KEY_TO_ID: TableDefinition<(&str, &str), u32> =
        TableDefinition::new("space_vertex_key_to_id");
    const SPACE_ID_TO_KEY: TableDefinition<(&str, u32), &str> =
        TableDefinition::new("space_vertex_id_to_key");
    const SPACE_NEXT_ID: TableDefinition<&str, u32> = TableDefinition::new("space_next_vertex_id");
    const WATERMARKS: TableDefinition<&str, &[u8]> = TableDefinition::new("graph_watermarks");
    const DELTA_LOG: TableDefinition<(&str, i64), &[u8]> = TableDefinition::new("graph_delta_log");

    fn redb_err(err: impl std::fmt::Display) -> Error {
        Error::Io(std::io::Error::other(format!("redb error: {}", err)))
    }

    fn now_epoch_ms() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0)
    }

    fn encode_delta_batch(added: &[(u32, u32, f32)], removed: &[(u32, u32)]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(8 + added.len() * 12 + removed.len() * 8);
        buf.extend_from_slice(&(added.len() as u32).to_le_bytes());
        for &(u, v, w) in added {
            buf.extend_from_slice(&u.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
            buf.extend_from_slice(&w.to_le_bytes());
        }
        buf.extend_from_slice(&(removed.len() as u32).to_le_bytes());
        for &(u, v) in removed {
            buf.extend_from_slice(&u.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf
    }

    fn apply_delta_batch_bytes(
        bytes: &[u8],
        overlay: &mut DeltaOverlay,
        directed: bool,
    ) -> Result<()> {
        if bytes.len() < 8 {
            return Err(Error::InvalidArgument(
                "corrupted redb delta batch (< 8 bytes)".into(),
            ));
        }
        let mut pos = 0_usize;
        let num_add = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        pos += 4;
        if bytes.len() < pos + num_add * 12 + 4 {
            return Err(Error::InvalidArgument(
                "truncated added edges in redb delta batch".into(),
            ));
        }
        if num_add > 0 {
            let mut add_vec = Vec::with_capacity(num_add);
            for _ in 0..num_add {
                let u = u32::from_le_bytes([
                    bytes[pos],
                    bytes[pos + 1],
                    bytes[pos + 2],
                    bytes[pos + 3],
                ]);
                let v = u32::from_le_bytes([
                    bytes[pos + 4],
                    bytes[pos + 5],
                    bytes[pos + 6],
                    bytes[pos + 7],
                ]);
                let w = f32::from_le_bytes([
                    bytes[pos + 8],
                    bytes[pos + 9],
                    bytes[pos + 10],
                    bytes[pos + 11],
                ]);
                add_vec.push((u, v, w));
                pos += 12;
            }
            overlay.add_edges(&add_vec, directed)?;
        }
        let num_rem =
            u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
                as usize;
        pos += 4;
        if bytes.len() != pos + num_rem * 8 {
            return Err(Error::InvalidArgument(
                "truncated removed edges in redb delta batch".into(),
            ));
        }
        if num_rem > 0 {
            let mut rem_vec = Vec::with_capacity(num_rem);
            for _ in 0..num_rem {
                let u = u32::from_le_bytes([
                    bytes[pos],
                    bytes[pos + 1],
                    bytes[pos + 2],
                    bytes[pos + 3],
                ]);
                let v = u32::from_le_bytes([
                    bytes[pos + 4],
                    bytes[pos + 5],
                    bytes[pos + 6],
                    bytes[pos + 7],
                ]);
                rem_vec.push((u, v));
                pos += 8;
            }
            overlay.remove_edges(&rem_vec, directed);
        }
        Ok(())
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
                let _ = write_txn.open_table(KEY_TO_ID).map_err(redb_err)?;
                let _ = write_txn.open_table(ID_TO_KEY).map_err(redb_err)?;
                let _ = write_txn.open_table(SPACE_KEY_TO_ID).map_err(redb_err)?;
                let _ = write_txn.open_table(SPACE_ID_TO_KEY).map_err(redb_err)?;
                let _ = write_txn.open_table(SPACE_NEXT_ID).map_err(redb_err)?;
                let _ = write_txn.open_table(WATERMARKS).map_err(redb_err)?;
                let _ = write_txn.open_table(DELTA_LOG).map_err(redb_err)?;
                write_txn.commit().map_err(redb_err)?;
            }
            Ok(Self { db: Arc::new(db) })
        }

        /// Intern external string/UUID vertex keys into dense `0..N-1` `u32` IDs.
        /// Existing keys reuse their assigned ID via a lock-free MVCC read check before opening a write transaction.
        pub fn intern_nodes(&self, keys: &[&str]) -> Result<Vec<u32>> {
            if keys.is_empty() {
                return Ok(Vec::new());
            }
            let mut out = vec![u32::MAX; keys.len()];
            let mut any_missing = false;
            {
                let read_txn = self.db.begin_read().map_err(redb_err)?;
                let k2i = read_txn.open_table(KEY_TO_ID).map_err(redb_err)?;
                for (idx, &k) in keys.iter().enumerate() {
                    if let Some(guard) = k2i.get(k).map_err(redb_err)? {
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
                let mut k2i = write_txn.open_table(KEY_TO_ID).map_err(redb_err)?;
                let mut i2k = write_txn.open_table(ID_TO_KEY).map_err(redb_err)?;
                let mut next_id = k2i.len().map_err(redb_err)?;

                for (idx, &k) in keys.iter().enumerate() {
                    if out[idx] != u32::MAX {
                        continue;
                    }
                    let assigned = if let Some(guard) = k2i.get(k).map_err(redb_err)? {
                        guard.value()
                    } else {
                        if next_id >= (u32::MAX as u64) {
                            return Err(Error::InvalidArgument(
                                "vertex dictionary exceeded u32::MAX entries".into(),
                            ));
                        }
                        let id = next_id as u32;
                        next_id += 1;
                        k2i.insert(k, id).map_err(redb_err)?;
                        i2k.insert(id, k).map_err(redb_err)?;
                        id
                    };
                    out[idx] = assigned;
                }
            }
            write_txn.commit().map_err(redb_err)?;
            Ok(out)
        }

        /// Resolve an external vertex key to its dense `u32` ID via a lock-free MVCC read transaction.
        pub fn lookup_id(&self, key: &str) -> Result<Option<u32>> {
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let k2i = read_txn.open_table(KEY_TO_ID).map_err(redb_err)?;
            Ok(k2i.get(key).map_err(redb_err)?.map(|g| g.value()))
        }

        /// Resolve a dense `u32` vertex ID back to its external key via a lock-free MVCC read transaction.
        pub fn lookup_key(&self, id: u32) -> Result<Option<String>> {
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let i2k = read_txn.open_table(ID_TO_KEY).map_err(redb_err)?;
            Ok(i2k
                .get(id)
                .map_err(redb_err)?
                .map(|g| g.value().to_string()))
        }

        /// Total number of unique vertices currently interned in this dictionary.
        pub fn num_interned_nodes(&self) -> Result<u32> {
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let k2i = read_txn.open_table(KEY_TO_ID).map_err(redb_err)?;
            Ok(k2i.len().map_err(redb_err)? as u32)
        }

        /// Intern external string/UUID vertex keys scoped to multi-tenant `space_id`.
        pub fn intern_space_nodes(&self, space_id: &str, keys: &[&str]) -> Result<Vec<u32>> {
            if space_id.trim().is_empty() {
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
                    if let Some(guard) = k2i.get((space_id, k)).map_err(redb_err)? {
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
                    .get(space_id)
                    .map_err(redb_err)?
                    .map(|g| g.value())
                    .unwrap_or(0);

                for (idx, &k) in keys.iter().enumerate() {
                    if out[idx] != u32::MAX {
                        continue;
                    }
                    let assigned = if let Some(guard) = k2i.get((space_id, k)).map_err(redb_err)? {
                        guard.value()
                    } else {
                        if next_id == u32::MAX {
                            return Err(Error::InvalidArgument(
                                "space vertex dictionary exceeded u32::MAX entries".into(),
                            ));
                        }
                        let id = next_id;
                        next_id += 1;
                        k2i.insert((space_id, k), id).map_err(redb_err)?;
                        i2k.insert((space_id, id), k).map_err(redb_err)?;
                        id
                    };
                    out[idx] = assigned;
                }
                next_tbl.insert(space_id, next_id).map_err(redb_err)?;
            }
            write_txn.commit().map_err(redb_err)?;
            Ok(out)
        }

        /// Lookup `u32` vertex ID for `key` inside `space_id`.
        pub fn lookup_space_id(&self, space_id: &str, key: &str) -> Result<Option<u32>> {
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let k2i = read_txn.open_table(SPACE_KEY_TO_ID).map_err(redb_err)?;
            Ok(k2i
                .get((space_id, key))
                .map_err(redb_err)?
                .map(|g| g.value()))
        }

        /// Lookup external `UUID`/string key for `id` inside `space_id`.
        pub fn lookup_space_key(&self, space_id: &str, id: u32) -> Result<Option<String>> {
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let i2k = read_txn.open_table(SPACE_ID_TO_KEY).map_err(redb_err)?;
            Ok(i2k
                .get((space_id, id))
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
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let next_tbl = read_txn.open_table(SPACE_NEXT_ID).map_err(redb_err)?;
            Ok(next_tbl
                .get(space_id)
                .map_err(redb_err)?
                .map(|g| g.value())
                .unwrap_or(0))
        }

        /// Export dense `0..num_space_nodes` external vertex keys for `space_id`.
        pub fn export_space_names(&self, space_id: &str) -> Result<Vec<String>> {
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let next_tbl = read_txn.open_table(SPACE_NEXT_ID).map_err(redb_err)?;
            let n = next_tbl
                .get(space_id)
                .map_err(redb_err)?
                .map(|g| g.value())
                .unwrap_or(0) as usize;
            if n == 0 {
                return Ok(Vec::new());
            }
            let mut out: Vec<String> = (0..n).map(|i| i.to_string()).collect();
            let i2k = read_txn.open_table(SPACE_ID_TO_KEY).map_err(redb_err)?;
            for item in i2k
                .range((space_id, 0_u32)..=(space_id, u32::MAX))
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
            if space_id.trim().is_empty() {
                return Err(Error::InvalidArgument("space_id must not be empty".into()));
            }
            let write_txn = self.db.begin_write().map_err(redb_err)?;
            {
                let mut k2i = write_txn.open_table(SPACE_KEY_TO_ID).map_err(redb_err)?;
                let mut i2k = write_txn.open_table(SPACE_ID_TO_KEY).map_err(redb_err)?;
                let mut next_tbl = write_txn.open_table(SPACE_NEXT_ID).map_err(redb_err)?;

                let mut old_ids = Vec::new();
                let mut old_keys = Vec::new();
                for item in i2k
                    .range((space_id, 0_u32)..=(space_id, u32::MAX))
                    .map_err(redb_err)?
                {
                    let (kg, vg) = item.map_err(redb_err)?;
                    old_ids.push(kg.value().1);
                    old_keys.push(vg.value().to_string());
                }
                for id in old_ids {
                    let _ = i2k.remove((space_id, id)).map_err(redb_err)?;
                }
                for key in old_keys {
                    let _ = k2i.remove((space_id, key.as_str())).map_err(redb_err)?;
                }

                for (new_id, key) in ordered_keys.iter().enumerate() {
                    let uid = new_id as u32;
                    k2i.insert((space_id, key.as_str()), uid)
                        .map_err(redb_err)?;
                    i2k.insert((space_id, uid), key.as_str())
                        .map_err(redb_err)?;
                }
                next_tbl
                    .insert(space_id, ordered_keys.len() as u32)
                    .map_err(redb_err)?;
            }
            write_txn.commit().map_err(redb_err)?;
            Ok(())
        }

        /// Persist the latest upstream sequence ID (`last_seq_id`) and optional snapshot file path for `graph_name`.
        pub fn set_watermark(
            &self,
            graph_name: &str,
            last_seq_id: i64,
            snapshot_path: Option<&str>,
        ) -> Result<()> {
            if graph_name.trim().is_empty() {
                return Err(Error::InvalidArgument(
                    "graph_name must not be empty".into(),
                ));
            }
            let wm = SnapshotWatermark {
                graph_name: graph_name.to_string(),
                last_seq_id,
                snapshot_path: snapshot_path.map(ToOwned::to_owned),
                updated_at_ms: now_epoch_ms(),
            };
            let payload = serde_json::to_vec(&wm).map_err(|e| {
                Error::InvalidArgument(format!("failed to serialize watermark: {}", e))
            })?;
            let write_txn = self.db.begin_write().map_err(redb_err)?;
            {
                let mut tbl = write_txn.open_table(WATERMARKS).map_err(redb_err)?;
                tbl.insert(graph_name, payload.as_slice())
                    .map_err(redb_err)?;
            }
            write_txn.commit().map_err(redb_err)?;
            Ok(())
        }

        /// Read the persisted [`SnapshotWatermark`] for `graph_name`.
        pub fn get_watermark(&self, graph_name: &str) -> Result<Option<SnapshotWatermark>> {
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let tbl = read_txn.open_table(WATERMARKS).map_err(redb_err)?;
            let Some(guard) = tbl.get(graph_name).map_err(redb_err)? else {
                return Ok(None);
            };
            let wm: SnapshotWatermark = serde_json::from_slice(guard.value()).map_err(|e| {
                Error::InvalidArgument(format!("corrupted watermark JSON in redb: {}", e))
            })?;
            Ok(Some(wm))
        }

        /// Durably append an incremental delta batch (`added` / `removed` edges) at `seq_id` for `graph_name`.
        pub fn append_delta(
            &self,
            graph_name: &str,
            seq_id: i64,
            added: &[(u32, u32, f32)],
            removed: &[(u32, u32)],
        ) -> Result<()> {
            if graph_name.trim().is_empty() {
                return Err(Error::InvalidArgument(
                    "graph_name must not be empty".into(),
                ));
            }
            let payload = encode_delta_batch(added, removed);
            let write_txn = self.db.begin_write().map_err(redb_err)?;
            {
                let mut tbl = write_txn.open_table(DELTA_LOG).map_err(redb_err)?;
                tbl.insert((graph_name, seq_id), payload.as_slice())
                    .map_err(redb_err)?;
            }
            write_txn.commit().map_err(redb_err)?;
            Ok(())
        }

        /// Replay all uncompacted delta batches persisted for `graph_name` in ascending `seq_id` order
        /// (directed edges), returning `(latest_delta_seq_id, DeltaOverlay)`.
        pub fn load_delta_overlay(&self, graph_name: &str) -> Result<(Option<i64>, DeltaOverlay)> {
            self.load_delta_overlay_with_direction(graph_name, true)
        }

        /// Replay all uncompacted delta batches persisted for `graph_name` with explicit `directed`
        /// symmetry, returning `(latest_delta_seq_id, DeltaOverlay)`.
        pub fn load_delta_overlay_with_direction(
            &self,
            graph_name: &str,
            directed: bool,
        ) -> Result<(Option<i64>, DeltaOverlay)> {
            let read_txn = self.db.begin_read().map_err(redb_err)?;
            let tbl = read_txn.open_table(DELTA_LOG).map_err(redb_err)?;
            let mut overlay = DeltaOverlay::new();
            let mut max_seq: Option<i64> = None;

            for item in tbl
                .range((graph_name, i64::MIN)..=(graph_name, i64::MAX))
                .map_err(redb_err)?
            {
                let (k_guard, v_guard) = item.map_err(redb_err)?;
                let (_g, seq_id) = k_guard.value();
                apply_delta_batch_bytes(v_guard.value(), &mut overlay, directed)?;
                max_seq = Some(seq_id);
            }
            Ok((max_seq, overlay))
        }

        /// Prune persisted delta batches for `graph_name` with `seq_id <= max_seq_id` after snapshot compaction.
        pub fn clear_delta_up_to(&self, graph_name: &str, max_seq_id: i64) -> Result<usize> {
            let write_txn = self.db.begin_write().map_err(redb_err)?;
            let removed_count = {
                let mut tbl = write_txn.open_table(DELTA_LOG).map_err(redb_err)?;
                let mut keys_to_remove = Vec::new();
                for item in tbl
                    .range((graph_name, i64::MIN)..=(graph_name, max_seq_id))
                    .map_err(redb_err)?
                {
                    let (k_guard, _) = item.map_err(redb_err)?;
                    let (_, seq_id) = k_guard.value();
                    keys_to_remove.push(seq_id);
                }
                for seq in &keys_to_remove {
                    let _ = tbl.remove((graph_name, *seq)).map_err(redb_err)?;
                }
                keys_to_remove.len()
            };
            write_txn.commit().map_err(redb_err)?;
            Ok(removed_count)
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

        pub fn append_delta(
            &self,
            _graph_name: &str,
            _seq_id: i64,
            _added: &[(u32, u32, f32)],
            _removed: &[(u32, u32)],
        ) -> Result<()> {
            Err(not_enabled())
        }

        pub fn load_delta_overlay(&self, _graph_name: &str) -> Result<(Option<i64>, DeltaOverlay)> {
            Err(not_enabled())
        }

        pub fn load_delta_overlay_with_direction(
            &self,
            _graph_name: &str,
            _directed: bool,
        ) -> Result<(Option<i64>, DeltaOverlay)> {
            Err(not_enabled())
        }

        pub fn clear_delta_up_to(&self, _graph_name: &str, _max_seq_id: i64) -> Result<usize> {
            Err(not_enabled())
        }
    }
}

pub use imp::LocalMetaStore;
