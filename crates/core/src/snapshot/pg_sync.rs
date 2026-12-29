//! PostgreSQL incremental delta catch-up for managed snapshot spaces.

use super::*;

#[derive(Clone)]
pub(super) struct SpacePgSyncConfig {
    pub dsn: String,
    pub delta_query_template: String,
}

impl SpaceManager {
    /// Obtain a Read-Your-Writes consistent [`GraphSnapshot`] (`applied_seq >= min_required_seq`),
    /// automatically pulling missing `seq_id > applied_seq` rows from PostgreSQL when configured.
    pub fn load_snapshot_at_least(
        &self,
        space_id: &str,
        min_required_seq: i64,
    ) -> Result<Arc<GraphSnapshot>> {
        let space = self.get_or_wake_space(space_id)?;
        let fast = space.load();
        if min_required_seq <= 0 || fast.applied_seq >= min_required_seq {
            return Ok(fast);
        }

        let pg_cfg = {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            guard.get(space_id.trim()).and_then(|e| e.pg_sync.clone())
        };

        space.ensure_min_seq(min_required_seq, |sp, _target| {
            let Some(cfg) = pg_cfg else {
                return Ok(());
            };
            self.pull_and_apply_pg_delta(sp, &cfg)
        })
    }

    /// Explicitly trigger incremental PostgreSQL delta catch-up (`seq_id > applied_seq`) on `space_id`.
    pub fn sync_space_from_pg(
        &self,
        space_id: &str,
        override_dsn: Option<&str>,
        override_query: Option<&str>,
    ) -> Result<ManagedSpaceInfo> {
        let space = self.get_or_wake_space(space_id)?;
        let cfg = {
            let guard = self
                .spaces
                .read()
                .map_err(|_| Error::Internal("SpaceManager lock poisoned".into()))?;
            let stored = guard.get(space_id.trim()).and_then(|e| e.pg_sync.clone());
            match (override_dsn, override_query, stored) {
                (Some(d), Some(q), _) if !d.is_empty() && !q.is_empty() => SpacePgSyncConfig {
                    dsn: d.to_string(),
                    delta_query_template: q.to_string(),
                },
                (None, Some(q), Some(st)) if !q.is_empty() => SpacePgSyncConfig {
                    dsn: st.dsn,
                    delta_query_template: q.to_string(),
                },
                (_, _, Some(st)) => st,
                _ => {
                    return Err(Error::InvalidArgument(format!(
                        "space '{}' has no PostgreSQL delta sync DSN/query configured",
                        space_id
                    )));
                }
            }
        };
        self.pull_and_apply_pg_delta(&space, &cfg)?;
        self.space_info(space_id)
    }

    fn pull_and_apply_pg_delta(
        &self,
        space: &SnapshotSpace,
        cfg: &SpacePgSyncConfig,
    ) -> Result<()> {
        let parent = space.load();
        let cur_seq = parent.applied_seq;
        let sql = cfg
            .delta_query_template
            .replace("{last_seq}", &cur_seq.to_string());
        let rows = crate::pg::pull_pg_delta_rows(&cfg.dsn, &sql)?;
        if rows.is_empty() {
            return Ok(());
        }
        self.commit_external_rows(space, &parent, &rows)
    }

    /// Intern external string/UUID vertex keys for `rows` and apply them atomically to `space_id`.
    pub fn apply_external_delta_rows(
        &self,
        space_id: &str,
        rows: &[crate::pg::PgDeltaRow],
    ) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let space = self.get_or_wake_space(space_id)?;
        self.commit_external_rows(&space, &space.load(), rows)
    }
}
