use super::*;
use tg_core::{
    Headroom,
    Resource::{Host, Scratch},
    artifact::TrainingStage,
    storage::training::Page,
};

/// A single writer accepts one complete global range at a time. Within that
/// range rows may arrive in any order. Dropping a writer discards its own stage.
pub struct TrainingWriter {
    stage: TrainingStage,
    manifest: Manifest,
    _reservation: Reservation,
    cancel: CancellationToken,
}

impl Graph {
    pub fn training_writer(
        &self,
        root: &Path,
        revision: TrainingRevision,
        cancel: &CancellationToken,
    ) -> Result<TrainingWriter> {
        cancel.check()?;
        let nodes = self.num_nodes();
        revision.validate(nodes)?;
        if revision.cutoff_ms.is_some() && !self.has_timestamps() {
            return Err(invalid("training cutoff requires graph timestamps"));
        }
        let count = nodes.div_ceil(revision.partition_nodes);
        let manifest_bytes = revision.manifest_bytes(nodes)?;
        let host = manifest_bytes
            .checked_mul(3)
            .and_then(|b| b.checked_add(revision.window_bytes(nodes).ok()?))
            .ok_or_else(overflow)?;
        let disk = revision
            .page_bytes(nodes)?
            .checked_add(count.checked_mul(4096).ok_or_else(overflow)?)
            .and_then(|n| n.checked_add(manifest_bytes))
            .ok_or_else(overflow)?;
        let view = self.view()?;
        let budget = view.resource_budget();
        let reserve = budget.reserve_measured(&[(Host, host), (Scratch(0), disk)], || {
            let available = Headroom::local(Some(root));
            [
                (Host, available.default_host_bytes().unwrap_or(0)),
                (Scratch(0), available.scratch_bytes.unwrap_or(0)),
            ]
        })?;
        let graph = crate::identity::graph_hash(self, cancel, "tg/training-graph/v1")?;
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(count)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        let stage = TrainingStage::create(root, &revision.key())?;
        Ok(TrainingWriter {
            stage,
            manifest: Manifest {
                revision,
                num_nodes: nodes,
                graph,
                pages,
            },
            _reservation: reserve,
            cancel: cancel.clone(),
        })
    }
}

fn buffer<T>(size: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(size)
        .map_err(|e| Error::Runtime(e.to_string()))?;
    Ok(v)
}

impl TrainingWriter {
    pub fn write_tables(
        &mut self,
        revision: &TrainingRevision,
        ids: &[u32],
        features: &[f32],
        labels: &[i64],
        split: &[u8],
    ) -> Result<()> {
        self.append(revision, ids, features, Some((labels, split)))
    }

    pub fn write_embeddings(
        &mut self,
        revision: &TrainingRevision,
        ids: &[u32],
        vectors: &[f32],
    ) -> Result<()> {
        self.append(revision, ids, vectors, None)
    }

    fn append(
        &mut self,
        revision: &TrainingRevision,
        ids: &[u32],
        values: &[f32],
        targets: Option<(&[i64], &[u8])>,
    ) -> Result<()> {
        self.cancel.check()?;
        if *revision != self.manifest.revision
            || targets.is_some() != (revision.kind == TrainingKind::Tables)
        {
            return Err(invalid(
                "unexpected training source revision or column kind",
            ));
        }
        let index = self.manifest.pages.len();
        let first = index
            .checked_mul(revision.partition_nodes)
            .ok_or_else(overflow)?;
        let n = self.manifest.page_nodes(index)?;
        let width = revision.width;
        if ids.len() != n
            || n.checked_mul(width) != Some(values.len())
            || targets.is_some_and(|(labels, split)| labels.len() != n || split.len() != n)
        {
            return Err(invalid("incomplete training range or incorrect width"));
        }
        let mut order = buffer(n)?;
        order.resize(n, u32::MAX);
        for (row, &id) in ids.iter().enumerate() {
            let slot = (id as usize)
                .checked_sub(first)
                .and_then(|i| order.get_mut(i))
                .filter(|entry| **entry == u32::MAX)
                .ok_or_else(|| invalid("duplicate or out-of-partition training ID"))?;
            *slot = row as u32;
        }
        let mut matrix = buffer(values.len())?;
        let mut aligned = if targets.is_some() {
            Some((buffer(n)?, buffer(n)?))
        } else {
            None
        };
        for (i, &row) in order.iter().enumerate() {
            if i.is_multiple_of(4096) {
                self.cancel.check()?;
            }
            let row = row as usize;
            let slice = &values[row * width..(row + 1) * width];
            if !slice.iter().all(|v| v.is_finite()) {
                return Err(invalid("non-finite feature or embedding"));
            }
            matrix.extend_from_slice(slice);
            if let (Some((y, s)), Some((labels, split))) = (targets, &mut aligned) {
                labels.push(y[row]);
                split.push(s[row]);
            }
        }
        let page = Page {
            width,
            values: matrix,
            targets: aligned,
        };
        let path = page_path(self.stage.path(), index);
        let hash = page.write(&path, &self.manifest.binding(index)?)?;
        self.manifest.pages.push(hash);
        Ok(())
    }

    /// No receipt exists until every expected range is present and sealed.
    pub fn finish(self) -> Result<TrainingCheckpoint> {
        self.cancel.check()?;
        self.manifest.verify(self.stage.path(), &self.cancel)?;
        let data = serde_json::to_vec(&self.manifest)?;
        write_new(&self.stage.path().join("manifest.json"), &data)?;
        let receipt = TrainingCheckpoint {
            revision: self.manifest.revision,
            num_nodes: self.manifest.num_nodes,
            digest: digest(&data),
        };
        self.stage.publish(&self.cancel)?;
        Ok(receipt)
    }
}
