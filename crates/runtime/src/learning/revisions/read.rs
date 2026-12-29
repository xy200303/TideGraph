use super::*;

impl Graph {
    /// Reopen only the receipt bundled with this model. The source graph is
    /// verified by content once, then access uses the sampler's pinned identity.
    pub fn restore_training(
        &self,
        root: &Path,
        checkpoint: &TrainingCheckpoint,
        model_checkpoint: u64,
        cancel: &CancellationToken,
    ) -> Result<TrainingSnapshot> {
        cancel.check()?;
        let v = &checkpoint.revision;
        if model_checkpoint != v.model_checkpoint || self.num_nodes() != checkpoint.num_nodes {
            return Err(v.unavailable("model checkpoint or node count mismatch"));
        }
        let snapshot = Snapshot::of(self)?;
        let work = WorkDir::pin(root, &v.key())
            .map_err(|_| v.unavailable("not published or unavailable"))?;
        let (manifest, quota) = checkpoint.load(&work, self.view()?.resource_budget(), cancel)?;
        if manifest.graph != crate::identity::graph_hash(self, cancel, "tg/training-graph/v1")? {
            return Err(v.unavailable("source graph or ID mapping mismatch"));
        }
        Ok(TrainingSnapshot {
            snapshot,
            manifest,
            dir: work.path().join("data"),
            pin: Arc::new(Pin {
                checkpoint: checkpoint.clone(),
                _work: work,
            }),
            _quota: quota,
        })
    }
}

impl TrainingSnapshot {
    pub fn checkpoint(&self) -> &TrainingCheckpoint {
        &self.pin.checkpoint
    }

    /// Use the same cutoff for the graph, all three tables and their inputs.
    /// Quota denial retries shorter seed prefixes, never a different revision.
    pub fn training_prefix(
        &self,
        sampler: &NeighborSampler,
        seeds: &[u32],
    ) -> Result<NeighborBatch> {
        let v = &self.manifest.revision;
        if !self.snapshot.matches(&sampler.snapshot)
            || v.kind != TrainingKind::Tables
            || sampler.options.cutoff_ms != v.cutoff_ms
        {
            return Err(v.unavailable("sampler snapshot, cutoff or table kind mismatch"));
        }
        sampler.prefix(seeds, Some(self))
    }
}

impl BatchRows for TrainingSnapshot {
    fn gather(
        &self,
        ids: &[u32],
        work: &mut Workspace,
        cancel: &CancellationToken,
    ) -> Result<SampledRows> {
        let v = &self.manifest.revision;
        let mut features = work.vector(ids.len().checked_mul(v.width).ok_or_else(overflow)?)?;
        let mut labels = work.vector(ids.len())?;
        let mut split = work.vector(ids.len())?;
        // The join receives sorted global IDs. Decode one page per group
        // and release it before reading the next partition.
        work.reserve(v.window_bytes(self.manifest.num_nodes)?)?;
        let owner = |id: u32| id as usize / v.partition_nodes;
        for group in ids.chunk_by(|a, b| owner(*a) == owner(*b)) {
            cancel.check()?;
            let index = owner(group[0]);
            let page = self.manifest.decode(&self.dir, index)?;
            let values = page.values()?;
            let (y, s) = page.targets()?;
            for &id in group {
                let row = id as usize % v.partition_nodes;
                features.extend_from_slice(&values[row * v.width..(row + 1) * v.width]);
                labels.push(y[row]);
                split.push(s[row]);
            }
        }
        cancel.check()?;
        Ok(SampledRows {
            versions: v.versions,
            pin: Some(self.pin.clone()),
            feature_width: v.width,
            features: work.output(features)?,
            labels: work.output(labels)?,
            split: work.output(split)?,
        })
    }
}
