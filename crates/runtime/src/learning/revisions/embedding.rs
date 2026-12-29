//! Frozen embeddings share the streaming cosine kernel. A building block
//! can cross multiple training ranges and never needs all rows in memory.
use super::*;

impl TrainingSnapshot {
    pub(crate) fn embedding_layout(&self, graph: &Graph) -> Result<(usize, usize)> {
        let v = &self.manifest.revision;
        if !matches!(v.kind, TrainingKind::FrozenEmbeddings(_))
            || !self.snapshot.matches(&Snapshot::of(graph)?)
        {
            return Err(v.unavailable("embedding source or graph identity mismatch"));
        }
        Ok((v.width, v.window_bytes(self.manifest.num_nodes)?))
    }

    pub(crate) fn embedding_key(&self, kernel: &str) -> String {
        format!(
            "tg/frozen-embedding/v1/{kernel}/{}",
            self.checkpoint().digest
        )
    }

    pub(crate) fn verify_embeddings(&self, cancel: &CancellationToken) -> Result<()> {
        self.manifest.verify(&self.dir, cancel)
    }

    pub(crate) fn read_embeddings(
        &self,
        first: usize,
        mut out: &mut [f32],
        cancel: &CancellationToken,
    ) -> Result<usize> {
        let v = &self.manifest.revision;
        let len = out.len();
        if !len.is_multiple_of(v.width)
            || first
                .checked_add(len / v.width)
                .is_none_or(|end| end > self.manifest.num_nodes)
        {
            return Err(invalid("invalid embedding row range"));
        }
        let mut row = first;
        while !out.is_empty() {
            cancel.check()?;
            let page = self.manifest.decode(&self.dir, row / v.partition_nodes)?;
            let values = &page.values()?[(row % v.partition_nodes) * v.width..];
            let count = out.len().min(values.len());
            let (block, rest) = out.split_at_mut(count);
            block.copy_from_slice(&values[..count]);
            out = rest;
            row += count / v.width;
        }
        Ok(len)
    }
}
