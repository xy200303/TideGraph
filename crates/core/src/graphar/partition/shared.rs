//! The coordinator owns the stage. Trusted workers resolve a single stage name
//! under a separately configured output root and can only create new chunks.
//! The filesystem must prevent unrelated writers from changing active stages.
use super::{ChunkEncoder, PartitionReceipt, StreamingGraphArWriter, Totals};
use crate::{
    CancellationToken, CsrGraph, Error, Result,
    artifact::{check_entry, write_new},
};
use serde::{Deserialize, Serialize};
use std::{fs, ops::Range, path::Path, sync::Arc};

const RULE_INPUT: &str = ".tg-rule-input.arrow";
const MARKER: &str = ".tg-topk-lease";

fn invalid() -> Error {
    Error::InvalidArgument("invalid or expired GraphAr output assignment".into())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SharedOutput {
    stage: String,
    identity: String,
    // Presence grants checkpoint creation only inside the worker's own
    // output root. The digest binds the global ID mapping in the stage.
    #[serde(skip_serializing_if = "Option::is_none")]
    checkpoint_labels: Option<String>,
    nodes: usize,
    chunk_nodes: usize,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SealedPartition {
    output: SharedOutput,
    chunks: Range<usize>,
    totals: Totals,
    digest: [u8; 32],
}

impl SharedOutput {
    pub fn checkpoint_labels(&self) -> Option<&str> {
        self.checkpoint_labels.as_deref()
    }

    fn open(&self, root: &Path) -> Result<ChunkEncoder> {
        let suffix = self.stage.strip_prefix(".stage-").ok_or_else(invalid)?;
        let (pid, counter) = suffix.split_once('-').ok_or_else(invalid)?;
        for part in [pid, counter] {
            if part.is_empty() || part.len() > 20 || !part.bytes().all(|v| v.is_ascii_digit()) {
                return Err(invalid());
            }
        }
        check_entry(root, true)?;
        let mut path = root.join(&self.stage);
        check_entry(&path, true)?;
        let marker = path.join(MARKER);
        check_entry(&marker, false)?;
        let expected = serde_json::to_vec(self)?;
        if self.chunk_nodes == 0
            || expected.len() > 1024
            || fs::metadata(&marker)?.len() != expected.len() as u64
            || fs::read(marker)? != expected
        {
            return Err(invalid());
        }
        for part in ["edge", "node_sim_node", "ordered_by_source"] {
            path.push(part);
            check_entry(&path, true)?;
        }
        let offsets = path.join("offset");
        let adj = path.join("adj_list");
        check_entry(&offsets, true)?;
        check_entry(&adj, true)?;
        Ok(ChunkEncoder::new(
            offsets,
            adj,
            self.nodes,
            self.chunk_nodes,
        ))
    }

    pub fn verify(
        &self,
        root: &Path,
        identity: &str,
        nodes: usize,
        chunk_nodes: usize,
    ) -> Result<()> {
        if self.identity != identity || self.nodes != nodes || self.chunk_nodes != chunk_nodes {
            return Err(invalid());
        }
        self.open(root).map(drop)
    }

    /// Workers may read only this stage's immutable rule projection.
    pub fn rule_input(
        &self,
        root: &Path,
        expected: &str,
        cancel: &CancellationToken,
    ) -> Result<fs::File> {
        self.open(root)?;
        let path = root.join(&self.stage).join(RULE_INPUT);
        check_entry(&path, false)?;
        let mut hash = crate::artifact::Fingerprint::new("tg/rule-input/v1");
        hash.file_checked(&path, Some(cancel))?;
        if hash.finish() != expected {
            return Err(invalid());
        }
        Ok(fs::File::open(path)?)
    }

    /// Only the worker reads back the compressed bytes to verify its digest.
    pub fn write(
        &self,
        root: &Path,
        chunks: Range<usize>,
        cancel: &CancellationToken,
        mut fill: impl FnMut(usize) -> Result<CsrGraph>,
    ) -> Result<SealedPartition> {
        let encoder = self.open(root)?;
        let mut part = encoder.partition(chunks.clone())?;
        for index in chunks {
            cancel.check()?;
            part.write_tile(index, &fill(index)?)?;
        }
        let receipt = part.seal(cancel)?;
        Ok(SealedPartition {
            output: self.clone(),
            chunks: receipt.chunks,
            totals: receipt.totals,
            digest: receipt.digest,
        })
    }
}

impl StreamingGraphArWriter {
    /// Create a private projection before issuing any worker write grants.
    pub fn stage_rule_input(
        &self,
        cancel: &CancellationToken,
        write: impl FnOnce(fs::File) -> Result<()>,
    ) -> Result<String> {
        if self.shared.is_some() || self.num_chunks_written != 0 {
            return Err(invalid());
        }
        let path = self.output.path().join(RULE_INPUT);
        write(fs::File::create_new(&path)?)?;
        let mut hash = crate::artifact::Fingerprint::new("tg/rule-input/v1");
        hash.file_checked(&path, Some(cancel))?;
        Ok(hash.finish())
    }

    pub fn discard_rule_input(&self) -> Result<()> {
        let path = self.output.path().join(RULE_INPUT);
        check_entry(&path, false)?;
        fs::remove_file(path)?;
        Ok(())
    }

    pub fn share(
        &mut self,
        root: &Path,
        identity: String,
        checkpoints: bool,
        cancel: &CancellationToken,
    ) -> Result<SharedOutput> {
        let path = self.output.path();
        if self.num_chunks_written != 0
            || self.shared.is_some()
            || path.parent() != Some(root.canonicalize()?.as_path())
            || identity.len() != 64
            || !identity.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(invalid());
        }
        let checkpoint_labels = if checkpoints {
            let mut digest = crate::artifact::Fingerprint::new("tg/flight/node-names/v1");
            let labels = path.join("vertex/node/names.txt");
            match fs::symlink_metadata(&labels) {
                Ok(_) => {
                    check_entry(&labels, false)?;
                    digest.number(1);
                    digest.file_checked(&labels, Some(cancel))?;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => digest.number(0),
                Err(e) => return Err(e.into()),
            }
            Some(digest.finish())
        } else {
            None
        };
        let output = SharedOutput {
            checkpoint_labels,
            stage: path
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(invalid)?
                .to_owned(),
            identity,
            nodes: self.encoder.total_nodes,
            chunk_nodes: self.encoder.chunk_nodes,
        };
        write_new(&path.join(MARKER), &serde_json::to_vec(&output)?)?;
        self.shared = Some(output.clone());
        Ok(output)
    }

    /// Validate the job, assigned range, degree bounds and presence of all
    /// expected files. A remote receipt never carries a local generation token.
    pub fn bind_shared(
        &self,
        sealed: SealedPartition,
        expected: Range<usize>,
        top_k: usize,
    ) -> Result<PartitionReceipt> {
        let SealedPartition {
            output,
            chunks,
            totals,
            digest,
        } = sealed;
        let size = self.encoder.chunk_nodes;
        let nodes = self.encoder.total_nodes;
        if self.shared.as_ref() != Some(&output)
            || chunks != expected
            || chunks.is_empty()
            || chunks.end > nodes.div_ceil(size)
        {
            return Err(invalid());
        }
        let rows = chunks.end.saturating_mul(size).min(nodes) - chunks.start * size;
        let degree = totals.max_degree as usize;
        if totals.loops != 0
            || degree > top_k.min(nodes.saturating_sub(1))
            || totals.edges > rows.saturating_mul(degree)
            || totals.largest_tile_edges > totals.edges.min(size.saturating_mul(degree))
            || totals.largest_tile_edges < degree
            || totals.edges > chunks.len().saturating_mul(totals.largest_tile_edges)
        {
            return Err(invalid());
        }
        for index in chunks.clone() {
            for dir in [&self.encoder.offset_dir, &self.encoder.adj_dir] {
                check_entry(&dir.join(format!("chunk{index}.parquet")), false)?;
            }
        }
        Ok(PartitionReceipt {
            generation: Arc::clone(&self.encoder.generation),
            chunks,
            totals,
            digest,
        })
    }

    pub(in crate::graphar) fn revoke_shared(&self) -> Result<()> {
        if let Some(output) = &self.shared {
            let path = self.output.path();
            output.open(path.parent().ok_or_else(invalid)?)?;
            fs::remove_file(path.join(MARKER))?;
        }
        Ok(())
    }
}
