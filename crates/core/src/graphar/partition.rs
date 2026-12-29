//! A worker owns a consecutive range of GraphAr chunks. The coordinator only
//! receives a sealed range after the worker has verified the encoded files.
mod shared;
use super::{ChunkEncoder, StreamingGraphArWriter};
use crate::{CancellationToken, CsrGraph, Error, Result, artifact::check_entry};
use sha2::{Digest, Sha256};
pub use shared::{SealedPartition, SharedOutput};
use std::fs::File;
use std::io::{self, Read, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

#[derive(Default, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Totals {
    pub edges: usize,
    pub loops: usize,
    pub largest_tile_edges: usize,
    pub max_degree: u32,
}

impl Totals {
    pub(super) fn merge(&mut self, other: &Self) -> Result<()> {
        self.edges = self
            .edges
            .checked_add(other.edges)
            .ok_or_else(|| Error::InvalidArgument("GraphAr edge count overflow".into()))?;
        self.loops += other.loops;
        self.max_degree = self.max_degree.max(other.max_degree);
        self.largest_tile_edges = self.largest_tile_edges.max(other.largest_tile_edges);
        Ok(())
    }
}

/// Hash exactly the bytes accepted by the writer, followed by the file length.
/// A local sequential writer skips hashing and does not reread the files.
pub(super) struct ChunkFile<'a> {
    file: File,
    bytes: u64,
    digest: Option<&'a mut Sha256>,
}

impl<'a> ChunkFile<'a> {
    pub(super) fn create(dir: &Path, index: usize, digest: Option<&'a mut Sha256>) -> Result<Self> {
        let file = File::create_new(dir.join(format!("chunk{index}.parquet")))?;
        Ok(Self {
            file,
            bytes: 0,
            digest,
        })
    }
}

impl Write for ChunkFile<'_> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let n = self.file.write(data)?;
        if let Some(h) = &mut self.digest {
            h.update(&data[..n]);
            self.bytes += n as u64;
        }
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

impl Drop for ChunkFile<'_> {
    fn drop(&mut self) {
        if let Some(h) = &mut self.digest {
            h.update(self.bytes.to_le_bytes());
        }
    }
}

fn partition_digest(chunks: &Range<usize>) -> Sha256 {
    let mut h = Sha256::new();
    h.update(b"tg/graphar/partition/v1");
    h.update((chunks.start as u64).to_le_bytes());
    h.update((chunks.end as u64).to_le_bytes());
    h
}

/// An in-process capability. Only the writer that issued it can accept it.
/// No graph arrays, filenames or mutable references cross the worker boundary.
pub struct PartitionReceipt {
    generation: Arc<()>,
    chunks: Range<usize>,
    totals: Totals,
    digest: [u8; 32],
}

impl PartitionReceipt {
    pub fn chunks(&self) -> Range<usize> {
        self.chunks.clone()
    }

    pub fn edges(&self) -> usize {
        self.totals.edges
    }

    pub fn largest_tile_edges(&self) -> usize {
        self.totals.largest_tile_edges
    }

    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }
}

pub struct GraphArPartition<'a> {
    writer: &'a ChunkEncoder,
    chunks: Range<usize>,
    next: usize,
    totals: Totals,
    digest: Sha256,
}

impl GraphArPartition<'_> {
    pub fn write_tile(&mut self, index: usize, tile: &CsrGraph) -> Result<()> {
        if index != self.next || index >= self.chunks.end {
            return Err(Error::InvalidArgument(
                "tile outside the next assigned row range".into(),
            ));
        }
        let stats = self
            .writer
            .encode_chunk(index, tile, Some(&mut self.digest))?;
        self.totals.merge(&stats)?;
        self.next += 1;
        Ok(())
    }

    /// Re-read compressed bytes on the owning worker in bounded space. Never
    /// decode a second CSR and never transfer the bytes to the coordinator.
    pub fn seal(self, cancel: &CancellationToken) -> Result<PartitionReceipt> {
        cancel.check()?;
        if self.next != self.chunks.end {
            return Err(Error::InvalidArgument(
                "missing GraphAr partition chunks".into(),
            ));
        }
        let expected: [u8; 32] = self.digest.finalize().into();
        let mut h = partition_digest(&self.chunks);
        let mut buffer = [0u8; 32768];
        for index in self.chunks.clone() {
            for dir in [&self.writer.offset_dir, &self.writer.adj_dir] {
                let path = dir.join(format!("chunk{index}.parquet"));
                check_entry(&path, false)?;
                let mut input = File::open(path)?;
                let mut bytes = 0u64;
                loop {
                    cancel.check()?;
                    let n = input.read(&mut buffer)?;
                    if n == 0 {
                        break;
                    }
                    h.update(&buffer[..n]);
                    bytes += n as u64;
                }
                h.update(bytes.to_le_bytes());
            }
        }
        let actual: [u8; 32] = h.finalize().into();
        if actual != expected {
            return Err(Error::InvalidArgument(
                "GraphAr partition checksum mismatch".into(),
            ));
        }
        Ok(PartitionReceipt {
            generation: Arc::clone(&self.writer.generation),
            chunks: self.chunks,
            totals: self.totals,
            digest: expected,
        })
    }
}

impl StreamingGraphArWriter {
    /// Exclusive file creation also prevents a retried worker overwriting a
    /// completed or partially written chunk from this stage.
    pub fn partition(&self, chunks: Range<usize>) -> Result<GraphArPartition<'_>> {
        if self.shared.is_some() || chunks.start < self.num_chunks_written {
            return Err(Error::InvalidArgument(
                "unavailable GraphAr partition".into(),
            ));
        }
        self.encoder.partition(chunks)
    }
}

impl ChunkEncoder {
    fn partition(&self, chunks: Range<usize>) -> Result<GraphArPartition<'_>> {
        if chunks.is_empty() || chunks.end > self.total_nodes.div_ceil(self.chunk_nodes) {
            return Err(Error::InvalidArgument("invalid GraphAr chunk range".into()));
        }
        Ok(GraphArPartition {
            writer: self,
            next: chunks.start,
            digest: partition_digest(&chunks),
            chunks,
            totals: Totals::default(),
        })
    }
}

impl StreamingGraphArWriter {
    /// Accept receipts in source order. A retained receipt cannot be replayed
    /// against a later job, even if it uses the same path and row layout.
    pub fn accept_partition(&mut self, receipt: PartitionReceipt) -> Result<()> {
        if !Arc::ptr_eq(&self.encoder.generation, &receipt.generation)
            || receipt.chunks.start != self.num_chunks_written
        {
            return Err(Error::InvalidArgument(
                "stale or non-contiguous GraphAr partition".into(),
            ));
        }
        self.totals.merge(&receipt.totals)?;
        self.num_chunks_written = receipt.chunks.end;
        Ok(())
    }
}
