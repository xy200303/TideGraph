//! Two private buckets per final chunk. Forward records are already sorted.
//! Reverse records are sorted within the target range after the last source.
mod encode;
mod runs;
use super::{DiskGraphCatalog, StreamingGraphArWriter, snapshot::GROUP};
use crate::{
    CancellationToken, CsrGraph, Error, NeighborPolicy, Result,
    artifact::{Fingerprint, check_entry},
    csv_stream::{BoundedBucketWriter, bucket_path},
    graph::pairing::{self, Choice},
};
use std::{fs, path::Path, sync::Arc};

const RECORD_BYTES: usize = 12;
const BUFFER_BYTES: usize = 1 << 20;

struct Bucket {
    count: usize,
    committed: bool,
    digest: Fingerprint,
    last: Option<(u32, u32)>,
    sorted: bool,
}

fn hash() -> Fingerprint {
    Fingerprint::new("tg/topk-pairs/v1")
}

fn invalid() -> Error {
    Error::InvalidArgument("incomplete or corrupt Top-K pair bucket".into())
}

impl Bucket {
    fn read(self, dir: &Path, index: usize, cancel: &CancellationToken) -> Result<Vec<Choice>> {
        let path = bucket_path(dir, index);
        let Some(mut cursor) = runs::Cursor::bucket(&path, self)? else {
            return Ok(Vec::new());
        };
        let mut result = Vec::new();
        cursor.fill(&mut result, cancel)?;
        if cursor.next()?.is_some() {
            return Err(invalid());
        }
        drop(cursor);
        fs::remove_file(path)?;
        Ok(result)
    }
}

/// Bound to a single private output generation. The writer owns cleanup.
pub struct PairBuckets {
    generation: Arc<()>,
    policy: NeighborPolicy,
    files: BoundedBucketWriter,
    buckets: Vec<Bucket>,
    written: usize,
    failed: bool,
}

impl PairBuckets {
    /// At most one additional file during sorting, shared across ranges.
    pub fn sort_scratch_bytes(&self) -> Result<usize> {
        let count = self
            .buckets
            .iter()
            .skip(1)
            .step_by(2)
            .filter(|b| !b.sorted && b.count > GROUP)
            .map(|b| b.count)
            .max()
            .unwrap_or(0);
        if count == 0 {
            return Ok(0);
        }
        count
            .checked_mul(RECORD_BYTES)
            .and_then(|n| n.checked_add(4096))
            .ok_or_else(invalid)
    }

    /// Both orientations of each choice and block rounding for two files per range.
    pub fn scratch_bytes(tiles: usize, choices: usize) -> Result<usize> {
        let records = choices.checked_mul(2 * RECORD_BYTES).ok_or_else(invalid)?;
        tiles
            .checked_mul(8192)
            .and_then(|n| records.checked_add(n))
            .ok_or_else(invalid)
    }

    /// Peak includes staging buffers, at most one page of sorted records,
    /// one encoded page and the run directory and footer. The planner owns
    /// admission and adds job metadata and vertex labels separately.
    pub fn merge_bytes(
        tiles: usize,
        rows: usize,
        top_k: usize,
        entries: usize,
        policy: NeighborPolicy,
    ) -> Result<usize> {
        let page = entries.min(GROUP);
        let groups = if entries > GROUP {
            entries.div_ceil(GROUP)
        } else {
            0
        };
        // Streaming allocates one full page even for a small mutual output.
        let output = if policy == NeighborPolicy::Mutual && groups == 0 {
            page.min(rows.checked_mul(top_k).ok_or_else(invalid)?)
        } else {
            page
        };
        let bytes = |count: usize, width: usize| count.checked_mul(width).ok_or_else(invalid);
        [
            Self::staging_bytes(tiles)?,
            8 << 20, // Parquet, input readers and temporary writer
            bytes(rows, 44)?,
            8,
            bytes(groups, 8192)?, // run descriptors and Parquet footer per group
            bytes(page, RECORD_BYTES)?,
            bytes(output, 56)?, // 8 bytes for adjacency and 48 for encoding
        ]
        .into_iter()
        .try_fold(0usize, |a, b| a.checked_add(b).ok_or_else(invalid))
    }

    pub fn staging_bytes(tiles: usize) -> Result<usize> {
        // Include both vector directories, geometric growth and one flush.
        tiles
            .checked_mul(2 * (size_of::<Bucket>() + 4 * size_of::<Vec<u8>>()))
            .and_then(|v| v.checked_add(2 * BUFFER_BYTES))
            .ok_or_else(invalid)
    }

    pub fn largest_bucket_entries(&self) -> usize {
        self.buckets
            .as_chunks::<2>()
            .0
            .iter()
            .map(|p| p[0].count.saturating_add(p[1].count))
            .max()
            .unwrap_or(0)
    }

    /// Summarize the directed choices owned by one in-process worker.
    /// Independent of the order in which other workers submitted their rows.
    pub fn partition_digest(&self, chunks: std::ops::Range<usize>) -> Result<[u8; 32]> {
        if self.failed || chunks.start >= chunks.end || chunks.end > self.buckets.len() / 2 {
            return Err(invalid());
        }
        let mut h = Fingerprint::new("tg/topk-forward-partition/v1");
        for index in chunks {
            let b = &self.buckets[2 * index];
            if !b.committed {
                return Err(invalid());
            }
            h.number(index as u64);
            h.number(b.count as u64);
            h.bytes(&b.digest.clone().finish_bytes());
        }
        Ok(h.finish_bytes())
    }

    fn append(&mut self, index: usize, u: u32, v: u32, w: f32) -> Result<()> {
        let bucket = &mut self.buckets[index];
        bucket.count = bucket.count.checked_add(1).ok_or_else(invalid)?;
        bucket.sorted &= bucket.last.is_none_or(|key| key < (u, v));
        bucket.last = Some((u, v));
        bucket.digest.file_bytes(&u.to_le_bytes());
        bucket.digest.file_bytes(&v.to_le_bytes());
        bucket.digest.file_bytes(&w.to_le_bytes());
        self.files.push(index, u, v, w, None)
    }

    pub fn push(
        &mut self,
        writer: &StreamingGraphArWriter,
        index: usize,
        tile: &CsrGraph,
        cancel: &CancellationToken,
    ) -> Result<()> {
        let layout = &writer.encoder;
        let first = index.checked_mul(layout.chunk_nodes).ok_or_else(invalid)?;
        if self.failed
            || !Arc::ptr_eq(&self.generation, &layout.generation)
            || first >= layout.total_nodes
            || self.buckets[2 * index].committed
            || tile.num_nodes != layout.chunk_nodes.min(layout.total_nodes - first)
        {
            return Err(invalid());
        }
        pairing::validate(tile, first, layout.total_nodes, cancel)?;
        // A partial append cannot be replayed within this generation.
        self.failed = true;
        for (i, (u, v, w)) in pairing::choices(tile, first).enumerate() {
            if i % 4096 == 0 {
                cancel.check()?;
            }
            self.append(2 * index, u, v, w)?;
            self.append(2 * (v as usize / layout.chunk_nodes) + 1, v, u, w)?;
        }
        self.buckets[2 * index].committed = true;
        self.written += 1;
        self.failed = false;
        Ok(())
    }
}

impl StreamingGraphArWriter {
    pub fn pair_buckets(&self, policy: NeighborPolicy) -> Result<Option<PairBuckets>> {
        if policy == NeighborPolicy::Directed {
            return Ok(None);
        }
        if self.num_chunks_written != 0 || self.shared.is_some() {
            return Err(invalid());
        }
        let n = self.encoder.total_nodes.div_ceil(self.encoder.chunk_nodes);
        let dir = self.output.path().join("pairs");
        fs::create_dir(&dir)?;
        let files = BoundedBucketWriter::new(dir)?.with_staging_limit(BUFFER_BYTES);
        let mut buckets = Vec::new();
        let slots = n.checked_mul(2).ok_or_else(invalid)?;
        buckets
            .try_reserve_exact(slots)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        buckets.resize_with(slots, || Bucket {
            count: 0,
            committed: false,
            digest: hash(),
            last: None,
            sorted: true,
        });
        Ok(Some(PairBuckets {
            generation: Arc::clone(&self.encoder.generation),
            policy,
            files,
            buckets,
            written: 0,
            failed: false,
        }))
    }

    pub fn finish_pairs(
        mut self,
        mut pairs: PairBuckets,
        cancel: &CancellationToken,
    ) -> Result<DiskGraphCatalog> {
        let n = self.encoder.total_nodes;
        let width = self.encoder.chunk_nodes;
        if pairs.failed
            || !Arc::ptr_eq(&pairs.generation, &self.encoder.generation)
            || pairs.written != n.div_ceil(width)
            || self.num_chunks_written != 0
            || self.shared.is_some()
        {
            return Err(invalid());
        }
        cancel.check()?;
        pairs.files.flush_all()?;
        drop(pairs.files);
        let dir = self.output.path().join("pairs");
        let mut buckets = pairs.buckets.into_iter();
        for i in 0..pairs.written {
            cancel.check()?;
            let a = buckets.next().ok_or_else(invalid)?;
            let b = buckets.next().ok_or_else(invalid)?;
            if a.count.saturating_add(b.count) > GROUP {
                self.encode_pairs(&dir, [a, b], pairs.policy, cancel)?;
                continue;
            }
            let out = a.read(&dir, 2 * i, cancel)?;
            let sorted = b.sorted;
            let mut incoming = b.read(&dir, 2 * i + 1, cancel)?;
            if !sorted {
                incoming.sort_unstable_by_key(|&(u, v, _)| (u, v));
            }
            let cap = if pairs.policy == NeighborPolicy::Union {
                out.len().checked_add(incoming.len()).ok_or_else(invalid)?
            } else {
                out.len().min(incoming.len())
            };
            let first = i * width;
            let rows = width.min(n - first);
            let tile = pairing::merge(
                first..first + rows,
                out.into_iter(),
                incoming.into_iter(),
                cap,
                pairs.policy,
                cancel,
            )?
            .tile(rows)?;
            self.write_tile(i, &tile)?;
        }
        fs::remove_dir(dir)?;
        self.finish_layout(false, cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_hub_uses_no_runs_and_rejected_tail_still_checks_integrity() -> Result<()> {
        let parent = std::env::temp_dir().join(format!("tg-ordered-pairs-{}", std::process::id()));
        fs::create_dir(&parent)?;
        let token = CancellationToken::default();
        let n = GROUP + 5;
        for damaged in [true, false] {
            let dest = parent.join("graph");
            let writer = StreamingGraphArWriter::new(&dest, n, GROUP)?;
            let mut pairs = writer
                .pair_buckets(NeighborPolicy::Mutual)?
                .ok_or_else(invalid)?;
            // All sources except node zero select zero. No selection is mutual.
            let tile = CsrGraph::new_tile(
                GROUP,
                (0..=GROUP).map(|x| x.saturating_sub(1) as i64).collect(),
                vec![0; GROUP - 1],
                vec![0.5; GROUP - 1],
            )?;
            pairs.push(&writer, 0, &tile, &token)?;
            let tile = CsrGraph::new_tile(5, (0..=5).collect(), vec![0; 5], vec![0.5; 5])?;
            pairs.push(&writer, 1, &tile, &token)?;
            assert_eq!(pairs.sort_scratch_bytes()?, 0);
            if damaged {
                use std::io::{Seek, SeekFrom, Write};
                pairs.files.flush_all()?;
                let p = bucket_path(&writer.output.path().join("pairs"), 1);
                let mut f = fs::OpenOptions::new().write(true).open(p)?;
                f.seek(SeekFrom::End(-4))?;
                f.write_all(&0.75f32.to_le_bytes())?;
                drop(f);
                assert!(matches!(writer.finish_pairs(pairs,&token),
                    Err(Error::InvalidArgument(msg)) if msg.contains("corrupt")));
                assert_eq!(fs::read_dir(&parent)?.count(), 0);
            } else {
                let catalog = writer.finish_pairs(pairs, &token)?;
                assert_eq!(catalog.num_edges, 0);
                assert_eq!(catalog.read_chunk(0)?.indptr, vec![0; GROUP + 1]);
                assert_eq!(catalog.read_chunk(1)?.indptr, vec![0; 6]);
            }
        }
        fs::remove_dir_all(parent)?;
        Ok(())
    }

    #[test]
    fn same_length_corruption_never_publishes_a_partial_generation() -> Result<()> {
        let parent = std::env::temp_dir().join(format!("tg-pairs-{}", std::process::id()));
        fs::create_dir(&parent)?;
        let dest = parent.join("graph");
        let writer = StreamingGraphArWriter::new(&dest, 2, 1)?;
        let token = CancellationToken::default();
        let mut pairs = writer
            .pair_buckets(NeighborPolicy::Union)?
            .ok_or_else(invalid)?;
        for i in 0..2 {
            let tile = CsrGraph::new_tile(1, vec![0, 1], vec![1 - i as u32], vec![1.])?;
            pairs.push(&writer, i, &tile, &token)?;
        }
        pairs.files.flush_all()?;
        // Change only the weight of the last reverse record. One chunk is
        // already encoded when the reader discovers the bad digest.
        let path = bucket_path(&writer.output.path().join("pairs"), 3);
        let mut data = fs::read(&path)?;
        data[8] ^= 1;
        fs::write(path, data)?;
        assert!(matches!(writer.finish_pairs(pairs, &token),
            Err(Error::InvalidArgument(msg)) if msg.contains("corrupt")));
        assert_eq!(fs::read_dir(&parent)?.count(), 0);
        fs::remove_dir(parent)?;
        Ok(())
    }
}
