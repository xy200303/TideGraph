//! Stream one hot range to GraphAr. Keep row boundaries even across empty
//! ranges, and bound the encoder's row group independently of a hub's degree.
use super::super::{ArrowWriter, ChunkEncoder, ChunkFile, Compression, Totals, WriterProperties};
use super::{
    Bucket, CancellationToken, Choice, GROUP, NeighborPolicy, Result, StreamingGraphArWriter,
    bucket_path, invalid, pairing,
    runs::{self, Cursor},
};
use std::{fs, path::Path, sync::Arc};

struct Page<'a> {
    encoder: &'a ChunkEncoder,
    writer: ArrowWriter<ChunkFile<'a>>,
    indices: Vec<u32>,
    weights: Vec<f32>,
}

impl Page<'_> {
    fn flush(&mut self) -> Result<()> {
        if !self.indices.is_empty() {
            self.writer.write(&self.encoder.adjacency_batch(
                std::mem::take(&mut self.indices),
                std::mem::take(&mut self.weights),
            )?)?;
        }
        Ok(())
    }

    fn push(&mut self, v: u32, w: f32) -> Result<()> {
        if self.indices.is_empty() {
            self.indices
                .try_reserve_exact(GROUP)
                .map_err(|_| invalid())?;
            self.weights
                .try_reserve_exact(GROUP)
                .map_err(|_| invalid())?;
        }
        self.indices.push(v);
        self.weights.push(w);
        if self.indices.len() == GROUP {
            self.flush()?;
        }
        Ok(())
    }
}

impl StreamingGraphArWriter {
    pub(super) fn encode_pairs(
        &mut self,
        dir: &Path,
        buckets: [Bucket; 2],
        policy: NeighborPolicy,
        cancel: &CancellationToken,
    ) -> Result<()> {
        let i = self.num_chunks_written;
        let [out, incoming] = buckets;
        let forward_path = bucket_path(dir, 2 * i);
        let mut reverse_path = bucket_path(dir, 2 * i + 1);
        let mut forward = Cursor::bucket(&forward_path, out)?;
        let sorted = incoming.sorted;
        let count = incoming.count;
        let mut reverse = Cursor::bucket(&reverse_path, incoming)?;
        let mut merged = None;
        let mut page = Vec::new();
        if !sorted {
            let mut input = reverse.take().ok_or_else(invalid)?;
            if count > GROUP {
                let (path, reader) = runs::sort(&reverse_path, input, cancel)?;
                reverse_path = path;
                merged = Some(reader);
            } else {
                input.fill(&mut page, cancel)?;
                page.sort_unstable_by_key(|&(u, v, _)| (u, v));
            }
        }
        let mut entries = page.into_iter();
        let chunk = self.encoder.write_pairs(
            i,
            || match &mut forward {
                Some(f) => f.next(),
                None => Ok(None),
            },
            || match (&mut merged, &mut reverse) {
                (Some(m), _) => m.next(),
                (_, Some(r)) => r.next(),
                _ => Ok(entries.next()),
            },
            policy,
            cancel,
        )?;
        if forward.is_some() {
            drop(forward);
            fs::remove_file(forward_path)?;
        }
        drop(merged);
        drop(reverse);
        if count != 0 {
            fs::remove_file(reverse_path)?;
        }
        self.totals.merge(&chunk)?;
        self.num_chunks_written += 1;
        Ok(())
    }
}

impl ChunkEncoder {
    fn write_pairs(
        &self,
        i: usize,
        forward: impl FnMut() -> Result<Option<Choice>>,
        reverse: impl FnMut() -> Result<Option<Choice>>,
        policy: NeighborPolicy,
        cancel: &CancellationToken,
    ) -> Result<Totals> {
        let start = i.checked_mul(self.chunk_nodes).ok_or_else(invalid)?;
        let rows = self
            .chunk_nodes
            .min(self.total_nodes.checked_sub(start).ok_or_else(invalid)?);
        let mut indptr = Vec::new();
        indptr
            .try_reserve_exact(rows.checked_add(1).ok_or_else(invalid)?)
            .map_err(|_| invalid())?;
        indptr.push(0i64);
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .set_max_row_group_size(GROUP)
            .build();
        let file = ChunkFile::create(&self.adj_dir, i, None)?;
        let mut page = Page {
            encoder: self,
            writer: ArrowWriter::try_new(file, Arc::clone(&self.adj_schema), Some(props))?,
            indices: Vec::new(),
            weights: Vec::new(),
        };
        let mut edges = 0i64;
        let mut previous = None;
        pairing::visit(forward, reverse, policy, cancel, |(u, v, w)| {
            let row = (u as usize).checked_sub(start).ok_or_else(invalid)?;
            if row >= rows
                || v as usize >= self.total_nodes
                || u == v
                || !w.is_finite()
                || previous.is_some_and(|p| p >= (u, v))
            {
                return Err(invalid());
            }
            while indptr.len() <= row {
                indptr.push(edges);
            }
            page.push(v, w)?;
            edges = edges.checked_add(1).ok_or_else(invalid)?;
            previous = Some((u, v));
            Ok(())
        })?;
        cancel.check()?;
        page.flush()?;
        page.writer.close()?;
        indptr.resize(rows + 1, edges);
        let max_degree = indptr.windows(2).map(|p| p[1] - p[0]).max().unwrap_or(0);
        self.write_indptr(i, indptr, None)?;
        let edges = usize::try_from(edges).map_err(|_| invalid())?;
        Ok(Totals {
            edges,
            loops: 0,
            largest_tile_edges: edges,
            max_degree: u32::try_from(max_degree).map_err(|_| invalid())?,
        })
    }
}
