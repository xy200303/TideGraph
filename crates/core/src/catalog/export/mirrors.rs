//! Check the multiset of mirrors including parallel arcs and exact f32 bits.
//! Non-loops are routed to the destination chunk. Only a chunk and its
//! reversed records are sorted at a time. No vertex-sized directory.
use super::{CsrChunk, DiskGraphCatalog, Result, Workspace, bytes, invalid};
use crate::csv_stream::{BoundedBucketWriter, bucket_path};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

const BUFFER: usize = 256 << 10;
type Record = [u8; 30];

fn record(block: &CsrChunk, u: u32, v: u32, i: usize) -> Record {
    let mut r = [0; 30];
    r[..4].copy_from_slice(&u.to_le_bytes());
    r[4..8].copy_from_slice(&v.to_le_bytes());
    r[8..12].copy_from_slice(&block.weights[i].to_le_bytes());
    if let Some(ts) = &block.timestamps_ms {
        r[12..20].copy_from_slice(&ts[i].to_le_bytes());
    }
    r[20..22].copy_from_slice(&block.edge_type_at(i).to_le_bytes());
    r[22..].copy_from_slice(&block.edge_seq_id_at(i).to_le_bytes());
    r
}

pub(super) fn storage(c: &DiskGraphCatalog) -> Result<(u128, u128)> {
    if c.directed || c.num_edges == c.edge_counts().self_loops {
        return Ok((0, 0));
    }
    let chunks = c.num_chunks as u128;
    let nonloops = c
        .num_edges
        .checked_sub(c.edge_counts().self_loops)
        .ok_or_else(invalid)?;
    Ok((
        2 * BUFFER as u128 + chunks * 96,
        (nonloops as u128) * 30 + chunks * 4096,
    ))
}

pub(super) struct Check {
    dir: PathBuf,
    width: usize,
    writer: BoundedBucketWriter,
}
impl Check {
    pub(super) fn new(c: &DiskGraphCatalog, stage: &Path) -> Result<Option<Self>> {
        if storage(c)?.0 == 0 {
            return Ok(None);
        }
        let dir = stage.join("mirrors");
        let writer = BoundedBucketWriter::new(dir.clone())?.with_staging_limit(BUFFER);
        Ok(Some(Self {
            dir,
            width: c.chunk_nodes,
            writer,
        }))
    }

    pub(super) fn push(&mut self, block: &CsrChunk, u: u32, i: usize) -> Result<()> {
        let v = block.indices[i];
        self.writer.append(v as usize / self.width, |buf| {
            buf.extend_from_slice(&record(block, v, u, i))
        })
    }

    pub(super) fn verify(
        mut self,
        c: &DiskGraphCatalog,
        work: &mut Workspace,
        cancel: &crate::CancellationToken,
    ) -> Result<()> {
        self.writer.flush_all()?;
        drop(self.writer);
        for i in 0..c.num_chunks {
            cancel.check()?;
            let block = c.read_chunk(i)?;
            let limit = block.indices.len();
            work.allow(bytes(60 * limit as u128)?)?;
            let mut actual = super::super::materialize::reserved(limit)?;
            for (row, span) in block.indptr.windows(2).enumerate() {
                let u = (block.start_node + row) as u32;
                for pos in span[0] as usize..span[1] as usize {
                    let v = block.indices[pos];
                    if u != v {
                        actual.push(record(&block, u, v, pos));
                    }
                }
            }
            let path = bucket_path(&self.dir, i);
            if !path.try_exists()? && actual.is_empty() {
                continue;
            }
            crate::artifact::check_entry(&path, false)?;
            let size = bytes(30 * actual.len() as u128)?;
            let mut file = fs::File::open(&path)?;
            if file.metadata()?.len() != size as u64 {
                return Err(invalid());
            }
            let mut raw = super::super::materialize::reserved(size)?;
            raw.resize(size, 0u8);
            file.read_exact(&mut raw)?;
            drop(file);
            let (expected, _) = raw.as_chunks_mut::<30>();
            actual.sort_unstable();
            expected.sort_unstable();
            if expected != actual.as_slice() {
                return Err(crate::Error::InvalidArgument(
                    "unequal mirrored edge payloads".into(),
                ));
            }
            fs::remove_file(path)?;
        }
        fs::remove_dir(self.dir)?;
        Ok(())
    }
}
