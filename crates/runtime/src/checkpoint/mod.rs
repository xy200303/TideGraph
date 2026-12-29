//! Tile commits for local and partitioned Top-K builders. The root can contain unrelated jobs.
//! Each tile has one atomic commit record pointing at an immutable generation.

use std::fs::{self, OpenOptions};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tg_core::artifact::{
    Fingerprint, WorkDir, check_entry, staging_dir, sync_directory, write_new,
};
use tg_core::{CsrGraph, Error, Result, read_csr_tile_ipc};

mod identity;
mod staging;
#[cfg(test)]
mod tests;
pub(crate) use identity::{BuildInput, Inputs};

const FORMAT: u32 = 1;
const FILES: [&str; 2] = ["tile.indptr.arrow", "tile.edges.arrow"];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Commit {
    format: u32,
    job: String,
    index: usize,
    generation: u64,
    start_node: usize,
    rows: usize,
    edges: usize,
    lengths_bytes: [u64; 2],
    digest: String,
}

impl Commit {
    fn checksum(&self, dir: &Path) -> Result<String> {
        let mut h = Fingerprint::new("tg/row-tile/v1");
        h.bytes(self.job.as_bytes());
        h.number(self.generation);
        for value in [self.index, self.start_node, self.rows, self.edges] {
            h.number(value as u64);
        }
        for file in FILES {
            h.file(&dir.join(file))?;
        }
        Ok(h.finish())
    }
}

/// One exclusively locked set of committed row tiles.
pub struct Checkpoints {
    work: WorkDir,
    job: String,
    total_nodes: usize,
    tile_nodes: usize,
    top_k: usize,
}

fn present(path: &Path, dir: bool) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err.into()),
        Ok(_) => check_entry(path, dir).map(|()| true),
    }
}

impl Checkpoints {
    /// Lock the workspace addressed by the caller's full semantic fingerprint.
    pub fn open(
        root: &Path,
        identity: Fingerprint,
        total_nodes: usize,
        tile_nodes: usize,
        top_k: usize,
    ) -> Result<Self> {
        if tile_nodes == 0 || top_k == 0 {
            return Err(Error::InvalidArgument("invalid checkpoint shape".into()));
        }
        let job = identity.finish();
        let work = staging::acquire(root, &job)?;
        Ok(Self {
            work,
            job,
            total_nodes,
            tile_nodes,
            top_k,
        })
    }

    fn marker(&self, index: usize) -> PathBuf {
        self.work.path().join(format!("tile-{index}.json"))
    }

    fn generation(&self, index: usize, generation: u64) -> PathBuf {
        self.work.path().join(format!("tile-{index}-{generation}"))
    }

    fn shape(&self, index: usize) -> Result<(usize, usize)> {
        let start = index
            .checked_mul(self.tile_nodes)
            .filter(|&s| s < self.total_nodes)
            .ok_or_else(|| Error::Internal("checkpoint outside graph".into()))?;
        Ok((start, self.tile_nodes.min(self.total_nodes - start)))
    }

    /// Missing, stale or torn records are cache misses. Permission and ownership errors propagate.
    pub fn load(&self, index: usize) -> Result<Option<CsrGraph>> {
        let marker = self.marker(index);
        if !present(&marker, false)? || fs::metadata(&marker)?.len() > 4096 {
            return Ok(None);
        }
        let Ok(record) = serde_json::from_slice::<Commit>(&fs::read(&marker)?) else {
            return Ok(None);
        };
        let (start, rows) = self.shape(index)?;
        if record.format != FORMAT
            || record.job != self.job
            || record.index != index
            || record.start_node != start
            || record.rows != rows
            || record.edges > rows.saturating_mul(self.top_k)
        {
            return Ok(None);
        }
        let dir = self.generation(index, record.generation);
        if !present(&dir, true)? {
            return Ok(None);
        }
        for (file, len) in FILES.into_iter().zip(record.lengths_bytes) {
            let path = dir.join(file);
            if !present(&path, false)? || fs::metadata(&path)?.len() != len {
                return Ok(None);
            }
        }
        if record.checksum(&dir)? != record.digest {
            return Ok(None);
        }
        match read_csr_tile_ipc(&dir.join("tile"), rows, record.edges, self.total_nodes) {
            Ok(tile) => Ok(Some(tile)),
            Err(Error::InvalidArgument(_) | Error::Arrow(_)) => Ok(None),
            Err(err) => Err(err),
        }
    }

    pub fn publish(&self, index: usize, tile: &CsrGraph) -> Result<()> {
        let (start_node, rows) = self.shape(index)?;
        if rows != tile.num_nodes || tile.num_edges() > rows.saturating_mul(self.top_k) {
            return Err(Error::Internal("invalid Top-K result shape".into()));
        }
        if tile.node_names.is_some()
            || tile.node_types.is_some()
            || tile.edge_types.is_some()
            || tile.edge_seq_ids.is_some()
            || tile.timestamps_ms.is_some()
            || tile.node_properties.is_some()
            || tile.edge_properties.is_some()
        {
            return Err(Error::InvalidArgument(
                "Top-K checkpoint requires topology-only output".into(),
            ));
        }
        let root = self.work.path();
        let marker = self.marker(index);
        present(&marker, false)?;
        let mut generation = 0_u64;
        while present(&self.generation(index, generation), true)? {
            generation = generation
                .checked_add(1)
                .ok_or_else(|| Error::Internal("tile generation overflow".into()))?;
        }
        let stage = staging::create(&self.work, &self.job)?;
        let prefix = stage.join("tile");
        tg_core::storage::write_topology_ipc(tile, |suffix| {
            let file = fs::File::create_new(prefix.with_extension(suffix))?;
            #[cfg(test)]
            let file = tests::interruptible(file, suffix);
            Ok(file)
        })?;
        let mut lengths_bytes = [0; 2];
        for (length, file) in lengths_bytes.iter_mut().zip(FILES) {
            let f = OpenOptions::new().write(true).open(stage.join(file))?;
            f.sync_all()?;
            *length = f.metadata()?.len();
        }
        let edges = tile.num_edges();
        let restored = read_csr_tile_ipc(&prefix, rows, edges, self.total_nodes)?;
        if restored.indptr != tile.indptr
            || restored.indices != tile.indices
            || restored.weights != tile.weights
        {
            return Err(Error::Internal("checkpoint did not round-trip".into()));
        }
        drop(restored);
        let mut record = Commit {
            format: FORMAT,
            job: self.job.clone(),
            index,
            generation,
            start_node,
            rows,
            edges,
            lengths_bytes,
            digest: String::new(),
        };
        record.digest = record.checksum(&stage)?;
        write_new(&stage.join("commit.tmp"), &serde_json::to_vec(&record)?)?;
        sync_directory(&stage)?;
        #[cfg(test)]
        tests::exit_at("staged");
        let dir = self.generation(index, generation);
        fs::rename(stage, &dir)?;
        sync_directory(root)?;
        #[cfg(test)]
        tests::exit_at("installed");
        // Readers ignore interrupted generations until the final rename.
        fs::rename(dir.join("commit.tmp"), marker)?;
        #[cfg(test)]
        tests::exit_at("committed");
        sync_directory(root)
    }
}
