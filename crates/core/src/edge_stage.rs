//! A private GraphAr generation shared by Arrow and PostgreSQL input.
//! The caller admits scratch and host buffers before opening the stage.
mod collect;
mod demand;
pub(crate) use collect::Collector;
pub use demand::EdgeDemand;

use crate::{
    CancellationToken, CsrGraph, DiskGraphCatalog, Result,
    artifact::PendingScan,
    csv_stream::{BoundedBucketWriter, finalize_buckets_to_graphar_catalog},
};
use std::{
    fs::{self, File},
    io::{BufWriter, Write},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeLayout {
    Resident,
    Buckets,
}

pub enum StagedGraph {
    Resident(Box<CsrGraph>),
    Catalog(Box<DiskGraphCatalog>),
}

/// The planner owns admission. The input adapter owns the next decoded batch.
pub trait EdgeAdmission {
    fn admit(&mut self, demand: EdgeDemand) -> Result<EdgeLayout>;
}

impl<F: FnMut(EdgeDemand) -> Result<EdgeLayout>> EdgeAdmission for F {
    fn admit(&mut self, demand: EdgeDemand) -> Result<EdgeLayout> {
        self(demand)
    }
}

pub(crate) struct EdgeConfig {
    pub directed: bool,
    pub chunk_nodes: usize,
    pub num_nodes_hint: Option<usize>,
    pub direct_node_ids: bool,
    pub cache_dir: Option<std::path::PathBuf>,
    pub cancellation: CancellationToken,
}

impl EdgeConfig {
    #[cfg(feature = "postgres")]
    pub(crate) fn minimum(&self) -> Result<EdgeDemand> {
        demand::Limits::initial(self).demand(self, false, 0, false)
    }
}

pub(crate) struct DiskRows {
    writer: BoundedBucketWriter,
    stage: PendingScan,
    chunk_nodes: usize,
    directed: bool,
}
impl DiskRows {
    pub(crate) fn new(
        root: Option<&std::path::Path>,
        chunk_nodes: usize,
        directed: bool,
        staging_bytes: usize,
    ) -> Result<Self> {
        if chunk_nodes == 0 {
            return Err(crate::Error::InvalidArgument(
                "chunk_nodes must be positive".into(),
            ));
        }
        let root = root
            .map(std::path::Path::to_path_buf)
            .unwrap_or_else(|| std::env::temp_dir().join("tg-scans"));
        let stage = PendingScan::transient(&root)?;
        let writer = BoundedBucketWriter::new(stage.dir().join("_tmp_buckets"))?
            .with_staging_limit(staging_bytes);
        Ok(Self {
            writer,
            stage,
            chunk_nodes,
            directed,
        })
    }
    pub(crate) fn push(&mut self, u: u32, v: u32, w: f32, t: Option<i64>) -> Result<()> {
        self.writer
            .push(u as usize / self.chunk_nodes, u, v, w, t)?;
        if !self.directed && u != v {
            self.writer
                .push(v as usize / self.chunk_nodes, v, u, w, t)?;
        }
        Ok(())
    }
    pub(crate) fn finish(
        mut self,
        nodes: usize,
        names: Option<Vec<String>>,
        temporal: bool,
        cancel: &crate::CancellationToken,
    ) -> Result<DiskGraphCatalog> {
        cancel.check()?;
        self.writer.flush_all()?;
        drop(self.writer);
        let dir = self.stage.dir();
        let vertex = dir.join("vertex/node");
        fs::create_dir_all(&vertex)?;
        if let Some(names) = names {
            let mut out = BufWriter::new(File::create(vertex.join("names.txt"))?);
            for name in names {
                cancel.check()?;
                crate::graphar::write_label(&mut out, &name)?;
            }
            out.flush()?;
        }
        finalize_buckets_to_graphar_catalog(
            dir,
            &dir.join("_tmp_buckets"),
            nodes,
            self.chunk_nodes,
            self.directed,
            temporal,
            cancel,
        )?;
        self.stage.publish(DiskGraphCatalog::scan_graphar, cancel)
    }
}
