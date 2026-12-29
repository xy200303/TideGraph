//! A local builder hashes the actual encoded inputs only when resume is enabled.
//! Keep one digest per disk shard so a changed file cannot poison a completed job.

mod rule;

use super::{Checkpoints, Error, Fingerprint, Result};
use crate::graph_handle::{BuildOpts, FeatureSet};
use tg_backend::{KernelOp, VectorPrecision};
use tg_core::{DenseVectorSet, EntityTileShard};
use tg_model::FeatureView;

#[derive(Clone, Copy)]
pub(crate) enum BuildInput<'a> {
    Features(&'a FeatureSet),
    Vectors(&'a DenseVectorSet),
}

pub(crate) struct Inputs {
    pub checkpoints: Option<Checkpoints>,
    disk_tiles: Vec<String>,
}

fn names(h: &mut Fingerprint, values: Option<&[String]>) {
    h.number(u64::from(values.is_some()));
    if let Some(values) = values {
        h.number(values.len() as u64);
        for name in values {
            h.bytes(name.as_bytes());
        }
    }
}

fn floats(h: &mut Fingerprint, values: &[f32]) {
    h.number(values.len() as u64);
    for &value in values {
        h.number(u64::from(value.to_bits()));
    }
}

fn shard_digest(tile: &EntityTileShard) -> String {
    let mut h = Fingerprint::new("tg/features/v1");
    h.number(tile.start_node_id.into());
    h.number(tile.num_nodes as u64);
    h.number(tile.num_entities as u64);
    h.number(tile.indptr.len() as u64);
    for &value in &tile.indptr {
        h.number(value as u64);
    }
    h.number(tile.indices.len() as u64);
    for &value in &tile.indices {
        h.number(value.into());
    }
    floats(&mut h, &tile.node_weight_sums);
    h.number(tile.degrees.len() as u64);
    for &degree in &tile.degrees {
        h.number(degree.into());
    }
    h.finish()
}

impl Inputs {
    pub(crate) fn open(
        input: BuildInput<'_>,
        opts: &BuildOpts,
        op: KernelOp,
        backend: &str,
    ) -> Result<Self> {
        let mut inputs = Self {
            checkpoints: None,
            disk_tiles: Vec::new(),
        };
        if opts.work_dir.is_none() {
            return Ok(inputs);
        };
        let tile_nodes = opts.tile_nodes.max(1);
        let mut h = Fingerprint::new("tg/top-k/directed/row-ipc/v1");
        h.bytes(backend.as_bytes());
        match op {
            KernelOp::Jaccard => h.bytes(b"weighted-jaccard/v1"),
            KernelOp::MinHash => {
                h.bytes(b"doph-128x4/v1");
                h.number(opts.minhash_seed);
            }
            KernelOp::CosineKnn => h.bytes(b"cosine-knn/v1"),
            _ => {
                return Err(Error::InvalidArgument(
                    "unsupported checkpoint algorithm".into(),
                ));
            }
        }
        h.number(tile_nodes as u64);
        h.number(opts.top_k as u64);
        h.number(if opts.threshold_tau == 0.0 {
            0
        } else {
            u64::from(opts.threshold_tau.to_bits())
        });
        h.number(match opts.precision {
            VectorPrecision::F16 => 16,
            VectorPrecision::F32 => 32,
        });
        h.number(u64::from(opts.return_disk_scanned));
        let total_nodes = match input {
            BuildInput::Features(features) => {
                h.number(features.num_nodes() as u64);
                h.number(features.num_features() as u64);
                floats(&mut h, features.idf_weights());
                match features.view() {
                    FeatureView::InMemory(data) => {
                        h.bytes(b"memory");
                        names(&mut h, data.node_names.as_deref());
                        names(&mut h, data.entity_names.as_deref());
                    }
                    FeatureView::DiskSharded(catalog) => {
                        h.bytes(b"disk");
                        let path = catalog.cache_dir.join("node_names.txt");
                        h.number(u64::from(path.try_exists()?));
                        if path.try_exists()? {
                            h.file(&path)?;
                        }
                    }
                }
                for start in (0..features.num_nodes()).step_by(tile_nodes) {
                    let tile =
                        features.slice_tile(start, tile_nodes.min(features.num_nodes() - start))?;
                    let digest = shard_digest(&tile);
                    h.bytes(digest.as_bytes());
                    if features.is_disk_scanned() {
                        inputs.disk_tiles.push(digest);
                    }
                }
                features.num_nodes()
            }
            BuildInput::Vectors(vectors) => {
                h.number(vectors.num_nodes as u64);
                h.number(vectors.dim as u64);
                names(&mut h, vectors.node_names.as_deref());
                floats(&mut h, &vectors.normalized_data);
                for &empty in &vectors.is_zero_vec {
                    h.number(empty.into());
                }
                vectors.num_nodes
            }
        };
        inputs.attach(h, opts, total_nodes)?;
        Ok(inputs)
    }

    pub(crate) fn replay(
        opts: &BuildOpts,
        nodes: usize,
        dim: usize,
        kernel: &str,
        check_reads: bool,
        mut hash_block: impl FnMut(usize) -> Result<String>,
    ) -> Result<Self> {
        let mut inputs = Self {
            checkpoints: None,
            disk_tiles: Vec::new(),
        };
        if !check_reads && opts.work_dir.is_none() {
            return Ok(inputs);
        }
        let mut h = Fingerprint::new("tg/replay-directed-topk/v1");
        h.bytes(kernel.as_bytes());
        for v in [nodes, dim, opts.top_k, opts.tile_nodes] {
            h.number(v as u64);
        }
        h.number(u64::from(opts.threshold_tau.to_bits()));
        h.number(match opts.precision {
            VectorPrecision::F16 => 16,
            VectorPrecision::F32 => 32,
        });
        let count = nodes.div_ceil(opts.tile_nodes);
        inputs
            .disk_tiles
            .try_reserve_exact(count)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        for i in 0..count {
            let digest = hash_block(i)?;
            h.bytes(digest.as_bytes());
            inputs.disk_tiles.push(digest);
        }
        inputs.attach(h, opts, nodes)?;
        Ok(inputs)
    }

    pub(crate) fn verify_digest(&self, index: usize, digest: &str) -> Result<()> {
        if self.disk_tiles.get(index).map(String::as_str) != Some(digest) {
            return Err(Error::InvalidArgument(
                "replayed Top-K source changed during construction".into(),
            ));
        }
        Ok(())
    }

    fn attach(&mut self, h: Fingerprint, opts: &BuildOpts, total_nodes: usize) -> Result<()> {
        let Some(root) = &opts.work_dir else {
            return Ok(());
        };
        let tile_nodes = opts.tile_nodes.max(1);
        self.checkpoints = Some(Checkpoints::open(
            root,
            h,
            total_nodes,
            tile_nodes,
            opts.top_k,
        )?);
        Ok(())
    }

    pub(crate) fn verify(&self, index: usize, tile: &EntityTileShard) -> Result<()> {
        if !self.disk_tiles.is_empty() && self.disk_tiles.get(index) != Some(&shard_digest(tile)) {
            return Err(Error::InvalidArgument(
                "feature shard changed during graph construction".into(),
            ));
        }
        Ok(())
    }
}
