use super::{Quota, Shape, Source, Vocabulary};
use crate::{
    BipartiteFeatureSet, EntityTileShard, Error, ResourceBudget, Result,
    artifact::{check_entry, scan_cache},
    storage::{load_tile_arrow_ipc_mmap, save_tile_arrow_ipc},
};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DiskFeatureMeta {
    num_nodes: usize,
    num_entities: usize,
    tile_nodes: usize,
    num_tiles: usize,
    idf_weights: Vec<f32>,
    nnz: usize,
    names_bytes: usize,
    symbols_bytes: usize,
}

/// Immutable shard directory. Cloning the catalog shares the resident IDF vector.
#[derive(Debug, Clone)]
pub struct DiskFeatureCatalog {
    /// Root cache directory holding `shard_*.{nodes,indices}.arrow` and `node_names.txt`.
    pub cache_dir: PathBuf,
    /// Total number of left-side nodes $N$.
    pub num_nodes: usize,
    /// Total number of unique rarity-ordered features $M$.
    pub num_entities: usize,
    /// Fixed number of nodes per shard (`num_tiles = num_nodes.div_ceil(tile_nodes)`).
    pub tile_nodes: usize,
    /// Total number of on-disk Arrow IPC shards.
    pub num_tiles: usize,
    /// Rarity-ascending per-feature IDF weights (`length == num_entities`).
    pub idf_weights: Arc<Vec<f32>>,
    resident: Arc<crate::Resident>,
    full_bytes: usize,
    nnz: usize,
}

impl DiskFeatureCatalog {
    /// Worker budget owning this catalog's resident IDF weights and streamed operations.
    #[inline]
    pub fn resource_budget(&self) -> &Arc<ResourceBudget> {
        self.resident.budget()
    }

    /// Total non-zero node-feature incidences across all shards.
    #[inline]
    pub fn total_incidences(&self) -> usize {
        self.nnz
    }

    /// Upper bound on the total encoded bytes of shards touched by any one
    /// requested row range in a sequential tiled scan. Includes both IPC files.
    pub fn tile_read_bound(&self, tile_nodes: usize) -> Result<usize> {
        if tile_nodes == 0 || self.tile_nodes == 0 {
            return Err(Error::InvalidArgument(
                "feature tile size must be positive".into(),
            ));
        }
        let mut largest = 0;
        for start in (0..self.num_nodes).step_by(tile_nodes) {
            let end = start.saturating_add(tile_nodes).min(self.num_nodes);
            let mut bytes = 0usize;
            for index in start / self.tile_nodes..=(end - 1) / self.tile_nodes {
                let path = self.shard_path(index)?;
                for suffix in ["nodes.arrow", "indices.arrow"] {
                    let length = path.with_extension(suffix).metadata()?.len();
                    bytes = usize::try_from(length)
                        .ok()
                        .and_then(|size| bytes.checked_add(size))
                        .ok_or_else(|| {
                            Error::InvalidArgument("feature shard size overflow".into())
                        })?;
                }
            }
            largest = largest.max(bytes);
        }
        Ok(largest)
    }

    /// Load a single [`EntityTileShard`] (`0 <= tile_idx < num_tiles`) on demand via OS `mmap`.
    pub fn load_shard(&self, tile_idx: usize) -> Result<EntityTileShard> {
        let shard = load_tile_arrow_ipc_mmap(&self.shard_path(tile_idx)?)?;
        let start = tile_idx * self.tile_nodes;
        if shard.start_node_id as usize != start
            || shard.num_nodes != self.tile_nodes.min(self.num_nodes - start)
            || shard.num_entities != self.num_entities
        {
            return Err(Error::InvalidArgument(
                "feature shard does not match catalog".into(),
            ));
        }
        Ok(shard)
    }

    fn shard_path(&self, index: usize) -> Result<PathBuf> {
        if index >= self.num_tiles {
            return Err(Error::InvalidArgument("feature shard out of bounds".into()));
        }
        Ok(self.cache_dir.join("shards").join(format!("shard_{index}")))
    }

    /// Load an arbitrary contiguous row slice `[start_nodes .. start_nodes + count_nodes)` across disk shards.
    pub fn slice_tile(&self, start_nodes: usize, count_nodes: usize) -> Result<EntityTileShard> {
        if start_nodes >= self.num_nodes || count_nodes == 0 {
            return Ok(EntityTileShard {
                start_node_id: start_nodes.min(self.num_nodes) as u32,
                num_nodes: 0,
                num_entities: self.num_entities,
                indptr: vec![0],
                indices: Vec::new(),
                node_weight_sums: Vec::new(),
                degrees: Vec::new(),
            });
        }
        let end_nodes = start_nodes.saturating_add(count_nodes).min(self.num_nodes);
        // Fast path when aligned to an existing on-disk tile:
        if start_nodes.is_multiple_of(self.tile_nodes) {
            let t_idx = start_nodes / self.tile_nodes;
            if t_idx < self.num_tiles {
                let expected_end = start_nodes
                    .saturating_add(self.tile_nodes)
                    .min(self.num_nodes);
                if end_nodes == expected_end {
                    return self.load_shard(t_idx);
                }
            }
        }

        let first_tile = start_nodes / self.tile_nodes;
        let last_tile = (end_nodes - 1) / self.tile_nodes;
        let out_n = end_nodes - start_nodes;
        let mut indptr = Vec::with_capacity(out_n + 1);
        indptr.push(0_i64);
        let mut indices = Vec::new();
        let mut node_weight_sums = Vec::with_capacity(out_n);
        let mut degrees = Vec::with_capacity(out_n);

        for t_idx in first_tile..=last_tile {
            let shard = self.load_shard(t_idx)?;
            let sh_start = shard.start_node_id as usize;
            let sh_end = sh_start + shard.num_nodes;
            let ov_start = start_nodes.max(sh_start);
            let ov_end = end_nodes.min(sh_end);
            for global_u in ov_start..ov_end {
                let local_u = global_u - sh_start;
                let rs = shard.indptr[local_u] as usize;
                let re = shard.indptr[local_u + 1] as usize;
                indices.extend_from_slice(&shard.indices[rs..re]);
                indptr.push(indices.len() as i64);
                node_weight_sums.push(shard.node_weight_sums[local_u]);
                degrees.push(shard.degrees[local_u]);
            }
        }

        Ok(EntityTileShard {
            start_node_id: start_nodes as u32,
            num_nodes: out_n,
            num_entities: self.num_entities,
            indptr,
            indices,
            node_weight_sums,
            degrees,
        })
    }

    /// Read optional external string vertex names stored on disk (`node_names.txt`).
    pub fn load_node_names(&self) -> Result<Option<Vec<String>>> {
        let names_path = self.cache_dir.join("node_names.txt");
        crate::graphar::read_optional_labels(&names_path, self.num_nodes)
    }

    /// Explicit conversion holds both the resident output and a single decoder window.
    pub fn materialize_in_memory(&self) -> Result<BipartiteFeatureSet> {
        crate::catalog::MaterializationPlan::for_layout(self.full_bytes)?
            .require("cpu", "features")?;
        let mut quota = Quota::new(self.resident.budget(), None)?;
        let window = self.tile_read_bound(self.tile_nodes)?.saturating_mul(2);
        quota.ensure(self.full_bytes.saturating_add(window))?;
        let mut indptr = Vec::with_capacity(self.num_nodes + 1);
        let mut indices = Vec::with_capacity(self.nnz);
        indptr.push(0);
        for i in 0..self.num_tiles {
            let shard = self.load_shard(i)?;
            if shard.indices.len() > self.nnz - indices.len() {
                return Err(Error::InvalidArgument(
                    "feature count exceeds catalog".into(),
                ));
            }
            let base = indices.len() as i64;
            indptr.extend(shard.indptr.iter().skip(1).map(|n| base + n));
            indices.extend_from_slice(&shard.indices);
        }
        if indices.len() != self.nnz {
            return Err(Error::InvalidArgument(
                "feature count differs from catalog".into(),
            ));
        }
        let file = File::open(self.cache_dir.join("entities.jsonl"))?;
        let entities: Vec<_> = serde_json::Deserializer::from_reader(BufReader::new(file))
            .into_iter::<String>()
            .collect::<std::result::Result<_, _>>()?;
        if entities.len() != self.num_entities {
            return Err(Error::InvalidArgument(
                "feature dictionary differs from catalog".into(),
            ));
        }
        let mut result = BipartiteFeatureSet::new(
            self.num_nodes,
            self.num_entities,
            indptr,
            indices,
            self.idf_weights.to_vec(),
            self.load_node_names()?,
            Some(entities),
        )?;
        result.resident = Some(quota.grant.retain_decoded(result.estimated_heap_bytes())?);
        Ok(result)
    }
}

fn identity(source: &Source<'_>) -> Result<String> {
    let opts = source.opts;
    let mut hash = crate::artifact::Fingerprint::new(match source.format {
        super::FeatureFormat::Csv => "tg/csv-features/v6",
        super::FeatureFormat::Parquet => "tg/parquet-features/v2",
    });
    if source.format == super::FeatureFormat::Csv {
        hash.bytes(&serde_json::to_vec(&(
            opts.has_header,
            opts.delimiter,
            opts.item_sep,
        ))?);
    }
    hash.bytes(&serde_json::to_vec(&(
        &opts.node_col,
        &opts.features_col,
        opts.weighted_idf,
        opts.tile_nodes,
    ))?);
    hash.file_checked(source.path, Some(&opts.cancellation))?;
    Ok(hash.finish())
}

pub(super) fn load(
    source: &Source<'_>,
    budget: &Arc<ResourceBudget>,
    vocab: Option<Vocabulary>,
) -> Result<DiskFeatureCatalog> {
    let opts = source.opts;
    let root = opts
        .cache_dir
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join("tg-scans"));
    let key = identity(source)?;
    scan_cache(
        &root,
        &key,
        &opts.cancellation,
        |dir| {
            let vocab = match vocab {
                Some(v) => v,
                None => source.count(budget)?,
            };
            write(source, dir, vocab)?;
            if identity(source)? != key {
                return Err(super::changed());
            }
            Ok(())
        },
        |dir| open(dir, budget, opts.host_limit_bytes),
    )
}

fn open(
    dir: &Path,
    budget: &Arc<ResourceBudget>,
    limit: Option<usize>,
) -> Result<DiskFeatureCatalog> {
    let file = File::open(dir.join("catalog_meta.json"))?;
    let mut quota = Quota::new(budget, limit)?;
    let bytes = usize::try_from(file.metadata()?.len()).unwrap_or(usize::MAX);
    quota.ensure(bytes.saturating_mul(8).saturating_add(8192))?;
    let meta: DiskFeatureMeta = serde_json::from_reader(BufReader::new(file))?;
    if meta.tile_nodes == 0
        || meta.num_tiles != meta.num_nodes.div_ceil(meta.tile_nodes)
        || meta.idf_weights.len() != meta.num_entities
        || meta.num_nodes > u32::MAX as usize
        || meta.num_entities > u32::MAX as usize
        || meta.nnz > meta.num_nodes.saturating_mul(meta.num_entities)
        || meta.idf_weights.iter().any(|w| !w.is_finite() || *w <= 0.0)
    {
        return Err(Error::InvalidArgument(
            "invalid feature catalog shape".into(),
        ));
    }
    for name in ["node_names.txt", "entities.jsonl"] {
        check_entry(&dir.join(name), false)?;
    }
    let full_bytes = Shape {
        nodes: meta.num_nodes,
        nnz: meta.nnz,
        names_bytes: meta.names_bytes,
        symbols_bytes: meta.symbols_bytes,
        ..Default::default()
    }
    .full_bytes(meta.num_entities);
    let resident = Arc::new(
        quota
            .grant
            .retain_decoded(meta.idf_weights.capacity() * 4)?,
    );
    let catalog = DiskFeatureCatalog {
        cache_dir: dir.to_path_buf(),
        num_nodes: meta.num_nodes,
        num_entities: meta.num_entities,
        tile_nodes: meta.tile_nodes,
        num_tiles: meta.num_tiles,
        idf_weights: Arc::new(meta.idf_weights),
        resident,
        full_bytes,
        nnz: meta.nnz,
    };
    for i in 0..catalog.num_tiles {
        let path = catalog.shard_path(i)?;
        for ext in ["nodes.arrow", "indices.arrow"] {
            check_entry(&path.with_extension(ext), false)?;
        }
    }
    Ok(catalog)
}

fn write(source: &Source<'_>, dir: &Path, mut vocab: Vocabulary) -> Result<()> {
    let shape = &vocab.shape;
    let nodes = shape.nodes;
    let entities = vocab.terms.len();
    // A row count is a maximum. A smaller window may still fit when the
    // default (250k rows) would turn a spill into another whole-table load.
    let mut tile_nodes = source.opts.tile_nodes.min(nodes.max(1));
    let mut max_nnz = shape.max_tile_nnz;
    loop {
        source.opts.cancellation.check()?;
        let tile_bytes = tile_nodes
            .saturating_mul(16)
            .saturating_add(max_nnz.saturating_mul(4));
        // The IPC writer can stage a second body. Also allow the metadata and label streams.
        match vocab
            .quota
            .extend(tile_bytes.saturating_mul(2).saturating_add(128 << 10))
        {
            Ok(()) => break,
            Err(Error::BudgetExceeded {
                resource: crate::Resource::Host,
                ..
            }) if tile_nodes > 1 => {
                tile_nodes = tile_nodes.div_ceil(2);
                // Smaller ranges may straddle two of the original tiles.
                max_nnz = shape
                    .nnz
                    .min(shape.max_tile_nnz.saturating_mul(2))
                    .min(tile_nodes.saturating_mul(shape.max_row_nnz));
            }
            Err(error) => return Err(error),
        }
    }
    let num_tiles = nodes.div_ceil(tile_nodes);
    let disk_bytes = shape
        .full_bytes(entities)
        .saturating_add(num_tiles.saturating_mul(8192))
        .saturating_add(shape.symbols_bytes.saturating_mul(5))
        .saturating_add(8192);
    vocab.quota.scratch(dir, disk_bytes)?;
    let shards = dir.join("shards");
    fs::create_dir(&shards)?;
    let mut names = BufWriter::new(File::create(dir.join("node_names.txt"))?);
    let mut pending = None;
    vocab.encode(source, |i, name, ids, weights| {
        crate::graphar::write_label(&mut names, name)?;
        let tile = pending.get_or_insert_with(|| {
            let count = tile_nodes.min(nodes - i);
            let mut indptr = Vec::with_capacity(count + 1);
            indptr.push(0);
            EntityTileShard {
                start_node_id: i as u32,
                num_nodes: count,
                num_entities: entities,
                indptr,
                indices: Vec::with_capacity(max_nnz),
                node_weight_sums: Vec::with_capacity(count + 1),
                degrees: Vec::with_capacity(count + 1),
            }
        });
        if ids.len() > max_nnz - tile.indices.len() {
            return Err(super::changed());
        }
        tile.indices.extend_from_slice(ids);
        tile.indptr.push(tile.indices.len() as i64);
        tile.degrees.push(ids.len() as u32);
        // Flight compares sums bitwise. An empty row must start at positive
        // zero, just like BipartiteFeatureSet::new and the receiving worker.
        tile.node_weight_sums.push(
            ids.iter()
                .fold(0.0_f32, |sum, &id| sum + weights[id as usize]),
        );
        if tile.degrees.len() == tile.num_nodes {
            let shard = pending.take().ok_or_else(super::changed)?;
            save_tile_arrow_ipc(shard, &shards.join(format!("shard_{}", i / tile_nodes)))?;
        }
        Ok(())
    })?;
    names.flush()?;
    let mut symbols = vec![String::new(); entities];
    for (name, term) in vocab.terms {
        symbols[term.id as usize] = name;
    }
    let mut dictionary = BufWriter::new(File::create(dir.join("entities.jsonl"))?);
    for name in symbols {
        source.opts.cancellation.check()?;
        serde_json::to_writer(&mut dictionary, &name)?;
        dictionary.write_all(b"\n")?;
    }
    dictionary.flush()?;
    let meta = DiskFeatureMeta {
        num_nodes: nodes,
        num_entities: entities,
        tile_nodes,
        num_tiles,
        idf_weights: vocab.weights,
        nnz: vocab.shape.nnz,
        names_bytes: vocab.shape.names_bytes,
        symbols_bytes: vocab.shape.symbols_bytes,
    };
    let mut out = BufWriter::new(File::create(dir.join("catalog_meta.json"))?);
    serde_json::to_writer(&mut out, &meta)?;
    out.flush()?;
    Ok(())
}
