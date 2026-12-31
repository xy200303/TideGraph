//! Sparse feature tables. Both physical layouts consume the same encoded rows.
mod catalog;
mod input;
mod quota;
#[cfg(test)]
mod tests;
use crate::artifact::Fingerprint;
use crate::{BipartiteFeatureSet, Error, Resource, ResourceBudget, Result};
use ahash::AHashMap;
pub use catalog::DiskFeatureCatalog;
use input::Source;
use quota::Quota;
use serde::Serialize;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadMode {
    #[default]
    Auto,
    Full,
    Lazy,
}

impl std::str::FromStr for LoadMode {
    type Err = Error;
    fn from_str(raw: &str) -> Result<Self> {
        match raw {
            "auto" => Ok(Self::Auto),
            "full" => Ok(Self::Full),
            "lazy" => Ok(Self::Lazy),
            _ => Err(Error::InvalidArgument(
                "mode must be auto, full or lazy".into(),
            )),
        }
    }
}

/// Configuration for sparse features. Parquet uses named `Utf8` and `List<Utf8>` columns.
#[derive(Debug, Clone)]
pub struct FeatureLoadOpts {
    /// Whether the CSV starts with a header row (`default = true`).
    pub has_header: bool,
    pub mode: LoadMode,
    /// Raw per-load ceiling before applying the worker watermark.
    pub host_limit_bytes: Option<usize>,
    /// Column delimiter byte (`default = b','`).
    pub delimiter: u8,
    /// Intra-cell multi-feature separator character (`default = '|'`).
    pub item_sep: char,
    /// Enable smoothed IDF weighting (`default = true`).
    pub weighted_idf: bool,
    /// Explicit node ID column name (`None` uses column `0`).
    pub node_col: Option<String>,
    /// Explicit delimited features column name (`None` uses column `1`).
    pub features_col: Option<String>,
    /// Maximum nodes per disk shard for lazy loading (`default = 250_000`).
    pub tile_nodes: usize,
    /// Optional persistent cache directory for feature Arrow IPC shards.
    pub cache_dir: Option<PathBuf>,
    /// Job-local signal. Does not affect the identity of reusable input data.
    pub cancellation: crate::CancellationToken,
}

impl Default for FeatureLoadOpts {
    fn default() -> Self {
        Self {
            has_header: true,
            mode: LoadMode::Auto,
            host_limit_bytes: None,
            delimiter: b',',
            item_sep: '|',
            weighted_idf: true,
            node_col: None,
            features_col: None,
            tile_nodes: 250_000,
            cache_dir: None,
            cancellation: Default::default(),
        }
    }
}

impl FeatureLoadOpts {
    /// Create default feature ingestion options.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_mode(mut self, mode: LoadMode) -> Self {
        self.mode = mode;
        self
    }

    /// Interrupt reads and stop publication before the atomic rename.
    pub fn with_cancellation(mut self, cancellation: crate::CancellationToken) -> Self {
        self.cancellation = cancellation;
        self
    }

    /// Set whether the CSV starts with a header row.
    pub fn with_header(mut self, has_header: bool) -> Self {
        self.has_header = has_header;
        self
    }

    /// Set field delimiter byte (e.g. `b','` or `b'\t'`).
    pub fn with_delimiter(mut self, delimiter: u8) -> Self {
        self.delimiter = if delimiter == 0 { b',' } else { delimiter };
        self
    }

    /// Set intra-cell feature separator character (e.g. `'|'` or `';'`).
    pub fn with_item_sep(mut self, sep: char) -> Self {
        self.item_sep = sep;
        self
    }

    /// Toggle smoothed IDF feature weighting.
    pub fn with_weighted_idf(mut self, weighted_idf: bool) -> Self {
        self.weighted_idf = weighted_idf;
        self
    }

    /// Explicitly select node ID and delimited feature columns by header name.
    pub fn with_columns(
        mut self,
        node_col: impl Into<String>,
        features_col: impl Into<String>,
    ) -> Self {
        self.node_col = Some(node_col.into());
        self.features_col = Some(features_col.into());
        self
    }

    /// Set nodes per disk tile shard for lazy loading.
    pub fn with_tile_nodes(mut self, tile_nodes: usize) -> Self {
        self.tile_nodes = tile_nodes.max(1);
        self
    }

    /// Set explicit cache directory for feature disk shards.
    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureFormat {
    Csv,
    Parquet,
}

pub enum LoadedFeatures {
    Full(BipartiteFeatureSet),
    Lazy(DiskFeatureCatalog),
}

#[derive(Default)]
struct Shape {
    nodes: usize,
    nnz: usize,
    names_bytes: usize,
    symbols_bytes: usize,
    max_tile_nnz: usize,
    max_row_nnz: usize,
}

impl Shape {
    fn full_bytes(&self, entities: usize) -> usize {
        // indptr, weight sums, degrees, indices, IDF and the two UTF-8 dictionaries.
        8usize
            .saturating_add(self.nodes.saturating_mul(16))
            .saturating_add(self.nnz.saturating_mul(4))
            .saturating_add(entities.saturating_mul(4))
            .saturating_add(
                self.nodes
                    .saturating_add(entities)
                    .saturating_mul(size_of::<String>()),
            )
            .saturating_add(self.names_bytes)
            .saturating_add(self.symbols_bytes)
    }
}

struct Term {
    df: u32,
    last_node: u32,
    id: u32,
}

struct Vocabulary {
    terms: AHashMap<String, Term>,
    weights: Vec<f32>,
    shape: Shape,
    digest: [u8; 32],
    quota: Quota,
}

fn changed() -> Error {
    Error::InvalidArgument("feature source changed between passes".into())
}

impl Source<'_> {
    fn count(&self, budget: &Arc<ResourceBudget>) -> Result<Vocabulary> {
        let mut quota = Quota::new(budget, self.opts.host_limit_bytes)?;
        // Raw decoder workspace is an estimate. Very wide lists and compressed
        // pages can exceed it even if the number of decoded rows is bounded.
        let reader_bytes = match self.format {
            FeatureFormat::Csv => 64 << 10,
            FeatureFormat::Parquet => 1 << 20,
        };
        quota.ensure(reader_bytes)?;
        let mut terms = AHashMap::<String, Term>::new();
        let mut shape = Shape::default();
        let mut tile_nnz = 0usize;
        let mut hash = Fingerprint::new("tg/feature-rows/v1");
        self.visit(|name, items| {
            if shape.nodes == u32::MAX as usize {
                return Err(Error::InvalidArgument(
                    "feature node count exceeds u32".into(),
                ));
            }
            shape.nodes += 1;
            shape.names_bytes = shape.names_bytes.saturating_add(name.len());
            hash.bytes(name.as_bytes());
            let mut row_nnz = 0usize;
            let mut tokens = 0;
            items.visit(|s| {
                hash.bytes(s.as_bytes());
                tokens += 1;
                if let Some(term) = terms.get_mut(s) {
                    if term.last_node == shape.nodes as u32 {
                        return Ok(());
                    }
                    term.last_node = shape.nodes as u32;
                    term.df += 1;
                } else {
                    if terms.len() == u32::MAX as usize {
                        return Err(Error::InvalidArgument(
                            "feature vocabulary exceeds u32".into(),
                        ));
                    }
                    shape.symbols_bytes = shape.symbols_bytes.saturating_add(s.len());
                    // Includes hash table growth, sorting references and the IDF array.
                    let table = (terms.len() + 1)
                        .saturating_mul(160)
                        .saturating_add(shape.symbols_bytes);
                    quota.ensure(
                        reader_bytes.saturating_add(table.saturating_add(65535) & !65535),
                    )?;
                    terms.insert(
                        s.to_owned(),
                        Term {
                            df: 1,
                            last_node: shape.nodes as u32,
                            id: 0,
                        },
                    );
                }
                row_nnz += 1;
                Ok(())
            })?;
            hash.number(tokens);
            shape.max_row_nnz = shape.max_row_nnz.max(row_nnz);
            shape.nnz = shape
                .nnz
                .checked_add(row_nnz)
                .ok_or_else(|| Error::InvalidArgument("feature count overflow".into()))?;
            tile_nnz += row_nnz;
            shape.max_tile_nnz = shape.max_tile_nnz.max(tile_nnz);
            if shape.nodes.is_multiple_of(self.opts.tile_nodes) {
                tile_nnz = 0;
            }
            Ok(())
        })?;
        let mut order: Vec<_> = terms.iter_mut().collect();
        order.sort_unstable_by(|a, b| a.1.df.cmp(&b.1.df).then_with(|| a.0.cmp(b.0)));
        let mut weights = Vec::with_capacity(order.len());
        for (i, (_, term)) in order.into_iter().enumerate() {
            term.id = i as u32;
            term.last_node = 0;
            weights.push(if self.opts.weighted_idf {
                (((shape.nodes as f64 + 1.0) / (term.df as f64 + 1.0)).ln() + 0.1) as f32
            } else {
                1.0
            });
        }
        quota.extend(shape.max_row_nnz.saturating_mul(4))?;
        Ok(Vocabulary {
            terms,
            weights,
            shape,
            digest: hash.finish_bytes(),
            quota,
        })
    }
}

impl Vocabulary {
    fn encode(
        &mut self,
        source: &Source<'_>,
        mut output: impl FnMut(usize, &str, &[u32], &[f32]) -> Result<()>,
    ) -> Result<()> {
        let mut hash = Fingerprint::new("tg/feature-rows/v1");
        let mut ids = Vec::with_capacity(self.shape.max_row_nnz);
        let mut rows = 0usize;
        let mut nnz = 0usize;
        let mut names_bytes = 0usize;
        source.visit(|name, items| {
            names_bytes = names_bytes.saturating_add(name.len());
            if rows >= self.shape.nodes || names_bytes > self.shape.names_bytes {
                return Err(changed());
            }
            hash.bytes(name.as_bytes());
            ids.clear();
            let mut tokens = 0;
            items.visit(|s| {
                hash.bytes(s.as_bytes());
                tokens += 1;
                let term = self.terms.get_mut(s).ok_or_else(changed)?;
                if term.last_node != (rows + 1) as u32 {
                    if ids.len() == self.shape.max_row_nnz || nnz == self.shape.nnz {
                        return Err(changed());
                    }
                    term.last_node = (rows + 1) as u32;
                    ids.push(term.id);
                    nnz += 1;
                }
                Ok(())
            })?;
            hash.number(tokens);
            ids.sort_unstable();
            output(rows, name, &ids, &self.weights)?;
            rows += 1;
            Ok(())
        })?;
        if rows != self.shape.nodes || nnz != self.shape.nnz || hash.finish_bytes() != self.digest {
            return Err(changed());
        }
        Ok(())
    }

    fn full(mut self, source: &Source<'_>, bytes: usize) -> Result<BipartiteFeatureSet> {
        let mut names = Vec::with_capacity(self.shape.nodes);
        let mut indptr = Vec::with_capacity(self.shape.nodes + 1);
        let mut indices = Vec::with_capacity(self.shape.nnz);
        indptr.push(0);
        self.encode(source, |_, name, ids, _| {
            names.push(name.to_owned());
            indices.extend_from_slice(ids);
            indptr.push(indices.len() as i64);
            Ok(())
        })?;
        let mut entities = vec![String::new(); self.terms.len()];
        for (name, term) in self.terms {
            entities[term.id as usize] = name;
        }
        let mut result = BipartiteFeatureSet::new(
            names.len(),
            entities.len(),
            indptr,
            indices,
            self.weights,
            Some(names),
            Some(entities),
        )?;
        result.resident = Some(self.quota.grant.retain_decoded(bytes)?);
        Ok(result)
    }
}

/// Explicit lazy loads check the cache before decoding. Auto uses the measured
/// cardinalities from pass one, never the compressed file size.
pub fn read_features(
    path: &Path,
    format: FeatureFormat,
    opts: &FeatureLoadOpts,
    budget: &Arc<ResourceBudget>,
) -> Result<LoadedFeatures> {
    opts.cancellation.check()?;
    if opts.tile_nodes == 0 {
        return Err(Error::InvalidArgument(
            "feature tile_nodes must be positive".into(),
        ));
    }
    let source = Source { path, opts, format };
    if opts.mode == LoadMode::Lazy {
        return catalog::load(&source, budget, None).map(LoadedFeatures::Lazy);
    }
    let mut vocab = source.count(budget)?;
    let bytes = vocab.shape.full_bytes(vocab.terms.len());
    match vocab.quota.extend(bytes) {
        Ok(()) => vocab.full(&source, bytes).map(LoadedFeatures::Full),
        Err(Error::BudgetExceeded {
            resource: Resource::Host,
            ..
        }) if opts.mode == LoadMode::Auto => {
            catalog::load(&source, budget, Some(vocab)).map(LoadedFeatures::Lazy)
        }
        Err(err) => Err(err),
    }
}
