//! Dual-state sparse bipartite feature store (`FeatureSet`) and `load_features_*` / `encode_features_*` verbs.

use crate::builtin::ensure_builtin_backends;
use crate::graph_handle::{BuildOpts, Graph};
use std::path::Path;
use std::sync::{Arc, OnceLock};
use tg_backend::{
    AnalyticsOp, Engine, EntityAllReduceHook, ImplicitPprResult, ImplicitPprStats, SimilarityMode,
    global_registry, resolve_engine,
};
use tg_core::{
    BipartiteFeatureSet, CancellationToken, DiskFeatureCatalog, EntityTileShard, FeatureFormat,
    FeatureLoadOpts, LoadedFeatures, ResourceBudget, Result,
    encode_features_csr as core_encode_csr, encode_features_slice as core_encode_slice,
};
use tg_model::FeatureView;

#[derive(Debug, Clone)]
pub(crate) enum FeatureBacking {
    InMemory(Arc<BipartiteFeatureSet>),
    DiskSharded {
        catalog: Arc<DiskFeatureCatalog>,
        materialized: Arc<OnceLock<Arc<BipartiteFeatureSet>>>,
    },
}

/// Rarity-encoded sparse node-feature dataset handle for projection-free `implicit_ppr`
/// and Top-K similarity graph construction (`build_jaccard`, `build_minhash`).
#[derive(Debug, Clone)]
pub struct FeatureSet {
    pub(crate) backing: FeatureBacking,
}

impl FeatureSet {
    /// Wrap an in-memory [`BipartiteFeatureSet`].
    pub fn from_raw(inner: BipartiteFeatureSet) -> Self {
        crate::global_registry();
        Self {
            backing: FeatureBacking::InMemory(Arc::new(inner)),
        }
    }

    /// Wrap an out-of-core [`DiskFeatureCatalog`].
    pub fn from_disk_catalog(catalog: DiskFeatureCatalog) -> Self {
        crate::global_registry();
        Self {
            backing: FeatureBacking::DiskSharded {
                catalog: Arc::new(catalog),
                materialized: Arc::new(OnceLock::new()),
            },
        }
    }

    /// True if this feature set streams Arrow IPC shards on demand from disk.
    #[inline]
    pub fn is_disk_scanned(&self) -> bool {
        matches!(self.backing, FeatureBacking::DiskSharded { .. })
    }

    /// Borrow a [`FeatureView`] for plugin execution.
    #[inline]
    pub fn view(&self) -> FeatureView<'_> {
        match &self.backing {
            FeatureBacking::InMemory(b) => FeatureView::InMemory(b),
            FeatureBacking::DiskSharded { catalog, .. } => FeatureView::DiskSharded(catalog),
        }
    }

    /// Worker [`ResourceBudget`] owning this feature dataset.
    #[inline]
    pub fn resource_budget(&self) -> &Arc<ResourceBudget> {
        match &self.backing {
            FeatureBacking::InMemory(b) => b.resource_budget(),
            FeatureBacking::DiskSharded { catalog, .. } => catalog.resource_budget(),
        }
    }

    /// Borrow underlying [`BipartiteFeatureSet`] (lazily materializing disk shards if `DiskSharded`).
    pub fn try_as_raw(&self) -> Result<&BipartiteFeatureSet> {
        Ok(self.materialized()?.as_ref())
    }

    fn materialized(&self) -> Result<&Arc<BipartiteFeatureSet>> {
        match &self.backing {
            FeatureBacking::InMemory(b) => Ok(b),
            FeatureBacking::DiskSharded {
                catalog,
                materialized,
            } => {
                if let Some(b) = materialized.get() {
                    return Ok(b);
                }
                let built = Arc::new(catalog.materialize_in_memory()?);
                Ok(materialized.get_or_init(|| built))
            }
        }
    }

    /// Borrow rarity-ascending IDF weights (`length == num_features`).
    #[inline]
    pub fn idf_weights(&self) -> &[f32] {
        self.view().idf_weights()
    }

    /// Load optional external string node names (`length == num_nodes`).
    pub fn load_node_names(&self) -> Result<Option<Vec<String>>> {
        match &self.backing {
            FeatureBacking::InMemory(b) => Ok(b.node_names.clone()),
            FeatureBacking::DiskSharded { catalog, .. } => catalog.load_node_names(),
        }
    }

    /// Number of left-side nodes.
    #[inline]
    pub fn num_nodes(&self) -> usize {
        match &self.backing {
            FeatureBacking::InMemory(b) => b.num_nodes,
            FeatureBacking::DiskSharded { catalog, .. } => catalog.num_nodes,
        }
    }

    /// Number of unique right-side features.
    #[inline]
    pub fn num_features(&self) -> usize {
        match &self.backing {
            FeatureBacking::InMemory(b) => b.num_entities,
            FeatureBacking::DiskSharded { catalog, .. } => catalog.num_entities,
        }
    }

    /// Extract a contiguous tile shard `[start_nodes .. start_nodes + count_nodes)` for out-of-core tiling or distributed scatter.
    pub fn slice_tile(&self, start_nodes: usize, count_nodes: usize) -> Result<EntityTileShard> {
        self.view().slice_tile(start_nodes, count_nodes)
    }

    /// Return an `Arc<BipartiteFeatureSet>` (materializing disk-sharded features if necessary).
    pub fn to_bipartite_arc(&self) -> Result<Arc<BipartiteFeatureSet>> {
        self.materialized().map(Arc::clone)
    }

    /// Projection-free Personalized PageRank directly over node-feature incidence without materializing $O(N^2)$ edges.
    pub fn implicit_ppr(
        &self,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
    ) -> Result<ImplicitPprResult> {
        self.implicit_ppr_on(seeds, alpha, max_iters, tol_l1, resolve_engine(None)?)
    }

    /// Projection-free Personalized PageRank with explicit [`Engine`].
    pub fn implicit_ppr_on(
        &self,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Engine,
    ) -> Result<ImplicitPprResult> {
        let view = self.view();
        self.implicit_backend(engine, &view)?
            .implicit_ppr(&view, seeds, alpha, max_iters, tol_l1)
    }

    fn implicit_backend(
        &self,
        engine: Engine,
        view: &FeatureView<'_>,
    ) -> Result<Arc<dyn tg_backend::AnalyticsPlugin>> {
        ensure_builtin_backends()?;
        global_registry().resolve_analytics(
            &engine,
            AnalyticsOp::ImplicitPpr,
            view.backing_kind(),
            self.num_nodes(),
            None,
        )
    }

    /// Projection-free Personalized PageRank with explicit [`Engine`], [`CancellationToken`],
    /// and workspace diagnostics ([`ImplicitPprStats`]).
    pub fn implicit_ppr_with_stats(
        &self,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Engine,
        cancellation: &CancellationToken,
    ) -> Result<(ImplicitPprResult, ImplicitPprStats)> {
        self.implicit_ppr_with_hook(seeds, alpha, max_iters, tol_l1, engine, cancellation, None)
    }

    /// Projection-free Personalized PageRank with an optional per-round [`EntityAllReduceHook`]
    /// callback and workspace diagnostics ([`ImplicitPprStats`]).
    #[allow(clippy::too_many_arguments)]
    pub fn implicit_ppr_with_hook(
        &self,
        seeds: &[u32],
        alpha: f32,
        max_iters: u32,
        tol_l1: f32,
        engine: Engine,
        cancellation: &CancellationToken,
        hook: Option<EntityAllReduceHook<'_>>,
    ) -> Result<(ImplicitPprResult, ImplicitPprStats)> {
        let fview = self.view();
        let plugin = self.implicit_backend(engine, &fview)?;
        plugin.implicit_ppr_with_stats(&fview, seeds, alpha, max_iters, tol_l1, cancellation, hook)
    }

    /// Build an exact Top-K Jaccard similarity [`Graph`] via lossless PPJoin rarity prefix filtering.
    pub fn build_jaccard(&self, opts: &BuildOpts) -> Result<Graph> {
        self.build_jaccard_on(opts, resolve_engine(None)?)
    }

    /// Build an exact Top-K Jaccard similarity [`Graph`] with explicit [`Engine`].
    pub fn build_jaccard_on(&self, opts: &BuildOpts, engine: Engine) -> Result<Graph> {
        self.build_with_mode(opts, SimilarityMode::Exact, engine)
    }

    /// Build an approximate Top-K Jaccard similarity [`Graph`] via 64-byte DOPH 4-bit MinHash signatures.
    pub fn build_minhash(&self, opts: &BuildOpts) -> Result<Graph> {
        self.build_minhash_on(opts, resolve_engine(None)?)
    }

    /// Build an approximate Top-K MinHash similarity [`Graph`] with explicit [`Engine`].
    pub fn build_minhash_on(&self, opts: &BuildOpts, engine: Engine) -> Result<Graph> {
        self.build_with_mode(opts, SimilarityMode::ApproxDoph, engine)
    }
}

impl crate::ExecutionPlanner {
    /// Use the worker quota shared by imports, operators and feature storage.
    pub fn load_features(
        &self,
        path: &Path,
        format: FeatureFormat,
        opts: &FeatureLoadOpts,
    ) -> Result<FeatureSet> {
        match tg_core::read_features(path, format, opts, self.worker_budget())? {
            LoadedFeatures::Full(features) => Ok(FeatureSet::from_raw(features)),
            LoadedFeatures::Lazy(catalog) => Ok(FeatureSet::from_disk_catalog(catalog)),
        }
    }
}

/// Read delimited feature lists using auto, full or lazy placement.
pub fn load_features_csv(path: &Path, opts: &FeatureLoadOpts) -> Result<FeatureSet> {
    crate::ExecutionPlanner::default().load_features(path, FeatureFormat::Csv, opts)
}

/// Read projected `Utf8` and `List<Utf8>` columns using the same placement policy.
pub fn load_features_parquet(path: &Path, opts: &FeatureLoadOpts) -> Result<FeatureSet> {
    crate::ExecutionPlanner::default().load_features(path, FeatureFormat::Parquet, opts)
}

/// Encode in-memory string feature lists into a rarity-ordered [`FeatureSet`].
pub fn encode_features_slice(
    node_names: &[String],
    feature_sets: &[Vec<String>],
    weighted_idf: bool,
) -> Result<FeatureSet> {
    Ok(FeatureSet::from_raw(core_encode_slice(
        node_names,
        feature_sets,
        weighted_idf,
    )?))
}

/// Encode pre-tokenized integer CSR feature sets (`indptr`, `indices`) into a rarity-ordered [`FeatureSet`].
pub fn encode_features_csr(
    num_nodes: usize,
    raw_indptr: &[i64],
    raw_indices: &[u32],
    weighted_idf: bool,
) -> Result<FeatureSet> {
    Ok(FeatureSet::from_raw(core_encode_csr(
        num_nodes,
        raw_indptr,
        raw_indices,
        weighted_idf,
    )?))
}
