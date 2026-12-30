//! Bind each source to its executor and borrowed inputs before allocating
//! output. Dispatch cannot mix a reader with another kernel's source type.
use std::sync::Arc;

use super::super::{
    ensure_builtin_backends, global_registry,
    plan::{feature_bytes, vector_bytes},
    resolve_engine, validate,
};
use super::*;
use crate::DistributedFeatureBuilder;
use rules::RuleBinding;

pub(super) enum BoundKernel<'a> {
    Features(&'a FeatureSet, SimilarityMode, Arc<dyn KernelPlugin>),
    Normalized(&'a VectorSet, Arc<dyn KernelPlugin>),
    Embeddings(
        &'a Graph,
        &'a crate::TrainingSnapshot,
        Arc<dyn KernelPlugin>,
    ),
    Vectors(&'a VectorReader<'a>, usize, Arc<dyn KernelPlugin>),
    Rule(RuleBinding<'a>),
    Pages(pages::PageBinding<'a>),
    Scores(&'a dyn Fn(&mut ScoredRows<'_>) -> Result<()>),
    Remote(TopKSource<'a>),
}

pub(super) struct Binding<'a> {
    pub(super) plan: TopKPlan,
    pub(super) projection: Option<rules::Projection<'a>>,
    pub(super) kernel: BoundKernel<'a>,
    pub(super) cluster: Option<Arc<dyn DistributedFeatureBuilder>>,
    pub(super) opts: BuildOpts,
}

pub(super) fn bind<'a>(
    source: TopKSource<'a>,
    opts: &BuildOpts,
    engine: Option<Engine>,
) -> Result<Binding<'a>> {
    match source {
        TopKSource::RuleBlocks { spec, .. } if !spec.edge_attrs.is_empty() => {
            return Err(tg_backend::unsupported_kernel_op(
                "graphar",
                KernelOp::StreamRuleBlocks,
                "output projections require random access to node columns",
            ));
        }
        TopKSource::Rule { spec, .. } | TopKSource::RuleBlocks { spec, .. } => {
            rules::validate_options(spec, opts)?
        }
        TopKSource::Features { .. } => validate(opts, 0.)?,
        _ => validate(opts, -1.)?,
    }
    if !opts.return_disk_scanned {
        return Err(Error::InvalidArgument(
            "stream builds require GraphAr disk output".into(),
        ));
    }
    let mut opts = opts.clone();
    let nodes = match source {
        TopKSource::Rule { nodes, .. } => nodes.num_nodes,
        TopKSource::Features { features, .. } => features.num_nodes(),
        TopKSource::Normalized(v) => v.num_nodes(),
        TopKSource::FrozenEmbeddings { graph, .. } => graph.num_nodes(),
        TopKSource::RuleBlocks { num_nodes, .. }
        | TopKSource::Cosine { num_nodes, .. }
        | TopKSource::Scores { num_nodes, .. } => num_nodes,
    };
    ensure_builtin_backends()?;
    let snapshot = global_registry().snapshot();
    let (engine, team) = match shared::route(&snapshot, resolve_engine(engine)?, nodes, &mut opts)?
    {
        shared::Route::Remote(builder) => {
            if let Some(plan) = remote_rules::plan(source, &opts, builder.as_ref())? {
                let kernel = BoundKernel::Remote(source);
                let (plan, projection) = rules::Projection::bind(source, plan, &kernel, &snapshot)?;
                return Ok(Binding {
                    plan: plan.finish_stages()?,
                    projection,
                    kernel,
                    cluster: Some(builder),
                    opts,
                });
            }
            let (request, labels) = source.request(builder.name(), &opts)?;
            let path = opts
                .out_dir
                .as_deref()
                .ok_or_else(|| Error::InvalidArgument("missing output directory".into()))?;
            let layout = builder.top_k_layout(request, path)?;
            opts.tile_nodes = layout.tile_nodes;
            let plan = TopKPlan::new(&opts, "flight_top_k", nodes, 0, false)?
                .remote(builder.name(), layout.workers)?
                .with_labels(labels)?
                .finish_stages()?;
            return Ok(Binding {
                plan,
                projection: None,
                kernel: BoundKernel::Remote(source),
                cluster: Some(builder),
                opts,
            });
        }
        shared::Route::Kernel(engine, team) => (engine, team),
    };
    if let Some(team) = &team
        && matches!(
            source,
            TopKSource::Scores { .. } | TopKSource::RuleBlocks { .. }
        )
    {
        return Err(Error::BackendUnsupported {
            backend: team.builder.name().into(),
            algorithm: "stream_top_k".into(),
            reason: "single-owner readers require local execution".into(),
        });
    }
    let (plan, kernel) = bind_kernel(&snapshot, source, &opts, engine)?;
    let (plan, cluster) = match team {
        Some(t) => (plan.shared(t.builder.name(), t.workers)?, Some(t.builder)),
        None => (plan, None),
    };
    let plan = if let BoundKernel::Rule(program) = &kernel {
        plan.with_shared_kernel(program.bytes)?
    } else {
        plan
    };
    let (plan, projection) = rules::Projection::bind(source, plan, &kernel, &snapshot)?;
    Ok(Binding {
        projection,
        plan: plan.finish_stages()?,
        kernel,
        cluster,
        opts,
    })
}

fn bind_kernel<'a>(
    snapshot: &tg_backend::RegistrySnapshot,
    source: TopKSource<'a>,
    opts: &BuildOpts,
    engine: Engine,
) -> Result<(TopKPlan, BoundKernel<'a>)> {
    match source {
        TopKSource::RuleBlocks {
            num_nodes,
            columns,
            spec,
        } => {
            let (plan, program) = pages::bind(num_nodes, columns, spec, snapshot, engine, opts)?;
            Ok((plan, BoundKernel::Pages(program)))
        }
        TopKSource::Rule { nodes, spec } => {
            let rule = rules::validate_source(nodes, spec)?;
            let (plan, program) = rule.bind(snapshot, engine, opts)?;
            Ok((plan, BoundKernel::Rule(program)))
        }
        TopKSource::Features { features, mode } => {
            let n = features.num_nodes();
            let rows = opts.tile_nodes.min(n);
            let input = BuildInput::Features(features);
            let kernel = snapshot.resolve_kernel(
                &engine,
                feature_op(mode),
                rows.saturating_mul(rows),
                opts.top_k,
            )?;
            let bytes = feature_bytes(input, rows, mode)?;
            let plan = TopKPlan::new(opts, kernel.name(), n, bytes, opts.work_dir.is_some())?
                .with_feature_kernel(features, mode, bytes)?
                .with_labels(input)?;
            Ok((plan, BoundKernel::Features(features, mode, kernel)))
        }
        TopKSource::Normalized(vectors) => {
            let (plan, kernel) = vector_plan(
                snapshot,
                &engine,
                opts,
                vectors.num_nodes(),
                vectors.dim(),
                false,
            )?;
            Ok((
                plan.with_labels(BuildInput::Vectors(&vectors.inner))?,
                BoundKernel::Normalized(vectors, kernel),
            ))
        }
        TopKSource::FrozenEmbeddings {
            graph,
            snapshot: revision,
        } => {
            let (dim, window) = revision.embedding_layout(graph)?;
            let (plan, kernel) =
                vector_plan(snapshot, &engine, opts, graph.num_nodes(), dim, true)?;
            Ok((
                plan.with_embedding_source(graph, window)?,
                BoundKernel::Embeddings(graph, revision, kernel),
            ))
        }
        TopKSource::Scores { num_nodes, read } => {
            if !matches!(engine, Engine::Cpu | Engine::Auto) {
                return Err(Error::BackendUnsupported {
                    backend: engine.as_str().into(),
                    algorithm: "top_k".into(),
                    reason: "scored candidate reduction requires local CPU".into(),
                });
            }
            if opts.precision != VectorPrecision::F32 {
                return Err(Error::InvalidArgument(
                    "pre-scored candidates require f32 precision".into(),
                ));
            }
            Ok((
                TopKPlan::new(
                    opts,
                    "scored_top_k_cpu",
                    num_nodes,
                    0,
                    opts.work_dir.is_some(),
                )?,
                BoundKernel::Scores(read),
            ))
        }
        TopKSource::Cosine {
            num_nodes,
            dim,
            read,
        } => {
            let (plan, kernel) = vector_plan(snapshot, &engine, opts, num_nodes, dim, true)?;
            Ok((plan, BoundKernel::Vectors(read, dim, kernel)))
        }
    }
}

fn vector_plan(
    snapshot: &tg_backend::RegistrySnapshot,
    engine: &Engine,
    opts: &BuildOpts,
    nodes: usize,
    dim: usize,
    replay: bool,
) -> Result<(TopKPlan, Arc<dyn KernelPlugin>)> {
    let rows = opts.tile_nodes.min(nodes);
    let bytes = vector_bytes(rows, dim)?;
    let cost = rows.saturating_mul(rows).saturating_mul(dim);
    let kernel = snapshot.resolve_kernel(engine, KernelOp::CosineKnn, cost, opts.top_k)?;
    Ok((
        TopKPlan::new(opts, kernel.name(), nodes, bytes, replay)?,
        kernel,
    ))
}
