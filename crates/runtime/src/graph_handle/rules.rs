//! Rule semantics are checked before backend probing. Each selected
//! implementation owns its evaluation. The facade never branches on a device.
use super::{Graph, ensure_builtin_backends};
use tg_backend::{
    CandidateBlocking, CompiledExpr, EdgeDirectionMode, EdgeKernelSpec, Engine, KernelOp,
    NodeFeatureTable, global_registry, resolve_engine, unsupported_kernel_op,
};
use tg_core::{CsrGraph, Result};

impl crate::ExecutionPlanner {
    /// SDK entry for a programmable build. The caller owns all feature columns.
    /// A requested output directory always means bounded GraphAr execution.
    pub fn build_edges(
        &self,
        nodes: &NodeFeatureTable,
        spec: &EdgeKernelSpec,
        engine: Engine,
        out_dir: Option<std::path::PathBuf>,
        work_dir: Option<std::path::PathBuf>,
    ) -> Result<Graph> {
        let Some(output) = out_dir else {
            if work_dir.is_some() {
                return Err(tg_core::Error::InvalidArgument(
                    "rule checkpoints require out_dir".into(),
                ));
            }
            return build_from_kernel_on(nodes, spec, engine);
        };
        let mut opts = crate::BuildOpts::from_rule(spec).with_out_dir(output);
        opts.work_dir = work_dir;
        let run = self.build_top_k_stream(
            crate::TopKSource::Rule { nodes, spec },
            &opts,
            Some(engine),
            &tg_core::CancellationToken::default(),
        )?;
        Ok(run.graph)
    }
}

pub fn build_from_kernel(nodes: &NodeFeatureTable, spec: &EdgeKernelSpec) -> Result<Graph> {
    build_from_kernel_on(nodes, spec, resolve_engine(None)?)
}

pub fn build_from_kernel_on(
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
    engine: Engine,
) -> Result<Graph> {
    ensure_builtin_backends()?;
    spec.inputs(Some(nodes), None)?;
    let prepared = nodes.prepared()?;
    let nodes = prepared.as_ref();
    let snapshot = global_registry().snapshot();
    let builder = match &engine {
        Engine::Named(name) => snapshot.distributed_builder(name)?,
        _ => None,
    };
    let attrs = spec
        .edge_attrs
        .iter()
        .map(|(name, expr)| {
            Ok((
                name.clone(),
                CompiledExpr::compile(expr, Some(nodes), None)?,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    // Scoring uses only the rule and its candidate columns. An attribute
    // program observes the final orientation and must not run on partial rows.
    let choices;
    let scoring = if attrs.is_empty() {
        spec
    } else {
        choices = EdgeKernelSpec {
            edge_attrs: Vec::new(),
            ..spec.clone()
        };
        &choices
    };
    let (mut csr, binding) = if let Some(builder) = builder {
        // Worker selection and coordinator projection are separate stages.
        // The cluster contract returns only host CSR; the coordinator owns
        // projection. Never serialize projection programs to each worker.
        let owner = if attrs.is_empty() {
            None
        } else {
            Some(snapshot.resolve_rule_kernel(&Engine::Cpu, 0, 1, true)?)
        };
        drop(snapshot);
        (builder.build_rule_choices(nodes, scoring)?, owner)
    } else {
        let rows = 0..nodes.num_nodes;
        let kernel = bind_rows(&snapshot, &engine, nodes, spec, &rows)?;
        drop(snapshot);
        (
            run_rows(kernel.owner.as_ref(), nodes, scoring, rows)?,
            Some(kernel),
        )
    };
    if csr.num_nodes != nodes.num_nodes || !csr.directed {
        return Err(tg_core::Error::InvalidArgument(
            "expected directed selections for every source".into(),
        ));
    }
    if spec.direction == EdgeDirectionMode::Undirected {
        csr = csr.pair_top_k(
            tg_core::NeighborPolicy::Union,
            &tg_core::CancellationToken::default(),
        )?;
    }
    csr.node_names.clone_from(&nodes.node_names);
    if !attrs.is_empty() {
        let apply = binding
            .as_ref()
            .and_then(|kernel| kernel.attrs)
            .ok_or_else(|| tg_core::Error::Internal("lost bound edge attribute entry".into()))?;
        apply(&mut csr, 0, Some(nodes), None, &attrs)?;
    }
    Ok(Graph::from_csr(csr))
}

/// Execute one local partition. Inputs are already prepared by the importer
/// or worker decoder. Output rows retain global destination IDs.
pub fn build_rule_rows(
    engine: &Engine,
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
    anchors: std::ops::Range<usize>,
) -> Result<CsrGraph> {
    ensure_builtin_backends()?;
    spec.inputs(Some(nodes), None)?;
    let kernel = bind_rows(&global_registry().snapshot(), engine, nodes, spec, &anchors)?;
    run_rows(kernel.owner.as_ref(), nodes, spec, anchors)
}

fn tiled(spec: &EdgeKernelSpec) -> bool {
    matches!(spec.blocking, CandidateBlocking::AllPairs) && spec.top_k > 0
}

fn bind_rows(
    snapshot: &tg_backend::RegistrySnapshot,
    engine: &Engine,
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
    anchors: &std::ops::Range<usize>,
) -> Result<tg_backend::registry::RuleBinding> {
    let n = nodes.num_nodes;
    if anchors.start > anchors.end || anchors.end > n || n > u32::MAX as usize {
        return Err(tg_core::Error::InvalidArgument(
            "invalid rule source interval".into(),
        ));
    }
    let work = if tiled(spec) {
        anchors.len().saturating_mul(n)
    } else {
        0
    };
    snapshot.resolve_rule_kernel(engine, work, spec.top_k.max(1), !spec.edge_attrs.is_empty())
}

fn run_rows(
    kernel: &dyn tg_backend::KernelPlugin,
    nodes: &NodeFeatureTable,
    spec: &EdgeKernelSpec,
    anchors: std::ops::Range<usize>,
) -> Result<CsrGraph> {
    if !tiled(spec) {
        return kernel.build_edge_candidates(nodes, spec, anchors);
    }
    if anchors.is_empty() {
        return CsrGraph::new(0, vec![0], vec![], vec![]);
    }
    let tile = kernel.prepare_edge_tile(nodes, spec)?;
    spec.run_edge_tiles(nodes.num_nodes, anchors, tile.as_ref())
}

impl Graph {
    pub fn map_edges_kernel(
        &self,
        nodes: Option<&NodeFeatureTable>,
        spec: &EdgeKernelSpec,
    ) -> Result<Graph> {
        self.map_edges_kernel_on(nodes, spec, resolve_engine(None)?)
    }

    pub fn map_edges_kernel_on(
        &self,
        nodes: Option<&NodeFeatureTable>,
        spec: &EdgeKernelSpec,
        engine: Engine,
    ) -> Result<Graph> {
        let csr = self.as_csr()?;
        spec.inputs(nodes, Some(csr))?;
        let prepared = nodes.map(NodeFeatureTable::prepared).transpose()?;
        let plugin =
            global_registry().resolve_kernel(&engine, KernelOp::MapEdges, 0, spec.top_k)?;
        let entry = plugin.map_edges_entry().ok_or_else(|| {
            unsupported_kernel_op(
                plugin.name(),
                KernelOp::MapEdges,
                "no resident edge refinement entry",
            )
        })?;
        entry(csr, prepared.as_deref(), spec).map(Graph::from_csr)
    }
}
