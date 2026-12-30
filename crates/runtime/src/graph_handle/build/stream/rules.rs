//! Rule output shares the Top-K commit protocol. Only metadata and borrowed
//! columns are inspected before admission. Each index is built once per job.
use super::{
    BuildOpts, Engine, Error, Inputs, KernelOp, KernelPlugin, OutputJob, Result, TopKExecution,
    TopKPlan, VectorPrecision,
};
use std::sync::Arc;
use tg_backend::{
    EdgeKernelSpec, NodeFeatureTable, RegistrySnapshot, RuleInputs, RuleStreamEntry,
    unsupported_kernel_op,
};

pub(super) struct RuleSource<'a> {
    nodes: &'a NodeFeatureTable,
    spec: &'a EdgeKernelSpec,
    inputs: RuleInputs<'a>,
}

pub(super) struct RuleBinding<'a> {
    source: RuleSource<'a>,
    // Keep the selected implementation loaded through the last partition.
    pub(super) owner: Arc<dyn KernelPlugin>,
    entry: RuleStreamEntry,
    pub(super) bytes: usize,
}

pub(super) fn validate_options(spec: &EdgeKernelSpec, opts: &BuildOpts) -> Result<()> {
    if spec.tile_nodes == 0
        || opts.out_dir.is_none()
        || spec.top_k == 0
        || opts.neighbors != BuildOpts::from_rule(spec).neighbors
        || opts.top_k != spec.top_k
        || opts.tile_nodes != spec.tile_nodes
        || opts.threshold_tau.to_bits() != spec.threshold_tau.to_bits()
        || opts.precision != VectorPrecision::F32
    {
        return Err(Error::InvalidArgument(
            "streamed rules require an output path, positive top_k and matching f32 options from BuildOpts::from_rule".into(),
        ));
    }
    if !spec.edge_attrs.is_empty() && opts.neighbors != tg_core::NeighborPolicy::Directed {
        return Err(unsupported_kernel_op(
            "graphar",
            KernelOp::StreamEdgeKernel,
            "computed edge attributes require directed output",
        ));
    }
    Ok(())
}

pub(super) fn validate_source<'a>(
    nodes: &'a NodeFeatureTable,
    spec: &'a EdgeKernelSpec,
) -> Result<RuleSource<'a>> {
    let inputs = spec.inputs(Some(nodes), None)?;
    nodes.validate_columns()?;
    // Deserialized raw inputs may not have their derived columns yet. Never
    // clone a full input or silently evaluate a missing similarity as zero.
    if inputs.dense && nodes.num_nodes != 0 {
        let valid = nodes.norm_vectors.as_ref().is_some_and(|v| {
            v.num_nodes == nodes.num_nodes
                && v.dim != 0
                && v.num_nodes.checked_mul(v.dim) == Some(v.normalized_data.len())
                && v.is_zero_vec.len() == v.num_nodes
        });
        if !valid {
            return Err(Error::InvalidArgument(
                "invalid or missing prepared dense vectors".into(),
            ));
        }
    }
    if inputs.sparse {
        let valid = nodes.sparse_features.as_ref().is_some_and(|f| {
            f.num_nodes == nodes.num_nodes
                && nodes.num_nodes.checked_add(1) == Some(f.indptr.len())
                && f.indptr.first() == Some(&0)
                && f.indptr.last().copied() == Some(f.indices.len() as i64)
                && f.indptr.windows(2).all(|p| p[0] <= p[1])
                && f.node_weight_sums.len() == f.num_nodes
                && f.idf_weights.len() == f.num_entities
                && f.indices.iter().all(|&id| (id as usize) < f.num_entities)
        });
        if !valid {
            return Err(Error::InvalidArgument(
                "invalid or missing prepared sparse features".into(),
            ));
        }
    }
    Ok(RuleSource {
        nodes,
        spec,
        inputs,
    })
}

/// Keep the projection kernel bound to the same registry generation as scoring.
/// Worker results and restored checkpoints both carry only topology and weight.
pub(super) struct Projection<'a> {
    nodes: &'a NodeFeatureTable,
    spec: &'a EdgeKernelSpec,
    _owner: Arc<dyn KernelPlugin>,
    apply: tg_backend::EdgeAttrsEntry,
}

impl<'a> Projection<'a> {
    pub(super) fn bind(
        source: super::TopKSource<'a>,
        plan: TopKPlan,
        kernel: &super::BoundKernel<'_>,
        snapshot: &RegistrySnapshot,
    ) -> Result<(TopKPlan, Option<Self>)> {
        let super::TopKSource::Rule { nodes, spec } = source else {
            return Ok((plan, None));
        };
        if spec.edge_attrs.is_empty() {
            return Ok((plan, None));
        }
        let owner = match kernel {
            super::BoundKernel::Rule(rule) => rule.owner.clone(),
            super::BoundKernel::Remote(_) => {
                snapshot
                    .resolve_rule_kernel(&Engine::Cpu, 0, 1, true)?
                    .owner
            }
            _ => return Err(Error::Internal("missing projection owner".into())),
        };
        let apply = owner.edge_attrs_entry().ok_or_else(|| {
            unsupported_kernel_op(
                owner.name(),
                KernelOp::StreamEdgeKernel,
                "missing edge attribute entry",
            )
        })?;
        let names = spec
            .edge_attrs
            .iter()
            .try_fold(0usize, |sum, (name, _)| sum.checked_add(name.len()))
            .ok_or_else(|| Error::InvalidArgument("edge attribute names overflow".into()))?;
        let vm = spec.inputs(Some(nodes), None)?.vm_program_bytes();
        let plan = plan.with_projection(spec.edge_attrs.len(), names, vm)?;
        Ok((
            plan,
            Some(Self {
                nodes,
                spec,
                _owner: owner,
                apply,
            }),
        ))
    }

    pub(super) fn write(
        self,
        output: &tg_core::StreamingGraphArWriter,
        cancel: &tg_core::CancellationToken,
    ) -> Result<()> {
        let programs = self
            .spec
            .edge_attrs
            .iter()
            .map(|(name, expr)| {
                Ok((
                    name.clone(),
                    tg_backend::CompiledExpr::compile(expr, Some(self.nodes), None)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        output.project_edges(cancel, |start, mut tile| {
            (self.apply)(&mut tile, start, Some(self.nodes), None, &programs)?;
            tile.edge_properties
                .ok_or_else(|| Error::Internal("missing projected properties".into()))
        })
    }
}

impl<'a> RuleSource<'a> {
    pub(super) fn bind(
        self,
        snapshot: &RegistrySnapshot,
        engine: Engine,
        opts: &BuildOpts,
    ) -> Result<(TopKPlan, RuleBinding<'a>)> {
        let n = self.nodes.num_nodes;
        let size = opts.tile_nodes.min(n);
        let op = KernelOp::StreamEdgeKernel;
        let owner = snapshot.resolve_kernel(&engine, op, size.saturating_mul(size), opts.top_k)?;
        let entry = owner
            .rule_stream_entry()
            .ok_or_else(|| unsupported_kernel_op(owner.name(), op, "missing rule stream entry"))?;
        if entry.identity.is_empty() {
            return Err(Error::InvalidArgument(
                "empty rule implementation identity".into(),
            ));
        }
        let bytes = (entry.workspace_bytes)(self.nodes, self.spec, &self.inputs)?;
        let name = format!("{}:{}", owner.name(), entry.identity);
        let plan = TopKPlan::new(opts, &name, n, 0, false)?
            .with_names(self.nodes.node_names.as_deref())?;
        Ok((
            plan,
            RuleBinding {
                source: self,
                owner,
                entry,
                bytes,
            },
        ))
    }
}

impl OutputJob<'_> {
    pub(super) fn rules(self, program: RuleBinding<'_>) -> Result<TopKExecution> {
        let RuleSource {
            nodes,
            spec,
            inputs: used,
        } = program.source;
        let cancel = self.cancel;
        cancel.check()?;
        let inputs = Inputs::rule(
            self.opts,
            program.owner.name(),
            program.entry.identity,
            spec,
            nodes,
            &used,
            cancel,
        )?;
        if let Some(names) = nodes.node_names.as_deref() {
            self.output.write_node_names(names)?;
        }
        cancel.check()?;
        let prepare = || (program.entry.prepare)(nodes, spec);
        if self.cluster.is_none() && inputs.checkpoints.is_some() {
            // produce calls fill only on a miss. A fully restored local job
            // needs neither a VM program nor an O(N log N) index rebuild.
            let mut prepared = None;
            return self.write(&inputs, move |_, workspace| {
                let fill = match &mut prepared {
                    Some(fill) => fill,
                    None => prepared.insert(prepare()?),
                };
                fill(workspace, cancel)
            });
        }
        // Prepare before dispatch so workers share the index and cannot
        // block the Rayon pool waiting for a nested parallel sort.
        let fill = prepare()?;
        self.rows(&inputs, move |_, workspace| fill(workspace, cancel))
    }
}
