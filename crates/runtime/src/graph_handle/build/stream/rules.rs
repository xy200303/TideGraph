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
    owner: Arc<dyn KernelPlugin>,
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
    if !spec.edge_attrs.is_empty() {
        return Err(unsupported_kernel_op(
            "graphar",
            KernelOp::StreamEdgeKernel,
            "requires topology and weights only, without computed edge attributes",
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
