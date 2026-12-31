//! Stage scalar columns exactly once. Each page carries a key-sorted
//! permutation of its own rows. The source heap spans all target pages.
use super::{
    BuildOpts, Engine, Error, Inputs, KernelOp, KernelPlugin, OutputJob, Result, TopKExecution,
    TopKPlan,
};
use std::sync::Arc;
use tg_backend::{
    CandidateBlocking, EdgeKernelSpec, NodeFeatureTable, RegistrySnapshot, RuleBlockEntry,
    RuleBlockPair, RuleSpan, unsupported_kernel_op,
};
use tg_core::artifact::ScratchFile;

mod store;
use store::Pages;

type Reader<'a, T> = dyn Fn(usize, &mut [T]) -> Result<usize> + 'a;

/// Fill an entire slice starting at the given global ID, returning the
/// element count. Readers are called in declaration order once per page.
/// Scalar input is a single immutable snapshot for the entire job.
#[derive(Clone, Copy)]
pub enum RuleColumn<'a> {
    I64(&'a str, &'a Reader<'a, i64>),
    F32(&'a str, &'a Reader<'a, f32>),
}

#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub struct RulePageStats {
    pub staged_bytes: usize,
    pub source_reads: usize,
    pub target_reads: usize,
    pub skipped_pairs: usize,
    pub input_peak_bytes: usize,
    pub index_peak_bytes: usize,
    pub heap_peak_bytes: usize,
}

pub(super) struct PageBinding<'a> {
    owner: Arc<dyn KernelPlugin>,
    entry: RuleBlockEntry,
    spec: &'a EdgeKernelSpec,
    columns: &'a [RuleColumn<'a>],
    schema: NodeFeatureTable,
    row_bytes: usize,
}

fn invalid() -> Error {
    Error::InvalidArgument("invalid scalar rule page dimensions".into())
}

pub(super) fn bind<'a>(
    n: usize,
    columns: &'a [RuleColumn<'a>],
    spec: &'a EdgeKernelSpec,
    snapshot: &RegistrySnapshot,
    engine: Engine,
    opts: &BuildOpts,
) -> Result<(TopKPlan, PageBinding<'a>)> {
    let op = KernelOp::StreamRuleBlocks;
    if !matches!(
        spec.blocking,
        CandidateBlocking::BucketBy { .. } | CandidateBlocking::WindowBy { .. }
    ) {
        return Err(unsupported_kernel_op(
            engine.as_str(),
            op,
            "paged rules need a bucket or window",
        ));
    }
    let mut schema = NodeFeatureTable::new(0);
    let mut names_bytes = 0usize;
    for &column in columns {
        let name = match column {
            RuleColumn::I64(name, _) => {
                schema.i64_cols.push((name.into(), Vec::new()));
                name
            }
            RuleColumn::F32(name, _) => {
                schema.f32_cols.push((name.into(), Vec::new()));
                name
            }
        };
        names_bytes = names_bytes.checked_add(name.len()).ok_or_else(invalid)?;
    }
    schema.validate_columns()?;
    let used = spec.inputs(Some(&schema), None)?;
    let size = opts.tile_nodes.min(n);
    let owner = snapshot.resolve_kernel(&engine, op, size.saturating_mul(size), opts.top_k)?;
    let entry = owner
        .rule_block_entry()
        .ok_or_else(|| unsupported_kernel_op(owner.name(), op, "missing paged rule entry"))?;
    if entry.identity.is_empty() {
        return Err(Error::InvalidArgument(
            "empty rule implementation identity".into(),
        ));
    }
    let name = format!("{}:{}", owner.name(), entry.identity);
    let schema_bytes = names_bytes
        .checked_add(
            (schema.f32_cols.capacity() + schema.i64_cols.capacity())
                * size_of::<(String, Vec<u32>)>(),
        )
        .ok_or_else(invalid)?;
    let row_bytes =
        schema.i64_cols.len() * size_of::<i64>() + schema.f32_cols.len() * size_of::<f32>();
    let plan = TopKPlan::new(opts, &name, n, 0, true)?
        .with_rule_pages(row_bytes, schema_bytes)?
        .with_shared_kernel(used.vm_program_bytes())?;
    Ok((
        plan,
        PageBinding {
            owner,
            entry,
            spec,
            columns,
            schema,
            row_bytes,
        },
    ))
}

impl OutputJob<'_> {
    pub(super) fn rule_pages(mut self, binding: PageBinding<'_>) -> Result<TopKExecution> {
        let PageBinding {
            owner,
            entry,
            spec,
            columns,
            schema,
            row_bytes,
        } = binding;
        let cancel = self.cancel;
        let plan = &self.admission.plan;
        let key = Inputs::paged_rule_key(owner.name(), entry.identity, spec, &schema)?;
        let parent = self
            .opts
            .out_dir
            .as_deref()
            .and_then(|p| p.parent())
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(std::path::Path::new("."));
        let file = ScratchFile::create(parent)?;
        let mut pages = Pages::new(schema, file, plan, row_bytes)?;
        let capacity = pages.stats()?;
        self.admission
            .account_pages(capacity.input_peak_bytes, capacity.index_peak_bytes)?;
        let plan = &self.admission.plan;
        let mut spans = Vec::<RuleSpan>::new();
        spans
            .try_reserve_exact(plan.tiles)
            .map_err(|e| Error::Runtime(e.to_string()))?;
        let inputs = Inputs::replay(self.opts, plan.num_nodes, row_bytes, &key, true, |block| {
            cancel.check()?;
            pages.fill(block, columns, cancel)?;
            let span = (entry.index)(&pages.table, spec, &mut pages.order)?;
            spans.push(span);
            pages.persist(block)
        })?;
        let mut stats = pages.stats()?;
        if stats.staged_bytes != plan.staged_input_bytes {
            return Err(Error::Internal("rule page file length mismatch".into()));
        }
        let mut compiled = None;
        // The page file and buffers drop with the fill closure before publication.
        let usage = &mut stats;
        let pinned = &inputs;
        let mut result = self.write(&inputs, move |anchor, heap| {
            let kernel = match &compiled {
                Some(kernel) => kernel,
                None => compiled.insert((entry.prepare)(&pages.table, spec)?),
            };
            usage.heap_peak_bytes = usage.heap_peak_bytes.max(heap.capacity_bytes());
            let rows = heap.num_anchor_nodes;
            pages.load(pinned, anchor, 0)?;
            usage.source_reads += 1;
            for (target, &span) in spans.iter().enumerate() {
                cancel.check()?;
                if !spans[anchor].intersects(span, spec) {
                    usage.skipped_pairs += 1;
                    continue;
                }
                pages.load(pinned, target, rows)?;
                usage.target_reads += 1;
                kernel(
                    RuleBlockPair {
                        columns: &pages.table,
                        target_start: target * pages.tile_nodes,
                        order: &pages.order,
                    },
                    heap,
                    cancel,
                )?;
            }
            Ok(())
        })?;
        result.rule_pages = Some(stats);
        Ok(result)
    }
}
