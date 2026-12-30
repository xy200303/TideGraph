//! Project only the scalar columns read by the bound rule. The local
//! reader is single-owner, and snapshot staging precedes all worker tasks.
use super::{BuildOpts, Error, Result, RuleColumn, TopKPlan, TopKSource, rules};
use arrow_array::{ArrayRef, Float32Array, Int64Array, RecordBatch, RecordBatchOptions};
use arrow_schema::{Field, Schema};
use std::sync::Arc;
use tg_backend::{
    CandidateBlocking, DistributedFeatureBuilder, EdgeKernelSpec, NodeFeatureTable, RulePages,
};
use tg_core::{CancellationToken, StreamingGraphArWriter};

fn invalid() -> Error {
    Error::InvalidArgument("invalid scalar rule projection".into())
}

enum Column<'a> {
    Int(&'a str, &'a [i64]),
    Float(&'a str, &'a [f32]),
    Reader(RuleColumn<'a>),
}

impl Column<'_> {
    fn name(&self) -> &str {
        match self {
            Self::Int(name, _)
            | Self::Float(name, _)
            | Self::Reader(RuleColumn::I64(name, _) | RuleColumn::F32(name, _)) => name,
        }
    }
    fn read(&self, start: usize, len: usize) -> Result<ArrayRef> {
        let end = start.checked_add(len).ok_or_else(invalid)?;
        Ok(match self {
            Self::Int(_, data) => Arc::new(Int64Array::from(
                data.get(start..end).ok_or_else(invalid)?.to_vec(),
            )),
            Self::Float(_, data) => Arc::new(Float32Array::from(
                data.get(start..end).ok_or_else(invalid)?.to_vec(),
            )),
            Self::Reader(RuleColumn::I64(_, read)) => {
                let mut data = vec![0; len];
                if read(start, &mut data)? != len {
                    return Err(invalid());
                }
                Arc::new(Int64Array::from(data))
            }
            Self::Reader(RuleColumn::F32(_, read)) => {
                let mut data = vec![0.; len];
                if read(start, &mut data)? != len {
                    return Err(invalid());
                }
                Arc::new(Float32Array::from(data))
            }
        })
    }
}

struct Projection<'a> {
    spec: &'a EdgeKernelSpec,
    nodes: usize,
    names: Option<&'a [String]>,
    columns: Vec<Column<'a>>,
}

fn project(source: TopKSource<'_>) -> Result<Option<Projection<'_>>> {
    let mut columns = Vec::new();
    let (spec, n, names) = match source {
        TopKSource::Rule { nodes, spec } => {
            rules::validate_source(nodes, spec)?;
            let used = spec.inputs(Some(nodes), None)?;
            if used.dense || used.sparse {
                return Err(Error::BackendUnsupported {
                    backend: "flight".into(),
                    algorithm: "rule_pages".into(),
                    reason: "expected scalar rule inputs".into(),
                });
            }
            for (name, data) in &nodes.i64_cols {
                if used.node_columns.contains(name.as_str()) {
                    columns.push(Column::Int(name, data));
                }
            }
            for (name, data) in &nodes.f32_cols {
                if used.node_columns.contains(name.as_str()) {
                    columns.push(Column::Float(name, data));
                }
            }
            (spec, nodes.num_nodes, nodes.node_names.as_deref())
        }
        TopKSource::RuleBlocks {
            num_nodes,
            columns: readers,
            spec,
        } => {
            let mut schema = NodeFeatureTable::new(0);
            for &col in readers {
                match col {
                    RuleColumn::I64(name, _) => schema.i64_cols.push((name.into(), Vec::new())),
                    RuleColumn::F32(name, _) => schema.f32_cols.push((name.into(), Vec::new())),
                }
            }
            schema.validate_columns()?;
            let used = spec.inputs(Some(&schema), None)?;
            columns.extend(
                readers
                    .iter()
                    .copied()
                    .map(Column::Reader)
                    .filter(|c| used.node_columns.contains(c.name())),
            );
            (spec, num_nodes, None)
        }
        _ => return Ok(None),
    };
    if !matches!(
        spec.blocking,
        CandidateBlocking::AllPairs
            | CandidateBlocking::BucketBy { .. }
            | CandidateBlocking::WindowBy { .. }
    ) || n > u32::MAX as usize
    {
        return Err(invalid());
    }
    Ok(Some(Projection {
        spec,
        nodes: n,
        names,
        columns,
    }))
}

pub(super) fn plan(
    source: TopKSource<'_>,
    opts: &BuildOpts,
    builder: &dyn DistributedFeatureBuilder,
) -> Result<Option<TopKPlan>> {
    let Some(input) = project(source)? else {
        return Ok(None);
    };
    super::shared_checkpoints(builder.name(), opts)?;
    let count = builder.rule_workers(opts.out_dir.as_deref().ok_or_else(invalid)?)?;
    let tiles = input.nodes.div_ceil(opts.tile_nodes);
    let width = input.columns.len().checked_mul(8).ok_or_else(invalid)?;
    let metadata = input
        .columns
        .iter()
        .try_fold(4096usize, |n, c| n.checked_add(c.name().len() + 256))
        .ok_or_else(invalid)?;
    let mut plan = TopKPlan::new(opts, "flight_rule_pages", input.nodes, 0, false)?
        .remote(builder.name(), count.min(tiles))?
        .with_names(input.names)?
        .with_rule_pages(width, metadata)?;
    // Include IPC field metadata, padding and footer entries for short pages.
    plan.staged_input_bytes = plan
        .staged_input_bytes
        .checked_add(tiles.saturating_add(2).saturating_mul(metadata))
        .ok_or_else(invalid)?;
    Ok(Some(plan))
}

pub(super) fn write(
    source: TopKSource<'_>,
    builder: &dyn DistributedFeatureBuilder,
    opts: &BuildOpts,
    writer: &mut StreamingGraphArWriter,
    cancel: &CancellationToken,
) -> Result<Vec<tg_backend::TopKReceipt>> {
    let input = project(source)?.ok_or_else(invalid)?;
    if let Some(names) = input.names {
        writer.write_node_names(names)?;
    }
    let read = |start, len| {
        let mut arrays = Vec::new();
        let mut fields = Vec::new();
        for col in &input.columns {
            cancel.check()?;
            let data = col.read(start, len)?;
            fields.push(Field::new(col.name(), data.data_type().clone(), false));
            arrays.push(data);
        }
        Ok(RecordBatch::try_new_with_options(
            Arc::new(Schema::new(fields)),
            arrays,
            &RecordBatchOptions::new().with_row_count(Some(len)),
        )?)
    };
    // The coordinator evaluates output columns on the final surviving rows.
    let scoring;
    let spec = if input.spec.edge_attrs.is_empty() {
        input.spec
    } else {
        scoring = EdgeKernelSpec {
            edge_attrs: vec![],
            ..input.spec.clone()
        };
        &scoring
    };
    builder.write_rule_pages(
        RulePages {
            shared_checkpoints: super::shared_checkpoints(builder.name(), opts)?,
            nodes: input.nodes,
            spec,
            read: &read,
        },
        writer,
        cancel,
    )
}
