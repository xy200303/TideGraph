//! Forward-only Arrow input. Each page is decoded into admitted rows or
//! private GraphAr buckets. Only the schema and interned keys cross batches.
use super::{ArrowEdgeOpts, Columns, Layout, RecordBatch, Schema, columns, overflow};
use crate::{
    Error, Result,
    edge_stage::{Collector, EdgeAdmission, EdgeConfig, StagedGraph},
};
use std::sync::Arc;

pub struct ArrowRows<F> {
    layout: Layout,
    schema: Arc<Schema>,
    sink: Collector<F>,
    rows: usize,
}

impl<F: EdgeAdmission> ArrowRows<F> {
    /// A typed/property input needs the general projection path. No file or
    /// reservation is created here for an unsupported schema.
    pub fn start(first: &RecordBatch, opts: &ArrowEdgeOpts, admit: F) -> Result<Option<Box<Self>>> {
        opts.cancellation.check()?;
        let layout = Layout::new(first.schema_ref(), opts)?;
        if !layout.streamable() {
            return Ok(None);
        }
        let config = EdgeConfig {
            directed: opts.directed,
            direct_node_ids: !layout.named,
            chunk_nodes: opts.chunk_nodes,
            num_nodes_hint: opts.num_nodes_hint,
            cancellation: opts.cancellation.clone(),
            cache_dir: opts.cache_dir.clone(),
        };
        let sink = Collector::new(
            config,
            layout.time.is_some(),
            first.get_array_memory_size(),
            admit,
        )?;
        Ok(Some(Box::new(Self {
            layout,
            schema: first.schema(),
            sink,
            rows: 0,
        })))
    }

    /// Consume the state on failure. A caller cannot publish a partial page.
    pub fn push(mut self: Box<Self>, batch: &RecordBatch) -> Result<Box<Self>> {
        self.sink.check()?;
        if self.schema.fields() != batch.schema_ref().fields() {
            return Err(Error::InvalidArgument(
                "inconsistent Arrow batch fields or column order".into(),
            ));
        }
        let rows = self
            .rows
            .checked_add(batch.num_rows())
            .ok_or_else(overflow)?;
        self.sink.input_page(batch.get_array_memory_size())?;
        let cols = Columns::bind(batch, &self.layout)?;
        columns::visit_with(
            batch,
            &self.layout,
            &mut self.sink,
            |sink, key| sink.seed(key.as_bytes()),
            |sink, i, u, v| {
                if i % 4096 == 0 {
                    sink.check()?
                }
                if !self.layout.named {
                    let count = u.max(v).checked_add(1).ok_or_else(overflow)?;
                    sink.note_nodes(count as usize)?;
                }
                sink.push(self.rows + i + 1, u, v, cols.weight(i)?, cols.time(i)?)
            },
        )?;
        self.rows = rows;
        Ok(self)
    }

    pub fn finish(self) -> Result<(StagedGraph, F)> {
        self.sink.finish()
    }
}
