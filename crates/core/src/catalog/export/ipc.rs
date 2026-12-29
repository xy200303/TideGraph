//! Scalar IPC persistence. The index is the commit record and is installed
//! only after all sidecars have been closed and synced.
use super::{CsrChunk, DiskGraphCatalog, Result, Workspace, bytes, invalid};
use crate::{Error, artifact::FileStage};
use arrow_array::{ArrayRef, Float32Array, Int64Array, RecordBatch, UInt16Array, UInt32Array};
use arrow_ipc::writer::FileWriter;
use arrow_schema::{DataType, Field, Schema};
use std::{fs::File, path::Path, sync::Arc};

use crate::storage::{NAME_BATCH_BYTES as TEXT, NAME_BATCH_ROWS as ROWS, write_ipc_names};

struct ColumnFile {
    schema: Arc<Schema>,
    writer: FileWriter<File>,
}

impl ColumnFile {
    fn open(dir: &Path, name: &str, schema: Schema) -> Result<Self> {
        let writer = FileWriter::try_new(File::create_new(dir.join(name))?, &schema)?;
        Ok(Self {
            schema: Arc::new(schema),
            writer,
        })
    }

    fn scalar(dir: &Path, name: &str, field: &str, dtype: DataType) -> Result<Self> {
        Self::open(
            dir,
            name,
            Schema::new(vec![Field::new(field, dtype, false)]),
        )
    }

    fn write(&mut self, columns: Vec<ArrayRef>) -> Result<()> {
        self.writer
            .write(&RecordBatch::try_new(self.schema.clone(), columns)?)?;
        Ok(())
    }

    fn finish(mut self) -> Result<()> {
        self.writer.finish()?;
        Ok(())
    }
}

fn vertices(
    c: &DiskGraphCatalog,
    dir: &Path,
    work: &mut Workspace,
    cancel: &crate::CancellationToken,
) -> Result<()> {
    if c.has_node_names {
        let mut rows = 0usize;
        write_ipc_names(dir, c.num_nodes, |push| {
            c.visit_node_names(&mut |s| {
                if rows.is_multiple_of(ROWS) {
                    cancel.check()?;
                }
                rows += 1;
                if s.len() > TEXT {
                    work.allow(bytes(6 * s.len() as u128)?)?;
                }
                push(s)
            })
        })?;
    }
    if c.has_node_types {
        let mut file = ColumnFile::scalar(dir, "node_types.arrow", "node_type", DataType::UInt16)?;
        let mut values = Vec::with_capacity(ROWS);
        c.visit_types(|v| {
            values.push(v);
            if values.len() == ROWS {
                cancel.check()?;
                let full = std::mem::replace(&mut values, Vec::with_capacity(ROWS));
                file.write(vec![Arc::new(UInt16Array::from(full))])?;
            }
            Ok(())
        })?;
        if !values.is_empty() || c.num_nodes == 0 {
            file.write(vec![Arc::new(UInt16Array::from(values))])?;
        }
        file.finish()?;
    }
    Ok(())
}

struct Topology {
    index: ColumnFile,
    edges: ColumnFile,
    times: Option<ColumnFile>,
    types: Option<ColumnFile>,
    seq: Option<ColumnFile>,
    base: i64,
}

impl Topology {
    fn new(c: &DiskGraphCatalog, dir: &Path) -> Result<Self> {
        let schema = Schema::new(vec![Field::new("indptr", DataType::Int64, false)])
            .with_metadata(c.edge_counts().ipc_metadata(c.directed));
        Ok(Self {
            index: ColumnFile::open(dir, "indptr.arrow", schema)?,
            edges: ColumnFile::open(
                dir,
                "edges.arrow",
                Schema::new(vec![
                    Field::new("indices", DataType::UInt32, false),
                    Field::new("weights", DataType::Float32, false),
                ]),
            )?,
            times: c
                .has_timestamps
                .then(|| {
                    ColumnFile::scalar(dir, "timestamps.arrow", "timestamp_ms", DataType::Int64)
                })
                .transpose()?,
            types: c
                .has_edge_types
                .then(|| ColumnFile::scalar(dir, "edge_types.arrow", "edge_type", DataType::UInt16))
                .transpose()?,
            seq: c
                .has_edge_seq_ids
                .then(|| {
                    ColumnFile::scalar(dir, "edge_seq_ids.arrow", "edge_seq_id", DataType::Int64)
                })
                .transpose()?,
            base: 0,
        })
    }

    fn push(&mut self, mut b: CsrChunk) -> Result<()> {
        if b.start_node != 0 {
            b.indptr.remove(0);
            for v in &mut b.indptr {
                *v = v.checked_add(self.base).ok_or_else(invalid)?;
            }
        }
        self.base = *b.indptr.last().ok_or_else(invalid)?;
        self.index
            .write(vec![Arc::new(Int64Array::from(b.indptr))])?;
        self.edges.write(vec![
            Arc::new(UInt32Array::from(b.indices)),
            Arc::new(Float32Array::from(b.weights)),
        ])?;
        if let Some(file) = &mut self.types {
            file.write(vec![Arc::new(UInt16Array::from(
                b.edge_types.ok_or_else(invalid)?,
            ))])?;
        }
        if let Some(file) = &mut self.times {
            file.write(vec![Arc::new(Int64Array::from(
                b.timestamps_ms.ok_or_else(invalid)?,
            ))])?;
        }
        if let Some(file) = &mut self.seq {
            file.write(vec![Arc::new(Int64Array::from(
                b.edge_seq_ids.ok_or_else(invalid)?,
            ))])?;
        }
        Ok(())
    }

    fn finish(mut self, empty: bool) -> Result<()> {
        if empty {
            self.index
                .write(vec![Arc::new(Int64Array::from(vec![0i64]))])?;
        }
        for mut file in [Some(self.edges), self.times, self.types, self.seq]
            .into_iter()
            .flatten()
        {
            if empty {
                file.writer
                    .write(&RecordBatch::new_empty(file.schema.clone()))?;
            }
            file.finish()?;
        }
        self.index.finish()
    }
}

impl DiskGraphCatalog {
    /// Preserve row order, direction, counts and all optional scalar fields.
    pub fn export_ipc(&self, path: &Path) -> Result<()> {
        self.export_ipc_cancellable(path, &crate::CancellationToken::default())
    }

    /// Stop between topology blocks or before publishing the file set.
    pub fn export_ipc_cancellable(
        &self,
        path: &Path,
        cancel: &crate::CancellationToken,
    ) -> Result<()> {
        cancel.check()?;
        self.verify_base()?;
        if self.node_properties_bytes != 0 || self.edge_properties_bytes != 0 {
            return Err(Error::InvalidArgument(
                "scalar IPC export cannot preserve Arrow property tables, use GraphAr".into(),
            ));
        }
        let files = crate::storage::ipc_files(
            self.has_node_names,
            self.has_node_types,
            self.has_timestamps,
            self.has_edge_types,
            self.has_edge_seq_ids,
        );
        FileStage::preflight(path, &files)?;
        // FileWriter holds per-batch footer entries. Include both edge and vertex batches.
        let labels = self.label_payload_bytes()? as u128;
        let batches = self.num_chunks as u128 * 5
            + self.num_nodes.div_ceil(ROWS) as u128 * 2
            + labels * 2 / TEXT as u128
            + 8;
        let disk = (64 << 10)
            + self.num_nodes as u128 * 16
            + self.num_edges as u128 * 26
            + labels
            + batches * 1024;
        let host = (2 << 20) + batches * 256 + 2 * self.single_window_bytes()? as u128;
        let mut work = self.export_workspace(path, host, disk)?;
        let stage = FileStage::new(path)?;
        let dir = stage.path();
        vertices(self, dir, &mut work, cancel)?;
        let mut topology = Topology::new(self, dir)?;
        self.export_blocks(dir, &mut work, cancel, |block, _| topology.push(block))?;
        topology.finish(self.num_nodes == 0)?;
        self.verify_base()?;
        stage.publish_cancellable(&files, cancel)
    }
}
