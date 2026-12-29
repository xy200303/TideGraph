//! One GraphAr layout for borrowed resident rows and decoded catalog blocks.
//! Input boundaries and output file boundaries are independent. Even a single
//! high-degree row is passed to Parquet in bounded record batches.
use super::*;
use crate::CsrChunk;
use std::ops::Range;

pub(crate) const GROUP: usize = 32768;

fn invalid() -> Error {
    Error::InvalidArgument("inconsistent graph export row range".into())
}

struct Rows<'a> {
    indptr: &'a [i64],
    indices: &'a [u32],
    weights: &'a [f32],
    types: Option<&'a [u16]>,
    seq: Option<&'a [i64]>,
    times: Option<&'a [i64]>,
}

impl Rows<'_> {
    fn batch(&self, schema: &Arc<Schema>, range: Range<usize>) -> Result<RecordBatch> {
        let weights = &self.weights[range.clone()];
        let q8: Vec<u8> = weights
            .iter()
            .map(|v| (v.clamp(0., 1.) * 255.).round() as u8)
            .collect();
        let mut cols: Vec<Arc<dyn Array>> = vec![
            Arc::new(UInt32Array::from(self.indices[range.clone()].to_vec())),
            Arc::new(Float32Array::from(weights.to_vec())),
            Arc::new(UInt8Array::from(q8)),
        ];
        if let Some(values) = self.types {
            cols.push(Arc::new(UInt16Array::from(values[range.clone()].to_vec())));
        }
        if let Some(values) = self.seq {
            cols.push(Arc::new(Int64Array::from(values[range.clone()].to_vec())));
        }
        if let Some(values) = self.times {
            cols.push(Arc::new(Int64Array::from(values[range].to_vec())));
        }
        Ok(RecordBatch::try_new(schema.clone(), cols)?)
    }
}

pub(crate) struct Rechunk {
    dir: PathBuf,
    total_nodes: usize,
    rows: usize,
    chunk_nodes: usize,
    schema: Arc<Schema>,
    props: WriterProperties,
    out: Option<ArrowWriter<File>>,
    indptr: Vec<i64>,
}

impl Rechunk {
    pub(crate) fn new(
        root: &Path,
        total_nodes: usize,
        chunk_nodes: usize,
        types: bool,
        seq: bool,
        times: bool,
    ) -> Result<Self> {
        if chunk_nodes == 0 {
            return Err(invalid());
        }
        let dir = root.join("edge/node_sim_node/ordered_by_source");
        fs::create_dir_all(dir.join("offset"))?;
        fs::create_dir_all(dir.join("adj_list"))?;
        let mut fields = vec![
            Field::new("destination", DataType::UInt32, false),
            Field::new("weight", DataType::Float32, false),
            Field::new("weight_q8", DataType::UInt8, false),
        ];
        if types {
            fields.push(Field::new("edge_type", DataType::UInt16, false));
        }
        if seq {
            fields.push(Field::new("edge_seq_id", DataType::Int64, false));
        }
        if times {
            fields.push(Field::new("timestamp_ms", DataType::Int64, false));
        }
        let props = WriterProperties::builder()
            .set_compression(Compression::SNAPPY)
            .set_max_row_group_size(GROUP)
            .build();
        Ok(Self {
            dir,
            total_nodes,
            rows: 0,
            chunk_nodes,
            schema: Arc::new(Schema::new(fields)),
            props,
            out: None,
            indptr: Vec::new(),
        })
    }

    pub(crate) fn resident(&mut self, g: &CsrGraph) -> Result<()> {
        self.append(Rows {
            indptr: &g.indptr,
            indices: &g.indices,
            weights: &g.weights,
            types: g.edge_types.as_deref(),
            seq: g.edge_seq_ids.as_deref(),
            times: g.timestamps_ms.as_deref(),
        })
    }

    pub(crate) fn block(&mut self, b: &CsrChunk) -> Result<()> {
        if b.start_node != self.rows {
            return Err(invalid());
        }
        self.append(Rows {
            indptr: &b.indptr,
            indices: &b.indices,
            weights: &b.weights,
            types: b.edge_types.as_deref(),
            seq: b.edge_seq_ids.as_deref(),
            times: b.timestamps_ms.as_deref(),
        })
    }

    fn append(&mut self, input: Rows<'_>) -> Result<()> {
        let mut row = 0;
        let rows = input.indptr.len().checked_sub(1).ok_or_else(invalid)?;
        if rows > self.total_nodes - self.rows {
            return Err(invalid());
        }
        while row < rows {
            let index = self.rows / self.chunk_nodes;
            if self.out.is_none() {
                let file = File::create_new(
                    self.dir
                        .join("adj_list")
                        .join(format!("chunk{index}.parquet")),
                )?;
                self.out = Some(ArrowWriter::try_new(
                    file,
                    self.schema.clone(),
                    Some(self.props.clone()),
                )?);
                let len = self.chunk_nodes.min(self.total_nodes - self.rows);
                self.indptr
                    .try_reserve_exact(len.checked_add(1).ok_or_else(invalid)?)
                    .map_err(|_| invalid())?;
                self.indptr.push(0);
            }
            let take = (self.chunk_nodes - self.rows % self.chunk_nodes).min(rows - row);
            let end = row + take;
            let base = *self.indptr.last().ok_or_else(invalid)?;
            let begin = input.indptr[row];
            for &v in &input.indptr[row + 1..=end] {
                self.indptr
                    .push(base.checked_add(v - begin).ok_or_else(invalid)?);
            }
            let writer = self.out.as_mut().ok_or_else(invalid)?;
            let last = input.indptr[end] as usize;
            for first in (begin as usize..last).step_by(GROUP) {
                writer.write(
                    &input.batch(&self.schema, first..last.min(first.saturating_add(GROUP)))?,
                )?;
            }
            self.rows += take;
            row = end;
            if self.rows.is_multiple_of(self.chunk_nodes) || self.rows == self.total_nodes {
                self.out.take().ok_or_else(invalid)?.close()?;
                let file = File::create_new(
                    self.dir
                        .join("offset")
                        .join(format!("chunk{index}.parquet")),
                )?;
                let schema = Arc::new(Schema::new(vec![Field::new(
                    "offset",
                    DataType::Int64,
                    false,
                )]));
                let mut offsets =
                    ArrowWriter::try_new(file, schema.clone(), Some(self.props.clone()))?;
                let values = Int64Array::from(std::mem::take(&mut self.indptr));
                offsets.write(&RecordBatch::try_new(schema, vec![Arc::new(values)])?)?;
                offsets.close()?;
            }
        }
        Ok(())
    }
    pub(crate) fn finish(self) -> Result<()> {
        if self.rows != self.total_nodes || self.out.is_some() {
            return Err(invalid());
        }
        Ok(())
    }
}
