//! Streaming Arrow IPC compaction output for `DeltaOverlay`.

use super::DeltaOverlay;
use crate::error::{Error, Result};
use crate::graph::CsrGraph;
use crate::snapshot::rows::RowEdge;
use arrow_array::{Float32Array, Int64Array, RecordBatch, UInt16Array, UInt32Array};
use arrow_schema::{DataType, Field, Schema};
use std::sync::Arc;

impl DeltaOverlay {
    /// Stream a single-pass two-pointer linear merge of `base` + `self` directly into 64-byte
    /// aligned Arrow IPC files (`<path>.indptr.arrow`, `<path>.edges.arrow`, and optional
    /// `<path>.names.arrow`, `<path>.timestamps.arrow`, `<path>.node_types.arrow`,
    /// `<path>.edge_types.arrow`, `<path>.edge_seq_ids.arrow`) in bounded `1_048_576`-edge batches.
    pub fn compact_to_ipc(&self, base: &CsrGraph, path: &std::path::Path) -> Result<()> {
        base.require_scalar_ipc()?;
        if self.is_empty() {
            return crate::storage::export_graph_ipc(base, path);
        }
        const EDGE_FLUSH_BATCH: usize = 1_048_576;
        let n = self.effective_num_nodes(base);
        let keep_ts = base.timestamps_ms.is_some() || self.has_timestamps;
        let keep_et = base.edge_types.is_some() || self.has_edge_types;
        let keep_seq = base.edge_seq_ids.is_some() || self.has_edge_seq_ids;

        let files = crate::storage::ipc_files(
            base.node_names.is_some(),
            base.node_types.is_some() || !self.node_types.is_empty(),
            keep_ts,
            keep_et,
            keep_seq,
        );
        crate::artifact::FileStage::preflight(path, &files)?;
        let stage = crate::artifact::FileStage::new(path)?;
        let dir = stage.path();
        let edges_schema = Arc::new(Schema::new(vec![
            Field::new("indices", DataType::UInt32, false),
            Field::new("weights", DataType::Float32, false),
        ]));
        let edges_file = std::fs::File::create_new(dir.join("edges.arrow"))?;
        let mut edges_writer = arrow_ipc::writer::FileWriter::try_new(edges_file, &edges_schema)?;

        let ts_path = dir.join("timestamps.arrow");
        let ts_schema = Arc::new(Schema::new(vec![Field::new(
            "timestamp_ms",
            DataType::Int64,
            false,
        )]));
        let mut ts_writer = if keep_ts {
            let f = std::fs::File::create_new(&ts_path)?;
            Some(arrow_ipc::writer::FileWriter::try_new(f, &ts_schema)?)
        } else {
            None
        };

        let et_path = dir.join("edge_types.arrow");
        let et_schema = Arc::new(Schema::new(vec![Field::new(
            "edge_type",
            DataType::UInt16,
            false,
        )]));
        let mut et_writer = if keep_et {
            let f = std::fs::File::create_new(&et_path)?;
            Some(arrow_ipc::writer::FileWriter::try_new(f, &et_schema)?)
        } else {
            None
        };

        let seq_path = dir.join("edge_seq_ids.arrow");
        let seq_schema = Arc::new(Schema::new(vec![Field::new(
            "edge_seq_id",
            DataType::Int64,
            false,
        )]));
        let mut seq_writer = if keep_seq {
            let f = std::fs::File::create_new(&seq_path)?;
            Some(arrow_ipc::writer::FileWriter::try_new(f, &seq_schema)?)
        } else {
            None
        };

        let mut indptr = Vec::with_capacity(n + 1);
        indptr.push(0_i64);
        let mut total_edges = 0_i64;

        let mut chunk_indices: Vec<u32> = Vec::with_capacity(EDGE_FLUSH_BATCH);
        let mut chunk_weights: Vec<f32> = Vec::with_capacity(EDGE_FLUSH_BATCH);
        let mut chunk_ts: Vec<i64> = if keep_ts {
            Vec::with_capacity(EDGE_FLUSH_BATCH)
        } else {
            Vec::new()
        };
        let mut chunk_et: Vec<u16> = if keep_et {
            Vec::with_capacity(EDGE_FLUSH_BATCH)
        } else {
            Vec::new()
        };
        let mut chunk_seq: Vec<i64> = if keep_seq {
            Vec::with_capacity(EDGE_FLUSH_BATCH)
        } else {
            Vec::new()
        };
        let mut delta_buf: Vec<RowEdge> = Vec::new();
        let mut wrote_edge_batch = false;

        for u_idx in 0..n {
            let mut row_deg = 0_i64;
            self.visit_merged_row_typed_with_scratch(
                base,
                u_idx,
                &mut delta_buf,
                |v, w, ts, et, seq, _pos| {
                    chunk_indices.push(v);
                    chunk_weights.push(w);
                    if keep_ts {
                        chunk_ts.push(ts.unwrap_or(0));
                    }
                    if keep_et {
                        chunk_et.push(et);
                    }
                    if keep_seq {
                        chunk_seq.push(seq);
                    }
                    row_deg += 1;
                },
            );
            total_edges += row_deg;
            indptr.push(total_edges);

            if chunk_indices.len() >= EDGE_FLUSH_BATCH {
                let batch = RecordBatch::try_new(
                    Arc::clone(&edges_schema),
                    vec![
                        Arc::new(UInt32Array::from(std::mem::take(&mut chunk_indices))),
                        Arc::new(Float32Array::from(std::mem::take(&mut chunk_weights))),
                    ],
                )?;
                edges_writer.write(&batch)?;
                if let Some(ref mut tw) = ts_writer {
                    let tb = RecordBatch::try_new(
                        Arc::clone(&ts_schema),
                        vec![Arc::new(Int64Array::from(std::mem::take(&mut chunk_ts)))],
                    )?;
                    tw.write(&tb)?;
                    chunk_ts.reserve(EDGE_FLUSH_BATCH);
                }
                if let Some(ref mut etw) = et_writer {
                    let eb = RecordBatch::try_new(
                        Arc::clone(&et_schema),
                        vec![Arc::new(UInt16Array::from(std::mem::take(&mut chunk_et)))],
                    )?;
                    etw.write(&eb)?;
                    chunk_et.reserve(EDGE_FLUSH_BATCH);
                }
                if let Some(ref mut sqw) = seq_writer {
                    let sb = RecordBatch::try_new(
                        Arc::clone(&seq_schema),
                        vec![Arc::new(Int64Array::from(std::mem::take(&mut chunk_seq)))],
                    )?;
                    sqw.write(&sb)?;
                    chunk_seq.reserve(EDGE_FLUSH_BATCH);
                }
                wrote_edge_batch = true;
                chunk_indices.reserve(EDGE_FLUSH_BATCH);
                chunk_weights.reserve(EDGE_FLUSH_BATCH);
            }
        }

        if !chunk_indices.is_empty() || !wrote_edge_batch {
            let batch = RecordBatch::try_new(
                Arc::clone(&edges_schema),
                vec![
                    Arc::new(UInt32Array::from(std::mem::take(&mut chunk_indices))),
                    Arc::new(Float32Array::from(std::mem::take(&mut chunk_weights))),
                ],
            )?;
            edges_writer.write(&batch)?;
            if let Some(ref mut tw) = ts_writer {
                let tb = RecordBatch::try_new(
                    Arc::clone(&ts_schema),
                    vec![Arc::new(Int64Array::from(std::mem::take(&mut chunk_ts)))],
                )?;
                tw.write(&tb)?;
            }
            if let Some(ref mut etw) = et_writer {
                let eb = RecordBatch::try_new(
                    Arc::clone(&et_schema),
                    vec![Arc::new(UInt16Array::from(std::mem::take(&mut chunk_et)))],
                )?;
                etw.write(&eb)?;
            }
            if let Some(ref mut sqw) = seq_writer {
                let sb = RecordBatch::try_new(
                    Arc::clone(&seq_schema),
                    vec![Arc::new(Int64Array::from(std::mem::take(&mut chunk_seq)))],
                )?;
                sqw.write(&sb)?;
            }
        }
        edges_writer.finish()?;
        if let Some(mut tw) = ts_writer {
            tw.finish()?;
        }
        if let Some(mut etw) = et_writer {
            etw.finish()?;
        }
        if let Some(mut sqw) = seq_writer {
            sqw.finish()?;
        }

        let counts = self.effective_edge_counts(base);
        if total_edges as usize != counts.entries {
            return Err(Error::Internal(
                "compacted rows disagree with delta counts".into(),
            ));
        }
        let meta = counts.ipc_metadata(base.directed);
        let indptr_schema = Arc::new(
            Schema::new(vec![Field::new("indptr", DataType::Int64, false)]).with_metadata(meta),
        );
        let indptr_batch = RecordBatch::try_new(
            Arc::clone(&indptr_schema),
            vec![Arc::new(Int64Array::from(indptr))],
        )?;
        {
            let file = std::fs::File::create_new(dir.join("indptr.arrow"))?;
            let mut writer = arrow_ipc::writer::FileWriter::try_new(file, &indptr_schema)?;
            writer.write(&indptr_batch)?;
            writer.finish()?;
        }

        if let Some(names) = &base.node_names {
            use std::fmt::Write;
            crate::storage::write_ipc_names(dir, n, |push| {
                for name in names {
                    push(name)?;
                }
                let mut generated = String::with_capacity(20);
                for id in names.len()..n {
                    generated.clear();
                    write!(&mut generated, "{id}")
                        .map_err(|_| Error::Internal("node label formatting failed".into()))?;
                    push(&generated)?;
                }
                Ok(())
            })?;
        }
        if base.node_types.is_some() || !self.node_types.is_empty() {
            crate::storage::write_batches(
                std::fs::File::create_new(dir.join("node_types.arrow"))?,
                Schema::new(vec![Field::new("node_type", DataType::UInt16, false)]),
                n,
                |part| {
                    vec![Arc::new(UInt16Array::from(
                        part.map(|u| self.node_type(base, u)).collect::<Vec<_>>(),
                    ))]
                },
            )?;
        }
        drop(edges_writer);
        stage.publish(&files)
    }
}
